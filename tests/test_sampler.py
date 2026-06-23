# [한국어 설명] 샘플러 단위 테스트 모음 (test_sampler.py)
#
# === 파일의 역할 ===
# 이 파일은 mini-vLLM의 샘플링 서브패키지(`minivllm/sampling/`)에 속한
# Sampler, MirostatSampler, MirostatV2Sampler 클래스를 pytest 프레임워크로
# 검증하는 단위 테스트 모음이다. 샘플링 파이프라인의 각 필터 단계(temperature,
# top_k, top_p, min_p, typical_p, avoid_top_k, repetition_penalty)가 올바르게
# logits 분포를 변형하는지, 그리고 엣지 케이스(all-filtered 복구, NaN 처리,
# 배치 크기 불일치)에서 안정적으로 동작하는지를 각각 독립적인 테스트 메서드로
# 검증한다. 정상 경로뿐 아니라 경계 조건까지 포괄해 샘플러 구현의 회귀를 방지한다.
#
# === 전체 아키텍처에서의 위치 ===
# mini-vLLM 추론 파이프라인의 최종 단계인 **샘플링 계층**을 테스트한다.
# 전체 흐름에서 `InferenceExecutor.run()` → `Sampler.__call__()` → 생성 토큰
# 순으로 실행되는데, 이 파일은 그 Sampler 컴포넌트만을 격리해 검증한다.
# 모델 forward(attention, MLP, layernorm 등)는 개입하지 않으며, 순수하게
# logits 텐서 → 토큰 인덱스 변환 로직만 테스트한다.
# 실행 컨텍스트는 Rank 0 메인 프로세스의 CPU/GPU 연산으로, 멀티프로세스
# 동기화나 CUDA Graph capture 경로는 관여하지 않는다.
#
# === 타 모듈과의 연결 ===
# - 의존 모듈(테스트 대상):
#     `minivllm/sampling/config.py`   → SamplingConfig (전역 샘플링 파라미터 dataclass)
#     `minivllm/sampling/sampler.py`  → Sampler (메인 샘플러, functional.py 오케스트레이터)
#     `minivllm/sampling/mirostat.py` → MirostatSampler, MirostatV2Sampler (adaptive 샘플링)
#     `minivllm/sampling/functional.py` → top_k, top_p, min_p 등 필터 함수들 (간접 의존)
# - 데이터 흐름: torch.Tensor(logits, shape=(batch, vocab_size)) 를 입력으로 받아
#   torch.Tensor(token_ids, shape=(batch,)) 를 출력으로 검증한다.
# - 이 테스트 파일에 의존하는 모듈은 없다(테스트 전용).
# - 공통 픽스처는 각 클래스의 setup_method()로 관리되며, pytest는 매 테스트
#   메서드 호출 전에 자동으로 setup_method()를 실행한다.
#
# === 주요 함수/구조체 요약 ===
# TestSamplerConfig        : SamplingConfig(전역 설정)로 생성한 Sampler의 동작을 검증하는 테스트 클래스.
#                            greedy, temperature, top_k, top_p, typical, avoid_top_k, repetition_penalty 검증.
# TestSamplerOverrides     : 배치별 오버라이드(temperatures/top_ks/top_ps/min_ps 텐서) 기능을 검증.
#                            시퀀스마다 다른 파라미터가 올바르게 적용되는지 확인한다.
# TestSamplerEdgeCases     : all-filtered 복구, NaN logit 처리, 배치 크기 불일치 예외를 검증.
# TestMirostat             : Mirostat V1/V2 adaptive 샘플러의 기본 동작 및 출력 형상을 검증.

import pytest  # [한국어] pytest 테스트 프레임워크 — 테스트 수집, 실행, assert 보고에 사용
import torch   # [한국어] PyTorch — logits 텐서 생성 및 난수 시드 고정에 사용

from minivllm.sampling.config import SamplingConfig          # [한국어] SamplingConfig: 전역 샘플링 파라미터 dataclass (temperature, top_k, top_p, min_p, typical_p, repetition_penalty, avoid_top_k 등)
from minivllm.sampling.mirostat import MirostatSampler, MirostatV2Sampler  # [한국어] Mirostat V1/V2 adaptive 샘플러 — 목표 perplexity(tau)를 유지하며 mu 상태를 갱신
from minivllm.sampling.sampler import Sampler                # [한국어] Sampler: 샘플링 파이프라인의 최상위 오케스트레이터 (penalties → temperature → top_k → top_p → min_p → multinomial)


class TestSamplerConfig:
    """Tests for Sampler initialized with SamplingConfig (global settings)."""
    # [한국어] 이 클래스는 SamplingConfig(전역 설정 dataclass)를 통해 초기화된
    # Sampler의 각 샘플링 파라미터가 올바르게 작동하는지 검증한다.
    # 모든 배치 시퀀스에 동일 파라미터가 적용되는 "전역 설정" 경로를 테스트하며,
    # 배치별 오버라이드(temperatures 텐서 등)는 TestSamplerOverrides에서 별도 검증한다.

    def setup_method(self):
        # [한국어] pytest가 이 클래스의 각 테스트 메서드 실행 직전에 자동 호출하는 픽스처.
        # 기본 설정(SamplingConfig 없음)으로 Sampler를 초기화해 self.sampler에 저장한다.
        # 기본값: temperature=1.0, top_k=-1(비활성), top_p=1.0, min_p=0.0 — 필터링 없음.
        self.sampler = Sampler()  # [한국어] 파라미터 없는 Sampler = SamplingConfig 기본값으로 동작 (온도=1.0, 필터 없음)

    def test_greedy_sampling(self):
        """Test that default config (temp=1.0) with argmax or low temp works."""
        # [한국어] 검증 목적: logits의 격차가 충분히 크면 temperature=1.0이라도 사실상
        # argmax처럼 동작하고, 명시적으로 temperature=1e-5를 설정하면 항상 최고 logit
        # 토큰(인덱스 0)을 반환하는 greedy 동작이 보장되는지 확인한다.
        # 테스트 시나리오: logits=[10.0, 1.0, 1.0] — 인덱스 0의 logit이 압도적으로 높음.
        # temperature=1.0에서 softmax 확률 ≈ [softmax(10), softmax(1), softmax(1)] ≈ [0.9997, 0.0002, 0.0002]
        # 이므로 거의 항상 인덱스 0이 선택된다. temperature=1e-5에서는 완전한 argmax에 수렴.
        # 기대 결과: 두 경우 모두 token.item() == 0.

        logits = torch.tensor([[10.0, 1.0, 1.0]])  # [한국어] 입력 logits: shape=(1, 3), dtype=float32. 인덱스 0의 값(10.0)이 나머지(1.0)보다 압도적으로 높아 사실상 greedy 선택이 보장된다.
        # With high diff, even temp=1 should pick index 0 almost always.
        torch.manual_seed(42)  # [한국어] PyTorch 전역 난수 시드를 42로 고정 — multinomial 샘플링 결과의 재현성 보장. 시드가 없으면 매 실행마다 결과가 달라져 테스트가 비결정적이 된다.
        token = self.sampler(logits)  # [한국어] 기본 설정(temperature=1.0, 필터 없음)으로 샘플링 실행. 내부적으로 softmax → multinomial 경로를 밟는다.
        assert token.item() == 0  # [한국어] logit 격차가 크므로 multinomial에서도 인덱스 0이 선택되어야 함. 실패 시 Sampler의 softmax/multinomial 구현에 버그가 있음을 의미한다.

        # Explicit low temp via config
        config = SamplingConfig(temperature=1e-5)  # [한국어] temperature=1e-5 설정 — logits/temperature = logits/0.00001 로 스케일링되어 분포가 거의 원핫(one-hot)에 가까워짐. 사실상 argmax(greedy) 샘플링.
        sampler = Sampler(config)  # [한국어] low temperature 설정이 담긴 SamplingConfig로 새 Sampler 인스턴스 생성. 이 인스턴스는 모든 호출에 동일 temperature 적용.
        token = sampler(logits)  # [한국어] temperature=1e-5로 스케일링된 logits에서 샘플링. logits/temp=[10/1e-5, 1/1e-5, 1/1e-5]=[1e6, 1e5, 1e5]이므로 softmax가 인덱스 0에 거의 1.0 집중.
        assert token.item() == 0  # [한국어] low temperature = argmax 수렴. 인덱스 0이 아닌 다른 값이 나오면 temperature 스케일링 구현이 잘못된 것이다.

    def test_temperature_distribution(self):
        """Test that high temperature produces uniform distribution."""
        # [한국어] 검증 목적: temperature를 매우 높게 설정하면 logits 간 차이가 희석되어
        # 샘플링 분포가 균등 분포(uniform)에 수렴하는지 검증한다.
        # 테스트 시나리오: logits=[1.0, 1.0, 1.0] (이미 균등) + temperature=100.0
        #   → logits/100 = [0.01, 0.01, 0.01] → softmax ≈ [0.333, 0.333, 0.333]
        # 100번 샘플링 후 각 인덱스(0,1,2)가 최소 20번 이상 등장해야 균등 분포로 인정.
        # 기대 결과: counts[0], counts[1], counts[2] 모두 20 초과.

        logits = torch.tensor([[1.0, 1.0, 1.0]])  # [한국어] 입력 logits: shape=(1, 3), 세 값이 동일해 temperature 없이도 균등 분포가 되지만, temperature 스케일링의 영향을 독립적으로 보기 위해 같은 값 사용.
        config = SamplingConfig(temperature=100.0)  # [한국어] temperature=100.0: logits를 100으로 나누면 차이가 극도로 희석 → softmax가 균등 분포에 수렴하는 "고온 극한" 테스트.
        sampler = Sampler(config)  # [한국어] high temperature 설정으로 Sampler 인스턴스 생성.

        torch.manual_seed(42)  # [한국어] 100회 샘플링의 재현성을 위해 시드 고정. 이 시드에서 세 인덱스가 고루 분포됨을 사전 확인한 값.
        samples = [sampler(logits).item() for _ in range(100)]  # [한국어] 동일 logits에 대해 100회 독립 샘플링. 각 호출은 multinomial을 통해 확률적으로 인덱스를 선택. 결과를 Python int 리스트로 수집.
        counts = {i: samples.count(i) for i in range(3)}  # [한국어] 인덱스별 등장 횟수 집계. {0: count_0, 1: count_1, 2: count_2} 형태의 딕셔너리. 균등 분포라면 각 값이 100/3 ≈ 33.3에 근접해야 한다.
        # Should be roughly equal
        assert all(c > 20 for c in counts.values())  # [한국어] 각 인덱스가 최소 20번 이상 등장해야 균등 분포 가정이 성립. 임계값 20은 너무 엄격하지 않으면서도 심각한 편향을 감지할 수 있는 수준. 실패 시 high temperature가 분포를 균등하게 만들지 못하는 버그 또는 특정 시드에서의 통계적 이상을 의미.

    def test_top_k_config(self):
        """Test Top-K via config."""
        # [한국어] 검증 목적: SamplingConfig의 top_k=2 설정이 실제로 상위 2개 토큰만
        # 샘플링 후보로 남기고 나머지를 -inf로 마스킹하는지 검증한다.
        # Top-K 알고리즘: logits에서 값이 큰 상위 k개만 남기고 나머지를 -inf로 설정
        #   → softmax 후 마스킹된 토큰의 확률이 0 → multinomial에서 선택 불가.
        # 테스트 시나리오: logits=[10.0, 9.0, 1.0, 0.0], top_k=2
        #   → 상위 2개: 인덱스 0(10.0), 인덱스 1(9.0) 유지; 인덱스 2,3은 -inf
        # 기대 결과: 20회 샘플링 모두 token in [0, 1].

        # logits: 0=10, 1=9, 2=1, 3=0
        logits = torch.tensor([[10.0, 9.0, 1.0, 0.0]])  # [한국어] 입력 logits: shape=(1, 4). vocab_size=4인 가상 어휘. 인덱스 0, 1이 명확하게 상위 2위이므로 top_k=2 효과를 선명하게 확인할 수 있다.
        config = SamplingConfig(top_k=2)  # [한국어] top_k=2: 전체 vocab 중 logit 값이 가장 높은 2개 토큰만 후보로 허용. top_k=-1(기본값)은 top_k 필터 비활성화를 의미한다.
        sampler = Sampler(config)  # [한국어] top_k=2 설정이 담긴 SamplingConfig로 Sampler 인스턴스 생성.

        # Should only pick 0 or 1
        torch.manual_seed(42)  # [한국어] 20회 반복 루프의 재현성을 위해 시드 고정.
        for _ in range(20):  # [한국어] 20회 반복 — 확률적 샘플링에서 특정 실행에만 우연히 통과하는 거짓 성공을 방지하기 위한 반복 횟수. top_k=2라면 20회 모두 인덱스 2,3이 나오지 않아야 한다.
            token = sampler(logits)  # [한국어] top_k 필터 적용 후 샘플링. 내부 경로: logits → top_k 마스킹 → softmax → multinomial.
            assert token.item() in [0, 1]  # [한국어] 인덱스 2(logit=1.0)와 3(logit=0.0)은 top_k=2에 의해 -inf로 마스킹되어야 하므로 절대 선택되면 안 됨. 이 조건을 위반하면 top_k 구현에 버그가 있다.

    def test_top_p_config(self):
        """Test Top-P via config."""
        # [한국어] 검증 목적: SamplingConfig의 top_p=0.9 설정이 누적 확률 90%를 채우는
        # 최소 토큰 집합(nucleus)만 남기고 나머지를 제거하는지 검증한다.
        # Top-P(Nucleus Sampling) 알고리즘:
        #   1) softmax 확률을 내림차순 정렬
        #   2) 누적 합이 p를 초과하는 순간 이후 토큰을 -inf로 마스킹
        # 테스트 시나리오: logits=[10.0, 10.0, -10.0]
        #   → softmax ≈ [0.5, 0.5, ≈0] → 누적 확률: 0.5 → 1.0 → 1.0
        #   → top_p=0.9 적용 시 인덱스 0(0.5)만으로는 부족, 인덱스 0+1(≈1.0)로 누적 ≥ 0.9 충족
        #   → 인덱스 2(-10.0 → 확률 ≈0)는 어차피 무시됨
        # 기대 결과: 20회 샘플링 모두 token in [0, 1].

        # logits: 0=high, 1=high, 2=low
        logits = torch.tensor([[10.0, 10.0, -10.0]])  # [한국어] 입력 logits: shape=(1, 3). 인덱스 0,1이 높고 인덱스 2가 매우 낮음 → softmax 후 인덱스 2의 확률이 사실상 0. top_p 필터가 없어도 인덱스 2는 거의 선택 안 되지만, 명시적 마스킹 여부를 검증한다.
        config = SamplingConfig(top_p=0.9)  # Should keep 0 and 1  # [한국어] top_p=0.9: 누적 확률이 90%를 넘기는 최소 토큰 집합(nucleus)만 유지. 기본값 top_p=1.0은 모든 토큰 허용(필터 비활성).
        sampler = Sampler(config)  # [한국어] top_p=0.9 설정으로 Sampler 인스턴스 생성.

        torch.manual_seed(42)  # [한국어] 20회 반복의 재현성 보장을 위한 시드 고정.
        for _ in range(20):  # [한국어] 20회 반복으로 확률적 샘플링의 일관성 검증.
            token = sampler(logits)  # [한국어] top_p 필터 적용 후 샘플링. 내부 경로: softmax → 내림차순 정렬 → 누적합 임계 → -inf 마스킹 → multinomial.
            assert token.item() in [0, 1]  # [한국어] 인덱스 2는 top_p 필터에 의해 마스킹되어야 하므로 선택 불가. 인덱스 0과 1은 두 분포를 합산해 누적 확률이 ≈1.0이므로 nucleus에 포함된다.

    def test_typical_sampling(self):
        """Test Typical Sampling."""
        # [한국어] 검증 목적: SamplingConfig의 typical_p=0.2 설정이 엔트로피 기반
        # "전형적인(typical)" 토큰만 선택하도록 분포를 필터링하는지 검증한다.
        # Typical Sampling 알고리즘(Meister et al. 2023):
        #   - 분포 H(p) (엔트로피)를 계산
        #   - 각 토큰의 surprisal(-log p_i)이 H(p)에 가까운 토큰을 "전형적"으로 간주
        #   - |surprisal_i - H(p)| 기준으로 오름차순 정렬 후 누적합이 tau(typical_p)를
        #     초과하는 토큰까지만 유지
        # 테스트 시나리오: logits=[5.0, 2.0, 2.0] → softmax ≈ [0.9, 0.05, 0.05]
        #   - 엔트로피 H ≈ 낮음(지배적 토큰이 있음)
        #   - typical_p=0.2(엄격한 typicality): 분포와 가장 유사한 surprisal을 가진 토큰(인덱스 0)만 남음
        # 기대 결과: token.item() == 0.

        # Case: [0.9, 0.05, 0.05] -> Entropy low.
        # If tau is small, we might filter out 1 and 2.
        logits = torch.tensor([[5.0, 2.0, 2.0]])  # Softmax approx [0.9, 0.05, 0.05]  # [한국어] 입력 logits: shape=(1, 3). softmax 결과가 약 [0.9, 0.05, 0.05]인 비대칭 분포. 인덱스 0이 지배적이어서 엔트로피가 낮다. typical_p가 엄격하면 "전형적이지 않은" 낮은 확률 토큰(1,2)이 필터링된다.
        config = SamplingConfig(typical_p=0.2)  # Strict typicality  # [한국어] typical_p=0.2: 누적 typicality mass가 20%를 채우는 최소 토큰만 유지하는 엄격한 설정. 기본값 typical_p=1.0은 typical 필터 비활성을 의미한다.
        sampler = Sampler(config)  # [한국어] typical_p=0.2 설정으로 Sampler 인스턴스 생성.

        # Should likely pick 0
        token = sampler(logits)  # [한국어] typical_p 필터 적용 후 샘플링. 엔트로피가 낮은 분포에서 typical_p=0.2는 인덱스 0(가장 "전형적인" 토큰)만 남길 것으로 예상. 시드를 고정하지 않아도 결정적으로 0이 나와야 한다.
        assert token.item() == 0  # [한국어] typical_p 필터 후 인덱스 0만 남으므로 multinomial이 항상 0을 반환해야 함. 다른 인덱스가 나오면 typical_p 필터 구현이 잘못된 것이다.

    def test_top_token_restriction(self):
        """Test Avoid Top-K (Top Token Restriction)."""
        # [한국어] 검증 목적: SamplingConfig의 avoid_top_k=1 설정이 상위 1개 토큰(인덱스 0)을
        # 선택 후보에서 제외("역 top_k")하는지 검증한다.
        # Avoid Top-K 알고리즘: logit 기준 상위 k개 토큰을 -inf로 마스킹 → 상위 k개 제외
        #   (일반 top_k는 하위를 제거하지만, avoid_top_k는 상위를 제거한다는 점이 반대)
        # 테스트 시나리오: logits=[10.0, 9.0, 8.0, 7.0], avoid_top_k=1
        #   → 상위 1개(인덱스 0, logit=10.0) 제외 → 인덱스 1,2,3 중 샘플링
        # 기대 결과: 10회 샘플링 모두 token != 0.

        logits = torch.tensor([[10.0, 9.0, 8.0, 7.0]])  # [한국어] 입력 logits: shape=(1, 4). 인덱스 0이 가장 높은 값(10.0)을 가지며, avoid_top_k=1이면 이 인덱스가 제외 대상이다.
        # Avoid top 1 (index 0)
        config = SamplingConfig(avoid_top_k=1)  # [한국어] avoid_top_k=1: 상위 1개 토큰(logit 최대값 기준)을 샘플링 후보에서 제외. 반복 패턴 방지나 특정 토큰 억제에 활용. 기본값 avoid_top_k=0은 비활성.
        sampler = Sampler(config)  # [한국어] avoid_top_k=1 설정으로 Sampler 인스턴스 생성.

        torch.manual_seed(42)  # [한국어] 10회 반복의 재현성을 위한 시드 고정.
        for _ in range(10):  # [한국어] 10회 반복 — avoid_top_k가 상위 토큰을 일관되게 제외하는지 확인.
            token = sampler(logits)  # [한국어] avoid_top_k 필터 적용 후 샘플링. 내부적으로 logits 상위 k개를 -inf로 마스킹 후 나머지 토큰에서 multinomial.
            assert token.item() != 0  # [한국어] 인덱스 0(logit=10.0)은 avoid_top_k=1에 의해 마스킹되어야 하므로 절대 선택 불가. 0이 반환되면 avoid_top_k 구현에 버그가 있다.

    def test_repetition_penalty(self):
        """Test Repetition Penalty."""
        # [한국어] 검증 목적: SamplingConfig의 repetition_penalty=2.0 설정이 이전에
        # 생성된 토큰(prev_tokens)의 logit을 페널티 배수로 나눠 억제하는지 검증한다.
        # Repetition Penalty 알고리즘:
        #   - logit > 0인 토큰: logit / penalty (값이 작아짐 → 확률 감소)
        #   - logit < 0인 토큰: logit * penalty (값이 더 음수 → 확률 감소)
        #   - penalty=1.0은 변화 없음 (기본값). penalty>1.0이면 이전 토큰 억제.
        # 테스트 시나리오: logits=[1.0, 1.0, 1.0], prev_tokens=[[0]], penalty=2.0
        #   → 인덱스 0의 logit: 1.0 / 2.0 = 0.5 (억제됨)
        #   → 인덱스 1,2의 logit: 변화 없음 (1.0)
        #   → 50회 샘플링 시 인덱스 0의 등장 횟수 < 인덱스 1의 등장 횟수
        # 기대 결과: samples.count(0) < samples.count(1).

        logits = torch.tensor([[1.0, 1.0, 1.0]])  # [한국어] 입력 logits: shape=(1, 3). 초기에는 세 토큰의 logit이 동일(1.0)하므로 패널티 없이는 균등 분포. repetition_penalty가 인덱스 0만 억제하면 불균등해진다.
        prev_tokens = torch.tensor([[0]])  # 0 was generated  # [한국어] 이전에 생성된 토큰 인덱스 목록: shape=(1, 1). 인덱스 0이 이미 생성된 토큰임을 나타냄. Sampler는 이 정보를 사용해 인덱스 0의 logit에 penalty를 적용한다.
        config = SamplingConfig(repetition_penalty=2.0)  # [한국어] repetition_penalty=2.0: prev_tokens에 있는 인덱스의 logit을 2.0으로 나눠 억제. 1.0보다 클수록 반복 억제 강도가 강해진다. 기본값은 1.0(억제 없음).
        sampler = Sampler(config)  # [한국어] repetition_penalty=2.0 설정으로 Sampler 인스턴스 생성.

        torch.manual_seed(42)  # [한국어] 50회 샘플링의 재현성 보장. 이 시드에서 penalty 효과가 통계적으로 관찰 가능하다.
        samples = [sampler(logits, prev_tokens=prev_tokens).item() for _ in range(50)]  # [한국어] 50회 독립 샘플링. 매 호출마다 prev_tokens를 전달해 인덱스 0에 repetition_penalty=2.0이 적용되도록 한다. 결과를 Python int 리스트로 수집.
        # 0 should be rare
        assert samples.count(0) < samples.count(1)  # [한국어] repetition_penalty로 인해 인덱스 0의 확률이 억제되어야 하므로, 50회 중 인덱스 0의 등장 횟수가 인덱스 1보다 적어야 한다. 이 조건을 위반하면 repetition_penalty 로직이 올바르게 적용되지 않는 것이다.


class TestSamplerOverrides:
    """Tests for Sampler with per-batch overrides (temperatures, top_ks, etc.)."""
    # [한국어] 이 클래스는 Sampler를 호출할 때 배치별 오버라이드 텐서
    # (temperatures, top_ks, top_ps, min_ps)를 직접 전달하는 경로를 검증한다.
    # 배치 내 각 시퀀스가 서로 다른 샘플링 파라미터를 가질 수 있으며,
    # Sampler는 브로드캐스팅 없이 시퀀스별로 독립적인 필터링을 수행해야 한다.
    # 이 방식은 실제 추론에서 여러 사용자의 요청이 동시에 처리될 때 각 요청의
    # SamplingParams를 적용하는 경로에 대응한다.

    def setup_method(self):
        # [한국어] 각 테스트 메서드 실행 전 기본 설정의 Sampler를 초기화.
        # 배치 오버라이드 테스트는 SamplingConfig 없이 Sampler를 생성하고,
        # 개별 호출 시 temperatures/top_ks/top_ps/min_ps 텐서를 직접 전달한다.
        self.sampler = Sampler()  # [한국어] 기본 Sampler — 오버라이드 텐서가 전달되면 전역 설정 대신 시퀀스별 파라미터를 사용한다.

    def test_temperature_scaling_override(self):
        """Test temperature scaling for batch inputs."""
        # [한국어] 검증 목적: temperatures 텐서를 통해 배치 내 각 시퀀스에 다른 온도를
        # 적용하는 배치 오버라이드 경로가 올바르게 동작하는지 검증한다.
        # 테스트 시나리오:
        #   - 배치 크기=2, vocab_size=4
        #   - 시퀀스 0: logits=[10.0, 1.0, 1.0, 1.0], temperature=0.01 → greedy (argmax ≈ 0)
        #   - 시퀀스 1: logits=[1.0, 2.0, 3.0, 4.0], temperature=100.0 → uniform (0~3 모두 가능)
        # 기대 결과: tokens[0]==0 (항상), 0<=tokens[1]<4 (무작위).

        logits = torch.tensor([[1.0, 1.0, 1.0, 1.0], [1.0, 2.0, 3.0, 4.0]])  # [한국어] 입력 logits: shape=(2, 4). 배치 내 2개 시퀀스. 시퀀스 0은 아래에서 [10.0, 1.0, 1.0, 1.0]으로 덮어씌워진다.
        # Seq 0: Low temp (argmax-like), Seq 1: High temp (uniform-like)
        temperatures = torch.tensor([0.01, 100.0])  # [한국어] 배치별 온도 오버라이드: shape=(2,), dtype=float32. 시퀀스 0에 0.01(greedy), 시퀀스 1에 100.0(uniform) 적용. SamplingConfig의 전역 temperature를 덮어쓴다.

        # Seq 0: clear winner
        logits[0] = torch.tensor([10.0, 1.0, 1.0, 1.0])  # [한국어] 시퀀스 0의 logits를 인덱스 0이 압도적으로 높은 값으로 in-place 업데이트. temperature=0.01과 조합하면 logits/0.01=[1000, 100, 100, 100]으로 softmax가 인덱스 0에 거의 1.0 집중.

        for _ in range(10):  # [한국어] 10회 반복 — low temperature(시퀀스 0)는 항상 같은 결과, high temperature(시퀀스 1)는 다양한 결과가 나오는지 일관성 확인.
            tokens = self.sampler(logits, temperatures=temperatures)  # [한국어] 배치 오버라이드 temperatures 전달. shape=(2,4) logits와 shape=(2,) temperatures를 받아 shape=(2,) 토큰 인덱스 반환.
            assert tokens[0].item() == 0  # [한국어] 시퀀스 0: temperature=0.01로 사실상 argmax → 항상 인덱스 0 반환. 다른 값이 나오면 low-temperature 경로에 버그가 있다.
            assert 0 <= tokens[1].item() < 4  # [한국어] 시퀀스 1: temperature=100.0으로 uniform에 가까운 분포 → 0~3 중 아무 값이나 나올 수 있음. 범위 외 값은 있을 수 없으므로 기본 정상 범위만 검증.

    def test_top_k_override(self):
        """Test vectorized Top-K filtering."""
        # [한국어] 검증 목적: top_ks 텐서를 통해 배치 내 각 시퀀스에 다른 top_k 값을
        # 적용하는 벡터화 Top-K 오버라이드 경로를 검증한다.
        # 테스트 시나리오:
        #   - 배치 크기=2, vocab_size=5. 두 시퀀스 모두 동일한 logits=[10,9,8,1,0]
        #   - 시퀀스 0: top_k=2 → 상위 2개(인덱스 0,1만 허용) → token in [0,1]
        #   - 시퀀스 1: top_k=1 → 상위 1개(인덱스 0만 허용) → token == 0
        # 기대 결과: tokens[0] in [0,1], tokens[1]==0 (20회 모두).

        logits = torch.tensor(
            [
                [10.0, 9.0, 8.0, 1.0, 0.0],  # Seq 0  # [한국어] 시퀀스 0 logits: 상위 2개는 인덱스 0(10.0), 1(9.0). top_k=2면 이 두 개만 후보.
                [10.0, 9.0, 8.0, 1.0, 0.0],  # Seq 1  # [한국어] 시퀀스 1 logits: 동일. top_k=1이면 인덱스 0(10.0)만 후보.
            ]
        )  # [한국어] 입력 logits: shape=(2, 5). 두 시퀀스의 logits는 동일하지만 top_k 오버라이드가 다르다는 점을 검증하는 핵심 설계.
        temperatures = torch.tensor([1.0, 1.0])  # [한국어] 두 시퀀스 모두 temperature=1.0 (중립). top_k 효과만 독립적으로 관찰하기 위해 temperature 스케일링을 비활성화.
        # Seq 0: k=2 (keep 10.0, 9.0), Seq 1: k=1 (keep 10.0)
        top_ks = torch.tensor([2, 1])  # [한국어] 배치별 top_k 오버라이드: shape=(2,), dtype=int64. 시퀀스 0에 k=2, 시퀀스 1에 k=1 적용. 이 값이 sequences별 독립 마스킹에 올바르게 사용되는지가 핵심 검증 대상.

        for _ in range(20):  # [한국어] 20회 반복 — 두 시퀀스의 top_k 필터가 일관되게 작동하는지 통계적으로 확인.
            tokens = self.sampler(logits, temperatures=temperatures, top_ks=top_ks)  # [한국어] top_ks 배치 오버라이드와 함께 샘플링 호출. 내부에서 시퀀스별로 다른 k값을 사용해 독립적으로 마스킹 후 multinomial.
            assert tokens[0].item() in [0, 1]  # [한국어] 시퀀스 0(k=2): 인덱스 0과 1만 허용. 인덱스 2,3,4는 -inf로 마스킹되어야 함.
            assert tokens[1].item() == 0  # [한국어] 시퀀스 1(k=1): 인덱스 0만 허용. 다른 인덱스가 나오면 배치별 top_k 오버라이드 벡터화 로직에 버그가 있다.

    def test_top_p_override(self):
        """Test Top-P (nucleus) filtering override."""
        # [한국어] 검증 목적: top_ps 텐서를 통해 배치 내 각 시퀀스에 다른 top_p 임계값을
        # 적용하는 nucleus sampling 오버라이드 경로를 검증한다.
        # 테스트 시나리오:
        #   - 두 시퀀스 모두 확률 분포 [0.6, 0.2, 0.1, 0.1] (합=1.0), log로 변환해 logits 구성
        #   - 시퀀스 0: top_p=0.5 → 누적 확률이 0.5를 넘는 최소 집합 = {인덱스 0(0.6)} → token==0
        #   - 시퀀스 1: top_p=0.9 → {인덱스 0(0.6), 1(0.8), 2(0.9)} → token in [0,1,2,3]
        # 기대 결과: tokens[0]==0 (항상), tokens[1] in [0,1,2,3] (20회 모두).

        logits = torch.log(
            torch.tensor(
                [
                    [0.6, 0.2, 0.1, 0.1],  # [한국어] 시퀀스 0: 확률 [0.6, 0.2, 0.1, 0.1] → log 변환으로 logits 생성. log(확률)을 logits으로 사용하면 softmax 후 원래 확률로 복원된다.
                    [0.6, 0.2, 0.1, 0.1],  # [한국어] 시퀀스 1: 동일한 확률 분포. top_p 임계값만 다르게 적용해 효과 차이를 검증.
                ]
            )
        )  # [한국어] 입력 logits: shape=(2, 4), dtype=float32. torch.log(확률)으로 생성해 softmax 후 정확히 원래 확률([0.6, 0.2, 0.1, 0.1])이 나오도록 역산한 logits.
        temperatures = torch.tensor([1.0, 1.0])  # [한국어] 두 시퀀스 모두 temperature=1.0 — top_p 효과만 독립적으로 검증하기 위해 temperature 스케일링 중립화.
        # Seq 0: p=0.5 (keep 0.6 only), Seq 1: p=0.9 (keep 0.6, 0.2, 0.1)
        top_ps = torch.tensor([0.5, 0.9])  # [한국어] 배치별 top_p 오버라이드: shape=(2,). 시퀀스 0에 p=0.5(엄격한 nucleus), 시퀀스 1에 p=0.9(느슨한 nucleus). 누적 확률 임계값이 서로 다름을 검증.

        for _ in range(20):  # [한국어] 20회 반복 — 두 시퀀스의 top_p 필터가 일관되게 작동하는지 확인.
            tokens = self.sampler(logits, temperatures=temperatures, top_ps=top_ps)  # [한국어] top_ps 배치 오버라이드와 함께 샘플링. 내부적으로 softmax → 내림차순 정렬 → 누적합 임계 → -inf 마스킹을 시퀀스별로 다른 p값으로 수행.
            assert tokens[0].item() == 0  # [한국어] 시퀀스 0(p=0.5): 확률 0.6이 이미 0.5를 초과하므로 인덱스 0 하나만 nucleus에 포함 → 항상 인덱스 0 선택.
            assert tokens[1].item() in [0, 1, 2, 3]  # [한국어] 시퀀스 1(p=0.9): 인덱스 0(0.6)+1(0.2)=0.8, +2(0.1)=0.9로 누적 ≥ 0.9가 되므로 0,1,2가 nucleus. 인덱스 3도 포함될 수 있어 [0,1,2,3] 모두 허용. 사실상 범위 검증.

    def test_min_p_override(self):
        """Test Min-P filtering override."""
        # [한국어] 검증 목적: min_ps 텐서를 통해 배치 내 각 시퀀스에 다른 min_p 임계값을
        # 적용하는 Min-P 필터 오버라이드 경로를 검증한다.
        # Min-P 알고리즘:
        #   threshold_i = max_prob_i * min_p  (시퀀스별 독립 계산)
        #   threshold 미만인 토큰을 -inf로 마스킹
        # 테스트 시나리오:
        #   - 두 시퀀스 모두 확률 [0.8, 0.1, 0.05, 0.05] (합=1.0)
        #   - 시퀀스 0: min_p=0.2 → threshold=0.8*0.2=0.16 → 0.16 이상인 인덱스 0(0.8)만 유지 → token==0
        #   - 시퀀스 1: min_p=0.1 → threshold=0.8*0.1=0.08 → 0.08 이상인 인덱스 0(0.8), 1(0.1) 유지 → token in [0,1]
        # 기대 결과: tokens[0]==0 (항상), tokens[1] in [0,1] (20회 모두).

        logits = torch.log(
            torch.tensor([[0.8, 0.1, 0.05, 0.05], [0.8, 0.1, 0.05, 0.05]])
        )  # [한국어] 입력 logits: shape=(2, 4). log(확률)으로 생성해 softmax 후 정확히 [0.8, 0.1, 0.05, 0.05]가 나오는 logits. min_p 임계값 계산의 기반이 되는 max_prob=0.8.
        temperatures = torch.tensor([1.0, 1.0])  # [한국어] 두 시퀀스 모두 temperature=1.0 — min_p 효과만 독립적으로 관찰.
        # Seq 0: min_p = 0.2 (thresh=0.16) -> keep 0.8
        # Seq 1: min_p = 0.1 (thresh=0.08) -> keep 0.8, 0.1
        min_ps = torch.tensor([0.2, 0.1])  # [한국어] 배치별 min_p 오버라이드: shape=(2,). 시퀀스 0에 min_p=0.2(엄격), 시퀀스 1에 min_p=0.1(느슨). threshold = max_prob * min_p 계산에 사용된다.

        for _ in range(20):  # [한국어] 20회 반복 — min_p 임계값이 시퀀스별로 올바르게 적용되는지 통계적으로 확인.
            tokens = self.sampler(logits, temperatures=temperatures, min_ps=min_ps)  # [한국어] min_ps 배치 오버라이드와 함께 샘플링. 내부적으로 softmax → max_prob 추출 → threshold = max_prob * min_p → threshold 미만 마스킹.
            assert tokens[0].item() == 0  # [한국어] 시퀀스 0(min_p=0.2, threshold=0.16): 0.16 이상인 인덱스 0(0.8)만 남으므로 항상 0 선택.
            assert tokens[1].item() in [0, 1]  # [한국어] 시퀀스 1(min_p=0.1, threshold=0.08): 0.08 이상인 인덱스 0(0.8)과 1(0.1)이 남으므로 0 또는 1 선택. 인덱스 2,3(0.05<0.08)은 마스킹된다.


class TestSamplerEdgeCases:
    """Tests for edge cases and validation."""
    # [한국어] 이 클래스는 정상 경로가 아닌 **엣지 케이스와 예외 처리** 경로를 검증한다.
    # 실제 추론에서 드물게 발생하지만 처리하지 않으면 크래시나 무효한 토큰이 반환되는
    # 상황(all-filtered, NaN logit, 배치 크기 불일치)을 테스트한다.
    # 샘플러의 강건성(robustness) 보장이 목적이며, 각 케이스에서 예외 없이
    # 유효한 토큰 인덱스를 반환하거나 명확한 예외를 발생시켜야 한다.

    def setup_method(self):
        # [한국어] 각 테스트 메서드 실행 전 기본 Sampler 초기화.
        self.sampler = Sampler()  # [한국어] 기본 설정 Sampler — 오버라이드 파라미터를 개별 호출 시 전달한다.

    def test_recovery_from_all_filtered(self):
        """Test recovery when all tokens are filtered out."""
        # [한국어] 검증 목적: min_p > 1.0처럼 불가능한 값이 설정되어 모든 토큰이
        # 필터링(-inf)될 때 Sampler가 원본 logits으로 폴백(fallback)해 정상적으로
        # 토큰을 반환하는 복구 메커니즘을 검증한다.
        # all-filtered 복구 알고리즘:
        #   - 필터 적용 후 모든 logit이 -inf이면 전체가 -inf 상태 감지
        #   - 원본 logits(필터 적용 전)로 복구해 multinomial 재시도
        # 테스트 시나리오: min_p=2.0 → threshold=max_prob*2.0 > max_prob → 모든 토큰 마스킹
        # 기대 결과: 크래시 없이 0<=token<3인 유효한 토큰 반환.

        # Case: min_p > 1.0 should filter everything out
        logits = torch.tensor([[10.0, 5.0, 1.0]])  # [한국어] 입력 logits: shape=(1, 3). min_p=2.0 적용 시 threshold = max_prob * 2.0. 확률이 항상 1.0 이하이므로 threshold > max_prob → 모든 토큰이 threshold 미만 → 전체 마스킹.
        temperatures = torch.tensor([1.0])  # [한국어] temperature=1.0 — 정상 스케일링. min_p의 all-filtered 효과만 검증.
        min_ps = torch.tensor([2.0])  # [한국어] min_p=2.0: 확률은 항상 [0,1] 범위이므로 threshold = max_prob * 2.0 > 1.0 → 어떤 토큰도 threshold 이상이 될 수 없음 → 의도적 all-filtered 상황 유발.

        # The sampler should detect all -inf and restore original logits or use fallback
        tokens = self.sampler(logits, temperatures=temperatures, min_ps=min_ps)  # [한국어] all-filtered 상황에서의 Sampler 호출. 구현이 올바르다면 -inf 전체 감지 → 원본 logits 복구 → 정상 multinomial 실행.
        assert 0 <= tokens.item() < 3  # [한국어] 복구 후 반환된 토큰이 유효한 vocab 범위(0~2) 내에 있어야 함. IndexError나 NaN이 반환되거나 범위 외 값이 나오면 복구 메커니즘에 버그가 있다.

    def test_nan_handling(self):
        """Test handling of NaN logits."""
        # [한국어] 검증 목적: logits 텐서에 NaN(Not-a-Number) 값이 포함될 때
        # Sampler가 크래시 없이 NaN을 -inf로 대체하고 유효한 토큰을 반환하는지 검증한다.
        # NaN 처리 알고리즘:
        #   - NaN logit을 -inf로 대체 → softmax에서 0 확률 부여 → multinomial에서 선택 불가
        #   - 모든 logit이 NaN이면 전체 -inf → all-filtered 복구 경로 또는 균등 분포로 폴백
        # 테스트 시나리오 1: 배치 내 하나의 시퀀스에만 NaN 포함 → 크래시 없음, 유효 shape 확인
        # 테스트 시나리오 2: 모든 logit이 NaN → 여전히 유효한 토큰 인덱스 반환
        # 기대 결과: 시나리오1 tokens.shape==(2,), 시나리오2 0<=token<5.

        logits = torch.tensor([[float("nan"), 1.0, 0.0], [1.0, 2.0, 3.0]])  # [한국어] 입력 logits: shape=(2, 3). 시퀀스 0의 인덱스 0이 NaN, 시퀀스 1은 정상. NaN이 포함된 배치에서도 크래시 없이 동작해야 한다.
        temperatures = torch.tensor([1.0, 1.0])  # [한국어] 두 시퀀스 모두 temperature=1.0.

        # Should not crash and ignore NaNs
        tokens = self.sampler(logits, temperatures=temperatures)  # [한국어] NaN 포함 logits로 샘플링 호출. NaN이 -inf로 대체되어 소프트맥스 후 해당 토큰 확률이 0이 되면 크래시 없이 동작해야 한다.
        assert tokens.shape == (2,)  # [한국어] 출력 shape 검증: 배치 크기=2인 입력에 대해 (2,) shape의 토큰 인덱스 텐서가 반환되어야 함. NaN이 출력에 영향을 주지 않아야 한다.

        # If all are NaN
        logits_all_nan = torch.full((1, 5), float("nan"))  # [한국어] 극단적 케이스: shape=(1, 5)의 텐서를 모두 NaN으로 채움. torch.full은 지정한 값으로 텐서를 초기화한다. 모든 logit이 NaN이면 -inf 대체 후 all-filtered 상태가 되므로 복구 경로가 작동해야 한다.
        temperatures_nan = torch.tensor([1.0])  # [한국어] 단일 시퀀스에 대한 temperature=1.0.
        tokens = self.sampler(logits_all_nan, temperatures=temperatures_nan)  # [한국어] 모든 logit이 NaN인 상황에서의 Sampler 호출. NaN→-inf 변환 후 all-filtered 복구 메커니즘이 작동해 유효한 토큰이 반환되어야 한다.
        assert 0 <= tokens.item() < 5  # [한국어] 복구 후 반환된 토큰이 vocab 범위(0~4) 내에 있어야 함. 무한 루프, 예외, 범위 외 인덱스가 발생하면 NaN 처리 + 복구 경로 구현에 버그가 있다.

    def test_input_validation(self):
        """Test input validation."""
        # [한국어] 검증 목적: logits 배치 크기(2)와 temperatures 크기(3)가 불일치할 때
        # Sampler가 명확한 예외(ValueError 또는 RuntimeError)를 발생시키는지 검증한다.
        # 입력 검증의 중요성: 배치 크기 불일치가 조용히 처리되면 잘못된 파라미터가
        # 잘못된 시퀀스에 적용되어 예측 불가능한 결과를 낳을 수 있다.
        # 따라서 명시적 예외로 사용자에게 오류를 알려야 한다.
        # 테스트 시나리오: logits.shape=(2,10), temperatures.shape=(3,) → 배치 크기 불일치
        # 기대 결과: ValueError 또는 RuntimeError 발생.

        logits = torch.randn(2, 10)  # [한국어] 입력 logits: shape=(2, 10), 배치 크기=2, vocab_size=10. torch.randn으로 표준 정규 분포에서 랜덤 초기화.
        temperatures = torch.randn(3)  # Mismatch size  # [한국어] 배치 크기 불일치하는 temperatures: shape=(3,). logits의 배치 크기(2)와 temperatures의 크기(3)가 달라 시퀀스별 파라미터 매핑이 불가능한 상황.

        # Expect runtime error due to broadcasting failure or manual check
        with pytest.raises((ValueError, RuntimeError)):  # [한국어] pytest.raises 컨텍스트 매니저: 이 블록 내에서 ValueError 또는 RuntimeError 중 하나가 반드시 발생해야 테스트가 통과. 예외가 발생하지 않으면 실패. 두 예외 타입을 허용하는 이유는 PyTorch 브로드캐스팅 실패(RuntimeError)나 Sampler 자체 검증(ValueError) 중 어느 경로든 수용하기 위해서다.
            self.sampler(logits, temperatures=temperatures)  # [한국어] 배치 크기 불일치 입력으로 Sampler 호출 — 예외가 발생해야 정상. 예외 없이 반환되면 잘못된 파라미터 매핑이 조용히 허용되는 버그를 의미한다.


class TestMirostat:
    """Tests for Mirostat samplers."""
    # [한국어] 이 클래스는 Mirostat V1, V2 adaptive 샘플러의 기본 동작을 검증한다.
    # Mirostat 알고리즘(Basu et al. 2020)은 생성 텍스트의 perplexity를 목표값(tau)에
    # 근접하게 유지하면서 adaptive하게 샘플링 범위를 조절한다.
    # V1은 surprisal 기반으로 top-k를 동적 조절하고, V2는 매 스텝 mu 상태를 업데이트해
    # 더 안정적인 perplexity 제어를 제공한다. mini-vLLM의 메인 추론 파이프라인(InferenceExecutor)에는
    # 현재 연결되어 있지 않으며(미연결 상태), 독립 샘플러로 테스트된다.

    def test_mirostat_v1(self):
        # [한국어] 검증 목적: Mirostat V1 샘플러가 5회 연속 호출에서 (1) 크래시 없이
        # 동작하고, (2) 반환 토큰의 shape가 (1,)이며, (3) 토큰 인덱스가 유효한
        # vocab 범위(0~99) 내에 있는지 검증한다.
        # Mirostat V1 동작 원리:
        #   - target_perplexity(tau)=3.0 설정 → 목표 정보량 H=log(tau) 계산
        #   - 매 스텝 logits에서 surprisal(-log p_i)이 mu 이하인 토큰만 허용
        #   - 선택된 토큰의 실제 surprisal로 mu를 업데이트
        # 테스트 시나리오: vocab_size=100, 랜덤 logits, 5회 연속 샘플링
        # 기대 결과: 매 반복 token.shape==(1,), 0<=token.item()<100.

        logits = torch.randn(1, 100)  # [한국어] 입력 logits: shape=(1, 100), batch=1, vocab_size=100. torch.randn으로 표준 정규 분포에서 랜덤 초기화. Mirostat는 다양한 분포에서 작동해야 하므로 랜덤 logits 사용.
        sampler = MirostatSampler(target_perplexity=3.0)  # [한국어] Mirostat V1 샘플러 인스턴스 생성. target_perplexity(tau)=3.0: 목표 perplexity. 낮을수록 좁은 분포(집중), 높을수록 넓은 분포(다양). 초기 mu = 2*log(tau) 로 설정된다.
        for _ in range(5):  # [한국어] 5회 연속 호출 — Mirostat는 내부 mu 상태를 매 스텝 업데이트하므로 단일 호출이 아닌 연속 호출로 상태 전이가 안정적인지 검증. mu가 발산하거나 크래시가 발생하지 않아야 한다.
            token = sampler(logits)  # [한국어] V1 Mirostat 샘플링 실행. 내부적으로 softmax → surprisal 계산 → mu 임계 필터 → multinomial → mu 상태 업데이트.
            assert token.shape == (1,)  # [한국어] 출력 shape 검증: batch=1 입력에 대해 (1,) shape의 토큰 인덱스 텐서 반환. (batch, vocab)이 아닌 (batch,) shape가 나와야 한다.
            assert 0 <= token.item() < 100  # [한국어] 토큰 인덱스 범위 검증: vocab_size=100이므로 0~99 범위 내에 있어야 함. 범위 외 값은 내부 argmax/multinomial 구현 오류를 의미한다.

    def test_mirostat_v2(self):
        # [한국어] 검증 목적: Mirostat V2 샘플러가 5회 연속 호출에서 V1과 동일하게
        # 정상 동작하는지 검증한다.
        # Mirostat V2 동작 원리 (V1 대비 차이점):
        #   - V1: surprisal ≤ mu인 토큰 집합으로 top-k를 동적 조절
        #   - V2: 매 스텝 mu를 eta * (token_surprisal - target_surprisal) 만큼 업데이트
        #         → V1보다 mu가 더 안정적으로 수렴 (적응 속도 eta 파라미터 추가)
        # 테스트 시나리오: vocab_size=100, 랜덤 logits, 5회 연속 샘플링
        # 기대 결과: 매 반복 token.shape==(1,), 0<=token.item()<100.

        logits = torch.randn(1, 100)  # [한국어] 입력 logits: shape=(1, 100). V1 테스트와 동일한 설정으로 V1/V2 비교 기반을 통일. 같은 입력으로 두 알고리즘의 기본 동작을 검증.
        sampler = MirostatV2Sampler(target_perplexity=3.0)  # [한국어] Mirostat V2 샘플러 인스턴스 생성. target_perplexity(tau)=3.0: V1과 동일한 목표 perplexity. V2는 eta(학습률) 파라미터도 가지며, 기본값이 사용된다.
        for _ in range(5):  # [한국어] 5회 연속 호출 — V2의 mu 업데이트 메커니즘이 안정적으로 수렴하는지 확인. V2는 V1보다 mu 변화가 매끄러워야 한다.
            token = sampler(logits)  # [한국어] V2 Mirostat 샘플링 실행. 내부적으로 softmax → 각 토큰의 surprisal 계산 → mu 기반 필터 → multinomial 선택 → 선택된 토큰의 surprisal로 mu 갱신.
            assert token.shape == (1,)  # [한국어] 출력 shape 검증: (1,) — V1과 동일한 출력 형상이어야 한다.
            assert 0 <= token.item() < 100  # [한국어] 토큰 인덱스 범위 검증: 0~99 내에 있어야 함. V2의 mu 업데이트가 과도해 필터링이 너무 엄격해지거나 느슨해져도 유효한 인덱스가 반환되어야 한다.


if __name__ == "__main__":
    pytest.main([__file__])  # [한국어] 이 파일을 직접 실행할 때 pytest로 현재 파일의 모든 테스트를 실행. `python test_sampler.py`로 실행 시 진입점. 일반적으로는 `pytest tests/`로 실행하므로 이 블록은 개발 편의용이다.
