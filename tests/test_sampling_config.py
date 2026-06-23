"""Tests for SamplingConfig dataclass.

This module tests the SamplingConfig class which configures
text generation sampling parameters.
"""

# [한국어] SamplingConfig 데이터클래스의 동작을 검증하는 테스트 모듈 (test_sampling_config.py)
#
# === 파일의 역할 ===
# 이 파일은 minivllm.sampling.config.SamplingConfig 데이터클래스의 올바른 동작을
# pytest 기반으로 검증한다. 기본값 초기화, 파라미터 유효성 검사(ValueError 발생 여부),
# 커스텀 값 생성 및 mutable 특성까지 SamplingConfig의 전체 공개 계약(public contract)을
# 커버한다. SamplingConfig는 Sampler에 전달되어 logits → token 변환 파이프라인의
# 각 단계(penalties, temperature, top_k, top_p, min_p, typical_p 등)를 제어하는
# 핵심 설정 객체이므로, 잘못된 파라미터가 조용히 통과되는 것을 방지하는 게이트 역할을 한다.
#
# === 전체 아키텍처에서의 위치 ===
# mini-vLLM의 샘플링 서브시스템(minivllm/sampling/)은 Sampler, SamplingConfig,
# functional 유틸리티(top_k/top_p/min_p/temperature 필터링 함수)로 구성된다.
# 이 테스트 파일은 그 중 SamplingConfig 계층만 격리 검증한다. 실행 흐름 관점에서는
# 사용자 요청 → LLMEngine → Scheduler → InferenceExecutor → Sampler → SamplingConfig
# 경로의 말단 설정 객체를 테스트하는 것으로, 모델 forward나 KV 캐시에 의존하지 않아
# 외부 HW(GPU/NPU) 없이 CPU 환경에서 단독 실행 가능하다.
# 호출 체인: pytest runner → [이 파일의 TestXxx 클래스] → SamplingConfig.__init__() →
# __post_init__()의 파라미터 유효성 검사 로직
#
# === 타 모듈과의 연결 ===
# 의존 모듈: minivllm.sampling.config (SamplingConfig 정의) — 이 파일이 직접 임포트하는
# 유일한 프로젝트 코드이다. pytest 외에 추가 외부 의존성은 없다.
# 이 파일이 검증하는 SamplingConfig는 minivllm/sampling/sampler.py의 Sampler 클래스가
# 소비하며, sampling/functional.py의 각 필터링 함수에 파라미터를 전달한다.
# 또한 minivllm/sampling_params.py의 SamplingParams(사용자 공개 인터페이스)가 내부적으로
# SamplingConfig로 변환되어 Sampler에 넘겨지므로, 두 클래스의 필드 집합이 긴밀히 대응된다.
# 데이터 흐름: 이 테스트 파일은 쓰기 전용(테스트 중 config 객체를 만들고 검사하며, 엔진으로
# 전달하지는 않는다) — 외부로의 데이터 흐름은 없다.
#
# === 주요 함수/구조체 요약 ===
# TestSamplingConfigDefaults.test_default_values: 인자 없이 생성한 SamplingConfig의
#   모든 필드가 문서화된 기본값(temperature=1.0, top_k=-1, top_p=1.0 등)을 갖는지 확인.
# TestSamplingConfigValidation.*: 각 파라미터의 범위 위반 시 ValueError가 올바른
#   에러 메시지와 함께 발생하는지, 반대로 경계 값(boundary value)은 통과하는지 검증.
# TestSamplingConfigCreation.test_custom_values: 모든 파라미터를 동시에 커스텀 값으로
#   지정했을 때 각 필드가 정확히 저장되는지 확인.
# TestSamplingConfigCreation.test_partial_custom_values: 일부 파라미터만 지정 시
#   나머지 필드가 기본값으로 채워지는 dataclass 동작 검증.
# TestSamplingConfigModification.test_config_is_mutable: SamplingConfig가 frozen=False
#   mutable dataclass임을 확인 — 생성 후 필드를 직접 수정할 수 있어야 한다.

import pytest  # [한국어] pytest 프레임워크 임포트 — raises, parametrize 등 테스트 유틸리티 제공

from minivllm.sampling.config import SamplingConfig  # [한국어] 검증 대상 SamplingConfig 클래스 임포트 — minivllm/sampling/config.py에 정의된 dataclass


class TestSamplingConfigDefaults:
    """Tests for SamplingConfig default values."""

    # [한국어] 기본값 검증 테스트 클래스.
    # SamplingConfig()를 인자 없이 생성했을 때 각 파라미터가 규격화된 기본값을 갖는지 확인한다.
    # 기본값은 "아무 필터링도 하지 않는 중립 상태"를 의미하므로, 이 테스트가 실패하면
    # 사용자 코드가 명시적으로 파라미터를 지정하지 않았을 때 의도치 않은 샘플링 동작이 발생한다.

    # [한국어]
    # test_default_values - 인자 없이 생성한 SamplingConfig의 모든 필드 기본값 검증
    #
    # 시나리오: SamplingConfig()를 파라미터 없이 인스턴스화한다.
    # 기대 결과: 각 필드가 아래의 "비활성화(중립)" 기본값을 가져야 한다.
    #   - temperature=1.0  : logits를 1.0으로 나누므로 실질적으로 변형 없음
    #   - top_k=-1         : -1은 비활성화 센티널 값 (어떤 토큰도 제외하지 않음)
    #   - top_p=1.0        : 전체 확률 질량을 허용 (nucleus 필터링 없음)
    #   - min_p=0.0        : 최소 확률 임계값 없음 (어떤 토큰도 제거하지 않음)
    #   - typical_p=1.0    : 엔트로피 기반 필터링 없음
    #   - repetition_penalty=1.0 : 1.0으로 나누므로 페널티 없음
    #   - frequency_penalty=0.0  : 빈도 페널티 없음
    #   - presence_penalty=0.0   : 존재 여부 페널티 없음
    #   - avoid_top_k=0    : 0은 비활성화 센티널 값 (상위 토큰 강제 제외 없음)
    #   - seed=None        : 재현성 시드 미설정 (매번 다른 결과 가능)
    def test_default_values(self):
        """Test that default values are set correctly."""
        config = SamplingConfig()  # [한국어] 파라미터 없이 SamplingConfig 인스턴스 생성 — dataclass 기본값이 적용되어야 함

        assert config.temperature == 1.0  # [한국어] temperature 기본값 검증 — 1.0은 logits를 그대로 통과시키는 중립값 (softmax 입력에 변형 없음)
        assert config.top_k == -1  # [한국어] top_k 기본값 검증 — -1은 비활성화 센티널. Sampler는 이 값을 보고 top_k 필터링을 건너뜀
        assert config.top_p == 1.0  # [한국어] top_p 기본값 검증 — 1.0은 누적 확률 100%를 허용하므로 nucleus sampling 비활성화와 동일
        assert config.min_p == 0.0  # [한국어] min_p 기본값 검증 — 0.0은 최고 확률의 0% 이상을 허용하므로 실질적으로 필터 없음
        assert config.typical_p == 1.0  # [한국어] typical_p 기본값 검증 — 1.0은 전체 엔트로피 범위를 허용하므로 typical sampling 비활성화와 동일
        assert config.repetition_penalty == 1.0  # [한국어] repetition_penalty 기본값 검증 — 1.0으로 나누면 logit 변화 없음 (페널티 비활성화)
        assert config.frequency_penalty == 0.0  # [한국어] frequency_penalty 기본값 검증 — 0.0은 등장 빈도에 곱해지는 계수가 0이므로 페널티 없음
        assert config.presence_penalty == 0.0  # [한국어] presence_penalty 기본값 검증 — 0.0은 등장 여부 페널티가 없음을 의미
        assert config.avoid_top_k == 0  # [한국어] avoid_top_k 기본값 검증 — 0은 비활성화 센티널. 상위 k개 토큰을 강제 제외하지 않음
        assert config.seed is None  # [한국어] seed 기본값 검증 — None이면 재현성 없이 매번 다른 샘플링 결과가 나올 수 있음


class TestSamplingConfigValidation:
    """Tests for SamplingConfig validation."""

    # [한국어] 파라미터 유효성 검사 테스트 클래스.
    # SamplingConfig의 __post_init__() 또는 __init__()에서 수행되는 입력 범위 검사가
    # 올바르게 동작하는지 확인한다. 각 파라미터에 대해 (a) 유효한 경계 값이 통과하는지,
    # (b) 범위 위반 시 올바른 에러 메시지를 가진 ValueError가 발생하는지를 쌍으로 검증한다.
    # 이 테스트가 실패한다면 사용자가 잘못된 파라미터를 지정했을 때 아무 오류 없이
    # 수학적으로 정의되지 않는 샘플링 연산이 수행되어 NaN/Inf나 예측 불가능한 출력이 발생한다.

    # [한국어]
    # test_valid_temperature - 유효한 temperature 경계값들이 예외 없이 생성되는지 검증
    #
    # 시나리오: temperature를 0.0(greedy 경계), 0.5(저온 샘플링), 1.0(기본값),
    #   2.0(고온 샘플링), 100.0(극단적 고온)으로 각각 생성한다.
    # 기대 결과: 모든 값에서 ValueError 없이 인스턴스가 생성되어야 한다.
    #   temperature=0.0은 argmax(greedy decoding)에 해당하는 특수 경계값이므로
    #   반드시 허용되어야 한다.
    def test_valid_temperature(self):
        """Test valid temperature values."""
        # Valid temperatures
        SamplingConfig(temperature=0.0)  # [한국어] 경계값 0.0 검증 — greedy decoding(argmax)에 해당하는 특수 케이스. Sampler는 temperature==0.0을 감지해 argmax 경로로 분기
        SamplingConfig(temperature=0.5)  # [한국어] 저온 샘플링 검증 — 0.5로 나누면 logits 차이가 증폭되어 고확률 토큰에 더 집중하는 분포가 됨
        SamplingConfig(temperature=1.0)  # [한국어] 기본값(중립) 검증 — 1.0으로 나누면 logits 변형 없음
        SamplingConfig(temperature=2.0)  # [한국어] 고온 샘플링 검증 — 2.0으로 나누면 logits 차이가 희석되어 더 균등한 분포가 됨
        SamplingConfig(temperature=100.0)  # [한국어] 극단적 고온 검증 — 100으로 나누면 거의 균등 분포에 가까워짐. 유효한 양수값이므로 허용되어야 함

    # [한국어]
    # test_negative_temperature_raises - 음수 temperature에 대해 ValueError가 발생하는지 검증
    #
    # 시나리오: temperature=-0.1(작은 음수), temperature=-1.0(정수 음수)으로 각각 생성 시도한다.
    # 기대 결과: 두 경우 모두 "temperature must be non-negative" 메시지를 포함한 ValueError가
    #   발생해야 한다. temperature가 음수이면 softmax 계산에서 원래 낮은 logit의 토큰이
    #   높은 확률을 갖는 수학적으로 무의미한 역전이 발생하므로, 조기에 거부해야 한다.
    def test_negative_temperature_raises(self):
        """Test that negative temperature raises ValueError."""
        with pytest.raises(ValueError, match="temperature must be non-negative"):  # [한국어] ValueError 발생 및 메시지 패턴 검사 — match는 정규식으로 에러 메시지를 검색
            SamplingConfig(temperature=-0.1)  # [한국어] 작은 음수(-0.1) 입력 — 음수이므로 ValueError가 발생해야 함
        with pytest.raises(ValueError, match="temperature must be non-negative"):  # [한국어] 두 번째 음수 케이스도 동일한 에러 경로임을 확인
            SamplingConfig(temperature=-1.0)  # [한국어] 정수 수준 음수(-1.0) 입력 — 값의 크기와 무관하게 음수면 항상 거부

    # [한국어]
    # test_valid_top_k - 유효한 top_k 값들이 예외 없이 생성되는지 검증
    #
    # 시나리오: top_k를 -1(비활성화), 0(경계), 1(최소 활성화 값), 100(일반 사용값)으로
    #   각각 생성한다.
    # 기대 결과: 모든 값에서 ValueError 없이 인스턴스가 생성되어야 한다.
    #   top_k=-1은 비활성화 센티널, top_k=0은 허용 경계, top_k>=1은 실제 필터링 동작.
    def test_valid_top_k(self):
        """Test valid top_k values."""
        SamplingConfig(top_k=-1)  # Disabled  # [한국어] 비활성화 센티널값 -1 검증 — Sampler는 top_k==-1이면 top_k 필터링 단계를 건너뜀
        SamplingConfig(top_k=0)  # [한국어] 경계값 0 검증 — 0 이상은 유효한 값으로 허용. top_k=0의 의미는 구현에 따라 다르나 유효 범위에 포함됨
        SamplingConfig(top_k=1)  # [한국어] 최소 활성화값 1 검증 — top_k=1이면 argmax와 동일한 효과 (1개 토큰만 허용)
        SamplingConfig(top_k=100)  # [한국어] 일반 사용값 100 검증 — 상위 100개 토큰만 남기는 표준적인 top_k 사용 예

    # [한국어]
    # test_too_negative_top_k_raises - top_k < -1인 값에 대해 ValueError가 발생하는지 검증
    #
    # 시나리오: top_k=-2(최소 위반값), top_k=-10(더 큰 음수)으로 각각 생성 시도한다.
    # 기대 결과: 두 경우 모두 "top_k must be -1" 메시지를 포함한 ValueError가 발생해야 한다.
    #   -1만 비활성화 센티널로 예약되어 있고, -2 이하는 유효한 의미가 없는 값이므로 거부한다.
    def test_too_negative_top_k_raises(self):
        """Test that top_k < -1 raises ValueError."""
        with pytest.raises(ValueError, match="top_k must be -1"):  # [한국어] top_k < -1 위반 시 ValueError 발생 검사 — -1만 비활성화 센티널로 허용되고 -2 이하는 정의되지 않은 값
            SamplingConfig(top_k=-2)  # [한국어] 최소 위반값 -2 입력 — -1 바로 아래값으로 경계 테스트
        with pytest.raises(ValueError, match="top_k must be -1"):  # [한국어] 더 큰 음수도 동일한 에러 경로임을 확인
            SamplingConfig(top_k=-10)  # [한국어] 더 큰 음수 -10 입력 — 값의 크기와 무관하게 -2 이하는 모두 거부

    # [한국어]
    # test_valid_top_p - 유효한 top_p 값들이 예외 없이 생성되는지 검증
    #
    # 시나리오: top_p를 0.0(최솟값 경계), 0.5(일반 nucleus sampling 값), 1.0(비활성화 경계)으로
    #   각각 생성한다.
    # 기대 결과: 모든 값에서 ValueError 없이 인스턴스가 생성되어야 한다.
    #   top_p는 0.0~1.0 범위만 허용하며, 1.0은 "전체 질량 허용 = 필터링 없음"을 의미한다.
    def test_valid_top_p(self):
        """Test valid top_p values."""
        SamplingConfig(top_p=0.0)  # [한국어] 최솟값 경계 0.0 검증 — 누적 확률 0% 이상을 허용. 극단적이지만 유효 범위 경계값
        SamplingConfig(top_p=0.5)  # [한국어] 일반 nucleus sampling 값 검증 — 누적 확률 상위 50%를 커버하는 토큰만 허용
        SamplingConfig(top_p=1.0)  # [한국어] 비활성화 경계값 1.0 검증 — 전체 질량(100%)을 허용하므로 nucleus filtering이 동작하지 않음

    # [한국어]
    # test_invalid_top_p_raises - 범위 위반 top_p에 대해 ValueError가 발생하는지 검증
    #
    # 시나리오: top_p=-0.1(음수 위반), top_p=1.1(상한 초과)으로 각각 생성 시도한다.
    # 기대 결과: 두 경우 모두 "top_p must be between 0.0 and 1.0" 메시지를 포함한
    #   ValueError가 발생해야 한다. top_p는 확률 질량의 비율이므로 [0, 1] 범위를 벗어나면
    #   수학적으로 유효하지 않다.
    def test_invalid_top_p_raises(self):
        """Test that invalid top_p raises ValueError."""
        with pytest.raises(ValueError, match="top_p must be between 0.0 and 1.0"):  # [한국어] top_p 하한 위반 시 ValueError 검사 — 확률값이 음수가 될 수 없음
            SamplingConfig(top_p=-0.1)  # [한국어] 음수 top_p 입력(-0.1) — 확률의 합이 음수 비율로 설정되는 무의미한 값
        with pytest.raises(ValueError, match="top_p must be between 0.0 and 1.0"):  # [한국어] top_p 상한 위반 시 ValueError 검사 — 확률 질량 합은 1.0을 초과할 수 없음
            SamplingConfig(top_p=1.1)  # [한국어] 상한 초과 top_p 입력(1.1) — 전체 확률 질량(1.0)을 초과하는 비율은 의미가 없음

    # [한국어]
    # test_valid_min_p - 유효한 min_p 값들이 예외 없이 생성되는지 검증
    #
    # 시나리오: min_p를 0.0(비활성화 경계), 0.05(실용적 사용값), 1.0(최대 경계)으로
    #   각각 생성한다.
    # 기대 결과: 모든 값에서 ValueError 없이 인스턴스가 생성되어야 한다.
    #   min_p=0.0은 필터링 없음, min_p=1.0은 최고 확률 토큰만 허용하는 극단값.
    def test_valid_min_p(self):
        """Test valid min_p values."""
        SamplingConfig(min_p=0.0)  # [한국어] 비활성화 경계값 0.0 검증 — 최고 확률의 0% 이상을 허용 = 모든 토큰 허용 = 필터링 없음
        SamplingConfig(min_p=0.05)  # [한국어] 실용적 사용값 0.05 검증 — 최고 확률 토큰의 5% 미만 확률을 가진 토큰을 제거하는 일반적 설정
        SamplingConfig(min_p=1.0)  # [한국어] 최대 경계값 1.0 검증 — 최고 확률의 100% 이상이어야 하므로 사실상 최고 확률 토큰 하나만 통과

    # [한국어]
    # test_invalid_min_p_raises - 범위 위반 min_p에 대해 ValueError가 발생하는지 검증
    #
    # 시나리오: min_p=-0.1(음수 위반), min_p=1.1(상한 초과)으로 각각 생성 시도한다.
    # 기대 결과: 두 경우 모두 "min_p must be between 0.0 and 1.0" 메시지를 포함한
    #   ValueError가 발생해야 한다. min_p는 최고 확률에 대한 비율이므로 [0, 1] 범위만 유효하다.
    def test_invalid_min_p_raises(self):
        """Test that invalid min_p raises ValueError."""
        with pytest.raises(ValueError, match="min_p must be between 0.0 and 1.0"):  # [한국어] min_p 하한 위반 시 ValueError 검사 — 음수 비율은 확률 필터링에서 의미가 없음
            SamplingConfig(min_p=-0.1)  # [한국어] 음수 min_p 입력(-0.1) — 최고 확률의 음수 비율이라는 수학적으로 무의미한 값
        with pytest.raises(ValueError, match="min_p must be between 0.0 and 1.0"):  # [한국어] min_p 상한 초과 시 ValueError 검사 — 1.0 초과는 항상 모든 토큰을 필터링해 버리는 극단값
            SamplingConfig(min_p=1.1)  # [한국어] 상한 초과 min_p 입력(1.1) — 최고 확률의 110% 이상이어야 한다는 조건은 어떤 토큰도 만족 못함

    # [한국어]
    # test_valid_typical_p - 유효한 typical_p 값들이 예외 없이 생성되는지 검증
    #
    # 시나리오: typical_p를 0.1(작은 양수), 1.0(기본값/비활성화 경계), 2.0(1 초과 양수)으로
    #   각각 생성한다.
    # 기대 결과: 모든 값에서 ValueError 없이 인스턴스가 생성되어야 한다.
    #   typical_p는 top_p/min_p와 달리 1.0 초과도 허용한다. 0보다 큰 양수면 유효하다.
    def test_valid_typical_p(self):
        """Test valid typical_p values."""
        SamplingConfig(typical_p=0.1)  # [한국어] 작은 양수 검증 — 엔트로피 기반 전형적(typical) 토큰 중 상위 10%만 허용하는 강한 필터링
        SamplingConfig(typical_p=1.0)  # [한국어] 기본값/비활성화 경계 1.0 검증 — 전체 전형적 토큰 범위를 허용하므로 typical sampling 비활성화와 동일
        SamplingConfig(typical_p=2.0)  # [한국어] 1 초과 양수 2.0 검증 — typical_p는 top_p와 달리 확률 질량이 아닌 엔트로피 기준이므로 1.0 초과도 유효

    # [한국어]
    # test_invalid_typical_p_raises - 0 이하 typical_p에 대해 ValueError가 발생하는지 검증
    #
    # 시나리오: typical_p=0.0(제로 경계), typical_p=-1.0(음수)으로 각각 생성 시도한다.
    # 기대 결과: 두 경우 모두 "typical_p must be positive" 메시지를 포함한 ValueError가
    #   발생해야 한다. typical_p는 반드시 양수(strictly positive)여야 하며, 0.0은
    #   엔트로피 계산에서 분모로 사용될 수 있어 허용하지 않는다.
    def test_invalid_typical_p_raises(self):
        """Test that non-positive typical_p raises ValueError."""
        with pytest.raises(ValueError, match="typical_p must be positive"):  # [한국어] typical_p=0.0 거부 검사 — 0.0은 "strictly positive" 제약에 위배
            SamplingConfig(typical_p=0.0)  # [한국어] 제로 경계값 입력 — typical_p는 0을 포함하지 않는 양수 집합만 허용. 0이면 엔트로피 스케일링에서 0으로 나누는 문제 발생 가능
        with pytest.raises(ValueError, match="typical_p must be positive"):  # [한국어] 음수 typical_p 거부 검사
            SamplingConfig(typical_p=-1.0)  # [한국어] 음수 입력 -1.0 — 엔트로피 기반 필터링에서 음수 범위는 수학적으로 정의되지 않음

    # [한국어]
    # test_valid_avoid_top_k - 유효한 avoid_top_k 값들이 예외 없이 생성되는지 검증
    #
    # 시나리오: avoid_top_k를 0(비활성화), 1(최소 활성화), 10(일반 사용값)으로 각각 생성한다.
    # 기대 결과: 모든 값에서 ValueError 없이 인스턴스가 생성되어야 한다.
    #   avoid_top_k=0은 비활성화 센티널, 1 이상은 상위 k개 토큰을 강제 제외하는 역 top_k 동작.
    def test_valid_avoid_top_k(self):
        """Test valid avoid_top_k values."""
        SamplingConfig(avoid_top_k=0)  # Disabled  # [한국어] 비활성화 센티널 0 검증 — Sampler는 avoid_top_k==0이면 역 top_k 필터링 단계를 건너뜀
        SamplingConfig(avoid_top_k=1)  # [한국어] 최소 활성화값 1 검증 — 가장 높은 확률 토큰 1개를 강제 제외 (창의적 생성에 활용)
        SamplingConfig(avoid_top_k=10)  # [한국어] 일반 사용값 10 검증 — 상위 10개 고확률 토큰을 강제 배제하여 다양성을 높이는 사용 패턴

    # [한국어]
    # test_negative_avoid_top_k_raises - 음수 avoid_top_k에 대해 ValueError가 발생하는지 검증
    #
    # 시나리오: avoid_top_k=-1(최소 음수)로 생성 시도한다.
    # 기대 결과: "avoid_top_k must be non-negative" 메시지를 포함한 ValueError가 발생해야 한다.
    #   avoid_top_k는 제외할 토큰의 개수를 나타내므로 음수는 의미가 없다.
    def test_negative_avoid_top_k_raises(self):
        """Test that negative avoid_top_k raises ValueError."""
        with pytest.raises(ValueError, match="avoid_top_k must be non-negative"):  # [한국어] 음수 avoid_top_k 거부 검사 — 제외할 토큰 개수는 0 이상의 정수여야 함
            SamplingConfig(avoid_top_k=-1)  # [한국어] 최소 음수값 -1 입력 — 음수 개수는 "제외" 개념과 양립하지 않으므로 반드시 거부해야 함


class TestSamplingConfigCreation:
    """Tests for creating SamplingConfig with various parameters."""

    # [한국어] 다양한 파라미터 조합으로 SamplingConfig 생성 시 필드 저장 정확성을 검증하는 테스트 클래스.
    # 유효성 검사(TestSamplingConfigValidation)와 분리하여 "값이 거부되지 않고 올바르게 저장되는가"
    # 에 집중한다. dataclass의 __init__이 각 필드를 인자에서 올바르게 대입하는지,
    # 지정하지 않은 필드는 기본값을 유지하는지를 검증한다.

    # [한국어]
    # test_custom_values - 모든 파라미터를 커스텀 값으로 지정했을 때 각 필드가 정확히 저장되는지 검증
    #
    # 시나리오: 10개 파라미터 모두를 기본값과 다른 유효한 커스텀 값으로 동시에 지정한다.
    # 기대 결과: 각 필드가 지정한 값 그대로 저장되어야 한다. dataclass의 __init__이
    #   모든 파라미터를 올바른 필드에 매핑하는지 확인한다. seed=42는 재현성 보장을
    #   위한 고정 시드 사용 시나리오를 대표한다.
    def test_custom_values(self):
        """Test creating config with custom values."""
        config = SamplingConfig(  # [한국어] 모든 파라미터를 커스텀 값으로 지정하여 SamplingConfig 인스턴스 생성
            temperature=0.7,  # [한국어] 저온 샘플링값 — 0.7은 창의적이지만 일관성 있는 생성에 자주 쓰이는 값
            top_k=50,  # [한국어] 상위 50개 토큰만 허용 — vLLM, OpenAI 등에서 자주 사용되는 top_k 설정
            top_p=0.9,  # [한국어] 누적 확률 90% 커버 nucleus sampling — temperature=0.7과 조합하여 품질/다양성 균형
            min_p=0.05,  # [한국어] 최고 확률의 5% 미만 토큰 제거 — 극히 낮은 확률 토큰의 노이즈를 제거
            typical_p=0.5,  # [한국어] 엔트로피 기준 상위 50% 전형적 토큰만 허용
            repetition_penalty=1.1,  # [한국어] 기존 토큰 logit을 1.1로 나눔 — 반복 억제를 위한 소폭 페널티
            frequency_penalty=0.5,  # [한국어] 등장 빈도에 0.5 비례 페널티 — 자주 등장한 토큰일수록 확률 감소
            presence_penalty=0.3,  # [한국어] 등장 여부에 0.3 페널티 — 이미 한 번이라도 등장한 토큰의 확률 감소
            avoid_top_k=5,  # [한국어] 가장 높은 확률 상위 5개 토큰을 강제 제외 — 예측 가능한 토큰을 피하는 설정
            seed=42,  # [한국어] 재현성 시드 42 설정 — 동일 입력에서 항상 같은 토큰이 샘플링됨을 보장
        )

        assert config.temperature == 0.7  # [한국어] temperature 필드 저장 확인 — 0.7이 그대로 저장되어야 함
        assert config.top_k == 50  # [한국어] top_k 필드 저장 확인 — 50이 그대로 저장되어야 함
        assert config.top_p == 0.9  # [한국어] top_p 필드 저장 확인 — 0.9가 그대로 저장되어야 함
        assert config.min_p == 0.05  # [한국어] min_p 필드 저장 확인 — 0.05가 그대로 저장되어야 함
        assert config.typical_p == 0.5  # [한국어] typical_p 필드 저장 확인 — 0.5가 그대로 저장되어야 함
        assert config.repetition_penalty == 1.1  # [한국어] repetition_penalty 필드 저장 확인 — 1.1이 그대로 저장되어야 함
        assert config.frequency_penalty == 0.5  # [한국어] frequency_penalty 필드 저장 확인 — 0.5가 그대로 저장되어야 함
        assert config.presence_penalty == 0.3  # [한국어] presence_penalty 필드 저장 확인 — 0.3이 그대로 저장되어야 함
        assert config.avoid_top_k == 5  # [한국어] avoid_top_k 필드 저장 확인 — 5가 그대로 저장되어야 함
        assert config.seed == 42  # [한국어] seed 필드 저장 확인 — 42가 그대로 저장되어야 함

    # [한국어]
    # test_partial_custom_values - 일부 파라미터만 지정 시 나머지는 기본값으로 유지되는지 검증
    #
    # 시나리오: temperature=0.5, top_k=40만 지정하고 나머지 파라미터는 지정하지 않는다.
    # 기대 결과: 지정한 두 필드는 커스텀 값을 가지고, 나머지 필드는 기본값을 유지해야 한다.
    #   이는 Python dataclass의 기본 동작이지만, 유효성 검사 코드가 기본값을 의도치 않게
    #   변경하지 않는지도 함께 확인한다.
    def test_partial_custom_values(self):
        """Test creating config with some custom values."""
        config = SamplingConfig(temperature=0.5, top_k=40)  # [한국어] 10개 파라미터 중 2개만 지정하여 부분 커스텀 생성 — 나머지 8개는 dataclass 기본값 적용

        assert config.temperature == 0.5  # [한국어] 커스텀 지정값 temperature 확인 — 0.5가 저장되어야 함
        assert config.top_k == 40  # [한국어] 커스텀 지정값 top_k 확인 — 40이 저장되어야 함
        # Rest should be defaults
        assert config.top_p == 1.0  # [한국어] 미지정 필드 top_p의 기본값 유지 확인 — 지정하지 않았으므로 1.0이어야 함
        assert config.min_p == 0.0  # [한국어] 미지정 필드 min_p의 기본값 유지 확인 — 지정하지 않았으므로 0.0이어야 함
        assert config.seed is None  # [한국어] 미지정 필드 seed의 기본값 유지 확인 — 지정하지 않았으므로 None이어야 함


class TestSamplingConfigModification:
    """Tests for SamplingConfig modification behavior."""

    # [한국어] SamplingConfig의 mutable 특성(frozen=False)을 검증하는 테스트 클래스.
    # Python dataclass는 frozen=True로 선언하면 불변 객체가 되어 생성 후 필드 수정 시
    # FrozenInstanceError가 발생한다. SamplingConfig는 frozen=False(mutable)로 설계되었으므로
    # 생성 후에도 필드를 자유롭게 수정할 수 있어야 한다. 이는 한 번 생성한 config를
    # 스텝별로 동적으로 조정하는 시나리오(예: 생성 길이에 따라 temperature를 점진적으로 낮춤)를
    # 지원하기 위해 중요하다.

    # [한국어]
    # test_config_is_mutable - 생성 후 SamplingConfig 필드를 직접 수정할 수 있는지 검증
    #
    # 시나리오: 기본값으로 생성한 config 인스턴스의 temperature와 top_k를 직접 대입으로 변경한다.
    # 기대 결과: 대입 후 해당 필드가 새로운 값을 반환해야 한다. FrozenInstanceError나
    #   AttributeError가 발생하지 않아야 한다. 이를 통해 SamplingConfig가 frozen=False
    #   mutable dataclass임을 확인한다.
    def test_config_is_mutable(self):
        """Test that config is mutable (not frozen)."""
        config = SamplingConfig()  # [한국어] 기본값으로 SamplingConfig 인스턴스 생성 — 이후 필드 수정 가능 여부를 테스트

        # Should be able to modify
        config.temperature = 0.5  # [한국어] 생성 후 temperature 필드 직접 수정 — frozen=True이면 FrozenInstanceError 발생. 성공하면 mutable임을 의미
        assert config.temperature == 0.5  # [한국어] 수정된 temperature 값 확인 — 대입한 0.5가 실제로 저장되었는지 검증

        config.top_k = 50  # [한국어] 생성 후 top_k 필드 직접 수정 — 두 번째 필드 수정으로 mutable 특성이 일관되게 적용됨을 재확인
        assert config.top_k == 50  # [한국어] 수정된 top_k 값 확인 — 대입한 50이 실제로 저장되었는지 검증


if __name__ == "__main__":
    pytest.main([__file__, "-v"])  # [한국어] 이 파일을 직접 실행할 때 pytest를 호출하여 테스트 수행 — -v(verbose) 플래그로 각 테스트 케이스 이름과 결과를 상세 출력
