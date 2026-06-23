"""
[한국어 설명] 통합 토큰 샘플러 (sampler.py)

=== 파일의 역할 ===
이 파일은 LLM 추론의 마지막 단계인 "다음 토큰 결정"을 담당하는 Sampler 클래스를 정의한다.
functional.py의 개별 순수 함수(penalties, temperature, top_k, top_p, min_p 등)를 정해진
파이프라인 순서로 조합하여 배치 단위의 토큰 샘플링을 실행한다.
이전의 분리된 샘플러 계층(GreedySampler, TopKSampler 등)을 단일 Sampler 클래스로 통합한
리팩토링된 설계이며, 상태(SamplingConfig)와 함수형 인터페이스(호출 시 오버라이드)를 모두 지원한다.

=== 전체 아키텍처에서의 위치 ===
추론 흐름 내 위치:
  InferenceExecutor.execute_batch()
    → model.forward() → logits [batch_size, vocab_size]
    → Sampler.forward(logits, temperatures=..., top_ks=..., ...)   ← 이 파일
        → functional.apply_repetition_penalty / apply_frequency_penalty / apply_presence_penalty
        → functional.apply_top_token_restriction
        → functional.apply_temperature
        → functional.apply_typical_filtering
        → functional.apply_top_k
        → functional.apply_top_p
        → functional.apply_min_p
        → (temperature=0이면) torch.argmax(greedy)
        → functional.sample_from_logits(multinomial)
    → token_ids [batch_size] → Scheduler.postprocess()

실행 컨텍스트:
  - Rank 0 메인 프로세스 전용 (샘플링은 멀티 GPU 환경에서도 Rank 0만 수행)
  - CPU/CUDA 동기 경로 (GPU 연산이지만 python 제어흐름 포함)
  - nn.Module 서브클래스이나 학습 파라미터 없음 (추론 전용)

=== 타 모듈과의 연결 ===
의존하는 모듈:
  - minivllm/sampling/functional.py: 모든 필터링/샘플링 순수 함수를 `F`로 임포트
  - minivllm/sampling/config.py: SamplingConfig 데이터클래스 (샘플링 파라미터 집합)
  - torch.nn.Module: GPU-친화적 모듈 베이스 (파라미터 없어도 to(device)/eval() 등 지원)

이 파일에 의존하는 모듈:
  - minivllm/engine/inference_executor.py: InferenceExecutor가 Sampler 인스턴스를 생성/호출
  - minivllm/sampling/__init__.py: 패키지 공개 API로 Sampler를 re-export

데이터 흐름:
  model.forward() → logits (CUDA float) → Sampler → token_ids (long)
    → Scheduler.postprocess() → Sequence.token_ids에 추가 → 완료 판정

공유 자료구조:
  - SamplingConfig: Sampler.__init__에서 self.config로 저장. forward() 호출 시 오버라이드 가능.
  - temperatures/top_ks/top_ps/min_ps: 배치 내 시퀀스별 독립 파라미터 Tensor
    (InferenceExecutor가 각 Sequence의 SamplingParams를 집계해 Tensor로 생성)

=== 주요 함수/구조체 요약 ===
Sampler(nn.Module)
  - 통합 샘플러: SamplingConfig 기반 고정 설정 + 호출 시 Tensor 오버라이드 지원
  - forward(): 8단계 파이프라인 실행 (penalties → avoid_k → temp → typical → top_k → top_p → min_p → sample)
  - temperature=0이면 multinomial 건너뛰고 argmax로 greedy 처리

GreedySampler(Sampler)
  - Sampler의 서브클래스. forward()를 argmax로 오버라이드.
  - 하위 호환성(backward compatibility)을 위해 유지됨
"""

import torch
from torch import Tensor, nn

from minivllm.sampling import functional as F  # [한국어] 순수 함수 샘플링 라이브러리 임포트 (별칭 F)
from minivllm.sampling.config import SamplingConfig  # [한국어] 샘플링 파라미터 집합 데이터클래스


class Sampler(nn.Module):
    """
    A unified sampler that supports multiple sampling strategies.

    This replaces the previous hierarchy of individual sampler classes
    (GreedySampler, TopKSampler, etc.) with a single configurable class.

    It supports both stateful usage (initialized with a config) and
    functional usage (passing parameters at call time).

    [한국어]
    Sampler - 다양한 샘플링 전략을 지원하는 통합 샘플러

    기존의 GreedySampler/TopKSampler/TopPSampler 등 분리된 계층 구조를 단일 클래스로 통합.
    두 가지 사용 패턴을 지원:
      1. 상태 기반(stateful): __init__에서 SamplingConfig를 저장, forward() 호출 시 그대로 사용
      2. 함수형 오버라이드: forward() 호출 시 temperatures/top_ks/top_ps 등 Tensor를 전달해
         배치 내 시퀀스별로 다른 파라미터를 동적으로 적용

    nn.Module 상속 이유:
      - to(device)로 디바이스 이동, eval() 모드, state_dict() 등 표준 PyTorch 인터페이스 활용
      - 학습 가능한 파라미터는 없음 (순수 추론 모듈)
    """

    def __init__(self, config: SamplingConfig | None = None):
        """
        [한국어]
        __init__ - Sampler 초기화

        @param config: 샘플링 설정. None이면 기본값 SamplingConfig()를 사용.
                       SamplingConfig의 기본값: temperature=1.0, top_k=-1(비활성),
                       top_p=1.0(비활성), min_p=0.0(비활성), penalties=0.0/1.0(비활성).

        실행 컨텍스트: LLM/InferenceExecutor 초기화 시 1회 호출 (Rank 0).
        호출 체인: InferenceExecutor.__init__() → [이 함수]
        """
        super().__init__()  # [한국어] nn.Module 초기화 (파라미터 딕셔너리, 후크 등 기반 구조 설정)
        self.config = config or SamplingConfig()
        # [한국어] config가 None이면 기본 SamplingConfig() 생성.
        # SamplingConfig의 __post_init__이 유효성 검사 수행.

    def forward(
        self,
        logits: Tensor,
        config: SamplingConfig | None = None,
        # Optional overrides for batch processing
        temperatures: Tensor | None = None,
        top_ks: Tensor | None = None,
        top_ps: Tensor | None = None,
        min_ps: Tensor | None = None,
        typical_ps: Tensor | None = None,
        avoid_top_ks: Tensor | None = None,
        prev_tokens: Tensor | None = None,
        generator: torch.Generator | None = None,
    ) -> Tensor:
        """
        Sample tokens from logits.

        Args:
            logits: [batch_size, vocab_size]
            config: Optional config to override self.config
            temperatures: Optional tensor [batch_size] to override config.temperature
            top_ks: Optional tensor [batch_size] to override config.top_k
            top_ps: Optional tensor [batch_size] to override config.top_p
            min_ps: Optional tensor [batch_size] to override config.min_p
            typical_ps: Optional tensor [batch_size] to override config.typical_p
            avoid_top_ks: Optional tensor [batch_size] to override config.avoid_top_k
            prev_tokens: Optional tensor [batch_size, seq_len] for penalties
            generator: Optional random generator

        Returns:
            sampled_tokens: [batch_size]

        [한국어]
        forward - 샘플링 파이프라인 실행 (8단계)

        @param logits: 모델 최종 출력 logits. shape=[batch_size, vocab_size],
                       dtype=float32/bfloat16, 디바이스=CUDA 또는 CPU.
                       InferenceExecutor.execute_batch()에서 전달됨.
        @param config: 이번 호출에 한해 self.config를 대체할 SamplingConfig.
                       None이면 self.config 사용.
        @param temperatures: 시퀀스별 temperature [batch_size], float.
                             None이면 cfg.temperature(스칼라) 사용.
        @param top_ks: 시퀀스별 top_k [batch_size], long.
                       None이면 cfg.top_k(스칼라) 사용.
        @param top_ps: 시퀀스별 top_p [batch_size], float.
                       None이면 cfg.top_p(스칼라) 사용.
        @param min_ps: 시퀀스별 min_p [batch_size], float.
                       None이면 cfg.min_p(스칼라) 사용.
        @param typical_ps: 시퀀스별 typical_p [batch_size], float.
                           None이면 cfg.typical_p(스칼라) 사용.
        @param avoid_top_ks: 시퀀스별 avoid_top_k [batch_size], long.
                             None이면 cfg.avoid_top_k(스칼라) 사용.
        @param prev_tokens: 이전 생성 토큰. [batch_size, seq_len] 또는 [seq_len].
                            None이면 모든 페널티 단계를 건너뜀.
        @param generator: 재현 가능한 샘플링용 난수 생성기.
        @return: 샘플링된 토큰 인덱스 [batch_size], dtype=long.
                 Scheduler.postprocess()에서 Sequence.token_ids에 추가됨.

        파이프라인 실행 순서 (vLLM 계보의 표준 순서):
          1. penalties: repetition / frequency / presence → 이전 토큰 반복 억제
          2. avoid_top_k: 상위 K 제거 (워터마킹/제약)
          3. temperature: 분포 날카로움 조정 (0이면 greedy, >1이면 다양성)
          4. typical_p: 엔트로피 기반 전형적 토큰 필터
          5. top_k: 상위 K개만 유지
          6. top_p: 누적 확률 nucleus 필터
          7. min_p: 최대 확률 기반 하한 필터
          8. 샘플링: temperature=0이면 argmax, 그 외 multinomial

        실행 컨텍스트:
          - Rank 0 메인 프로세스 전용
          - nn.Module.forward()이므로 torch.no_grad() 컨텍스트 내에서 호출됨 (추론 모드)
          - CUDA 디바이스에서 실행: logits와 동일 디바이스

        호출 체인:
          InferenceExecutor.execute_batch()
            → model.forward() → logits
            → Sampler.forward()    ← 이 함수
                → F.apply_repetition_penalty() → F.apply_frequency_penalty()
                → F.apply_presence_penalty() → F.apply_top_token_restriction()
                → F.apply_temperature() → F.apply_typical_filtering()
                → F.apply_top_k() → F.apply_top_p() → F.apply_min_p()
                → torch.argmax() 또는 F.sample_from_logits()
        """
        # [한국어] 이번 호출에 사용할 설정 결정: 인자로 전달된 config 우선, 없으면 self.config
        cfg = config or self.config

        # 1. Apply penalties (if any)
        # Note: Penalties are typically applied before other transformations
        # [한국어] 단계 1: 반복 페널티 블록.
        # prev_tokens가 있을 때만 페널티 적용 (None이면 모두 건너뜀).
        # 페널티는 temperature/filtering 이전에 적용해야
        # "이미 나온 토큰에 대한 억제"가 확률 필터링에 반영된다.
        if prev_tokens is not None:
            if cfg.repetition_penalty != 1.0:  # [한국어] 1.0이면 비활성 → 건너뜀
                logits = F.apply_repetition_penalty(
                    logits, prev_tokens, cfg.repetition_penalty
                )
                # [한국어] 반복 페널티: 이전 토큰의 logit에 배율 적용 (양수: /penalty, 음수: *penalty)
            if cfg.frequency_penalty != 0.0:  # [한국어] 0.0이면 비활성 → 건너뜀
                logits = F.apply_frequency_penalty(
                    logits, prev_tokens, cfg.frequency_penalty
                )
                # [한국어] 빈도 페널티: 등장 횟수에 비례해 logit에서 차감
            if cfg.presence_penalty != 0.0:  # [한국어] 0.0이면 비활성 → 건너뜀
                logits = F.apply_presence_penalty(
                    logits, prev_tokens, cfg.presence_penalty
                )
                # [한국어] 존재 페널티: 등장 여부만으로 logit에서 고정값 차감

        # 2. Apply Top Token Restriction (Avoid Top-K)
        # Useful for watermarking or specific constraints
        # [한국어] 단계 2: Avoid Top-K — 상위 K개 토큰 제거.
        # avoid_top_ks가 Tensor로 전달된 경우 시퀀스별 처리는 미구현이므로 건너뜀.
        avoid_k = avoid_top_ks if avoid_top_ks is not None else cfg.avoid_top_k
        # [한국어] avoid_top_ks가 배치별 Tensor인 경우 지원 미구현 (향후 TODO)
        if not isinstance(avoid_k, Tensor):
            # Per-batch tensor avoid_k not yet supported — silently skip
            # [한국어] 스칼라(int)인 경우만 처리. Tensor 타입이면 조용히 건너뜀.
            logits = F.apply_top_token_restriction(logits, avoid_k)

        # 3. Apply Temperature
        # Use provided tensor or config value
        # [한국어] 단계 3: Temperature 스케일링.
        # temperatures Tensor가 전달되면 시퀀스별 독립 온도 적용, 없으면 cfg.temperature 스칼라 사용.
        temp = temperatures if temperatures is not None else cfg.temperature
        logits = F.apply_temperature(logits, temp)  # [한국어] logits / temperature

        # 4. Apply Typical Sampling
        # [한국어] 단계 4: Typical Sampling 필터 (tau < 1.0일 때만 활성).
        # typical_p=1.0(기본)이면 F.apply_typical_filtering 내부에서 즉시 반환.
        typ_p = typical_ps if typical_ps is not None else cfg.typical_p
        logits = F.apply_typical_filtering(logits, typ_p)  # [한국어] 엔트로피 기반 전형적 토큰 유지

        # 5. Apply Top-K
        # [한국어] 단계 5: Top-K 필터 — 상위 K개만 유지, 나머지 -inf.
        # top_k=-1(기본) 또는 top_k>=vocab_size이면 비활성.
        k = top_ks if top_ks is not None else cfg.top_k
        logits = F.apply_top_k(logits, k)

        # 6. Apply Top-P
        # [한국어] 단계 6: Top-P (Nucleus) 필터 — 누적 확률 p 이내 토큰만 유지.
        # top_p=1.0(기본)이면 비활성.
        p = top_ps if top_ps is not None else cfg.top_p
        logits = F.apply_top_p(logits, p)

        # 7. Apply Min-P
        # [한국어] 단계 7: Min-P 필터 — max_prob * min_p 미만 토큰 제거.
        # min_p=0.0(기본)이면 비활성.
        mp = min_ps if min_ps is not None else cfg.min_p
        logits = F.apply_min_p(logits, mp)

        # 8. Sample
        # Greedy: temperature=0 → argmax (deterministic, no randomization)
        # [한국어] 단계 8: 최종 토큰 선택.
        # temperature=0인 경우: argmax(greedy, 결정론적) → 가장 높은 logit 토큰 선택.
        # 이 경우 multinomial 샘플링을 완전히 건너뛰어 더 빠르고 재현 가능한 결과를 낸다.
        if isinstance(temp, int | float) and temp == 0:
            return torch.argmax(logits, dim=-1)
            # [한국어] [batch_size, vocab_size] → [batch_size]: 각 시퀀스에서 최대 logit 인덱스

        # [한국어] 확률적 샘플링: softmax → multinomial로 다음 토큰 1개 무작위 선택
        # generator가 있으면 재현 가능한 샘플링 (seed 고정)
        return F.sample_from_logits(logits, generator=generator)
        # [한국어] 반환: [batch_size] dtype=long, 각 시퀀스의 다음 토큰 인덱스


# Legacy aliases for backward compatibility if needed,
# or specific factory methods can be added here.
# [한국어] 하위 호환성(backward compatibility)을 위한 레거시 별칭.
# 이전 코드에서 GreedySampler를 직접 참조하던 부분이 있을 경우를 대비해 보존.


class GreedySampler(Sampler):
    """Greedy sampler that always selects the token with highest logit.

    This is faster than using temperature=0 since it bypasses all sampling logic
    and directly uses argmax.

    [한국어]
    GreedySampler - 항상 최고 logit 토큰을 선택하는 Greedy 샘플러 (레거시 클래스)

    Sampler의 서브클래스. forward()를 단순 argmax로 오버라이드하여
    penalties/temperature/top_k/top_p 등 모든 파이프라인 단계를 건너뛰고
    가장 빠르고 결정론적인 greedy 디코딩을 수행한다.

    사용 시나리오:
      - 정확한 재현이 필요한 테스트/평가
      - 가장 확률 높은 경로만 원하는 beam search 대체 (1-beam greedy)
      - 속도 우선이고 다양성이 불필요한 추론

    레거시 존재 이유:
      - 리팩토링 이전 코드에서 GreedySampler를 직접 임포트한 경우 호환성 유지
      - temperature=0으로 Sampler를 쓰는 것과 동일하나 파이프라인 오버헤드가 없음
    """

    def forward(self, logits: Tensor, **kwargs) -> Tensor:
        """Select token with highest logit (argmax).

        Args:
            logits: [batch_size, vocab_size]
            **kwargs: Ignored (for API compatibility)

        Returns:
            Long tensor of shape [batch_size] with selected token IDs

        [한국어]
        forward - argmax로 greedy 토큰 선택

        @param logits: 모델 출력 logits [batch_size, vocab_size]
        @param **kwargs: 무시됨. Sampler.forward()와 API 호환성을 위한 자리.
        @return: [batch_size] dtype=long, 각 시퀀스의 최고 logit 토큰 인덱스.

        어떠한 필터링/샘플링 단계도 없이 dim=-1 방향 argmax만 수행.
        결정론적(deterministic): 동일 입력 → 항상 동일 출력.

        실행 컨텍스트: Rank 0. nn.Module.forward()이므로 no_grad 환경에서 호출됨.
        호출 체인: (호출자) → [이 함수] → torch.argmax() → token_ids 반환
        """
        # [한국어] torch.argmax(logits, dim=-1): [batch_size, vocab_size]에서 vocab 차원(dim=-1) argmax
        # → [batch_size] long: 각 시퀀스의 최대 logit 위치(토큰 인덱스)
        return torch.argmax(logits, dim=-1)
