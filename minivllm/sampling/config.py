"""Internal sampling configuration used by the Sampler.

[한국어 설명] 샘플러 내부 설정 데이터클래스 (config.py)

=== 파일의 역할 ===
이 파일은 Sampler(sampler.py)가 사용하는 내부 샘플링 설정을 정의하는 SamplingConfig
데이터클래스를 제공한다. 사용자 대면 SamplingParams(sampling_params.py)와 달리,
이 클래스는 Sampler 내부 파이프라인에서 직접 참조하는 완전한 파라미터 집합이다.
temperature, top_k, top_p, min_p, typical_p 같은 필터링 파라미터와 함께
repetition/frequency/presence 페널티, avoid_top_k, seed 등 고급 파라미터를 포함한다.

=== 전체 아키텍처에서의 위치 ===
파라미터 흐름:
  사용자 요청
    → SamplingParams (사용자 대면 API, sampling_params.py)
    → Sequence.__init__() (engine/sequence.py)에서 필드로 저장
    → InferenceExecutor.execute_batch()에서 각 Sequence의 SamplingParams를 읽어
       temperatures/top_ks/top_ps 등 배치 Tensor를 구성
    → Sampler.forward(logits, temperatures=..., top_ks=..., ...)

SamplingConfig의 역할:
  - Sampler.__init__()에서 기본 설정으로 저장 (self.config)
  - forward() 호출 시 temperatures Tensor가 없으면 cfg.temperature(스칼라)를 폴백으로 사용
  - 배치 Tensor 오버라이드가 제공되지 않은 파라미터는 이 config의 스칼라 값을 사용

실행 컨텍스트:
  - 순수 Python 데이터클래스 (torch 연산 없음)
  - 초기화 시점: LLM.generate() 또는 InferenceExecutor 생성 시
  - Rank 0 메인 프로세스에서 생성/사용

=== 타 모듈과의 연결 ===
의존하는 모듈:
  - dataclasses.dataclass: 자동 __init__/__repr__/__eq__ 생성

이 파일에 의존하는 모듈:
  - minivllm/sampling/sampler.py: Sampler.__init__()과 forward()에서 SamplingConfig 사용
  - minivllm/sampling/__init__.py: 패키지 공개 API로 SamplingConfig를 re-export

SamplingParams(사용자 대면) vs SamplingConfig(내부):
  SamplingParams:  temperature, top_p, top_k, min_p, max_tokens, ignore_eos
  SamplingConfig:  temperature, top_k, top_p, min_p, typical_p,
                   repetition_penalty, frequency_penalty, presence_penalty,
                   avoid_top_k, seed  ← 추가 파라미터 포함

=== 주요 함수/구조체 요약 ===
SamplingConfig (dataclass)
  - 10개 필드로 Sampler 파이프라인 전 단계를 제어
  - __post_init__: 각 필드의 유효 범위 검증 (ValueError 발생)
  - 기본값: temperature=1.0, top_k=-1(비활성), top_p=1.0(비활성),
            min_p=0.0(비활성), typical_p=1.0(비활성), 모든 페널티=비활성
"""

from dataclasses import dataclass  # [한국어] 데이터클래스 데코레이터: __init__/__repr__/__eq__ 자동 생성


@dataclass
class SamplingConfig:
    """Configuration for text generation sampling.

    This is the internal representation used by the Sampler module.
    For the user-facing API, see ``minivllm.sampling_params.SamplingParams``.

    [한국어]
    SamplingConfig - 텍스트 생성 샘플링 내부 설정 데이터클래스

    Sampler(sampler.py)가 사용하는 완전한 파라미터 집합. 사용자 대면 SamplingParams보다
    더 많은 파라미터(typical_p, repetition/frequency/presence 페널티, avoid_top_k, seed)를 포함.

    SamplingParams와의 관계:
      - SamplingParams: 사용자가 LLM.generate() 호출 시 직접 지정하는 제한된 파라미터 집합
      - SamplingConfig: Sampler 내부에서 기본값 폴백으로 사용하는 완전한 파라미터 집합
      - 실제 배치 처리에서는 SamplingConfig보다 temperatures/top_ks 등 Tensor가 우선됨
    """

    temperature: float = 1.0
    # [한국어] temperature: 샘플링 분포의 날카로움 조절.
    # 역할: apply_temperature()에서 logits / temperature로 사용.
    # 값 범위: >= 0. 0이면 greedy(argmax), 1.0이면 원본 분포, >1이면 더 균등.
    # 설정자: __init__(기본값), Sampler.forward()의 temp 변수로 읽힘.
    # 읽는 자: Sampler.forward()에서 `temp = temperatures if temperatures is not None else cfg.temperature`
    # 검증: __post_init__에서 temperature < 0이면 ValueError.

    top_k: int = -1  # -1 = disabled
    # [한국어] top_k: 유지할 상위 토큰 수. -1이면 비활성(모든 토큰 유지).
    # 역할: apply_top_k()에서 top_k 미만 순위 토큰을 -inf로 마스킹.
    # 값 범위: -1(비활성) 또는 0 이상. -1이면 필터링 없음.
    # 참고: SamplingParams.top_k=-1은 비활성, SamplingConfig.top_k=-1도 동일.
    # 검증: __post_init__에서 top_k < -1이면 ValueError.

    top_p: float = 1.0
    # [한국어] top_p: Nucleus sampling 임계값. 1.0이면 비활성.
    # 역할: apply_top_p()에서 누적 확률 top_p 이상인 토큰을 -inf로 마스킹.
    # 값 범위: [0.0, 1.0]. 1.0이면 모든 토큰 유지. 0.9이면 상위 90% 누적 토큰만 유지.
    # 읽는 자: Sampler.forward()에서 `p = top_ps if top_ps is not None else cfg.top_p`
    # 검증: __post_init__에서 top_p ∉ [0.0, 1.0]이면 ValueError.

    min_p: float = 0.0
    # [한국어] min_p: 최소 상대 확률 임계값. 0.0이면 비활성.
    # 역할: apply_min_p()에서 probability < min_p * max_prob인 토큰을 -inf로 마스킹.
    # 값 범위: [0.0, 1.0]. 0.0이면 비활성. 0.05이면 최고 확률의 5% 미만 토큰 제거.
    # 검증: __post_init__에서 min_p ∉ [0.0, 1.0]이면 ValueError.

    typical_p: float = 1.0
    # [한국어] typical_p (tau): Typical Sampling 임계값. 1.0이면 비활성.
    # 역할: apply_typical_filtering()에서 정보량이 엔트로피에서 tau 범위를 벗어난 토큰 제거.
    # 값 범위: > 0. 1.0이면 비활성. 0.5이면 엔트로피 ±50% 이내 토큰만 유지.
    # 주의: SamplingParams에는 노출되지 않는 내부 파라미터.
    # 검증: __post_init__에서 typical_p <= 0이면 ValueError.

    repetition_penalty: float = 1.0
    # [한국어] repetition_penalty: 반복 페널티 계수. 1.0이면 비활성.
    # 역할: apply_repetition_penalty()에서 이전 토큰의 logit에 배율 적용.
    # 값 범위: >= 1.0. 1.0이면 효과 없음. 1.3이면 이전 토큰 확률 약 30% 감소 효과.
    # 적용: 양수 logit은 / penalty, 음수 logit은 * penalty (CTRL 논문 방식).
    # 검증: __post_init__에서 repetition_penalty < 1.0이면 ValueError.

    frequency_penalty: float = 0.0
    # [한국어] frequency_penalty (alpha): 빈도 기반 페널티. 0.0이면 비활성.
    # 역할: apply_frequency_penalty()에서 logit -= count * alpha.
    # 값 범위: >= 0.0. 0.0이면 효과 없음. 클수록 반복 토큰을 강하게 억제.
    # repetition_penalty와 차이: 이 값은 등장 횟수에 선형 비례 (더 많이 나올수록 더 강한 페널티).
    # 검증: __post_init__에서 frequency_penalty < 0.0이면 ValueError.

    presence_penalty: float = 0.0
    # [한국어] presence_penalty: 존재 여부 기반 페널티. 0.0이면 비활성.
    # 역할: apply_presence_penalty()에서 이전에 등장한 토큰의 logit -= penalty.
    # 값 범위: >= 0.0. 0.0이면 효과 없음. 이진 페널티(등장 횟수 무관, 단순 유무 기반).
    # 주의: SamplingParams에는 노출되지 않는 내부 파라미터.
    # 검증: __post_init__에서 presence_penalty < 0.0이면 ValueError.

    avoid_top_k: int = 0
    # [한국어] avoid_top_k: 제거할 상위 토큰 수. 0이면 비활성.
    # 역할: apply_top_token_restriction()에서 상위 avoid_top_k개 토큰을 -inf로 마스킹.
    # 값 범위: >= 0. 0이면 비활성.
    # 사용처: 워터마킹, 상위 토큰 강제 배제 등 특수 용도.
    # 주의: SamplingParams에는 노출되지 않는 내부 파라미터.
    # 검증: __post_init__에서 avoid_top_k < 0이면 ValueError.

    seed: int | None = None
    # [한국어] seed: 난수 생성기 시드. None이면 비결정론적(전역 난수 상태 사용).
    # 역할: Sampler.forward()에서 generator를 초기화하는 데 사용 가능 (현재 직접 사용 안 됨).
    # 값 범위: 임의 정수 또는 None.
    # 재현성: seed를 고정하면 동일 입력에 대해 동일 토큰 시퀀스 생성.
    # 동기화: 멀티 GPU 환경에서 Rank별로 같은 seed를 사용해야 일관성 유지.

    def __post_init__(self) -> None:
        """
        [한국어]
        __post_init__ - SamplingConfig 필드 유효성 검사 (dataclass 자동 호출)

        dataclass의 __init__ 완료 직후 자동으로 호출된다.
        각 파라미터의 유효 범위를 검사하고 위반 시 ValueError를 발생시킨다.

        @return: None (유효성 검사 통과 시)
        @raises ValueError: 파라미터 값이 유효 범위를 벗어난 경우

        검증 항목:
          - temperature >= 0 (0이면 greedy, 음수는 무효)
          - top_k >= -1 (-1이면 비활성, 0 이상이면 필터링 활성)
          - top_p ∈ [0.0, 1.0] (확률 범위)
          - min_p ∈ [0.0, 1.0] (확률 범위)
          - typical_p > 0 (0 이하는 tau에서 수식 오류)
          - repetition_penalty >= 1.0 (1.0 미만이면 반복 "장려"가 돼 부적절)
          - frequency_penalty >= 0.0 (음수 페널티는 반복 장려)
          - presence_penalty >= 0.0 (음수 페널티는 반복 장려)
          - avoid_top_k >= 0 (음수 불가)

        실행 컨텍스트: SamplingConfig() 생성 시 (Sampler.__init__() 또는 직접 생성).
        호출 체인: dataclass.__init__() → [이 함수]
        """
        if self.temperature < 0:  # [한국어] 음수 temperature: 수식상 의미 없음 → 오류
            raise ValueError(
                f"temperature must be non-negative, got {self.temperature}"
            )
        if self.top_k < -1:  # [한국어] -1(비활성) 미만: 정의되지 않은 값 → 오류
            raise ValueError(f"top_k must be -1 (disabled) or >= 0, got {self.top_k}")
        if not 0.0 <= self.top_p <= 1.0:  # [한국어] 확률 범위 [0, 1] 초과 → 오류
            raise ValueError(f"top_p must be between 0.0 and 1.0, got {self.top_p}")
        if not 0.0 <= self.min_p <= 1.0:  # [한국어] 확률 범위 [0, 1] 초과 → 오류
            raise ValueError(f"min_p must be between 0.0 and 1.0, got {self.min_p}")
        if self.typical_p <= 0:  # [한국어] tau = 0 이하: typical_p 수식에서 0 나누기 발생 → 오류
            raise ValueError(f"typical_p must be positive, got {self.typical_p}")
        if self.repetition_penalty < 1.0:  # [한국어] 1.0 미만: 반복을 장려하는 방향 → 오류
            raise ValueError(
                f"repetition_penalty must be >= 1.0, got {self.repetition_penalty}"
            )
        if self.frequency_penalty < 0.0:  # [한국어] 음수: logit += count * |alpha|로 반복 장려 → 오류
            raise ValueError(
                f"frequency_penalty must be >= 0.0, got {self.frequency_penalty}"
            )
        if self.presence_penalty < 0.0:  # [한국어] 음수: logit += |penalty|로 반복 장려 → 오류
            raise ValueError(
                f"presence_penalty must be >= 0.0, got {self.presence_penalty}"
            )
        if self.avoid_top_k < 0:  # [한국어] 음수: 제거할 토큰 수가 음수이면 의미 없음 → 오류
            raise ValueError(
                f"avoid_top_k must be non-negative, got {self.avoid_top_k}"
            )
