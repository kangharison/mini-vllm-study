"""Sampling parameters module for text generation.

This module defines the SamplingParams dataclass which controls
the behavior of the text generation process.

[한국어 설명] 사용자 대면 샘플링 파라미터 모듈 (sampling_params.py)

=== 파일의 역할 ===
이 파일은 사용자가 LLM.generate() 호출 시 텍스트 생성 동작을 제어하기 위해 지정하는
파라미터 집합 SamplingParams를 정의한다. 이것은 mini-vLLM의 "사용자 인터페이스 계약"으로,
어떤 파라미터를 어떤 범위로 지정할 수 있는지를 명시한다.
내부 Sampler가 사용하는 SamplingConfig(sampling/config.py)보다 노출 파라미터가 적고,
max_tokens, ignore_eos 같은 생성 제어 파라미터도 포함한다.

=== 전체 아키텍처에서의 위치 ===
파라미터 흐름:
  사용자 코드
    → SamplingParams(temperature=0.7, top_p=0.9, max_tokens=128)  ← 이 파일
    → LLM.generate(prompts, sampling_params)
        → LLMEngine.add_request(prompt, sampling_params)
            → Sequence.__init__(token_ids, sampling_params)
                → self.sampling_params = sampling_params  (시퀀스 내 저장)
                → self.temperature = sampling_params.temperature  (직접 필드 복사)
                  (IPC 직렬화 최적화: 자주 읽히는 값은 직접 필드로 복사해 pickle 오버헤드 감소)
            → Scheduler.waiting 큐에 추가
    → InferenceExecutor.execute_batch()에서 Sequence.sampling_params를 읽어
       temperatures/top_ks/top_ps 등 배치 Tensor 구성 → Sampler.forward() 호출

실행 컨텍스트:
  - 사용자 코드 (Rank 0 메인 프로세스)
  - 순수 Python dataclass (torch 의존 없음)
  - Sequence에 저장되어 Rank 0에서 IPC 직렬화되어 worker 프로세스로 전달될 수 있음

=== 타 모듈과의 연결 ===
의존하는 모듈:
  - dataclasses.dataclass: 자동 __init__/__repr__/__eq__ 생성

이 파일에 의존하는 모듈:
  - minivllm/llm.py: LLM.generate()의 sampling_params 인자 타입
  - minivllm/engine/llm_engine.py: LLMEngine.add_request(prompt, sampling_params)
  - minivllm/engine/sequence.py: Sequence.__init__()에서 self.sampling_params로 저장
  - minivllm/engine/inference_executor.py: Sequence.sampling_params에서 파라미터 읽기
  - minivllm/__init__.py: 패키지 공개 API로 re-export

SamplingParams vs SamplingConfig 비교:
  SamplingParams (사용자 대면): temperature, top_p, top_k, min_p, max_tokens, ignore_eos
  SamplingConfig (내부):        temperature, top_k, top_p, min_p, typical_p,
                                 repetition_penalty, frequency_penalty, presence_penalty,
                                 avoid_top_k, seed

=== 주요 함수/구조체 요약 ===
SamplingParams (dataclass)
  - 6개 핵심 필드: temperature, top_p, top_k, min_p, max_tokens, ignore_eos
  - __post_init__: 각 필드의 유효 범위 검증
  - temperature=0: greedy 디코딩 (argmax)
  - max_tokens: 최대 생성 토큰 수 (EOS 이전에 도달하면 강제 종료)
  - ignore_eos: True이면 EOS 토큰이 나와도 계속 생성 (max_tokens까지)
"""

from dataclasses import dataclass  # [한국어] 데이터클래스 데코레이터

__all__ = ["SamplingParams"]
# [한국어] 공개 API 목록: from minivllm.sampling_params import * 시 SamplingParams만 노출


@dataclass
class SamplingParams:
    """Parameters that control text generation sampling behavior.

    This class encapsulates all sampling-related parameters used during
    the text generation process, including temperature and maximum
    token limits.

    Attributes:
        temperature: Controls randomness in sampling. Higher
            values make output more random, lower values more
            deterministic. Set to 0 for greedy (deterministic)
            sampling.
            Must be >= 0. Default: 1.0.
        top_p: Float that controls the cumulative probability of the top tokens to
            consider. Must be in (0, 1]. Set to 1 to consider all tokens.
            Default: 1.0.
        top_k: Integer that controls the number of top tokens to consider.
            Must be -1 or > 0. Set to -1 to consider all tokens. Default: -1.
        min_p: Float that represents the minimum probability for a token to be
            considered, relative to the probability of the most likely token.
            Must be in [0, 1]. Default: 0.0.
        max_tokens: Maximum number of tokens to generate in completion.
            Default: 64.
        ignore_eos: Whether to ignore the end-of-sequence token and
            continue generating until max_tokens is reached.
            Default: False.

    [한국어]
    SamplingParams - 텍스트 생성 샘플링 파라미터 (사용자 대면 API)

    사용자가 LLM.generate() 호출 시 직접 지정하는 파라미터 집합.
    내부 SamplingConfig보다 노출 파라미터가 제한적이며 (복잡한 페널티 파라미터 미노출),
    max_tokens/ignore_eos 같은 생성 제어 파라미터를 추가로 포함한다.

    사용 예:
        params = SamplingParams(temperature=0.7, top_p=0.9, max_tokens=128)
        outputs = llm.generate(["Hello,"], params)
    """

    temperature: float = 1.0
    # [한국어] temperature: 샘플링 무작위성 조절.
    # 역할: Sampler.forward()에서 logits / temperature로 분포 날카로움 조정.
    # 값 범위: >= 0. 0이면 greedy(argmax, 결정론적), 1.0이면 원본 분포, >1이면 더 균등.
    # 설정자: 사용자 코드에서 직접 지정.
    # 읽는 자: Sequence.__init__()에서 self.temperature에 복사;
    #           InferenceExecutor.execute_batch()에서 temperatures Tensor 구성 시 사용.
    # 검증: __post_init__에서 temperature < 0이면 ValueError.

    top_p: float = 1.0
    # [한국어] top_p: Nucleus Sampling 누적 확률 임계값.
    # 역할: Sampler.forward() → apply_top_p()에서 사용. 누적 확률 상위 top_p 토큰만 유지.
    # 값 범위: (0, 1]. 1.0이면 비활성(모든 토큰 유지). 0.9이면 상위 90% 토큰만.
    # 주의: top_k와 함께 사용 시 top_k 이후에 top_p가 적용됨 (파이프라인 순서).
    # 검증: __post_init__에서 top_p ∉ (0, 1]이면 ValueError.

    top_k: int = -1
    # [한국어] top_k: 유지할 상위 토큰 수.
    # 역할: Sampler.forward() → apply_top_k()에서 상위 k개 외 -inf로 마스킹.
    # 값 범위: -1(비활성) 또는 > 0. -1이면 모든 토큰 유지. 50이면 상위 50개만.
    # 참고: top_p보다 먼저 적용됨 (파이프라인 순서: top_k → top_p → min_p).
    # 검증: __post_init__에서 top_k < -1 또는 top_k == 0이면 ValueError.

    min_p: float = 0.0
    # [한국어] min_p: 최소 상대 확률 임계값.
    # 역할: Sampler.forward() → apply_min_p()에서 probability < min_p * max_prob인 토큰 제거.
    # 값 범위: [0.0, 1.0]. 0.0이면 비활성. 0.05이면 최고 확률의 5% 미만 토큰 제거.
    # 파이프라인 위치: top_p 이후 마지막 필터 (top_k → top_p → min_p).
    # 검증: __post_init__에서 min_p ∉ [0, 1]이면 ValueError.

    max_tokens: int = 64
    # [한국어] max_tokens: 최대 생성 토큰 수.
    # 역할: Scheduler.postprocess()에서 len(seq.token_ids) - seq.num_prompt_tokens >= max_tokens
    #       조건으로 시퀀스 완료 판정. 이 수에 도달하면 EOS 여부와 무관하게 생성 중단.
    # 값 범위: > 0. 기본값 64.
    # 메모리 영향: 크게 설정할수록 KV 캐시 블록을 더 많이 점유.
    # 설정자: 사용자 코드. 읽는 자: Sequence 완료 판정 로직.
    # 검증: __post_init__에서 max_tokens <= 0이면 ValueError.

    ignore_eos: bool = False
    # [한국어] ignore_eos: EOS(End-Of-Sequence) 토큰 무시 여부.
    # 역할: Scheduler.postprocess()에서 EOS 토큰 생성 시 시퀀스를 완료로 처리하지 않음.
    #       True이면 EOS가 생성돼도 max_tokens에 도달할 때까지 계속 생성.
    # 사용 시나리오: 특수 토큰 처리, 강제 길이 생성, 인코더-디코더 모델 등.
    # 기본값: False (EOS 생성 시 즉시 완료).
    # 설정자: 사용자 코드. 읽는 자: Scheduler의 완료 판정 로직.

    def __post_init__(self) -> None:
        """Validate sampling parameters after dataclass initialization.

        Raises:
            ValueError: If temperature is negative.

        [한국어]
        __post_init__ - SamplingParams 필드 유효성 검사 (dataclass 자동 호출)

        dataclass의 __init__ 완료 직후 자동으로 호출된다.
        사용자가 잘못된 파라미터를 지정했을 때 빠르게 오류를 알리기 위해
        각 필드의 유효 범위를 검사하고 위반 시 ValueError를 발생시킨다.

        @return: None (유효성 검사 통과 시)
        @raises ValueError: 파라미터 값이 유효 범위를 벗어난 경우.
                            LLM.generate() 호출 시점에 바로 에러가 발생해
                            추론 중 예상치 못한 동작을 사전에 방지.

        검증 순서와 각 조건:
          1. temperature < 0: 음수 temperature는 수식상 의미 없음 (분포 뒤집힘)
          2. top_p ∉ (0, 1]: 0 이하이면 모든 토큰 제거, 1 초과는 의미 없음
          3. top_k < -1 또는 == 0: -1(비활성)이나 양수만 허용. 0은 "0개 유지" = 모두 제거
          4. min_p ∉ [0, 1]: 확률 범위 초과
          5. max_tokens <= 0: 생성할 토큰이 0개이면 의미 없음

        실행 컨텍스트: 사용자 코드에서 SamplingParams 생성 시 (Rank 0 메인 프로세스).
        호출 체인: dataclass.__init__() → [이 함수]
        """
        if self.temperature < 0:  # [한국어] 음수 temperature → 무효
            raise ValueError(f"temperature must be >= 0, got {self.temperature}")

        if not 0.0 < self.top_p <= 1.0:  # [한국어] top_p ∈ (0, 1] 범위 검증
            raise ValueError(f"top_p must be in (0, 1], got {self.top_p}")

        if self.top_k < -1 or self.top_k == 0:
            # [한국어] top_k=0이면 "상위 0개만 유지" = 모든 토큰 제거 → 의미 없음 → 오류
            # top_k < -1이면 정의되지 않은 값 → 오류
            raise ValueError(f"top_k must be -1 (disable) or > 0, got {self.top_k}.")

        if not 0.0 <= self.min_p <= 1.0:  # [한국어] min_p ∈ [0, 1] 범위 검증
            raise ValueError(f"min_p must be in [0, 1], got {self.min_p}")

        if self.max_tokens <= 0:  # [한국어] 생성 길이 0 이하 → 의미 없음 → 오류
            raise ValueError(f"max_tokens must be > 0, got {self.max_tokens}")
