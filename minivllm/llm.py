# [한국어] 사용자 진입점 LLM 래퍼 클래스 (llm.py)
#
# === 파일의 역할 ===
# 이 파일은 mini-vLLM 추론 엔진의 최상위 사용자 인터페이스를 제공한다.
# `LLM` 클래스는 `LLMEngine`을 직접 상속하여 추론 기능을 그대로 위임하되,
# 사용자에게 단순하고 직관적인 API(`LLM(config).generate(prompts, params)`)를 노출한다.
# 클래스 자체는 의도적으로 얇게(thin) 유지되어 LLMEngine의 변경이 LLM에 자동 반영된다.
#
# === 전체 아키텍처에서의 위치 ===
# 시스템 계층의 최상위 사용자 인터페이스 레이어.
# 호출 체인:
#   User → LLM(config).__init__()
#     → LLMEngine.__init__(config)   (부모 클래스, engine/llm_engine.py)
#         → Scheduler 초기화
#         → BlockManager 초기화
#         → ModelRunner 초기화 (TP worker 프로세스 spawn 포함)
#         → Tokenizer 로드
#   User → llm.generate(prompts, sampling_params)
#     → LLMEngine.generate()
#         → add_request() × len(prompts) → while not done: step()
# 실행 컨텍스트: Rank 0 메인 프로세스. 사용자 스크립트의 메인 스레드에서 실행.
#
# === 타 모듈과의 연결 ===
# 의존하는 모듈:
#   - minivllm.config.Config : 엔진 설정 컨테이너
#   - minivllm.engine.llm_engine.LLMEngine : 실제 추론 로직 구현체
# 이 파일에 의존하는 모듈:
#   - minivllm/__init__.py : LLM을 패키지 공개 API로 재수출
#   - examples/ 하위 스크립트, tests/
# 상속 관계:
#   LLM → LLMEngine (is-a 관계: LLM은 완전한 LLMEngine)
#
# === 주요 함수/구조체 요약 ===
# LLM.__init__(config) : Config를 받아 LLMEngine.__init__ 호출 (MRO 위임)
# LLM.generate()       : 상속으로 LLMEngine.generate() 직접 사용
# (기타 모든 메서드)    : LLMEngine에서 상속, 오버라이드 없음

"""Main LLM interface module.

This module provides the LLM class, which is the primary user-facing
interface for interacting with the mini-vLLM engine.

Quick Start:
    >>> from minivllm import LLM, SamplingParams
    >>> from minivllm.config import Config
    >>>
    >>> config = Config(model="path/to/model")
    >>> llm = LLM(config)
    >>>
    >>> # Generate text with custom parameters
    >>> prompts = ["Hello, world!", "Once upon a time"]
    >>> params = SamplingParams(temperature=0.8, max_tokens=100)
    >>> outputs = llm.generate(prompts, params)
    >>>
    >>> # Access generated text
    >>> for output in outputs:
    ...     print(output['text'])

Advanced Usage:
    >>> config = Config(
    ...     model="path/to/large/model",
    ...     tensor_parallel_size=4,
    ...     max_num_seqs=256,
    ...     device_memory_utilization=0.9,
    ... )
    >>> llm = LLM(config)
    >>>
    >>> # Batch generation with different parameters
    >>> params_list = [
    ...     SamplingParams(temperature=0.7, max_tokens=50),
    ...     SamplingParams(temperature=0.9, max_tokens=100),
    ... ]
    >>> outputs = llm.generate(prompts, params_list)

Performance Tips:
    - Use larger batch sizes for better throughput
    - Increase device_memory_utilization if OOM doesn't occur
    - Enable tensor parallelism for models > 13B parameters
    - Adjust max_num_batched_tokens based on sequence lengths
"""

from minivllm.config import Config              # [한국어] 엔진 전체 설정 컨테이너 — Config(model=...) 형태로 사용
from minivllm.engine.llm_engine import LLMEngine  # [한국어] 실제 추론 로직 구현체 (상속 대상)

__all__ = ["LLM"]  # [한국어] 이 모듈의 공개 API — from llm import * 시 LLM만 수출


class LLM(LLMEngine):
    """Main interface for the mini-vLLM language model engine.

    This class serves as a wrapper around the LLMEngine, providing
    a clean and intuitive interface for users to interact with the
    language model inference engine.

    All functionality is inherited from LLMEngine, which handles:
    - Model loading and initialization
    - Sequence scheduling and KV cache management
    - Batch processing and inference
    - Token generation with configurable sampling

    Example Usage:
        >>> from minivllm import LLM, SamplingParams
        >>> from minivllm.config import Config
        >>>
        >>> config = Config(model="meta-llama/Llama-2-7b",
        ...                 max_num_seqs=256,
        ...                 max_num_batched_tokens=8192)
        >>> llm = LLM(config)
        >>>
        >>> # Generate text
        >>> prompts = [
        ...     "Once upon a time",
        ...     "The future of AI is"
        ... ]
        >>> sampling_params = SamplingParams(temperature=0.7, max_tokens=128)
        >>> outputs = llm.generate(prompts, sampling_params)
        >>>
        >>> for output in outputs:
        ...     print(output['text'])

    Attributes:
        All attributes inherited from LLMEngine:
        - model_runner: Handles model inference
        - scheduler: Manages sequence scheduling
        - tokenizer: HuggingFace tokenizer
        - config: Engine configuration

    Note:
        The LLM class is intentionally kept thin, delegating all
        functionality to LLMEngine for maintainability. Subclasses
        can extend this class to add custom behavior if needed.
    """

    def __init__(self, config: Config) -> None:
        """Initialize the LLM.

        Args:
            config: Engine configuration (see Config class).

        Raises:
            TypeError: If config is not a Config instance.
        """
        # [한국어]
        # LLM.__init__ - Config를 받아 LLMEngine 초기화 위임
        #
        # @config: 엔진 설정 컨테이너 (Config 인스턴스).
        #          Config.__post_init__에서 이미 유효성 검사와 HF config 로딩이 완료된 상태.
        # @return: 없음 (인스턴스 초기화)
        #
        # 동작:
        # super().__init__(config)으로 LLMEngine.__init__을 호출.
        # LLMEngine.__init__은 다음 순서로 엔진 전체를 초기화:
        #   1) Tokenizer 로드 (HuggingFace AutoTokenizer)
        #   2) EOS 토큰 ID 자동 감지 후 config.eos에 주입
        #   3) BlockManager 초기화 (KV 캐시 블록 풀 생성)
        #   4) Scheduler 초기화 (waiting/running 큐 준비)
        #   5) ModelRunner 초기화 (TP worker 프로세스 spawn + 모델 로드 + CUDA Graph 사전 캡처)
        #
        # 실행 컨텍스트: Rank 0 메인 프로세스의 메인 스레드.
        #   TP > 1이면 ModelRunner 초기화 과정에서 worker 프로세스들이 spawn됨.
        # caller: 사용자 스크립트 (예: `llm = LLM(config)`)
        # callee: LLMEngine.__init__(config)
        #
        # 호출 체인:
        #   User → LLM.__init__(config) → LLMEngine.__init__(config)
        #     → ModelRunner.__init__() → torch.multiprocessing.spawn(worker_fn, nprocs=TP)
        super().__init__(config)  # [한국어] LLMEngine.__init__에 config 전달 — 모든 서브컴포넌트 초기화
