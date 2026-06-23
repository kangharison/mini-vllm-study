# [한국어] mini-vLLM 엔진 전역 설정 모듈 (config.py)
#
# === 파일의 역할 ===
# 이 파일은 LLM 추론 엔진 전체의 동작을 제어하는 설정 파라미터를 담는
# `Config` 데이터클래스를 정의한다. 사용자가 LLM(config) 또는 LLMEngine(config)을
# 초기화할 때 Config 인스턴스를 전달하면, 엔진은 이 설정을 모든 서브컴포넌트
# (Scheduler, BlockManager, ModelRunner, InferenceExecutor)에 전달한다.
# `__post_init__`에서 파라미터 유효성 검사와 HuggingFace 모델 설정 자동 로딩을 수행한다.
#
# === 전체 아키텍처에서의 위치 ===
# 최상위 진입점 바로 아래의 설정 레이어에 해당.
# 호출 체인:
#   User: config = Config(model="Qwen/Qwen3-0.6B", tensor_parallel_size=2)
#     → Config.__post_init__() 자동 호출 (유효성 검사 + HF config 로드)
#   LLM.__init__(config) / LLMEngine.__init__(config)
#     → config.hf_config 로 모델 아키텍처 파라미터 전달
#     → config.tensor_parallel_size 로 TP 프로세스 수 결정
#     → config.num_kvcache_blocks 로 KV 캐시 블록 풀 크기 결정
# 실행 컨텍스트: 단일 프로세스 초기화 단계 (멀티프로세스 spawn 이전).
#
# === 타 모듈과의 연결 ===
# 의존하는 모듈:
#   - transformers.AutoConfig : HuggingFace 모델 설정 자동 로드
#   - dataclasses.dataclass : 보일러플레이트 없는 데이터 컨테이너 정의
# 이 파일에 의존하는 모듈:
#   - llm.py, engine/llm_engine.py : Config 인스턴스를 __init__에서 수신
#   - engine/block_manager.py : num_kvcache_blocks, kvcache_block_size 접근
#   - engine/scheduler.py : max_num_seqs, max_num_batched_tokens 접근
#   - engine/model_runner.py : tensor_parallel_size, enforce_eager 접근
#   - engine/inference_executor.py : enforce_eager, dtype 접근
#   - minivllm/__init__.py : __all__에 Config 재수출
#
# === 주요 함수/구조체 요약 ===
# Config                          : 엔진 전체 설정 dataclass
# Config.__post_init__()          : 유효성 검사 + HF config 로드 자동 실행
# Config._validate_*()            : 각 파라미터별 범위/형식 검사 메서드
# Config._load_hf_config()        : AutoConfig.from_pretrained() 로 HF 설정 로드
# Config._adjust_max_model_len()  : 배치 크기와 모델 최대 위치 임베딩 기준으로 자동 조정
# Config.__repr__()               : 핵심 파라미터만 포함한 가독성 좋은 문자열 표현

"""Configuration module for mini-vLLM engine.

This module provides the Config dataclass which defines all configuration
parameters for initializing and running the LLM engine.
"""

from dataclasses import dataclass      # [한국어] @dataclass 데코레이터 — __init__/repr/eq 자동 생성
from pathlib import Path               # [한국어] 로컬 모델 경로 유효성 검사용
from typing import ClassVar            # [한국어] 데이터클래스의 인스턴스 변수가 아닌 클래스 변수 선언

from transformers import AutoConfig, PretrainedConfig  # [한국어] HF 모델 설정 자동 감지/로드

__all__ = ["Config"]  # [한국어] 이 모듈의 공개 API — from config import * 시 Config만 수출


@dataclass
class Config:
    """Configuration for the mini-vLLM engine.

    This class encapsulates all configuration parameters needed to initialize
    and run the LLM engine, including model parameters, memory settings, and
    cache configuration.

    Attributes:
        model: Path to the model directory containing model weights
            and configs.
        max_num_batched_tokens: Maximum number of tokens to batch together.
            Range: [1, 1000000]. Default: 16384.
        max_num_seqs: Maximum number of sequences to handle simultaneously.
            Range: [1, 10000]. Default: 512.
        max_model_len: Maximum length of sequences the model can handle.
            Range: [1, 1000000]. Default: 4096.
        device_memory_utilization: Fraction of device memory to utilize.
            Range: [0.1, 1.0]. Default: 0.9.
        tensor_parallel_size: Number of devices for tensor parallelism.
            Range: [1, 8]. Default: 1.
        enforce_eager: Force eager execution mode instead of graph
        mode. Default: False.
        hf_config: HuggingFace model configuration object,
            loaded automatically.
        eos: End-of-sequence token ID. Default: -1 (auto-detect).
        kvcache_block_size: Size of KV cache blocks in tokens.
            Must be divisible by 64. Default: 64.
        num_kvcache_blocks: Number of KV cache blocks. -1 means auto.
            Default: -1.
        trust_remote_code: Whether to trust remote code (for custom models).
            Default: False.
        dtype: Data type for model weights. Default: 'auto'.
        seed: Random seed for reproducibility. Default: None.
    """

    # [한국어] 클래스 변수 (ClassVar): dataclass 인스턴스 필드가 아닌 클래스 수준 상수.
    # 유효성 검사 메서드에서 하드코딩 없이 이 상수를 참조.

    # [한국어] 디바이스 메모리 사용률의 최소/최대 허용 범위.
    # 설정자: 클래스 정의 시 고정. 읽는 자: _validate_device_memory_utilization().
    # 0.1 미만은 메모리 과소 활용, 1.0 초과는 OOM 위험.
    # Configuration constraints
    MIN_DEVICE_MEMORY_UTIL: ClassVar[float] = 0.1
    MAX_DEVICE_MEMORY_UTIL: ClassVar[float] = 1.0

    # [한국어] 텐서 병렬 크기 범위. 실용적인 GPU 수 상한(8) 기준.
    # 설정자: 클래스 정의 시 고정. 읽는 자: _validate_tensor_parallel_size().
    MIN_TENSOR_PARALLEL_SIZE: ClassVar[int] = 1
    MAX_TENSOR_PARALLEL_SIZE: ClassVar[int] = 8

    # [한국어] KV 캐시 블록 크기의 최소 배수. FlashAttention 커널 정렬 요구사항.
    # 64 미만의 블록 크기는 FlashAttention의 타일 계산에서 비효율적.
    # 설정자: 클래스 정의 시 고정. 읽는 자: _validate_kvcache_block_size().
    BLOCK_SIZE_DIVISOR: ClassVar[int] = 64

    # [한국어] max_model_len 기본값. HF config에 max_position_embeddings가 없을 때 폴백.
    DEFAULT_MAX_MODEL_LEN: ClassVar[int] = 4096

    # [한국어] 인스턴스 필드 정의 (dataclass 자동 __init__ 생성)

    # [한국어] 로컬 모델 디렉토리 경로 또는 HuggingFace 모델 ID 문자열.
    # 설정자: 사용자 — Config(model="path/to/model") 또는 Config(model="Qwen/Qwen3-0.6B").
    # 읽는 자: _validate_model_path(), _load_hf_config(), loader.load_model().
    # 값 범위: 유효한 로컬 경로 또는 HuggingFace Hub 모델 ID.
    # 동기화: 초기화 시 1회 설정 후 변경 없음.
    model: str

    # [한국어] 한 배치에 포함할 최대 토큰 수. Prefill 단계에서 이 크기를 초과할 수 없음.
    # Prefill 큐에서 시퀀스를 꺼낼 때 누적 토큰 수가 이 값을 초과하면 해당 시퀀스는 다음 스텝으로 미룸.
    # 설정자: 사용자. 읽는 자: Scheduler.schedule() — Prefill 배치 구성 시 상한으로 사용.
    # 값 범위: 양의 정수. max_model_len 이상이어야 함 (_validate_batch_token_constraints 참조).
    # 동기화: 불변. 락 불필요.
    max_num_batched_tokens: int = 16384

    # [한국어] 동시에 처리할 수 있는 최대 시퀀스 수 (Prefill + Decode 합산).
    # Scheduler.running 큐의 최대 크기를 결정한다.
    # 설정자: 사용자. 읽는 자: Scheduler — 큐 크기 상한 관리.
    # 값 범위: 양의 정수. 너무 크면 BlockManager가 충분한 블록을 제공하지 못할 수 있음.
    # 동기화: 불변.
    max_num_seqs: int = 512

    # [한국어] 모델이 처리할 수 있는 최대 시퀀스 길이 (프롬프트 + 생성 토큰).
    # HF config의 max_position_embeddings를 기반으로 _adjust_max_model_len()이 자동 조정.
    # 설정자: 사용자 또는 _adjust_max_model_len() 자동 조정.
    # 읽는 자: BlockManager (블록 수 계산), Scheduler (시퀀스 길이 검사).
    # 값 범위: 양의 정수, max_num_batched_tokens 이하.
    # 동기화: __post_init__ 후 불변.
    max_model_len: int = 4096

    # [한국어] 디바이스 전체 메모리 중 KV 캐시 + 모델 가중치에 할당할 비율.
    # BlockManager가 가용 메모리 × utilization으로 KV 캐시 블록 수를 계산.
    # 설정자: 사용자. 읽는 자: BlockManager.allocate_kvcache_blocks().
    # 값 범위: [0.1, 1.0]. 0.9가 실용적인 기본값.
    # 동기화: 불변.
    device_memory_utilization: float = 0.9

    # [한국어] 텐서 병렬에 사용할 GPU/NPU 수 (= TP world_size).
    # 이 수만큼 worker 프로세스를 spawn하여 각각 모델의 1/N 가중치를 보유.
    # 설정자: 사용자. 읽는 자: ModelRunner (프로세스 spawn 수 결정).
    # 값 범위: [1, 8]. 1이면 단일 프로세스, N>1이면 TP 분산 추론.
    # 동기화: 불변. 변경하려면 재초기화 필요.
    tensor_parallel_size: int = 1

    # [한국어] True이면 CUDA Graph 최적화를 비활성화하고 PyTorch eager 모드로 실행.
    # CUDA Graph는 Decode 단계 GPU 오버헤드를 줄이지만 초기 캡처 시간이 필요.
    # 테스트·디버깅 시 enforce_eager=True로 설정해 그래프 관련 문제를 우회.
    # 설정자: 사용자. 읽는 자: InferenceExecutor — 그래프 캡처/replay 여부 결정.
    # 값 범위: True(eager) / False(CUDA Graph 사용, 기본).
    # 동기화: 불변.
    enforce_eager: bool = False

    # [한국어] True이면 버퍼드(buffered) 페이지 어텐션 구현을 사용.
    # Attention 백엔드 선택에 영향; 일반적으로 False(표준 PagedAttention).
    # 설정자: 사용자. 읽는 자: models/layers/attention.py.
    # 값 범위: True / False.
    # 동기화: 불변.
    use_buffered_page_attention: bool = False

    # [한국어] HuggingFace 모델 설정 객체 — __post_init__에서 자동 로드됨.
    # 설정자: _load_hf_config()가 AutoConfig.from_pretrained()로 채움. 사용자는 직접 설정 불필요.
    # 읽는 자: ModelManager(모델 클래스 선택), InferenceExecutor(hidden_size, num_heads 등 취득).
    # 값 범위: PretrainedConfig 서브클래스 인스턴스 (Qwen2Config, OPTConfig 등) 또는 None(초기값).
    # 동기화: __post_init__ 후 불변.
    hf_config: PretrainedConfig | None = None

    # [한국어] EOS(End-of-Sequence) 토큰 ID.
    # Scheduler.postprocess()가 생성 토큰이 eos와 일치하면 시퀀스 완료로 처리.
    # -1이면 HuggingFace tokenizer의 eos_token_id를 LLMEngine.__init__에서 자동 주입.
    # 설정자: 사용자(-1이면 자동) 또는 LLMEngine.__init__이 tokenizer.eos_token_id로 설정.
    # 읽는 자: Scheduler.postprocess().
    # 값 범위: -1(자동) 또는 유효한 토큰 ID(>=0).
    # 동기화: 초기화 후 불변.
    eos: int = -1

    # [한국어] KV 캐시 블록 하나의 크기 (토큰 수).
    # PagedAttention에서 메모리를 관리하는 최소 단위 — OS 페이지와 유사.
    # 64 토큰/블록이면 블록 하나의 메모리 = 2 * num_layers * num_heads * head_dim * 64 * dtype_bytes.
    # 너무 작으면 블록 메타데이터 오버헤드 증가, 너무 크면 내부 단편화.
    # 설정자: 사용자 (BLOCK_SIZE_DIVISOR의 배수만 허용). 읽는 자: BlockManager, InferenceExecutor.
    # 값 범위: BLOCK_SIZE_DIVISOR(64)의 양의 배수 (예: 64, 128, 256).
    # 동기화: 불변.
    kvcache_block_size: int = 64

    # [한국어] KV 캐시 총 블록 수.
    # -1이면 BlockManager가 가용 메모리와 device_memory_utilization으로 자동 계산.
    # 양의 정수를 지정하면 그 수만큼만 할당 (메모리 테스트나 제한 환경에서 유용).
    # 설정자: 사용자(-1이면 자동). 읽는 자: BlockManager.
    # 값 범위: -1(자동) 또는 양의 정수.
    # 동기화: 초기화 후 불변.
    num_kvcache_blocks: int = -1

    # [한국어] True이면 HuggingFace Hub의 원격 코드를 신뢰하여 실행 허용.
    # 커스텀 모델 아키텍처를 사용할 때 필요하나 보안 위험이 있으므로 기본 False.
    # 설정자: 사용자. 읽는 자: _load_hf_config() — AutoConfig.from_pretrained(trust_remote_code=...).
    # 값 범위: True / False.
    # 동기화: 불변.
    trust_remote_code: bool = False

    # [한국어] 모델 가중치 데이터 타입.
    # "auto": 모델의 기본 dtype 자동 감지 (대부분 float16 또는 bfloat16).
    # 설정자: 사용자. 읽는 자: models/manager.py (모델 로딩 시 dtype 지정).
    # 값 범위: "auto", "float16", "bfloat16", "float32".
    # 동기화: 불변.
    dtype: str = "auto"

    # [한국어] 재현성을 위한 전역 난수 시드.
    # None이면 시드를 설정하지 않아 매 실행마다 다른 결과 가능.
    # 설정자: 사용자. 읽는 자: LLMEngine.__init__() → set_random_seed(config.seed).
    # 값 범위: 양의 정수 또는 None.
    # 동기화: 불변.
    seed: int | None = None

    # [한국어] 하위 호환성 프로퍼티 — 이전 API명 gpu_memory_utilization 지원.
    # 신규 코드는 device_memory_utilization을 사용. 기존 스크립트 마이그레이션 용이.
    # Backward compatibility alias for gpu_memory_utilization
    @property
    def gpu_memory_utilization(self) -> float:
        """Backward compatibility property for GPU memory utilization."""
        return self.device_memory_utilization  # [한국어] device_memory_utilization으로 위임

    @gpu_memory_utilization.setter
    def gpu_memory_utilization(self, value: float) -> None:
        """Backward compatibility setter for GPU memory utilization."""
        self.device_memory_utilization = value  # [한국어] device_memory_utilization에 저장

    def __post_init__(self) -> None:
        """Validate and initialize configuration after dataclass initialization.

        This method performs comprehensive validation of all configuration
        parameters and loads the HuggingFace model configuration. It ensures
        the engine is configured correctly before initialization.

        Validation performed:
        1. Model path validation (must exist and be accessible)
        2. KV cache block size validation (must be divisible by 64 for alignment)
        3. Tensor parallel size validation (1-8 range for efficiency and compatibility)
        4. Device memory utilization validation (0.1-1.0 range for safety)
        5. Batch size validation (must accommodate model length)
        6. Loading HuggingFace model configuration
        7. Automatic adjustment of max_model_len based on model capabilities

        Raises:
            ValueError: If any configuration parameter is invalid or
                if the model cannot be loaded.
        """
        # [한국어]
        # __post_init__ - dataclass 초기화 직후 자동 호출되는 후처리 메서드
        #
        # 동작 과정 (7단계):
        # 1) _validate_model_path()          : 로컬 경로 존재 또는 HF 모델 ID 형식 확인
        # 2) _validate_dtype()               : dtype이 허용 목록 내인지 확인
        # 3) _validate_eos()                 : eos가 -1 이상인지 확인
        # 4) _validate_num_kvcache_blocks()  : num_kvcache_blocks가 -1 또는 양수인지 확인
        # 5) _validate_device_memory_utilization() : [0.1, 1.0] 범위 확인
        # 6) _validate_kvcache_block_size()  : 64의 배수인지 확인
        # 7) _validate_tensor_parallel_size() : [1, 8] 범위 확인
        # 8) _validate_batch_sizes()         : 배치 크기 양수 확인
        # 9) _load_hf_config()               : HF AutoConfig 로드
        # 10) _adjust_max_model_len()        : 모델·배치 제약으로 max_model_len 자동 조정
        # 11) _validate_batch_token_constraints() : max_num_batched_tokens >= max_model_len 확인
        #
        # 실행 컨텍스트: 단일 프로세스 초기화 단계 (멀티프로세스 spawn 이전).
        # caller: Config(model=...) 생성 시 Python 인터프리터가 자동 호출
        # callee: 하위 _validate_*(), _load_hf_config(), _adjust_max_model_len() 메서드들

        # [한국어] 모델 경로 유효성 검사 — 조기 실패로 잘못된 경로 즉시 발견
        # Validate model path exists and is accessible
        self._validate_model_path()

        # [한국어] 단순 필드 검사 (범위·형식)
        # Validate simple fields
        self._validate_dtype()
        self._validate_eos()
        self._validate_num_kvcache_blocks()

        # [한국어] 숫자 범위 검사
        # Validate numeric ranges
        self._validate_device_memory_utilization()
        self._validate_kvcache_block_size()
        self._validate_tensor_parallel_size()
        self._validate_batch_sizes()

        # [한국어] HuggingFace 모델 설정 로드 — hf_config 필드를 실제 객체로 채움
        # Load and validate HuggingFace config
        self._load_hf_config()

        # [한국어] 모델 max_position_embeddings 기반 max_model_len 자동 조정
        # Adjust max_model_len based on model capabilities
        self._adjust_max_model_len()

        # [한국어] max_num_batched_tokens >= max_model_len 최종 확인
        # Final validation
        self._validate_batch_token_constraints()

    def _validate_model_path(self) -> None:
        """Validate that model path exists or is a valid HuggingFace model ID."""
        # [한국어] 로컬 디렉토리면 검사 통과 — Path.is_dir()은 존재하는 디렉토리에만 True
        if Path(self.model).is_dir():
            return
        # [한국어] 절대 경로나 상대 경로로 시작하지 않으면 HF 모델 ID로 간주해 허용.
        # HF 모델 ID는 "facebook/opt-125m", "Qwen/Qwen3-0.6B" 처럼 슬래시만 포함.
        # Allow HuggingFace model IDs (e.g. "facebook/opt-125m", "Qwen/Qwen3-0.6B")
        # These don't start with /, ./, ~ and are not absolute paths
        if not self.model.startswith(("/", "./", "../", "~")):
            return
        # [한국어] 로컬 경로로 보이지만 디렉토리가 없으면 ValueError 발생
        raise ValueError(
            f"Model path '{self.model}' is not a valid directory. "
            f"Please ensure the model is properly downloaded and accessible."
        )

    def _validate_dtype(self) -> None:
        """Validate dtype is a recognized value."""
        # [한국어] 지원하는 dtype 문자열 목록 — 모델 로딩 시 torch.dtype으로 변환됨
        valid = ("auto", "float16", "bfloat16", "float32")
        if self.dtype not in valid:
            raise ValueError(f"dtype must be one of {valid}, got {self.dtype!r}")

    def _validate_eos(self) -> None:
        """Validate eos token ID."""
        # [한국어] -1(자동 감지) 또는 0 이상의 유효한 토큰 ID만 허용
        if self.eos < -1:
            raise ValueError(
                f"eos must be -1 (auto-detect) or a non-negative token ID, "
                f"got {self.eos}"
            )

    def _validate_num_kvcache_blocks(self) -> None:
        """Validate KV cache block count."""
        # [한국어] -1(자동) 또는 양의 정수만 허용. 0은 의미 없음(블록 0개 = KV 캐시 없음).
        if self.num_kvcache_blocks < -1 or self.num_kvcache_blocks == 0:
            raise ValueError(
                f"num_kvcache_blocks must be -1 (auto) or a positive integer, "
                f"got {self.num_kvcache_blocks}"
            )

    def _validate_device_memory_utilization(self) -> None:
        """Validate device memory utilization is in reasonable range."""
        # [한국어] [MIN_DEVICE_MEMORY_UTIL, MAX_DEVICE_MEMORY_UTIL] = [0.1, 1.0] 범위 확인
        if not (
            self.MIN_DEVICE_MEMORY_UTIL
            <= self.device_memory_utilization
            <= self.MAX_DEVICE_MEMORY_UTIL
        ):
            raise ValueError(
                f"device_memory_utilization must be between {self.MIN_DEVICE_MEMORY_UTIL} "
                f"and {self.MAX_DEVICE_MEMORY_UTIL}, got {self.device_memory_utilization}. "
                f"Values outside this range may cause OOM errors or underutilization."
            )

    def _validate_kvcache_block_size(self) -> None:
        """Validate KV cache block size for optimal performance."""
        # [한국어] FlashAttention 타일 계산 요구사항: BLOCK_SIZE_DIVISOR(64)의 배수만 허용
        if self.kvcache_block_size % self.BLOCK_SIZE_DIVISOR != 0:
            raise ValueError(
                f"kvcache_block_size must be divisible by {self.BLOCK_SIZE_DIVISOR} "
                f"for optimal performance, got {self.kvcache_block_size}. "
                f"Common values: 64, 128, 256."
            )

    def _validate_tensor_parallel_size(self) -> None:
        """Validate tensor parallel size for system compatibility."""
        # [한국어] [1, 8] 범위 확인 — 실용적인 GPU 클러스터 상한
        if not (
            self.MIN_TENSOR_PARALLEL_SIZE
            <= self.tensor_parallel_size
            <= self.MAX_TENSOR_PARALLEL_SIZE
        ):
            raise ValueError(
                f"tensor_parallel_size must be between {self.MIN_TENSOR_PARALLEL_SIZE} "
                f"and {self.MAX_TENSOR_PARALLEL_SIZE}, got {self.tensor_parallel_size}. "
                f"Higher values may not provide additional benefits and consume more memory."
            )

    def _validate_batch_sizes(self) -> None:
        """Validate batch size parameters are positive."""
        # [한국어] 배치 관련 파라미터 3개 모두 양수 확인
        if self.max_num_batched_tokens <= 0:
            raise ValueError(
                f"max_num_batched_tokens must be positive, "
                f"got {self.max_num_batched_tokens}"
            )
        if self.max_num_seqs <= 0:
            raise ValueError(f"max_num_seqs must be positive, got {self.max_num_seqs}")
        if self.max_model_len <= 0:
            raise ValueError(
                f"max_model_len must be positive, got {self.max_model_len}"
            )

    def _load_hf_config(self) -> None:
        """Load HuggingFace model configuration."""
        # [한국어] AutoConfig.from_pretrained()으로 모델 아키텍처 설정을 자동 감지·로드.
        # 로컬 캐시 우선(local_files_only=True), 없으면 네트워크 다운로드 폴백.
        try:
            self.hf_config = AutoConfig.from_pretrained(
                self.model,
                trust_remote_code=self.trust_remote_code,  # [한국어] 커스텀 모델 원격 코드 신뢰 여부
                local_files_only=True,  # [한국어] 오프라인 캐시 우선 시도
            )
        except OSError:
            # [한국어] 로컬 캐시 미스 → 네트워크에서 다운로드 (최초 실행 시 발생)
            # Fall back to online mode if not cached locally
            self.hf_config = AutoConfig.from_pretrained(
                self.model,
                trust_remote_code=self.trust_remote_code,
            )
        except Exception as e:
            # [한국어] 모델 경로 오류, 인터넷 없음, 잘못된 모델 ID 등 복합 에러 처리
            raise ValueError(
                f"Failed to load HuggingFace model configuration from {self.model}: {e}. "
                f"Please ensure the model is a valid HuggingFace model or local directory."
            ) from e

    def _adjust_max_model_len(self) -> None:
        """Automatically adjust max_model_len based on model capabilities."""
        # [한국어] 사용자가 지정한 max_model_len이 모델의 실제 위치 임베딩 범위나
        # 배치 크기 제한을 초과하면 자동으로 줄여 경고를 발생시킨다.
        # 조건: max_num_batched_tokens < max_model_len AND model_max_len < max_model_len
        # → 두 제약 중 작은 값으로 자동 조정
        if self.hf_config is None:
            return  # [한국어] HF config 미로드 시 조정 불가 (이미 에러가 발생했을 것)

        # [한국어] HF config에서 모델의 최대 위치 임베딩 수 조회
        # 없으면 DEFAULT_MAX_MODEL_LEN(4096) 폴백
        model_max_len: int = getattr(
            self.hf_config, "max_position_embeddings", self.DEFAULT_MAX_MODEL_LEN
        )
        # [한국어] 두 조건 모두 참일 때만 조정: 배치 제한 AND 모델 제한 모두 초과
        if (
            self.max_num_batched_tokens < self.max_model_len
            and model_max_len < self.max_model_len
        ):
            import warnings  # [한국어] 사용자에게 자동 조정 경고 (에러가 아닌 UserWarning)

            # [한국어] 두 제약 중 더 작은 값으로 조정 — 실제 처리 가능한 최대 컨텍스트
            new_max_model_len = min(model_max_len, self.max_num_batched_tokens)
            warnings.warn(
                f"auto-adjusting max_model_len from {self.max_model_len} "
                f"to {new_max_model_len} (model/batch constraints).",
                UserWarning,
                stacklevel=2,  # [한국어] 경고 위치를 Config() 호출 지점으로 표시
            )
            self.max_model_len = new_max_model_len  # [한국어] 자동 조정된 값으로 갱신

    def _validate_batch_token_constraints(self) -> None:
        """Verify batch size is sufficient for model length requirements."""
        # [한국어] max_num_batched_tokens < max_model_len이면 단일 긴 시퀀스도 처리 불가.
        # Prefill 단계에서 max_model_len짜리 시퀀스 1개가 max_num_batched_tokens를 초과하므로 에러.
        if self.max_num_batched_tokens < self.max_model_len:
            raise ValueError(
                f"max_num_batched_tokens ({self.max_num_batched_tokens}) "
                f"must be >= max_model_len ({self.max_model_len}) "
                f"to accommodate the full context length in a single batch."
            )

    def __repr__(self) -> str:
        """Return a detailed string representation of the configuration.

        Returns:
            A formatted string showing all configuration parameters.
        """
        # [한국어] 디버깅·로깅용 가독성 있는 문자열 표현.
        # 전체 필드 중 사용자가 가장 자주 확인하는 핵심 10개 파라미터만 포함.
        config_items = []
        for field_name in [
            "model",                     # [한국어] 모델 경로/ID
            "max_num_batched_tokens",    # [한국어] 배치 최대 토큰 수
            "max_num_seqs",              # [한국어] 최대 동시 시퀀스 수
            "max_model_len",             # [한국어] 최대 시퀀스 길이
            "device_memory_utilization", # [한국어] 디바이스 메모리 사용률
            "tensor_parallel_size",      # [한국어] TP 프로세스 수
            "enforce_eager",             # [한국어] CUDA Graph 비활성화 여부
            "kvcache_block_size",        # [한국어] KV 캐시 블록 크기
            "num_kvcache_blocks",        # [한국어] KV 캐시 총 블록 수
            "eos",                       # [한국어] EOS 토큰 ID
        ]:
            value = getattr(self, field_name, None)  # [한국어] 속성 값 취득 (없으면 None)
            config_items.append(f"{field_name}={value!r}")  # [한국어] repr 형식으로 포맷
        return f"Config({', '.join(config_items)})"  # [한국어] "Config(model=..., ...)" 형식 반환
