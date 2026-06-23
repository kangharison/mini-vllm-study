"""
[한국어 설명] 모델 매니저 — 모델 로드 및 생명주기 관리 (manager.py)

=== 파일의 역할 ===
이 파일은 ModelManager 클래스를 제공한다. 모델의 로드, 검증, 토크나이저 초기화,
디바이스 설정, 자원 해제를 담당하는 단일 책임 클래스다.
InferenceExecutor가 모델 객체를 직접 다루는 대신 ModelManager를 통해
모델 생명주기 전체를 위임한다.
컨텍스트 매니저(__enter__/__exit__) 패턴으로 안전한 자원 관리도 지원한다.

=== 전체 아키텍처에서의 위치 ===
아키텍처 계층:
  LLMEngine.__init__() → ModelRunner.__init__() → ModelManager.__init__()
                       → ModelManager.initialize()
                           → _setup_device()
                           → _validate_model_path()
                           → _load_tokenizer()
                           → _load_model()           ← create_model() + load_model() 호출
                           → _validate_model_compatibility()

  InferenceExecutor가 model, tokenizer를 ModelManager로부터 받아 실제 추론에 사용.

실행 컨텍스트:
  Rank 0 메인 프로세스에서만 실행 (토크나이저 로드, 모델 로드, 디바이스 설정).
  Worker(Rank>0) 프로세스는 독립적으로 자체 ModelManager를 초기화.

=== 타 모듈과의 연결 ===
의존(import):
  - minivllm.config.Config         : 엔진 설정 (model 경로, dtype, TP 크기 등)
  - minivllm.models.registry       : create_model() — HF config → 모델 클래스 인스턴스화
  - minivllm.utils.device          : get_current_device(), validate_device(), empty_cache()
  - minivllm.utils.loader          : load_model() — safetensors 파일에서 가중치 로드
  - transformers.AutoConfig        : HuggingFace config 자동 로드
  - transformers.AutoTokenizer     : 토크나이저 자동 로드

피의존(이 파일을 사용하는 곳):
  - minivllm/engine/model_runner.py (또는 LLMEngine) → ModelManager 인스턴스화
  - minivllm/models/__init__.py    → 패키지 공개 API로 재수출

데이터 흐름:
  Config(model 경로) → AutoConfig 로드 → hf_config
  → create_model(hf_config) → 모델 인스턴스 (가중치 미로드)
  → load_model(model, model_path) → safetensors 가중치 로드 + weight_loader 적용
  → model.to(device, dtype) → GPU 이동
  → AutoTokenizer → tokenizer

=== 주요 함수/구조체 요약 ===
  ModelManager.initialize()              : 전체 초기화 순서 조율 (device → tokenizer → model → 검증)
  ModelManager._load_model()             : create_model + load_model + dtype 변환 + GPU 이동
  ModelManager._load_tokenizer()         : 로컬 캐시 우선 시도 → 실패 시 온라인 폴백
  ModelManager._validate_model_compatibility(): vocab_size/hidden_size/num_heads 양수 여부 검증
  ModelManager.get_model_info()          : 로드된 모델 정보를 딕셔너리로 반환
  ModelManager.cleanup()                 : 모델/토크나이저 del + 디바이스 캐시 비우기
"""

"""Model Manager module for handling model loading and lifecycle.

This module provides the ModelManager class which is responsible for:
- Loading pre-trained language models
- Managing model lifecycle
- Model validation and compatibility checks
- Resource allocation and cleanup
"""

from typing import Any  # [한국어] get_model_info() 반환 타입 dict[str, Any] 힌트용

import torch  # [한국어] dtype 매핑(torch.float16, bfloat16, float32) 및 모델 이동에 사용
from transformers import AutoConfig, AutoTokenizer
# [한국어] AutoConfig: HuggingFace config 자동 추론 로드 (_load_model에서 hf_config 없을 때 사용)
# [한국어] AutoTokenizer: 모델 타입에 맞는 토크나이저 자동 선택 (_load_tokenizer에서 사용)

from minivllm.config import Config  # [한국어] 엔진 전역 설정 (model 경로, dtype, TP 크기 등)
from minivllm.models.registry import create_model
# [한국어] HF config → 모델 클래스 인스턴스화 팩토리 함수
from minivllm.utils.device import (
    empty_cache,          # [한국어] 현재 디바이스의 메모리 캐시 비우기 (CUDA/NPU/XPU)
    get_current_device,   # [한국어] 현재 사용 가능한 가속기 디바이스 자동 감지
    validate_device,      # [한국어] 감지된 디바이스의 유효성 검사
)
from minivllm.utils.loader import load_model
# [한국어] safetensors 파일에서 가중치를 읽어 모델 파라미터에 로드하는 함수
from minivllm.utils.logger_utils import get_logger  # [한국어] 모듈별 로거 생성

logger = get_logger(__name__)  # [한국어] 이 모듈 전용 로거 (minivllm.models.manager)

__all__ = ["ModelManager"]  # [한국어] 패키지 공개 API — 외부에서 import 가능한 이름


class ModelManager:
    """Manages model loading, lifecycle, and resource allocation.

    This class handles all model-related operations including loading,
    validation, and resource management. It isolates model management
    logic from the execution logic.

    Attributes:
        config: Engine configuration.
        device: Device where the model is loaded.
        model: The loaded language model.
        tokenizer: Tokenizer for text processing.
        model_type: Type of model (qwen2, qwen3, opt).

    [한국어]
    ModelManager - 모델 로드, 생명주기, 자원 할당 관리 클래스

    추론 엔진(InferenceExecutor/LLMEngine)에서 모델 관련 로직을 분리해
    단일 책임 원칙을 실현한다.

    필드:
    """

    def __init__(self, config: Config) -> None:
        """Initialize the model manager.

        Args:
            config: Engine configuration with model path and settings.

        [한국어]
        ModelManager.__init__ - 초기 상태 설정 (실제 초기화는 initialize()에서 수행)

        @config: Config 인스턴스 — model 경로, dtype, tensor_parallel_size,
                 use_buffered_page_attention 등을 포함.

        __init__은 파라미터를 저장만 하고 실제 모델/토크나이저 로드는 하지 않는다.
        이 지연 초기화(lazy initialization) 패턴은 에러 처리와 컨텍스트 매니저 사용을 용이하게 한다.

        호출 체인:
          LLMEngine.__init__() / ModelRunner.__init__() → [이 함수]
          → (나중에 별도로) self.initialize() 호출
        """
        self.config = config   # [한국어] 엔진 설정 보존 — model 경로, dtype 등 참조에 사용
        self.device = None     # [한국어] 초기 미설정. initialize() → _setup_device()에서 설정됨.
        self.model = None      # [한국어] 초기 미로드. initialize() → _load_model()에서 로드됨.
        self.tokenizer = None  # [한국어] 초기 미로드. initialize() → _load_tokenizer()에서 로드됨.
        self.model_type = None # [한국어] 모델 타입 문자열 (예: "qwen2", "opt"). _load_model()에서 설정됨.
        self._model_config = None
        # [한국어] HuggingFace 모델 config 캐시.
        # _load_model()에서 model.config로 설정, _validate_model_compatibility()에서 참조.

        logger.debug("ModelManager initialized for model: %s", config.model)
        # [한국어] 초기화 완료 로그 (DEBUG 수준 — 운영 환경에서는 출력 안 됨)

    def initialize(self) -> None:
        """Initialize model manager and load the model.

        Raises:
            RuntimeError: If device validation or model loading fails.
            ValueError: If model configuration is invalid.

        [한국어]
        ModelManager.initialize - 전체 초기화 순서 조율 메서드

        @return: None (성공 시)
        @raises RuntimeError: 디바이스 설정 또는 모델 로드 실패 시
        @raises ValueError: 모델 config가 유효하지 않을 시

        초기화 순서:
          1. _setup_device()              : 가속기 감지 및 유효성 검사
          2. _validate_model_path()       : model 경로 비어 있지 않은지 검사
          3. _load_tokenizer()            : 토크나이저 로드 (로컬 우선 → 온라인 폴백)
          4. _load_model()                : 모델 인스턴스화 + 가중치 로드 + GPU 이동
          5. _validate_model_compatibility(): 핵심 config 값 양수 여부 검사

        컨텍스트 매니저 사용 시 __enter__가 이 메서드를 호출하므로
        `with ModelManager(config) as mm:` 형태로 안전하게 사용 가능.

        호출 체인:
          ModelRunner.__init__() → [이 함수] (또는 __enter__가 호출)
        """
        self._setup_device()              # [한국어] 1단계: 디바이스 감지 및 검증
        self._validate_model_path()       # [한국어] 2단계: 모델 경로 유효성 검사
        self._load_tokenizer()            # [한국어] 3단계: 토크나이저 로드
        self._load_model()                # [한국어] 4단계: 모델 로드 (가중치 포함)
        self._validate_model_compatibility()  # [한국어] 5단계: config 값 검증

        logger.info(
            f"Model manager initialized successfully. "
            f"Model: {self.model_type}, Device: {self.device}"
        )
        # [한국어] 전체 초기화 완료 로그 (INFO 수준 — 운영에서도 출력됨)

    def _setup_device(self) -> None:
        """Setup and validate the target device.

        [한국어]
        _setup_device - 가속기 디바이스 감지 및 유효성 검사

        @raises RuntimeError: 디바이스 감지/검증 실패 시 (CUDA/NPU 미설치 등)

        get_current_device()는 CUDA → NPU → XPU → MPS → MLU → MUSA → CPU 순서로
        가용한 디바이스를 자동 감지한다.
        validate_device()는 감지된 디바이스가 실제로 사용 가능한지 확인한다.

        호출 체인:
          initialize() → [이 함수] → get_current_device() → validate_device()
        """
        try:
            self.device = get_current_device()
            # [한국어] 현재 환경에서 가용한 가속기 디바이스 자동 감지.
            # 반환값: "cuda", "npu", "xpu", "mps", "cpu" 등의 디바이스 문자열
            validate_device(self.device)
            # [한국어] 감지된 디바이스가 실제로 초기화/사용 가능한지 검사.
            # 예: CUDA가 감지됐으나 드라이버 문제 시 RuntimeError 발생
            logger.debug("Device setup successful: %s", self.device)
        except Exception as e:
            raise RuntimeError(f"Failed to setup device: {e}") from e
            # [한국어] 디바이스 설정 실패 시 RuntimeError로 래핑해 재발생 — 원인 체인 유지

    def _validate_model_path(self) -> None:
        """Validate the model path and configuration.

        [한국어]
        _validate_model_path - 모델 경로 유효성 검사

        @raises ValueError: config.model이 빈 문자열이거나 None인 경우

        현재는 빈 경로 여부만 검사한다. 실제 파일 존재 여부는 _load_model()의
        AutoConfig.from_pretrained() 및 load_model()에서 검사된다.

        호출 체인:
          initialize() → [이 함수]
        """
        if not self.config.model:
            # [한국어] model 경로가 None 또는 빈 문자열이면 즉시 에러 — 조기 실패(fail-fast) 원칙
            raise ValueError("Model path cannot be empty")
        # Additional validation can be added here
        logger.debug("Model path validation passed: %s", self.config.model)

    def _load_tokenizer(self) -> None:
        """Load the tokenizer for the model.

        [한국어]
        _load_tokenizer - 모델 토크나이저 로드 (로컬 캐시 우선 → 온라인 폴백)

        @raises RuntimeError: 로컬 및 온라인 로드 모두 실패 시

        로드 전략:
          1. 로컬 캐시 시도 (local_files_only=True): HuggingFace 캐시 디렉토리에서 로드.
             오프라인 환경 또는 이미 다운로드된 경우 빠르게 성공.
          2. OSError 발생 시 온라인 모드(local_files_only 없음)로 재시도:
             HuggingFace Hub에서 다운로드.

        pad_token 설정:
          일부 모델(GPT-2 등)은 pad_token이 없다. 배치 처리나 padding 연산에서
          pad_token이 필요할 수 있으므로, 없으면 eos_token으로 대체 설정.

        실행 컨텍스트: Rank 0 메인 프로세스에서만 실행.
        Worker 프로세스는 토크나이저가 불필요하거나 별도 로드.

        호출 체인:
          initialize() → [이 함수] → AutoTokenizer.from_pretrained()
        """
        try:
            self.tokenizer = AutoTokenizer.from_pretrained(
                self.config.model,
                trust_remote_code=True,   # [한국어] 모델 repo의 커스텀 코드 신뢰 허용
                use_fast=True,            # [한국어] Rust 기반 Fast 토크나이저 우선 사용 (속도 향상)
                local_files_only=True,    # [한국어] HuggingFace 로컬 캐시만 사용 (온라인 다운로드 차단)
            )

            # Set padding token if not present
            if self.tokenizer.pad_token is None:
                # [한국어] pad_token 미설정 시 eos_token으로 대체.
                # GPT-2 등 pad_token 없는 모델에서 배치 패딩 에러 방지.
                self.tokenizer.pad_token = self.tokenizer.eos_token

            logger.debug(
                f"Tokenizer loaded successfully: {type(self.tokenizer).__name__}"
            )
        except OSError:
            # Fall back to online mode if not cached locally
            # [한국어] 로컬 캐시에 없으면 온라인 다운로드 모드로 재시도
            self.tokenizer = AutoTokenizer.from_pretrained(
                self.config.model,
                trust_remote_code=True,  # [한국어] 커스텀 코드 신뢰
                use_fast=True,           # [한국어] Fast 토크나이저 우선
                # local_files_only 없음 → 온라인 다운로드 허용
            )
            if self.tokenizer.pad_token is None:
                self.tokenizer.pad_token = self.tokenizer.eos_token
                # [한국어] 온라인 로드 후에도 pad_token 검사 및 eos 대체
            logger.debug(
                f"Tokenizer loaded successfully (online): "
                f"{type(self.tokenizer).__name__}"
            )
        except Exception as e:
            raise RuntimeError(f"Failed to load tokenizer: {e}") from e
            # [한국어] OSError 외의 예외(권한 문제, 잘못된 경로 등)는 RuntimeError로 래핑

    def _load_model(self) -> None:
        """Load the model based on configuration.

        [한국어]
        _load_model - 모델 인스턴스화 + 가중치 로드 + dtype/디바이스 이동

        @raises RuntimeError: 모델 로드 또는 dtype 변환 실패 시

        처리 순서:
          1. hf_config 확인/로드: config.hf_config가 없으면 AutoConfig로 직접 로드.
          2. use_buffered_page_attention 주입: 런타임 설정을 hf_config에 추가
             → 각 모델 클래스가 __init__에서 getattr(config, "use_buffered_page_attention", False)로 읽음.
          3. create_model(hf_config): registry의 SUPPORTED_MODELS에서 모델 클래스 찾아 인스턴스화.
             가중치는 이 시점에 아직 랜덤 초기화 상태.
          4. load_model(model, model_path): safetensors 파일에서 가중치 로드.
             model.load_weights() 또는 packed_modules_mapping 기반 weight_loader 호출.
          5. dtype 변환 + GPU 이동:
             config.dtype이 "auto"가 아니면 지정된 dtype으로 변환 후 디바이스로 이동.
             "auto"이면 모델 원본 dtype 유지 후 디바이스만 이동.

        dtype 매핑:
          "float16"  → torch.float16  (FP16, 기본 GPU 추론)
          "bfloat16" → torch.bfloat16 (BF16, Ampere+ 권장)
          "float32"  → torch.float32  (FP32, CPU 또는 정밀도 요구 시)

        실행 컨텍스트: Rank 0 메인 프로세스 (CPU에서 가중치 로드 후 GPU 이동).

        호출 체인:
          initialize() → [이 함수]
          → create_model() → load_model() → model.to(device, dtype)
        """
        try:
            if not self.config.hf_config:
                # [한국어] LLMEngine에서 hf_config를 미리 로드하지 않은 경우 직접 로드
                logger.warning("HF config missing in Config, loading manually")
                self.config.hf_config = AutoConfig.from_pretrained(
                    self.config.model, trust_remote_code=True
                    # [한국어] HuggingFace Hub 또는 로컬에서 모델 config 자동 로드
                )

            # Attach runtime config to hf_config so layers can read it
            self.config.hf_config.use_buffered_page_attention = (
                self.config.use_buffered_page_attention
            )
            # [한국어] 런타임 설정(BufferedPageAttention 사용 여부)을 hf_config 속성으로 주입.
            # 모델 레이어(__init__의 getattr(config, "use_buffered_page_attention", False))가
            # 이 값을 읽어 Attention 백엔드를 선택한다.
            self.model = create_model(self.config.hf_config)
            # [한국어] registry.py의 SUPPORTED_MODELS에서 모델 클래스를 찾아 인스턴스화.
            # 이 시점의 파라미터는 랜덤 초기화 상태 (가중치 미로드).
            self.model_type = (
                type(self.model).__name__.replace("ForCausalLM", "").lower()
            )
            # [한국어] 모델 타입 문자열 추출.
            # 예: "Qwen2ForCausalLM" → "qwen2", "OPTForCausalLM" → "opt"
            # ForCausalLM 접미사 제거 후 소문자 변환.

            load_model(self.model, self.config.model)
            # [한국어] safetensors 파일에서 가중치 로드.
            # loader.py의 load_model()이 모델 파일 탐색 → 가중치 읽기 → weight_loader 호출.
            # 이 시점까지 모델은 CPU에 있음 (대규모 모델은 CPU 메모리에서 처리 후 이동).

            # Apply configured dtype and move to device in one call
            if self.config.dtype != "auto":
                # [한국어] dtype이 "auto"가 아니면 명시된 dtype으로 변환
                dtype_map = {
                    "float16": torch.float16,    # [한국어] FP16: 절반 정밀도 (GPU 추론 기본)
                    "bfloat16": torch.bfloat16,  # [한국어] BF16: Ampere+ GPU 권장 (수치 안정성 높음)
                    "float32": torch.float32,    # [한국어] FP32: 전체 정밀도 (CPU 또는 정밀도 요구 시)
                }
                target_dtype = dtype_map.get(str(self.config.dtype).lower())
                # [한국어] config.dtype 문자열(소문자 변환)로 torch.dtype 조회
                if target_dtype is not None and self.device:
                    self.model = self.model.to(device=self.device, dtype=target_dtype)
                    # [한국어] dtype 변환 + 디바이스 이동을 하나의 .to() 호출로 처리 (메모리 효율)
                elif target_dtype is not None:
                    self.model = self.model.to(target_dtype)
                    # [한국어] 디바이스 없이 dtype만 변환 (device=None인 엣지 케이스)
                elif self.device:
                    self.model.to(self.device)
                    # [한국어] dtype 미지원 문자열이면 dtype 변환 없이 디바이스만 이동
            elif self.device:
                self.model.to(self.device)
                # [한국어] dtype="auto": 원본 dtype 유지, 디바이스만 이동

            self._model_config = self.model.config
            # [한국어] 모델의 HF config를 캐시 — _validate_model_compatibility()에서 참조
            logger.info("Model loaded successfully: %s", self.model_type)

        except Exception as e:
            logger.exception("Failed to load model")
            raise RuntimeError(f"Failed to load model: {e}") from e
            # [한국어] 모든 예외를 RuntimeError로 래핑 — 로그 후 재발생

    def _validate_model_compatibility(self) -> None:
        """Validate model compatibility with current configuration.

        [한국어]
        _validate_model_compatibility - 로드된 모델의 핵심 config 값 검증

        @raises RuntimeError: 모델이 올바르게 로드되지 않은 경우
        @raises ValueError: vocab_size/hidden_size/num_attention_heads가 0 이하인 경우

        검사 항목:
          - vocab_size > 0: 어휘 크기. 0이면 임베딩/LM head 동작 불가.
          - hidden_size > 0: 은닉 차원. 0이면 레이어 전체 동작 불가.
          - num_attention_heads > 0: 어텐션 헤드 수. 0이면 어텐션 불가.

        GPT-2: n_embd(hidden_size 대체), n_head(num_attention_heads 대체) 속성 이름 다름
        → getattr 폴백으로 처리.

        호출 체인:
          initialize() → [이 함수]
        """
        if not self.model or not self._model_config:
            # [한국어] 모델 또는 config가 없으면 _load_model()이 실패한 것
            raise RuntimeError("Model not loaded properly")

        vocab_size = getattr(self._model_config, "vocab_size", 0)
        # [한국어] 어휘 크기. GPT-2/Qwen/OPT 모두 "vocab_size" 속성 사용.
        hidden_size = getattr(
            self._model_config,
            "hidden_size",
            getattr(self._model_config, "n_embd", 0),
        )
        # [한국어] 은닉 차원. Qwen/OPT는 "hidden_size", GPT-2는 "n_embd".
        # hidden_size가 없으면 n_embd로 폴백.
        num_heads = getattr(
            self._model_config,
            "num_attention_heads",
            getattr(self._model_config, "n_head", 0),
        )
        # [한국어] 어텐션 헤드 수. Qwen/OPT는 "num_attention_heads", GPT-2는 "n_head".

        if vocab_size <= 0:
            raise ValueError(f"Invalid vocab_size: {vocab_size}")
            # [한국어] vocab_size가 0 이하이면 임베딩/LM head 동작 불가 → 즉시 에러
        if hidden_size <= 0:
            raise ValueError(f"Invalid hidden_size: {hidden_size}")
            # [한국어] hidden_size가 0 이하이면 레이어 전체 동작 불가 → 즉시 에러
        if num_heads <= 0:
            raise ValueError(f"Invalid num_attention_heads: {num_heads}")
            # [한국어] 헤드 수가 0 이하이면 어텐션 불가 → 즉시 에러

        logger.debug(
            f"Model compatibility validated: vocab={vocab_size}, "
            f"hidden={hidden_size}, heads={num_heads}"
        )

    def get_model_info(self) -> dict[str, Any]:
        """Get information about the loaded model.

        Returns:
            Dictionary containing model information.

        [한국어]
        get_model_info - 로드된 모델의 주요 정보를 딕셔너리로 반환

        @return: {
            "model_type": 모델 타입 문자열 (예: "qwen2"),
            "device": 디바이스 문자열 (예: "cuda:0"),
            "vocab_size": 어휘 크기,
            "hidden_size": 은닉 차원,
            "num_layers": 레이어 수,
            "num_heads": 어텐션 헤드 수,
            "dtype": dtype 문자열,
            "tensor_parallel_size": TP 크기
          }
          모델이 로드되지 않은 경우 빈 딕셔너리 반환.

        호출 체인:
          LLMEngine (또는 디버깅/로깅 코드) → [이 함수]
        """
        if not self.model:
            return {}  # [한국어] 모델 미로드 시 빈 딕셔너리 반환 (에러 대신 안전 반환)

        return {
            "model_type": self.model_type,
            # [한국어] 모델 타입 (예: "qwen2", "qwen3", "opt", "gpt2")
            "device": str(self.device),
            # [한국어] 실행 디바이스 (예: "cuda", "cpu")
            "vocab_size": getattr(self._model_config, "vocab_size", None),
            # [한국어] 어휘 크기 — 없으면 None
            "hidden_size": getattr(self._model_config, "hidden_size", None),
            # [한국어] 은닉 차원 — 없으면 None (GPT-2는 n_embd이므로 None일 수 있음)
            "num_layers": getattr(self._model_config, "num_hidden_layers", None),
            # [한국어] 디코더 레이어 수 — GPT-2는 n_layer이므로 None일 수 있음
            "num_heads": getattr(self._model_config, "num_attention_heads", None),
            # [한국어] 어텐션 헤드 수 — GPT-2는 n_head이므로 None일 수 있음
            "dtype": str(self.config.dtype),
            # [한국어] 설정된 dtype 문자열 (예: "float16", "bfloat16", "auto")
            "tensor_parallel_size": self.config.tensor_parallel_size,
            # [한국어] 텐서 병렬 크기 (1: 단일 GPU, N: N-way TP)
        }

    def cleanup(self) -> None:
        """Clean up resources and free memory.

        [한국어]
        cleanup - 모델/토크나이저 자원 해제 및 디바이스 캐시 비우기

        사용 순서:
          1. self.model 삭제: 파라미터 텐서 참조 해제 (Python GC에 반환)
          2. self.tokenizer 삭제: 토크나이저 객체 참조 해제
          3. empty_cache(): CUDA/NPU/XPU 메모리 캐시 명시적 해제
             (Python GC가 즉시 메모리를 반환하지 않을 수 있으므로 명시적 호출)

        컨텍스트 매니저의 __exit__에서 자동 호출된다.
        `with ModelManager(config) as mm:` 블록 종료 시 자동 실행.

        호출 체인:
          __exit__() → [이 함수] 또는 명시적 호출
        """
        if self.model is not None:
            del self.model      # [한국어] 모델 파라미터 참조 해제 (Python GC 대상으로 전환)
            self.model = None   # [한국어] 참조 None 설정 (이중 해제 방지 및 상태 일관성)

        if self.tokenizer is not None:
            del self.tokenizer       # [한국어] 토크나이저 객체 참조 해제
            self.tokenizer = None    # [한국어] 참조 None 설정

        # Clear cache for the current device (CUDA/NPU/XPU)
        empty_cache()
        # [한국어] 디바이스 메모리 캐시 명시적 해제.
        # CUDA의 경우 torch.cuda.empty_cache() 호출.
        # Python del만으로는 GPU 메모리가 즉시 반환되지 않으므로 명시적 해제 필요.

        logger.debug("Model manager cleanup completed")

    def __enter__(self) -> "ModelManager":
        """Context manager entry.

        [한국어]
        __enter__ - 컨텍스트 매니저 진입점 (with 블록 시작 시 호출)

        @return: 초기화된 self 반환 — `with ModelManager(config) as mm:` 에서 mm이 이 객체

        initialize()를 호출해 모델 로드를 수행한다.
        초기화 실패 시 예외가 전파되고 __exit__는 호출되지 않는다.

        호출 체인:
          with ModelManager(config) as mm → [이 함수] → initialize()
        """
        self.initialize()   # [한국어] 전체 초기화 (디바이스 → 토크나이저 → 모델 → 검증)
        return self         # [한국어] 초기화된 self 반환 (with ... as mm 변수에 바인딩)

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        """Context manager exit.

        [한국어]
        __exit__ - 컨텍스트 매니저 종료점 (with 블록 종료 또는 예외 발생 시 호출)

        @exc_type: 예외 타입 (예외 없으면 None)
        @exc_val : 예외 인스턴스 (예외 없으면 None)
        @exc_tb  : 트레이스백 (예외 없으면 None)
        @return  : None (예외 억제 안 함 — 발생한 예외는 그대로 전파)

        cleanup()을 호출해 모델/토크나이저 자원을 안전하게 해제한다.
        정상 종료 및 예외 발생 모두에서 cleanup이 실행되므로 자원 누수 방지.

        호출 체인:
          with 블록 종료 / 예외 발생 → [이 함수] → cleanup()
        """
        self.cleanup()
        # [한국어] 예외 여부와 무관하게 자원 해제 보장.
        # None 반환 → 예외를 억제하지 않음 (발생한 예외는 호출자에게 전파)
