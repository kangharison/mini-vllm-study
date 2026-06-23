# [한국어] mini-vLLM 패키지 최상위 공개 API 초기화 모듈 (minivllm/__init__.py)
#
# === 파일의 역할 ===
# 이 파일은 `minivllm` 패키지의 최상위 공개 인터페이스를 정의한다.
# 사용자가 `from minivllm import LLM, SamplingParams, Config`처럼
# 단일 네임스페이스에서 핵심 클래스를 임포트할 수 있도록 재수출한다.
# 또한 화웨이 NPU 초기화 전 불필요한 경고 로그를 억제하는 환경변수를 설정한다.
# 의존성(torch, transformers, flash-attn 등) 임포트 실패 시 경고만 내고 계속 진행해
# 설치 문제를 부드럽게 처리한다.
#
# === 전체 아키텍처에서의 위치 ===
# 패키지 최상위 진입점 — 사용자가 가장 먼저 접촉하는 파일.
# 호출 체인:
#   import minivllm 또는 from minivllm import LLM
#     → 이 파일 실행 (환경변수 설정, 서브모듈 임포트)
#         → minivllm.config.Config
#         → minivllm.llm.LLM  (→ LLMEngine)
#         → minivllm.sampling_params.SamplingParams
#         → minivllm.engine.sequence.Sequence, SequenceStatus
# 실행 컨텍스트: Python 임포트 시스템 — 첫 임포트 시 1회 실행, 이후 캐시됨.
#
# === 타 모듈과의 연결 ===
# 재수출하는 심볼:
#   Config          : config.py — 엔진 전체 설정
#   SamplingParams  : sampling_params.py — 토큰 샘플링 파라미터
#   LLM             : llm.py — 사용자 진입점 LLM 클래스
#   Sequence        : engine/sequence.py — 추론 요청 1개의 상태 단위
#   SequenceStatus  : engine/sequence.py — 시퀀스 상태 열거형(WAITING/RUNNING/FINISHED)
# 의존하는 외부 패키지 (ImportError 시 경고 처리):
#   torch, transformers, flash-attn, triton, xxhash
#
# === 주요 함수/구조체 요약 ===
# __version__  : 패키지 버전 문자열
# __author__   : 기여자 이름
# __all__      : 공개 API 심볼 목록 (ImportError 시 빈 리스트)

"""Mini-vLLM: A lightweight language model inference engine.

Mini-vLLM is a streamlined implementation of a language model inference
engine with support for:
- Token-level sequence management
- KV cache with block-level management and prefix caching
- Configurable sampling parameters
- Efficient batching and scheduling
- Multi-device tensor parallelism (CUDA, NPU, XPU, etc.)
- Device graph optimization for decode phase (CUDA Graph on CUDA devices)
- Multi-device support (CUDA, NPU, XPU, MPS, MLU, MUSA)

The main entry point is the LLM class, which provides a simple interface
for text generation on pre-trained language models.

Quick Start:
    >>> from minivllm import LLM, SamplingParams
    >>> from minivllm.config import Config
    >>>
    >>> config = Config(model="meta-llama/Llama-2-7b")
    >>> llm = LLM(config)
    >>> outputs = llm.generate(
    ...     ["Once upon a time"],
    ...     SamplingParams(max_tokens=50)
    ... )
    >>> print(outputs[0]['text'])

Core Modules:
    config: Configuration management for the engine
    sampling_params: Text generation sampling parameters
    llm: Main user-facing LLM interface
    engine.sequence: Sequence management and state handling
    engine.scheduler: Sequence scheduling and KV cache management
    engine.block_manager: Block-based KV cache allocation
    engine.llm_engine: Main inference engine orchestration
    engine.model_runner: Model execution and distributed inference
"""

import os  # [한국어] NPU 관련 환경변수 설정에 사용 (os.environ.setdefault)

# [한국어] NPU(화웨이 Ascend) C++ 런타임이 초기화 전 출력하는 불필요한 경고 억제.
# W527("Cannot create tensor with internal format")은 무해하지만 noisy한 메시지.
# ASCEND_GLOBAL_LOG_LEVEL=3(ERROR만)으로 설정해 WARNING 레벨 SLog를 억제.
# setdefault: 이미 설정된 환경변수는 덮어쓰지 않아 사용자 커스텀 설정 존중.
# Suppress NPU C++ compiler warnings early, before torch/npu runtime init.
# W527: "Cannot create tensor with interal format" is harmless but noisy.
# ASCEND_GLOBAL_LOG_LEVEL=3 (ERROR only) suppresses WARNING-level SLog.
os.environ.setdefault("ASCEND_SLOG_PRINT_TO_STDOUT", "0")  # [한국어] SLog 표준 출력 비활성화
os.environ.setdefault("ASCEND_GLOBAL_LOG_LEVEL", "3")       # [한국어] 로그 레벨 3(ERROR만 출력)

# [한국어] 패키지 버전 문자열 — pip show minivllm 또는 minivllm.__version__으로 확인 가능
__version__ = "0.1.0"
# [한국어] 기여자 문자열 — 패키지 메타데이터로 활용
__author__ = "Mini-vLLM Contributors"

# [한국어] 패키지 공개 API 임포트 — 사용자가 `from minivllm import LLM`처럼 사용 가능하게 재수출.
# ImportError가 발생하면 의존성 미설치 경고만 내고 계속 진행 (패키지 임포트 자체는 성공).
# 이를 통해 일부 의존성이 없는 환경에서도 패키지를 조건부로 사용할 수 있음.
# Public API - import main classes for convenience
try:
    from minivllm.config import Config                          # [한국어] 엔진 전역 설정 dataclass
    from minivllm.engine.sequence import Sequence, SequenceStatus  # [한국어] 추론 요청 상태 단위
    from minivllm.llm import LLM                               # [한국어] 사용자 진입점 LLM 클래스
    from minivllm.sampling_params import SamplingParams         # [한국어] temperature/top_k/p 등 샘플링 파라미터

    # [한국어] 패키지 공개 API 목록 — from minivllm import * 시 이 심볼들만 노출
    __all__ = [
        "Config",           # [한국어] 엔진 설정
        "SamplingParams",   # [한국어] 샘플링 파라미터
        "LLM",              # [한국어] 사용자 진입점 LLM
        "Sequence",         # [한국어] 추론 요청 상태 단위
        "SequenceStatus",   # [한국어] WAITING / RUNNING / FINISHED 상태 열거형
    ]
except ImportError as e:
    # [한국어] 의존성(torch, transformers, flash-attn, triton, xxhash 등) 미설치 시 처리.
    # 에러로 프로그램을 중단하지 않고 경고만 발생시켜 패키지 임포트는 성공하게 함.
    # 사용자는 경고 메시지의 설치 안내를 따라 의존성을 설치해야 실제 추론 가능.
    import warnings

    warnings.warn(
        f"Failed to import some modules from minivllm: {e}. "
        f"Make sure all required dependencies are installed: "
        f"torch, transformers, flash-attn, triton, xxhash. "  # [한국어] 필수 의존성 목록
        f"Some functionality may be unavailable.",
        stacklevel=2,  # [한국어] 경고 위치를 import 호출 지점으로 표시
    )
    __all__ = []  # [한국어] 임포트 실패 시 공개 API 없음 — 빈 목록으로 안전하게 처리
