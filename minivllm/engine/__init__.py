"""Engine module for mini-vLLM.

This module contains the core engine components for managing
LLM inference, including:

Core Components:
    Sequence: Represents and manages individual generation requests
    SequenceStatus: Enumeration of possible sequence states
    BlockManager: Manages KV cache block allocation and prefix caching
    Scheduler: Schedules sequences for prefill and decode phases
    InferenceExecutor: Handles model inference execution with optimizations
    DistributedManager: Manages distributed inference coordination
    ModelRunner: Main engine orchestration
    LLMEngine: High-level engine interface
"""

# [한국어] engine 패키지 공개 API 패키지 초기화 모듈 (engine/__init__.py)
#
# === 파일의 역할 ===
# minivllm.engine 패키지의 공개 API를 하나의 네임스페이스로 재수출한다.
# 외부 코드(llm.py, 테스트, 예제)는 engine 서브모듈 경로를 직접 참조하지 않고
# `from minivllm.engine import LLMEngine, Sequence` 형태로 간결하게 임포트할 수 있다.
# Python 관례상 __all__ 목록은 `from package import *` 시 노출되는 심볼을 제한하며,
# IDE의 자동완성과 정적 분석 도구가 패키지 공개 범위를 인식하는 데에도 사용된다.
#
# === 전체 아키텍처에서의 위치 ===
# mini-vLLM 계층 구조:
#   llm.py (사용자 API)
#     └─ LLMEngine (생성 루프 오케스트레이터)
#          ├─ Scheduler (prefill/decode 스케줄링 + 선점)
#          │    └─ BlockManager (PagedAttention KV 블록 + 프리픽스 캐시)
#          │         └─ Sequence (요청 1개의 토큰/상태/block_table)
#          └─ ModelRunner (ModelManager + DistributedManager + InferenceExecutor 파사드)
#               ├─ ModelManager (모델/토크나이저 로드)
#               ├─ DistributedManager (torch.distributed 초기화 + broadcast_data IPC)
#               └─ InferenceExecutor (CUDA Graph / prefill-decode 실행 + KV 캐시 할당)
#
# 이 __init__.py는 위 계층의 모든 공개 클래스를 단일 네임스페이스로 노출하는
# "퍼사드 진입점" 역할을 한다. 실제 구현은 각 서브모듈에 위치한다.
#
# === 타 모듈과의 연결 ===
# 의존하는 서브모듈 (각 파일에서 임포트):
#   - block_manager.py  : BlockManager — PagedAttention 블록 할당 + xxhash 프리픽스 캐시
#   - distributed_manager.py : DistributedManager — NCCL/HCCL/Gloo IPC 추상화
#   - inference_executor.py  : InferenceExecutor — Prefill/Decode GPU 실행 + CUDA Graph
#   - llm_engine.py     : LLMEngine — generate() 최상위 루프
#   - model_runner.py   : ModelRunner — 세 관리자 조율, Rank 0/Worker 실행 컨텍스트 분기
#   - scheduler.py      : Scheduler — 시퀀스 스케줄링 + KV 블록 선점
#   - sequence.py       : Sequence, SequenceStatus — 요청 상태 머신
#
# 이 모듈을 임포트하는 상위 코드:
#   - minivllm/llm.py : LLMEngine을 래핑하는 LLM 사용자 클래스
#   - 테스트/예제     : `from minivllm.engine import LLMEngine, Sequence` 형태
#
# === 주요 함수/구조체 요약 ===
# 이 파일은 구현 코드를 포함하지 않는다. 아래는 재수출하는 심볼 요약:
#   Sequence          — 생성 요청 1개의 토큰·블록·상태 단위 (sequence.py)
#   SequenceStatus    — WAITING/RUNNING/FINISHED 상태 열거형 (sequence.py)
#   BlockManager      — PagedAttention KV 블록 할당 + 프리픽스 캐시 (block_manager.py)
#   Scheduler         — Prefill/Decode 2단계 스케줄러 + 선점 (scheduler.py)
#   InferenceExecutor — GPU 실행 + CUDA Graph 캡처/재생 (inference_executor.py)
#   DistributedManager — torch.distributed IPC 관리 (distributed_manager.py)
#   ModelRunner       — ModelManager/DistributedManager/InferenceExecutor 조율 (model_runner.py)
#   LLMEngine         — 최상위 추론 루프 및 공개 generate() API (llm_engine.py)

# [한국어] PagedAttention KV 블록 할당 + xxhash 프리픽스 캐시 구현체를 임포트
from minivllm.engine.block_manager import BlockManager

# [한국어] torch.distributed 초기화 및 IPC(pickle + broadcast) 담당 관리자를 임포트
from minivllm.engine.distributed_manager import DistributedManager

# [한국어] Prefill/Decode GPU 실행 + CUDA Graph 캡처/재생 실행자를 임포트
from minivllm.engine.inference_executor import InferenceExecutor

# [한국어] 최상위 추론 루프 오케스트레이터 — generate()/step()/add_request() 공개 API
from minivllm.engine.llm_engine import LLMEngine

# [한국어] 세 관리자(ModelManager/DistributedManager/InferenceExecutor)를 조율하는 파사드
from minivllm.engine.model_runner import ModelRunner

# [한국어] Prefill/Decode 2단계 스케줄러 + KV 블록 선점 정책 구현체를 임포트
from minivllm.engine.scheduler import Scheduler

# [한국어] 생성 요청 1개의 상태 단위(Sequence)와 상태 열거형(SequenceStatus)을 임포트
from minivllm.engine.sequence import Sequence, SequenceStatus

# [한국어] __all__: `from minivllm.engine import *` 시 노출할 공개 심볼 목록.
#          IDE 자동완성과 정적 분석 도구가 패키지 공개 범위 인식에 사용.
__all__ = [
    "Sequence",           # [한국어] 생성 요청 1개의 토큰/블록/상태 단위
    "SequenceStatus",     # [한국어] WAITING/RUNNING/FINISHED 상태 열거형
    "BlockManager",       # [한국어] PagedAttention KV 블록 할당 + 프리픽스 캐시
    "Scheduler",          # [한국어] Prefill/Decode 2단계 스케줄러 + 선점
    "InferenceExecutor",  # [한국어] GPU 실행 + CUDA Graph 캡처/재생
    "DistributedManager", # [한국어] torch.distributed IPC 관리
    "ModelRunner",        # [한국어] 세 관리자 조율 파사드
    "LLMEngine",          # [한국어] 최상위 추론 루프 및 공개 API
]
