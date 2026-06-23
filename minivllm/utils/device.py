# [한국어] 멀티 디바이스 하드웨어 추상화 레이어 (device.py)
#
# === 파일의 역할 ===
# 이 파일은 CUDA(NVIDIA), NPU(Ascend/화웨이), XPU(Intel), MPS(Apple Silicon),
# MLU(Cambricon), MUSA(MTHREADS) 등 다양한 하드웨어 가속기를 단일 인터페이스로
# 추상화하는 유틸리티 모음이다. 모든 모듈은 하드코딩 없이 이 파일의 함수를 통해
# 디바이스 타입을 감지하고 torch.device를 취득하며, 메모리 관리·그래프 캡처 등
# 디바이스별 API 차이를 내부에서 처리한다.
# 환경변수 `MINIVLLM_DEVICE`로 오버라이드를 지원해 테스트 유연성을 높인다.
#
# === 전체 아키텍처에서의 위치 ===
# 시스템 계층상 가장 하위의 '하드웨어 추상화 레이어'에 해당한다.
# 호출 체인 (사용자):
#   InferenceExecutor → get_current_device() → torch.device("cuda:N") 또는 torch.device("npu:N")
#   InferenceExecutor → supports_cuda_graph() → CUDA Graph 캡처 활성화 여부 판단
#   ModelRunner → get_distributed_backend() → torch.distributed.init_process_group(backend=...)
#   BlockManager → mem_get_info() → 가용 GPU 메모리로 KV 캐시 블록 수 결정
# 실행 컨텍스트: 메인 프로세스(Rank 0)와 worker 프로세스(Rank>0) 모두에서 호출됨.
#
# === 타 모듈과의 연결 ===
# 의존하는 모듈:
#   - torch.cuda / torch.npu / torch.xpu : 디바이스별 메모리·스트림 API
#   - transformers.utils : is_torch_npu_available 등 가속기 감지 함수
#   - psutil : CPU/메모리 폴백 시 시스템 메모리 조회
#   - minivllm.utils.logger_utils : 경고 메시지 출력
# 이 파일에 의존하는 모듈:
#   - engine/inference_executor.py : get_current_device, synchronize, supports_cuda_graph
#   - engine/model_runner.py : get_dist_info, get_distributed_backend, set_device
#   - engine/block_manager.py : mem_get_info (KV 캐시 블록 수 자동 결정)
#   - utils/random_utils.py : is_torch_npu_available (NPU seed 설정)
#   - models/layers/ 전체 : get_current_device (파라미터 배치 디바이스 결정)
#
# === 주요 함수/구조체 요약 ===
# _get_device_type()         : 우선순위(NPU>CUDA>MUSA>MLU>XPU>MPS>CPU)로 디바이스 타입 반환
# get_current_device()       : LOCAL_RANK 기반 torch.device 반환; MINIVLLM_DEVICE 오버라이드
# get_distributed_backend()  : 디바이스별 집합 통신 백엔드(NCCL/HCCL/CCL/Gloo) 반환
# mem_get_info()             : (free, total) 바이트 단위 GPU 메모리 정보; CPU 폴백 시 psutil
# supports_cuda_graph()      : CUDA/NPU 디바이스만 그래프 최적화 지원
# DeviceGraphContext         : CUDA/NPU Graph capture를 위한 컨텍스트 매니저 (NPU는 전용 스트림 필요)

"""Device management utilities for multi-device support.

Supports CUDA, NPU, XPU, MPS, MLU, and MUSA accelerators.
"""

import os  # [한국어] 환경변수(MINIVLLM_DEVICE, RANK, LOCAL_RANK 등) 조회용
from typing import Any  # [한국어] 디바이스별 그래프 객체 등 타입이 다른 반환값에 사용

import torch  # [한국어] torch.device, torch.cuda/npu/xpu 모듈 접근
from transformers.utils import (
    is_torch_cuda_available,   # [한국어] NVIDIA CUDA GPU 가용 여부
    is_torch_mlu_available,    # [한국어] 寒武纪 MLU 가용 여부
    is_torch_mps_available,    # [한국어] Apple Silicon MPS 가용 여부
    is_torch_musa_available,   # [한국어] 摩尔线程 MUSA 가용 여부
    is_torch_npu_available,    # [한국어] 화웨이 Ascend NPU 가용 여부; random_utils에서도 재수출
    is_torch_xpu_available,    # [한국어] Intel XPU(GPU) 가용 여부
)

from minivllm.utils.logger_utils import get_logger  # [한국어] 경고·디버그 메시지 출력

logger = get_logger(__name__)  # [한국어] 모듈별 로거 인스턴스; Rank 0만 출력, 하위 rank는 ERROR 이상만

# `is_torch_npu_available` is re-exported via the import at the top of this
# module so callers can use `from minivllm.utils.device import is_torch_npu_available`.

# [한국어] set_device / mem_get_info / synchronize / reset_peak_memory_stats API를
# 표준 torch.{type}.{fn}() 형식으로 직접 지원하는 가속기 타입 집합.
# MPS, MLU, MUSA는 이 API가 없거나 다르므로 별도 폴백 처리.
# Device types with standard torch.{type} module and set_device/mem APIs.
_ACCELERATOR_TYPES = frozenset(("cuda", "npu", "xpu"))


def _get_device_type() -> str:
    """Detect best available device type (priority order)."""
    # [한국어] NPU(화웨이 Ascend)를 최우선으로 감지 — torch-npu 패키지가 설치되어 있어야 함.
    if is_torch_npu_available():
        return "npu"
    # [한국어] NVIDIA CUDA GPU — 가장 보편적인 가속기, flash-attn 등 풍부한 커널 지원.
    if is_torch_cuda_available():
        return "cuda"
    # [한국어] 摩尔线程 MUSA — CUDA 유사 API, 비교적 드문 케이스.
    if is_torch_musa_available():
        return "musa"
    # [한국어] 寒武纪 MLU — 중국 AI 가속기, torch_mlu 확장 필요.
    if is_torch_mlu_available():
        return "mlu"
    # [한국어] Intel XPU (Arc GPU) — ipex(Intel Extension for PyTorch) 필요.
    if is_torch_xpu_available():
        return "xpu"
    # [한국어] Apple Silicon MPS (Metal Performance Shaders) — 단일 디바이스만 지원.
    if is_torch_mps_available():
        return "mps"
    # [한국어] 가속기 없음 — CPU 폴백. 추론은 가능하지만 속도가 매우 느림.
    return "cpu"


def get_visible_devices_keyword() -> str:
    """Get the environment variable keyword for visible devices."""
    # [한국어] 각 디바이스 타입이 사용하는 '보이는 디바이스' 환경변수 이름 반환.
    # 분산 학습/추론 스크립트에서 특정 GPU를 지정할 때 사용.
    if is_torch_cuda_available():
        return "CUDA_VISIBLE_DEVICES"          # [한국어] NVIDIA GPU 필터링 환경변수
    if is_torch_npu_available():
        return "ASCEND_RT_VISIBLE_DEVICES"     # [한국어] Ascend NPU 필터링 환경변수
    if is_torch_xpu_available():
        return "XPU_VISIBLE_DEVICES"           # [한국어] Intel XPU 필터링 환경변수
    return ""  # [한국어] MPS/CPU는 다중 디바이스가 없으므로 빈 문자열 반환


def get_dist_info() -> tuple[int, int, int]:
    """Get distributed training information: (rank, world_size, local_rank)."""
    # [한국어] 분산 프로세스 환경변수를 읽어 (전역 랭크, 전체 프로세스 수, 로컬 랭크) 반환.
    # torchrun / torch.multiprocessing.spawn이 이 환경변수를 자동으로 설정한다.
    # 기본값: 단일 프로세스 시 rank=0, world_size=1, local_rank=0.
    rank = int(os.environ.get("RANK", 0))            # [한국어] 전역 랭크 (0이 메인 프로세스)
    world_size = int(os.environ.get("WORLD_SIZE", 1)) # [한국어] 총 프로세스 수 = tensor_parallel_size
    local_rank = int(os.environ.get("LOCAL_RANK", 0)) # [한국어] 노드 내 로컬 랭크 (GPU 인덱스와 1:1 대응)
    return rank, world_size, local_rank


def get_current_device(use_cpu: bool = False) -> torch.device:
    """Get current process device based on LOCAL_RANK.

    Override via MINIVLLM_DEVICE env var (cpu, cuda, npu, xpu, mps, mlu, musa).
    MPS always uses index 0 (single device).
    """
    # [한국어] LOCAL_RANK를 가져와 이 프로세스가 사용할 GPU/NPU 인덱스를 결정.
    # TP 환경에서 Rank 1 프로세스는 local_rank=1이 되어 cuda:1 또는 npu:1에 배치.
    _, _, local_rank = get_dist_info()

    # [한국어] MINIVLLM_DEVICE 환경변수로 디바이스를 강제 지정할 수 있음.
    # 예: MINIVLLM_DEVICE=cpu → 테스트용 CPU 추론, MINIVLLM_DEVICE=cuda → CUDA 강제.
    env_device = os.environ.get("MINIVLLM_DEVICE", "").lower().strip()
    if env_device:
        if env_device == "cpu":
            return torch.device("cpu")  # [한국어] CPU 강제 — 인덱스 없음
        return torch.device(f"{env_device}:{local_rank}")  # [한국어] 지정 디바이스의 local_rank 번 장치

    # [한국어] use_cpu=True 파라미터로 명시적 CPU 요청 (가중치 로딩 시 CPU 사전 적재 등)
    if use_cpu:
        return torch.device("cpu")

    # [한국어] 디바이스 타입 자동 감지 후 로컬 랭크로 인덱싱
    dtype = _get_device_type()
    if dtype == "mps":
        # [한국어] MPS(Apple Silicon)는 단일 GPU만 존재하므로 인덱스 없이 반환
        return torch.device("mps")
    if dtype == "cpu":
        return torch.device("cpu")
    # [한국어] CUDA/NPU/XPU 등: "cuda:0", "npu:1" 형식으로 local_rank 기반 디바이스 지정
    return torch.device(f"{dtype}:{local_rank}")


def get_device_count() -> int:
    """Number of available devices for current device type."""
    # [한국어] 현재 노드에서 사용 가능한 가속기 수 반환 (TP world_size 상한 기준으로 활용).
    dtype = _get_device_type()
    if dtype == "cpu":
        return 0  # [한국어] CPU는 디바이스 카운트 개념이 없으므로 0 반환
    # [한국어] torch.cuda / torch.npu / torch.xpu 모듈을 동적으로 취득 (디바이스 타입 문자열로 접근)
    module = getattr(torch, dtype, None)
    if module is None:
        return 0  # [한국어] 해당 디바이스 모듈이 없으면 0
    count_fn = getattr(module, "device_count", None)
    if count_fn is None:
        return 0  # [한국어] device_count API가 없으면(MPS 등) 0
    return count_fn()  # [한국어] 실제 하드웨어 장치 수 반환 (예: 8장 서버면 8 반환)


def set_device(device: torch.device) -> None:
    """Set current device for the given device type."""
    # [한국어] 현재 스레드/프로세스의 기본 연산 디바이스를 지정된 디바이스로 변경.
    # torch.cuda.set_device() / torch.npu.set_device() 등에 대응.
    # ModelRunner가 프로세스 초기화 시 호출해 각 rank의 GPU를 활성화한다.
    device_type = device.type  # [한국어] "cuda", "npu", "xpu" 등 디바이스 타입 문자열
    module = getattr(torch, device_type, None)  # [한국어] torch.cuda / torch.npu 등 모듈 취득
    set_fn = getattr(module, "set_device", None) if module else None  # [한국어] set_device 함수 취득
    if set_fn is not None:
        try:
            set_fn(device)  # [한국어] 해당 디바이스를 현재 스레드의 기본 CUDA/NPU 장치로 설정
        except Exception as e:
            # [한국어] 설정 실패는 치명적이지 않으므로 경고만 출력하고 계속 진행
            logger.warning("Failed to set device %s: %s", device, e)


def get_default_device_name() -> str:
    """Device name string: 'cuda', 'npu', 'xpu', 'mps', 'mlu', 'musa', 'cpu'."""
    # [한국어] 자동 감지된 최선 디바이스의 타입 이름 문자열 반환.
    # torch.device() 생성자나 로깅에서 사용.
    return _get_device_type()


def get_distributed_backend() -> str:
    """Appropriate distributed backend for current device.

    Set MINIVLLM_TP_BACKEND to override (e.g. 'gloo' for CPU-based TP testing
    when HCCL P2P networking is unavailable on NPU).
    """
    # [한국어] 텐서 병렬(TP) 집합 통신에 사용할 백엔드를 디바이스 타입에 맞게 반환.
    # NCCL(NVIDIA), HCCL(화웨이 NPU), CCL(Intel XPU), CNCL(MLU), Gloo(CPU/기타) 순.
    import os  # [한국어] 함수 내부에서만 필요하므로 지역 임포트

    # [한국어] MINIVLLM_TP_BACKEND 환경변수로 백엔드를 강제 지정 가능.
    # 예: NPU 클러스터에서 HCCL P2P가 안될 때 gloo로 대체 테스트.
    override = os.environ.get("MINIVLLM_TP_BACKEND", "").lower()
    if override:
        import torch.distributed as dist  # [한국어] 백엔드 유효성 확인용

        if dist.is_available() and hasattr(dist, "Backend"):
            return override  # [한국어] 유효한 override면 그대로 사용
    # [한국어] 디바이스 타입별 기본 집합 통신 백엔드 매핑
    dtype = _get_device_type()
    backends = {
        "npu": "hccl",    # [한국어] 화웨이 HCCL (Huawei Collective Communication Library)
        "cuda": "nccl",   # [한국어] NVIDIA NCCL (NVIDIA Collective Communications Library)
        "xpu": "ccl",     # [한국어] Intel oneCCL (oneAPI Collective Communications Library)
        "mlu": "cncl",    # [한국어] 寒武纪 CNCL
        "musa": "musa",   # [한국어] 摩尔线程 MUSA 전용 백엔드
    }
    # [한국어] 매핑에 없는 디바이스(MPS, CPU 등)는 Gloo로 폴백 (CPU 기반, 느리지만 범용)
    return backends.get(dtype, "gloo")


def empty_cache() -> None:
    """Free unused cached memory on current device."""
    # [한국어] PyTorch 메모리 캐시 풀에서 미사용 메모리를 OS에 반환.
    # torch.cuda.empty_cache() / torch.npu.empty_cache() 등에 대응.
    # BlockManager가 KV 캐시 할당 전 호출해 단편화된 캐시를 회수할 수 있음.
    dtype = _get_device_type()
    if dtype in _ACCELERATOR_TYPES:  # [한국어] CUDA/NPU/XPU만 해당 API 지원
        module = getattr(torch, dtype)  # [한국어] torch.cuda / torch.npu 등 모듈
        fn = getattr(module, "empty_cache", None)
        if fn is not None:
            fn()  # [한국어] 미사용 캐시 메모리 해제 — OOM 방지 전 선제적으로 호출 가능


def synchronize(device: torch.device | None = None) -> None:
    """Synchronize pending operations on device."""
    # [한국어] GPU 커널 큐에 쌓인 비동기 연산이 모두 완료될 때까지 CPU 블로킹 대기.
    # torch.cuda.synchronize() / torch.npu.synchronize() 등에 대응.
    # InferenceExecutor가 CUDA Graph replay 후 또는 텐서 결과를 CPU로 복사하기 전 호출.
    if device is None:
        device = get_current_device()  # [한국어] 현재 프로세스의 기본 디바이스로 동기화
    if device.type in _ACCELERATOR_TYPES:
        module = getattr(torch, device.type)  # [한국어] torch.cuda / torch.npu 등
        fn = getattr(module, "synchronize", None)
        if fn is not None:
            fn(device)  # [한국어] 지정 디바이스의 모든 비동기 커널 완료 대기


def reset_peak_memory_stats(device: torch.device | None = None) -> None:
    """Reset peak memory statistics for device."""
    # [한국어] 피크 메모리 사용량 카운터를 0으로 초기화.
    # 벤치마킹·프로파일링 시 측정 구간을 명확히 하기 위해 호출.
    if device is None:
        device = get_current_device()
    if device.type in _ACCELERATOR_TYPES:
        module = getattr(torch, device.type)
        fn = getattr(module, "reset_peak_memory_stats", None)
        if fn is not None:
            fn(device)  # [한국어] 피크 메모리 통계 초기화


def mem_get_info(device: torch.device | None = None) -> tuple[int, int]:
    """Get (free_memory, total_memory) in bytes for device."""
    # [한국어] (사용 가능 메모리, 전체 메모리) 바이트 쌍을 반환.
    # BlockManager가 KV 캐시 블록 수를 자동 결정할 때 사용:
    #   num_blocks = int(free * device_memory_utilization / block_memory_per_block)
    if device is None:
        device = get_current_device()

    device_type = device.type
    if device_type in _ACCELERATOR_TYPES:  # [한국어] CUDA/NPU/XPU는 하드웨어 메모리 정보 직접 조회
        module = getattr(torch, device_type)
        fn = getattr(module, "mem_get_info", None)
        if fn is not None:
            try:
                return fn(device)  # [한국어] (free_bytes, total_bytes) 튜플 반환
            except RuntimeError:
                pass  # [한국어] 초기화 전 호출 등 예외 → psutil 폴백

    # [한국어] CPU, MPS 또는 가속기 API 실패 시 — 시스템 RAM 정보를 psutil로 조회
    # CPU / MPS / fallback: use psutil for system memory
    try:
        import psutil  # [한국어] 시스템 메모리 정보 라이브러리 (선택적 의존성)

        total = psutil.virtual_memory().total      # [한국어] 시스템 전체 RAM 바이트
        free = psutil.virtual_memory().available   # [한국어] 현재 사용 가능한 RAM 바이트
        return (free, total)
    except ImportError:
        # [한국어] psutil도 없으면 1TB 기본값 반환 — 잘못된 블록 수 계산을 막기 위한 안전망
        logger.warning("psutil not available, using default memory values")
        return (10**12, 10**12)  # [한국어] 1 TiB 기본값 (오버프로비저닝 방지)


def memory_stats(device: torch.device | None = None) -> dict[str, Any]:
    """Get memory statistics dict for device."""
    # [한국어] torch.cuda.memory_stats() 같은 상세 메모리 통계 딕셔너리 반환.
    # 프로파일링·디버깅용으로, 일반 추론 루프에서는 호출하지 않는다.
    if device is None:
        device = get_current_device()
    if device.type in _ACCELERATOR_TYPES:
        module = getattr(torch, device.type)
        fn = getattr(module, "memory_stats", None)
        if fn is not None:
            try:
                return fn(device)  # [한국어] 세부 메모리 통계 딕셔너리 (allocated, reserved 등)
            except RuntimeError:
                pass  # [한국어] 초기화 전 호출 등 예외 → 빈 딕셔너리 반환
    return {}  # [한국어] CPU/MPS나 예외 시 빈 딕셔너리


def supports_cuda_graph() -> bool:
    """Whether current device supports CUDA Graph optimization."""
    # [한국어] Decode 단계의 CUDA Graph 최적화 사용 가능 여부 반환.
    # CUDA Graph는 GPU 커널 시퀀스를 한 번 캡처해두고 매 Decode 스텝마다 replay하여
    # CPU → GPU 커널 디스패치 오버헤드를 제거한다.
    # CUDA(NVIDIA)와 NPU(화웨이)만 지원; XPU/MPS/CPU는 false.
    # 호출자: InferenceExecutor — enforce_eager=False 이고 이 함수가 True이면 그래프 최적화 활성화.
    dtype = _get_device_type()
    return dtype in ("cuda", "npu")  # [한국어] CUDA/NPU만 graph capture/replay API 지원


# [한국어] 하위 호환성을 위한 별칭 — 이전에 supports_device_graph라는 이름으로 사용되었음.
# Alias kept for backward compatibility
supports_device_graph = supports_cuda_graph


def get_device_graph_class() -> type:
    """Return the appropriate device graph class for the current device.

    Returns torch.npu.NPUGraph for NPU, torch.cuda.CUDAGraph for CUDA.

    Raises RuntimeError if device graph is not supported.
    """
    # [한국어] 디바이스 타입에 맞는 Graph 클래스를 반환 — DeviceGraphContext에서 인스턴스 생성에 사용.
    dtype = _get_device_type()
    if dtype == "cuda":
        import torch  # [한국어] 함수 내 지역 임포트로 순환 임포트 방지

        return torch.cuda.CUDAGraph  # [한국어] NVIDIA CUDA Graph 클래스
    if dtype == "npu":
        import torch  # [한국어] torch-npu 확장에서 제공하는 NPU Graph 클래스

        return torch.npu.NPUGraph  # [한국어] 화웨이 NPU Graph 클래스
    # [한국어] XPU/MPS/CPU 등은 Graph capture 미지원 — 에러로 명확히 알림
    raise RuntimeError(f"Device graph not supported for device type: {dtype}")


class DeviceGraphContext:
    """Context manager for device graph capture, works with CUDAGraph and NPUGraph.

    NPU requires a non-default stream for capture. We create a dedicated stream.
    """

    def __init__(self, graph: Any, pool: Any = None) -> None:
        # [한국어] graph: CUDAGraph 또는 NPUGraph 인스턴스 — 이미 생성된 그래프 객체.
        # 설정자: InferenceExecutor가 배치 크기별 CUDA Graph 사전 캡처 시 생성.
        self._graph = graph
        # [한국어] pool: CUDA Graph 메모리 풀 핸들.
        # 여러 그래프가 같은 pool을 공유해 메모리 단편화를 줄임.
        # None이면 그래프 자체가 독립 메모리 풀 사용.
        self._pool = pool
        # [한국어] NPU 전용 스트림 — NPU는 기본 스트림에서 capture 불가, 별도 스트림 생성 필요.
        # 설정자: __enter__에서 None에서 torch.npu.Stream()으로 갱신.
        # 읽는 자: __exit__에서 동기화·원복에 사용.
        self._stream: Any = None
        # [한국어] NPU capture 전 원래 스트림 — __exit__에서 복원.
        self._orig_stream: Any = None

    def __enter__(self) -> None:
        # [한국어] Graph capture 시작. CUDA Graph의 capture_begin()을 호출.
        # NPU의 경우 기본 스트림이 아닌 전용 스트림에서만 capture 가능하므로
        # 새 스트림을 생성하고 전환 후 capture_begin() 호출.
        import torch  # [한국어] 지역 임포트 — 최상단 임포트 후 재임포트는 캐시에서 즉시 반환

        dtype = _get_device_type()
        if dtype == "npu":
            # [한국어] NPU는 현재 스트림을 저장하고 새 스트림으로 전환해야 capture 가능
            self._orig_stream = torch.npu.current_stream()  # [한국어] 기존 기본 스트림 저장
            self._stream = torch.npu.Stream()               # [한국어] capture 전용 새 스트림 생성
            torch.npu.set_stream(self._stream)              # [한국어] 현재 스레드의 스트림을 전용 스트림으로 전환
        # [한국어] CUDA/NPU 모두 capture_begin()으로 이후 GPU 연산을 그래프에 기록 시작
        self._graph.capture_begin(self._pool)

    def __exit__(self, *args: Any) -> None:
        # [한국어] Graph capture 종료 — 이후 GPU 연산은 그래프에 기록되지 않음.
        import torch  # [한국어] 지역 임포트

        self._graph.capture_end()  # [한국어] 그래프 기록 완료 — 이 시점부터 replay 가능
        if self._stream is not None:
            # [한국어] NPU 전용: capture가 끝났으므로 원래 스트림으로 복원
            torch.npu.set_stream(self._orig_stream)  # [한국어] 원래 기본 스트림으로 복귀
            self._stream.synchronize()               # [한국어] capture 스트림 완료 대기 (모든 기록 커밋 보장)


def get_device_capabilities(device: torch.device | None = None) -> dict[str, Any]:
    """Get capability dict for device."""
    # [한국어] 디바이스의 기능 지원 여부를 딕셔너리로 반환.
    # 엔진 초기화 시 환경을 로깅하거나 기능 플래그를 설정하는 데 사용.
    if device is None:
        device = get_current_device()
    dt = device.type  # [한국어] "cuda", "npu", "cpu" 등 디바이스 타입 문자열
    is_accel = dt in _ACCELERATOR_TYPES  # [한국어] 표준 메모리 API 지원 가속기 여부
    return {
        "device_type": dt,                          # [한국어] 디바이스 타입 문자열
        "supports_graph": supports_cuda_graph(),    # [한국어] CUDA/NPU Graph 최적화 지원 여부
        "supports_empty_cache": is_accel,           # [한국어] empty_cache() 지원 여부
        "supports_synchronize": is_accel,           # [한국어] synchronize() 지원 여부
        "supports_memory_stats": is_accel,          # [한국어] memory_stats() 지원 여부
    }


def should_use_pin_memory(device: torch.device | None = None) -> bool:
    """Whether pin_memory is beneficial for device."""
    # [한국어] pin_memory=True 사용이 성능 이점을 갖는 디바이스인지 반환.
    # pin_memory(페이지 고정 메모리)는 CPU→GPU DMA 전송 속도를 높이나,
    # CPU 메모리 스왑 아웃 불가로 RAM 사용량이 증가할 수 있다.
    # CUDA/NPU만 pin_memory 최적화가 유효하며, MPS/XPU는 효과 없음.
    if device is None:
        device = get_current_device()
    return device.type in ("cuda", "npu")  # [한국어] CUDA/NPU만 pin_memory 이점 있음


def move_tensor_to_device(
    tensor: torch.Tensor, device: torch.device, non_blocking: bool = False
) -> torch.Tensor:
    """Move tensor to device with consistent error handling."""
    # [한국어] 텐서를 지정 디바이스로 이동하며 에러 메시지를 일관성 있게 포맷.
    # non_blocking=True 시 CPU-GPU 복사가 비동기로 수행되어 CPU 오버헤드를 줄임.
    # 단, 비동기 복사 후 텐서 사용 전 synchronize() 필요.
    try:
        return tensor.to(device, non_blocking=non_blocking)  # [한국어] 텐서를 대상 디바이스로 이동
    except RuntimeError as e:
        # [한국어] 디바이스 미초기화나 인덱스 오류 시 사용자 친화적 메시지로 재발생
        raise RuntimeError(
            f"Cannot move tensor to device {device}. Ensure the device is available."
        ) from e


def is_device_available(device: torch.device) -> bool:
    """Check if a device is available and accessible."""
    # [한국어] 지정 디바이스가 실제로 접근 가능한지 확인.
    # validate_device()의 내부 검사 로직으로, 에러 없이 bool을 반환.
    dt = device.type
    if dt == "cpu":
        return True  # [한국어] CPU는 항상 사용 가능
    # [한국어] torch.cuda / torch.npu 등 디바이스 모듈이 존재하는지 확인
    module = getattr(torch, dt, None)
    if module is None:
        return False  # [한국어] 해당 디바이스 모듈이 없으면 미설치 상태
    count_fn = getattr(module, "device_count", None)
    if count_fn is None:
        return False  # [한국어] device_count API가 없으면 비정상 설치
    try:
        count = count_fn()  # [한국어] 실제 장치 수 조회
    except Exception:
        return False  # [한국어] 드라이버 오류 등 예외 발생 시 불가용으로 처리
    if count == 0:
        return False  # [한국어] 장치가 하나도 없으면 불가용
    # [한국어] device.index가 None이면 현재 기본 디바이스 사용 (항상 유효),
    # 인덱스가 있으면 [0, count) 범위 내인지 확인
    return device.index is None or device.index < count


def validate_device(device: torch.device) -> None:
    """Raise RuntimeError if device is not available."""
    # [한국어] 디바이스 가용성을 검사하고, 불가용이면 RuntimeError를 발생시킨다.
    # 엔진 초기화 시 사용자가 지정한 디바이스가 실제 존재하는지 조기에 검증.
    if not is_device_available(device):
        # [한국어] 드라이버 미설치, 잘못된 인덱스 등 다양한 원인의 불가용 상태를 단일 에러로 통합
        raise RuntimeError(
            f"Device {device} is not available. "
            f"Check that the device is properly installed."
        )
