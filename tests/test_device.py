# [한국어] device.py 멀티 디바이스 추상화 단위 테스트 (test_device.py)
#
# === 파일의 역할 ===
# 이 파일은 minivllm.utils.device 모듈이 실행 환경의 하드웨어(CUDA GPU, NPU,
# XPU, MLU, MUSA, MPS, CPU)를 올바르게 감지하고 추상화하는지 검증한다.
# 디바이스 개수 감지, 기본 디바이스 이름, 분산 학습 백엔드 선택,
# 텐서 디바이스 이동, 그래프 최적화 지원 여부 등을 테스트한다.
# 각 하드웨어 종류에 특화된 테스트는 해당 하드웨어가 없는 환경에서는
# pytest.mark.skipif로 건너뛴다.
#
# === 전체 아키텍처에서의 위치 ===
# utils/device.py는 mini-vLLM의 멀티 디바이스 추상화 계층으로,
# CUDA/NPU/XPU 등 다양한 가속기를 동일한 인터페이스로 다룬다.
# 호출 체인: pytest → [이 파일] → minivllm.utils.device.*
# ModelRunner와 DistributedManager가 device.py를 사용해 백엔드를 초기화하므로
# 이 모듈의 올바른 동작은 전체 추론 파이프라인의 전제 조건이다.
# 실행 컨텍스트: pytest 수집기 (단일 프로세스, 개발자/CI 환경).
#
# === 타 모듈과의 연결 ===
# 의존: minivllm.utils.device (get_device_count, get_default_device_name,
#       get_current_device, get_device_capabilities, get_distributed_backend,
#       move_tensor_to_device, supports_device_graph)
# 의존: transformers.utils (is_torch_cuda_available 등 — HF 환경 감지 유틸)
# 의존: torch (텐서 생성, device 타입 검증)
# device.py가 반환하는 백엔드 이름(nccl/hccl/ccl/cncl/musa/gloo)은
# DistributedManager가 torch.distributed.init_process_group에 전달한다.
#
# === 주요 함수/구조체 요약 ===
# test_device_detection()        — 디바이스 감지 기본 동작 검증 (개수, 이름, 현재 디바이스, 능력)
# test_distributed_backend()     — 현재 환경에 맞는 분산 백엔드 문자열 반환 검증
# test_tensor_movement()         — move_tensor_to_device()의 디바이스 이동 정확성 검증
# test_device_specific_features()— CUDA/NPU의 그래프 지원, 능력 플래그 검증
# test_*_specific_features()     — 각 하드웨어별 특화 검증 (skipif 조건부 실행)
import pytest  # [한국어] skipif, raises 등 pytest 데코레이터와 유틸 사용
import torch  # [한국어] 텐서 생성(torch.randn) 및 디바이스 타입 검증에 사용
from transformers.utils import (
    is_torch_cuda_available,  # [한국어] NVIDIA CUDA GPU 가용 여부 확인 (HF 유틸)
    is_torch_mlu_available,   # [한국어] Cambricon MLU(캠브리콘 지능 가속기) 가용 여부
    is_torch_mps_available,   # [한국어] Apple Silicon MPS(Metal Performance Shaders) 가용 여부
    is_torch_musa_available,  # [한국어] Moore Threads MUSA GPU 가용 여부
    is_torch_npu_available,   # [한국어] Huawei NPU(신경망 처리 장치, 아틀라스 시리즈) 가용 여부
    is_torch_xpu_available,   # [한국어] Intel XPU(GPU/FPGA 포함 Intel 가속기) 가용 여부
)

from minivllm.utils.device import (
    get_current_device,      # [한국어] 현재 활성 디바이스를 torch.device 객체로 반환
    get_default_device_name, # [한국어] 환경에서 사용 가능한 최우선 디바이스 이름 문자열 반환
    get_device_capabilities, # [한국어] 디바이스별 기능 지원 여부 딕셔너리 반환
    get_device_count,        # [한국어] 가용 가속기(GPU/NPU 등) 개수 반환
    get_distributed_backend, # [한국어] TP 분산 통신 백엔드 이름 반환 (nccl/hccl/ccl 등)
    move_tensor_to_device,   # [한국어] 텐서를 지정 디바이스로 이동하는 래퍼
    supports_device_graph,   # [한국어] 현재 디바이스가 CUDA Graph 최적화를 지원하는지 반환
)


def test_device_detection():
    """Test that devices are detected correctly."""
    # [한국어] 테스트 목적: 디바이스 감지 4가지 기본 동작을 통합 검증.
    # 시나리오: CUDA/NPU/CPU 등 어떤 환경에서도 이 함수들이 올바른 타입의 값을 반환해야 함.
    # 기대 결과: get_device_count()는 음수가 아닌 정수, get_default_device_name()은
    #   지원 디바이스 목록 안의 문자열, get_current_device()는 torch.device 객체,
    #   get_device_capabilities()는 필수 키를 포함한 딕셔너리를 반환.

    # Test device count detection
    # [한국어] 디바이스 개수 감지 테스트 — CUDA/NPU가 없으면 0을 반환하고, 있으면 양수를 반환
    device_count = get_device_count()
    assert isinstance(device_count, int)  # [한국어] 반환값이 정수인지 확인
    assert device_count >= 0              # [한국어] 음수 디바이스 개수는 불가능

    # Test default device name
    # [한국어] 기본 디바이스 이름 감지 테스트 — 우선순위: cuda > npu > xpu > mlu > musa > mps > cpu
    default_device_name = get_default_device_name()
    assert isinstance(default_device_name, str)  # [한국어] 반환값이 문자열인지 확인
    assert default_device_name in ["cuda", "npu", "xpu", "mlu", "musa", "mps", "cpu"]
    # [한국어] 반환된 이름이 mini-vLLM이 지원하는 디바이스 타입 중 하나인지 확인

    # Test current device
    # [한국어] 현재 활성 디바이스 감지 테스트 — 기본 디바이스를 torch.device 객체로 래핑
    current_device = get_current_device()
    assert isinstance(current_device, torch.device)  # [한국어] 반환값이 torch.device 타입인지 확인

    # Test device capabilities
    # [한국어] 디바이스 능력 딕셔너리 테스트 — 모든 필수 키가 존재하는지 확인
    capabilities = get_device_capabilities(current_device)
    assert isinstance(capabilities, dict)  # [한국어] 딕셔너리 타입 반환 확인
    assert "device_type" in capabilities
    # [한국어] "device_type": 디바이스 종류 문자열 (예: "cuda", "cpu")
    assert "supports_graph" in capabilities
    # [한국어] "supports_graph": CUDA Graph 캡처/replay 지원 여부 (bool)
    assert "supports_empty_cache" in capabilities
    # [한국어] "supports_empty_cache": 메모리 캐시를 강제로 비울 수 있는지 여부 (bool)
    assert "supports_synchronize" in capabilities
    # [한국어] "supports_synchronize": 디바이스 동기화(GPU→CPU 대기) 지원 여부 (bool)
    assert "supports_memory_stats" in capabilities
    # [한국어] "supports_memory_stats": 메모리 사용량 통계 쿼리 지원 여부 (bool)


def test_distributed_backend():
    """Test that the correct distributed backend is returned for each device type."""
    # [한국어] 테스트 목적: get_distributed_backend()가 현재 환경에 맞는 유효한 백엔드 이름을 반환하는지 확인.
    # 시나리오: 어떤 하드웨어 환경에서든 torch.distributed가 지원하는 백엔드 이름을 반환해야 함.
    # 기대 결과: 반환값이 문자열이며 지원 백엔드 목록 중 하나임.
    # 도메인 배경: 분산 백엔드는 TP(텐서 병렬) 통신에 사용된다.
    #   - CUDA (NVIDIA): nccl (NVIDIA Collective Communication Library)
    #   - NPU (Huawei): hccl (Huawei Collective Communication Library)
    #   - XPU (Intel): ccl (oneAPI Collective Communications Library)
    #   - MLU (Cambricon): cncl (Cambricon Collective Communication Library)
    #   - MUSA (Moore Threads): musa
    #   - MPS/CPU (Apple/CPU 폴백): gloo

    # Test that we get a valid backend string
    backend = get_distributed_backend()
    assert isinstance(backend, str)  # [한국어] 반환값이 문자열인지 확인
    assert backend in ["nccl", "hccl", "ccl", "cncl", "musa", "gloo"]
    # [한국어] 반환된 백엔드 이름이 mini-vLLM이 지원하는 6개 백엔드 중 하나인지 검증


def test_tensor_movement():
    """Test that tensors can be moved to different devices correctly."""
    # [한국어] 테스트 목적: move_tensor_to_device()가 텐서를 지정 디바이스로 정확히 이동하는지 확인.
    # 시나리오 1: CPU 텐서를 현재 디바이스(GPU/NPU 등)로 이동.
    # 시나리오 2: 디바이스 텐서를 다시 CPU로 이동.
    # 기대 결과: 이동 후 텐서의 device.type이 대상 디바이스와 일치함.
    # 도메인 배경: 모델 가중치 로드 시 CPU에서 GPU/NPU로 텐서를 이동해야 한다.
    #   MPS(Apple Silicon)는 device 인덱스를 갖지 않아 device.type 비교가 필요하다.

    # Create a test tensor
    # [한국어] CPU에 10×10 랜덤 텐서 생성 (dtype: float32, shape: [10, 10])
    tensor = torch.randn(10, 10)

    # Test moving to current device
    # [한국어] 현재 활성 디바이스(예: CUDA:0, NPU:0, CPU 등)를 가져옴
    current_device = get_current_device()
    tensor_on_device = move_tensor_to_device(tensor, current_device)
    # [한국어] CPU → 현재 디바이스로 이동; 이미 해당 디바이스에 있으면 no-op
    # Compare device types (MPS may or may not include index)
    # [한국어] MPS는 "mps:0"이 아니라 "mps"로 반환될 수 있어 device.type 비교가 필요
    assert tensor_on_device.device.type == current_device.type
    # [한국어] device.type만 비교 (인덱스 제외) — "cuda", "npu", "cpu" 등 타입 일치 검증

    # Test moving back to CPU
    # [한국어] 디바이스 텐서를 다시 CPU로 이동 — 결과 검증, 메모리 정리 등에 사용
    tensor_on_cpu = move_tensor_to_device(tensor_on_device, torch.device("cpu"))
    assert tensor_on_cpu.device == torch.device("cpu")
    # [한국어] CPU로 이동 후 device가 정확히 torch.device("cpu")인지 확인


def test_device_specific_features():
    """Test device-specific features are detected correctly."""
    # [한국어] 테스트 목적: CUDA Graph 지원 여부와 디바이스 능력 플래그가
    #   현재 디바이스 타입에 맞게 올바르게 설정되는지 검증.
    # 시나리오 1: cuda/npu — 그래프 최적화 지원, empty_cache/synchronize/memory_stats 지원.
    # 시나리오 2: 그 외 디바이스 — 그래프 미지원, 관련 기능들도 미지원.
    # 기대 결과: supports_device_graph()가 bool을 반환하고,
    #   capabilities 딕셔너리의 플래그가 디바이스 타입에 맞는 값을 가짐.

    current_device = get_current_device()  # [한국어] 현재 활성 디바이스 획득

    # Test graph support detection
    # [한국어] CUDA Graph: Decode 단계의 GPU 연산을 정적 그래프로 캡처해두고 replay하는 최적화
    # enforce_eager=False인 경우 ModelRunner가 CUDA Graph를 사용한다
    graph_support = supports_device_graph()
    assert isinstance(graph_support, bool)  # [한국어] 반환값이 bool 타입인지 확인

    # CUDA and NPU support graph optimization
    # [한국어] CUDA(NVIDIA)와 NPU(Huawei)는 그래프 캡처 API를 제공하므로 True여야 함
    if current_device.type in ("cuda", "npu"):
        assert graph_support is True
        # [한국어] cuda.graph/npu.graph를 지원하므로 CUDA Graph replay 최적화 가능
    else:
        assert graph_support is False
        # [한국어] XPU, MPS, CPU 등은 현재 그래프 캡처를 지원하지 않으므로 False

    # Test device capabilities match expected values
    # [한국어] cuda/npu/xpu는 empty_cache, synchronize, memory_stats를 모두 지원해야 함
    capabilities = get_device_capabilities(current_device)
    if current_device.type in ["cuda", "npu", "xpu"]:
        assert capabilities["supports_empty_cache"] is True
        # [한국어] empty_cache: torch.cuda.empty_cache() / torch_npu.npu.empty_cache() 지원
        assert capabilities["supports_synchronize"] is True
        # [한국어] synchronize: 디바이스 커널 완료 대기 (CPU-GPU 동기점)
        assert capabilities["supports_memory_stats"] is True
        # [한국어] memory_stats: 할당/예약 메모리 통계 쿼리 (KV 캐시 크기 계산에 사용)
    else:
        assert capabilities["supports_empty_cache"] is False
        # [한국어] MPS, CPU 등은 empty_cache API가 없거나 무의미함
        assert capabilities["supports_synchronize"] is False
        # [한국어] 동기화 API 미지원 디바이스
        assert capabilities["supports_memory_stats"] is False
        # [한국어] 메모리 통계 쿼리 미지원 디바이스


@pytest.mark.skipif(not is_torch_cuda_available(), reason="CUDA not available")
def test_cuda_specific_features():
    """Test CUDA-specific features."""
    # [한국어] 테스트 목적: CUDA 환경에서 디바이스 감지 결과가 "cuda"와 "nccl"인지 확인.
    # 조건: CUDA 하드웨어와 드라이버가 설치된 환경에서만 실행.
    # 시나리오: NVIDIA GPU가 있는 머신에서 올바른 디바이스 이름과 백엔드를 반환하는지 검증.
    # 기대 결과: device_count > 0, device_name = "cuda", backend = "nccl".
    if is_torch_cuda_available():
        assert get_device_count() > 0
        # [한국어] CUDA 사용 가능하면 최소 GPU 1개가 있어야 함
        assert get_default_device_name() == "cuda"
        # [한국어] CUDA가 최우선 디바이스로 선택되어야 함
        assert get_distributed_backend() == "nccl"
        # [한국어] CUDA 환경의 분산 통신은 NCCL(고성능 GPU 통신 라이브러리) 사용


@pytest.mark.skipif(not is_torch_npu_available(), reason="NPU not available")
def test_npu_specific_features():
    """Test NPU-specific features."""
    # [한국어] 테스트 목적: NPU 환경에서 디바이스 감지 결과가 "npu"와 "hccl"인지 확인.
    # 조건: Huawei Atlas NPU 하드웨어와 CANN 드라이버가 설치된 환경에서만 실행.
    # 시나리오: NPU가 있는 머신에서 올바른 디바이스 이름과 백엔드를 반환하는지 검증.
    # 기대 결과: device_count > 0, device_name = "npu", backend = "hccl".
    if is_torch_npu_available():
        assert get_device_count() > 0
        # [한국어] NPU 사용 가능하면 최소 NPU 칩 1개가 있어야 함
        assert get_default_device_name() == "npu"
        # [한국어] NPU가 기본 디바이스로 선택되어야 함 (cuda보다 낮은 우선순위이지만 cuda 없을 때 최우선)
        assert get_distributed_backend() == "hccl"
        # [한국어] NPU 환경의 분산 통신은 HCCL(Huawei Collective Communication Library) 사용


@pytest.mark.skipif(not is_torch_xpu_available(), reason="XPU not available")
def test_xpu_specific_features():
    """Test XPU-specific features."""
    # [한국어] 테스트 목적: XPU(Intel 가속기) 환경에서 디바이스 감지 결과가 "xpu"와 "ccl"인지 확인.
    # 조건: Intel XPU 하드웨어와 oneAPI 드라이버가 설치된 환경에서만 실행.
    # 기대 결과: device_count > 0, device_name = "xpu", backend = "ccl".
    if is_torch_xpu_available():
        assert get_device_count() > 0
        # [한국어] XPU 사용 가능하면 최소 XPU 1개가 있어야 함
        assert get_default_device_name() == "xpu"
        # [한국어] XPU가 기본 디바이스로 선택되어야 함
        assert get_distributed_backend() == "ccl"
        # [한국어] XPU 환경의 분산 통신은 CCL(oneAPI Collective Communications Library) 사용


@pytest.mark.skipif(not is_torch_mlu_available(), reason="MLU not available")
def test_mlu_specific_features():
    """Test MLU-specific features."""
    # [한국어] 테스트 목적: MLU(Cambricon 캠브리콘 지능형 가속기) 환경에서의 디바이스 감지 검증.
    # 조건: Cambricon MLU 하드웨어와 NEUWARE 드라이버가 설치된 환경에서만 실행.
    # 기대 결과: device_count > 0, device_name = "mlu", backend = "cncl".
    if is_torch_mlu_available():
        assert get_device_count() > 0
        # [한국어] MLU 사용 가능하면 최소 MLU 칩 1개가 있어야 함
        assert get_default_device_name() == "mlu"
        # [한국어] MLU가 기본 디바이스로 선택되어야 함
        assert get_distributed_backend() == "cncl"
        # [한국어] MLU 환경의 분산 통신은 CNCL(Cambricon NCL) 사용


@pytest.mark.skipif(not is_torch_musa_available(), reason="MUSA not available")
def test_musa_specific_features():
    """Test MUSA-specific features."""
    # [한국어] 테스트 목적: MUSA(Moore Threads GPU) 환경에서의 디바이스 감지 검증.
    # 조건: Moore Threads MUSA 하드웨어와 MUSA 드라이버가 설치된 환경에서만 실행.
    # 기대 결과: device_count > 0, device_name = "musa", backend = "musa".
    if is_torch_musa_available():
        assert get_device_count() > 0
        # [한국어] MUSA 사용 가능하면 최소 MUSA GPU 1개가 있어야 함
        assert get_default_device_name() == "musa"
        # [한국어] MUSA가 기본 디바이스로 선택되어야 함
        assert get_distributed_backend() == "musa"
        # [한국어] MUSA 환경의 분산 통신 백엔드도 "musa" 이름을 사용


@pytest.mark.skipif(not is_torch_mps_available(), reason="MPS not available")
def test_mps_specific_features():
    """Test MPS-specific features."""
    # [한국어] 테스트 목적: MPS(Apple Metal Performance Shaders, Apple Silicon) 환경에서의 디바이스 감지 검증.
    # 조건: Apple Silicon(M1/M2/M3 등) Mac에서만 실행.
    # 기대 결과: device_count > 0, device_name = "mps", backend = "gloo".
    # 도메인 배경: MPS는 CUDA Graph나 NCCL을 지원하지 않으므로 gloo(CPU 기반 통신)를 사용한다.
    #   enforce_eager=True가 권장되며, TP는 제한적으로만 지원된다.
    if is_torch_mps_available():
        assert get_device_count() > 0
        # [한국어] MPS 사용 가능하면 Apple GPU가 있는 것으로 간주
        assert get_default_device_name() == "mps"
        # [한국어] MPS가 기본 디바이스로 선택되어야 함
        assert get_distributed_backend() == "gloo"
        # [한국어] MPS 환경에서는 NCCL이 없으므로 gloo(CPU 기반 분산 통신 백엔드) 사용
