# [한국어 설명] 어텐션 레이어 유틸리티 및 KV 캐시 헬퍼 (attention.py)
#
# === 파일의 역할 ===
# 이 파일은 mini-vLLM 추론 엔진에서 Multi-Head Attention(MHA)/Grouped Query
# Attention(GQA)/Multi-Query Attention(MQA) 연산을 수행하는 핵심 레이어를 구현한다.
# FlashAttention(CUDA), NPU 네이티브 어텐션, 범용 PyTorch 폴백의 3단계 백엔드 선택
# 로직을 통해 CUDA/NPU/CPU 환경에서 동일한 인터페이스로 최적 성능을 제공한다.
# KV 캐시 저장(Prefill 단계)과 캐시 조회(Decode 단계) 모두 이 파일의 Attention 클래스가
# 담당하며, 추론 컨텍스트(Context)와의 통신으로 두 단계를 분기한다.
#
# === 전체 아키텍처에서의 위치 ===
# 호출 체인 (위 → 아래):
#   LLMEngine.step()
#     → ModelRunner / InferenceExecutor (engine/inference_executor.py)
#         → 모델 forward() [models/qwen_base.py 등]
#             → QwenAttention.forward()  (qwen_base.py)
#                 → Attention.forward()  ← [이 파일]
#                     → AttentionBackend.store_kv_cache()  (attention_backend.py)
#                     → flash_attn_varlen_func / flash_attn_with_kvcache
#                     → PageAttention / BufferedPageAttention  (page_attention.py)
#
# 실행 컨텍스트:
#   - Rank 0 및 Rank >0 모든 worker 프로세스에서 동일하게 실행된다.
#   - CUDA Graph 캡처 경로(enforce_eager=False)와 Eager 실행 경로 모두에서 동작한다.
#   - GPU 디바이스 코드(CUDA 커널)는 FlashAttention 라이브러리 내부에 있으며,
#     이 파일은 Python 수준의 호출 래퍼 역할이다.
#
# === 타 모듈과의 연결 ===
# 의존 모듈(이 파일이 사용하는 것):
#   - attention_backend.py : AttentionBackend/FlashAttentionBackend/NPUAttentionBackend/
#                            StandardAttentionBackend — 백엔드별 KV 캐시 저장·어텐션 계산 구현
#   - attention_gather.py  : BufferedPageAttention — 버퍼 재사용 PagedAttention 구현
#   - page_attention.py    : PageAttention — 기본 PagedAttention 구현
#   - utils/context.py     : get_context() — is_prefill/slot_mapping/block_tables 등 제공
#   - utils/device.py      : is_torch_npu_available() — NPU 존재 여부 감지
#   - flash_attn (외부)    : flash_attn_varlen_func, flash_attn_with_kvcache
#   - torch_npu (외부)     : npu_incre_flash_attention
#
# 의존받는 모듈(이 파일을 사용하는 것):
#   - models/qwen_base.py, models/opt.py, models/gpt2.py : Attention 클래스를 인스턴스화
#   - engine/model_runner.py : allocate_kv_cache() 이후 k_cache/v_cache 텐서를 등록
#
# 데이터 흐름:
#   InferenceExecutor가 slot_mapping / block_tables / cu_seqlens 를 Context에 설정
#     → Attention.forward() 가 get_context() 로 읽어
#     → Prefill: k/v를 k_cache/v_cache에 저장 (store_kv_cache) 후 FlashAttention 실행
#     → Decode : 이미 채워진 k_cache/v_cache로부터 FlashAttention / PageAttention 실행
#
# 공유 자료구조:
#   - k_cache / v_cache: shape=(num_blocks, block_size, num_kv_heads, head_dim),
#     ModelRunner.allocate_kv_cache()에서 할당되어 이 레이어에 등록됨
#   - Context: contextvars 기반 스레드-로컬 추론 컨텍스트 (utils/context.py)
#
# === 주요 함수/구조체 요약 ===
# - Attention.__init__()           : 백엔드(Flash/NPU/Standard) 및 PageAttention 구현체 선택
# - Attention.forward()            : KV 캐시 저장 + Prefill/Decode 분기 + 어텐션 계산 메인 로직
# - Attention._fallback_attention(): FlashAttention 불가 시 순수 PyTorch 어텐션 구현
# - Attention._repeat_kv_heads()   : GQA/MQA에서 KV 헤드를 Q 헤드 수만큼 확장
# - Attention._compute_attention_weights(): 단일 시퀀스에 대한 scaled dot-product attention
"""Attention layer utilities and KV-cache helpers.

This module implements attention primitives which rely on external
high-performance libraries (Triton / flash-attn). The implementation
here focuses on correctness, type annotations, clean imports, and
multi-device support.

The module provides:
- High-performance attention computation using FlashAttention (CUDA/NPU)
- KV-cache management for efficient inference
- Support for both prefill and decode phases
- Tensor-parallel attention patterns
- Fallback implementations when FlashAttention is unavailable
- Multi-device support (CUDA, NPU, XPU, etc.)
- NPU-optimized implementations with BNSD layout and unified inference API

Key components:
- store_kvcache_kernel: Triton kernel for efficient KV cache updates
- store_kvcache: Python wrapper for KV cache storage
- NPUAttentionEngine: NPU-optimized attention engine with monitoring
- Attention: Main attention module with flash attention integration
- Helper methods for GQA/MQA and attention computation

Performance Notes:
    FlashAttention provides significant speedups (2-4x) over standard
    attention implementations by:
    - Fusing attention operations
    - Optimizing memory access patterns
    - Reducing memory allocations

    NPU Flash Attention optimizations:
    - BNSD data layout for optimal hardware performance
    - Unified inference API with automatic prefill/decode selection
    - Sparse mode 3 for GPT-style causal attention
    - Memory-efficient PageAttention support
    - Quantized inference for memory-constrained scenarios

    When FlashAttention is unavailable, the module falls back to a
    standard PyTorch implementation with reduced performance but full
    device compatibility.

Dependencies:
    - flash-attn: Required for optimal performance on CUDA devices
    - transformers (NPU Flash Attention): Required for NPU devices
    - triton: Required for KV cache operations
    - torch: Always required
"""

# [한국어] math: 기본 수학 함수 모듈. scale 기본값 계산(1/√head_dim)에 사용.
import math
# [한국어] os: 환경 변수(MINIVLLM_USE_NPU_FA) 읽기에 사용.
import os
# [한국어] Any: _fallback_attention의 context 파라미터 타입 힌트에 사용. Context 클래스를 직접 임포트하지 않아 순환 참조를 피함.
from typing import Any

# [한국어] torch: PyTorch 핵심 라이브러리. 텐서 연산, matmul, softmax 등 모든 연산에 필요.
import torch
# [한국어] nn: PyTorch 신경망 모듈 기반 클래스. Attention이 nn.Module을 상속.
from torch import nn

# [한국어] 어텐션 백엔드 추상화 임포트.
# AttentionBackend: 모든 백엔드의 공통 인터페이스(추상 기반 클래스).
# FlashAttentionBackend: CUDA FlashAttention 라이브러리를 사용하는 고성능 백엔드.
# NPUAttentionBackend: 화웨이 NPU(CANN) 전용 통합 추론 API를 사용하는 백엔드.
# StandardAttentionBackend: FlashAttention 불가 시 사용하는 범용 PyTorch 백엔드.
from minivllm.models.layers.attention_backend import (
    AttentionBackend,
    FlashAttentionBackend,
    NPUAttentionBackend,
    StandardAttentionBackend,
)
# [한국어] BufferedPageAttention: 호출마다 gather 버퍼를 새로 할당하지 않고 미리 할당된
# 버퍼를 재사용하여 Decode 단계의 메모리 할당 오버헤드를 줄이는 최적화된 PageAttention.
from minivllm.models.layers.attention_gather import BufferedPageAttention
# [한국어] PageAttention: PagedAttention 기준 구현. Decode 시 블록 테이블을 따라
# KV 캐시 블록을 gather하여 attention을 계산.
from minivllm.models.layers.page_attention import PageAttention
# [한국어] get_context: 현재 추론 스텝의 컨텍스트(is_prefill, slot_mapping,
# block_tables, cu_seqlens 등)를 contextvars에서 읽어오는 함수.
from minivllm.utils.context import get_context
# [한국어] is_torch_npu_available: torch_npu 패키지 존재 여부로 NPU 디바이스 사용
# 가능 여부를 확인하는 유틸리티 함수.
from minivllm.utils.device import is_torch_npu_available
# [한국어] get_logger: 모듈별 구조화 로거를 반환하는 팩토리. __name__을 전달하여
# 'minivllm.models.layers.attention' 로거를 생성.
from minivllm.utils.logger_utils import get_logger

# [한국어] 이 모듈 전용 로거 생성. FlashAttention 가용 여부, NPU 초기화 상태 등을 로깅.
logger = get_logger(__name__)

# Optional imports for high-performance attention
# [한국어] CUDA FlashAttention 라이브러리(flash-attn) 가용 여부 플래그.
# True이면 Prefill에 flash_attn_varlen_func, Decode에 flash_attn_with_kvcache를 사용.
_FLASH_ATTN_AVAILABLE = False
# [한국어] 화웨이 NPU 네이티브 어텐션(torch_npu) 가용 여부 플래그.
# True이면 npu_incre_flash_attention 등 NPU 전용 커널을 사용.
_NPU_FLASH_ATTN_AVAILABLE = False

# Global variables for optional functions
# [한국어] Prefill 단계용 FlashAttention 함수. 가변 길이 배치를 cu_seqlens(누적 시퀀스 길이)로
# 처리하며 패딩 없이 연산 → 메모리 절약. import 성공 시 실제 함수로 대체됨.
flash_attn_varlen_func = None
# [한국어] Decode 단계용 FlashAttention 함수. 이미 채워진 k_cache/v_cache와
# block_table을 이용해 PagedAttention 방식으로 어텐션을 계산.
flash_attn_with_kvcache = None
# [한국어] NPU 증분(incremental) FlashAttention 함수. Decode 단계에서 BNSD 레이아웃으로
# 캐시된 KV를 읽어 어텐션을 계산. torch_npu.npu_incre_flash_attention에 바인딩됨.
npu_incre_flash_attention = None

# Try to import FlashAttention for CUDA devices
# [한국어] flash_attn 패키지 동적 임포트 시도. CUDA 디바이스에서만 동작하며,
# CPU/NPU 등 다른 환경에서는 ImportError가 발생해 폴백 경로로 진행.
try:
    # [한국어] flash_attn 패키지에서 Prefill/Decode 각각에 맞는 커널 함수를 임포트.
    # Prefill: 가변 길이 배치 처리, Decode: KV 캐시 기반 단일 토큰 처리.
    from flash_attn import flash_attn_varlen_func, flash_attn_with_kvcache

    # [한국어] 임포트 성공 시 CUDA FlashAttention 사용 가능 플래그를 활성화.
    _FLASH_ATTN_AVAILABLE = True
except ImportError:
    # [한국어] flash_attn 미설치 시 경고 로그 출력 후 StandardAttentionBackend로 폴백.
    # CPU/NPU 환경이나 pip install minivllm 기본 설치 시 이 경로를 탄다.
    logger.warning(
        "GPU FlashAttention not available. Falling back to standard attention."
    )

# Try to import native torch_npu functions
# [한국어] NPU 디바이스가 존재하는 경우에만 torch_npu 임포트를 시도.
# is_torch_npu_available()은 torch_npu 패키지 존재 + npu 디바이스 유효성을 확인.
if is_torch_npu_available():
    try:
        # [한국어] 화웨이 NPU 전용 PyTorch 확장 패키지 임포트.
        # CANN(화웨이 AI 컴퓨팅 아키텍처) 런타임 위에서 동작하는 NPU 연산 커널 제공.
        import torch_npu

        # [한국어] NPU 증분 FlashAttention 함수를 모듈 수준 변수에 바인딩.
        # Decode 단계에서 BNSD 레이아웃의 캐시 KV로 어텐션을 계산하는 NPU 전용 커널.
        npu_incre_flash_attention = torch_npu.npu_incre_flash_attention

        # [한국어] NPU FlashAttention 사용 가능 플래그 활성화.
        _NPU_FLASH_ATTN_AVAILABLE = True
        # [한국어] NPU 어텐션 초기화 성공 정보 로그.
        logger.info("NPU Flash Attention available")
    except ImportError:
        # [한국어] torch_npu 설치는 되었으나 npu_incre_flash_attention 등 함수가
        # 없는 경우(CANN 버전 불일치 등). StandardAttentionBackend로 폴백.
        logger.warning("Native NPU functions not available")


# [한국어] Attention: mini-vLLM의 핵심 어텐션 레이어.
# nn.Module을 상속해 모델 체크포인트 저장/로드와 PyTorch 모듈 트리 통합을 지원.
# FlashAttention(CUDA/NPU)이 있으면 우선 사용하고, 없으면 순수 PyTorch 구현으로 폴백.
class Attention(nn.Module):
    """Flash Attention module with KV-cache support and multi-device compatibility.

    This class provides high-performance attention computation using FlashAttention
    (CUDA/NPU) with integrated KV-cache management for efficient inference. It supports
    both prefill (prompt processing) and decode (token generation) phases, with automatic
    fallback to standard PyTorch attention when FlashAttention is unavailable.

    The module expects pre-split query/key/value tensors with specific shapes:
    - Query: (N, num_heads, head_dim)
    - Key/Value: (N, num_kv_heads, head_dim)

    Device Support:
        - CUDA: Uses flash-attn library for optimal performance
        - NPU: Uses transformers NPU Flash Attention integration
        - Other devices: Falls back to standard PyTorch attention

    Args:
        num_heads: Number of attention heads for queries
        head_dim: Dimension of each attention head
        scale: Attention scaling factor (typically 1/sqrt(head_dim))
        num_kv_heads: Number of attention heads for keys/values (for GQA/MQA)

    Attributes:
        num_heads: Number of query attention heads
        head_dim: Dimension of each attention head
        scale: Attention scaling factor
        num_kv_heads: Number of key/value attention heads
        k_cache: Key cache tensor (initialized later by ModelRunner)
        v_cache: Value cache tensor (initialized later by ModelRunner)
        _cache_initialized: Flag indicating if KV cache has been initialized

    Examples:
        >>> attention = Attention(num_heads=32, head_dim=128, scale=0.088, num_kv_heads=32)
        >>> q = torch.randn(2, 32, 128)  # (batch, num_heads, head_dim)
        >>> k = torch.randn(2, 32, 128)  # (batch, num_kv_heads, head_dim)
        >>> v = torch.randn(2, 32, 128)  # (batch, num_kv_heads, head_dim)
        >>> output = attention(q, k, v)
        >>> print(output.shape)  # torch.Size([2, 32, 128])
    """

    # [한국어]
    # __init__ - Attention 레이어 초기화: 백엔드 선택, PageAttention 구현체 결정, KV 캐시 플레이스홀더 설정
    #
    # @num_heads          : Query 어텐션 헤드 수. 모델 설정(HF config의 num_attention_heads)에서 전달.
    # @head_dim           : 각 어텐션 헤드의 차원. hidden_dim // num_heads 로 계산됨.
    # @scale              : 어텐션 스케일링 계수. 0.0이면 1/√head_dim 자동 계산.
    #                       일반적으로 qwen/llama 계열은 명시적 scale을 전달.
    # @num_kv_heads       : KV 헤드 수. GQA(Grouped Query Attention)에서 num_heads보다 작다.
    #                       MHA는 num_kv_heads == num_heads, MQA는 num_kv_heads == 1.
    # @use_buffered_page_attention: True이면 BufferedPageAttention(버퍼 재사용), False이면
    #                       PageAttention(매 호출마다 버퍼 할당). 기본값 False.
    # @return             : 없음 (nn.Module 초기화)
    #
    # 이 메서드는 모델 가중치 로딩(models/manager.py) 이전에 모델 구조 정의 단계에서 호출된다.
    # KV 캐시 텐서(k_cache/v_cache)는 이 시점에는 비어 있고,
    # ModelRunner.allocate_kv_cache()가 호출된 후 외부에서 등록된다.
    # 백엔드 선택 우선순위: NPU FA(opt-in) > CUDA FlashAttention > StandardAttention.
    #
    # 호출 체인:
    #   QwenAttention.__init__() → [Attention.__init__()] → AttentionBackend.__init__()
    def __init__(
        self,
        num_heads: int,
        head_dim: int,
        scale: float,
        num_kv_heads: int,
        use_buffered_page_attention: bool = False,
    ) -> None:
        # [한국어] nn.Module 기반 클래스 초기화. 파라미터 등록, state_dict 등 PyTorch 모듈 인프라 설정.
        super().__init__()
        # [한국어] num_heads: Query 어텐션 헤드 수.
        # 설정자: __init__ 호출 시 모델 설정에서 전달.
        # 읽는 자: forward()의 reshape 연산, _repeat_kv_heads(), extra_repr().
        # 값 범위: 양의 정수. Qwen2-7B 기준 32, Qwen2-72B 기준 64.
        # 동기화: 초기화 후 읽기 전용. 멀티스레드 안전.
        self.num_heads: int = num_heads
        # [한국어] head_dim: 각 어텐션 헤드의 차원 크기.
        # 설정자: __init__ 호출 시 hidden_size // num_heads 로 계산된 값이 전달됨.
        # 읽는 자: forward()의 텐서 reshape, _compute_attention_weights(), extra_repr().
        # 값 범위: 양의 정수. Qwen2-7B 기준 128.
        # 동기화: 초기화 후 읽기 전용. 멀티스레드 안전.
        self.head_dim: int = head_dim
        # [한국어] scale: 어텐션 점수에 곱하는 스케일링 계수. 표준값은 1/√head_dim.
        # scale=0.0이면 1/√head_dim을 자동 계산하고, 그 외에는 float 변환 후 사용.
        # 일부 모델(예: OPT)은 scale을 명시적으로 다르게 설정할 수 있다.
        # 설정자: __init__ 호출 시. 읽는 자: forward(), _compute_attention_weights().
        # 값 범위: 양의 실수. head_dim=128 기준 0.088388.
        # 동기화: 초기화 후 읽기 전용. 멀티스레드 안전.
        self.scale: float = float(scale) if scale != 0.0 else 1.0 / math.sqrt(head_dim)
        # [한국어] num_kv_heads: Key/Value 어텐션 헤드 수.
        # GQA(Grouped Query Attention): num_kv_heads < num_heads, 여러 Q 헤드가 하나의 KV 헤드를 공유.
        # MHA(Multi-Head Attention): num_kv_heads == num_heads (표준 어텐션).
        # MQA(Multi-Query Attention): num_kv_heads == 1 (극단적 메모리 절약).
        # 설정자: __init__ 호출 시. 읽는 자: forward()의 GQA 경로, _repeat_kv_heads(), extra_repr().
        # 값 범위: 1 이상, num_heads 이하. Qwen2-7B: num_kv_heads=8, num_heads=32.
        # 동기화: 초기화 후 읽기 전용. 멀티스레드 안전.
        self.num_kv_heads: int = num_kv_heads

        # Initialize appropriate backend
        # [한국어] backend: 어텐션 연산과 KV 캐시 저장을 담당하는 백엔드 객체.
        # 런타임 환경에 따라 NPUAttentionBackend / FlashAttentionBackend /
        # StandardAttentionBackend 중 하나가 할당된다.
        # 설정자: __init__ 아래 if/elif/else 분기에서 단 한 번 설정.
        # 읽는 자: forward()에서 backend.store_kv_cache(), backend.unified_inference() 호출.
        # 값 범위: AttentionBackend 추상 클래스의 구체 구현체 인스턴스.
        # 동기화: 초기화 후 읽기 전용. 멀티스레드 안전.
        self.backend: AttentionBackend
        # NPU FA is opt-in via MINIVLLM_USE_NPU_FA=1 (known compatibility issues
        # with packed prefill 3D inputs on CANN 8.2.RC1). SDPA is well-optimized
        # on NPU and is the safe default.
        # [한국어] MINIVLLM_USE_NPU_FA 환경 변수로 NPU FlashAttention 사용 여부를 결정.
        # CANN 8.2.RC1에서 packed prefill 3D 입력과 호환성 문제가 있어 opt-in 방식.
        # "1", "true", "yes" 값일 때 NPU FA 활성화. 기본값 "0" → SDPA 사용.
        use_npu_fa = os.getenv("MINIVLLM_USE_NPU_FA", "0").lower() in {
            "1",
            "true",
            "yes",
        }
        # [한국어] 백엔드 선택 우선순위 1: NPU FlashAttention.
        # NPU 디바이스가 있고 MINIVLLM_USE_NPU_FA=1일 때만 선택.
        # npu_fused_infer_attention_score 등의 통합 추론 API를 사용.
        if _NPU_FLASH_ATTN_AVAILABLE and use_npu_fa:
            self.backend = NPUAttentionBackend()  # [한국어] NPU 최적화 백엔드 초기화.
            logger.debug("NPU Flash Attention backend initialized")  # [한국어] NPU 백엔드 초기화 완료 로그.
        # [한국어] 백엔드 선택 우선순위 2: CUDA FlashAttention.
        # flash-attn 라이브러리가 설치된 CUDA 환경에서 선택.
        elif _FLASH_ATTN_AVAILABLE:
            self.backend = FlashAttentionBackend()  # [한국어] CUDA FlashAttention 백엔드 초기화.
        # [한국어] 백엔드 선택 우선순위 3 (폴백): 범용 PyTorch 표준 어텐션.
        # CPU, XPU, MPS 등 FlashAttention 미지원 환경에서 선택. 성능은 낮지만 디바이스 호환성 보장.
        else:
            self.backend = StandardAttentionBackend()  # [한국어] 범용 표준 어텐션 백엔드 초기화.

        # Page attention decode implementation (callable class):
        # - PageAttention: allocates fresh gather buffers per call (default)
        # - BufferedPageAttention: reuses pre-allocated buffers across calls
        # [한국어] _page_attn: FlashAttention 불가 시 Decode 단계에서 사용하는 PagedAttention 구현체.
        # PageAttention: 매 호출마다 gather 버퍼를 새로 할당 (단순하지만 오버헤드 있음).
        # BufferedPageAttention: 미리 할당된 버퍼를 재사용 (고처리량 Decode에서 메모리 할당 절약).
        # 설정자: use_buffered_page_attention 파라미터로 __init__ 시 결정.
        # 읽는 자: _fallback_attention()의 Decode 분기에서 self._page_attn(q, k_cache, ...) 로 호출.
        # 값 범위: PageAttention 또는 BufferedPageAttention 인스턴스.
        # 동기화: 초기화 후 읽기 전용. 단일 스레드에서만 사용.
        self._page_attn: PageAttention | BufferedPageAttention = (
            BufferedPageAttention() if use_buffered_page_attention else PageAttention()
        )

        # KV cache tensors are set later by the ModelRunner
        # Initialize as empty tensors to avoid attribute errors during initialization
        # [한국어] k_cache: 이 레이어의 Key KV 캐시 텐서.
        # shape=(num_blocks, block_size, num_kv_heads, head_dim), dtype=bfloat16 또는 float16.
        # 초기값: 빈 텐서(torch.tensor([])). ModelRunner.allocate_kv_cache()에서 실제 텐서로 교체됨.
        # 설정자: ModelRunner가 kv_cache 슬라이스를 레이어별로 이 속성에 직접 할당.
        # 읽는 자: forward()에서 KV 캐시 저장 및 조회, _fallback_attention()의 Decode 분기.
        # 값 범위: numel()==0이면 미초기화, numel()>0이면 초기화 완료.
        # 동기화: 초기화 후 forward() 내에서 in-place 수정. 각 레이어는 독립 슬라이스를 가져 경쟁 없음.
        self.k_cache: torch.Tensor = torch.tensor([])
        # [한국어] v_cache: 이 레이어의 Value KV 캐시 텐서. k_cache와 동일한 구조.
        # shape=(num_blocks, block_size, num_kv_heads, head_dim).
        # 설정자: ModelRunner가 kv_cache 슬라이스를 레이어별로 직접 할당.
        # 읽는 자: forward()에서 KV 캐시 저장 및 조회, _fallback_attention()의 Decode 분기.
        # 값 범위: numel()==0이면 미초기화, numel()>0이면 초기화 완료.
        # 동기화: k_cache와 동일.
        self.v_cache: torch.Tensor = torch.tensor([])
        # Track whether KV cache has been properly initialized by ModelRunner
        # [한국어] _cache_initialized: KV 캐시가 ModelRunner에 의해 정상 초기화되었는지 여부.
        # False(기본값): 아직 ModelRunner.allocate_kv_cache()가 완료되지 않은 상태.
        # True: k_cache/v_cache가 유효한 텐서로 교체된 상태. forward()에서 최초 KV 저장 시 True로 설정.
        # 설정자: forward()에서 k_cache.numel()>0 확인 후 True로 설정.
        # 읽는 자: _fallback_attention()의 Decode 분기(미초기화 시 RuntimeError 발생).
        # 값 범위: bool.
        # 동기화: 단일 스레드 내에서만 변경됨. 레이어별 독립 플래그.
        self._cache_initialized: bool = False

    # [한국어]
    # extra_repr - 모듈 문자열 표현 반환 (디버깅/로깅용)
    #
    # @return: "num_heads=..., head_dim=..., num_kv_heads=..., scale=..., backend=..." 형식의 문자열.
    #          print(model)이나 repr(attention) 호출 시 표시됨.
    #
    # nn.Module의 extra_repr()를 오버라이드하여 이 레이어의 핵심 설정값을 사람이 읽기 쉽게 출력.
    # 모델 구조 디버깅, 설정 검증에 유용하다.
    #
    # 호출 체인:
    #   repr(nn.Module) → [extra_repr()]
    def extra_repr(self) -> str:
        # [한국어] num_heads, head_dim, num_kv_heads, scale, backend 클래스명을 포함한 문자열 반환.
        # backend.__class__.__name__으로 현재 선택된 백엔드 종류를 표시.
        return (
            f"num_heads={self.num_heads}, head_dim={self.head_dim}, "
            f"num_kv_heads={self.num_kv_heads}, scale={self.scale}, "
            f"backend={self.backend.__class__.__name__}"
        )

    # [한국어]
    # forward - 어텐션 연산 메인 진입점: KV 캐시 저장 + Prefill/Decode 분기 + FlashAttention 호출
    #
    # @q : Query 텐서. shape=(N, num_heads, head_dim), dtype=bfloat16/float16.
    #      N = 현재 배치의 총 토큰 수(Prefill) 또는 시퀀스 수(Decode, 각 시퀀스에서 새 토큰 1개).
    #      상위 레이어(QwenAttention.forward)에서 QKV projection 후 분리된 Q 텐서.
    # @k : Key 텐서. shape=(N, num_kv_heads, head_dim). GQA에서 num_kv_heads < num_heads.
    #      상위 레이어에서 QKV projection 후 분리된 K 텐서. RoPE가 적용된 상태.
    # @v : Value 텐서. shape=(N, num_kv_heads, head_dim).
    #      상위 레이어에서 QKV projection 후 분리된 V 텐서.
    # @return: 어텐션 출력 텐서. shape=(N, num_heads, head_dim).
    #          상위 레이어에서 output projection(Linear)에 입력됨.
    #
    # 이 메서드는 LLM 추론의 핵심 분기점이다:
    #   1) KV 캐시 저장: slot_mapping이 있으면 k/v를 물리 캐시 슬롯에 저장 (Prefill/Decode 공통).
    #      slot = block_id * block_size + intra_block_offset. 음수 슬롯은 프리픽스 캐시 히트(건너뜀).
    #   2) NPU 통합 추론 경로 (Priority 1): npu_fused_infer_attention_score. GQA 미지원.
    #   3) NPU Prefill/Decode 개별 경로 (Priority 2): npu_fusion_attention / npu_incre_flash_attention.
    #   4) CUDA FlashAttention 경로 (Priority 3):
    #      Prefill → flash_attn_varlen_func (가변 길이 배치, cu_seqlens로 처리).
    #      Decode  → flash_attn_with_kvcache (단일 토큰, block_table로 PagedAttention).
    #   5) 표준 PyTorch 폴백 (Priority 4): _fallback_attention().
    #
    # 실행 컨텍스트: 모든 Rank의 모델 forward pass에서 실행.
    #   CUDA Graph 캡처 경로에서도 동작하나, 워밍업 패스(block_tables=-1)에서는
    #   NPU 경로를 건너뛰는 is_warmup 체크가 있음.
    #
    # 에러 경로:
    #   - KV 캐시 미초기화 상태에서 Decode 진입 시 RuntimeError.
    #   - NPU/CUDA 경로 실패 시 logger.debug/warning 후 하위 우선순위 경로로 폴백.
    #
    # 호출 체인:
    #   QwenAttention.forward() → [Attention.forward()]
    #       → backend.store_kv_cache()
    #       → flash_attn_varlen_func / flash_attn_with_kvcache / _fallback_attention()
    def forward(
        self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor
    ) -> torch.Tensor:
        """Apply attention computation with KV-cache management.

        This method handles both prefill and decode phases, automatically
        selecting the optimal FlashAttention function based on:
        1. NPU unified inference API (highest priority)
        2. CUDA FlashAttention
        3. Fallback PyTorch implementation

        Args:
            q: Query tensor of shape (N, num_heads, head_dim)
            k: Key tensor of shape (N, num_kv_heads, head_dim)
            v: Value tensor of shape (N, num_kv_heads, head_dim)

        Returns:
            Attention output tensor of shape (N, num_heads, head_dim)

        Raises:
            RuntimeError: If KV cache is accessed before being initialized by ModelRunner

        Note:
            The method interacts with the global inference context to:
            - Store new K/V pairs to cache during prefill
            - Use cached K/V pairs for decode operations
            - Handle prefix caching when available
            - Leverage NPU BNSD layout and unified inference for optimal performance
        """
        # [한국어] 현재 추론 스텝의 컨텍스트를 contextvars에서 읽어옴.
        # context.is_prefill: True=Prefill(프롬프트 처리), False=Decode(토큰 생성).
        # context.slot_mapping: KV 캐시 저장 위치(슬롯 번호) 텐서.
        # context.block_tables: Decode 시 시퀀스별 블록 ID 목록.
        # context.cum_seqlens_q/k: Prefill 배치의 누적 시퀀스 길이 [0, L0, L0+L1, ...].
        context = get_context()
        # [한국어] k_cache, v_cache를 로컬 변수에 바인딩하여 반복 속성 접근을 최소화.
        # shape=(num_blocks, block_size, num_kv_heads, head_dim). 초기에는 빈 텐서일 수 있음.
        k_cache, v_cache = self.k_cache, self.v_cache

        # Ensure input tensors match cache dtype (critical for NPU operations)
        # [한국어] 입력 텐서 dtype을 KV 캐시 dtype에 맞춰 변환.
        # NPU 연산에서 dtype 불일치 시 오류가 발생하므로 명시적 캐스팅이 필요.
        # k_cache.numel()>0: 캐시가 초기화된 경우에만 확인 (미초기화 시 빈 텐서).
        if k_cache.numel() > 0:
            # [한국어] 캐시 텐서의 dtype을 타겟 dtype으로 추출.
            # 보통 bfloat16 또는 float16. 모델 설정에서 결정됨.
            target_dtype = k_cache.dtype
            # [한국어] Q/K/V 중 하나라도 dtype이 다르면 모두 캐스팅.
            # PyTorch는 dtype 불일치 연산에서 암묵적 변환을 하지 않는 경우가 있음.
            if q.dtype != target_dtype:
                q = q.to(target_dtype)  # [한국어] Query를 캐시 dtype으로 변환.
                k = k.to(target_dtype)  # [한국어] Key를 캐시 dtype으로 변환.
                v = v.to(target_dtype)  # [한국어] Value를 캐시 dtype으로 변환.

        # Store K/V to cache if cache is initialized
        # [한국어] KV 캐시가 초기화된 경우(numel()>0) 이번 스텝의 K/V를 캐시에 저장.
        # Prefill과 Decode 모두 이 경로를 통해 새 토큰의 KV를 캐시에 쓴다.
        if k_cache.numel() and v_cache.numel():
            # [한국어] KV 캐시가 유효한 텐서임을 확인했으므로 초기화 플래그를 True로 설정.
            self._cache_initialized = True
            # Only store if slot_mapping is available and valid
            # [한국어] slot_mapping이 존재하고 실제 슬롯이 있을 때만 KV를 캐시에 저장.
            # slot_mapping: shape=(총 토큰 수,), 각 토큰의 KV 캐시 물리 슬롯 번호.
            # slot = block_id * block_size + intra_block_offset.
            # 음수 슬롯: 프리픽스 캐시 히트로 이미 캐시에 있는 토큰 → 저장 건너뜀.
            if context.slot_mapping is not None and context.slot_mapping.numel() > 0:
                # [한국어] 백엔드의 KV 캐시 저장 메서드 호출.
                # 내부적으로 Triton 커널(CUDA) 또는 NPU 커널로 k/v를
                # slot_mapping이 가리키는 k_cache/v_cache 슬롯에 in-place 기록.
                self.backend.store_kv_cache(
                    k, v, k_cache, v_cache, context.slot_mapping
                )
        elif not context.is_prefill and not self._cache_initialized:
            # In decode phase, KV cache must be initialized
            # [한국어] Decode 단계인데 KV 캐시가 초기화되지 않은 상태 → 추론 파이프라인 버그.
            # ModelRunner.allocate_kv_cache()가 Decode 전에 반드시 호출되어야 함.
            raise RuntimeError(
                "KV cache has not been initialized. Ensure ModelRunner.allocate_kv_cache() "
                "is called before inference."
            )

        # NPU FA APIs (npu_fusion_attention, npu_fused_infer_attention_score)
        # do not support GQA (num_heads != num_kv_heads). Skip all NPU FA paths
        # for GQA models to avoid garbled output.
        # [한국어] NPU FA API들은 GQA(num_heads != num_kv_heads) 를 지원하지 않음.
        # GQA 모델(예: Qwen2-7B: num_heads=32, num_kv_heads=8)에서 NPU FA를 사용하면
        # 출력이 깨지므로, num_heads == num_kv_heads (MHA)일 때만 NPU FA 경로를 허용.
        _npu_fa_safe = self.num_heads == self.num_kv_heads  # [한국어] GQA 안전 여부 플래그.

        # NPU Flash Attention paths (Priority 1 + 2): GQA-safe check only once
        # [한국어] NPU 백엔드이고 GQA 안전한 경우에만 NPU FA 경로(Priority 1+2)를 시도.
        if isinstance(self.backend, NPUAttentionBackend) and _npu_fa_safe:
            # Priority 1: NPU unified inference API (most optimized)
            # Skip NPU path during warmup (empty/all-invalid block tables)
            # [한국어] block_tables를 로컬 변수에 바인딩하여 반복 접근 최소화.
            _bt = context.block_tables
            # [한국어] CUDA Graph 워밍업 패스 감지: Decode 단계이고 block_tables의 모든 값이 -1이면
            # 실제 KV 캐시 데이터가 없는 더미 패스이므로 NPU FA 계산을 건너뜀.
            # CUDA Graph는 고정 크기 입력으로 그래프를 캡처하기 위해 dummy block_tables로 forward를 실행.
            is_warmup = (
                not context.is_prefill  # [한국어] Decode 단계여야 워밍업이 의미 있음.
                and _bt is not None  # [한국어] block_tables가 설정된 경우.
                and _bt.numel() > 0  # [한국어] 비어 있지 않은 block_tables.
                and (_bt.shape[1] == 0 or not (_bt >= 0).any())  # [한국어] 유효한 블록 ID가 하나도 없음 → 워밍업.
            )
            # [한국어] 워밍업 패스가 아닐 때만 NPU 통합 추론 API를 시도.
            if not is_warmup:
                try:
                    # [한국어] NPU 통합 추론에 필요한 최대 시퀀스 길이 계산.
                    # context_lens: 각 시퀀스의 현재까지 생성된 토큰 수(KV 캐시 사용 길이).
                    # context_lens가 없으면 Q의 토큰 수(shape[0])를 최대 길이로 사용.
                    seq_length = (
                        context.context_lens.max().item()
                        if context.context_lens is not None
                        else q.shape[0]
                    )

                    # [한국어] NPU 전용 KV 캐시 포맷으로 변환.
                    # prepare_npu_cache: BSND → BNSD 레이아웃 변환, Prefill/Decode에 맞는
                    # 캐시 텐서 선택(Prefill: k/v 직접, Decode: k_cache/v_cache).
                    # BNSD: Batch, Num_heads, Seq_len, Dim_head (NPU 커널 요구 레이아웃).
                    npu_k_cache, npu_v_cache = self.backend.prepare_npu_cache(
                        k,
                        v,
                        k_cache,
                        v_cache,
                        context,
                        self.num_kv_heads,
                        self.head_dim,
                    )

                    # [한국어] NPU 통합 추론 API 호출 (npu_fused_infer_attention_score).
                    # Prefill/Decode를 단일 함수로 처리. BNSD 레이아웃 필수. GQA 미지원.
                    # scale: 어텐션 스케일링 계수(1/√head_dim).
                    # context_lens: Decode 시 각 시퀀스의 유효 KV 길이.
                    # is_prefill: 추론 단계 선택 (내부 커널 분기).
                    attn_out = self.backend.unified_inference(
                        q,
                        npu_k_cache,
                        npu_v_cache,
                        seq_length,
                        self.num_kv_heads,
                        scale=self.scale,
                        context_lens=context.context_lens,
                        is_prefill=context.is_prefill,
                    )

                    # [한국어] unified_inference 출력이 4D (BNSD 또는 BSND)인 경우 3D(N,H,D)로 변환.
                    if attn_out.dim() == 4:
                        # [한국어] Decode의 경우 시퀀스 길이 차원이 1 → squeeze로 제거.
                        if attn_out.shape[2] == 1:
                            attn_out = attn_out.squeeze(2)  # [한국어] (B,H,1,D) → (B,H,D) 형태로 축소.
                        else:
                            # [한국어] Prefill: (B,H,S,D) → transpose→(B,S,H,D) → view→(B*S,H,D).
                            # 상위 레이어가 (total_tokens, num_heads, head_dim) 형태를 기대함.
                            attn_out = (
                                attn_out.transpose(1, 2)  # [한국어] (B,H,S,D) → (B,S,H,D).
                                .contiguous()  # [한국어] 메모리 레이아웃을 연속으로 만들어 view 가능하게.
                                .view(-1, self.num_heads, self.head_dim)  # [한국어] (B*S,H,D) 로 평탄화.
                            )

                    return attn_out  # [한국어] NPU 통합 추론 성공 → 결과 반환 (이하 경로 건너뜀).

                except Exception as e:
                    # [한국어] NPU 통합 추론 실패 시 디버그 로그 후 하위 우선순위 경로로 폴백.
                    # 실패 원인: CANN 버전 불일치, 지원하지 않는 텐서 형상 등.
                    logger.debug(
                        "NPU unified inference failed: %s, trying NPU fallback paths", e
                    )

            # Priority 2: NPU-specific prefill/decode paths
            # [한국어] NPU 개별 Prefill/Decode 경로 (Priority 2).
            # torch_npu가 설치된 경우에 시도.
            if _NPU_FLASH_ATTN_AVAILABLE:
                # [한국어] NPU Prefill 경로: npu_fusion_attention 사용.
                if context.is_prefill:
                    # [한국어] 패킹된 배치(3D Q, cum_seqlens 있음) 처리.
                    # NPU npu_fusion_attention은 패딩된 4D BNSD 텐서를 요구하므로,
                    # 패킹된 3D 텐서를 배치별로 언패킹하여 패딩된 4D 텐서로 변환.
                    if q.dim() == 3 and context.cum_seqlens_q is not None:
                        # [한국어] cum_seqlens_q로부터 배치 크기 추출.
                        # cum_seqlens_q의 길이 = batch_size + 1 (마지막은 총 토큰 수).
                        batch_size = context.cum_seqlens_q.size(0) - 1
                        # [한국어] Prefill 배치의 최대 시퀀스 길이 (패딩 목표 길이).
                        max_seq = context.max_seqlen_q
                        # [한국어] 패딩된 Query 텐서 생성. shape=(B, H, max_seq, D). BNSD 레이아웃.
                        # 초기값 0으로 채워 패딩 영역을 명확히 구분.
                        padded_q = torch.zeros(
                            batch_size,
                            self.num_heads,
                            max_seq,
                            self.head_dim,
                            dtype=q.dtype,
                            device=q.device,
                        )
                        # [한국어] 패딩된 Key 텐서 생성. shape=(B, num_kv_heads, max_seq, D). BNSD 레이아웃.
                        padded_k = torch.zeros(
                            batch_size,
                            self.num_kv_heads,
                            max_seq,
                            self.head_dim,
                            dtype=k.dtype,
                            device=k.device,
                        )
                        # [한국어] 패딩된 Value 텐서 생성. shape=(B, num_kv_heads, max_seq, D). BNSD 레이아웃.
                        padded_v = torch.zeros(
                            batch_size,
                            self.num_kv_heads,
                            max_seq,
                            self.head_dim,
                            dtype=v.dtype,
                            device=v.device,
                        )
                        # [한국어] 배치의 각 시퀀스를 패딩된 텐서에 복사.
                        for i in range(batch_size):
                            # [한국어] i번 시퀀스의 토큰 범위를 cum_seqlens_q에서 추출.
                            start = context.cum_seqlens_q[i].item()  # [한국어] 시퀀스 i의 시작 토큰 인덱스.
                            end = context.cum_seqlens_q[i + 1].item()  # [한국어] 시퀀스 i의 끝 토큰 인덱스(exclusive).
                            s_len = end - start  # [한국어] 시퀀스 i의 실제 토큰 수(패딩 미포함).
                            # [한국어] 패킹된 Q에서 슬라이스 → BNSD 형태로 채움.
                            # q[start:end]: shape=(s_len, H, D), transpose(0,1): (H, s_len, D).
                            # padded_q[i, :, :s_len]: (H, s_len, D) 슬롯에 복사.
                            padded_q[i, :, :s_len] = q[start:end].transpose(0, 1)
                            padded_k[i, :, :s_len] = k[start:end].transpose(0, 1)  # [한국어] K도 같은 방식으로 복사.
                            padded_v[i, :, :s_len] = v[start:end].transpose(0, 1)  # [한국어] V도 같은 방식으로 복사.

                        try:
                            # [한국어] NPU 백엔드의 forward(=npu_fusion_attention)로 Prefill 어텐션 계산.
                            # 입력: 패딩된 BNSD 텐서. is_causal=True: 인과적 마스크 적용.
                            attn_out = self.backend.forward(
                                padded_q, padded_k, padded_v, is_causal=True
                            )
                            # [한국어] 출력에서 실제 시퀀스 길이만큼 잘라냄 (패딩 제거).
                            attn_out = attn_out[:, :, :max_seq].contiguous()
                            # [한국어] BNSD(B,H,S,D) → BSND(B,S,H,D) → (B*S, H, D) 형태로 변환.
                            # 상위 레이어가 (total_tokens, num_heads, head_dim) 형태를 기대.
                            attn_out = (
                                attn_out.transpose(1, 2)  # [한국어] (B,H,S,D) → (B,S,H,D).
                                .contiguous()  # [한국어] 메모리 연속성 확보.
                                .view(-1, self.num_heads, self.head_dim)  # [한국어] (B*S,H,D) 로 평탄화.
                            )
                            # [한국어] 실제 유효 토큰만 남김 (패딩된 배치에서 실제 총 토큰 수만큼 슬라이스).
                            total_tokens = context.cum_seqlens_q[-1].item()
                            attn_out = attn_out[:total_tokens]  # [한국어] 패딩 토큰 제거.
                            return attn_out  # [한국어] NPU Prefill 성공 → 결과 반환.
                        except Exception as e:
                            # [한국어] NPU Prefill 실패 시 경고 후 하위 우선순위 경로로 폴백.
                            logger.warning("NPU prefill fallback failed: %s", e)
                else:
                    # [한국어] NPU Decode 경로: npu_incre_flash_attention 사용.
                    # block_tables의 모든 값이 0 이상이어야 유효한 캐시 블록임.
                    block_tables_valid = (
                        context.block_tables is not None  # [한국어] block_tables가 설정됨.
                        and context.block_tables.numel() > 0  # [한국어] 비어 있지 않음.
                        and (context.block_tables >= 0).all()  # [한국어] 모든 블록 ID가 유효(≥0).
                    )
                    # [한국어] npu_incre_flash_attention 함수가 있고, 캐시가 초기화되었고,
                    # block_tables가 유효한 경우에만 NPU 증분 어텐션 실행.
                    if (
                        npu_incre_flash_attention is not None
                        and k_cache.numel() > 0
                        and block_tables_valid
                    ):
                        try:
                            # [한국어] q를 BNSD 레이아웃으로 변환: (N, H, D) → (N, H, 1, D).
                            # npu_incre_flash_attention은 BNSD 입력을 요구하며 S=1 (Decode=단일 토큰).
                            q_npu = q.unsqueeze(2)
                            # [한국어] NPU 증분(incremental) FlashAttention 호출.
                            # Decode 단계에서 캐시된 KV로부터 어텐션을 계산.
                            # input_layout="BNSD": 텐서 레이아웃 명시.
                            # actual_seq_lengths: 각 시퀀스의 현재 KV 캐시 길이.
                            # block_table: 시퀀스별 KV 캐시 블록 ID 목록.
                            attn_out = npu_incre_flash_attention(
                                q_npu,
                                k_cache,
                                v_cache,
                                num_heads=self.num_heads,
                                num_key_value_heads=self.num_kv_heads,
                                input_layout="BNSD",  # [한국어] NPU 커널이 요구하는 텐서 레이아웃.
                                scale_value=self.scale,  # [한국어] 어텐션 스케일링 계수.
                                actual_seq_lengths=context.context_lens,  # [한국어] 유효 KV 캐시 길이.
                                block_table=context.block_tables,  # [한국어] PagedAttention 블록 테이블.
                            )
                            return attn_out.squeeze(2)  # [한국어] (N,H,1,D) → (N,H,D) 형태로 축소 후 반환.
                        except Exception as e:
                            # [한국어] NPU Decode 실패 시 경고 후 하위 우선순위 경로(CUDA/폴백)로 진행.
                            logger.warning("NPU decode fallback failed: %s", e)

        # Priority 3: CUDA FlashAttention
        # [한국어] CUDA FlashAttention 경로 (Priority 3).
        # flash-attn 라이브러리가 설치된 CUDA 환경에서 사용.
        if _FLASH_ATTN_AVAILABLE:
            # [한국어] Prefill 단계: 프롬프트 전체 시퀀스 처리.
            if context.is_prefill:
                # Prefill phase: process entire prompt sequence
                # In prefill, if a prefix cache exists we use cached KV tensors
                # [한국어] 프리픽스 캐시 히트 처리: block_tables가 있으면 k_cache/v_cache를
                # K/V로 사용. 이미 캐시에 있는 프리픽스 토큰의 KV를 재사용.
                if context.block_tables is not None:
                    k, v = k_cache, v_cache  # [한국어] K/V를 기존 캐시로 교체.

                # [한국어] flash_attn_varlen_func: 가변 길이 배치용 FlashAttention.
                # cu_seqlens_q/k(누적 시퀀스 길이)로 패딩 없이 배치 처리.
                # 예: 배치 [L0, L1, L2] → cu_seqlens = [0, L0, L0+L1, L0+L1+L2].
                if flash_attn_varlen_func is not None:
                    # Flatten BNSD to (total_tokens, num_heads, head_dim) if needed
                    # [한국어] 입력이 BNSD 형태(4D)인 경우 flash_attn_varlen_func이 요구하는
                    # (total_tokens, num_heads, head_dim) 형태로 평탄화.
                    if q.dim() == 4:
                        # [한국어] (B,H,S,D) → transpose(1,2)→(B,S,H,D) → view→(B*S,H,D).
                        q = (
                            q.transpose(1, 2)  # [한국어] Head 축과 Seq 축 교환.
                            .contiguous()  # [한국어] 메모리 연속성 확보 (view 전 필수).
                            .view(-1, self.num_heads, self.head_dim)  # [한국어] 배치 평탄화.
                        )
                        # [한국어] K도 같은 방식으로 평탄화. num_kv_heads 사용 (GQA 지원).
                        if k.dim() == 4:
                            k = (
                                k.transpose(1, 2)  # [한국어] (B,H,S,D) → (B,S,H,D).
                                .contiguous()  # [한국어] 메모리 연속성 확보.
                                .view(-1, self.num_kv_heads, self.head_dim)  # [한국어] 배치 평탄화.
                            )
                            v = (
                                v.transpose(1, 2)  # [한국어] V도 같은 방식으로 평탄화.
                                .contiguous()
                                .view(-1, self.num_kv_heads, self.head_dim)
                            )

                    # [한국어] flash_attn_varlen_func 호출: 가변 길이 배치 FlashAttention.
                    # q/k/v: shape=(total_tokens, num_heads/num_kv_heads, head_dim).
                    # cu_seqlens_q/k: 배치의 누적 시퀀스 길이 [0, L0, L0+L1, ...] (int32).
                    # max_seqlen_q/k: 배치 내 최대 시퀀스 길이 (커널 최적화 힌트).
                    # softmax_scale: 어텐션 스케일링 계수 (1/√head_dim).
                    # causal=True: 인과적 마스크 적용 (GPT 스타일 단방향 어텐션).
                    # block_table: 프리픽스 캐시 히트 시 캐시 블록 위치 정보.
                    attn_out: torch.Tensor = flash_attn_varlen_func(
                        q,
                        k,
                        v,
                        max_seqlen_q=context.max_seqlen_q,  # [한국어] 배치 내 Q 최대 길이.
                        cu_seqlens_q=context.cum_seqlens_q,  # [한국어] 배치 누적 Q 길이.
                        max_seqlen_k=context.max_seqlen_k,  # [한국어] 배치 내 K 최대 길이.
                        cu_seqlens_k=context.cum_seqlens_k,  # [한국어] 배치 누적 K 길이.
                        softmax_scale=self.scale,  # [한국어] 1/√head_dim 스케일링 계수.
                        causal=True,  # [한국어] 인과적 마스크: 미래 토큰 어텐션 불허.
                        block_table=context.block_tables,  # [한국어] 프리픽스 캐시 블록 테이블.
                    )
                else:
                    # [한국어] flash_attn_varlen_func이 None인 경우 (일반적으로 발생하지 않음)
                    # 표준 PyTorch 폴백 어텐션 사용.
                    attn_out = self._fallback_attention(q, k, v, context)
            else:
                # Decode phase: generate single token using cached K/V
                # [한국어] Decode 단계: 캐시된 KV를 사용해 새 토큰 1개에 대한 어텐션 계산.
                # flash_attn_with_kvcache: PagedAttention 방식으로 캐시 블록에서 KV를 읽음.
                if flash_attn_with_kvcache is not None:
                    # [한국어] flash_attn_with_kvcache 호출.
                    # q.unsqueeze(1): (N, H, D) → (N, 1, H, D). S=1 (각 시퀀스에서 새 토큰 1개).
                    # k_cache/v_cache: 전체 KV 캐시 텐서. block_table로 접근 위치 결정.
                    # cache_seqlens: 각 시퀀스의 현재 KV 캐시 길이 (context_lens).
                    # block_table: 시퀀스별 KV 블록 ID 목록 (PagedAttention 페이지 테이블).
                    attn_out = flash_attn_with_kvcache(
                        q.unsqueeze(1),  # [한국어] (N,H,D) → (N,1,H,D): 시퀀스 길이 차원 추가.
                        k_cache,  # [한국어] 전체 Key KV 캐시. shape=(num_blocks,block_size,kv_heads,dim).
                        v_cache,  # [한국어] 전체 Value KV 캐시.
                        cache_seqlens=context.context_lens,  # [한국어] 각 시퀀스의 유효 KV 캐시 길이.
                        block_table=context.block_tables,  # [한국어] PagedAttention 블록 테이블.
                        softmax_scale=self.scale,  # [한국어] 어텐션 스케일링 계수.
                        causal=True,  # [한국어] 인과적 마스크 (Decode에서는 실질적으로 무관하지만 일관성).
                    )
                else:
                    # [한국어] flash_attn_with_kvcache가 None인 경우 (일반적으로 발생하지 않음)
                    # 표준 PyTorch 폴백으로 Decode 처리.
                    attn_out = self._fallback_attention(q, k, v, context)
        else:
            # Fallback to standard attention when FlashAttention is not available
            # This is less efficient but ensures compatibility
            # [한국어] FlashAttention 미설치 환경(CPU, XPU, MPS 등)에서의 폴백.
            # 성능은 낮지만 모든 PyTorch 지원 디바이스에서 동작.
            attn_out = self._fallback_attention(q, k, v, context)

        # [한국어] 최종 어텐션 출력 반환. shape=(N, num_heads, head_dim).
        # 상위 레이어(QwenAttention.forward)에서 output projection(Linear)에 입력됨.
        return attn_out

    # [한국어]
    # _fallback_attention - FlashAttention 불가 시 순수 PyTorch 기반 어텐션 구현
    #
    # @q       : Query 텐서. shape=(N, num_heads, head_dim).
    #            Prefill: N=총 토큰 수, Decode: N=시퀀스 수.
    # @k       : Key 텐서. shape=(N, num_kv_heads, head_dim).
    # @v       : Value 텐서. shape=(N, num_kv_heads, head_dim).
    # @context : 추론 컨텍스트. is_prefill/cum_seqlens_q/k/context_lens/block_tables 포함.
    #            타입은 Any (순환 임포트 방지). 실제 타입은 utils/context.py의 InferenceContext.
    # @return  : 어텐션 출력 텐서. shape=(N, num_heads, head_dim).
    #
    # 이 메서드는 CPU, XPU, MPS 등 FlashAttention 미지원 환경의 기본 경로이며,
    # NPU에서도 NPU FA 경로가 모두 실패했을 때 최종 폴백으로 사용된다.
    # Prefill: 배치 내 각 시퀀스를 cum_seqlens_q/k로 분리하여 causal attention 계산.
    # Decode : PageAttention(_page_attn)으로 블록 테이블을 따라 KV 캐시에서 어텐션 계산.
    #
    # 에러 경로:
    #   - Prefill 시 cum_seqlens_q/k 미설정 → RuntimeError.
    #   - Decode 시 KV 캐시 미초기화 또는 context_lens/block_tables 미설정 → RuntimeError.
    #
    # 호출 체인:
    #   Attention.forward() → [_fallback_attention()]
    #       Prefill: → _repeat_kv_heads() → _compute_attention_weights()
    #       Decode : → _page_attn(PageAttention/BufferedPageAttention)
    def _fallback_attention(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        context: Any,
    ) -> torch.Tensor:
        """Standard PyTorch attention fallback for all devices."""
        # No warning here — fallback is the expected path on NPU and other non-CUDA devices

        # [한국어] Prefill 단계: 프롬프트의 전체 시퀀스에 인과적 어텐션 적용.
        # 배치 내 여러 시퀀스가 패킹(연결)된 텐서를 개별 시퀀스로 분리해 처리.
        if context.is_prefill:
            # For prefill, process complete sequences with causal masking
            # Split concatenated batch by cumulative sequence lengths
            # [한국어] cum_seqlens_q/k: 배치 분리에 필수. 없으면 파이프라인 버그.
            if context.cum_seqlens_q is None or context.cum_seqlens_k is None:
                raise RuntimeError(
                    "Cumulative sequence lengths not set in context for prefill phase. "
                    "This is a bug in the inference pipeline."
                )

            # [한국어] 배치 크기 = cum_seqlens_q 길이 - 1.
            # cum_seqlens_q = [0, L0, L0+L1, ...], 길이=batch_size+1.
            batch_size = context.cum_seqlens_q.size(0) - 1
            # [한국어] 각 시퀀스의 어텐션 출력을 모아두는 리스트. cat으로 합침.
            outputs = []

            # [한국어] 배치 내 각 시퀀스를 순차 처리. 폴백이라 배치 병렬성 없음.
            for i in range(batch_size):
                # Extract sequence i from concatenated batch
                # [한국어] cum_seqlens_q에서 i번 시퀀스의 Q 토큰 범위 추출.
                q_start = context.cum_seqlens_q[i].item()  # [한국어] 시퀀스 i Q 시작 인덱스.
                q_end = context.cum_seqlens_q[i + 1].item()  # [한국어] 시퀀스 i Q 끝 인덱스(exclusive).
                # [한국어] cum_seqlens_k에서 i번 시퀀스의 K/V 토큰 범위 추출.
                k_start = context.cum_seqlens_k[i].item()  # [한국어] 시퀀스 i K 시작 인덱스.
                k_end = context.cum_seqlens_k[i + 1].item()  # [한국어] 시퀀스 i K 끝 인덱스(exclusive).

                q_seq = q[q_start:q_end]  # [seqlen_q, num_heads, head_dim]
                k_seq = k[k_start:k_end]  # [seqlen_k, num_kv_heads, head_dim]
                v_seq = v[k_start:k_end]  # [seqlen_k, num_kv_heads, head_dim]

                # Expand for attention computation: [1, seqlen, num_heads, head_dim]
                # [한국어] _compute_attention_weights는 배치 차원(1)이 있는 4D 텐서를 기대.
                # unsqueeze(0)으로 배치 차원 추가: (S,H,D) → (1,S,H,D).
                q_seq = q_seq.unsqueeze(0)  # [한국어] (seqlen_q, H, D) → (1, seqlen_q, H, D).
                k_seq = k_seq.unsqueeze(0)  # [한국어] (seqlen_k, kv_H, D) → (1, seqlen_k, kv_H, D).
                v_seq = v_seq.unsqueeze(0)  # [한국어] (seqlen_k, kv_H, D) → (1, seqlen_k, kv_H, D).

                # Handle GQA/MQA: repeat k/v heads to match q heads
                # [한국어] GQA 처리: num_kv_heads < num_heads이면 KV 헤드를 Q 헤드 수만큼 반복.
                # FlashAttention은 GQA를 네이티브 지원하지만 폴백은 명시적 repeat가 필요.
                k_seq, v_seq = self._repeat_kv_heads(k_seq, v_seq)

                # Compute attention for this sequence
                # [한국어] 단일 시퀀스에 대한 scaled dot-product attention 계산.
                # 출력: (seqlen_q, num_heads, head_dim).
                out_seq = self._compute_attention_weights(q_seq, k_seq, v_seq, q.device)
                outputs.append(out_seq)  # [한국어] 이 시퀀스의 출력을 리스트에 추가.

            # Concatenate outputs from all sequences
            # [total_tokens, num_heads, head_dim]
            # [한국어] 모든 시퀀스의 출력을 dim=0(토큰 차원)으로 연결.
            # 결과 shape: (총 토큰 수, num_heads, head_dim).
            attn_out = torch.cat(outputs, dim=0)
        else:
            # For decode, use page attention over cached K/V blocks
            # [한국어] Decode 단계: PageAttention으로 KV 캐시 블록에서 어텐션 계산.
            # KV 캐시가 초기화되지 않으면 파이프라인 오류.
            if not self._cache_initialized:
                raise RuntimeError(
                    "KV cache must be initialized before decode phase. "
                    "This indicates a problem with the inference pipeline."
                )

            # [한국어] Decode 단계에서 PageAttention이 필요한 context_lens/block_tables 확인.
            if context.context_lens is None or context.block_tables is None:
                raise RuntimeError(
                    "Context lengths or block tables not set for decode phase. "
                    "This is a bug in the inference pipeline."
                )

            # [한국어] PageAttention 또는 BufferedPageAttention 호출.
            # q: (N, num_heads, head_dim) — N=시퀀스 수, 각 시퀀스에서 새 토큰 1개.
            # self.k_cache/v_cache: (num_blocks, block_size, num_kv_heads, head_dim).
            # context.block_tables: (N, max_blocks_per_seq) — 시퀀스별 블록 ID 목록.
            # context.context_lens: (N,) — 각 시퀀스의 현재 KV 캐시 길이.
            # self.scale: 어텐션 스케일링 계수(1/√head_dim).
            attn_out = self._page_attn(
                q,
                self.k_cache,
                self.v_cache,
                context.block_tables,
                context.context_lens,
                self.scale,
            )

        # [한국어] Prefill 또는 Decode의 어텐션 출력 반환.
        return attn_out

    # [한국어]
    # _repeat_kv_heads - GQA/MQA에서 KV 헤드를 Q 헤드 수에 맞게 반복 확장
    #
    # @k : Key 텐서. shape=[1, seqlen, num_kv_heads, head_dim] (4D) 또는
    #      [1, 1, seqlen, num_kv_heads, head_dim] (5D).
    # @v : Value 텐서. k와 동일한 shape.
    # @return: (k_repeated, v_repeated). GQA인 경우 num_kv_heads가 num_heads로 확장됨.
    #          MHA(num_heads==num_kv_heads)인 경우 입력 텐서 그대로 반환.
    #
    # GQA(Grouped Query Attention): 여러 Q 헤드가 하나의 KV 헤드를 공유.
    # repeat_interleave: [kv_h0, kv_h1, ...] → [kv_h0, kv_h0, kv_h1, kv_h1, ...]
    # (각 KV 헤드를 repeat_factor=num_heads/num_kv_heads 배만큼 연속 반복).
    # 이 연산은 메모리 복사가 발생하므로, FlashAttention처럼 GQA를 네이티브 지원하는
    # 커널보다 느리다. _fallback_attention에서만 사용.
    #
    # 호출 체인:
    #   _fallback_attention() → [_repeat_kv_heads()] → (텐서 반환)
    def _repeat_kv_heads(
        self,
        k: torch.Tensor,
        v: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Repeat key/value heads to match query heads for GQA/MQA.

        Args:
            k: Key tensor
            v: Value tensor

        Returns:
            Tuple of (repeated_k, repeated_v) if GQA/MQA, otherwise (k, v)
        """
        # [한국어] GQA 조건 확인: num_kv_heads가 num_heads보다 작으면 헤드 반복 필요.
        # MHA(num_kv_heads==num_heads): 바로 반환.
        if self.num_kv_heads != self.num_heads:
            # [한국어] 각 KV 헤드를 몇 번씩 반복할지 계산.
            # 예: num_heads=32, num_kv_heads=8 → repeat_factor=4.
            # 즉 KV 헤드 하나를 Q 헤드 4개가 공유.
            repeat_factor = self.num_heads // self.num_kv_heads
            # Dynamically determine the dimension to repeat based on tensor shape
            # Rank 4: [batch, seqlen, num_kv_heads, head_dim] -> repeat at dim=2
            # Rank 5: [1, batch, seqlen, num_kv_heads, head_dim] -> repeat at dim=3
            # [한국어] 텐서 랭크에 따라 헤드 차원의 인덱스 결정.
            # 4D 텐서(배치+시퀀스+헤드+차원): 헤드 차원은 dim=2.
            # 5D 텐서(여분 배치+배치+시퀀스+헤드+차원): 헤드 차원은 dim=3.
            head_dim = 3 if k.dim() == 5 else 2
            # [한국어] K 텐서의 헤드 차원을 repeat_factor배 반복 확장.
            # repeat_interleave: [h0,h1,...,h_{kv-1}] → [h0*n,h1*n,...,h_{kv-1}*n] (연속 반복).
            k = k.repeat_interleave(repeat_factor, dim=head_dim)
            # [한국어] V 텐서도 동일하게 헤드 차원 확장.
            v = v.repeat_interleave(repeat_factor, dim=head_dim)
        # [한국어] 확장된(또는 변경 없는) K, V 텐서 반환.
        return k, v

    # [한국어]
    # _compute_attention_weights - 단일 시퀀스에 대한 scaled dot-product attention 계산
    #
    # @q      : Query 텐서. shape=[1, seqlen_q, num_heads, head_dim].
    #           _fallback_attention에서 배치 차원(1)을 추가한 상태로 전달됨.
    # @k      : Key 텐서. shape=[1, seqlen_k, num_heads, head_dim].
    #           _repeat_kv_heads()를 통해 GQA 확장된 후 전달됨.
    # @v      : Value 텐서. shape=[1, seqlen_k, num_heads, head_dim].
    # @device : 인과적 마스크 생성에 사용할 디바이스. q.device에서 전달.
    # @return : 어텐션 출력 텐서. shape=[seqlen_q, num_heads, head_dim].
    #           배치 차원이 제거된 상태로 반환.
    #
    # 표준 Scaled Dot-Product Attention 구현:
    #   1) 어텐션 점수 = QK^T * scale
    #   2) 인과적 마스크 적용 (미래 토큰 → -inf)
    #   3) Softmax로 확률 분포 변환
    #   4) 어텐션 가중합 = probs @ V
    #
    # 인과적 마스크:
    #   seqlen_q > 1일 때만 적용. Decode(seqlen_q==1)는 항상 과거를 보므로 마스크 불필요.
    #   torch.triu(diagonal=seqlen_k-seqlen_q+1): 상삼각 부분(미래)을 -inf로 채움.
    #   seqlen_q != seqlen_k인 경우(프리픽스 캐시 사용): diagonal 오프셋으로 보정.
    #
    # 실행 컨텍스트: _fallback_attention()의 Prefill 분기에서만 호출.
    #   단일 시퀀스를 처리하므로 배치 수준 병렬성 없음. 성능은 FlashAttention 대비 낮음.
    #
    # 호출 체인:
    #   _fallback_attention() → _repeat_kv_heads() → [_compute_attention_weights()]
    def _compute_attention_weights(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        device: torch.device,
    ) -> torch.Tensor:
        """Compute attention weights and output for a single sequence.

        Args:
            q: Query tensor of shape [1, seqlen_q, num_heads, head_dim]
            k: Key tensor of shape [1, seqlen_k, num_heads, head_dim]
            v: Value tensor of shape [1, seqlen_k, num_heads, head_dim]
            device: Device for creating masks

        Returns:
            Output tensor of shape [seqlen_q, num_heads, head_dim]
        """
        # Compute attention: [1, num_heads, seqlen_q, seqlen_k]
        # [1, num_heads, seqlen_q, head_dim] @ [1, num_heads, seqlen_k, head_dim]
        # -> [1, num_heads, seqlen_q, seqlen_k]
        # [한국어] 어텐션 점수 계산: Q * K^T * scale.
        # q.transpose(1,2): (1,S_q,H,D) → (1,H,S_q,D).
        # k.transpose(1,2).transpose(-2,-1): (1,S_k,H,D) → (1,H,S_k,D) → (1,H,D,S_k).
        # matmul: (1,H,S_q,D) @ (1,H,D,S_k) → (1,H,S_q,S_k).
        # scale: 1/√head_dim → 소프트맥스 전 그라디언트 폭발 방지.
        attn_weights = (
            torch.matmul(q.transpose(1, 2), k.transpose(1, 2).transpose(-2, -1))
            * self.scale
        )
        # Apply causal mask (lower triangular)
        # [한국어] 어텐션 점수에서 Q와 K의 시퀀스 길이 추출.
        seqlen_q = q.size(1)  # [한국어] Query 토큰 수 (unsqueeze 전 원래 길이).
        seqlen_k = k.size(1)  # [한국어] Key 토큰 수 (프리픽스 캐시 시 seqlen_q < seqlen_k).
        # [한국어] seqlen_q > 1: Prefill 단계에서만 인과적 마스크가 필요.
        # Decode(seqlen_q==1)는 단일 새 토큰이 기존 모든 KV를 볼 수 있으므로 마스크 불필요.
        if seqlen_q > 1:
            # Create causal mask: allow attending to all keys up to current position
            # [한국어] 인과적 마스크 생성: 상삼각 부분(미래 위치)을 True로 설정.
            # torch.triu: diagonal 이상의 상삼각 원소를 1로 설정 (나머지 0).
            # diagonal=seqlen_k-seqlen_q+1: 프리픽스 캐시 사용 시(seqlen_k>seqlen_q)
            # diagonal을 오른쪽으로 이동하여 프리픽스 위치에 어텐션을 허용.
            causal_mask = torch.triu(
                torch.ones(seqlen_q, seqlen_k, device=device, dtype=torch.bool),
                diagonal=seqlen_k - seqlen_q + 1,
            )
            # [한국어] 마스크가 True인 위치(미래 토큰)에 -inf를 채워 소프트맥스에서 0이 되게.
            attn_weights = attn_weights.masked_fill(causal_mask, float("-inf"))

        # Softmax and weighted sum
        # [한국어] 어텐션 점수를 소프트맥스로 확률 분포로 변환.
        # dim=-1: 각 쿼리 토큰이 모든 키 토큰에 대한 확률합=1이 되도록 키 차원에서 정규화.
        attn_probs = torch.softmax(attn_weights, dim=-1)
        # [1, num_heads, seqlen_q, seqlen_k] @ [1, num_heads, seqlen_k, head_dim]
        # -> [1, num_heads, seqlen_q, head_dim]
        # [한국어] 어텐션 확률과 Value의 가중합 계산.
        # v.transpose(1,2): (1,S_k,H,D) → (1,H,S_k,D).
        # matmul: (1,H,S_q,S_k) @ (1,H,S_k,D) → (1,H,S_q,D).
        out_seq = torch.matmul(attn_probs, v.transpose(1, 2))
        # Reshape back to original format
        # [한국어] 배치 차원 제거 및 헤드/시퀀스 축 복원.
        # squeeze(0): (1,H,S_q,D) → (H,S_q,D). 배치 차원 제거.
        # transpose(0,1): (H,S_q,D) → (S_q,H,D). 시퀀스 차원을 앞으로.
        # 결과: (seqlen_q, num_heads, head_dim) — _fallback_attention이 기대하는 shape.
        out_seq = out_seq.squeeze(0).transpose(0, 1)  # [seqlen_q, num_heads, head_dim]
        # [한국어] 단일 시퀀스의 어텐션 출력 반환.
        return out_seq
