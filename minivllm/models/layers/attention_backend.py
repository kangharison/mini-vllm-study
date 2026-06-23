# [한국어 설명] 어텐션 백엔드 추상화 레이어 (attention_backend.py)
#
# === 파일의 역할 ===
# 이 파일은 mini-vLLM에서 어텐션 연산을 수행하는 다양한 백엔드(CUDA FlashAttention,
# 화웨이 NPU 전용 커널, 범용 PyTorch SDPA)를 단일 인터페이스(AttentionBackend ABC)로
# 통합한다. 상위 레이어(attention.py)는 디바이스 종류를 몰라도 되며, 이 파일이
# 런타임에 적절한 구현체를 선택한다. KV 캐시를 물리 슬롯에 기록하는
# store_kv_cache 연산도 함께 구현하며, CUDA 환경에서는 Triton 커널로 가속한다.
#
# === 전체 아키텍처에서의 위치 ===
# 호출 체인: InferenceExecutor.model.forward()
#             → Attention.forward() [layers/attention.py]
#               → AttentionBackend.forward()       ← 이 파일
#               → AttentionBackend.store_kv_cache() ← 이 파일
# 실행 컨텍스트: Rank 0 메인 프로세스 및 Rank>0 worker 프로세스 모두에서 실행.
# Prefill 단계: 가변 길이 시퀀스 배치, 인과적(causal) 마스킹.
# Decode 단계: 시퀀스당 토큰 1개, KV 캐시에서 과거 K/V를 읽어 어텐션 계산.
# CUDA Graph: Decode 경로에서 CUDA Graph replay 대상이 될 수 있음.
#
# === 타 모듈과의 연결 ===
# 의존: minivllm/models/layers/npu_flash_attention.py (NPU FA 커널),
#       minivllm/utils/device.py (NPU 가용성 검사),
#       torch_npu (화웨이 NPU SDK), flash_attn (NVIDIA FA 라이브러리),
#       triton (GPU 커스텀 커널 컴파일러).
# 피의존: minivllm/models/layers/attention.py 가 이 파일의 클래스를 인스턴스화.
# 공유 자료구조: slot_mapping (각 토큰의 KV 캐시 물리 슬롯 번호),
#               k_cache/v_cache (PagedAttention 블록 풀 텐서),
#               block_tables (Decode 시 시퀀스별 블록 ID 목록).
# 데이터 흐름: Q/K/V 텐서 → 어텐션 출력 텐서,
#              K/V 텐서 + slot_mapping → k_cache/v_cache (KV 캐시 갱신).
#
# === 주요 함수/구조체 요약 ===
# AttentionBackend        : forward()와 store_kv_cache()를 강제하는 추상 기반 클래스.
# StandardAttentionBackend: PyTorch SDPA 기반 범용 구현 (모든 디바이스 폴백).
# FlashAttentionBackend   : CUDA 전용 flash-attn 라이브러리 래퍼.
# NPUAttentionBackend     : 화웨이 Ascend NPU 전용 최적화 구현체.
# store_kvcache_kernel    : Triton JIT 커널 — 배치별 슬롯 매핑으로 KV 캐시에 직접 저장.
"""Attention backend abstraction layer.

This module provides a unified interface for different attention backends
(CUDA, NPU, CPU) with proper error handling and type safety.
It also implements efficient KV-cache storage kernels.
"""

# [한국어] 추상 기반 클래스(ABC)와 추상 메서드 데코레이터 — AttentionBackend 인터페이스 정의에 사용.
from abc import ABC, abstractmethod
# [한국어] Any 타입 힌트 — prepare_npu_cache의 context 파라미터처럼 타입이 다양한 경우 사용.
from typing import Any

# [한국어] PyTorch 핵심 패키지 — 텐서 연산, 타입 검사, 디바이스 관리 전반에 사용.
import torch
# [한국어] torch.nn.functional — scaled_dot_product_attention(SDPA)를 직접 호출하기 위해 임포트.
import torch.nn.functional as F
# [한국어] Tensor 타입 — 함수 시그니처 타입 힌트를 간결하게 표기하기 위해 별칭 임포트.
from torch import Tensor

# Optional imports for NPU Flash Attention
# [한국어] NPU FA 커널 선택적 임포트 — 화웨이 Ascend NPU 환경에서만 존재하며,
#          CUDA나 CPU 환경에서는 ImportError가 발생하므로 try/except로 감싼다.
try:
    from minivllm.models.layers.npu_flash_attention import (
        SPARSE_MODE,          # [한국어] NPU FA의 sparse attention 모드 상수 (Decode 단계에서 사용).
        npu_flash_attn_func,  # [한국어] NPU 전용 Flash Attention 함수 — BSND 레이아웃 입력 처리.
    )

except ImportError:
    # [한국어] NPU FA 라이브러리가 없으면 SPARSE_MODE를 0(비활성)으로 대체.
    #          npu_flash_attn_func는 임포트되지 않으므로 NPUAttentionBackend.forward()에서
    #          이 경로에 진입하면 NameError가 발생 — NPU 환경 외에서는 호출되지 않아야 한다.
    SPARSE_MODE = 0

# Optional imports for NPU unified inference
# [한국어] torch_npu 선택적 임포트 — npu_fused_infer_attention_score 커널을 가져온다.
#          이 커널은 Prefill/Decode 통합 NPU 어텐션 연산으로, BNSD 레이아웃 필수.
try:
    import torch_npu  # [한국어] 화웨이 NPU PyTorch 확장 패키지.

    if hasattr(torch_npu, "npu_fused_infer_attention_score"):
        # [한국어] 커널이 존재하면 모듈 수준 변수에 바인딩 — NPUAttentionBackend.__init__에서 참조.
        npu_fused_infer_attention_score = torch_npu.npu_fused_infer_attention_score
    else:
        # [한국어] 구버전 torch_npu에는 해당 커널이 없을 수 있다 — None으로 설정해 폴백 경로 활성화.
        npu_fused_infer_attention_score = None
except ImportError:
    # [한국어] torch_npu 자체가 없는 환경(CUDA/CPU)에서는 None으로 초기화.
    npu_fused_infer_attention_score = None

# [한국어] 프로젝트 공통 로거 팩토리 — __name__(__module__ 경로)을 기반으로 계층형 로거 생성.
from minivllm.utils.logger_utils import get_logger

# [한국어] 이 모듈 전용 로거 인스턴스 — 임포트 실패 경고, FA 폴백 경고 등에 사용.
logger = get_logger(__name__)

# Optional imports for high-performance kernels
# [한국어] Triton 가용성 플래그 — store_kvcache_kernel 정의 여부와 store_kv_cache의 커널 분기를 제어.
_TRITON_AVAILABLE = False
try:
    # [한국어] Triton — NVIDIA GPU용 커스텀 커널을 Python DSL로 컴파일하는 프레임워크.
    import triton
    # [한국어] triton.language — @triton.jit 커널 내부에서 GPU 연산을 기술하는 DSL 모듈.
    import triton.language as tl

    # [한국어] 임포트 성공 시 플래그를 True로 설정 — CUDA 환경에서만 True가 됨.
    _TRITON_AVAILABLE = True
except ImportError:
    # [한국어] Triton 없이도 동작하나 store_kv_cache가 PyTorch 폴백으로 실행 → 약간 느림.
    logger.warning("Triton not available. KV cache operations may be slower.")

# [한국어] Triton이 설치된 CUDA 환경에서만 커널을 정의한다.
#          모듈 최상위에 정의해 import 시 JIT 컴파일 준비(캐시)가 완료되도록 한다.
if _TRITON_AVAILABLE:

    # [한국어]
    # store_kvcache_kernel - Triton JIT KV 캐시 저장 커널
    #
    # @key_ptr       : Key 텐서의 시작 포인터 (GPU 메모리). 호출자가 key.data_ptr() 형태로 전달.
    # @key_stride    : Key 텐서에서 토큰 1개가 차지하는 원소 수 (= num_heads * head_dim).
    # @value_ptr     : Value 텐서의 시작 포인터 (GPU 메모리).
    # @value_stride  : Value 텐서에서 토큰 1개의 원소 수 (= num_heads * head_dim).
    # @k_cache_ptr   : Key 캐시 텐서의 시작 포인터 — 슬롯 단위로 순서 없이 쓰인다.
    # @v_cache_ptr   : Value 캐시 텐서의 시작 포인터.
    # @slot_mapping_ptr: 각 토큰의 KV 캐시 물리 슬롯 번호 배열 포인터.
    #                    slot = block_id * block_size + intra_block_offset.
    #                    -1이면 프리픽스 캐시 히트이므로 쓰기 생략.
    # @D             : 토큰 1개의 총 원소 수 (constexpr — 컴파일 타임 상수로 루프 언롤에 활용).
    # @return        : 없음 (GPU 메모리 직접 갱신).
    #
    # 이 커널은 Prefill/Decode 양 단계에서 새로 계산된 K/V 텐서를 KV 캐시의 지정 슬롯에
    # 병렬로 기록한다. 각 GPU 스레드 블록(program_id)이 토큰 1개를 담당하며,
    # slot_mapping 값에 따라 캐시의 임의 위치에 비순차적으로 쓴다.
    # 이렇게 하면 scatter 패턴의 인덱스 연산이 GPU에서 병렬화된다.
    #
    # 호출 체인:
    #   StandardAttentionBackend.store_kv_cache() → [store_kvcache_kernel] → GPU 메모리 직접 기록
    @triton.jit
    def store_kvcache_kernel(
        key_ptr,
        key_stride,
        value_ptr,
        value_stride,
        k_cache_ptr,
        v_cache_ptr,
        slot_mapping_ptr,
        D: tl.constexpr,
    ):
        """Triton kernel for storing key-value pairs to cache.

        This kernel efficiently writes K/V tensors to their cache locations
        based on slot mapping, enabling fast KV-cache updates during inference.
        """
        # [한국어] 이 스레드 블록이 처리할 토큰 인덱스 — 그리드 크기 = batch_size (토큰 수).
        idx = tl.program_id(0)
        # [한국어] slot_mapping에서 이 토큰의 물리 슬롯 번호를 로드.
        #          slot = block_id * block_size + intra_block_offset 형태의 1D 인덱스.
        slot = tl.load(slot_mapping_ptr + idx)
        # [한국어] slot == -1이면 이 토큰은 프리픽스 캐시 히트 — 이미 캐시에 있으므로 기록 생략.
        if slot == -1:
            return
        # [한국어] Key 텐서에서 이 토큰(idx)의 원소 오프셋 범위를 계산.
        #          idx * key_stride: 토큰 시작 위치, tl.arange(0, D): 토큰 내 원소 인덱스.
        key_offsets = idx * key_stride + tl.arange(0, D)
        # [한국어] Value 텐서에서 이 토큰의 원소 오프셋 범위 (구조 동일).
        value_offsets = idx * value_stride + tl.arange(0, D)
        # [한국어] GPU 메모리에서 이 토큰의 Key 벡터 전체를 레지스터로 로드.
        key = tl.load(key_ptr + key_offsets)
        # [한국어] GPU 메모리에서 이 토큰의 Value 벡터 전체를 레지스터로 로드.
        value = tl.load(value_ptr + value_offsets)
        # [한국어] KV 캐시에서 이 슬롯이 차지하는 원소 오프셋 범위 계산.
        #          slot * D: 슬롯 시작 위치 (슬롯마다 D개 원소 연속 배치).
        cache_offsets = slot * D + tl.arange(0, D)
        # [한국어] Key 벡터를 KV 캐시의 해당 슬롯 위치에 원자적으로 기록.
        tl.store(k_cache_ptr + cache_offsets, key)
        # [한국어] Value 벡터를 KV 캐시의 해당 슬롯 위치에 원자적으로 기록.
        tl.store(v_cache_ptr + cache_offsets, value)


# [한국어]
# AttentionBackend - 어텐션 백엔드 추상 기반 클래스
#
# 모든 구체 백엔드(Standard, Flash, NPU)가 반드시 구현해야 하는 두 메서드를 정의한다.
# attention.py의 Attention 레이어는 이 인터페이스만을 통해 어텐션 연산을 수행하므로,
# 디바이스 종류와 무관하게 동일한 코드로 동작한다.
class AttentionBackend(ABC):
    """Abstract base class for attention implementations."""

    # [한국어]
    # forward - 어텐션 순전파 추상 메서드
    #
    # @query         : Query 텐서. shape=(batch, num_heads, seq_len, head_dim) 또는
    #                  (num_tokens, num_heads, head_dim) — Prefill 패킹 입력.
    #                  호출자: Attention.forward()가 Q 프로젝션 결과를 전달.
    # @key           : Key 텐서. shape=(batch, num_kv_heads, seq_len, head_dim) 또는
    #                  (num_tokens, num_kv_heads, head_dim).
    # @value         : Value 텐서. shape는 key와 동일.
    # @attention_mask: 어텐션 마스크 텐서 (선택). None이면 is_causal 플래그로 대체.
    # @is_causal     : True이면 인과적(causal) 마스킹 적용 — 미래 토큰을 볼 수 없게 함.
    # @return        : 어텐션 출력 텐서 — query와 동일한 shape.
    #
    # 구현체별로 SDPA, FlashAttention, NPU FA 중 하나를 사용해 어텐션을 계산한다.
    # GQA(Grouped-Query Attention)/MQA(Multi-Query Attention) 처리도 각 구현에서 담당.
    #
    # 호출 체인:
    #   Attention.forward() → [forward()] → (각 백엔드 커널)
    @abstractmethod
    def forward(
        self,
        query: Tensor,
        key: Tensor,
        value: Tensor,
        attention_mask: Tensor | None = None,
        is_causal: bool = True,
    ) -> Tensor:
        """Forward pass for attention computation.

        Args:
            query: Query tensor of shape (batch_size, num_heads, seq_len, head_dim)
                   or (num_tokens, num_heads, head_dim) for flattened inputs.
            key: Key tensor of shape (batch_size, num_kv_heads, seq_len, head_dim)
                 or (num_tokens, num_kv_heads, head_dim) for flattened inputs.
            value: Value tensor of shape (batch_size, num_kv_heads, seq_len, head_dim)
                   or (num_tokens, num_kv_heads, head_dim) for flattened inputs.
            attention_mask: Optional attention mask
            is_causal: Whether to apply causal masking

        Returns:
            Attention output tensor
        """
        pass

    # [한국어]
    # store_kv_cache - KV 캐시 저장 추상 메서드
    #
    # @key          : 현재 스텝에서 계산한 Key 텐서. shape=(batch, num_kv_heads, head_dim).
    #                 Decode 단계에서는 토큰 1개, Prefill에서는 전체 시퀀스 길이.
    # @value        : 현재 스텝에서 계산한 Value 텐서. shape는 key와 동일.
    # @k_cache      : Key 캐시 풀 텐서. shape=(num_blocks, block_size, num_kv_heads, head_dim).
    #                 PagedAttention의 물리 블록 풀 전체를 담는다.
    # @v_cache      : Value 캐시 풀 텐서. shape는 k_cache와 동일.
    # @slot_mapping : 각 토큰이 기록될 KV 캐시의 물리 슬롯 번호. shape=(batch_size,).
    #                 slot = block_id * block_size + intra_block_offset.
    #                 -1이면 프리픽스 캐시 히트로 이미 저장된 슬롯 (쓰기 건너뜀).
    # @return       : None (k_cache, v_cache를 in-place로 갱신).
    #
    # 호출 체인:
    #   Attention.forward() → [store_kv_cache()] → k_cache/v_cache 갱신
    @abstractmethod
    def store_kv_cache(
        self,
        key: Tensor,
        value: Tensor,
        k_cache: Tensor,
        v_cache: Tensor,
        slot_mapping: Tensor,
    ) -> None:
        """Store key-value pairs to cache.

        Args:
            key: Key tensor
            value: Value tensor
            k_cache: Key cache tensor
            v_cache: Value cache tensor
            slot_mapping: Slot mapping tensor
        """
        pass


# [한국어]
# StandardAttentionBackend - PyTorch SDPA 기반 범용 어텐션 백엔드
#
# CUDA/NPU/CPU 모든 디바이스에서 동작하는 폴백(fallback) 구현체.
# flash-attn이나 NPU FA를 사용할 수 없을 때 이 클래스가 활성화된다.
# PyTorch 2.0+의 F.scaled_dot_product_attention (SDPA)을 사용하므로,
# CUDA에서는 cuDNN Flash Attention, CPU에서는 math 구현으로 자동 디스패치된다.
class StandardAttentionBackend(AttentionBackend):
    """Standard PyTorch attention implementation.

    This is the fallback implementation that works on all devices
    but may be slower than specialized backends.
    """

    # [한국어]
    # forward - PyTorch SDPA 기반 어텐션 순전파
    #
    # @query         : Query 텐서. 3D (num_tokens, num_heads, head_dim) 또는
    #                  4D (batch, num_heads, seq_len, head_dim).
    #                  Prefill 패킹 입력(3D)과 일반 배치 입력(4D) 모두 처리.
    # @key           : Key 텐서. num_kv_heads는 num_heads와 같거나 약수 (GQA/MQA).
    # @value         : Value 텐서. shape는 key와 동일.
    # @attention_mask: 커스텀 어텐션 마스크 (선택). 제공 시 is_causal=False로 강제.
    # @is_causal     : True이면 상삼각 마스킹 — Prefill의 인과적 어텐션에 사용.
    # @return        : 어텐션 출력 텐서 — 입력 query와 동일한 shape.
    #
    # 3D 입력(패킹 Prefill)은 내부에서 4D로 reshape한 뒤 SDPA에 전달하고,
    # 출력을 다시 3D로 복원하여 반환한다. GQA/MQA는 repeat_interleave로 처리.
    # 에러 없음 — SDPA 자체 에러는 상위 호출자(Attention.forward)로 전파.
    #
    # 호출 체인:
    #   Attention.forward() / FlashAttentionBackend.forward(폴백)
    #   / NPUAttentionBackend.forward(폴백) → [forward()] → F.scaled_dot_product_attention
    def forward(
        self,
        query: Tensor,
        key: Tensor,
        value: Tensor,
        attention_mask: Tensor | None = None,
        is_causal: bool = True,
    ) -> Tensor:
        """Standard attention computation using PyTorch operations.

        Handles both 4D (batch, heads, seq, dim) and 3D (tokens, heads, dim) inputs.
        For 3D inputs, assumes flattened batch (effectively batch_size=1).
        """
        # Handle 3D inputs (num_tokens, num_heads, head_dim) from flattened batches
        # [한국어] 입력이 3D인지 확인 — Prefill 패킹 배치는 (total_tokens, num_heads, head_dim)으로 들어옴.
        is_3d = query.dim() == 3
        if is_3d:
            # [한국어] 3D 텐서에서 토큰 수, 헤드 수, 헤드 차원을 언패킹.
            num_tokens, num_heads, head_dim = query.shape
            # [한국어] 패킹 배치를 단일 배치(batch_size=1)로 취급 — SDPA는 4D 입력 필요.
            batch_size = 1
            # [한국어] 시퀀스 길이 = 토큰 수 (패킹 배치에서는 전체 토큰이 하나의 시퀀스).
            seq_len = num_tokens
            # Reshape to (batch, num_heads, seq_len, head_dim)
            # [한국어] query를 4D로 reshape: (1, num_heads, total_tokens, head_dim).
            #          SDPA는 (batch, heads, seq, dim) 형태를 요구한다.
            query = query.view(batch_size, num_heads, seq_len, head_dim)
            # [한국어] key를 4D로 reshape. key.shape[1]은 num_kv_heads (GQA에서 num_heads와 다를 수 있음).
            key = key.view(batch_size, key.shape[1], seq_len, head_dim)
            # [한국어] value도 동일하게 4D reshape.
            value = value.view(batch_size, value.shape[1], seq_len, head_dim)
        else:
            # [한국어] 4D 입력: (batch_size, num_heads, seq_len, head_dim) 형태 그대로 사용.
            batch_size, num_heads, seq_len, head_dim = query.shape

        # [한국어] key의 shape에서 num_kv_heads와 kv_seq_len을 추출.
        #          GQA: num_kv_heads < num_heads, MQA: num_kv_heads == 1.
        _, num_kv_heads, kv_seq_len, _ = key.shape

        # Handle GQA/MQA by repeating key/value heads
        # Note: SDPA supports broadcasting, so explicit repeat might be unnecessary for some versions.
        # But for safety on NPU, we keep it or rely on broadcasting if verified.
        # Let's try explicit repeat first to ensure correctness, then optimize if needed.
        # [한국어] GQA(Grouped-Query Attention)/MQA(Multi-Query Attention) 처리:
        #          KV 헤드 수가 Q 헤드 수보다 적으면 KV를 반복 확장한다.
        #          예: num_heads=32, num_kv_heads=8 → repeat_factor=4로 각 KV 헤드를 4회 반복.
        if num_kv_heads != num_heads:
            # [한국어] KV 헤드 반복 배수 계산 — num_heads는 num_kv_heads의 정수 배여야 함.
            repeat_factor = num_heads // num_kv_heads
            # [한국어] key 헤드 차원(dim=1)을 repeat_factor배로 반복 확장.
            #          (batch, num_kv_heads, seq, dim) → (batch, num_heads, seq, dim).
            key = key.repeat_interleave(repeat_factor, dim=1)
            # [한국어] value도 동일하게 헤드 차원 확장.
            value = value.repeat_interleave(repeat_factor, dim=1)

        # Use PyTorch 2.0+ scaled_dot_product_attention (SDPA)
        # This is optimized for NPU (and CUDA/CPU) and avoids manual mask creation
        # [한국어] 커스텀 어텐션 마스크가 제공된 경우: 마스크를 직접 사용하고 is_causal=False로 설정.
        #          is_causal=True와 attn_mask를 동시에 쓰면 SDPA 내부에서 충돌(assertion error)이 발생.
        if attention_mask is not None:
            # If custom mask provided, use it (is_causal=False to avoid conflict)
            # [한국어] 커스텀 마스크로 어텐션 계산 — is_causal=False로 내부 인과 마스크 생성 비활성화.
            output = F.scaled_dot_product_attention(
                query, key, value, attn_mask=attention_mask, is_causal=False
            )
        else:
            # Use is_causal flag
            # [한국어] 마스크 없이 is_causal 플래그만으로 어텐션 계산.
            #          is_causal=True이면 SDPA가 내부적으로 상삼각 마스크를 생성해 적용.
            output = F.scaled_dot_product_attention(
                query, key, value, is_causal=is_causal
            )

        # If output is not contiguous, make it contiguous? SDPA returns contiguous?
        # Standard implementation returned matmul result which is contiguous.

        # [한국어] 입력이 3D였다면 출력을 다시 3D로 복원 — (1, num_heads, total_tokens, head_dim) → (total_tokens, num_heads, head_dim).
        if is_3d:
            output = output.view(num_tokens, num_heads, head_dim)

        # [한국어] 어텐션 출력 반환 — 상위 Attention 레이어에서 출력 프로젝션에 사용.
        return output

    # [한국어]
    # store_kv_cache - Triton 커널 또는 PyTorch 벡터화 연산으로 KV 캐시 저장
    #
    # @key          : 현재 스텝 Key 텐서. shape=(batch_size, num_heads, head_dim).
    #                 Prefill에서는 batch_size = total_tokens, Decode에서는 = num_seqs.
    # @value        : 현재 스텝 Value 텐서. shape는 key와 동일.
    # @k_cache      : Key 캐시 풀. shape=(num_blocks * block_size, hidden_size) 뷰로 접근.
    # @v_cache      : Value 캐시 풀. shape는 k_cache와 동일.
    # @slot_mapping : 물리 슬롯 번호 배열. shape=(batch_size,).
    #                 slot = block_id * block_size + intra_block_offset.
    #                 값이 -1이면 해당 토큰은 프리픽스 캐시 히트 → 쓰기 건너뜀.
    # @return       : None (k_cache, v_cache in-place 갱신).
    #
    # CUDA + Triton 환경에서는 store_kvcache_kernel을 직접 호출해 GPU에서 병렬로 저장.
    # 그 외 환경(NPU, CPU)에서는 PyTorch 인덱스 연산으로 scatter-update 수행.
    # slot_mapping 크기가 batch_size와 다르면 ValueError 발생.
    #
    # 호출 체인:
    #   Attention.forward() → [store_kv_cache()] → store_kvcache_kernel (CUDA) 또는 인덱스 산술 (폴백)
    def store_kv_cache(
        self,
        key: Tensor,
        value: Tensor,
        k_cache: Tensor,
        v_cache: Tensor,
        slot_mapping: Tensor,
    ) -> None:
        """Store KV cache using Triton or vectorized PyTorch operations."""
        # [한국어] key.shape = (batch_size, num_heads, head_dim) 언패킹.
        batch_size, num_heads, head_dim = key.shape
        # [한국어] 토큰 1개가 캐시에서 차지하는 총 원소 수 = num_heads * head_dim.
        #          KV 캐시를 [total_tokens, hidden_size] 2D 뷰로 접근할 때 stride 역할.
        hidden_size = num_heads * head_dim

        # Validate inputs
        # [한국어] slot_mapping의 원소 수는 batch_size(= 토큰 수)와 일치해야 함.
        #          불일치 시 KV 캐시가 잘못된 슬롯에 저장될 수 있어 즉시 에러 발생.
        if slot_mapping.numel() != batch_size:
            raise ValueError(
                f"slot_mapping size {slot_mapping.numel()} != batch_size {batch_size}"
            )

        # [한국어] CUDA 환경에서 Triton이 사용 가능하면 GPU 병렬 커널로 저장 — 최적 성능.
        if _TRITON_AVAILABLE and key.is_cuda:
            # Use Triton kernel for optimal performance on CUDA
            # [한국어] Triton 커널은 마지막 차원이 연속(stride=1)이어야 정상 작동.
            assert key.stride(-1) == 1 and value.stride(-1) == 1
            # [한국어] 헤드 간 stride가 head_dim이어야 연속된 원소 접근이 가능.
            assert key.stride(1) == head_dim and value.stride(1) == head_dim
            # Note: k_cache/v_cache strides depend on layout, assuming contiguous or compatible
            # This is a simplification; in practice, strides need careful checking.
            # Assuming [blocks, block_size, heads, head_dim] or similar flattened view.
            # The original kernel assumed flattened [total_tokens, hidden_size] view-like access via offsets.

            # The kernel expects flat pointers and calculates offsets manually.
            # We need to pass the number of elements per token (hidden_size)
            # [한국어] 그리드 크기 = (batch_size,) — 각 GPU 스레드 블록이 토큰 1개 처리.
            #          key.stride(0) = 토큰 간 stride (= num_heads * head_dim = hidden_size).
            #          D=hidden_size는 constexpr이므로 컴파일 타임에 루프 언롤 최적화.
            store_kvcache_kernel[(batch_size,)](
                key,
                key.stride(0),    # [한국어] 토큰당 stride — 커널 내 idx * key_stride 계산에 사용.
                value,
                value.stride(0),  # [한국어] 토큰당 stride.
                k_cache,
                v_cache,
                slot_mapping,
                D=hidden_size,    # [한국어] constexpr — 커널 컴파일 시 상수로 삽입.
            )
            # [한국어] Triton 커널 호출 후 즉시 반환 — 아래 PyTorch 폴백 코드 실행 안 함.
            return

        # Vectorized store implementation (PyTorch fallback)
        # Filter out invalid slots (negative values)
        # [한국어] slot_mapping >= 0인 토큰만 유효 — -1은 프리픽스 캐시 히트로 쓰기 불필요.
        valid_mask = slot_mapping >= 0
        # [한국어] 유효한 슬롯이 하나도 없으면 (모두 프리픽스 캐시 히트) 즉시 반환.
        if not valid_mask.any():
            return

        # [한국어] 유효한 슬롯 번호만 추출 — 이후 캐시 인덱싱에 사용.
        valid_slots = slot_mapping[valid_mask]
        # NPU optimization: use int32 indices for better compatibility
        # [한국어] NPU 디바이스는 int64 인덱스보다 int32가 더 호환성이 높음 — 변환.
        if k_cache.device.type == "npu":
            valid_slots = valid_slots.to(torch.int32)

        # Reshape key/value to [num_valid, hidden_size]
        # key is [batch, num_heads, head_dim]
        # [한국어] valid_mask로 유효한 토큰만 선택하고 2D [num_valid, hidden_size]로 reshape.
        #          view(-1, hidden_size): 헤드 차원을 하나로 합침 (num_heads * head_dim = hidden_size).
        valid_key = key[valid_mask].view(-1, hidden_size)
        valid_value = value[valid_mask].view(-1, hidden_size)

        # Ensure valid_key/valid_value match cache dtype
        # [한국어] KV 텐서와 캐시의 dtype이 다르면 타입 변환 — 예: fp32 → fp16/bf16.
        #          캐시는 보통 fp16/bf16로 저장해 메모리를 절약한다.
        if valid_key.dtype != k_cache.dtype:
            valid_key = valid_key.to(k_cache.dtype)
        if valid_value.dtype != v_cache.dtype:
            valid_value = valid_value.to(v_cache.dtype)

        # Reshape cache to [total_tokens, hidden_size] for direct indexing
        # This assumes cache is contiguous in memory compatible with this view
        # [한국어] KV 캐시를 2D [total_slots, hidden_size]로 뷰 변환.
        #          PagedAttention의 블록 구조(num_blocks, block_size, ...)를 평탄화해
        #          슬롯 번호 하나로 직접 행 인덱싱이 가능해진다.
        k_cache_reshaped = k_cache.view(-1, hidden_size)
        v_cache_reshaped = v_cache.view(-1, hidden_size)

        # Scatter update
        # [한국어] valid_slots를 인덱스로 사용해 캐시에 scatter-update.
        #          k_cache_reshaped[i] = valid_key[j] where valid_slots[j] == i.
        k_cache_reshaped[valid_slots] = valid_key
        v_cache_reshaped[valid_slots] = valid_value


# [한국어]
# FlashAttentionBackend - CUDA 전용 flash-attn 라이브러리 기반 어텐션 백엔드
#
# NVIDIA GPU에서 최적 성능을 위해 flash-attn 패키지의 flash_attn_func를 사용한다.
# flash-attn은 어텐션 행렬을 타일(tile) 단위로 분할 계산해 HBM 접근을 최소화하고
# SRAM(공유 메모리)을 최대한 활용하므로 표준 어텐션 대비 수~수십 배 빠르다.
# flash-attn이 없으면 StandardAttentionBackend로 자동 폴백.
class FlashAttentionBackend(AttentionBackend):
    """Flash Attention backend for CUDA devices.

    This implementation uses flash-attn for optimal performance on CUDA.
    """

    # [한국어]
    # __init__ - FlashAttentionBackend 초기화
    #
    # flash-attn 라이브러리 가용성을 확인하고 폴백 백엔드를 준비한다.
    # 인스턴스 생성 시점에 임포트를 시도해 런타임에 재시도하지 않아도 되도록 캐시.
    #
    # 호출 체인:
    #   attention.py의 백엔드 선택 로직 → [__init__()] → _check_flash_attn()
    def __init__(self):
        """Initialize Flash Attention backend."""
        # [한국어] flash-attn 가용성 확인 — True이면 self.flash_attn_func도 설정됨.
        self._flash_attn_available = self._check_flash_attn()
        # [한국어] flash-attn 실패 시 폴백으로 사용할 PyTorch SDPA 백엔드.
        self._fallback_backend = StandardAttentionBackend()
        # [한국어] flash-attn을 사용할 수 없을 때 경고 로그 출력.
        if not self._flash_attn_available:
            logger.warning(
                "Flash Attention not available, falling back to standard attention"
            )

    # [한국어]
    # _check_flash_attn - flash-attn 라이브러리 가용성 확인
    #
    # @return: True이면 flash_attn_func 임포트 성공 및 self.flash_attn_func 설정 완료.
    #          False이면 flash-attn 미설치 또는 ImportError.
    #
    # 임포트에 성공하면 self.flash_attn_func에 함수 레퍼런스를 저장해
    # forward()에서 직접 호출할 수 있게 한다 (매번 임포트 탐색 비용 제거).
    #
    # 호출 체인:
    #   __init__() → [_check_flash_attn()] → (flash_attn 패키지)
    def _check_flash_attn(self) -> bool:
        """Check if Flash Attention is available."""
        try:
            # [한국어] flash_attn 패키지에서 핵심 함수 임포트 시도.
            #          flash_attn_func는 4D BSND 레이아웃 입력을 받는 일반 FA 함수.
            from flash_attn import flash_attn_func

            # [한국어] 임포트 성공 시 인스턴스 변수에 저장 — forward()에서 self.flash_attn_func()로 호출.
            self.flash_attn_func = flash_attn_func
            # [한국어] 가용 플래그 True 반환.
            return True
        except ImportError:
            # [한국어] flash-attn 미설치 시 False 반환 — StandardAttentionBackend로 폴백.
            return False

    # [한국어]
    # forward - Flash Attention 순전파
    #
    # @query         : Query 텐서. shape=(batch, num_heads, seq_len, head_dim) BNHD 레이아웃.
    #                  flash_attn_func는 BSND(batch, seq, heads, dim) 필요 → transpose 필요.
    # @key           : Key 텐서. shape=(batch, num_kv_heads, seq_len, head_dim).
    # @value         : Value 텐서. shape는 key와 동일.
    # @attention_mask: 사용 안 함 (flash-attn은 is_causal로만 처리).
    # @is_causal     : True이면 인과적 마스킹 — flash-attn의 causal 파라미터로 전달.
    # @return        : 어텐션 출력 텐서. shape=(batch, num_heads, seq_len, head_dim).
    #
    # flash-attn 실패(예: 입력 형상 호환성 문제) 시 StandardAttentionBackend로 자동 폴백.
    # softmax_scale=None이면 flash-attn 내부에서 1/sqrt(head_dim)을 기본값으로 사용.
    #
    # 호출 체인:
    #   Attention.forward() → [forward()] → self.flash_attn_func (flash-attn CUDA 커널)
    def forward(
        self,
        query: Tensor,
        key: Tensor,
        value: Tensor,
        attention_mask: Tensor | None = None,
        is_causal: bool = True,
    ) -> Tensor:
        """Forward pass using Flash Attention."""
        # [한국어] flash-attn을 사용할 수 없으면 PyTorch SDPA 폴백으로 위임.
        if not self._flash_attn_available:
            # Fallback to standard attention
            return self._fallback_backend.forward(
                query, key, value, attention_mask, is_causal
            )

        try:
            # Flash Attention expects (batch, seq_len, num_heads, head_dim)
            # Input is (batch, num_heads, seq_len, head_dim)
            # [한국어] flash-attn은 BSND(batch, seq_len, num_heads, head_dim) 레이아웃 요구.
            #          입력은 BNSD(batch, num_heads, seq_len, head_dim)이므로 dim 1↔2 transpose.
            q = query.transpose(1, 2)  # [한국어] BNSD → BSND: (batch, seq_len, num_heads, head_dim).
            k = key.transpose(1, 2)    # [한국어] BNSD → BSND.
            v = value.transpose(1, 2)  # [한국어] BNSD → BSND.

            # [한국어] Flash Attention 실행 — 내부에서 타일 단위 어텐션 계산.
            #          dropout_p=0.0: 추론 시 드롭아웃 비활성.
            #          softmax_scale=None: 기본값 1/sqrt(head_dim) 사용.
            #          causal=is_causal: 인과적 마스킹 여부.
            output = self.flash_attn_func(
                q,
                k,
                v,
                dropout_p=0.0,          # [한국어] 추론 모드 — 드롭아웃 없음.
                softmax_scale=None,      # [한국어] flash-attn 내부에서 1/sqrt(head_dim) 적용.
                causal=is_causal,        # [한국어] True이면 인과적 마스킹.
            )

            # Transpose back to (batch, num_heads, seq_len, head_dim)
            # [한국어] 출력을 다시 BNSD로 transpose하여 반환.
            return output.transpose(1, 2)

        except Exception as e:
            # [한국어] flash-attn 실행 중 예외 발생 시 경고 로그 후 PyTorch SDPA로 폴백.
            logger.warning(
                f"Flash Attention failed with error: {e}, falling back to standard attention"
            )
            # [한국어] 원래 입력(transpose 전)으로 StandardAttentionBackend 호출.
            return self._fallback_backend.forward(
                query, key, value, attention_mask, is_causal
            )

    # [한국어]
    # store_kv_cache - KV 캐시 저장 (StandardAttentionBackend에 위임)
    #
    # @key, @value, @k_cache, @v_cache, @slot_mapping: StandardAttentionBackend와 동일.
    # @return: None.
    #
    # Flash Attention 백엔드는 KV 캐시 저장 로직을 별도로 구현하지 않고
    # StandardAttentionBackend에 그대로 위임한다.
    # CUDA 환경이므로 Triton 커널 경로가 활성화된다.
    #
    # 호출 체인:
    #   Attention.forward() → [store_kv_cache()] → StandardAttentionBackend.store_kv_cache()
    def store_kv_cache(
        self,
        key: Tensor,
        value: Tensor,
        k_cache: Tensor,
        v_cache: Tensor,
        slot_mapping: Tensor,
    ) -> None:
        """Store KV cache (delegates to standard implementation)."""
        # [한국어] KV 캐시 저장은 StandardAttentionBackend에 위임 — Triton 커널 경로 활성화.
        return self._fallback_backend.store_kv_cache(
            key, value, k_cache, v_cache, slot_mapping
        )


# [한국어]
# NPUAttentionBackend - 화웨이 Ascend NPU 전용 최적화 어텐션 백엔드
#
# 화웨이 Ascend NPU(달빈, 昇腾) 하드웨어에서 최적 성능을 위해
# npu_flash_attn_func(Prefill용)와 npu_fused_infer_attention_score(Prefill/Decode 통합)를 사용한다.
# NPU 커널은 BNSD(Batch, Num_heads, Seq_len, Dim_head) 레이아웃을 요구하므로,
# 이 클래스는 BSND ↔ BNSD 레이아웃 변환을 투명하게 처리한다.
# 내부 버퍼와 마스크 캐시로 Decode 단계의 매 스텝 메모리 할당 오버헤드를 최소화한다.
class NPUAttentionBackend(AttentionBackend):
    """NPU-optimized attention backend.

    This implementation uses NPU-specific optimizations for Ascend hardware,
    specifically leveraging Flash Attention (npu_flash_attn_func) when available.
    It handles necessary layout transformations (BNSD <-> BSND) transparently.
    """

    # [한국어]
    # __init__ - NPUAttentionBackend 초기화
    #
    # NPU 가용성 확인, 폴백 백엔드 준비, 통합 추론 커널 바인딩,
    # Decode 단계 최적화를 위한 내부 버퍼/캐시 딕셔너리 초기화를 수행한다.
    # 각 멤버 변수는 Decode 루프에서 재할당 없이 재사용된다.
    #
    # 호출 체인:
    #   attention.py 백엔드 선택 로직 → [__init__()] → _check_npu_availability()
    def __init__(self):
        """Initialize NPU attention backend."""
        # [한국어] NPU 디바이스 가용성 플래그.
        # 설정자: _check_npu_availability()가 초기화 시 한 번 설정.
        # 읽는 자: forward(), store_kv_cache(), unified_inference()의 분기 조건.
        # 값 범위: True(NPU 사용 가능) / False(CPU/CUDA 폴백).
        # 동기화: 초기화 후 불변 — 별도 락 불필요.
        self._npu_available = self._check_npu_availability()

        # [한국어] NPU 미사용 환경에서의 폴백 백엔드 — PyTorch SDPA 구현.
        # 설정자: __init__에서 항상 생성.
        # 읽는 자: forward()와 store_kv_cache()의 폴백 경로.
        # 값 범위: StandardAttentionBackend 인스턴스 (불변).
        # 동기화: 불변 참조 — 별도 동기화 불필요.
        self._fallback_backend = StandardAttentionBackend()

        # [한국어] NPU 통합 추론 커널 참조 — npu_fused_infer_attention_score.
        # 설정자: 모듈 최상위에서 torch_npu 임포트 시도로 설정된 전역 변수를 바인딩.
        # 읽는 자: unified_inference()에서 직접 호출.
        # 값 범위: callable 또는 None(NPU 없거나 구버전 torch_npu).
        # 동기화: 초기화 후 불변.
        self.npu_fused_infer_attention_score = npu_fused_infer_attention_score

        # [한국어] Decode 단계 KV gather 결과를 담는 재사용 버퍼 (Key).
        # 설정자: prepare_npu_cache()에서 buf_shape 변경 시 새로 할당.
        # 읽는 자: prepare_npu_cache()에서 zero_()로 초기화 후 gather 결과 저장.
        # 값 범위: None(초기) 또는 shape=(batch, max_seqlen, num_kv_heads, head_dim) 텐서.
        # 동기화: 단일 추론 스레드에서만 접근 — 별도 락 불필요.
        self._k_buffer: torch.Tensor | None = None

        # [한국어] Decode 단계 KV gather 결과를 담는 재사용 버퍼 (Value).
        # 설정자/읽는 자/동기화: _k_buffer와 동일 패턴.
        # 값 범위: None(초기) 또는 shape=(batch, max_seqlen, num_kv_heads, head_dim) 텐서.
        self._v_buffer: torch.Tensor | None = None

        # [한국어] 현재 버퍼가 할당된 shape — shape 변경 여부 감지에 사용.
        # 설정자: prepare_npu_cache()에서 버퍼 재할당 시 갱신.
        # 읽는 자: prepare_npu_cache()에서 buf_shape != _buffer_shape 비교.
        # 값 범위: None(초기) 또는 (batch, max_seqlen, num_kv_heads, head_dim) 튜플.
        # 동기화: 단일 스레드 접근 — 별도 락 불필요.
        self._buffer_shape: tuple[int, ...] | None = None

        # [한국어] Prefill 인과적 어텐션 마스크 캐시 — 시퀀스 길이별로 마스크를 저장.
        # 설정자: unified_inference()에서 q_len에 해당하는 마스크가 없을 때 생성해 저장.
        # 읽는 자: unified_inference()에서 q_len 키로 조회해 재사용.
        # 값 범위: {q_len(int): 상삼각 bool 마스크 텐서 shape=(q_len, q_len)}.
        # 동기화: 단일 추론 스레드 — 별도 락 불필요.
        self._attn_mask_cache: dict[int, torch.Tensor] = {}

        # [한국어] 위치 그리드(position grid) 캐시 — (max_seqlen, device) 쌍으로 저장.
        # Decode 단계에서 블록 인덱스와 오프셋 계산용 arange 텐서를 재사용.
        # 설정자: prepare_npu_cache()에서 cache_key에 해당하는 항목이 없을 때 생성.
        # 읽는 자: prepare_npu_cache()에서 cache_key로 조회해 재사용.
        # 값 범위: {(max_seqlen, device): shape=(1, max_seqlen) int64 텐서}.
        # 동기화: 단일 추론 스레드 — 별도 락 불필요.
        self._seq_pos_cache: dict[tuple[int, torch.device], torch.Tensor] = {}

        # [한국어] NPU 미사용 환경에서 경고 로그 출력.
        if not self._npu_available:
            logger.warning("NPU not available, falling back to standard attention")

    # [한국어]
    # _check_npu_availability - NPU 디바이스 가용성 확인
    #
    # @return: True이면 Ascend NPU가 사용 가능한 환경. False이면 CPU/CUDA 환경.
    #
    # 먼저 minivllm 자체 디바이스 유틸리티를 시도하고, 없으면 transformers 라이브러리의
    # 동일 함수를 시도한다. 둘 다 없으면 False 반환.
    # 초기화 시 한 번만 호출되고 결과가 캐시되므로 실행 중 반복 호출 없음.
    #
    # 호출 체인:
    #   __init__() → [_check_npu_availability()] → is_torch_npu_available()
    def _check_npu_availability(self) -> bool:
        """Check if NPU is available."""
        try:
            # [한국어] 프로젝트 자체 NPU 감지 유틸리티 — 우선 시도.
            from minivllm.utils.device import is_torch_npu_available

            # [한국어] NPU 가용성 반환 (True/False).
            return is_torch_npu_available()
        except ImportError:
            try:
                # [한국어] 프로젝트 유틸리티가 없으면 HuggingFace transformers 버전 시도.
                from transformers.utils import is_torch_npu_available

                # [한국어] transformers 버전 NPU 감지 반환.
                return is_torch_npu_available()
            except ImportError:
                # [한국어] 두 방법 모두 실패하면 NPU 없음으로 판단.
                return False

    # [한국어]
    # forward - NPU 최적화 어텐션 순전파
    #
    # @query         : Query 텐서. 4D (batch, num_heads, seq_len, head_dim) 또는
    #                  3D (num_tokens, num_heads, head_dim) — 패킹 Prefill.
    # @key           : Key 텐서.
    # @value         : Value 텐서.
    # @attention_mask: 사용 안 함 (NPU FA는 is_causal만 지원).
    # @is_causal     : True이면 인과적 마스킹.
    # @return        : 어텐션 출력 텐서.
    #
    # 3D 패킹 Prefill 입력은 npu_flash_attn_func가 지원하지 않아 SDPA로 폴백.
    # 4D 입력에서는 fp32/bf16을 fp16으로 변환 후 npu_flash_attn_func 호출.
    # 출력은 원래 dtype으로 복원 후 BNSD → BNSD로 반환(transpose 포함).
    # FA 실패 시 StandardAttentionBackend로 폴백 (원래 dtype 유지).
    #
    # 호출 체인:
    #   Attention.forward() → [forward()] → npu_flash_attn_func (NPU FA 커널)
    def forward(
        self,
        query: Tensor,
        key: Tensor,
        value: Tensor,
        attention_mask: Tensor | None = None,
        is_causal: bool = True,
    ) -> Tensor:
        """Forward pass using NPU optimizations.

        For 3D packed prefill inputs, falls back to standard attention since
        npu_fusion_attention requires 4D BSND layout and does not support
        variable-length sequences.
        """
        # [한국어] NPU 미사용 환경에서는 PyTorch SDPA 폴백으로 즉시 위임.
        if not self._npu_available:
            return self._fallback_backend.forward(
                query, key, value, attention_mask, is_causal
            )

        # 3D packed prefill is not supported by NPU FA — use SDPA fallback
        # [한국어] 3D 패킹 Prefill 입력(num_tokens, num_heads, head_dim)은 NPU FA 미지원.
        #          npu_flash_attn_func은 4D BSND 레이아웃 필수이므로 SDPA 폴백 사용.
        if query.dim() == 3:
            return self._fallback_backend.forward(
                query, key, value, attention_mask, is_causal
            )

        try:
            # [한국어] 입력 dtype 저장 — NPU FA 실행 후 원래 dtype으로 복원하기 위해.
            q_dtype = query.dtype
            # [한국어] dtype 변환 여부 플래그 — None이면 변환 없음.
            target_dtype = None
            # [한국어] 폴백 시 원래 텐서를 사용하기 위해 변환 전 레퍼런스 저장.
            _query_orig, _key_orig, _value_orig = query, key, value
            # [한국어] NPU FA는 fp16/bf16만 지원 — 그 외 dtype이면 fp16으로 변환.
            if q_dtype not in (torch.float16, torch.bfloat16):
                target_dtype = torch.float16  # [한국어] 변환 목표 dtype.
                query = query.to(target_dtype)  # [한국어] query fp16 변환.
                key = key.to(target_dtype)       # [한국어] key fp16 변환.
                value = value.to(target_dtype)   # [한국어] value fp16 변환.

            # [한국어] BNSD(batch, num_heads, seq_len, dim) → BSND(batch, seq_len, num_heads, dim) transpose.
            #          npu_flash_attn_func은 input_layout="BSND"를 지정하므로 BSND 형태로 전달.
            q = query.transpose(1, 2)  # [한국어] (batch, num_heads, seq, dim) → (batch, seq, num_heads, dim).
            k = key.transpose(1, 2)    # [한국어] Key도 동일하게 BSND로 변환.
            v = value.transpose(1, 2)  # [한국어] Value도 동일하게 BSND로 변환.
            # [한국어] NPU Flash Attention 실행.
            #          input_layout="BSND" 명시 — 커널이 레이아웃을 인식해 최적 경로 사용.
            output = npu_flash_attn_func(
                q,
                k,
                v,
                dropout_p=0.0,          # [한국어] 추론 — 드롭아웃 없음.
                softmax_scale=None,      # [한국어] 기본값 1/sqrt(head_dim) 사용.
                causal=is_causal,        # [한국어] 인과적 마스킹 여부.
                input_layout="BSND",     # [한국어] 입력 레이아웃 명시 (batch, seq, num_heads, dim).
            )

            # [한국어] dtype을 변환했다면 원래 dtype으로 복원.
            if target_dtype is not None:
                output = output.to(q_dtype)
            # [한국어] 출력을 BSND → BNSD로 transpose하여 반환.
            return output.transpose(1, 2)

        except Exception as e:
            # [한국어] NPU FA 실행 실패 시 경고 로그 후 원래 dtype 텐서로 SDPA 폴백.
            logger.warning("NPU FA failed, falling back to standard attention: %s", e)
            # [한국어] dtype 변환 전 원래 텐서(_query_orig 등)를 폴백에 전달.
            return self._fallback_backend.forward(
                _query_orig, _key_orig, _value_orig, attention_mask, is_causal
            )

    # [한국어]
    # unified_inference - NPU Prefill/Decode 통합 추론 인터페이스
    #
    # @query        : Query 텐서.
    #                 Prefill: (total_tokens, num_heads, head_dim) 또는 (batch, num_heads, seq, dim).
    #                 Decode: (batch, num_heads, head_dim) — 토큰 1개.
    # @key_cache    : Key 캐시 텐서 (Prefill: 현재 K, Decode: PagedAttention 블록 풀).
    # @value_cache  : Value 캐시 텐서 (Prefill: 현재 V, Decode: PagedAttention 블록 풀).
    # @seq_len      : 고정 시퀀스 길이 (context_lens가 None일 때 폴백으로 사용).
    # @num_kv_heads : KV 헤드 수 — GQA에서 Q 헤드 수보다 작음.
    # @scale        : 어텐션 스케일 = 1/sqrt(head_dim).
    # @context_lens : 각 시퀀스의 실제 길이 텐서 shape=(batch_size,). None이면 seq_len 사용.
    # @is_prefill   : True이면 Prefill 경로, False이면 Decode 경로.
    # @return       : 어텐션 출력 텐서.
    #                 Prefill(패킹): (total_tokens, num_heads, head_dim).
    #                 Decode: (batch, num_heads, head_dim).
    #
    # Prefill에서는 패킹 3D 입력을 BNSD 4D로 패딩/리샘플해 커널에 전달하고,
    # 출력을 다시 패킹 3D로 언패딩해 반환한다.
    # Decode에서는 query에 seq 차원(dim=2)을 추가해 BNSD로 변환 후 커널 호출.
    # OOM 발생 시 _handle_oom()으로 캐시를 비우고 마스크 없이 재시도.
    #
    # 호출 체인:
    #   Attention.forward() → [unified_inference()] → npu_fused_infer_attention_score
    def unified_inference(
        self,
        query: Tensor,
        key_cache: Tensor,
        value_cache: Tensor,
        seq_len: int,
        num_kv_heads: int,
        scale: float,
        context_lens: Tensor | None = None,
        is_prefill: bool = False,
    ) -> Tensor:
        """
        Unified inference interface for NPU.
        Automatically selects between prefill and decode kernels.
        """
        # [한국어] query.shape[0]은 Prefill에서 total_tokens, Decode에서 batch_size.
        batch_size = query.shape[0]

        # Prepare sequence lengths
        # [한국어] context_lens가 있으면 텐서를 파이썬 리스트로 변환.
        #          NPU 커널의 actual_seq_lengths 파라미터는 Python list[int] 필요.
        if context_lens is not None:
            # Ensure context_lens is a list of ints
            # [한국어] Tensor 타입이면 .tolist()로 Python 리스트 변환.
            if isinstance(context_lens, torch.Tensor):
                kv_seq_lens = context_lens.tolist()
            else:
                # [한국어] 이미 리스트/이터러블이면 그대로 리스트로 변환.
                kv_seq_lens = list(context_lens)
        else:
            # Fallback to fixed seq_len if not provided
            # [한국어] context_lens가 없으면 고정 seq_len으로 배치 전체 채움.
            kv_seq_lens = [seq_len] * batch_size

        # [한국어] Prefill 경로: 프롬프트 전체 토큰을 한 번에 처리.
        if is_prefill:
            # In prefill, query length equals context length
            # [한국어] Prefill에서 Q 시퀀스 길이 = KV 시퀀스 길이 (동일 문맥).
            q_seq_lens = kv_seq_lens

            # Handle packed prefill input: (TotalTokens, NumHeads, HeadDim)
            # We need to unflatten/pad to (Batch, NumHeads, MaxSeq, HeadDim) -> BNSD
            # [한국어] context_lens가 있으면 패킹 입력(총 토큰 수 × 헤드)을 배치별로 언패딩.
            if context_lens is not None:
                # [한국어] 배치 내 최대 시퀀스 길이 — BNSD 패딩 버퍼 크기 결정.
                max_seq_len = max(kv_seq_lens)
                # [한국어] Q 헤드 수 — Prefill 패킹 입력에서 shape[1].
                num_heads = query.shape[1]
                # [한국어] 헤드 차원 — Prefill 패킹 입력에서 shape[2].
                head_dim = query.shape[2]

                # Create padded tensors in BNSD layout
                # [한국어] 패딩된 Query 버퍼 생성 — shape=(batch, num_heads, max_seq_len, head_dim).
                #          0으로 초기화 — 실제 토큰 이후의 패딩 부분은 0.
                padded_q = torch.zeros(
                    batch_size,
                    num_heads,
                    max_seq_len,
                    head_dim,
                    dtype=query.dtype,
                    device=query.device,
                )

                # Check if key/value are already in BNSD layout (4D) or need padding (3D)
                # [한국어] key_cache가 4D이면 이미 BNSD 형태 — 그대로 사용.
                if key_cache.dim() == 4:
                    # Already BNSD, assume correct shape
                    # [한국어] 이미 패딩된 4D KV — 추가 처리 없이 참조만.
                    padded_k = key_cache
                    padded_v = value_cache
                else:
                    # Flattened 3D, need padding
                    # [한국어] 3D 패킹 KV — Query와 동일하게 패딩 버퍼 생성.
                    padded_k = torch.zeros(
                        batch_size,
                        num_kv_heads,
                        max_seq_len,
                        head_dim,
                        dtype=key_cache.dtype,
                        device=key_cache.device,
                    )
                    padded_v = torch.zeros(
                        batch_size,
                        num_kv_heads,
                        max_seq_len,
                        head_dim,
                        dtype=value_cache.dtype,
                        device=value_cache.device,
                    )

                # [한국어] 패킹 텐서를 배치별로 잘라 BNSD 버퍼에 채움.
                start = 0  # [한국어] 패킹 텐서에서 현재 시퀀스의 시작 토큰 인덱스.
                for i, s_len in enumerate(kv_seq_lens):
                    # [한국어] 현재 시퀀스의 끝 토큰 인덱스 (exclusive).
                    end = start + s_len
                    # query[start:end] is (s_len, num_heads, head_dim)
                    # permute to (num_heads, s_len, head_dim)
                    # [한국어] i번째 시퀀스의 query를 BNSD 버퍼에 채움.
                    #          query[start:end]: (s_len, num_heads, head_dim)
                    #          .permute(1,0,2): (num_heads, s_len, head_dim) → BNSD의 [i, :, :s_len, :].
                    padded_q[i, :, :s_len, :] = query[start:end].permute(1, 0, 2)

                    # [한국어] 3D KV인 경우에만 패킹 → BNSD 변환 필요.
                    if key_cache.dim() == 3:
                        # [한국어] i번째 시퀀스의 Key를 BNSD 버퍼에 채움.
                        padded_k[i, :, :s_len, :] = key_cache[start:end].permute(
                            1, 0, 2
                        )
                        # [한국어] i번째 시퀀스의 Value를 BNSD 버퍼에 채움.
                        padded_v[i, :, :s_len, :] = value_cache[start:end].permute(
                            1, 0, 2
                        )

                    # [한국어] 다음 시퀀스의 시작 인덱스로 이동.
                    start = end

                # [한국어] 패딩된 BNSD 텐서를 커널 입력으로 교체.
                query = padded_q
                key_cache = padded_k
                value_cache = padded_v
            elif query.dim() == 3:
                # Fallback for single sequence if context_lens missing
                # Input is (s_len, num_heads, head_dim)
                # Output BNSD: (1, num_heads, s_len, head_dim)
                # [한국어] context_lens 없이 3D 단일 시퀀스 입력인 경우의 폴백 처리.
                #          (s_len, num_heads, head_dim) → (num_heads, s_len, head_dim) → (1, num_heads, s_len, head_dim).
                query = query.permute(1, 0, 2).unsqueeze(0)
                # [한국어] key_cache도 동일한 방식으로 BNSD 변환.
                key_cache = key_cache.permute(1, 0, 2).unsqueeze(0)
                # [한국어] value_cache도 동일.
                value_cache = value_cache.permute(1, 0, 2).unsqueeze(0)

        else:
            # In decode, query length is 1
            # [한국어] Decode 경로: 각 시퀀스에서 토큰 1개씩 생성.
            #          Q 시퀀스 길이는 항상 1.
            q_seq_lens = [1] * batch_size

            # Ensure query is BNSD for NPU kernel
            # Input query is (batch, num_heads, head_dim)
            # [한국어] Decode query가 3D이면 seq 차원(dim=2)을 추가해 BNSD 4D로 변환.
            #          (batch, num_heads, head_dim) → (batch, num_heads, 1, head_dim).
            if query.dim() == 3:
                query = query.unsqueeze(2)  # (batch, num_heads, 1, head_dim)

        # Cast to supported dtype for NPU kernel
        # [한국어] NPU 커널은 fp16/bf16만 지원 — fp32 등이면 fp16으로 변환.
        q_dtype = query.dtype  # [한국어] 원래 dtype 저장 (출력 복원용).
        target_dtype = None    # [한국어] 변환 대상 dtype (변환 불필요 시 None).
        if q_dtype not in (torch.float16, torch.bfloat16):
            target_dtype = torch.float16         # [한국어] fp16으로 변환.
            query = query.to(target_dtype)       # [한국어] query fp16 변환.
            key_cache = key_cache.to(target_dtype)    # [한국어] key_cache fp16 변환.
            value_cache = value_cache.to(target_dtype) # [한국어] value_cache fp16 변환.

        # Construct attention mask for prefill (causal) - cached for reuse
        # [한국어] Query 시퀀스 길이 추출 — BNSD shape의 dim=2.
        q_len = query.shape[2]
        atten_mask = None  # [한국어] 기본값 None — Decode(q_len==1)에서는 마스크 불필요.
        # [한국어] Prefill(q_len > 1)에서만 인과적 마스크 필요.
        if q_len > 1:
            # [한국어] 이미 생성된 마스크가 캐시에 있으면 재사용.
            if q_len in self._attn_mask_cache:
                atten_mask = self._attn_mask_cache[q_len]
                # [한국어] 캐시된 마스크가 현재 디바이스에 있지 않으면 이동.
                if atten_mask.device != query.device:
                    atten_mask = atten_mask.to(query.device)
                    # [한국어] 이동한 마스크로 캐시 갱신.
                    self._attn_mask_cache[q_len] = atten_mask
            else:
                # [한국어] 새로운 q_len에 대한 상삼각 인과 마스크 생성.
                #          torch.triu(diagonal=1): 주대각선 위쪽(미래 위치)을 True로 설정.
                #          NPU 커널에서 True 위치를 마스킹(-inf 처리)한다.
                atten_mask = torch.triu(
                    torch.ones(q_len, q_len, device=query.device, dtype=torch.bool),
                    diagonal=1,
                )
                # [한국어] 생성한 마스크를 캐시에 저장 — 같은 길이의 다음 요청에서 재사용.
                self._attn_mask_cache[q_len] = atten_mask
            # [한국어] NPU 커널이 요구하는 BNSD 마스크 shape (1, 1, q_len, q_len)으로 reshape.
            atten_mask = atten_mask.view(1, 1, q_len, q_len)

        try:
            # [한국어] NPU 통합 추론 커널 호출 — Prefill과 Decode 모두 처리.
            #          actual_seq_lengths: Q 시퀀스별 실제 길이 리스트.
            #          actual_seq_lengths_kv: KV 시퀀스별 실제 길이 리스트.
            #          num_heads: Q 헤드 수, num_key_value_heads: KV 헤드 수 (GQA 지원).
            #          input_layout="BNSD": 입력 레이아웃 명시.
            #          sparse_mode: Prefill=0(전체), Decode=SPARSE_MODE(sparse 마스킹).
            #          pre_tokens=65535: 어텐션 창 크기(pre 방향) — 사실상 무제한.
            #          next_tokens=0: 인과적 어텐션 — 미래 토큰 접근 불가.
            #          scale: 어텐션 스케일 = 1/sqrt(head_dim).
            out = self.npu_fused_infer_attention_score(
                query,
                key_cache,
                value_cache,
                atten_mask=atten_mask,
                actual_seq_lengths=q_seq_lens,
                actual_seq_lengths_kv=kv_seq_lens,
                num_heads=query.shape[1],
                num_key_value_heads=num_kv_heads,
                input_layout="BNSD",
                sparse_mode=0 if is_prefill else SPARSE_MODE,
                pre_tokens=65535,   # [한국어] 사실상 무제한 과거 토큰 접근.
                next_tokens=0,      # [한국어] 인과적 — 미래 토큰 접근 차단.
                scale=scale,
            )
        except RuntimeError as e:
            # [한국어] RuntimeError 발생 시 OOM(Out-Of-Memory) 여부 판단.
            if not self._handle_oom(e):
                # [한국어] OOM이 아닌 다른 에러이면 그대로 re-raise.
                raise e
            # [한국어] OOM 처리(캐시 비움) 성공 후 마스크 없이 재시도.
            logger.warning("Retrying NPU inference after OOM handling")
            # [한국어] OOM 재시도 시 atten_mask=None으로 메모리 절약.
            out = self.npu_fused_infer_attention_score(
                query,
                key_cache,
                value_cache,
                atten_mask=None,
                actual_seq_lengths=q_seq_lens,
                actual_seq_lengths_kv=kv_seq_lens,
                num_heads=query.shape[1],
                num_key_value_heads=num_kv_heads,
                input_layout="BNSD",
                sparse_mode=SPARSE_MODE,
                pre_tokens=65535,
                next_tokens=0,
                scale=scale,
            )

        # [한국어] 일부 NPU 커널 버전은 (output, softmax_lse) 튜플을 반환 — 첫 번째 원소만 사용.
        if isinstance(out, tuple):
            out = out[0]

        # [한국어] dtype을 변환했다면 원래 dtype으로 복원.
        if target_dtype is not None:
            out = out.to(q_dtype)

        # [한국어] Prefill 패킹 결과를 다시 패킹 형태로 언패딩.
        #          out shape: (batch, num_heads, max_seq_len, head_dim) → (total_tokens, num_heads, head_dim).
        if is_prefill and context_lens is not None:
            # [한국어] 패킹 결과를 담을 빈 텐서 할당 — total_tokens = sum(kv_seq_lens).
            out_flat = torch.empty(
                sum(kv_seq_lens),  # [한국어] 전체 유효 토큰 수.
                out.shape[1],      # [한국어] num_heads.
                out.shape[3],      # [한국어] head_dim (BNSD에서 dim=3).
                dtype=out.dtype,
                device=out.device,
            )
            # [한국어] 배치별로 유효 토큰 결과를 패킹 텐서에 복사.
            start = 0  # [한국어] 패킹 출력 텐서에서의 시작 인덱스.
            for i, s_len in enumerate(kv_seq_lens):
                end = start + s_len  # [한국어] 끝 인덱스 (exclusive).
                # [한국어] out[i, :, :s_len, :]: i번째 배치의 유효 토큰 BNSD 슬라이스.
                #          .permute(1,0,2): (num_heads, s_len, head_dim) → (s_len, num_heads, head_dim).
                out_flat[start:end] = out[i, :, :s_len, :].permute(1, 0, 2)
                start = end  # [한국어] 다음 시퀀스 시작 위치로 이동.
            # [한국어] 패킹 형태 출력 반환 — attention.py에서 그대로 사용.
            return out_flat

        # [한국어] Decode 출력에서 seq 차원(dim=2, 크기=1)을 제거.
        #          (batch, num_heads, 1, head_dim) → (batch, num_heads, head_dim).
        if out.dim() == 4 and out.shape[2] == 1:
            out = out.squeeze(2)

        # [한국어] 최종 어텐션 출력 반환.
        return out

    # [한국어]
    # _handle_oom - NPU OOM 에러 처리
    #
    # @e      : 발생한 RuntimeError 인스턴스.
    # @return : True이면 OOM으로 판단해 캐시 비우기 시도 완료.
    #           False이면 OOM이 아닌 다른 에러 — 호출자가 re-raise해야 함.
    #
    # "out of memory" 문자열을 에러 메시지에서 대소문자 무관하게 검색해 OOM 여부 판단.
    # OOM이면 torch.npu.empty_cache()로 NPU 캐시를 비워 재시도 여지를 확보.
    # empty_cache()는 캐시만 비울 뿐 실제 할당 해제는 아니므로 재시도도 실패할 수 있음.
    #
    # 호출 체인:
    #   unified_inference() → [_handle_oom()] → torch.npu.empty_cache()
    def _handle_oom(self, e: RuntimeError) -> bool:
        """Handle OOM error by clearing cache or advising fallback.

        Returns:
            True if OOM was handled (e.g., by clearing cache), False otherwise.
        """
        # [한국어] 에러 메시지에 "out of memory"가 포함되어 있으면 OOM으로 판단.
        if "out of memory" in str(e).lower():
            logger.warning("NPU OOM detected. Attempting to clear cache.")
            # [한국어] torch.npu 모듈이 있으면 NPU 캐시 메모리 해제 시도.
            if hasattr(torch, "npu"):
                torch.npu.empty_cache()  # [한국어] NPU 캐시 비움 — 실제 할당 해제와는 다름.
            # [한국어] OOM 처리 완료 신호 반환 — 호출자가 마스크 없이 재시도.
            return True
        # [한국어] OOM이 아닌 에러 — 호출자에서 re-raise해야 함.
        return False

    # [한국어]
    # prepare_npu_cache - NPU 통합 추론을 위한 KV 캐시 최적 포맷 준비
    #
    # @k           : 현재 스텝 Key 텐서 (Prefill: 현재 K, Decode: 사용 안 함).
    # @v           : 현재 스텝 Value 텐서.
    # @k_cache     : KV 캐시 블록 풀 텐서.
    #                shape=(num_blocks, block_size, num_kv_heads, head_dim).
    # @v_cache     : Value 캐시 블록 풀.
    # @context     : InferenceContext 객체. block_tables, context_lens, is_prefill 포함.
    # @num_kv_heads: KV 헤드 수 — GQA에서 Q 헤드 수보다 작음.
    # @head_dim    : 헤드 차원.
    # @return      : (k_npu, v_npu) 튜플.
    #                Decode: BNSD 형태 KV (블록 테이블에서 gather한 결과).
    #                Prefill: (k.contiguous(), v.contiguous()) 그대로.
    #
    # Decode 단계에서 PagedAttention 블록 테이블(page table)을 순회해
    # 각 시퀀스의 KV를 빈 버퍼에 gather하고 BNSD 레이아웃으로 반환한다.
    # 재할당을 피하기 위해 _k_buffer/_v_buffer를 배치 형상이 바뀔 때만 재생성.
    # _seq_pos_cache로 위치 그리드 텐서 재생성 비용 제거.
    #
    # 호출 체인:
    #   Attention.forward() → [prepare_npu_cache()] → unified_inference()
    def prepare_npu_cache(
        self,
        k: Tensor,
        v: Tensor,
        k_cache: Tensor,
        v_cache: Tensor,
        context: Any,
        num_kv_heads: int,
        head_dim: int,
    ) -> tuple[Tensor, Tensor]:
        """Prepare KV cache in optimal format for NPU unified inference.

        Uses cached position grids and pre-allocated buffers to minimize
        per-step memory allocation overhead on NPU.

        Args:
            k: Key tensor (either current input or cached)
            v: Value tensor (either current input or cached)
            k_cache: Key cache tensor
            v_cache: Value cache tensor
            context: Inference context containing cache information
            num_kv_heads: Number of KV heads
            head_dim: Head dimension

        Returns:
            Tuple of (k_cache, v_cache) in NPU-optimized format
        """
        # If we have valid block tables (non-empty, non-warmup), use page attention format
        # [한국어] block_tables 가져오기 — PagedAttention 페이지 테이블. shape=(batch, max_blocks).
        _bt = context.block_tables
        # [한국어] Decode 단계에서 유효한 블록 테이블이 있을 때만 gather 경로 진입.
        #          조건: block_tables가 None이 아님, Prefill이 아님, 비어있지 않음,
        #                열 크기 > 0, 유효한(>= 0) 블록 ID가 하나 이상 존재.
        if (
            _bt is not None
            and not context.is_prefill     # [한국어] Decode 단계 확인.
            and _bt.numel() > 0            # [한국어] 비어있지 않은 블록 테이블.
            and _bt.shape[1] > 0           # [한국어] 열(최대 블록 수) > 0.
            and (_bt >= 0).any()           # [한국어] 유효한 블록 ID(>= 0)가 존재.
        ):
            # Decode phase with block tables: gather from cache
            # [한국어] 배치 크기 결정 — k가 3D 이상이면 dim=0, 아니면 1.
            batch_size = k.size(0) if k.dim() > 2 else 1
            # [한국어] 최대 시퀀스 길이 결정 — gather 버퍼 크기.
            #          context.context_lens가 있으면 시퀀스별 최대 길이, 없으면 k의 seq 차원.
            max_seqlen = (
                context.context_lens.max().item()
                if context.context_lens is not None
                else k.size(-2)
            )

            # Reuse cached buffer tensors to avoid per-step allocation
            # [한국어] 버퍼 shape 결정 — (batch, max_seqlen, num_kv_heads, head_dim) BSND 형태.
            buf_shape = (batch_size, max_seqlen, num_kv_heads, head_dim)
            # [한국어] shape가 바뀐 경우에만 새로 할당 — 매 스텝 할당 비용 제거.
            if self._buffer_shape != buf_shape:
                # [한국어] 새 Key 버퍼 할당 — 이전 버퍼는 참조 해제.
                self._k_buffer = torch.zeros(buf_shape, device=k.device, dtype=k.dtype)
                # [한국어] 새 Value 버퍼 할당.
                self._v_buffer = torch.zeros(buf_shape, device=v.device, dtype=v.dtype)
                # [한국어] 현재 버퍼 shape 기록.
                self._buffer_shape = buf_shape
            # [한국어] 버퍼를 0으로 초기화 (in-place) — 이전 스텝 데이터 제거.
            k_npu = self._k_buffer.zero_()
            v_npu = self._v_buffer.zero_()

            # [한국어] 캐시가 비어있으면 현재 K/V를 연속 메모리로 반환.
            if k_cache.numel() == 0:
                return k.contiguous(), v.contiguous()

            # [한국어] 블록 크기 추출 — k_cache.shape[1] = block_size (토큰/블록).
            block_size = k_cache.size(1)

            # Cache position grid per (max_seqlen, device) to avoid re-creation
            # [한국어] 위치 그리드 캐시 키 = (max_seqlen, 디바이스).
            cache_key = (max_seqlen, k.device)
            # [한국어] 캐시에 이미 있으면 재사용 — arange 텐서 생성 비용 절약.
            if cache_key in self._seq_pos_cache:
                seq_pos = self._seq_pos_cache[cache_key]
            else:
                # [한국어] 새 위치 그리드 생성 — [0, 1, 2, ..., max_seqlen-1] shape=(1, max_seqlen).
                #          unsqueeze(0): 배치 차원 추가로 브로드캐스트 지원.
                seq_pos = torch.arange(
                    max_seqlen, dtype=torch.int64, device=k.device
                ).unsqueeze(0)
                # [한국어] 캐시에 저장 — 다음 스텝에서 재사용.
                self._seq_pos_cache[cache_key] = seq_pos

            # 2. Map to block indices and offsets
            # [한국어] 위치를 블록 인덱스로 변환 — pos // block_size = 해당 위치의 블록 번호.
            block_table_indices = seq_pos // block_size
            # [한국어] 블록 내 오프셋 계산 — pos % block_size = 블록 내 위치.
            block_offsets = seq_pos % block_size

            # 3. Create validity mask [batch_size, max_seqlen]
            # Handle context_lens device mismatch if any
            # [한국어] context_lens: 시퀀스별 실제 길이 shape=(batch_size,).
            context_lens = context.context_lens
            # [한국어] context_lens가 다른 디바이스에 있으면 k와 같은 디바이스로 이동.
            if context_lens.device != k.device:
                context_lens = context_lens.to(k.device)

            # [한국어] 유효 위치 마스크 생성 — seq_pos < context_lens인 위치만 유효.
            #          seq_pos: (1, max_seqlen), context_lens.unsqueeze(1): (batch, 1) → 브로드캐스트.
            valid_mask = seq_pos < context_lens.unsqueeze(1)

            # 4. Gather block IDs
            # block_tables: [batch_size, max_blocks]
            # [한국어] 블록 테이블 참조 — shape=(batch_size, max_blocks_per_seq).
            block_tables = context.block_tables
            # [한국어] block_tables가 다른 디바이스에 있으면 이동.
            if block_tables.device != k.device:
                block_tables = block_tables.to(k.device)

            # [한국어] 블록 테이블의 최대 유효 인덱스 (열 수 - 1).
            max_block_idx = block_tables.size(1) - 1
            # [한국어] 범위 초과 인덱스를 max_block_idx로 clamp — 안전한 gather를 위해.
            #          expand: (1, max_seqlen) → (batch_size, max_seqlen).
            safe_indices = block_table_indices.clamp(max=max_block_idx).expand(
                batch_size, -1
            )
            # [한국어] 범위를 초과하는 인덱스가 있으면 경고 로그 출력.
            if (block_table_indices > max_block_idx).any():
                logger.warning(
                    "Block table index out of range in prepare_npu_cache. "
                    f"Max block index: {max_block_idx}, "
                    f"Max requested: {block_table_indices.max().item()}"
                )

            # Gather block IDs: [batch_size, max_seqlen]
            # [한국어] 각 위치에 대응하는 블록 ID를 블록 테이블에서 gather.
            #          block_tables[i, safe_indices[i, j]] = i번째 시퀀스 j번째 위치의 블록 ID.
            block_ids = torch.gather(block_tables, 1, safe_indices)

            # 5. Filter valid slots
            # valid if within sequence length AND block_id != -1
            # [한국어] 최종 유효 마스크: 시퀀스 길이 이내이고 블록 ID가 유효(-1이 아님).
            mask = valid_mask & (block_ids >= 0)

            # [한국어] 유효한 위치가 없으면 빈 버퍼 반환 (Warmup 단계 등).
            if not mask.any():
                return k_npu, v_npu

            # 6. Gather from k_cache/v_cache
            # k_cache: [num_blocks, block_size, num_kv_heads, head_dim]

            # Get active indices
            # [한국어] 유효한 위치의 블록 ID 추출 — 1D 텐서.
            active_block_ids = block_ids[mask]
            # Expand block_offsets to match batch dimension before masking
            # [한국어] block_offsets를 배치 차원으로 확장 후 유효 위치만 추출.
            active_offsets_expanded = block_offsets.expand(batch_size, -1)
            # [한국어] 유효 위치의 블록 내 오프셋 추출.
            active_offsets = active_offsets_expanded[mask]

            # Gather
            # [한국어] k_cache[block_id, offset] → 해당 토큰의 Key 벡터.
            #          k_cache: (num_blocks, block_size, num_kv_heads, head_dim).
            #          gathered_k shape: (num_valid_tokens, num_kv_heads, head_dim).
            gathered_k = k_cache[active_block_ids, active_offsets]
            # [한국어] Value도 동일하게 gather.
            gathered_v = v_cache[active_block_ids, active_offsets]

            # Scatter to output
            # [한국어] gather한 결과를 출력 버퍼(k_npu)의 유효 위치에 scatter.
            #          k_npu shape: (batch, max_seqlen, num_kv_heads, head_dim).
            k_npu[mask] = gathered_k
            v_npu[mask] = gathered_v

            # Transpose to BNSD format as required by unified_inference
            # [한국어] BSND(batch, seq, kv_heads, dim) → BNSD(batch, kv_heads, seq, dim) transpose.
            #          unified_inference는 BNSD 레이아웃 입력을 요구.
            #          .contiguous(): transpose 후 메모리 연속성 보장 (NPU 커널 요구사항).
            return (
                k_npu.transpose(1, 2).contiguous(),
                v_npu.transpose(1, 2).contiguous(),
            )

        else:
            # Prefill phase or direct access: use tensors as-is
            # [한국어] Prefill 단계 또는 블록 테이블이 없는 경우: 현재 K/V를 그대로 반환.
            #          .contiguous(): NPU 커널이 연속 메모리를 요구하므로 보장.
            return k.contiguous(), v.contiguous()

    # [한국어]
    # store_kv_cache - NPU 최적화 KV 캐시 저장
    #
    # @key          : 현재 스텝 Key 텐서. shape=(batch_size, num_heads, head_dim).
    # @value        : 현재 스텝 Value 텐서. shape는 key와 동일.
    # @k_cache      : Key 캐시 풀. 내부에서 view(-1, hidden_size)로 2D 접근.
    # @v_cache      : Value 캐시 풀. shape는 k_cache와 동일.
    # @slot_mapping : 물리 슬롯 번호. shape=(batch_size,).
    #                 slot = block_id * block_size + intra_block_offset.
    #                 -1은 프리픽스 캐시 히트 — 쓰기 건너뜀.
    # @return       : None (k_cache, v_cache in-place 갱신).
    #
    # NPU에서는 index_copy_를 사용해 bf16 안정성을 보장한다.
    # CUDA/CPU에서는 index_put_을 사용한다.
    # dtype 불일치 시 KV → 캐시 dtype으로 변환, 연속성 미보장 시 .contiguous() 호출.
    # 인덱스는 NPU 성능을 위해 int32로 변환.
    #
    # 호출 체인:
    #   Attention.forward() → [store_kv_cache()] → k_cache.index_copy_ / index_put_
    def store_kv_cache(
        self,
        key: Tensor,
        value: Tensor,
        k_cache: Tensor,
        v_cache: Tensor,
        slot_mapping: Tensor,
    ) -> None:
        """Store KV cache using NPU optimizations.

        Uses vectorized index_copy_ operations optimized for NPU memory layout.
        Minimizes dtype conversions and contiguity checks.
        """
        # [한국어] key.shape = (batch_size, num_heads, head_dim) 언패킹.
        batch_size, num_heads, head_dim = key.shape
        # [한국어] 토큰 1개의 총 원소 수 = num_heads * head_dim.
        hidden_size = num_heads * head_dim

        # Filter out invalid slots (negative values)
        # [한국어] slot_mapping >= 0인 토큰만 유효 — 음수는 프리픽스 캐시 히트.
        valid_mask = slot_mapping >= 0
        # [한국어] 유효 슬롯이 없으면 (전부 프리픽스 캐시 히트) 즉시 반환.
        if not valid_mask.any():
            return

        # [한국어] 유효 슬롯 번호만 추출.
        valid_slots = slot_mapping[valid_mask]

        # Reshape key/value to [num_valid, hidden_size] — fused view + mask
        # [한국어] 유효 토큰만 선택하고 [num_valid, hidden_size] 2D로 reshape.
        #          reshape: 불연속 메모리도 처리 (view보다 유연).
        valid_key = key[valid_mask].reshape(-1, hidden_size)
        valid_value = value[valid_mask].reshape(-1, hidden_size)

        # Reshape cache to [total_tokens, hidden_size] for direct indexing
        # [한국어] KV 캐시를 2D [total_slots, hidden_size]로 뷰 변환.
        #          슬롯 번호를 행 인덱스로 직접 사용할 수 있게 평탄화.
        k_cache_reshaped = k_cache.view(-1, hidden_size)
        v_cache_reshaped = v_cache.view(-1, hidden_size)

        # Ensure matching dtypes (only convert if needed)
        # [한국어] KV와 캐시의 dtype이 다르면 캐시 dtype으로 변환.
        #          불필요한 변환 방지를 위해 dtype 비교 후 조건부 변환.
        if valid_key.dtype != k_cache.dtype:
            valid_key = valid_key.to(k_cache.dtype)
        if valid_value.dtype != v_cache.dtype:
            valid_value = valid_value.to(v_cache.dtype)

        # NPU optimization: ensure contiguous memory for faster transfer
        # [한국어] NPU는 연속 메모리 접근이 훨씬 빠름 — 비연속 텐서는 contiguous() 호출.
        if not valid_key.is_contiguous():
            valid_key = valid_key.contiguous()
        if not valid_value.is_contiguous():
            valid_value = valid_value.contiguous()

        # Ensure indices are int32 for NPU performance/compatibility
        # [한국어] NPU에서 int64 인덱스보다 int32가 더 빠르고 호환성이 높음.
        if k_cache_reshaped.device.type == "npu" and valid_slots.dtype != torch.int32:
            valid_slots = valid_slots.to(torch.int32)

        # Scatter update - Prefer index_copy_ on NPU for stability with bbfloat16
        try:
            # [한국어] NPU 디바이스 분기 — index_copy_는 NPU bf16에서 검증된 안정적 연산.
            if k_cache_reshaped.device.type == "npu":
                # Use index_copy_ which is verified to work on NPU with bbfloat16
                # [한국어] index_copy_(dim=0, index=valid_slots, source=valid_key):
                #          k_cache_reshaped의 valid_slots 행에 valid_key를 복사.
                k_cache_reshaped.index_copy_(0, valid_slots, valid_key)
                # [한국어] Value 캐시도 동일하게 index_copy_로 저장.
                v_cache_reshaped.index_copy_(0, valid_slots, valid_value)
            else:
                # [한국어] CUDA/CPU: index_put_으로 scatter-update.
                #          (valid_slots,): 인덱스 튜플 형태 필요.
                k_cache_reshaped.index_put_((valid_slots,), valid_key)
                v_cache_reshaped.index_put_((valid_slots,), valid_value)
        except RuntimeError as e:
            # Fallback
            # [한국어] KV 캐시 갱신 실패 시 경고 로그 출력.
            logger.warning("KV Cache update failed: %s", e)
            # Try CPU fallback if desperate? No, that would be too slow.
            # Just raise for now.
            # [한국어] 복구 불가 에러로 판단하고 re-raise — 상위 호출자가 처리.
            raise e
