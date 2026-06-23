"""Page Attention — memory-efficient attention over paged KV cache.

Implements block-gather + SDPA fused attention for the decode phase,
enabling non-contiguous KV cache storage without materializing full
contiguous K/V tensors per step.

For CUDA devices with flash-attn available, the Attention module
prefers flash_attn_with_kvcache (which supports block_tables natively).
This module provides the fallback path that works on all devices.

Classes:
    PageAttention: Allocates fresh gather buffers per call (stateless).

Functions:
    page_attention_decode: Convenience wrapper around a default PageAttention instance.
"""

# [한국어] Page Attention — 페이지드 KV 캐시에 대한 메모리 효율적 어텐션 구현 (page_attention.py)
#
# === 파일의 역할 ===
# 이 파일은 vLLM의 PagedAttention 개념을 순수 Python/PyTorch로 구현한 fallback 어텐션 경로다.
# KV 캐시가 연속적이지 않은 메모리 블록들로 분산 저장되어 있을 때,
# block_tables와 context_lens를 이용해 필요한 KV를 gather(수집)한 후
# PyTorch의 scaled_dot_product_attention(SDPA)으로 어텐션 점수를 계산한다.
# CUDA + flash-attn 환경에서는 attention_backend.py의 flash_attn_with_kvcache가 우선 사용되며,
# 이 파일은 CUDA 가속이 없는 CPU/NPU/기타 디바이스의 대안(fallback) 경로로 활성화된다.
#
# === 전체 아키텍처에서의 위치 ===
# 추론 흐름에서 Decode 단계의 어텐션 연산을 담당하는 최하위 구현 레이어다:
#   InferenceExecutor.decode() → AttentionBackend.forward() → (CUDA 불가 시) page_attention_decode()
# Prefill 단계는 이 파일을 사용하지 않는다 (Prefill은 flash_attn_varlen_func 사용).
# 실행 컨텍스트: Rank 0 및 Rank N-1 모든 worker 프로세스의 model.forward() 내부에서 호출.
# CUDA Graph 캡처 경로에서도 호출될 수 있으나, NPU는 CUDA Graph를 지원하지 않음.
#
# === 타 모듈과의 연결 ===
# - 의존: torch.nn.functional.scaled_dot_product_attention (PyTorch SDPA)
# - 호출자: models/layers/attention_backend.py의 AttentionBackend.forward()
#           (flash-attn 불가 환경에서 fallback으로 사용)
# - 데이터 입력: InferenceExecutor가 준비한 block_tables(블록 테이블)과 context_lens(시퀀스 길이)
# - 데이터 출력: attention 결과 텐서 → RowParallelLinear(출력 프로젝션) → 다음 레이어
# - KV 캐시: k_cache/v_cache = (num_blocks, block_size, num_kv_heads, head_dim) 형상의 텐서
#            BlockManager가 관리하는 물리 블록 배열 — 이 파일에서는 읽기 전용으로 사용
#
# === 주요 함수/구조체 요약 ===
# - PageAttention.__call__(): seq_pos 캐시를 활용해 block_tables로부터 KV를 gather하고 SDPA 수행
# - page_attention_decode():  모듈 수준 기본 PageAttention 인스턴스로의 편의 래퍼
# - _seq_pos_cache:           NPU의 높은 커널 런치 오버헤드를 피하기 위해 arange 결과를 캐싱

from __future__ import annotations  # [한국어] Python 3.10 이전 버전에서도 타입 힌트 미래 애너테이션 사용 허용

import torch  # [한국어] 텐서 연산 및 디바이스 추상화를 위한 PyTorch 메인 패키지
import torch.nn.functional as F  # [한국어] SDPA(scaled_dot_product_attention) 호출을 위한 PyTorch 함수형 API
from torch import Tensor  # [한국어] 타입 힌트에 Tensor를 간결하게 사용하기 위한 임포트


class PageAttention:
    """Page attention that caches position grids for NPU efficiency.

    Optimized with cached seq_pos tensors to avoid per-call arange allocation
    on NPU, which has high kernel launch overhead.
    """

    # [한국어]
    # PageAttention - KV 캐시 블록에서 어텐션을 계산하는 fallback 구현 클래스.
    #
    # PagedAttention의 핵심 아이디어: KV 캐시를 연속 메모리가 아닌 고정 크기 블록(page)에
    # 비연속적으로 저장해 메모리 단편화를 제거한다.
    # 이 클래스는 block_tables(논리→물리 블록 맵핑)를 이용해 각 토큰 위치에 해당하는
    # 물리 블록을 찾아 KV를 연속 버퍼로 gather한 뒤 PyTorch SDPA로 어텐션을 수행한다.
    #
    # _seq_pos_cache: (max_context, device) → seq_pos 텐서를 캐싱해
    # NPU에서 매 스텝마다 torch.arange()를 호출하는 오버헤드를 제거한다.
    # (NPU는 GPU보다 커널 런치 오버헤드가 커서 작은 연산도 캐싱이 유리)
    #
    # 실행 컨텍스트: 모든 TP rank의 model.forward() → Attention 레이어 내부에서 호출.
    # 상태: _seq_pos_cache만 가변 상태로 유지 (KV 버퍼는 호출마다 새로 할당).

    def __init__(self) -> None:
        # [한국어] seq_pos 캐시 딕셔너리 초기화 — key: (max_context_len, device), value: shape (1, max_context) 텐서
        # NPU의 반복적인 arange() 커널 런치 오버헤드를 제거하기 위해 시퀀스 위치 그리드를 캐싱한다.
        # 동일한 max_context 길이와 device 조합에 대해 한 번만 생성하고 이후는 재사용한다.
        self._seq_pos_cache: dict[tuple[int, torch.device], Tensor] = {}

    def __call__(
        self,
        q: Tensor,
        k_cache: Tensor,
        v_cache: Tensor,
        block_tables: Tensor,
        context_lens: Tensor,
        scale: float,
    ) -> Tensor:
        """Compute attention over paged KV cache for the decode phase."""
        # [한국어]
        # __call__ - 페이지드 KV 캐시에서 Decode 단계 어텐션 계산.
        #
        # @q:            Query 텐서, shape (batch_size, num_heads, head_dim)
        #                각 시퀀스의 현재 생성 토큰에 대한 쿼리 — Decode이므로 seq_len=1
        # @k_cache:      Key 캐시 텐서, shape (num_blocks, block_size, num_kv_heads, head_dim)
        #                BlockManager가 관리하는 물리 KV 블록 배열 — 전체 캐시 풀
        # @v_cache:      Value 캐시 텐서, shape (num_blocks, block_size, num_kv_heads, head_dim)
        # @block_tables: 블록 테이블, shape (batch_size, max_blocks_per_seq)
        #                시퀀스별 논리 블록 번호 → 물리 블록 ID 매핑 테이블
        #                미사용 슬롯은 -1로 채워져 있으며, mask에서 제외된다
        # @context_lens: 각 시퀀스의 현재 컨텍스트 길이, shape (batch_size,)
        #                Prefill + Decode 누적 토큰 수 — 이 길이까지만 KV를 attend
        # @scale:        어텐션 스케일 팩터, 통상 1/sqrt(head_dim)
        #                QK 내적이 head_dim에 비례해 커지는 것을 보정해 softmax 안정화
        # @return:       어텐션 출력, shape (batch_size, num_heads, head_dim)
        #                각 쿼리 토큰에 대한 가중 합산된 Value 벡터
        #
        # 동작 과정:
        #   1. 입력 검증 및 배치/헤드/차원 메타데이터 추출
        #   2. context_lens/block_tables를 q와 동일 디바이스로 이동
        #   3. seq_pos 캐시에서 위치 그리드 조회 (없으면 생성하고 캐싱)
        #   4. block_indices/block_offsets로 토큰 위치 → 블록 내 슬롯 변환
        #   5. block_tables에서 물리 블록 ID를 gather
        #   6. 유효 토큰에 해당하는 KV를 cached_k/v 버퍼로 scatter-gather
        #   7. GQA/MQA의 경우 KV 헤드를 Q 헤드 수로 repeat_interleave 확장
        #   8. SDPA 호출로 어텐션 계산 후 결과 반환
        #
        # 호출 체인: Attention.forward() → [이 함수] → F.scaled_dot_product_attention
        if k_cache.numel() == 0 or v_cache.numel() == 0:
            # [한국어] KV 캐시가 비어있으면 어텐션을 계산할 수 없음 — 비정상 상태이므로 예외 발생
            raise ValueError("KV cache is empty — cannot compute page attention")

        # [한국어] 쿼리 텐서에서 배치 크기, 어텐션 헤드 수, 헤드 차원을 추출
        # q.shape = (batch_size, num_heads, head_dim) — Decode 단계에서 seq_len=1이 제거된 형상
        batch_size = q.size(0)  # [한국어] 동시 처리 중인 시퀀스 수 (Decode 배치)
        num_heads = q.size(1)   # [한국어] Q의 어텐션 헤드 수 (GQA에서 KV보다 많을 수 있음)
        head_dim = q.size(2)    # [한국어] 각 헤드의 차원 크기 (Q/K/V 동일)
        num_kv_heads = k_cache.size(2)  # [한국어] KV 헤드 수 — GQA/MQA에서 num_heads보다 작을 수 있음
        block_size = k_cache.size(1)    # [한국어] 블록당 토큰 수 (기본 64) — config.kvcache_block_size와 동일

        device = q.device   # [한국어] 연산 디바이스 (CUDA/NPU/CPU) — 모든 텐서를 이 디바이스로 통일
        dtype = q.dtype     # [한국어] 연산 dtype (bfloat16/float16/float32) — 출력 버퍼에 동일 dtype 사용

        if context_lens.device != device:
            # [한국어] context_lens가 다른 디바이스(예: CPU)에 있으면 q와 동일 디바이스로 이동
            # InferenceExecutor가 CPU 텐서로 전달할 수 있어 명시적 디바이스 동기화 필요
            context_lens = context_lens.to(device)
        if block_tables.device != device:
            # [한국어] block_tables도 CPU→GPU/NPU 이동 — 인덱스 연산을 해당 디바이스에서 수행하기 위함
            block_tables = block_tables.to(device)

        if block_tables.size(1) == 0:
            # [한국어] 블록 테이블에 블록이 전혀 없는 경우 (warmup 패스 등) — 제로 텐서 반환
            # 아직 KV 캐시 블록이 할당되지 않은 초기화 단계에서 발생 가능
            return torch.zeros(
                batch_size, num_heads, head_dim, device=device, dtype=dtype
            )

        # [한국어] 배치 내 가장 긴 시퀀스의 컨텍스트 길이 — gather 버퍼의 시퀀스 축 크기 결정
        # .item()으로 Python 정수로 변환해 shape 지정에 사용 (텐서로는 shape 지정 불가)
        max_context = int(context_lens.max().item())

        # Cache position grid per (max_context, device)
        # [한국어] (max_context, device) 키로 seq_pos 캐시 조회
        # NPU에서 매 Decode 스텝마다 arange()를 호출하면 커널 런치 오버헤드가 누적됨
        # 동일한 max_context+device 조합이면 이전에 생성한 텐서를 재사용해 오버헤드 제거
        cache_key = (max_context, device)
        if cache_key in self._seq_pos_cache:
            # [한국어] 캐시 히트: 이미 생성된 seq_pos 텐서를 그대로 사용
            seq_pos = self._seq_pos_cache[cache_key]
        else:
            # [한국어] 캐시 미스: 0부터 max_context-1까지의 정수 위치 그리드 생성
            # shape: (1, max_context) — 브로드캐스트를 위해 첫 번째 축(배치)을 1로 설정
            # dtype=int64: 블록 인덱스 산술에서 오버플로우 방지 (64비트 정수)
            seq_pos = torch.arange(
                max_context, dtype=torch.int64, device=device
            ).unsqueeze(0)  # [한국어] (max_context,) → (1, max_context) 형상으로 변환 — 배치 브로드캐스트용
            self._seq_pos_cache[cache_key] = seq_pos  # [한국어] 다음 호출을 위해 캐싱

        # [한국어] 각 토큰 위치를 블록 내 논리 인덱스로 변환
        # slot = block_id * block_size + offset 공식의 분해:
        #   block_indices: 몇 번째 블록인지 (논리 블록 번호) = position // block_size
        #   block_offsets: 해당 블록 내 몇 번째 슬롯인지 = position % block_size
        # 예) position=70, block_size=64 → block_index=1, block_offset=6 → 1번 블록의 6번째 슬롯
        block_indices = seq_pos // block_size   # [한국어] shape (1, max_context) — 논리 블록 번호
        block_offsets = seq_pos % block_size    # [한국어] shape (1, max_context) — 블록 내 슬롯 오프셋

        # [한국어] 유효 토큰 마스크: 각 시퀀스에서 실제 컨텍스트 길이 이내에 있는 위치만 True
        # context_lens.unsqueeze(1): (batch_size,) → (batch_size, 1) 브로드캐스트
        # valid_mask shape: (batch_size, max_context)
        # False인 위치는 패딩이므로 KV를 gather하지 않음
        valid_mask = seq_pos < context_lens.unsqueeze(1)

        # [한국어] block_tables 경계를 벗어나지 않도록 안전한 인덱스 클램핑
        # max_context가 블록 테이블 크기를 넘을 경우 out-of-bounds를 방지
        max_block_idx = block_tables.size(1) - 1
        # [한국어] safe_indices: 클램핑된 논리 블록 번호, shape (batch_size, max_context)
        # expand()로 배치 차원을 batch_size로 복제 (브로드캐스트 대신 실제 확장)
        safe_indices = block_indices.clamp(0, max_block_idx).expand(batch_size, -1)
        # [한국어] block_tables에서 각 시퀀스·위치의 물리 블록 ID를 gather
        # block_tables[b, logical_idx] → physical_block_id
        # shape: (batch_size, max_context)
        block_ids = torch.gather(block_tables, 1, safe_indices)

        # [한국어] 최종 유효 마스크: 컨텍스트 범위 내이고(valid_mask) 물리 블록이 할당된(block_id>=0) 위치
        # block_id=-1인 슬롯은 아직 할당되지 않은 미사용 슬롯 — KV가 없으므로 제외
        mask = valid_mask & (block_ids >= 0)
        if not mask.any():
            # [한국어] 유효한 KV 캐시 항목이 하나도 없음 — block_tables 또는 context_lens 설정 오류
            raise RuntimeError(
                "No valid KV cache entries found. Check block_tables and context_lens."
            )

        # [한국어] KV gather 결과를 담을 제로 초기화 버퍼 할당
        # shape: (batch_size, max_context, num_kv_heads, head_dim)
        # 유효하지 않은 슬롯(mask=False)은 0으로 남아 SDPA 마스크로 무시됨
        # 주의: 이 버퍼는 호출마다 새로 할당됨 (PageAttention은 stateless 설계)
        #       성능 중심 환경에서는 BufferedPageAttention(attention_gather.py)이 버퍼를 재사용
        cached_k = torch.zeros(
            batch_size,
            max_context,
            num_kv_heads,
            head_dim,
            device=device,
            dtype=dtype,
        )
        cached_v = torch.zeros(
            batch_size,
            max_context,
            num_kv_heads,
            head_dim,
            device=device,
            dtype=dtype,
        )

        # [한국어] 유효한 위치의 블록 ID와 블록 내 오프셋을 마스크로 추출
        # active_block_ids: 1D 텐서, mask=True인 모든 (배치, 위치) 쌍의 물리 블록 ID
        active_block_ids = block_ids[mask]
        # [한국어] block_offsets를 배치 크기로 확장한 후 mask로 유효 위치 추출
        # expand()는 메모리 복사 없이 stride=0으로 브로드캐스트 — mask 적용 전에 필요
        active_offsets = block_offsets.expand(batch_size, -1)[mask]
        # [한국어] k_cache[물리블록ID, 블록내오프셋] → cached_k[유효위치들]로 scatter-gather
        # k_cache shape: (num_blocks, block_size, num_kv_heads, head_dim)
        # k_cache[active_block_ids, active_offsets]: 2D 인덱싱으로 해당 슬롯의 KV 추출
        cached_k[mask] = k_cache[active_block_ids, active_offsets]
        cached_v[mask] = v_cache[active_block_ids, active_offsets]

        # SDPA
        # [한국어] GQA(Grouped Query Attention)/MQA(Multi-Query Attention) 처리
        # GQA: num_kv_heads < num_heads인 경우 — 여러 Q 헤드가 하나의 KV 헤드를 공유
        # SDPA는 일부 백엔드(CPU)에서 헤드 수 불일치를 지원하지 않으므로 명시적 확장 필요
        if num_kv_heads != num_heads:
            # [한국어] repeat_interleave: 각 KV 헤드를 (num_heads // num_kv_heads)번 반복 확장
            # 예) num_heads=32, num_kv_heads=8 → 각 KV 헤드가 4개의 Q 헤드에 대응
            k_sdpa = cached_k.repeat_interleave(num_heads // num_kv_heads, dim=2)
            v_sdpa = cached_v.repeat_interleave(num_heads // num_kv_heads, dim=2)
        else:
            # [한국어] MHA(Multi-Head Attention): Q/K/V 헤드 수 동일 — 확장 불필요
            k_sdpa = cached_k
            v_sdpa = cached_v

        # [한국어] SDPA 입력 형상으로 변환: (batch, seq, heads, dim) → (batch, heads, seq, dim)
        # PyTorch SDPA는 (batch, heads, seq, dim) 형식을 기대하므로 permute로 축 순서 변경
        k_sdpa = k_sdpa.permute(0, 2, 1, 3)  # [한국어] (batch, max_context, heads, dim) → (batch, heads, max_context, dim)
        v_sdpa = v_sdpa.permute(0, 2, 1, 3)  # [한국어] 동일 변환
        # [한국어] q에 시퀀스 차원(seq_len=1) 추가 — Decode는 토큰 1개씩 생성
        # q shape: (batch, num_heads, head_dim) → (batch, num_heads, 1, head_dim)
        q_sdpa = q.unsqueeze(2)

        # [한국어] SDPA 어텐션 마스크 생성: True=attend(참여), False=masked(무시)
        # seq_pos < context_lens: 각 위치가 해당 시퀀스의 유효 컨텍스트 범위 내인지 판별
        sdpa_mask = seq_pos < context_lens.unsqueeze(1)  # [한국어] shape (batch_size, max_context)
        # [한국어] SDPA가 기대하는 4D 마스크 형상으로 확장
        # (batch, max_context) → (batch, 1, 1, max_context)
        # head 축과 query_seq 축은 브로드캐스트로 확장됨
        sdpa_mask = sdpa_mask.unsqueeze(1).unsqueeze(2)

        # [한국어] PyTorch SDPA 호출: Q @ K.T / scale → softmax(with mask) → @ V
        # sdpa_mask=True인 위치만 어텐션 가중치에 기여하고, False 위치는 -inf 처리됨
        # scale=scale 인자로 명시적 스케일 지정 (기본값인 1/sqrt(dim) 대신)
        attn_out = F.scaled_dot_product_attention(
            q_sdpa, k_sdpa, v_sdpa, attn_mask=sdpa_mask, scale=scale
        )
        # [한국어] seq_len=1 차원 제거: (batch, num_heads, 1, head_dim) → (batch, num_heads, head_dim)
        # 상위 Attention 레이어가 (batch, num_heads, head_dim) 형상을 기대하기 때문
        return attn_out.squeeze(2)


# Convenience wrapper: module-level function backed by a default instance.
# [한국어] 모듈 수준 기본 PageAttention 인스턴스 — 모듈 임포트 시 한 번만 생성
# 이 인스턴스를 통해 page_attention_decode()가 _seq_pos_cache를 공유하며 캐싱 효과를 유지
_default_page_attention = PageAttention()


def page_attention_decode(
    q: Tensor,
    k_cache: Tensor,
    v_cache: Tensor,
    block_tables: Tensor,
    context_lens: Tensor,
    scale: float,
) -> Tensor:
    """Compute attention over paged KV cache for the decode phase.

    Convenience wrapper around a default :class:`PageAttention` instance.
    See that class for full documentation.
    """
    # [한국어]
    # page_attention_decode - PageAttention 기본 인스턴스로의 모듈 수준 편의 래퍼.
    #
    # @q:            Query 텐서, shape (batch_size, num_heads, head_dim)
    # @k_cache:      Key 캐시, shape (num_blocks, block_size, num_kv_heads, head_dim)
    # @v_cache:      Value 캐시, shape (num_blocks, block_size, num_kv_heads, head_dim)
    # @block_tables: 블록 테이블, shape (batch_size, max_blocks_per_seq)
    # @context_lens: 시퀀스별 컨텍스트 길이, shape (batch_size,)
    # @scale:        어텐션 스케일 팩터 (보통 1/sqrt(head_dim))
    # @return:       어텐션 출력, shape (batch_size, num_heads, head_dim)
    #
    # 이 함수를 직접 호출하는 것과 PageAttention()()을 직접 호출하는 것은 동일하나,
    # 전역 _default_page_attention 인스턴스의 _seq_pos_cache를 공유한다는 점에서
    # 매번 새 인스턴스를 만드는 것보다 효율적이다.
    #
    # 호출 체인: AttentionBackend.forward() → [이 함수] → _default_page_attention.__call__()
    return _default_page_attention(
        q, k_cache, v_cache, block_tables, context_lens, scale
    )
