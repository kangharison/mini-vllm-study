"""Buffered gather-then-SDPA attention — the original decode attention path.

Preserved for reference and as an alternative to page_attention_decode.
This implementation reuses pre-allocated gather buffers to avoid per-step
tensor allocations, at the cost of materializing full contiguous K/V tensors.
"""

# [한국어] 버퍼 재사용 gather-then-SDPA 어텐션 — Decode 단계 원본 어텐션 경로 (attention_gather.py)
#
# === 파일의 역할 ===
# 이 파일은 page_attention.py의 이전 버전 구현으로, 동일한 PagedAttention 알고리즘을
# "사전 할당된 버퍼 재사용" 방식으로 구현한 것이다.
# page_attention.py(PageAttention)가 매 호출마다 새 KV 버퍼를 할당하는 반면,
# 이 파일의 BufferedPageAttention은 _buf_k/_buf_v 버퍼를 인스턴스 수준에서 유지하고
# 동일한 배치 형상이 반복될 때 zero_()로 재초기화해 재사용한다.
# 현재는 reference 구현으로 보존되어 있으며, page_attention_decode가 우선 사용된다.
#
# === 전체 아키텍처에서의 위치 ===
# page_attention.py와 동일한 계층적 위치를 차지하는 대안 구현이다:
#   AttentionBackend.forward() → (fallback 경로) → page_attention_decode() 또는 BufferedPageAttention()
# 실행 컨텍스트: 모든 TP rank의 model.forward() 내부 — Decode 단계에서만 호출됨.
# Prefill 단계는 flash_attn_varlen_func를 사용하므로 이 파일을 거치지 않는다.
#
# === 타 모듈과의 연결 ===
# - 의존: torch.nn.functional.scaled_dot_product_attention (PyTorch SDPA)
# - page_attention.py와 동일한 인터페이스 (q, k_cache, v_cache, block_tables, context_lens, scale)
# - 차이점: _buf_k/_buf_v 버퍼를 인스턴스 상태로 유지해 동적 할당 없이 재사용
# - 공유 데이터: k_cache/v_cache = BlockManager가 관리하는 물리 KV 블록 배열 (읽기 전용)
# - 출력: 어텐션 결과 → RowParallelLinear(출력 프로젝션) → 다음 트랜스포머 레이어
#
# === 주요 함수/구조체 요약 ===
# - BufferedPageAttention.__call__(): 버퍼 재사용 방식으로 KV gather 후 SDPA 수행
# - _buf_k/_buf_v: 사전 할당된 KV gather 버퍼 — 동일 형상이면 zero_()로 재사용
# - _seq_pos_cache: (max_seqlen, device) → seq_pos 텐서 캐시 (NPU 오버헤드 절감)

from __future__ import annotations  # [한국어] Python 3.10 미만에서도 타입 힌트 미래 애너테이션 허용

import torch  # [한국어] 텐서 연산, 디바이스 추상화, arange/gather/zeros 등 핵심 PyTorch 기능
import torch.nn.functional as F  # [한국어] scaled_dot_product_attention(SDPA) 호출용 함수형 API
from torch import Tensor  # [한국어] 타입 힌트에서 torch.Tensor를 Tensor로 간결하게 사용


class BufferedPageAttention:
    """Page attention with reusable gather buffers.

    Optimized with cached position grids and pre-allocated K/V buffers
    to minimize per-step allocation overhead on NPU.
    Usage:
        attn = BufferedPageAttention()
        output = attn(q, k_cache, v_cache, block_tables, context_lens, scale)
    """

    # [한국어]
    # BufferedPageAttention - 사전 할당된 KV 버퍼를 재사용하는 Decode 어텐션 클래스.
    #
    # page_attention.py의 PageAttention과 동일한 알고리즘이나,
    # 버퍼 관리 전략이 다르다:
    #   - PageAttention:          매 호출마다 cached_k/v를 새로 torch.zeros()로 할당
    #   - BufferedPageAttention:  _buf_k/_buf_v를 인스턴스 변수로 유지하고,
    #                             동일 형상(batch×seq×heads×dim)이면 zero_()로 재초기화 후 재사용
    # 이 방식은 메모리 할당·해제 횟수를 줄여 NPU(Ascend)에서 유리하다.
    #
    # 구조체 필드:
    # _buf_k: Tensor | None
    #   - 사전 할당된 K gather 버퍼, shape (batch_size, max_seqlen, num_kv_heads, head_dim)
    #   - 설정자: __call__()에서 버퍼 형상이 맞지 않을 때 새로 할당하고 갱신
    #   - 읽는 자: __call__()에서 zero_()로 초기화 후 KV gather 결과를 씀
    #   - 값 범위: None(초기) 또는 이전 호출의 형상에 맞는 Tensor
    #   - 동기화: 단일 인스턴스를 단일 스레드에서 사용하므로 별도 락 불필요
    # _buf_v: Tensor | None
    #   - V gather 버퍼 — _buf_k와 동일한 설명이 적용됨
    # _seq_pos_cache: dict[(int, torch.device), Tensor]
    #   - NPU 커널 런치 오버헤드 제거를 위한 arange 결과 캐시
    #   - key: (max_seqlen, device), value: shape (1, max_seqlen) int64 텐서

    def __init__(self) -> None:
        # [한국어] K gather 버퍼 초기화: 아직 형상을 알 수 없으므로 None으로 시작
        # 첫 번째 __call__() 호출 시 실제 배치 형상에 맞게 할당됨
        self._buf_k: Tensor | None = None
        # [한국어] V gather 버퍼 초기화: _buf_k와 동일한 전략으로 지연 할당
        self._buf_v: Tensor | None = None
        # [한국어] seq_pos 캐시 딕셔너리 초기화 — key: (max_seqlen, device), value: 위치 그리드 텐서
        # NPU에서 반복적인 torch.arange() 커널 런치 비용을 피하기 위해 캐싱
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
        """Compute attention over paged KV cache with buffered gather.

        Args:
            q: Query tensor of shape (batch_size, num_heads, head_dim).
            k_cache: Key cache of shape (num_blocks, block_size, num_kv_heads, head_dim).
            v_cache: Value cache of shape (num_blocks, block_size, num_kv_heads, head_dim).
            block_tables: Block table of shape (batch_size, max_blocks_per_seq).
            context_lens: Context lengths of shape (batch_size,).
            scale: Attention scaling factor.

        Returns:
            Attention output of shape (batch_size, num_heads, head_dim).
        """
        # [한국어]
        # __call__ - 버퍼 재사용 방식으로 페이지드 KV 캐시에서 Decode 어텐션 계산.
        #
        # @q:            Query 텐서, shape (batch_size, num_heads, head_dim)
        #                Decode 단계이므로 시퀀스 길이 차원(seq_len=1)이 이미 제거됨
        # @k_cache:      Key 캐시 전체 풀, shape (num_blocks, block_size, num_kv_heads, head_dim)
        #                BlockManager가 관리하는 물리 KV 블록 — 읽기 전용
        # @v_cache:      Value 캐시 전체 풀, shape (num_blocks, block_size, num_kv_heads, head_dim)
        # @block_tables: 논리→물리 블록 매핑 테이블, shape (batch_size, max_blocks_per_seq)
        #                미사용 슬롯은 -1, 유효 슬롯은 물리 block_id
        # @context_lens: 각 시퀀스의 누적 컨텍스트 길이, shape (batch_size,)
        #                Prefill + Decode 누적 토큰 수
        # @scale:        어텐션 스케일 (보통 1/sqrt(head_dim))
        # @return:       어텐션 출력, shape (batch_size, num_heads, head_dim)
        #
        # 주요 동작 단계:
        #   1. 메타데이터(배치/헤드/차원) 추출 + 디바이스 정렬
        #   2. 버퍼 형상 확인 → 불일치 시 재할당, 일치 시 zero_()로 재사용
        #   3. seq_pos 캐시에서 위치 그리드 획득
        #   4. block_indices/offsets 계산 → block_tables gather → 유효 마스크
        #   5. mask 위치에 KV 데이터 scatter-gather
        #   6. GQA/MQA repeat_interleave + permute + SDPA 호출
        #
        # 호출 체인: Attention.forward() → [이 함수] → F.scaled_dot_product_attention

        # [한국어] 쿼리 텐서에서 배치·헤드·차원 메타데이터 추출
        batch_size = q.size(0)          # [한국어] Decode 배치 크기 — 동시 처리 중인 시퀀스 수
        num_heads = q.size(1)           # [한국어] Q 어텐션 헤드 수 (GQA에서 KV 헤드보다 많을 수 있음)
        num_kv_heads = k_cache.size(2)  # [한국어] KV 헤드 수 — GQA/MQA에서 num_heads와 다를 수 있음
        head_dim = k_cache.size(3)      # [한국어] 헤드 차원 크기 (K 캐시 기준 추출 — q와 동일해야 함)
        device = q.device               # [한국어] 연산 디바이스 — 모든 버퍼를 이 디바이스에 생성
        dtype = q.dtype                 # [한국어] 연산 dtype (bf16/fp16/fp32) — 버퍼 dtype 통일

        # [한국어] 배치 내 최대 컨텍스트 길이 — gather 버퍼의 시퀀스 축 크기
        # .max()는 텐서 연산이고 .item()으로 Python int로 변환해 shape 지정에 사용
        max_seqlen = int(context_lens.max().item())

        # Move context tensors to the right device if needed
        # [한국어] context_lens가 CPU에 있을 경우 q와 동일 디바이스로 이동
        # InferenceExecutor가 CPU 텐서로 전달하는 경우를 대비한 명시적 디바이스 이동
        if context_lens.device != device:
            context_lens = context_lens.to(device)
        # [한국어] block_tables도 CPU→GPU/NPU 이동 — 이후 gather() 연산이 같은 디바이스에서 실행되어야 함
        if block_tables.device != device:
            block_tables = block_tables.to(device)

        # Reuse buffers to avoid per-step allocation
        # [한국어] 버퍼 재사용 전략: 이전 호출에서 할당한 버퍼와 형상/dtype이 같으면 zero_()로 재사용
        # 다르면 새로 할당 (배치 크기나 max_seqlen 또는 dtype이 변경된 경우)
        buf_shape = (batch_size, max_seqlen, num_kv_heads, head_dim)
        if (
            self._buf_k is None              # [한국어] 첫 번째 호출 — 버퍼가 아직 없음
            or self._buf_k.shape != buf_shape  # [한국어] 배치/시퀀스 길이/헤드/차원이 변경됨
            or self._buf_k.dtype != dtype      # [한국어] dtype이 변경됨 (예: fp32→bf16)
        ):
            # [한국어] 새 버퍼 할당: zeros()로 초기화해 미채워진 슬롯이 0을 유지하도록 함
            self._buf_k = torch.zeros(buf_shape, device=device, dtype=dtype)
            self._buf_v = torch.zeros(buf_shape, device=device, dtype=dtype)
        # [한국어] 버퍼가 None이 아님을 타입 체커에 보장 (mypy assert)
        assert self._buf_k is not None and self._buf_v is not None
        # [한국어] 기존 버퍼를 in-place zero_()로 초기화 — 이전 호출의 데이터를 지우고 재사용
        # zero_()는 새 메모리 할당 없이 내용만 0으로 덮어쓰므로 per-step 할당 오버헤드가 없음
        cached_k = self._buf_k.zero_()
        cached_v = self._buf_v.zero_()

        # Vectorized KV cache gather
        # [한국어] 블록 크기: k_cache.size(1) = config.kvcache_block_size (기본 64)
        block_size = k_cache.size(1)

        # Cache position grid per (max_seqlen, device)
        # [한국어] (max_seqlen, device) 키로 seq_pos 캐시 조회 — NPU 커널 런치 오버헤드 절감
        cache_key = (max_seqlen, device)
        if cache_key in self._seq_pos_cache:
            # [한국어] 캐시 히트: 이전에 생성한 위치 그리드 재사용
            seq_pos = self._seq_pos_cache[cache_key]
        else:
            # [한국어] 캐시 미스: 0~max_seqlen-1의 정수 위치 그리드 생성
            # shape: (1, max_seqlen) — 배치 축 브로드캐스트를 위해 unsqueeze(0)
            # dtype=int64: 블록 인덱스 산술(나눗셈/나머지)에서 정밀도 손실 방지
            seq_pos = torch.arange(
                max_seqlen, dtype=torch.int64, device=device
            ).unsqueeze(0)
            self._seq_pos_cache[cache_key] = seq_pos  # [한국어] 다음 호출을 위해 캐싱

        # Map token positions to block index and intra-block offset
        # [한국어] 각 토큰 위치를 (블록 번호, 블록 내 오프셋)으로 분해
        # PagedAttention 슬롯 공식: slot = block_id * block_size + offset
        # 역변환: block_index = position // block_size, block_offset = position % block_size
        # 예) position=130, block_size=64 → block_index=2, block_offset=2 → 2번 블록의 2번 슬롯
        block_indices = seq_pos // block_size   # [한국어] shape (1, max_seqlen) — 논리 블록 번호
        block_offsets = seq_pos % block_size    # [한국어] shape (1, max_seqlen) — 블록 내 슬롯 오프셋

        # Guard: empty block tables (warmup path, no blocks allocated yet)
        # [한국어] 블록 테이블이 비어있는 경우(워밍업 패스 등) — KV gather를 건너뜀
        # 예: CUDA Graph 캡처 시 첫 번째 더미 forward에서 블록 테이블이 없을 수 있음
        if block_tables.size(1) > 0:
            # Validity mask: token position < actual sequence length
            # [한국어] 유효 토큰 마스크: 해당 위치가 시퀀스의 실제 컨텍스트 길이 이내인지 확인
            # context_lens.unsqueeze(1): (batch_size,) → (batch_size, 1) 브로드캐스트
            # valid_mask shape: (batch_size, max_seqlen)
            valid_mask = seq_pos < context_lens.unsqueeze(1)

            # Gather block IDs from block tables using safe clamping
            # [한국어] block_tables 경계 초과 방지를 위한 안전한 클램핑
            max_block_idx = block_tables.size(1) - 1
            # [한국어] safe_indices: 클램핑된 논리 블록 번호, shape (batch_size, max_seqlen)
            # expand()로 배치 차원 확장 (메모리 복사 없이 stride=0으로 확장)
            safe_indices = block_indices.clamp(0, max_block_idx).expand(batch_size, -1)
            # [한국어] block_tables[배치, 논리블록번호] → 물리 블록 ID gather
            # torch.gather: dim=1(시퀀스 축)을 따라 safe_indices에 지정된 위치의 값을 수집
            block_ids = torch.gather(block_tables, 1, safe_indices)

            # Valid slots: within seqlen AND block_id >= 0
            # [한국어] 최종 유효 마스크: 컨텍스트 범위 내(valid_mask) AND 물리 블록 할당됨(block_id>=0)
            # block_id=-1은 미사용/미할당 슬롯 — 이 위치는 KV 데이터가 없으므로 제외
            mask = valid_mask & (block_ids >= 0)
            if mask.any():
                # [한국어] 유효 위치의 물리 블록 ID 추출 — 1D 인덱스 텐서
                active_block_ids = block_ids[mask]
                # [한국어] 유효 위치의 블록 내 오프셋 추출
                # block_offsets.expand(batch_size, -1): (1, max_seqlen) → (batch_size, max_seqlen)
                active_offsets = block_offsets.expand(batch_size, -1)[mask]
                # [한국어] KV 캐시에서 유효 슬롯의 데이터를 gather해 버퍼에 씀
                # k_cache[active_block_ids, active_offsets]: 2D 팬시 인덱싱으로 해당 슬롯 데이터 추출
                # cached_k[mask] = ...: mask=True 위치에 scatter
                cached_k[mask] = k_cache[active_block_ids, active_offsets]
                cached_v[mask] = v_cache[active_block_ids, active_offsets]

        # Handle GQA/MQA: SDPA handles head broadcasting natively on CUDA,
        # but CPU backend requires explicit head expansion
        # [한국어] GQA(Grouped Query Attention)/MQA(Multi-Query Attention) 처리
        # CUDA 백엔드의 SDPA는 KV 헤드 브로드캐스트를 자동으로 처리하지만,
        # CPU 백엔드는 Q/K/V 헤드 수가 동일해야 하므로 명시적 확장이 필요
        if num_kv_heads != num_heads:
            # [한국어] KV 헤드를 Q 헤드 수로 확장 — 각 KV 헤드가 (num_heads // num_kv_heads)개의 Q 헤드에 대응
            # repeat_interleave(n, dim=2): dim=2(헤드 축)를 따라 각 요소를 n번 반복
            k_sdpa = cached_k.repeat_interleave(num_heads // num_kv_heads, dim=2)
            v_sdpa = cached_v.repeat_interleave(num_heads // num_kv_heads, dim=2)
        else:
            # [한국어] MHA(Multi-Head Attention): Q/K/V 헤드 수 동일 — 추가 확장 불필요
            k_sdpa = cached_k
            v_sdpa = cached_v

        # Permute from [batch, seqlen, heads, dim] to [batch, heads, seqlen, dim]
        # [한국어] PyTorch SDPA가 기대하는 형상 (batch, heads, seqlen, dim)으로 축 순서 변환
        # cached_k/v shape: (batch, max_seqlen, num_heads, head_dim)
        # → permute(0,2,1,3): (batch, num_heads, max_seqlen, head_dim)
        k_sdpa = k_sdpa.permute(0, 2, 1, 3)  # [한국어] (batch, seqlen, heads, dim) → (batch, heads, seqlen, dim)
        v_sdpa = v_sdpa.permute(0, 2, 1, 3)  # [한국어] V도 동일한 변환

        q_sdpa = q.unsqueeze(2)  # [batch, heads, 1, dim]
        # [한국어] Decode 쿼리에 seq_len=1 차원 추가: (batch, heads, dim) → (batch, heads, 1, dim)
        # SDPA는 4D 텐서를 기대하므로 쿼리 시퀀스 길이 축 삽입

        # SDPA mask: True = attend, False = masked (padding)
        # [한국어] SDPA 어텐션 마스크 생성: True=어텐션 허용, False=마스킹(패딩 무시)
        # torch.arange(max_seqlen): (max_seqlen,) → expand로 (batch, max_seqlen) 확장
        sdpa_mask = torch.arange(max_seqlen, device=device).expand(
            batch_size, max_seqlen
        )
        # [한국어] 각 위치가 해당 시퀀스의 실제 컨텍스트 길이 이내인지 판별
        # context_lens.unsqueeze(1): (batch,) → (batch, 1) 브로드캐스트 비교
        sdpa_mask = sdpa_mask < context_lens.unsqueeze(1)
        # [한국어] SDPA가 기대하는 4D 형상으로 변환: (batch, max_seqlen) → (batch, 1, 1, max_seqlen)
        # head와 query_seq 축은 브로드캐스트로 처리됨
        sdpa_mask = sdpa_mask.unsqueeze(1).unsqueeze(2)

        # [한국어] PyTorch SDPA 호출: softmax(Q @ K.T * scale + mask) @ V
        # attn_mask: True 위치는 어텐션에 포함, False 위치는 -inf처리되어 소프트맥스 후 0
        # scale: 명시적 어텐션 스케일 (기본값 1/sqrt(dim) 대신 외부에서 제공)
        attn_out = F.scaled_dot_product_attention(
            q_sdpa,
            k_sdpa,
            v_sdpa,
            attn_mask=sdpa_mask,
            scale=scale,
        )
        return attn_out.squeeze(2)  # [batch, heads, dim]
        # [한국어] seq_len=1 차원 제거: (batch, heads, 1, dim) → (batch, heads, dim)
        # 상위 Attention 레이어는 (batch, heads, dim) 형상을 기대
