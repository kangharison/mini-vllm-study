"""
# [한국어 설명] PageAttention Decode 정확성 테스트 모듈 (test_page_attention.py)

=== 파일의 역할 ===
이 파일은 mini-vLLM의 page_attention_decode() 함수(fallback 구현)가 수학적으로 올바른지를
레퍼런스 구현과 비교하여 검증하는 정확성 테스트 모듈이다.
PagedAttention Decode는 KV 캐시가 불연속적인 물리 블록에 분산 저장된 상태에서
FlashAttention-style의 Scaled Dot-Product Attention을 수행해야 한다.
이 파일은 그 핵심 알고리즘이 다양한 시나리오(단일/멀티 시퀀스, GQA, 다양한 길이 등)에서
연속적인 KV 텐서를 사용한 레퍼런스 구현과 수치적으로 동일한 결과를 내는지 검증한다.

=== 전체 아키텍처에서의 위치 ===
PagedAttention Decode는 Decode 단계의 어텐션 레이어 내부에서 호출된다:
  InferenceExecutor.run(seqs, is_prefill=False)  [Decode 단계]
    → model.forward(input_ids, context)
        → Attention.forward() [models/layers/attention.py]
            → page_attention_decode(q, k_cache, v_cache, block_tables, context_lens, scale)
               ← 이 파일이 테스트하는 함수
            (FlashAttention 미설치 시 fallback으로 사용됨)
레퍼런스 구현(_reference_decode_attention)과 헬퍼(_build_kv_cache_from_contiguous)는
테스트 내부 전용이며 실제 추론에는 사용되지 않는다.

=== 타 모듈과의 연결 ===
테스트 대상: minivllm.models.layers.page_attention.page_attention_decode
의존 라이브러리: torch, torch.nn.functional (F.scaled_dot_product_attention — 레퍼런스 구현)
공유 픽스처: 없음 (conftest.py 픽스처 미사용; 모든 테스트가 독립 텐서를 직접 생성)
핵심 도메인 개념:
  - block_tables: [batch, max_blocks_per_seq] 정수 텐서 — 각 시퀀스가 점유한 물리 블록 ID 목록
  - block_size: 블록 하나에 담기는 토큰 수 (예: 16, 8, 4)
  - slot 공식: physical_slot = block_id * block_size + offset (KV 캐시 내 실제 위치)
  - context_lens: [batch] 정수 텐서 — 각 시퀀스의 현재까지 처리된 토큰 수 (어텐션 마스크 결정)
  - scale: 어텐션 스케일 팩터 = 1 / sqrt(head_dim) (수치 안정성을 위해 곱셈)

=== 주요 함수/구조체 요약 ===
_reference_decode_attention()       : 연속 KV 텐서 + padding mask 기반 레퍼런스 어텐션 구현
_build_kv_cache_from_contiguous()   : 연속 K/V 텐서를 block_tables에 따라 페이지드 캐시에 산포
TestPageAttentionDecode:
  test_single_sequence_single_block(): batch=1, 단일 블록, 12토큰 → 정확성 검증
  test_single_sequence_multi_block() : batch=1, 비연속 블록([5,2,7]), 10토큰 → 블록 연결 검증
  test_multi_sequence()              : batch=3, 길이 불일치, 비연속 블록 → 배치 처리 검증
  test_gqa()                         : batch=2, num_kv_heads=2 (GQA 4:1 비율) → GQA 확장 검증
  test_varying_context_lengths()     : batch=3, 각기 다른 context_len (마스킹 검증)
  test_output_shape()                : 출력 텐서 형상 [batch, num_heads, head_dim] 검증
  test_empty_cache_raises()          : 빈 KV 캐시 → ValueError 검증
  test_no_valid_blocks_raises()      : 모든 블록 ID가 -1 → RuntimeError 검증
  test_dtype_preservation()          : float32/float64 입력 → 동일 dtype 출력 검증
  test_device_mismatch_tensors()     : block_tables/context_lens CPU 불일치 → 정상 처리 검증
"""

"""Tests for page attention module.

Verifies that page_attention_decode produces correct results compared
to a reference contiguous-attention implementation.
"""

import pytest  # [한국어] pytest: 테스트 프레임워크, pytest.raises()로 예외 검증
import torch  # [한국어] PyTorch: 텐서 생성(randn, zeros, tensor, arange, full), 수치 연산 전반
import torch.nn.functional as F  # [한국어] F.scaled_dot_product_attention: 레퍼런스 어텐션 구현에 사용하는 PyTorch 내장 최적화 SDPA

from minivllm.models.layers.page_attention import page_attention_decode  # [한국어] 테스트 대상: 페이지드 KV 캐시에서 Decode 단계 어텐션을 수행하는 fallback 구현


def _reference_decode_attention(
    q: torch.Tensor,  # [한국어] 쿼리 텐서, shape: [batch, num_heads, head_dim]
    k_contiguous: torch.Tensor,  # [한국어] 연속 Key 텐서, shape: [batch, max_seqlen, num_kv_heads, head_dim]
    v_contiguous: torch.Tensor,  # [한국어] 연속 Value 텐서, shape: [batch, max_seqlen, num_kv_heads, head_dim]
    context_lens: torch.Tensor,  # [한국어] 각 시퀀스의 유효 토큰 수, shape: [batch]
    scale: float,  # [한국어] 어텐션 스케일 팩터 = 1/sqrt(head_dim)
) -> torch.Tensor:
    """Reference: contiguous attention with padding mask."""
    # [한국어]
    # _reference_decode_attention - 연속 KV 텐서를 이용한 레퍼런스 Decode 어텐션 구현.
    #
    # @q              : 쿼리 텐서 [batch, num_heads, head_dim]
    #                   Decode 단계이므로 쿼리는 현재 토큰 1개 분량 (seqlen=1 아님, head 단위)
    # @k_contiguous   : 연속 Key 텐서 [batch, max_seqlen, num_kv_heads, head_dim]
    #                   PagedAttention의 페이지드 캐시와 동일한 내용을 연속 배열로 표현
    # @v_contiguous   : 연속 Value 텐서 [batch, max_seqlen, num_kv_heads, head_dim]
    # @context_lens   : 각 시퀀스의 실제 토큰 수 [batch]; padding mask 생성에 사용
    # @scale          : 어텐션 스케일 = 1/sqrt(head_dim); overflow 방지를 위해 QK 내적에 곱함
    # @return         : 어텐션 출력 [batch, num_heads, head_dim]
    #
    # 동작 단계:
    #   1) GQA(Grouped-Query Attention) 처리: num_kv_heads != num_heads이면
    #      K/V를 repeat_interleave로 확장 (num_kv_heads → num_heads)
    #   2) K/V 차원 순서 변경: [batch, seqlen, heads, dim] → [batch, heads, seqlen, dim]
    #   3) Q 차원 확장: [batch, heads, dim] → [batch, heads, 1, dim] (seqlen=1 추가)
    #   4) padding mask 생성: position < context_len이면 유효 토큰
    #   5) F.scaled_dot_product_attention으로 실제 어텐션 계산
    #   6) 결과에서 seqlen=1 차원 제거
    #
    # 실행 컨텍스트: CPU (테스트 전용, 실제 추론에는 사용 안 함)
    # 호출 체인: 각 TestPageAttentionDecode 테스트 → [_reference_decode_attention] →
    #           F.scaled_dot_product_attention
    _, num_heads, _ = q.shape  # [한국어] q의 num_heads 추출 (batch와 head_dim은 사용 안 함)
    _, max_seqlen, num_kv_heads, _ = k_contiguous.shape  # [한국어] k_contiguous에서 max_seqlen과 num_kv_heads 추출

    # Expand GQA if needed
    if num_kv_heads != num_heads:  # [한국어] GQA(Grouped-Query Attention) 확인: KV 헤드 수가 쿼리 헤드 수보다 적으면
        k = k_contiguous.repeat_interleave(num_heads // num_kv_heads, dim=2)  # [한국어] K 텐서를 헤드 축(dim=2)으로 반복 확장: [batch, seqlen, num_kv_heads, dim] → [batch, seqlen, num_heads, dim]
        v = v_contiguous.repeat_interleave(num_heads // num_kv_heads, dim=2)  # [한국어] V 텐서도 동일하게 확장: 각 KV 헤드가 (num_heads/num_kv_heads)개 쿼리 헤드와 매핑
    else:  # [한국어] MHA(Multi-Head Attention): KV 헤드 수 == 쿼리 헤드 수 → 그대로 사용
        k = k_contiguous  # [한국어] K 텐서 그대로 사용
        v = v_contiguous  # [한국어] V 텐서 그대로 사용

    k = k.permute(0, 2, 1, 3)  # [한국어] K 차원 순서 변경: [batch, seqlen, heads, dim] → [batch, heads, seqlen, dim]
    # (F.scaled_dot_product_attention은 [batch, heads, seqlen, dim] 형식 기대)
    v = v.permute(0, 2, 1, 3)  # [한국어] V 차원 순서 변경: [batch, seqlen, heads, dim] → [batch, heads, seqlen, dim]
    q_in = q.unsqueeze(2)  # [한국어] Q에 seqlen=1 차원 추가: [batch, heads, dim] → [batch, heads, 1, dim]
    # Decode 단계이므로 쿼리는 항상 현재 토큰 1개

    mask = torch.arange(max_seqlen, device=q.device).unsqueeze(0).unsqueeze(
        1
    ).unsqueeze(2) < context_lens.unsqueeze(1).unsqueeze(2).unsqueeze(3)
    # [한국어] padding mask 생성:
    # torch.arange(max_seqlen): [0, 1, ..., max_seqlen-1] → [max_seqlen]
    # .unsqueeze(0,1,2) → [1, 1, 1, max_seqlen] (broadcast용)
    # context_lens.unsqueeze(1,2,3) → [batch, 1, 1, 1]
    # 비교 결과: position < context_len이면 True(유효), 아니면 False(패딩)
    # mask shape: [batch, 1, 1, max_seqlen] (heads/seqlen 축으로 broadcast됨)

    out = F.scaled_dot_product_attention(q_in, k, v, attn_mask=mask, scale=scale)
    # [한국어] PyTorch 내장 Scaled Dot-Product Attention 계산:
    # attention(Q, K, V) = softmax(Q·K^T * scale + mask) · V
    # mask는 bool 텐서: True → 포함, False → -inf로 masking (패딩 토큰 제외)
    # 출력 shape: [batch, heads, 1, dim]
    return out.squeeze(2)  # [한국어] seqlen=1 차원 제거: [batch, heads, 1, dim] → [batch, heads, dim]


def _build_kv_cache_from_contiguous(
    k_contiguous: torch.Tensor,  # [한국어] 연속 Key 텐서 [batch, seqlen, num_kv_heads, head_dim]
    v_contiguous: torch.Tensor,  # [한국어] 연속 Value 텐서 [batch, seqlen, num_kv_heads, head_dim]
    block_tables: torch.Tensor,  # [한국어] 물리 블록 ID 테이블 [batch, max_blocks_per_seq] (음수=무효)
    block_size: int,  # [한국어] 블록 하나에 담기는 토큰 수 (예: 16, 8, 4)
) -> tuple[torch.Tensor, torch.Tensor]:
    """Scatter contiguous K/V into paged cache using block_tables + sequential offsets.

    Given a contiguous (batch, seqlen, heads, dim) K/V and block_tables,
    scatter tokens into a (num_blocks, block_size, heads, dim) cache so
    that page_attention_decode can gather them back.
    """
    # [한국어]
    # _build_kv_cache_from_contiguous - 연속 K/V를 page_attention_decode용 페이지드 KV 캐시로 변환.
    #
    # @k_contiguous  : 연속 Key 텐서 [batch, seqlen, num_kv_heads, head_dim]
    # @v_contiguous  : 연속 Value 텐서 [batch, seqlen, num_kv_heads, head_dim]
    # @block_tables  : [batch, max_blocks_per_seq] 정수 텐서; 각 시퀀스의 물리 블록 ID 목록
    #                  음수(-1)는 유효하지 않은 블록 (해당 위치에는 토큰 없음)
    # @block_size    : 한 블록에 담기는 토큰 수 (KV 캐시 슬롯 크기 단위)
    # @return        : (k_cache, v_cache) — 각각 shape [num_blocks, block_size, num_kv_heads, head_dim]
    #
    # 핵심 슬롯 공식: physical_slot = block_id * block_size + offset
    #   - logical_block = pos // block_size : 토큰 위치(pos)의 논리 블록 번호
    #   - phys_block = block_tables[b, logical_block] : 물리 블록 ID (OS 페이지 테이블 역할)
    #   - offset = pos % block_size : 블록 내 오프셋
    #   → k_cache[phys_block, offset] = k_contiguous[b, pos]
    #
    # 이 함수는 테스트 전용 헬퍼로, 연속 텐서를 실제 PagedAttention이 사용하는
    # 분산 블록 형태로 변환하여 page_attention_decode 입력을 구성한다.
    #
    # 호출 체인: TestPageAttentionDecode 테스트 → [_build_kv_cache_from_contiguous]
    #           → page_attention_decode (테스트 대상) 입력으로 전달
    batch_size, max_seqlen, num_kv_heads, head_dim = k_contiguous.shape  # [한국어] 연속 K 텐서의 차원 추출
    num_blocks = int(block_tables.max().item()) + 1  # [한국어] 필요한 물리 블록 수 계산: block_tables의 최대 블록 ID + 1 (0-indexed)

    k_cache = torch.zeros(
        num_blocks,  # [한국어] 총 물리 블록 수 (block_tables의 최대 ID 기준)
        block_size,  # [한국어] 블록당 토큰 수 슬롯
        num_kv_heads,  # [한국어] KV 헤드 수
        head_dim,  # [한국어] 헤드 차원
        device=k_contiguous.device,  # [한국어] 연속 K와 동일 디바이스 (CPU 테스트)
        dtype=k_contiguous.dtype,  # [한국어] 연속 K와 동일 dtype
    )
    # [한국어] k_cache: 페이지드 KV 캐시 K 버퍼 [num_blocks, block_size, num_kv_heads, head_dim]
    # 0으로 초기화 후 아래 루프에서 연속 텐서의 값을 산포(scatter)

    v_cache = torch.zeros(
        num_blocks,  # [한국어] 총 물리 블록 수
        block_size,  # [한국어] 블록당 슬롯 수
        num_kv_heads,  # [한국어] KV 헤드 수
        head_dim,  # [한국어] 헤드 차원
        device=v_contiguous.device,  # [한국어] 연속 V와 동일 디바이스
        dtype=v_contiguous.dtype,  # [한국어] 연속 V와 동일 dtype
    )
    # [한국어] v_cache: 페이지드 KV 캐시 V 버퍼 [num_blocks, block_size, num_kv_heads, head_dim]

    for b in range(batch_size):  # [한국어] 배치의 각 시퀀스에 대해
        for pos in range(max_seqlen):  # [한국어] 시퀀스의 각 토큰 위치에 대해
            logical_block = pos // block_size  # [한국어] 논리 블록 번호: 이 토큰이 속하는 논리 블록 (예: pos=5, block_size=4 → logical_block=1)
            if logical_block >= block_tables.size(1):  # [한국어] block_tables 크기를 초과하면 중단 (유효 블록 범위 벗어남)
                break
            phys_block = int(block_tables[b, logical_block].item())  # [한국어] 물리 블록 ID: block_tables[시퀀스, 논리_블록]에서 실제 물리 블록 번호 조회
            if phys_block < 0:  # [한국어] 음수 블록 ID는 유효하지 않음 (block_tables 패딩 값 -1)
                break
            offset = pos % block_size  # [한국어] 블록 내 오프셋: 이 토큰이 블록 내 몇 번째 슬롯에 해당하는지
            k_cache[phys_block, offset] = k_contiguous[b, pos]  # [한국어] 연속 K[배치, 위치] → 페이지드 K 캐시[물리_블록, 오프셋]으로 산포
            v_cache[phys_block, offset] = v_contiguous[b, pos]  # [한국어] 연속 V[배치, 위치] → 페이지드 V 캐시[물리_블록, 오프셋]으로 산포

    return k_cache, v_cache  # [한국어] 완성된 페이지드 KV 캐시 반환 (page_attention_decode 입력으로 사용)


class TestPageAttentionDecode:
    """Tests for page_attention_decode."""
    # [한국어] page_attention_decode 함수의 정확성을 검증하는 테스트 클래스.
    # 모든 테스트는 CPU 상에서 실행되며 (device="cpu"):
    #   1) 연속 K/V 텐서 생성 (torch.randn)
    #   2) _build_kv_cache_from_contiguous()로 페이지드 캐시 구성
    #   3) page_attention_decode() 호출 (테스트 대상)
    #   4) _reference_decode_attention() 호출 (레퍼런스)
    #   5) torch.testing.assert_close(out, ref, rtol=1e-4, atol=1e-5)로 수치 비교
    # 수치 허용 오차(rtol=1e-4, atol=1e-5)는 float32 연산의 부동소수점 오차를 감안한 값이다.

    def test_single_sequence_single_block(self) -> None:
        """Single sequence, all tokens in one block."""
        # [한국어]
        # 가장 단순한 시나리오: batch=1, 단일 블록(block_tables=[[0]]), 12 토큰.
        # block_size=16 > seqlen=12이므로 모든 토큰이 블록 0에 담긴다.
        # 이 테스트는 page_attention_decode의 기본 동작(단일 블록 gather)을 검증한다.
        # 기대 결과: page_attention_decode 출력이 레퍼런스 어텐션과 수치적으로 동일.
        device = "cpu"  # [한국어] CPU에서 실행 (GPU 불필요)
        batch_size, num_heads, head_dim = 1, 8, 64  # [한국어] batch=1, 쿼리 헤드=8, 헤드 차원=64
        num_kv_heads = 8  # [한국어] KV 헤드 수 = 쿼리 헤드 수 (MHA, GQA 없음)
        block_size = 16  # [한국어] 블록당 토큰 수 = 16
        seqlen = 12  # [한국어] 시퀀스 길이 = 12 (block_size=16 이내 → 1 블록으로 충분)

        q = torch.randn(batch_size, num_heads, head_dim, device=device)  # [한국어] 쿼리 텐서 무작위 생성 [1, 8, 64]
        k_cont = torch.randn(batch_size, seqlen, num_kv_heads, head_dim, device=device)  # [한국어] 연속 Key [1, 12, 8, 64]
        v_cont = torch.randn(batch_size, seqlen, num_kv_heads, head_dim, device=device)  # [한국어] 연속 Value [1, 12, 8, 64]
        block_tables = torch.tensor([[0]], device=device)  # [한국어] 시퀀스 0이 물리 블록 0만 사용: [[0]] shape=[1,1]
        context_lens = torch.tensor([seqlen], device=device)  # [한국어] 유효 토큰 수 = 12: [12] shape=[1]
        scale = 1.0 / (head_dim**0.5)  # [한국어] 어텐션 스케일 = 1/sqrt(64) = 0.125; QK 내적 overflow 방지

        k_cache, v_cache = _build_kv_cache_from_contiguous(
            k_cont, v_cont, block_tables, block_size
        )
        # [한국어] 연속 K/V를 페이지드 캐시로 변환: k_cache[0, 0:12] = k_cont[0, 0:12]

        out = page_attention_decode(
            q, k_cache, v_cache, block_tables, context_lens, scale
        )
        # [한국어] 페이지드 KV 캐시로 Decode 어텐션 계산 (테스트 대상)
        ref = _reference_decode_attention(q, k_cont, v_cont, context_lens, scale)
        # [한국어] 연속 KV로 레퍼런스 어텐션 계산 (비교 기준)

        assert out.shape == (batch_size, num_heads, head_dim)  # [한국어] 출력 형상 [1, 8, 64] 확인
        torch.testing.assert_close(out, ref, rtol=1e-4, atol=1e-5)
        # [한국어] 페이지드 구현과 레퍼런스 구현의 수치 동일성 검증 (rtol=상대오차 1e-4, atol=절대오차 1e-5)

    def test_single_sequence_multi_block(self) -> None:
        """Single sequence spanning multiple blocks."""
        # [한국어]
        # 핵심 시나리오: batch=1, 비연속 블록([5, 2, 7]), 10 토큰.
        # block_size=4이므로 10 토큰 = 2.5블록 → 3 블록 필요.
        # 블록 순서([5, 2, 7])가 물리 메모리에서 비연속적임을 검증:
        # OS 페이징처럼 논리 순서(블록 0, 1, 2)와 물리 위치(5, 2, 7)가 다를 수 있다.
        # page_attention_decode는 block_tables로 물리 블록을 올바르게 gather해야 한다.
        device = "cpu"  # [한국어] CPU 환경
        batch_size, num_heads, head_dim = 1, 8, 64  # [한국어] batch=1, 헤드=8, 차원=64
        num_kv_heads = 8  # [한국어] MHA
        block_size = 4  # [한국어] 블록당 4 토큰 (작게 설정해 멀티 블록 시나리오 생성)
        seqlen = 10  # 2.5 blocks → 3 blocks  # [한국어] 10 토큰: 블록 0(4개), 블록 1(4개), 블록 2(2개)

        q = torch.randn(batch_size, num_heads, head_dim, device=device)  # [한국어] 쿼리 [1, 8, 64]
        k_cont = torch.randn(batch_size, seqlen, num_kv_heads, head_dim, device=device)  # [한국어] 연속 Key [1, 10, 8, 64]
        v_cont = torch.randn(batch_size, seqlen, num_kv_heads, head_dim, device=device)  # [한국어] 연속 Value [1, 10, 8, 64]
        block_tables = torch.tensor([[5, 2, 7]], device=device)  # non-contiguous  # [한국어] 비연속 물리 블록: 논리 블록 0→물리 5, 1→물리 2, 2→물리 7 (단편화 시뮬레이션)
        context_lens = torch.tensor([seqlen], device=device)  # [한국어] 유효 토큰 수 = 10

        scale = 1.0 / (head_dim**0.5)  # [한국어] 스케일 = 1/sqrt(64)

        k_cache, v_cache = _build_kv_cache_from_contiguous(
            k_cont, v_cont, block_tables, block_size
        )
        # [한국어] k_cache[5, 0:4]=k_cont[0, 0:4], k_cache[2, 0:4]=k_cont[0, 4:8], k_cache[7, 0:2]=k_cont[0, 8:10]

        out = page_attention_decode(
            q, k_cache, v_cache, block_tables, context_lens, scale
        )
        # [한국어] 비연속 블록 [5,2,7]에서 gather해 어텐션 계산
        ref = _reference_decode_attention(q, k_cont, v_cont, context_lens, scale)
        # [한국어] 연속 텐서 기준 레퍼런스 계산

        torch.testing.assert_close(out, ref, rtol=1e-4, atol=1e-5)
        # [한국어] 비연속 블록에서도 레퍼런스와 동일한 결과가 나오는지 검증 (핵심 PagedAttention 정확성)

    def test_multi_sequence(self) -> None:
        """Multiple sequences with different block allocations."""
        # [한국어]
        # batch=3, 각 시퀀스 길이 [15, 8, 20], 비연속 블록 할당 시나리오.
        # 서로 다른 길이의 시퀀스가 각자 다른 물리 블록 집합을 가질 때
        # page_attention_decode가 배치 처리를 올바르게 수행하는지 검증.
        # block_tables의 -1 항목(시퀀스 1의 두 번째 블록 없음)은 무효 블록을 의미한다.
        device = "cpu"  # [한국어] CPU 환경
        batch_size, num_heads, head_dim = 3, 8, 64  # [한국어] batch=3, 헤드=8, 차원=64
        num_kv_heads = 8  # [한국어] MHA
        block_size = 8  # [한국어] 블록당 8 토큰
        seqlens = [15, 8, 20]  # [한국어] 각 시퀀스의 유효 토큰 수: 15, 8, 20 (최대=20=max_seqlen)

        q = torch.randn(batch_size, num_heads, head_dim, device=device)  # [한국어] 배치 쿼리 [3, 8, 64]
        max_seqlen = max(seqlens)  # [한국어] 패딩 기준 길이 = 20

        k_cont = torch.zeros(
            batch_size, max_seqlen, num_kv_heads, head_dim, device=device
        )
        # [한국어] 연속 Key [3, 20, 8, 64]: 0으로 초기화 후 유효 길이만 랜덤값으로 채움
        v_cont = torch.zeros(
            batch_size, max_seqlen, num_kv_heads, head_dim, device=device
        )
        # [한국어] 연속 Value [3, 20, 8, 64]
        for i, sl in enumerate(seqlens):  # [한국어] 각 시퀀스에 대해 유효 길이만큼 랜덤값 할당
            k_cont[i, :sl] = torch.randn(sl, num_kv_heads, head_dim)  # [한국어] k_cont[시퀀스_i, 0:sl]: 유효 토큰만 랜덤값 (나머지는 0 패딩)
            v_cont[i, :sl] = torch.randn(sl, num_kv_heads, head_dim)  # [한국어] v_cont[시퀀스_i, 0:sl]

        # Non-contiguous block table (physical blocks in reverse order)
        block_tables = torch.tensor(
            [
                [3, 1, 0],   # [한국어] 시퀀스 0 (15 토큰 = 2블록): 물리 블록 3(토큰 0-7), 1(토큰 8-14), 0(미사용)
                [2, -1, -1],  # [한국어] 시퀀스 1 (8 토큰 = 1블록): 물리 블록 2(토큰 0-7), -1(무효)
                [5, 4, 6],   # [한국어] 시퀀스 2 (20 토큰 = 3블록 정확히): 물리 블록 5(토큰 0-7), 4(토큰 8-15), 6(토큰 16-19)
            ],
            device=device,
        )
        context_lens = torch.tensor(seqlens, device=device)  # [한국어] 각 시퀀스의 유효 토큰 수 [15, 8, 20]
        scale = 1.0 / (head_dim**0.5)  # [한국어] 스케일 = 1/sqrt(64)

        k_cache, v_cache = _build_kv_cache_from_contiguous(
            k_cont, v_cont, block_tables, block_size
        )
        # [한국어] 연속 텐서 → 페이지드 캐시 변환 (시퀀스별로 다른 블록 집합에 산포)

        out = page_attention_decode(
            q, k_cache, v_cache, block_tables, context_lens, scale
        )
        # [한국어] 배치 내 3개 시퀀스 각각의 어텐션 계산
        ref = _reference_decode_attention(q, k_cont, v_cont, context_lens, scale)
        # [한국어] 레퍼런스 계산 (context_lens가 각 시퀀스의 패딩 마스크 역할)

        torch.testing.assert_close(out, ref, rtol=1e-4, atol=1e-5)
        # [한국어] 배치 내 모든 시퀀스에 대해 수치 동일성 검증

    def test_gqa(self) -> None:
        """Grouped-query attention: num_kv_heads < num_heads."""
        # [한국어]
        # GQA(Grouped-Query Attention) 시나리오: num_kv_heads=2, num_heads=8 (4:1 비율).
        # GQA에서 각 KV 헤드는 (num_heads/num_kv_heads)=4개의 쿼리 헤드와 매핑된다.
        # 이를 통해 KV 캐시 메모리를 num_heads 기준의 1/(num_heads/num_kv_heads)로 줄인다.
        # page_attention_decode는 내부에서 KV를 확장(repeat)하거나
        # 쿼리 헤드를 그룹별로 처리해야 한다.
        device = "cpu"  # [한국어] CPU 환경
        batch_size, num_heads, head_dim = 2, 8, 64  # [한국어] batch=2, 쿼리 헤드=8, 차원=64
        num_kv_heads = 2  # GQA: 4 query heads per KV head  # [한국어] KV 헤드=2 (쿼리 헤드 8개를 2개 KV 헤드로 처리; 각 KV 헤드 → 4 쿼리 헤드)
        block_size = 8  # [한국어] 블록당 8 토큰
        seqlens = [16, 10]  # [한국어] 시퀀스 0=16 토큰, 시퀀스 1=10 토큰

        q = torch.randn(batch_size, num_heads, head_dim, device=device)  # [한국어] 쿼리 [2, 8, 64]
        max_seqlen = max(seqlens)  # [한국어] 패딩 기준 = 16

        k_cont = torch.zeros(
            batch_size, max_seqlen, num_kv_heads, head_dim, device=device
        )
        # [한국어] 연속 Key [2, 16, 2, 64]: KV 헤드 수 = 2 (GQA)
        v_cont = torch.zeros(
            batch_size, max_seqlen, num_kv_heads, head_dim, device=device
        )
        # [한국어] 연속 Value [2, 16, 2, 64]
        for i, sl in enumerate(seqlens):  # [한국어] 유효 길이만 랜덤값 할당
            k_cont[i, :sl] = torch.randn(sl, num_kv_heads, head_dim)  # [한국어] k_cont[i, 0:sl]: 유효 KV 값
            v_cont[i, :sl] = torch.randn(sl, num_kv_heads, head_dim)  # [한국어] v_cont[i, 0:sl]

        block_tables = torch.tensor(
            [
                [0, 1],  # [한국어] 시퀀스 0 (16 토큰 = 2블록): 물리 블록 0(토큰 0-7), 1(토큰 8-15)
                [2, 3],  # [한국어] 시퀀스 1 (10 토큰 = 2블록): 물리 블록 2(토큰 0-7), 3(토큰 8-9)
            ],
            device=device,
        )
        context_lens = torch.tensor(seqlens, device=device)  # [한국어] 유효 토큰 수 [16, 10]
        scale = 1.0 / (head_dim**0.5)  # [한국어] 스케일 = 1/sqrt(64)

        k_cache, v_cache = _build_kv_cache_from_contiguous(
            k_cont, v_cont, block_tables, block_size
        )
        # [한국어] 페이지드 캐시 구성 (KV 헤드 수=2로 저장)

        out = page_attention_decode(
            q, k_cache, v_cache, block_tables, context_lens, scale
        )
        # [한국어] GQA 모드 Decode 어텐션 계산
        ref = _reference_decode_attention(q, k_cont, v_cont, context_lens, scale)
        # [한국어] 레퍼런스 (내부에서 repeat_interleave로 KV 헤드 확장)

        assert out.shape == (batch_size, num_heads, head_dim)  # [한국어] 출력 형상 [2, 8, 64]: GQA여도 출력 헤드 수는 num_heads=8
        torch.testing.assert_close(out, ref, rtol=1e-4, atol=1e-5)
        # [한국어] GQA 확장 처리가 레퍼런스와 동일한지 검증

    def test_varying_context_lengths(self) -> None:
        """Sequences with different context lengths, shared block table."""
        # [한국어]
        # batch=3, 각기 다른 context_lens=[4, 7, 3]인 시나리오.
        # block_size=4이므로: 4 토큰=1블록, 7 토큰=2블록, 3 토큰=1블록.
        # 이 테스트는 context_lens 기반 어텐션 마스킹이 배치 내 각 시퀀스에
        # 독립적으로 적용되는지 검증한다.
        # 시퀀스 1(7 토큰)의 block_tables 두 번째 항목(-1)은 블록 테이블 패딩.
        device = "cpu"  # [한국어] CPU 환경
        batch_size, num_heads, head_dim = 3, 4, 32  # [한국어] batch=3, 헤드=4, 차원=32 (더 작은 크기)
        num_kv_heads = 4  # [한국어] MHA
        block_size = 4  # [한국어] 블록당 4 토큰
        seqlens = [4, 7, 3]  # 1 block, 2 blocks, 1 block  # [한국어] 시퀀스별 유효 토큰 수: 4=1블록, 7=2블록(7=4+3), 3=1블록

        q = torch.randn(batch_size, num_heads, head_dim, device=device)  # [한국어] 쿼리 [3, 4, 32]
        max_seqlen = max(seqlens)  # [한국어] max_seqlen = 7 (가장 긴 시퀀스 기준)

        k_cont = torch.zeros(
            batch_size, max_seqlen, num_kv_heads, head_dim, device=device
        )
        # [한국어] 연속 Key [3, 7, 4, 32]
        v_cont = torch.zeros(
            batch_size, max_seqlen, num_kv_heads, head_dim, device=device
        )
        # [한국어] 연속 Value [3, 7, 4, 32]
        for i, sl in enumerate(seqlens):  # [한국어] 각 시퀀스의 유효 길이만 랜덤값 할당
            k_cont[i, :sl] = torch.randn(sl, num_kv_heads, head_dim)  # [한국어] 유효 토큰 위치만 값 설정
            v_cont[i, :sl] = torch.randn(sl, num_kv_heads, head_dim)  # [한국어] 유효 토큰 위치만 값 설정

        block_tables = torch.tensor(
            [
                [0, 1],   # [한국어] 시퀀스 0 (4 토큰): 물리 블록 0 사용 (4개 모두 채움), 1은 미사용(패딩)
                [2, 3],   # [한국어] 시퀀스 1 (7 토큰): 물리 블록 2(4개) + 3(3개)
                [4, -1],  # [한국어] 시퀀스 2 (3 토큰): 물리 블록 4만 사용, -1은 무효
            ],
            device=device,
        )
        context_lens = torch.tensor(seqlens, device=device)  # [한국어] 각 시퀀스의 유효 토큰 수 [4, 7, 3]
        scale = 1.0 / (head_dim**0.5)  # [한국어] 스케일 = 1/sqrt(32)

        k_cache, v_cache = _build_kv_cache_from_contiguous(
            k_cont, v_cont, block_tables, block_size
        )
        # [한국어] 페이지드 캐시 구성

        out = page_attention_decode(
            q, k_cache, v_cache, block_tables, context_lens, scale
        )
        # [한국어] 다양한 context_len으로 어텐션 계산 (마스킹 검증)
        ref = _reference_decode_attention(q, k_cont, v_cont, context_lens, scale)
        # [한국어] 레퍼런스 계산

        torch.testing.assert_close(out, ref, rtol=1e-4, atol=1e-5)
        # [한국어] 수치 동일성 검증: context_lens가 다른 배치에서도 마스킹이 올바른지 확인

    def test_output_shape(self) -> None:
        """Verify output tensor shape."""
        # [한국어]
        # page_attention_decode 출력 텐서의 형상과 dtype을 검증하는 테스트.
        # 기대 형상: [batch, num_heads, head_dim] — Decode 단계이므로 seqlen 차원 없음.
        # 기대 dtype: 입력 q와 동일한 dtype.
        # 이 테스트는 정확성이 아닌 출력 형식 계약(contract)을 검증한다.
        device = "cpu"  # [한국어] CPU 환경
        batch_size, num_heads, head_dim = 4, 8, 64  # [한국어] batch=4, 헤드=8, 차원=64
        num_kv_heads = 8  # [한국어] MHA
        block_size = 16  # [한국어] 블록당 16 토큰

        q = torch.randn(batch_size, num_heads, head_dim, device=device)  # [한국어] 쿼리 [4, 8, 64]
        k_cache = torch.randn(10, block_size, num_kv_heads, head_dim, device=device)  # [한국어] KV 캐시 K [10 블록, 16 슬롯, 8 헤드, 64 차원]
        v_cache = torch.randn(10, block_size, num_kv_heads, head_dim, device=device)  # [한국어] KV 캐시 V [10 블록, 16 슬롯, 8 헤드, 64 차원]
        block_tables = torch.zeros(batch_size, 2, dtype=torch.int32, device=device)  # [한국어] 블록 테이블 [4, 2]: 모두 0으로 초기화 (블록 0 참조)
        block_tables[:, 0] = torch.arange(batch_size)  # [한국어] 첫 번째 블록은 시퀀스 인덱스와 동일: [0,1,2,3]
        block_tables[:, 1] = -1  # [한국어] 두 번째 블록은 -1(무효): 각 시퀀스가 1 블록만 사용
        context_lens = torch.full((batch_size,), block_size, device=device)  # [한국어] 모든 시퀀스의 context_len = block_size = 16 (1 블록을 꽉 채운 경우)
        scale = 1.0 / (head_dim**0.5)  # [한국어] 스케일 = 1/sqrt(64)

        out = page_attention_decode(
            q, k_cache, v_cache, block_tables, context_lens, scale
        )
        # [한국어] Decode 어텐션 계산

        assert out.shape == (batch_size, num_heads, head_dim)  # [한국어] 출력 형상 [4, 8, 64] 확인: Decode 단계이므로 seqlen=1 차원은 없어야 함
        assert out.dtype == q.dtype  # [한국어] 출력 dtype이 입력 q의 dtype과 동일한지 확인 (dtype 보존 계약)

    def test_empty_cache_raises(self) -> None:
        """Empty KV cache should raise ValueError."""
        # [한국어]
        # 비어있는 KV 캐시(k_cache=[], v_cache=[])를 전달했을 때 ValueError가 발생하는지 검증.
        # page_attention_decode는 KV 캐시가 비어있으면 블록을 gather할 수 없으므로
        # 즉시 ValueError("empty")를 발생시켜야 한다.
        device = "cpu"  # [한국어] CPU 환경
        q = torch.randn(2, 8, 64, device=device)  # [한국어] 쿼리 [2, 8, 64]
        k_cache = torch.tensor([], device=device)  # [한국어] 빈 KV 캐시 K (shape=[] 1D 빈 텐서)
        v_cache = torch.tensor([], device=device)  # [한국어] 빈 KV 캐시 V
        block_tables = torch.zeros(2, 2, dtype=torch.int32, device=device)  # [한국어] 블록 테이블 [2, 2]
        context_lens = torch.tensor([8, 8], device=device)  # [한국어] context_lens [8, 8]
        scale = 0.125  # [한국어] 스케일 (1/8 = 1/sqrt(64))

        with pytest.raises(ValueError, match="empty"):  # [한국어] "empty" 메시지를 포함한 ValueError 기대
            page_attention_decode(
                q, k_cache, v_cache, block_tables, context_lens, scale
            )
            # [한국어] 빈 KV 캐시 전달 → ValueError 발생해야 함 (유효성 검사)

    def test_no_valid_blocks_raises(self) -> None:
        """All-negative block tables should raise RuntimeError."""
        # [한국어]
        # 모든 block_tables 항목이 -1인 경우(유효한 블록이 없음) RuntimeError가 발생하는지 검증.
        # context_lens가 8이지만 모든 블록 ID가 -1이므로 gather할 KV가 없다.
        # "No valid KV cache" 메시지와 함께 RuntimeError가 발생해야 한다.
        device = "cpu"  # [한국어] CPU 환경
        q = torch.randn(2, 8, 64, device=device)  # [한국어] 쿼리 [2, 8, 64]
        k_cache = torch.randn(4, 16, 8, 64, device=device)  # [한국어] 유효한 KV 캐시 (블록은 있지만 참조 안 됨)
        v_cache = torch.randn(4, 16, 8, 64, device=device)  # [한국어] KV 캐시 V
        block_tables = torch.full((2, 2), -1, dtype=torch.int32, device=device)  # [한국어] 모든 항목 -1: 유효 블록 없음
        context_lens = torch.tensor([8, 8], device=device)  # [한국어] context_lens [8, 8] (토큰은 있다고 주장하지만 블록이 없음)
        scale = 0.125  # [한국어] 스케일

        with pytest.raises(RuntimeError, match="No valid KV cache"):  # [한국어] "No valid KV cache" 메시지를 포함한 RuntimeError 기대
            page_attention_decode(
                q, k_cache, v_cache, block_tables, context_lens, scale
            )
            # [한국어] 모든 블록 ID가 -1 → gather 불가 → RuntimeError 발생해야 함

    def test_dtype_preservation(self) -> None:
        """Output dtype should match query dtype."""
        # [한국어]
        # 입력 dtype(float32, float64)에 따라 출력 dtype이 동일하게 보존되는지 검증.
        # page_attention_decode 내부 연산이 dtype을 암묵적으로 변환하지 않아야 한다.
        # float32와 float64 두 케이스를 루프로 검증한다.
        device = "cpu"  # [한국어] CPU 환경
        for dt in [torch.float32, torch.float64]:  # [한국어] float32, float64 두 dtype에 대해 반복 검증
            q = torch.randn(2, 4, 32, device=device, dtype=dt)  # [한국어] 쿼리 [2, 4, 32] — dtype=dt
            k_cache = torch.randn(4, 8, 4, 32, device=device, dtype=dt)  # [한국어] KV 캐시 K [4 블록, 8 슬롯, 4 헤드, 32 차원] — dtype=dt
            v_cache = torch.randn(4, 8, 4, 32, device=device, dtype=dt)  # [한국어] KV 캐시 V — dtype=dt
            block_tables = torch.tensor([[0, -1], [1, -1]], device=device)  # [한국어] 각 시퀀스 1 블록씩 사용 (int 타입, dtype 관계없음)
            context_lens = torch.tensor([8, 8], device=device)  # [한국어] context_lens [8, 8]
            scale = 1.0 / (32**0.5)  # [한국어] 스케일 = 1/sqrt(32)

            out = page_attention_decode(
                q, k_cache, v_cache, block_tables, context_lens, scale
            )
            # [한국어] dtype=dt로 어텐션 계산
            assert out.dtype == dt  # [한국어] 출력 dtype이 입력 q.dtype과 동일한지 확인 (float32→float32, float64→float64)

    def test_device_mismatch_tensors(self) -> None:
        """Context tensors on different device should be handled gracefully."""
        # This test only runs on CPU since we can't guarantee multi-device
        # [한국어]
        # block_tables와 context_lens가 명시적으로 CPU에 있을 때 올바르게 처리되는지 검증.
        # 멀티 디바이스 환경(CPU-GPU 혼재)의 엣지 케이스를 검증하지만,
        # 이 테스트는 CPU-only 환경에서만 실행되므로 실제 디바이스 불일치는 아니다.
        # page_attention_decode가 block_tables/context_lens를 int32로 처리하는지 확인.
        device = "cpu"  # [한국어] CPU 환경 (멀티 디바이스 보장 불가)
        q = torch.randn(1, 4, 32, device=device)  # [한국어] 쿼리 [1, 4, 32]
        # Create block_tables and context_lens on CPU explicitly
        block_tables = torch.tensor([[0]], dtype=torch.int32)  # [한국어] block_tables CPU에 명시적 배치 (device 파라미터 없음 → 기본 CPU)
        context_lens = torch.tensor([8], dtype=torch.int32)  # [한국어] context_lens CPU에 명시적 배치 (int32 타입)

        k_cache = torch.randn(4, 8, 4, 32, device=device)  # [한국어] KV 캐시 K CPU에 있음
        v_cache = torch.randn(4, 8, 4, 32, device=device)  # [한국어] KV 캐시 V CPU에 있음
        scale = 1.0 / (32**0.5)  # [한국어] 스케일 = 1/sqrt(32)

        out = page_attention_decode(
            q, k_cache, v_cache, block_tables, context_lens, scale
        )
        # [한국어] 모든 텐서가 CPU에 있으므로 정상 실행되어야 함 (명시적 dtype=int32 전달 검증)
        assert out.shape == (1, 4, 32)  # [한국어] 출력 형상 [1, 4, 32] 확인 (예외 없이 계산 완료)
