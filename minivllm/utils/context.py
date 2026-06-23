# [한국어] 추론 컨텍스트 관리 모듈 (context.py)
#
# === 파일의 역할 ===
# 이 파일은 LLM 추론의 각 스텝(Prefill 또는 Decode)에서 Attention 레이어가
# 필요로 하는 메타데이터를 스레드·코루틴 안전하게 전달하는 컨텍스트 관리자를 제공한다.
# Python 표준 라이브러리 `contextvars.ContextVar`를 사용하므로, asyncio 코루틴과
# 멀티스레드 환경 모두에서 각 실행 흐름이 독립적인 컨텍스트를 갖는다.
# 전역 변수 없이 순수 함수 인터페이스(set/get/reset)만으로 Attention 레이어에
# 슬롯 매핑·블록 테이블·누적 시퀀스 길이 등을 주입한다.
#
# === 전체 아키텍처에서의 위치 ===
# 호출 체인:
#   InferenceExecutor.prepare_prefill() / prepare_decode()
#     → set_context(is_prefill, slot_mapping, block_tables, cum_seqlens, ...)
#     → model.forward()
#         └─ Attention.forward()
#               └─ get_context()   ← 이 파일이 제공하는 인터페이스
#     → reset_context()
#
# 실행 컨텍스트: Rank 0 메인 프로세스 또는 Rank>0 worker 프로세스의
# forward() 실행 스레드. torch.multiprocessing.spawn으로 생성된 각 프로세스가
# 독립적인 ContextVar 공간을 갖는다.
#
# === 타 모듈과의 연결 ===
# 설정자(writer): `engine/inference_executor.py` — forward 직전에 set_context() 호출,
#   forward 직후에 reset_context() 호출한다.
# 읽는 자(reader): `models/layers/attention.py` — Attention.forward()에서 get_context()를
#   호출하여 is_prefill 분기, slot_mapping으로 KV 저장, block_tables로 KV 조회를 수행.
# 공유 자료구조: Context 데이터클래스. torch.Tensor 필드들은 GPU(디바이스) 메모리에
#   상주하며, ContextVar는 파이썬 객체 참조만 보관한다.
#
# === 주요 함수/구조체 요약 ===
# Context         : Prefill/Decode 한 스텝의 추론 메타데이터 컨테이너 (dataclass)
# _CONTEXT_VAR    : 스레드·코루틴 격리를 보장하는 ContextVar 싱글턴
# set_context()   : forward 직전 InferenceExecutor가 호출해 컨텍스트를 세팅
# get_context()   : Attention 레이어가 호출해 현재 스텝 메타데이터를 취득
# reset_context() : forward 직후 InferenceExecutor가 호출해 컨텍스트를 초기화

"""Context management for inference parameters.

This module provides a thread-safe context object that stores inference-related
parameters (such as KV cache mappings and sequence information) that need
to be accessible across different parts of the inference pipeline.

The module uses contextvars for thread-safe context management, ensuring that
each thread or async task has its own independent context state.

Typical usage:
    >>> from minivllm.utils.context import set_context, get_context
    >>>
    >>> # Set context before inference
    >>> set_context(is_prefill=True, max_seqlen_q=128)
    >>>
    >>> # Get context during inference
    >>> ctx = get_context()
    >>> print(ctx.is_prefill)  # True
    >>>
    >>> # Reset context after inference
    >>> reset_context()
"""

from contextvars import ContextVar  # [한국어] PEP 567 — 스레드·코루틴마다 독립 값을 갖는 컨텍스트 변수
from dataclasses import dataclass  # [한국어] 보일러플레이트 없이 불변·가변 데이터 컨테이너를 정의

import torch  # [한국어] 텐서 타입 힌트 및 GPU 텐서 참조를 위해 임포트


@dataclass
class Context:
    """Context information for model inference.

    This dataclass stores inference parameters that are set up during
    the prefill or decode phase and used by model layers during forward pass.

    Attributes:
        is_prefill: Whether currently in prefill (True) or decode (False) phase.
        max_seqlen_q: Maximum query sequence length in current batch.
        max_seqlen_k: Maximum key sequence length in current batch.
        cum_seqlens_q: Cumulative sequence lengths for queries in prefill.
            Shape: [batch_size + 1]. None for decode phase.
        cum_seqlens_k: Cumulative sequence lengths for keys in prefill.
            Shape: [batch_size + 1]. None for decode phase.
        slot_mapping: Mapping from token positions to KV cache slots.
            Shape: [num_tokens] for prefill or
            [batch_size] for decode.
        context_lens: Length of context (prompt + cached) for each sequence.
            Shape: [batch_size]. None for prefill phase.
        block_tables: Block table for each sequence in batch.
            Shape: [batch_size, max_blocks]. Maps to physical KV cache blocks.
    """

    # [한국어] 현재 스텝이 Prefill(True)인지 Decode(False)인지 구분하는 플래그.
    # 설정자: InferenceExecutor.prepare_prefill()은 True, prepare_decode()는 False로 세팅.
    # 읽는 자: Attention.forward()에서 is_prefill 분기로 두 가지 FlashAttention 커널을 선택:
    #   - Prefill: flash_attn_varlen_func (가변 길이 배치 처리)
    #   - Decode : flash_attn_with_kvcache (KV 캐시 조회 + 단일 토큰 어텐션)
    # 값 범위: True(Prefill 단계) 또는 False(Decode 단계)
    # 동기화: ContextVar 격리로 스레드 간 간섭 없음.
    is_prefill: bool = False

    # [한국어] 현재 배치에서 쿼리(Q) 시퀀스의 최대 길이 (토큰 수).
    # 설정자: InferenceExecutor가 배치를 구성할 때 max(seqlen for seq in batch)로 계산.
    # 읽는 자: flash_attn_varlen_func의 max_seqlen_q 파라미터로 전달됨.
    # 값 범위: 1 이상의 정수. Prefill에서는 프롬프트 최대 길이, Decode에서는 항상 1.
    # 동기화: 불변 값이므로 별도 락 불필요.
    max_seqlen_q: int = 0

    # [한국어] 현재 배치에서 키(K) 시퀀스의 최대 길이 (토큰 수).
    # Prefill에서는 max_seqlen_q와 같고, Decode에서는 가장 긴 컨텍스트 길이가 된다.
    # 설정자: InferenceExecutor가 배치 구성 시 max(context_len for seq in batch)로 계산.
    # 읽는 자: flash_attn_varlen_func의 max_seqlen_k 파라미터로 전달됨.
    # 값 범위: 1 이상. Decode 시에는 프롬프트+생성 토큰을 합산한 컨텍스트 길이.
    # 동기화: 불변 값이므로 별도 락 불필요.
    max_seqlen_k: int = 0

    # [한국어] Prefill 배치의 쿼리(Q) 누적 시퀀스 길이 텐서 (FlashAttention varlen 형식).
    # 형상: [batch_size + 1], dtype=torch.int32, 디바이스: GPU(CUDA/NPU 등).
    # 예시: 3개 시퀀스가 [5, 8, 3] 토큰이면 cum_seqlens_q = [0, 5, 13, 16].
    # 설정자: InferenceExecutor.prepare_prefill()이 torch.cumsum으로 생성.
    # 읽는 자: flash_attn_varlen_func의 cu_seqlens_q 파라미터로 전달 —
    #   FlashAttention 커널이 packed 텐서를 시퀀스별로 분리하는 데 사용.
    # 값 범위: 단조 증가하는 [0 .. total_tokens] 정수 배열. Decode 시 None.
    # 동기화: forward() 내에서 읽기 전용으로만 접근되므로 락 불필요.
    cum_seqlens_q: torch.Tensor | None = None

    # [한국어] Prefill 배치의 키(K) 누적 시퀀스 길이 텐서.
    # 구조는 cum_seqlens_q와 동일하나, K는 캐시된 토큰 포함 전체 컨텍스트 길이를 기준으로 한다.
    # 프리픽스 캐시 히트가 없는 일반 Prefill에서는 cum_seqlens_q와 동일한 값.
    # 설정자: InferenceExecutor.prepare_prefill().
    # 읽는 자: flash_attn_varlen_func의 cu_seqlens_k 파라미터.
    # 값 범위: 단조 증가. Decode 시 None.
    # 동기화: forward() 내 읽기 전용, 락 불필요.
    cum_seqlens_k: torch.Tensor | None = None

    # [한국어] 각 토큰이 저장될 KV 캐시 물리 슬롯 인덱스 텐서.
    # 형상: [num_tokens] (Prefill) 또는 [batch_size] (Decode).
    # dtype: torch.int64 (long), 디바이스: GPU.
    # 슬롯 계산식: slot = block_id * kvcache_block_size + offset_within_block.
    #   예시: block_id=3, block_size=64, offset=7 → slot=199.
    # 설정자: InferenceExecutor가 각 시퀀스의 block_table과 현재 토큰 오프셋으로 계산.
    # 읽는 자: Attention.forward()에서 KV 캐시 tensor[slot_mapping] 인덱싱으로 K,V 저장.
    # 값 범위: [0, num_kvcache_blocks * kvcache_block_size) — 물리 KV 캐시 총 슬롯 수 미만.
    # 동기화: forward() 내 읽기 전용, 락 불필요.
    slot_mapping: torch.Tensor | None = None

    # [한국어] Decode 단계에서 각 시퀀스의 현재 컨텍스트 길이 (프롬프트 + 생성 토큰 수).
    # 형상: [batch_size], dtype=torch.int32, 디바이스: GPU.
    # 설정자: InferenceExecutor.prepare_decode()가 seq.num_generated_tokens + seq.num_prompt_tokens로 계산.
    # 읽는 자: flash_attn_with_kvcache의 cache_seqlens 파라미터 —
    #   각 시퀀스가 KV 캐시에서 몇 토큰까지 유효한지 커널에 알린다.
    # 값 범위: [1, max_model_len]. Prefill 시 None (K 길이는 cum_seqlens_k로 전달).
    # 동기화: forward() 내 읽기 전용, 락 불필요.
    context_lens: torch.Tensor | None = None

    # [한국어] Decode 단계에서 각 시퀀스가 점유한 KV 캐시 블록 ID 테이블.
    # 형상: [batch_size, max_blocks_per_seq], dtype=torch.int32, 디바이스: GPU.
    # max_blocks_per_seq = ceil(max_model_len / kvcache_block_size).
    # 설정자: InferenceExecutor.prepare_decode()가 seq.block_table(물리 블록 ID 목록)을
    #   패딩하여 2D 텐서로 만들어 전달.
    # 읽는 자: flash_attn_with_kvcache가 page-table처럼 물리 블록을 찾는 데 사용.
    #   예시: block_tables[seq_idx][block_idx] = 물리 블록 번호.
    # 값 범위: [0, num_kvcache_blocks). 사용하지 않는 패딩 위치는 0.
    # 동기화: forward() 내 읽기 전용, 락 불필요.
    block_tables: torch.Tensor | None = None


# [한국어] 추론 컨텍스트를 보관하는 ContextVar 싱글턴.
# PEP 567의 contextvars.ContextVar는 스레드 격리(threading.local과 유사)에 더해
# asyncio 코루틴별 격리도 보장한다 — 멀티스레드 TP worker와 async 서버 모두 안전.
# 초기값 None: set_context() 호출 전 get_context()를 호출하면 기본 Context()가 반환됨.
# Thread-safe context variable
# Using ContextVar ensures each thread/task has its own context instance
_CONTEXT_VAR: ContextVar[Context | None] = ContextVar("inference_context", default=None)


def get_context() -> Context:
    """Get the current thread-local inference context.

    This function is thread-safe and returns the context for the current
    execution context (thread or async task).

    Returns:
        The current Context object containing inference parameters.

    Note:
        This function will never return None. If no context has been set,
        it returns a default Context with all fields set to their default values.
    """
    # [한국어] ContextVar에서 현재 실행 컨텍스트(스레드/코루틴)의 값을 가져옴.
    # 다른 스레드(예: TP worker 프로세스의 다른 스레드)의 값과는 독립적.
    ctx = _CONTEXT_VAR.get()
    # [한국어] set_context() 호출 전이거나 reset_context() 직후면 None일 수 있음.
    # 이 경우 모든 필드가 기본값인 Context()를 반환해 호출자가 None 체크를 생략할 수 있게 함.
    if ctx is None:
        # [한국어] 기본 Context는 is_prefill=False, 모든 텐서 필드 None인 빈 컨텍스트.
        ctx = Context()
    return ctx  # [한국어] 현재 스텝의 추론 메타데이터 반환 (Attention 레이어가 소비)


def set_context(
    is_prefill: bool,
    max_seqlen_q: int = 0,
    max_seqlen_k: int = 0,
    cum_seqlens_q: torch.Tensor | None = None,
    cum_seqlens_k: torch.Tensor | None = None,
    slot_mapping: torch.Tensor | None = None,
    context_lens: torch.Tensor | None = None,
    block_tables: torch.Tensor | None = None,
) -> None:
    """Set the thread-local inference context.

    Updates the context for the current execution context with new values.
    This is typically called before model inference to set up the attention
    parameters. This function is thread-safe.

    Args:
        is_prefill: Whether in prefill or decode phase.
        max_seqlen_q: Maximum query sequence length.
        max_seqlen_k: Maximum key sequence length.
        cum_seqlens_q: Cumulative query sequence lengths.
        cum_seqlens_k: Cumulative key sequence lengths.
        slot_mapping: KV cache slot mapping.
        context_lens: Context lengths for each sequence.
        block_tables: Block tables for KV cache.

    Note:
        This function is thread-safe and only affects the context in the
        current thread or async task. Other threads will have their own
        independent context.
    """
    # [한국어] 파라미터로 받은 메타데이터로 새 Context 인스턴스를 생성.
    # dataclass이므로 필드 누락 없이 정확하게 초기화됨.
    # 호출자(InferenceExecutor)는 Prefill/Decode에 맞게 관련 텐서만 채우고 나머지는 None으로 둠.
    ctx = Context(
        is_prefill=is_prefill,          # [한국어] Prefill(True) / Decode(False) 단계 구분
        max_seqlen_q=max_seqlen_q,      # [한국어] FlashAttention 커널의 max_seqlen_q 파라미터
        max_seqlen_k=max_seqlen_k,      # [한국어] FlashAttention 커널의 max_seqlen_k 파라미터
        cum_seqlens_q=cum_seqlens_q,    # [한국어] Prefill 전용: 쿼리 누적 시퀀스 길이 [B+1]
        cum_seqlens_k=cum_seqlens_k,    # [한국어] Prefill 전용: 키 누적 시퀀스 길이 [B+1]
        slot_mapping=slot_mapping,      # [한국어] KV 캐시 물리 슬롯 인덱스 [num_tokens]
        context_lens=context_lens,      # [한국어] Decode 전용: 각 시퀀스 컨텍스트 길이 [B]
        block_tables=block_tables,      # [한국어] Decode 전용: 물리 블록 ID 테이블 [B, max_blocks]
    )
    # [한국어] ContextVar에 새 Context를 설정 — 현재 스레드/코루틴의 컨텍스트만 갱신.
    # 다른 스레드는 영향받지 않아 멀티프로세스 TP 환경에서 안전하다.
    _CONTEXT_VAR.set(ctx)


def reset_context() -> None:
    """Reset the thread-local inference context to default state.

    Clears all context parameters, typically done after each inference step
    to avoid stale data affecting the next step. This function is thread-safe.

    Note:
        This function is thread-safe and only affects the context in the
        current thread or async task. Other threads will maintain their
        own context state.
    """
    # [한국어] 모든 필드가 기본값인 빈 Context를 세팅해 이전 스텝의 텐서 참조를 해제.
    # 텐서 참조 해제 → 파이썬 GC가 GPU 메모리를 회수할 수 있게 됨.
    # (PyTorch는 ref_count=0이 되면 CUDA 메모리를 캐시 풀에 반환)
    # InferenceExecutor가 model.forward() 직후 이 함수를 호출해 stale 데이터 접근을 방지.
    _CONTEXT_VAR.set(Context())  # [한국어] 기본 Context()로 교체 — is_prefill=False, 텐서 전부 None
