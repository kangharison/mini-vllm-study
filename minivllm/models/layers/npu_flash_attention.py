# [한국어] Ascend NPU 전용 FlashAttention 래퍼 (npu_flash_attention.py)
#
# === 파일의 역할 ===
# 이 파일은 화웨이 Ascend NPU에서 FlashAttention을 수행하기 위한 래퍼 모듈이다.
# torch_npu 패키지가 제공하는 npu_fusion_attention() 커널을 사용해
# CUDA FlashAttention(flash_attn 패키지)과 동일한 인터페이스를 NPU에서 구현한다.
# CUDA와 달리 NPU는 BNSD(Batch, Num_heads, Seq, Dim_head) 레이아웃을 요구하므로,
# 표준 BSND 입력을 받아 내부에서 형상 변환 없이 input_layout 파라미터로 전달한다.
# Prefill에서는 causal 마스크를 적용해 미래 토큰을 차단하고,
# Decode에서는 causal=False로 전체 캐시를 attend한다.
#
# === 전체 아키텍처에서의 위치 ===
# attention_backend.py가 실행 환경을 감지해 NPU이면 이 파일의 npu_flash_attn_func()를 호출한다:
#   AttentionBackend.forward() → (NPU 환경 감지) → npu_flash_attn_func()
# Prefill 단계: causal=True → 상삼각 마스크로 미래 토큰 차단
# Decode 단계: causal=False → 전체 KV 캐시에 어텐션
# 실행 컨텍스트: 모든 TP rank의 model.forward() 내부 — NPU worker 프로세스.
# CUDA Graph는 NPU에서 지원되지 않으므로 이 경로는 eager 모드로만 동작한다.
#
# === 타 모듈과의 연결 ===
# - 의존: torch_npu.npu_fusion_attention (Ascend NPU 전용 융합 커널)
#         utils/device.py의 is_torch_npu_available() (NPU 가용성 감지)
# - 호출자: models/layers/attention_backend.py의 AttentionBackend.forward()
# - 어텐션 마스크: get_attn_mask_npu()에서 생성하고 ATTN_MASK_NPU_CACHE에 캐싱
# - 환경 변수: NPU_FA2_SPARSE_MODE=2(top-left causal)/3(down-right causal, 기본값)
#              Ascend NPU FlashAttention2의 causal 마스크 정렬 방식을 제어
# - 데이터 흐름: Q/K/V 텐서 → npu_fusion_attention() → 어텐션 출력 텐서
#
# === 주요 함수/구조체 요약 ===
# - get_attn_mask_npu():          2의 거듭제곱 크기로 반올림한 상삼각 causal 마스크 생성·캐싱
# - is_npu_fa2_top_left_aligned_causal_mask(): 현재 SPARSE_MODE 설정 확인
# - npu_flash_attn_func():        npu_fusion_attention() 래퍼 — causal 여부에 따라 마스크 적용
# - ATTN_MASK_NPU_CACHE:          디바이스별 마스크 텐서 캐시 (반복 생성 오버헤드 제거)
# - SPARSE_MODE:                  NPU_FA2_SPARSE_MODE 환경 변수로 제어하는 causal 마스크 정렬 모드

import math   # [한국어] softmax_scale의 기본값(1/sqrt(head_dim)) 계산에 사용
import os     # [한국어] NPU_FA2_SPARSE_MODE 환경 변수 읽기에 사용
from typing import Any  # [한국어] npu_flash_attn_func의 **kwargs 타입 힌트에 사용

import torch  # [한국어] 텐서 연산 및 디바이스 추상화 — triu/ones 등 마스크 생성에 사용
from torch import Tensor  # [한국어] 타입 힌트에서 torch.Tensor를 Tensor로 간결하게 사용

from minivllm.utils.device import is_torch_npu_available
# [한국어] utils/device.py의 NPU 가용성 감지 함수 — torch_npu가 설치되었는지 확인
# NPU 미설치 환경에서 torch_npu 임포트를 시도하면 ImportError가 발생하므로 이 가드가 필요

if is_torch_npu_available():
    # [한국어] NPU가 가용한 경우에만 torch_npu 임포트 시도
    # is_torch_npu_available()이 False이면 이 블록 전체를 건너뜀 (CPU/CUDA 환경에서의 ImportError 방지)
    try:
        from torch_npu import npu_fusion_attention
        # [한국어] Ascend NPU 전용 융합 어텐션 커널 임포트
        # npu_fusion_attention(q, k, v, head_num, input_layout, ...) 형태로 호출
    except ImportError:
        # [한국어] torch_npu가 설치되어 있지 않거나 손상된 경우 — None으로 설정해 런타임 에러로 지연
        npu_fusion_attention = None

# FlashAttention2 is supported on Ascend NPU with down-right aligned causal mask by default.
# Set environment variable `NPU_FA2_SPARSE_MODE` to 2 when using top-left aligned causal mask.
# [한국어] NPU FlashAttention2의 causal 마스크 정렬 모드 상수 정의
# Top-left aligned (mode=2): 표준 시퀀스 패킷(i < j → 마스킹) — 각 쿼리가 자신의 위치 이전만 attend
# Down-right aligned (mode=3, 기본값): 시퀀스 패킹(packed sequences)에 유리한 정렬 방식
# 두 모드의 차이는 가변 길이 시퀀스 패킹 시 마스크 경계가 어느 방향을 기준으로 하는지에 있음
TOP_LEFT_ALIGNED_CAUSAL_MASK_MODE = 2    # [한국어] 좌상단 정렬 causal 마스크 (표준, mode=2)
DOWN_RIGHT_ALIGNED_CAUSAL_MASK_MODE = 3  # [한국어] 우하단 정렬 causal 마스크 (NPU 기본값, mode=3)

# [한국어] NPU_FA2_SPARSE_MODE 환경 변수에서 sparse mode 값 읽기
# 기본값: DOWN_RIGHT_ALIGNED_CAUSAL_MASK_MODE=3
# 사용자가 top-left causal mask를 원할 때: NPU_FA2_SPARSE_MODE=2 환경 변수 설정
SPARSE_MODE = int(
    os.getenv("NPU_FA2_SPARSE_MODE", default=str(DOWN_RIGHT_ALIGNED_CAUSAL_MASK_MODE))
)
if SPARSE_MODE not in [
    TOP_LEFT_ALIGNED_CAUSAL_MASK_MODE,
    DOWN_RIGHT_ALIGNED_CAUSAL_MASK_MODE,
]:
    # [한국어] 허용된 값(2 또는 3) 이외의 값이 설정된 경우 즉시 예외 발생
    # 잘못된 sparse mode로 NPU 커널이 호출되면 하드웨어 오류로 디버깅이 어려우므로 조기 검증
    raise ValueError(
        "Environment variable `NPU_FA2_SPARSE_MODE` can only be set as 2 (top-left aligned causal mask) "
        "or 3 (down-right aligned causal mask)."
    )

# [한국어] 디바이스별 causal 어텐션 마스크 캐시
# key: torch.device (NPU 디바이스 객체), value: 상삼각 True 마스크 텐서
# 매 Prefill 스텝마다 마스크를 새로 생성하면 오버헤드가 크므로 디바이스당 한 번만 생성해 재사용
ATTN_MASK_NPU_CACHE: dict[torch.device, Tensor] = {}


def get_attn_mask_npu(device: torch.device, size: int = 2048) -> Tensor:
    """Get or create attention mask for the specified device and size.

    Caches masks rounded up to powers of 2 for efficient reuse across
    varying sequence lengths.
    """
    # [한국어]
    # get_attn_mask_npu - NPU FlashAttention용 causal 어텐션 마스크 생성·캐싱.
    #
    # @device: 마스크를 생성할 NPU 디바이스 — 마스크를 동일 디바이스에 배치해야 커널 입력 가능
    # @size:   필요한 시퀀스 길이 (요청된 크기 이상의 2의 거듭제곱으로 반올림)
    # @return: shape (size, size)의 Bool 상삼각 마스크 텐서 (True=마스킹될 위치)
    #          triu(diagonal=1): (i, j) where j > i → True (미래 토큰 차단)
    #
    # 캐싱 전략: 2의 거듭제곱(2048, 4096, 8192, ...)으로 반올림해 생성
    # → 시퀀스 길이가 조금씩 달라도 같은 마스크를 재사용할 수 있어 캐시 히트율 향상
    # → ATTN_MASK_NPU_CACHE[device]에 최대 크기 마스크를 저장하고 슬라이싱으로 반환
    #
    # 호출 체인: npu_flash_attn_func() (causal=True일 때) → [이 함수] → ATTN_MASK_NPU_CACHE 조회/갱신

    if device not in ATTN_MASK_NPU_CACHE or ATTN_MASK_NPU_CACHE[device].size(0) < size:
        # [한국어] 캐시 미스 또는 캐시된 마스크가 요청 크기보다 작은 경우 새로 생성
        # size < 2048이면 2048로 최소 크기 보장 — 작은 시퀀스에서도 캐시 재사용 가능
        new_size = max(size, 2048)
        # Round up to next power of 2 for better cache hit rate
        # [한국어] 2의 거듭제곱으로 반올림: (new_size - 1).bit_length()는 ceil(log2(new_size))와 동일
        # 예) size=3000 → max(3000, 2048)=3000 → bit_length(2999)=12 → 1<<12=4096
        # 이렇게 하면 2049~4096 범위의 모든 요청이 4096 마스크를 재사용
        new_size = 1 << (new_size - 1).bit_length()

        # [한국어] 상삼각 True 마스크 생성: diagonal=1로 대각선 위쪽만 True
        # torch.triu(M, diagonal=1): (i, j) where j > i 위치가 True
        # True 위치 = 미래 토큰(j > i) → npu_fusion_attention이 이 위치를 -inf로 마스킹
        # shape: (new_size, new_size), dtype: bool, device: 해당 NPU 디바이스
        mask = torch.triu(
            torch.ones((new_size, new_size), dtype=torch.bool, device=device),
            diagonal=1,
        )
        # [한국어] 디바이스별 캐시에 저장 (덮어쓰기) — 다음 호출에서 재사용
        ATTN_MASK_NPU_CACHE[device] = mask

    # [한국어] 캐시된 마스크에서 요청한 크기만큼 슬라이싱해 반환
    # 캐시된 마스크가 요청 크기보다 크면 앞부분만 잘라 반환 → 별도 할당 불필요
    return ATTN_MASK_NPU_CACHE[device][:size, :size]


def is_npu_fa2_top_left_aligned_causal_mask() -> bool:
    """Check if NPU FlashAttention2 uses top-left aligned causal mask.

    Returns:
        True if configured for top-left alignment, False otherwise.
    """
    # [한국어]
    # is_npu_fa2_top_left_aligned_causal_mask - 현재 NPU FlashAttention2가 top-left causal 마스크를 사용하는지 확인.
    #
    # @return: NPU 가용 AND SPARSE_MODE==2이면 True, 그 외 False
    #          NPU 미설치 환경에서는 항상 False 반환
    #
    # 이 함수는 attention_backend.py에서 시퀀스 패킹(Prefill) 시 마스크 정렬 방식을
    # 결정하는 데 사용된다. top-left(mode=2) vs down-right(mode=3)에 따라
    # cu_seqlens의 배치 방식이 달라질 수 있다.
    #
    # 호출 체인: AttentionBackend.__init__() 또는 forward() → [이 함수] → SPARSE_MODE 상수 확인
    return (
        SPARSE_MODE == TOP_LEFT_ALIGNED_CAUSAL_MASK_MODE  # [한국어] SPARSE_MODE가 top-left(2)이고
        if is_torch_npu_available()                        # [한국어] NPU가 실제로 사용 가능한 경우에만
        else False                                         # [한국어] NPU 미가용 시 항상 False
    )


def npu_flash_attn_func(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    dropout_p: float = 0.0,
    softmax_scale: float | None = None,
    causal: bool = False,
    input_layout: str = "BSND",
    **kwargs: Any,
) -> Tensor:
    """Execute NPU FlashAttention function.

    Args:
        q: Query tensor
        k: Key tensor
        v: Value tensor
        dropout_p: Dropout probability
        softmax_scale: Scaling factor for softmax
        causal: Whether to apply causal masking
        input_layout: Data layout ("BSND" or "BNSD")
        **kwargs: Additional arguments

    Returns:
        Output tensor from attention computation
    """
    # [한국어]
    # npu_flash_attn_func - Ascend NPU에서 FlashAttention을 실행하는 래퍼 함수.
    #
    # @q:             Query 텐서
    #                 BSND 레이아웃: (Batch, Seq, Num_heads, Dim_head)
    #                 BNSD 레이아웃: (Batch, Num_heads, Seq, Dim_head)
    #                 레이아웃은 input_layout 파라미터로 지정 (기본값: "BSND")
    # @k:             Key 텐서 (q와 동일 레이아웃)
    # @v:             Value 텐서 (q와 동일 레이아웃)
    # @dropout_p:     드롭아웃 확률 (추론 시 0.0, 학습 시에만 의미 있음)
    # @softmax_scale: softmax 스케일 팩터 — None이면 1/sqrt(head_dim)으로 자동 계산
    # @causal:        인과(causal) 마스크 적용 여부
    #                 True  → Prefill 단계: 미래 토큰을 보지 못하도록 상삼각 마스크 적용
    #                 False → Decode 단계: 전체 KV 캐시에 attend (이미 과거 토큰만 있음)
    # @input_layout:  텐서 레이아웃 문자열 ("BSND" 또는 "BNSD")
    #                 NPU는 BNSD를 요구하는 경우가 있어 attention_backend.py에서 미리 변환 후 전달
    # @**kwargs:      npu_fusion_attention에 전달할 추가 파라미터 (사용 안 됨, 호환성용)
    # @return:        어텐션 출력 텐서 (q와 동일 레이아웃 및 shape)
    #
    # 동작 과정:
    #   1. npu_fusion_attention 가용성 확인
    #   2. dropout keep_prob 계산 (추론 시 1.0)
    #   3. softmax_scale 기본값 계산 (1/sqrt(head_dim))
    #   4. head_num 추출 (input_layout에 따라 다른 축에서 추출)
    #   5. causal=False: 마스크 없이 npu_fusion_attention 호출
    #      causal=True:  get_attn_mask_npu()로 상삼각 마스크 획득 후 호출
    #
    # 호출 체인: AttentionBackend.forward() → [이 함수] → npu_fusion_attention() (torch_npu 커널)

    if npu_fusion_attention is None:
        # [한국어] torch_npu 임포트가 실패한 상태에서 이 함수를 호출한 경우 — 런타임 에러
        # is_torch_npu_available() True이지만 임포트 실패 시 발생 가능
        raise RuntimeError("torch_npu is not available or failed to import")

    # [한국어] 드롭아웃 keep_prob 계산: npu_fusion_attention은 dropout_p가 아닌 keep_prob(=1-p)을 인자로 받음
    # 추론(inference) 시 dropout_p=0.0이므로 keep_prob=1.0 (드롭아웃 비활성)
    keep_prob = 1.0 - dropout_p

    if softmax_scale is None:
        # [한국어] softmax_scale 기본값: 1/sqrt(head_dim)
        # 어텐션 점수 Q@K.T는 head_dim에 비례해 분산이 커지므로 스케일링으로 softmax 안정화
        # q.shape[-1]: BSND에서는 D(Dim_head), BNSD에서도 마지막 축이 D이므로 동일
        softmax_scale = 1.0 / math.sqrt(q.shape[-1])

    # [한국어] 레이아웃에 따라 head_num(어텐션 헤드 수) 추출
    # BSND: (Batch, Seq, Num_heads, Dim_head) → dim=2가 Num_heads
    # BNSD: (Batch, Num_heads, Seq, Dim_head) → dim=1이 Num_heads
    # npu_fusion_attention은 head_num을 별도 인자로 요구 (레이아웃과 독립적으로 전달)
    head_num = q.shape[2] if input_layout == "BSND" else q.shape[1]

    if not causal:
        # [한국어] Decode 단계 또는 bidirectional 어텐션: causal 마스크 없이 호출
        # Decode에서는 KV 캐시에 이미 과거 토큰만 있으므로 causal 마스크가 불필요
        # npu_fusion_attention 반환값은 튜플 (output, softmax_lse, ...) — [0]으로 어텐션 출력만 추출
        output = npu_fusion_attention(
            q, k, v, head_num, input_layout, keep_prob=keep_prob, scale=softmax_scale
        )[0]
    else:
        # [한국어] Prefill 단계: causal 마스크로 미래 토큰을 차단
        # causal=True: 각 쿼리 토큰이 자신과 그 이전 토큰만 attend 가능 (자기회귀 생성 특성)
        # seq_len: BSND→q.shape[1](S축), BNSD→q.shape[2](S축) — 마스크 크기 결정
        seq_len = q.shape[1] if input_layout == "BSND" else q.shape[2]
        # [한국어] 해당 시퀀스 길이에 맞는 causal 마스크 획득 (캐시에서 조회 또는 생성)
        # attn_mask_npu: shape (seq_len, seq_len), True=마스킹될 위치(미래 토큰)
        attn_mask_npu = get_attn_mask_npu(q.device, size=seq_len)
        # [한국어] causal 마스크와 sparse_mode를 함께 전달해 NPU FlashAttention 호출
        # atten_mask: 상삼각 True 마스크 — True 위치의 어텐션 점수를 -inf로 처리
        # sparse_mode: 2(top-left) 또는 3(down-right) — 마스크의 기준 정렬 방식
        # 반환값 튜플의 [0]이 어텐션 출력 텐서
        output = npu_fusion_attention(
            q,
            k,
            v,
            head_num,
            input_layout,
            keep_prob=keep_prob,
            scale=softmax_scale,
            atten_mask=attn_mask_npu,
            sparse_mode=SPARSE_MODE,
        )[0]

    # [한국어] 어텐션 출력 텐서 반환 — q와 동일한 shape 및 레이아웃
    # 상위 AttentionBackend.forward()가 이 출력을 받아 RowParallelLinear(출력 프로젝션)에 전달
    return output
