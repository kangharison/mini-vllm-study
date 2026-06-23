# [한국어] 회전 위치 임베딩(RoPE) 구현 (rotary_embedding.py)
#
# === 파일의 역할 ===
# 이 파일은 Rotary Position Embedding(RoPE, 회전 위치 임베딩)을 구현한다.
# RoPE는 어텐션의 Query/Key 텐서에 위치 정보를 회전 행렬로 직접 인코딩하는 기법으로,
# Llama, Qwen, GPT-NeoX 등 대부분의 현대 LLM에 사용된다.
# 위치 m에 대해 cos(m·θ_i)와 sin(m·θ_i)를 미리 계산하여 캐시로 저장하고,
# forward 시 positions 인덱스로 조회하여 Q/K 텐서에 회전 변환을 적용한다.
# 또한 linear/dynamic(NTK-Aware) 스케일링을 통해 학습 시보다 긴 시퀀스를 처리할 수 있다.
#
# === 전체 아키텍처에서의 위치 ===
# 호출 체인(상위 → 하위):
#   QwenBase Attention.__init__ → get_rope() → RotaryEmbedding.__init__ (캐시 사전 계산)
#   QwenBase Attention.forward → RotaryEmbedding.forward → apply_rotary_emb()
# 실행 컨텍스트: Rank 0 및 모든 worker 프로세스에서 동일하게 실행.
# CUDA Graph capture 경로에서도 호출되며, cos/sin 캐시는 고정 버퍼로 그래프에 포함됨.
# Prefill(가변 길이 시퀀스)과 Decode(단일 토큰) 모두 동일 forward 경로 사용.
#
# === 타 모듈과의 연결 ===
# - 의존하는 모듈:
#     minivllm/utils/device.py (is_torch_npu_available — NPU 감지)
#     minivllm/utils/logger_utils.py (get_logger)
#     torch_npu.npu_rotary_mul (NPU 전용 융합 커널, 가용 시)
# - 이 파일에 의존하는 모듈:
#     minivllm/models/qwen_base.py (Attention 클래스에서 get_rope 임포트 및 사용)
# - 데이터 흐름:
#     positions (token 위치 인덱스) → cos_cache/sin_cache 조회 → apply_rotary_emb → Q/K 회전
# - 공유 자료구조:
#     cos_cache, sin_cache: shape=(max_position_embeddings, rotary_dim/2)의 float 버퍼
#     positions: Attention forward에서 전달받는 토큰별 위치 인덱스
#
# === 주요 함수/구조체 요약 ===
# apply_rotary_emb()  : cos/sin 값을 텐서 x에 회전 변환으로 적용 (NPU/CPU 분기)
# RotaryEmbedding     : cos/sin 캐시 사전 계산 + forward에서 Q/K에 RoPE 적용하는 nn.Module
# get_rope()          : RotaryEmbedding 인스턴스를 캐시하여 반환 (lru_cache 활용)
# _get_rope_cached()  : lru_cache로 감싼 내부 헬퍼 (rope_scaling 없는 경우에만 캐싱)

"""Rotary positional embedding helpers."""

import os  # [한국어] 환경 변수(MINIVLLM_USE_NPU_ROPE) 읽기에 사용
from functools import lru_cache  # [한국어] _get_rope_cached에 LRU 캐시 적용 — 동일 파라미터 인스턴스 재사용
from typing import Any  # [한국어] rope_scaling 딕셔너리의 타입 힌트

import torch  # [한국어] 텐서 연산 및 einsum, arange 등 수치 계산
from torch import nn  # [한국어] nn.Module 기반 클래스

from minivllm.utils.device import is_torch_npu_available  # [한국어] NPU 디바이스 가용 여부 감지
from minivllm.utils.logger_utils import get_logger  # [한국어] 모듈별 로거 생성

logger = get_logger(__name__)  # [한국어] 이 모듈용 로거 — NPU 커널 가용 여부 로깅에 사용

_NPU_ROPE_AVAILABLE = False  # [한국어] NPU RoPE 융합 커널(npu_rotary_mul) 가용 여부 플래그 초기화
if is_torch_npu_available():
    # [한국어] 화웨이 NPU 환경인 경우에만 torch_npu 임포트 시도
    try:
        import torch_npu  # [한국어] 화웨이 Ascend NPU용 PyTorch 확장 패키지

        if hasattr(torch_npu, "npu_rotary_mul"):
            # [한국어] npu_rotary_mul 커널 가용 여부 확인
            # 이 커널은 RoPE의 rotate/multiply 연산을 하나의 NPU 커널로 융합하여
            # 중간 텐서 생성을 줄이고 메모리 대역폭을 절약한다.
            _NPU_ROPE_AVAILABLE = True  # [한국어] NPU 전용 커널 사용 가능으로 표시
            logger.info("NPU RoPE kernel available")  # [한국어] 커널 가용 여부를 로그로 기록
    except ImportError:
        pass  # [한국어] torch_npu 패키지 없음 — 일반 PyTorch 경로로 폴백

_USE_NPU_ROPE = _NPU_ROPE_AVAILABLE and os.getenv(
    "MINIVLLM_USE_NPU_ROPE", "1"
).lower() not in {"0", "false", "no"}
# [한국어] NPU RoPE 실제 사용 여부 결정:
# 1) NPU 커널이 가용하고 (_NPU_ROPE_AVAILABLE)
# 2) 환경 변수 MINIVLLM_USE_NPU_ROPE가 비활성화 값("0", "false", "no")이 아닌 경우에만 사용.
# 기본값은 "1"(활성화) — NPU 환경에서는 자동으로 융합 커널 사용.


# [한국어]
# apply_rotary_emb - 텐서 x의 마지막 차원에 회전 위치 임베딩(RoPE)을 적용
#
# @x   : 회전 변환을 적용할 텐서. shape=(..., head_dim) 또는 (batch, heads, seq, head_dim).
#         dtype: float16/bfloat16/float32 (원본 dtype은 forward 후 복원됨)
# @cos : 위치별 cos 값. shape=(..., rotary_dim/2) 또는 브로드캐스트 가능한 형태.
# @sin : 위치별 sin 값. cos와 동일한 shape.
# @return: x에 RoPE를 적용한 텐서. 원본 dtype과 동일.
#
# RoPE 회전 공식 (복소수 곱셈의 실수 구현):
#   x = [x1, x2] (절반씩 분리)
#   out = [x1 * cos - x2 * sin, x2 * cos + x1 * sin]
#   → 복소수 z = x1 + i·x2 에 e^{im·θ}를 곱하는 것과 동일
# NPU 경로: npu_rotary_mul 융합 커널 사용 (reshape 최소화, 메모리 효율)
# CPU/CUDA 경로: float32로 업캐스트 후 계산 → 원본 dtype으로 다운캐스트 (수치 안정성)
# 호출 체인: RotaryEmbedding.forward → apply_rotary_emb (Q 및 K 각각 호출)
def apply_rotary_emb(
    x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
) -> torch.Tensor:
    """Apply rotary positional embeddings to last dimension of `x`.

    Optimized for NPU with minimized shape manipulation overhead.
    """
    if _USE_NPU_ROPE and x.device.type == "npu":
        # [한국어] NPU 융합 커널 경로: npu_rotary_mul을 사용하는 최적화된 구현
        needs_unsqueeze = x.dim() == 3
        # [한국어] x가 3차원 (batch, seq, head_dim)이면 heads 차원을 추가해야 함
        if needs_unsqueeze:
            x = x.unsqueeze(1)
            # [한국어] (batch, seq, head_dim) → (batch, 1, seq, head_dim) — head 차원 추가

        head_dim = x.shape[-1]  # [한국어] 헤드 차원 크기 확인
        if cos.shape[-1] != head_dim:
            cos = torch.cat([cos, cos], dim=-1)
            sin = torch.cat([sin, sin], dim=-1)
            # [한국어] cos/sin의 마지막 차원이 head_dim의 절반인 경우 두 번 이어붙여 크기 맞춤
            # npu_rotary_mul은 full head_dim 크기의 cos/sin을 요구함

        # Reshape cos/sin to match x: (batch, 1, seq, head_dim) or broadcastable
        if cos.dim() == 2:
            cos = cos.unsqueeze(0).unsqueeze(1)
            sin = sin.unsqueeze(0).unsqueeze(1)
            # [한국어] (seq, dim) → (1, 1, seq, dim) — batch/head 차원 브로드캐스트 가능하게 확장
        elif cos.dim() == 3:
            cos = cos.unsqueeze(1)
            sin = sin.unsqueeze(1)
            # [한국어] (batch, seq, dim) → (batch, 1, seq, dim) — head 차원 추가

        # Expand only if shapes don't match (avoid unnecessary memory allocation)
        if cos.shape != x.shape:
            cos = cos.expand_as(x).contiguous()
            sin = sin.expand_as(x).contiguous()
            # [한국어] x와 형상이 다르면 expand 후 contiguous 변환
            # npu_rotary_mul은 연속 메모리(contiguous)를 요구함
        else:
            if not cos.is_contiguous():
                cos = cos.contiguous()
                # [한국어] 이미 같은 형상이지만 비연속 메모리 — contiguous 변환만 수행
            if not sin.is_contiguous():
                sin = sin.contiguous()  # [한국어] sin도 동일하게 연속 메모리 보장

        if cos.dtype != x.dtype:
            cos = cos.to(x.dtype)
            sin = sin.to(x.dtype)
            # [한국어] dtype 불일치 시 cos/sin을 x의 dtype으로 캐스팅
            # npu_rotary_mul은 모든 입력이 동일한 dtype이어야 함

        out = torch_npu.npu_rotary_mul(x, cos, sin)
        # [한국어] NPU 융합 커널: RoPE 회전 변환을 단일 커널로 수행
        # 일반 PyTorch 구현(chunk → mul → cat)에 비해 중간 텐서 생성을 줄여 메모리/속도 최적화

        if needs_unsqueeze:
            out = out.squeeze(1)
            # [한국어] unsqueeze했던 head 차원 제거 — 원래 3차원 형상으로 복원

        return out  # [한국어] NPU 최적화된 RoPE 적용 결과 반환

    # Fallback: compute in float for numerical stability
    x1, x2 = torch.chunk(x.float(), 2, dim=-1)
    # [한국어] x를 float32로 업캐스트 후 마지막 차원의 절반으로 분할
    # x1: 앞 절반 (복소수의 실수부), x2: 뒤 절반 (복소수의 허수부)
    # float32로 계산하는 이유: float16/bfloat16의 수치 부정확성 방지 (특히 긴 시퀀스)
    y1 = x1 * cos - x2 * sin
    # [한국어] 실수부 회전: Re(z * e^{iθ}) = x1·cos(θ) - x2·sin(θ)
    y2 = x2 * cos + x1 * sin
    # [한국어] 허수부 회전: Im(z * e^{iθ}) = x2·cos(θ) + x1·sin(θ)
    return torch.cat((y1, y2), dim=-1).to(x.dtype)
    # [한국어] 회전된 실수부/허수부를 다시 이어붙여 원래 형상 복원
    # .to(x.dtype): float32 → 원본 dtype(float16/bfloat16)으로 다운캐스트


class RotaryEmbedding(nn.Module):
    """Rotary positional embedding module for applying RoPE to query/key tensors.

    This class implements the core rotary position embedding mechanism by
    precomputing cosine and sine values for a range of positions and providing
    efficient application to query and key tensors during forward pass.

    The rotary embedding is computed as:
    cos(m * θ) and sin(m * θ) for position m, where θ are the base frequencies.

    Attributes:
        head_size: The size of attention heads (must equal rotary_dim).
        cos_sin_cache: Precomputed cosine and sine values for positions.
    """

    # [한국어]
    # RotaryEmbedding.__init__ - RoPE 모듈 초기화 및 cos/sin 캐시 사전 계산
    #
    # @head_size               : 어텐션 헤드 차원 수 (예: 128)
    # @rotary_dim              : 회전 임베딩 차원 수. head_size와 같아야 함.
    # @max_position_embeddings : 지원할 최대 시퀀스 길이 (캐시 크기 결정)
    # @base                    : 역주파수 계산 기저(base). Llama: 10000, Qwen2: 500000 등.
    # @rope_scaling            : RoPE 스케일링 설정 딕셔너리
    #                            {'type': 'linear'|'dynamic', 'factor': float}
    # @return                  : 없음 (cos_cache, sin_cache 버퍼를 register_buffer로 등록)
    #
    # 동작 단계:
    # 1) inv_freq 계산: θ_i = 1 / base^(2i/rotary_dim), i=0..rotary_dim/2-1
    # 2) rope_scaling 적용:
    #    - 'linear': inv_freq /= factor → 위치를 factor배 늘려 긴 시퀀스 지원
    #    - 'dynamic'(NTK-Aware): base를 factor^(dim/(dim-2))배 확장 후 inv_freq 재계산
    # 3) position 인덱스 t = [0, 1, ..., max_pos-1] 생성
    # 4) freqs = einsum("i,j -> ij", t, inv_freq) → shape=(max_pos, rotary_dim/2)
    # 5) cos_cache = cos(freqs), sin_cache = sin(freqs) → register_buffer로 등록
    # 실행 컨텍스트: 모델 초기화 시 한 번만 실행 (이후 forward에서 조회만)
    # 호출 체인: get_rope() → RotaryEmbedding.__init__
    def __init__(
        self,
        head_size: int,
        rotary_dim: int,
        max_position_embeddings: int,
        base: float,
        rope_scaling: dict[str, Any] | None = None,
    ) -> None:
        """Initialize rotary embedding with precomputed cos/sin values.

        Args:
            head_size: Size of attention heads.
            rotary_dim: Rotary embedding dimension (must equal head_size).
            max_position_embeddings: Maximum sequence length to support.
            base: Base frequency for the rotary embedding calculation.
            rope_scaling: Dictionary containing scaling configuration.
                Supported types: 'linear', 'dynamic'.

        Raises:
            ValueError: If rotary_dim != head_size.
        """
        super().__init__()  # [한국어] nn.Module 기본 초기화
        self.head_size: int = head_size  # [한국어] 어텐션 헤드 차원 수 저장
        self.max_position_embeddings: int = max_position_embeddings
        # [한국어] 지원할 최대 시퀀스 길이 — 이를 초과하는 위치 인덱스는 캐시 범위 초과 오류 발생
        if rotary_dim != head_size:
            raise ValueError("rotary_dim must equal head_size")
            # [한국어] mini-vLLM에서는 전체 head_size를 회전에 사용 (부분 RoPE 미지원)

        # Compute inverse frequencies for rotary embedding
        inv_freq = 1.0 / (
            base ** (torch.arange(0, rotary_dim, 2, dtype=torch.float) / rotary_dim)
        )
        # [한국어] 역주파수 계산: θ_i = 1 / base^(2i/rotary_dim), i=0,1,...,rotary_dim/2-1
        # torch.arange(0, rotary_dim, 2): [0, 2, 4, ..., rotary_dim-2] (짝수 인덱스만)
        # 각 차원마다 다른 주파수를 가짐 → 저주파(큰 사이클)~고주파(작은 사이클)까지 다양한 위치 정보 인코딩
        # base=10000(Llama)이면 dim=0: θ=1.0, dim=rotary_dim/2-1: θ=1/10000

        # Handle RoPE scaling
        if rope_scaling:
            # [한국어] RoPE 스케일링이 지정된 경우 — 학습 시 max_position 이상의 시퀀스 처리용
            scaling_type = rope_scaling.get("type")  # [한국어] 스케일링 방식: 'linear' 또는 'dynamic'
            factor = rope_scaling.get("factor", 1.0)  # [한국어] 확장 비율 (예: factor=4.0 → 4배 길이 지원)

            if scaling_type == "linear":
                # Linear scaling: divide position indices by factor
                # We can achieve this by dividing inv_freq by factor?
                # No, cos(pos/factor * freq) = cos(pos * freq/factor).
                inv_freq /= factor
                # [한국어] 선형 스케일링: inv_freq를 factor로 나눔
                # cos(pos * (inv_freq/factor)) = cos((pos/factor) * inv_freq)
                # 즉, 위치 인덱스를 factor로 나눈 것과 동일 → 위치 해상도를 낮춰 더 긴 시퀀스 표현 가능
            elif scaling_type == "dynamic":
                # NTK-Aware scaling
                # Scale base by factor^(dim / (dim-2))
                # This is a simplified approximation
                base = base * (factor ** (rotary_dim / (rotary_dim - 2)))
                # [한국어] NTK-Aware 스케일링: 기저(base)를 factor^(dim/(dim-2))배 확장
                # 이론적 근거: NTK(Neural Tangent Kernel) 이론에서 고주파 성분을 보존하면서
                # 저주파 성분의 외삽(extrapolation) 능력을 향상
                inv_freq = 1.0 / (
                    base
                    ** (torch.arange(0, rotary_dim, 2, dtype=torch.float) / rotary_dim)
                )
                # [한국어] 확장된 base로 inv_freq 재계산

        # Create position indices
        t = torch.arange(max_position_embeddings, dtype=torch.float)
        # [한국어] 위치 인덱스 배열: [0, 1, 2, ..., max_position_embeddings-1]
        # dtype=float: einsum 계산을 위해 정수 대신 부동소수점 사용

        # Compute frequencies for all positions
        freqs = torch.einsum("i,j -> ij", t, inv_freq)
        # [한국어] 모든 위치-차원 조합의 주파수 계산: freqs[m, i] = m * θ_i
        # shape: (max_position_embeddings, rotary_dim/2)
        # einsum "i,j->ij": t[m] × inv_freq[i] → 외적(outer product)

        # Compute cosine and sine values
        cos = freqs.cos()  # [한국어] cos(m * θ_i) 계산 — shape: (max_pos, rotary_dim/2)
        sin = freqs.sin()  # [한국어] sin(m * θ_i) 계산 — shape: (max_pos, rotary_dim/2)

        # Store cos and sin values separately for efficient lookup
        # Shape: (max_pos, dim)
        self.register_buffer("cos_cache", cos, persistent=False)
        # [한국어] cos 캐시를 비지속성(persistent=False) 버퍼로 등록
        # persistent=False: state_dict에 포함되지 않음 (저장/로드 불필요 — 초기화 시 재계산)
        # 버퍼이므로 .to(device)로 GPU/NPU 이동 시 자동 이동됨
        self.register_buffer("sin_cache", sin, persistent=False)
        # [한국어] sin 캐시를 비지속성 버퍼로 등록 — cos_cache와 동일한 방식

    # [한국어]
    # forward - Q/K 텐서에 회전 위치 임베딩 적용
    #
    # @positions : 배치 내 각 토큰의 위치 인덱스. shape=(batch, seq_len) 또는 (total_tokens,)
    #              값 범위: [0, max_position_embeddings-1]
    # @query     : Query 텐서. shape=(batch, num_heads, seq_len, head_size) 또는 변형.
    # @key       : Key 텐서. shape=(batch, num_kv_heads, seq_len, head_size) 또는 변형.
    # @return    : (query_rope, key_rope) — RoPE가 적용된 Q/K 텐서 쌍
    #
    # 동작 단계:
    # 1) cos_cache/sin_cache에서 positions에 해당하는 값 조회 (인덱싱)
    # 2) cos/sin의 dim=1에 unsqueeze → head 차원에 브로드캐스트 가능하게
    # 3) apply_rotary_emb로 Q/K 각각에 회전 변환 적용
    # 실행 컨텍스트: Attention.forward에서 호출 — Prefill(가변 길이)과 Decode(1토큰) 모두 동일 경로.
    # 호출 체인: QwenBase Attention.forward → RotaryEmbedding.forward → apply_rotary_emb
    def forward(
        self, positions: torch.Tensor, query: torch.Tensor, key: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Apply rotary embedding to query and key tensors.

        Args:
            positions: Position indices for each token in the batch.
            query: Query tensor of shape (batch, num_heads, seq_len, head_size).
            key: Key tensor of shape (batch, num_heads, seq_len, head_size).

        Returns:
            Tuple of (query_with_rope, key_with_rope) with rotary embeddings applied.
        """
        # Get cos/sin for positions
        # self.cos_cache, self.sin_cache: (max_pos, dim)
        # positions: (batch, seq_len)
        # cos, sin: (batch, seq_len, dim)
        cos = self.cos_cache[positions]
        # [한국어] cos_cache에서 positions 인덱스로 해당 위치의 cos 값 조회
        # positions가 스칼라면 shape=(rotary_dim/2,), (seq_len,)이면 (seq_len, rotary_dim/2)
        sin = self.sin_cache[positions]
        # [한국어] sin_cache에서 positions 인덱스로 해당 위치의 sin 값 조회 — cos와 동일 형상

        # Unsqueeze dim 1 for broadcasting across heads
        # cos, sin: (batch, 1, seq_len, dim)
        cos = cos.unsqueeze(1)
        # [한국어] head 차원(dim=1) 추가 → 모든 어텐션 헤드에 동일한 cos 값 브로드캐스트
        # (batch, seq_len, rotary_dim/2) → (batch, 1, seq_len, rotary_dim/2)
        sin = sin.unsqueeze(1)
        # [한국어] sin도 동일하게 head 차원 추가

        query = apply_rotary_emb(query, cos, sin)
        # [한국어] Query 텐서에 회전 변환 적용: q_rot = [q1·cos - q2·sin, q2·cos + q1·sin]
        key = apply_rotary_emb(key, cos, sin)
        # [한국어] Key 텐서에 회전 변환 적용 — Query와 동일한 cos/sin 사용
        # RoPE의 핵심: Q와 K에 같은 회전을 적용하면 Q^T K 내적에서 상대 위치 차이만 남음
        return query, key  # [한국어] RoPE가 적용된 (Query, Key) 쌍 반환


# [한국어]
# get_rope - 지정된 파라미터로 RotaryEmbedding 인스턴스를 반환 (캐싱 지원)
#
# @head_size     : 어텐션 헤드 차원 수
# @rotary_dim    : 회전 임베딩 차원 수 (head_size와 동일해야 함)
# @max_position  : 지원할 최대 시퀀스 길이
# @base          : 역주파수 계산 기저 값
# @rope_scaling  : RoPE 스케일링 설정 딕셔너리 또는 None
# @return        : 설정된 RotaryEmbedding 인스턴스
#
# rope_scaling이 None인 경우 lru_cache로 인스턴스를 캐싱하여 동일 파라미터로의 중복 생성 방지.
# dict는 hashable하지 않으므로 rope_scaling이 있으면 캐싱을 우회하여 직접 생성.
# 여러 어텐션 레이어가 동일한 RoPE 설정을 공유하는 경우 캐싱 효과가 크다.
# 호출 체인: QwenBase Attention.__init__ → get_rope() → _get_rope_cached() 또는 직접 생성
def get_rope(
    head_size: int,
    rotary_dim: int,
    max_position: int,
    base: float,
    rope_scaling: dict[str, Any] | None = None,
) -> RotaryEmbedding:
    """Get a cached RotaryEmbedding instance with the specified parameters.

    This function provides a convenient way to obtain a RotaryEmbedding
    instance with caching to avoid redundant computations. The LRU cache
    ensures that only one instance is created for each unique set of parameters.

    Args:
        head_size: Size of attention heads.
        rotary_dim: Rotary embedding dimension (must equal head_size).
        max_position: Maximum sequence length to support.
        base: Base frequency for the rotary embedding calculation.
        rope_scaling: Optional rope scaling parameters.

    Returns:
        RotaryEmbedding instance configured with the specified parameters.
    """
    # Note: dict is not hashable, so we can't directly pass it to lru_cache wrapped function
    # if we want to use it as a key. However, for this helper, we assume the dict content
    # determines uniqueness.
    # To make it hashable for lru_cache, we'd need to convert it to a tuple of items.
    # For now, we'll instantiate it directly if scaling is present, bypassing cache for simplicity
    # or rely on the user to pass hashable args if we were strict.
    # Given the simplicity, we'll just create the instance.

    # Check if we need to bypass cache due to unhashable dict
    if rope_scaling is not None:
        return RotaryEmbedding(head_size, rotary_dim, max_position, base, rope_scaling)
        # [한국어] rope_scaling이 있으면 dict가 hashable하지 않으므로 lru_cache 우회
        # 직접 RotaryEmbedding 인스턴스를 생성하여 반환 (캐싱 없음)

    return _get_rope_cached(head_size, rotary_dim, max_position, base)
    # [한국어] rope_scaling이 없으면 lru_cache된 헬퍼로 위임
    # 동일 파라미터로 여러 번 호출해도 한 번만 생성 — 모든 레이어가 같은 인스턴스 공유 가능


@lru_cache(4)
# [한국어] lru_cache(maxsize=4): 최대 4개의 (head_size, rotary_dim, max_position, base) 조합을 캐싱
# 모델 내 레이어가 동일한 RoPE 파라미터를 공유하는 경우 인스턴스 재사용으로 메모리 절약
def _get_rope_cached(
    head_size: int,
    rotary_dim: int,
    max_position: int,
    base: float,
) -> RotaryEmbedding:
    # [한국어]
    # _get_rope_cached - lru_cache로 감싼 RotaryEmbedding 인스턴스 생성 헬퍼
    #
    # @head_size     : 어텐션 헤드 차원 수
    # @rotary_dim    : 회전 임베딩 차원 수
    # @max_position  : 지원할 최대 시퀀스 길이
    # @base          : 역주파수 기저 값
    # @return        : 새로 생성하거나 캐시에서 반환된 RotaryEmbedding 인스턴스
    #
    # rope_scaling 없는 경우에만 호출 — hashable 파라미터만 사용하므로 lru_cache 적용 가능.
    # 호출 체인: get_rope() → _get_rope_cached() → RotaryEmbedding.__init__
    """Internal cached helper."""
    return RotaryEmbedding(head_size, rotary_dim, max_position, base)
    # [한국어] rope_scaling=None으로 RotaryEmbedding 생성 — cos/sin 캐시를 새로 계산
