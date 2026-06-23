# [한국어] RMSNorm (Root Mean Square Layer Normalization) 구현 (layernorm.py)
#
# === 파일의 역할 ===
# 이 파일은 Llama, Qwen 등 최신 LLM에 사용되는 RMSNorm(제곱 평균 제곱근 정규화)을 구현한다.
# LayerNorm의 평균 제거(mean subtraction) 없이 제곱 평균(RMS)만으로 정규화하여
# 더 단순하고 빠르면서도 유사한 학습 안정성 효과를 제공한다.
# 정규화 공식: y = (x / sqrt(mean(x²) + eps)) * weight
# 잔차 연결(residual connection)을 내부에서 처리하는 add_rms_forward도 제공하여
# 별도의 덧셈 연산 없이 Pre-Norm 아키텍처를 효율적으로 구현한다.
# 화웨이 NPU 환경에서는 npu_rms_norm 융합 커널을 사용하여 성능을 최적화한다.
#
# === 전체 아키텍처에서의 위치 ===
# 호출 체인(상위 → 하위):
#   QwenBase / GPT2 / OPT 트랜스포머 블록 forward
#     → RMSNorm.forward (각 Attention 전/후, MLP 전/후 — Pre-Norm 구조)
#         → rms_forward(x) 또는 add_rms_forward(x, residual)
#             → _rms_norm_core(x) (CPU/CUDA) 또는 torch_npu.npu_rms_norm (NPU)
# 실행 컨텍스트: Rank 0 메인 프로세스 및 Rank>0 worker 모두에서 실행.
# CUDA Graph capture 경로에서도 동일하게 호출됨 (정적 그래프에 포함).
# Prefill/Decode 모두 동일 경로 실행 (분기 없음).
#
# === 타 모듈과의 연결 ===
# - 의존하는 모듈:
#     minivllm/utils/device.py (is_torch_npu_available — NPU 감지)
#     minivllm/utils/logger_utils.py (get_logger)
#     torch_npu.npu_rms_norm (NPU 전용 융합 커널, 가용 시)
# - 이 파일에 의존하는 모듈:
#     minivllm/models/qwen_base.py (각 트랜스포머 레이어의 입력 정규화)
#     minivllm/models/opt.py, gpt2.py (LayerNorm 대신 사용하는 경우)
#     minivllm/models/layers/__init__.py (외부 공개)
# - 데이터 흐름:
#     hidden states (Float) → RMSNorm → 정규화된 hidden states (Float)
#     [선택적] residual 입력 → 내부에서 x+residual 후 정규화 → 업데이트된 residual 반환
#
# === 주요 함수/구조체 요약 ===
# RMSNorm                : RMSNorm 모듈. eps와 learnable weight(γ) 파라미터 보유.
#   _rms_norm_core()     : 핵심 정규화 연산 (pow→mean→rsqrt→mul→weight 곱)
#   rms_forward()        : 단순 RMSNorm forward (NPU 융합 커널 또는 일반 경로)
#   add_rms_forward()    : 잔차 덧셈 + RMSNorm을 함께 처리 (Pre-Norm용)
#   forward()            : residual 유무에 따라 rms_forward / add_rms_forward 분기

"""RMS Layer Normalization implementation.

This implements RMSNorm (Root Mean Square Layer Normalization) used in some
transformer variants for improved training stability and efficiency. The module
avoids optional torch.compile decorators to keep compatibility across
PyTorch versions and toolchains.

RMSNorm is a computationally efficient alternative to LayerNorm that:
- Only normalizes by the root mean square of activations
- Learns a learned bias term (weight) for each dimension
- Provides similar benefits to LayerNorm with reduced computational cost
"""

import torch  # [한국어] 텐서 연산 기반 패키지 — pow, mean, rsqrt 등
from torch import nn  # [한국어] nn.Module, nn.Parameter 기반 클래스

from minivllm.utils.device import is_torch_npu_available  # [한국어] NPU 디바이스 가용 여부 감지
from minivllm.utils.logger_utils import get_logger  # [한국어] 모듈별 로거 생성

logger = get_logger(__name__)  # [한국어] 이 모듈용 로거 — NPU 커널 가용 여부 로깅

# Try to import NPU specific kernels
_NPU_RMS_NORM_AVAILABLE = False  # [한국어] NPU RMSNorm 융합 커널(npu_rms_norm) 가용 여부 플래그 초기화
if is_torch_npu_available():
    # [한국어] 화웨이 NPU 환경인 경우에만 torch_npu 임포트 시도
    try:
        import torch_npu  # [한국어] 화웨이 Ascend NPU용 PyTorch 확장 패키지

        if hasattr(torch_npu, "npu_rms_norm"):
            # [한국어] npu_rms_norm 커널 가용 여부 확인
            # 이 커널은 pow→mean→rsqrt→mul→weight 곱 연산을 단일 NPU 커널로 융합하여
            # 중간 텐서 생성을 줄이고 메모리 대역폭을 절약한다.
            _NPU_RMS_NORM_AVAILABLE = True  # [한국어] NPU 전용 커널 사용 가능으로 표시
            logger.info("NPU RMSNorm kernel available")  # [한국어] 가용 여부 로그 기록
    except ImportError:
        pass  # [한국어] torch_npu 패키지 없음 — 일반 PyTorch 경로로 폴백

__all__ = ["RMSNorm"]  # [한국어] 이 모듈에서 외부에 공개하는 클래스 목록


class RMSNorm(nn.Module):
    """Root Mean Square Layer Normalization (RMSNorm).

    RMSNorm normalizes activations by their root mean square instead of the
    traditional mean and variance used in LayerNorm. This approach provides
    similar benefits with reduced computational overhead.

    The normalization is applied as:
    y = x * (1 / sqrt(var + eps)) * weight

    where var = mean(x^2) is the variance computed over the last dimension.

    Args:
        hidden_size: Size of the hidden dimension to normalize
        eps: Small epsilon value for numerical stability (default: 1e-6)

    Attributes:
        eps: Numerical stability term added to variance
        weight: Learnable scaling parameter for each dimension

    Shape:
        - Input: Any tensor with last dimension of size `hidden_size`
        - Output: Same shape as input

    Examples:
        >>> norm = RMSNorm(hidden_size=512)
        >>> x = torch.randn(2, 4, 512)  # Batch, seq_len, hidden_size
        >>> output, _ = norm(x)
        >>> print(output.shape)  # torch.Size([2, 4, 512])

        >>> # With residual connection
        >>> residual = torch.randn(2, 4, 512)
        >>> output, new_residual = norm(x, residual)
    """

    # [한국어]
    # RMSNorm.__init__ - RMSNorm 모듈 초기화
    #
    # @hidden_size : 정규화할 마지막 차원 크기 (모델의 hidden_size, 예: 4096)
    # @eps         : 분모 안정성을 위한 작은 상수 (기본 1e-6)
    #                너무 작으면 x² 평균이 0에 가까울 때 수치 폭발, 너무 크면 정규화 효과 감소
    # @return      : 없음 (eps, weight 파라미터 초기화)
    #
    # 실행 컨텍스트: 모델 초기화 시 1회 실행.
    # 호출 체인: QwenBase.__init__ → RMSNorm.__init__ (각 레이어마다 별도 인스턴스 생성)
    def __init__(
        self,
        hidden_size: int,
        eps: float = 1e-6,
    ) -> None:
        super().__init__()  # [한국어] nn.Module 기본 초기화 — 파라미터 등록 인프라 구성
        self.eps: float = float(eps)
        # [한국어] 수치 안정성 epsilon 값 저장 (float 변환으로 타입 보장)
        # 설정자: __init__ 에서 1회 설정
        # 읽는 자: _rms_norm_core()에서 var + eps 계산 시 사용
        # 값 범위: 보통 1e-6 (Qwen2, Llama) ~ 1e-5 (일부 모델)
        # 동기화: 읽기 전용
        self.weight: nn.Parameter = nn.Parameter(torch.ones(hidden_size))
        # [한국어] 학습 가능한 스케일 파라미터 γ (gamma). shape: (hidden_size,)
        # 설정자: 초기값 1.0, weight_loader에서 체크포인트 값으로 덮어씀
        # 읽는 자: _rms_norm_core()에서 정규화 결과에 element-wise 곱, NPU 커널에 직접 전달
        # 값 범위: 체크포인트 기반 실수값 (초기화는 모두 1.0으로 identity)
        # 동기화: 추론 중 읽기 전용 (학습 없음)

    # [한국어]
    # _rms_norm_core - RMSNorm의 핵심 정규화 연산 수행
    #
    # @x     : 정규화할 입력 텐서. dtype=float32 (호출 전에 업캐스팅됨). shape=(..., hidden_size)
    # @return: 정규화 후 weight 스케일을 적용한 텐서. shape=(..., hidden_size), dtype=float32
    #
    # 정규화 단계:
    # 1) var = mean(x²) : 마지막 차원에서 제곱 평균 계산 → keepdim=True로 브로드캐스트 가능
    # 2) x = x * rsqrt(var + eps) : 역 제곱근으로 정규화 (rsqrt = 1/sqrt)
    # 3) return x * weight : 학습 가능한 스케일 γ 적용 (element-wise 곱)
    # LayerNorm과의 차이: mean(x) 빼기 없음 → 평균 제거 없이 분산만 정규화
    # 호출 체인: rms_forward() 및 add_rms_forward() → _rms_norm_core()
    def _rms_norm_core(self, x: torch.Tensor) -> torch.Tensor:
        """Core RMS normalization: x * rsqrt(mean(x^2) + eps) * weight."""
        var = x.pow(2).mean(dim=-1, keepdim=True)
        # [한국어] 마지막 차원(hidden_size)에서 제곱 평균 계산: mean(x²)
        # .pow(2): element-wise 제곱. .mean(dim=-1): hidden_size 방향 평균
        # keepdim=True: 마지막 차원을 1로 유지 → 이후 브로드캐스트 가능
        # shape: (..., 1)
        x = x * torch.rsqrt(var + self.eps)
        # [한국어] 역 제곱근으로 정규화: x / sqrt(mean(x²) + eps)
        # rsqrt(a) = 1/sqrt(a) — 나눗셈보다 빠른 하드웨어 역수 연산
        # self.eps를 더해 분모가 0이 되는 것 방지 (수치 안정성)
        return x * self.weight
        # [한국어] 학습 가능한 γ(weight)로 스케일 조정: 정규화된 x * γ
        # weight shape: (hidden_size,) → 마지막 차원에 브로드캐스트

    # [한국어]
    # rms_forward - 단순 RMSNorm forward (residual 없는 경우)
    #
    # @x     : 입력 텐서. dtype은 임의 (float16/bfloat16/float32). shape=(..., hidden_size)
    # @return: RMSNorm 적용 결과. 원본 dtype으로 반환.
    #
    # NPU 경로: npu_rms_norm 융합 커널로 한 번에 처리. [0]으로 정규화 결과만 추출.
    # CPU/CUDA 경로: float32로 업캐스팅 후 _rms_norm_core 실행 → 원본 dtype으로 다운캐스팅.
    #   float32 업캐스팅 이유: float16/bfloat16에서 pow(2).mean()은 수치 부정확성 발생 가능.
    # 이미 float32이면 업캐스팅 생략 (불필요한 메모리 복사 방지).
    # 호출 체인: forward(x, residual=None) → rms_forward(x)
    def rms_forward(self, x: torch.Tensor) -> torch.Tensor:
        if _NPU_RMS_NORM_AVAILABLE and x.device.type == "npu":
            # [한국어] NPU 융합 커널 경로 — dtype 변환 없이 커널이 내부에서 처리
            return torch_npu.npu_rms_norm(x, self.weight, epsilon=self.eps)[0]
            # [한국어] npu_rms_norm은 (정규화 결과, 역RMS값) 튜플 반환 — [0]으로 정규화 결과만 사용
            # 역RMS값은 backward에 사용되나 추론에서는 불필요

        orig_dtype = x.dtype  # [한국어] 원본 dtype 저장 — 최종 결과 다운캐스팅에 사용
        x_fp32 = x if x.dtype == torch.float32 else x.float()
        # [한국어] float32가 아니면 업캐스팅. 이미 float32이면 복사 없이 참조만 사용.
        return self._rms_norm_core(x_fp32).to(orig_dtype)
        # [한국어] float32로 정규화 후 원본 dtype(float16 등)으로 다운캐스팅

    # [한국어]
    # add_rms_forward - 잔차 덧셈과 RMSNorm을 함께 처리 (Pre-Norm용 최적화)
    #
    # @x        : 현재 레이어 출력 텐서. dtype=임의. shape=(..., hidden_size)
    # @residual : 이전 잔차 연결 텐서. x와 동일 shape/dtype.
    # @return   : (normalized_output, updated_residual) 튜플
    #             normalized_output: (x + residual)을 RMSNorm한 결과, 원본 dtype
    #             updated_residual: x + residual (다음 레이어에서 잔차로 사용), 원본 dtype
    #
    # Pre-Norm 아키텍처(Llama, Qwen 등)에서 각 레이어는:
    #   residual = residual + x  (잔차 누적)
    #   x = norm(residual)       (정규화 후 다음 레이어 입력)
    # 이 두 연산을 하나의 함수로 병합하여 중간 텐서 생성을 줄인다.
    # NPU 경로: x에 residual을 in-place 덧셈 후 npu_rms_norm — 별도 덧셈 커널 불필요
    # CPU/CUDA 경로: float32로 x+residual 계산 → 정규화 → 원본 dtype으로 반환
    # 호출 체인: forward(x, residual!=None) → add_rms_forward(x, residual)
    def add_rms_forward(
        self, x: torch.Tensor, residual: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if _NPU_RMS_NORM_AVAILABLE and x.device.type == "npu":
            # [한국어] NPU 경로: in-place 덧셈으로 메모리 할당 최소화
            x = x.add_(residual) if x.is_contiguous() else x + residual
            # [한국어] x가 연속 메모리이면 in-place 덧셈(add_)으로 별도 텐서 할당 없이 residual 누적
            # 비연속 메모리이면 새 텐서 생성(x + residual)으로 안전하게 처리
            return torch_npu.npu_rms_norm(x, self.weight, epsilon=self.eps)[0], x
            # [한국어] 정규화 결과와 업데이트된 residual(x+residual) 반환
            # npu_rms_norm의 [0]: 정규화 텐서 (역RMS는 추론에서 불필요)

        orig_dtype = x.dtype  # [한국어] 원본 dtype 저장
        x_fp32 = x.float() + residual.float()
        # [한국어] x와 residual을 각각 float32로 업캐스팅 후 덧셈
        # float32에서 덧셈하는 이유: float16 덧셈 시 수치 손실 방지 (특히 큰 값)
        residual = x_fp32.to(orig_dtype)
        # [한국어] 덧셈 결과(x+residual)를 원본 dtype으로 변환하여 업데이트된 residual로 보존
        # 다음 레이어에서 이 값을 새로운 residual로 사용
        return self._rms_norm_core(x_fp32).to(orig_dtype), residual
        # [한국어] (정규화된 x, 업데이트된 residual) 반환
        # 정규화는 float32에서 수행 후 원본 dtype으로 다운캐스팅

    # [한국어]
    # forward - RMSNorm forward pass (residual 유무에 따라 분기)
    #
    # @x        : 입력 텐서. dtype=float16/bfloat16/float32. shape=(..., hidden_size)
    # @residual : 선택적 잔차 텐서. 제공되면 내부에서 x+residual 처리. None이면 x만 정규화.
    # @return   : (output, residual_or_none) 튜플
    #             residual=None: (rms_norm(x), None)
    #             residual 제공: (rms_norm(x+residual), x+residual)
    #
    # Pre-Norm 트랜스포머 레이어에서의 일반적 사용 패턴:
    #   hidden, residual = norm(hidden, residual)  # add_rms_forward 경로
    # 첫 번째 레이어에서는 residual=None으로 호출:
    #   hidden, _ = norm(hidden)  # rms_forward 경로
    # 반환 타입을 항상 튜플로 통일하여 호출 측 코드 단순화.
    # 실행 컨텍스트: Prefill/Decode 모두 동일 경로. Rank 0 및 worker 모두.
    # 에러 경로: hidden_size 불일치는 _rms_norm_core의 브로드캐스트에서 RuntimeError 발생
    # 호출 체인: QwenBase 레이어 forward → RMSNorm.forward → rms_forward 또는 add_rms_forward
    def forward(
        self,
        x: torch.Tensor,
        residual: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Forward pass with optional residual connection.

        Args:
            x: Input tensor to normalize
            residual: Optional residual tensor for pre-norm architecture

        Returns:
            Tuple of (output tensor, residual tensor or None)

        Note:
            When residual is None, returns (normalized_x, None)
            When residual is provided, returns (normalized_x, updated_residual)
            The updated residual is the input + residual for potential
            use in residual connections.
        """
        if residual is None:
            return self.rms_forward(x), None
            # [한국어] residual 없는 경우: x만 RMSNorm → (정규화된 x, None) 반환
            # 호출 패턴: hidden, _ = norm(hidden) — 첫 레이어 또는 residual 미사용 시
        else:
            return self.add_rms_forward(x, residual)
            # [한국어] residual 있는 경우: x+residual을 RMSNorm → (정규화된 합, 업데이트된 잔차) 반환
            # 호출 패턴: hidden, residual = norm(hidden, residual) — Pre-Norm 트랜스포머 레이어
