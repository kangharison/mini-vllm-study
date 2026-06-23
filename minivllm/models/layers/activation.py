# [한국어] 활성화 함수 레이어 모음 (activation.py)
#
# === 파일의 역할 ===
# 이 파일은 Transformer MLP 블록에서 사용되는 게이트형 활성화 함수를 구현한다.
# 주요 구현체는 SiluAndMul (SwiGLU 변형)로, MLP 입력 텐서를 절반으로 나눠
# 앞 절반(gate)에 SiLU 활성화를 적용하고 뒤 절반(up_proj)과 element-wise 곱을 수행한다.
# SiLU(x) = x * sigmoid(x)는 ReLU 대비 부드러운 비선형성을 제공하며,
# 게이트 메커니즘과 결합(SwiGLU)하면 모델의 표현력과 정보 선택성이 향상된다.
# 화웨이 NPU 환경에서는 npu_swiglu 융합 커널로 연산을 최적화한다.
#
# === 전체 아키텍처에서의 위치 ===
# 호출 체인(상위 → 하위):
#   QwenBase MLP.forward
#     → MergedColumnParallelLinear.forward (gate_proj + up_proj 병합 출력)
#     → SiluAndMul.forward (gate에 SiLU 후 up과 곱)
#     → RowParallelLinear.forward (down_proj)
# 실행 컨텍스트: Rank 0 메인 프로세스 및 Rank>0 worker 모두에서 실행.
# CUDA Graph capture 경로에서도 동일하게 호출됨 (정적 그래프에 포함).
# Prefill/Decode 모두 동일 forward 경로 사용 (분기 없음).
#
# === 타 모듈과의 연결 ===
# - 의존하는 모듈:
#     minivllm/utils/device.py (is_torch_npu_available — NPU 감지)
#     minivllm/utils/logger_utils.py (get_logger)
#     torch_npu.npu_swiglu (NPU 전용 융합 커널, 가용 시)
# - 이 파일에 의존하는 모듈:
#     minivllm/models/qwen_base.py (QwenMLP에서 SiluAndMul 사용)
#     minivllm/models/layers/__init__.py (외부 공개)
# - 데이터 흐름:
#     MergedColumnParallel 출력(gate||up, shape=[*, 2*intermediate_size])
#       → SiluAndMul → shape=[*, intermediate_size]
#       → RowParallel (down_proj) → hidden states
#
# === 주요 함수/구조체 요약 ===
# SiluAndMul          : SwiGLU 변형 활성화 모듈.
#                       입력의 마지막 차원을 절반으로 분할 후 SiLU(gate) * up 계산.
#   extra_repr()      : 빈 문자열 반환 (표시할 추가 정보 없음)
#   forward(x)        : 실제 SwiGLU 연산 수행 (NPU/CPU 분기)

"""Activation helper layers.

Provides small activation utilities used by model MLPs.

This module contains activation functions commonly used in transformer models,
particularly for gated architectures like SwiGLU variants.
"""

import torch  # [한국어] 텐서 연산 기반 패키지
import torch.nn as nn  # [한국어] nn.Module 기반 클래스
import torch.nn.functional as F  # [한국어] F.silu (SiLU 활성화 함수) 사용

from minivllm.utils.device import is_torch_npu_available  # [한국어] NPU 디바이스 가용 여부 감지
from minivllm.utils.logger_utils import get_logger  # [한국어] 모듈별 로거 생성

logger = get_logger(__name__)  # [한국어] 이 모듈용 로거 — NPU 커널 가용 여부 로깅

# Try to import NPU specific kernels
_NPU_SWIGLU_AVAILABLE = False  # [한국어] NPU SwiGLU 융합 커널(npu_swiglu) 가용 여부 플래그 초기화
if is_torch_npu_available():
    # [한국어] 화웨이 NPU 환경인 경우에만 torch_npu 임포트 시도
    try:
        import torch_npu  # [한국어] 화웨이 Ascend NPU용 PyTorch 확장 패키지

        if hasattr(torch_npu, "npu_swiglu"):
            # [한국어] npu_swiglu 커널 가용 여부 확인
            # 이 커널은 chunk→silu→mul 3단계를 단일 NPU 커널로 융합하여
            # 중간 텐서(x1, x2) 생성을 줄이고 메모리 대역폭을 절약한다.
            _NPU_SWIGLU_AVAILABLE = True  # [한국어] NPU 전용 커널 사용 가능으로 표시
            logger.info("NPU SwiGLU kernel available")  # [한국어] 가용 여부 로그 기록
    except ImportError:
        pass  # [한국어] torch_npu 패키지 없음 — 일반 PyTorch 경로로 폴백

__all__ = ["SiluAndMul"]  # [한국어] 이 모듈에서 외부에 공개하는 클래스 목록


class SiluAndMul(nn.Module):
    """Gated SiLU-style activation (SwiGLU variant).

    This activation function splits the input tensor in half along the last
    dimension, applies the SiLU (Sigmoid Linear Unit) activation to the first
    half, and multiplies it element-wise with the second half.

    The SiLU function is defined as: SiLU(x) = x * sigmoid(x)

    This creates a gated mechanism where one part of the input controls the flow
    of information from the other part, commonly used in modern transformer MLPs.

    Args:
        None

    Raises:
        ValueError: If the last dimension of input tensor is not even.

    Shape:
        - Input: (*, 2*D) where * means any number of dimensions and D is any positive integer
        - Output: (*, D), same shape as input but with last dimension halved

    Examples:
        >>> import torch
        >>> from minivllm.models.layers import SiluAndMul
        >>> activation = SiluAndMul()
        >>> x = torch.randn(2, 4, 64)  # Last dimension must be even
        >>> output = activation(x)
        >>> print(output.shape)  # torch.Size([2, 4, 32])
    """

    # [한국어]
    # SiluAndMul.__init__ - SwiGLU 활성화 모듈 초기화
    #
    # 학습 파라미터 없음 — 순수 함수형 연산 모듈.
    # nn.Module을 상속하여 모델 트리에 등록 가능하게 함.
    # 실행 컨텍스트: 모델 초기화 시 1회 실행.
    # 호출 체인: QwenMLP.__init__ → SiluAndMul.__init__
    def __init__(self) -> None:
        super().__init__()  # [한국어] nn.Module 기본 초기화 — 파라미터 등록 인프라 구성 (파라미터 없음)

    # [한국어]
    # extra_repr - PyTorch 모듈 출력 시 추가 정보 문자열 반환
    #
    # @return: 빈 문자열 — SiluAndMul은 표시할 추가 설정 파라미터 없음
    def extra_repr(self) -> str:
        return ""  # [한국어] 추가 정보 없음 — 모듈 출력 시 "SiluAndMul()" 만 표시

    # [한국어]
    # forward - SwiGLU 게이트 활성화 연산 수행
    #
    # @x     : 입력 텐서. shape=(*, 2*D). 마지막 차원이 짝수여야 함.
    #           실제 사용: shape=(total_tokens, 2*intermediate_size)
    #           예: intermediate_size=11008 (Llama-7B) → 마지막 차원=22016
    # @return: 활성화된 출력 텐서. shape=(*, D), 마지막 차원이 절반으로 줄어듦.
    #           실제 사용: shape=(total_tokens, intermediate_size)
    #
    # SwiGLU 게이트 메커니즘:
    #   1) x.chunk(2, dim=-1): 입력을 gate(x1)와 up_proj(x2) 절반으로 분할
    #   2) F.silu(x1): gate에 SiLU 활성화 적용 → SiLU(gate) = gate * sigmoid(gate)
    #   3) SiLU(gate) * x2: 활성화된 gate로 up_proj 값을 선택적으로 통과
    # 해석: gate 값이 큰 곳은 up_proj 정보를 많이 통과, 작은 곳은 억제 → 정보 선택성
    #
    # NPU 경로: npu_swiglu(x, dim=-1)로 chunk+silu+mul을 단일 커널에서 처리
    # CPU/CUDA 경로: chunk → F.silu → element-wise mul (3단계 순차 실행)
    #
    # 입력 유효성 검사: 마지막 차원이 홀수이면 ValueError 발생
    # 에러 경로: MergedColumnParallelLinear의 output_sizes 합이 홀수이면 여기서 오류 발생
    # 실행 컨텍스트: Prefill/Decode 모두 동일. Rank 0 및 worker 모두.
    # 호출 체인: QwenMLP.forward → SiluAndMul.forward → (npu_swiglu 또는 F.silu + mul)
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply gated SiLU activation.

        Args:
            x: Input tensor with shape (*, 2*D) where the last dimension
               must be even. The tensor will be split into two equal parts.

        Returns:
            Tensor with shape (*, D) after applying gated SiLU activation.

        Raises:
            ValueError: If the last dimension of x is not even.
        """
        if x.size(-1) % 2 != 0:
            raise ValueError(
                f"Input last dimension must be even for SiluAndMul, got {x.size(-1)}"
            )
            # [한국어] 마지막 차원이 홀수이면 chunk(2)로 균등 분할 불가 — 즉시 에러 발생
            # 이 에러가 발생했다면 MergedColumnParallelLinear의 output_sizes 설정 확인 필요

        # NPU optimization (after validation)
        if _NPU_SWIGLU_AVAILABLE and x.device.type == "npu":
            return torch_npu.npu_swiglu(x, dim=-1)
            # [한국어] NPU 융합 커널: chunk + SiLU + mul을 단일 커널로 처리
            # dim=-1: 마지막 차원을 기준으로 분할 (SiluAndMul의 표준 동작)
            # 일반 경로 대비 중간 텐서(x1, x2) 생성 없이 직접 계산 → 메모리/속도 최적화

        # Split input into two halves along the last dimension
        x1, x2 = x.chunk(2, dim=-1)
        # [한국어] 입력을 마지막 차원에서 균등하게 2개로 분할
        # x1: gate 프로젝션, shape=(*, D) — SiLU 활성화 적용 대상
        # x2: up 프로젝션, shape=(*, D) — gate 신호로 선택/억제되는 정보

        # Apply SiLU to first half and multiply with second half
        return F.silu(x1) * x2
        # [한국어] SwiGLU 연산: SiLU(gate) * up_proj
        # F.silu(x1): x1 * sigmoid(x1) — 부드러운 비선형 게이트 신호 생성
        # * x2: 게이트 신호로 up_proj 정보를 element-wise 선택
        # 결과 shape: (*, D) — 마지막 차원이 절반으로 줄어든 활성화 출력
