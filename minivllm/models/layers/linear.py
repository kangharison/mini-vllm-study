# [한국어] 텐서 병렬 지원 선형(Linear) 레이어 유틸리티 모음 (linear.py)
#
# === 파일의 역할 ===
# 이 파일은 mini-vLLM의 LLM 추론에서 사용되는 선형 레이어(y = xW^T + b)를 구현한다.
# 단순 복제형(ReplicatedLinear)부터 출력 차원 분할(ColumnParallelLinear),
# 입력 차원 분할(RowParallelLinear), Q/K/V 통합(QKVParallelLinear)까지 지원한다.
# Tensor Parallelism(텐서 병렬, 이하 TP) 하에서 대형 Linear 가중치를
# 여러 GPU에 분산하여 단일 GPU 메모리 한계를 넘기고, 집합 통신으로 결과를 합산한다.
# 모든 클래스는 `LinearBase`를 상속하여 TP 랭크/사이즈 감지와 weight_loader를 공유한다.
#
# === 전체 아키텍처에서의 위치 ===
# 호출 체인(상위 → 하위):
#   모델 레이어(QwenBase, GPT2, OPT 등)
#     → 이 파일의 클래스(ColumnParallelLinear / RowParallelLinear / QKVParallelLinear)
#         → F.linear (PyTorch 기본 행렬곱)
#         → dist.all_reduce (RowParallel 출력 합산, NCCL/HCCL/Gloo 백엔드)
# 실행 컨텍스트: Rank 0 메인 프로세스 및 Rank>0 worker 프로세스 모두에서 실행된다.
# 각 프로세스는 `tp_rank`에 따라 자신의 가중치 샤드(shard)만 보유하고 연산한다.
# CUDA Graph capture 경로에서도 동일하게 호출된다(가중치는 고정, 입력만 교체).
#
# === 타 모듈과의 연결 ===
# - 의존하는 모듈: torch.distributed (집합 통신), torch.nn.functional (행렬곱)
# - 이 파일에 의존하는 모듈:
#     minivllm/models/layers/embed_head.py (get_tensor_parallel_rank/size 임포트)
#     minivllm/models/qwen_base.py, opt.py, gpt2.py (QKVParallel, Merged, Row 사용)
# - 데이터 흐름: 입력 텐서 x (hidden states) → F.linear → 출력 (logits 또는 중간 활성)
#   ColumnParallel 계열: 입력은 전체 공유, 출력은 rank별 샤드
#   RowParallel: 입력은 rank별 샤드, 출력은 all_reduce 후 전체 합산
# - 가중치 로딩: models/manager.py → weight_loader() 호출 → 각 rank의 샤드만 param에 복사
#
# === 주요 함수/구조체 요약 ===
# divide()                      : 정수 나눗셈 (나머지 0 검증, TP 분할 크기 계산에 사용)
# get_tensor_parallel_rank()    : 현재 프로세스의 TP 랭크 반환 (분산 미초기화 시 0)
# get_tensor_parallel_world_size(): 전체 TP 프로세스 수 반환 (분산 미초기화 시 1)
# LinearBase                    : 공통 기반 클래스 (tp_rank/size 감지, weight/bias 파라미터 초기화)
# ReplicatedLinear              : 모든 rank에 동일 가중치 복제 (TP 분할 없음)
# ColumnParallelLinear          : 출력 차원을 TP 수로 분할 (각 rank는 out/tp_size 열 담당)
# MergedColumnParallelLinear    : 여러 ColumnParallel 출력을 하나의 가중치로 병합 (gate+up)
# QKVParallelLinear             : Q/K/V 프로젝션을 단일 ColumnParallel로 통합
# RowParallelLinear             : 입력 차원을 TP 수로 분할, all_reduce로 전체 출력 합산

"""Linear layer utilities with tensor-parallel support.

This module provides various linear layer implementations optimized for distributed training and inference,
including replicated, column-parallel, row-parallel, and specialized QKV linear layers.
"""

import torch  # [한국어] PyTorch 기본 텐서/모듈 패키지 — 모든 텐서 연산의 기반
import torch.distributed as dist  # [한국어] 집합 통신(all_reduce, gather 등) — TP 랭크 간 결과 합산
import torch.nn.functional as F  # [한국어] F.linear, F.embedding 등 함수형 API — 순방향 연산
from torch import nn  # [한국어] nn.Module, nn.Parameter 등 레이어 추상화

__all__ = [
    "LinearBase",
    "ReplicatedLinear",
    "ColumnParallelLinear",
    "MergedColumnParallelLinear",
    "QKVParallelLinear",
    "RowParallelLinear",
    "divide",
]


# [한국어]
# divide - 두 정수를 나누되, 나머지가 0인지 검증한 뒤 몫을 반환
#
# @numerator   : 피제수 (예: output_size)
# @denominator : 제수 (예: tp_size)
# @return      : numerator // denominator. 나머지가 0이 아니면 ValueError 발생.
#
# TP 분할 시 가중치 차원이 tp_size로 정확히 나누어떨어지는지 보장하기 위해 사용.
# 나누어떨어지지 않으면 각 rank가 담당하는 샤드 크기가 달라져 gather 시 오류 발생.
# 호출 체인: ColumnParallelLinear.__init__ → divide() / QKVParallelLinear.__init__ → divide()
def divide(numerator: int, denominator: int) -> int:
    """Divide two integers with divisibility check.

    Args:
        numerator: The dividend.
        denominator: The divisor.

    Returns:
        The quotient.

    Raises:
        ValueError: If numerator is not divisible by denominator.
    """
    if numerator % denominator != 0:  # [한국어] 나머지가 0이 아니면 TP 분할 불가 — 즉시 예외 발생
        raise ValueError(f"{numerator} is not divisible by {denominator}")
    return numerator // denominator  # [한국어] 정확히 나누어지는 경우에만 몫 반환


# [한국어]
# get_tensor_parallel_rank - 현재 프로세스의 TP 랭크를 반환
#
# @return: int — TP 랭크 (0~tp_size-1). 분산 미초기화 또는 예외 시 0 반환.
#
# dist.get_rank()는 분산 프로세스 그룹에서의 현재 rank를 반환한다.
# 단일 GPU(tp_size=1)나 테스트 환경에서는 dist가 초기화되지 않으므로 0을 반환.
# 이 값은 LinearBase.__init__에서 self.tp_rank에 저장되어 weight_loader/forward에 사용된다.
# 호출 체인: LinearBase.__init__ / ColumnParallelLinear.__init__ → get_tensor_parallel_rank()
def get_tensor_parallel_rank() -> int:
    """Get the current tensor-parallel rank (0 if not distributed)."""
    try:
        return dist.get_rank() if dist.is_initialized() else 0  # [한국어] 분산 초기화 여부 확인 후 rank 반환
    except Exception:
        return 0  # [한국어] 예외 발생 시(예: 그룹 없음) 단일 GPU로 간주하여 0 반환


# [한국어]
# get_tensor_parallel_world_size - 전체 TP 프로세스 수(world size)를 반환
#
# @return: int — 총 TP 프로세스 수. 분산 미초기화 또는 예외 시 1 반환.
#
# dist.get_world_size()는 현재 프로세스 그룹의 총 프로세스 수를 반환한다.
# ColumnParallelLinear/RowParallelLinear에서 샤드 크기 계산(output_size // tp_size)에 사용.
# 단일 GPU 환경에서는 1을 반환하여 TP 분할 없이 전체 가중치를 그대로 사용.
# 호출 체인: LinearBase.__init__ / ColumnParallelLinear.__init__ → get_tensor_parallel_world_size()
def get_tensor_parallel_world_size() -> int:
    """Get the tensor-parallel world size (1 if not distributed)."""
    try:
        return dist.get_world_size() if dist.is_initialized() else 1  # [한국어] 분산 초기화 여부 확인 후 world size 반환
    except Exception:
        return 1  # [한국어] 예외 발생 시 단일 GPU로 간주하여 1 반환


class LinearBase(nn.Module):
    """Base class for tensor-parallel linear layers.

    This class provides common functionality for distributed linear layers,
    including tensor-parallel rank/size detection and weight loading.

    Attributes:
        tp_rank: Tensor-parallel rank of current process.
        tp_size: Total number of tensor-parallel processes.
        tp_dim: Dimension along which to shard (0 for column, 1 for row).
        input_size: Input dimension of the linear layer.
        output_size: Output dimension of the linear layer.
        weight: Weight parameter of the linear layer.
        bias: Optional bias parameter of the linear layer.
    """

    # [한국어]
    # LinearBase.__init__ - 텐서 병렬 선형 레이어의 공통 초기화
    #
    # @input_size  : 선형 레이어의 입력 차원 수 (예: hidden_size)
    # @output_size : 선형 레이어의 출력 차원 수. 서브클래스가 tp_size로 나눈 샤드 크기를 전달.
    # @bias        : bias 파라미터 포함 여부. 대부분의 LLM Linear는 bias=False.
    # @tp_dim      : 가중치를 샤딩하는 차원 (0=열 방향/ColumnParallel, 1=행 방향/RowParallel, None=복제)
    # @return      : 없음 (nn.Module 초기화)
    #
    # TP 랭크/사이즈를 감지하고, 출력/입력 크기를 저장하며, weight와 bias 파라미터를 생성한다.
    # weight.weight_loader 속성에 자신의 weight_loader를 부착 — 모델 로더가 동적 호출 가능.
    # 실행 컨텍스트: 모델 초기화 시 Rank 0 및 모든 worker에서 각자 실행된다.
    # 호출 체인: 서브클래스.__init__ → super().__init__() → get_tensor_parallel_rank/size()
    def __init__(
        self,
        input_size: int,
        output_size: int,
        bias: bool = False,
        tp_dim: int | None = None,
    ) -> None:
        super().__init__()  # [한국어] nn.Module 기본 초기화 — 파라미터 등록 인프라 구성
        self.input_size = input_size   # [한국어] 입력 차원 수 저장 (extra_repr에서 디버깅용 출력)
        self.output_size = output_size  # [한국어] 이 rank의 출력 차원 수 (전체의 1/tp_size)
        self.tp_dim: int | None = tp_dim  # [한국어] 샤딩 축: 0=ColumnParallel, 1=RowParallel, None=복제
        # Use common helper functions for TP rank/size
        self.tp_rank: int = get_tensor_parallel_rank()    # [한국어] 현재 프로세스의 TP 랭크 (0~tp_size-1)
        self.tp_size: int = get_tensor_parallel_world_size()  # [한국어] 전체 TP 프로세스 수

        self.weight: nn.Parameter = nn.Parameter(torch.empty(output_size, input_size))
        # [한국어] 가중치 파라미터 생성: shape=(output_size, input_size)
        # F.linear(x, W)는 x @ W.T를 계산하므로, W는 (out, in) 형태로 저장됨.
        # 이 rank는 output_size = 전체_out / tp_size 개의 출력 행만 담당.
        self.weight.weight_loader = self.weight_loader  # type: ignore
        # [한국어] weight_loader 속성을 파라미터에 부착 — 모델 로더(models/manager.py)가
        # param.weight_loader(param, loaded_weight, ...)로 동적 호출하여 이 rank 몫만 복사.

        if bias:
            self.bias: nn.Parameter | None = nn.Parameter(torch.empty(output_size))
            # [한국어] bias 파라미터 생성: shape=(output_size,)
            # RowParallelLinear에서는 rank 0만 bias를 더하므로 로딩 시 분기 처리됨.
            self.bias.weight_loader = self.weight_loader  # type: ignore
            # [한국어] bias도 동일한 weight_loader를 부착하여 샤딩 로직 공유
        else:
            self.register_parameter("bias", None)
            # [한국어] bias=False일 때 명시적으로 None으로 등록 — forward에서 F.linear에 None 전달

    # [한국어]
    # extra_repr - PyTorch 모듈 출력 시 표시할 추가 정보 문자열 반환
    #
    # @return: str — input_size, output_size, bias 유무, tp_dim, tp_size를 포함한 문자열
    #
    # print(model) 시 각 레이어의 파라미터를 요약해서 보여주는 용도.
    # 디버깅 및 아키텍처 확인에 사용되며, 코드 로직에는 영향 없음.
    def extra_repr(self) -> str:
        return f"input_size={self.input_size}, output_size={self.output_size}, bias={self.bias is not None}, tp_dim={self.tp_dim}, tp_size={self.tp_size}"

    # [한국어]
    # forward - 순방향 전달 (서브클래스에서 반드시 구현)
    #
    # @x     : 입력 텐서, shape=(..., input_size)
    # @return: 출력 텐서 (서브클래스에서 정의)
    #
    # 기반 클래스는 NotImplementedError를 발생시켜 서브클래스 구현을 강제.
    # 각 서브클래스(ReplicatedLinear, ColumnParallel, RowParallel)에서 실제 연산 수행.
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass - to be implemented by subclasses."""
        raise NotImplementedError("Subclasses must implement forward method")

    # [한국어]
    # weight_loader - 체크포인트에서 가중치를 로드하는 메서드 (서브클래스에서 반드시 구현)
    #
    # @param          : 이 rank의 파라미터 (nn.Parameter)
    # @loaded_weight  : 전체 체크포인트 가중치 텐서
    # @return         : 없음 (param.data를 in-place로 갱신)
    #
    # 서브클래스별로 자신의 tp_rank 몫에 해당하는 슬라이스만 param.data에 복사.
    # 모델 로더(manager.py)에서 param.weight_loader(param, loaded_weight, ...)로 호출됨.
    def weight_loader(
        self, param: nn.Parameter, loaded_weight: torch.Tensor, *args, **kwargs
    ) -> None:
        """Load weights - to be implemented by subclasses."""
        raise NotImplementedError("Subclasses must implement weight_loader method")


class ReplicatedLinear(LinearBase):
    """Standard dense linear layer replicated across tensor-parallel ranks."""

    # [한국어]
    # ReplicatedLinear.__init__ - 복제형 선형 레이어 초기화
    #
    # @input_size  : 입력 차원 수
    # @output_size : 출력 차원 수 (TP 분할 없이 전체를 각 rank가 보유)
    # @bias        : bias 포함 여부
    #
    # TP 분할을 하지 않고 모든 rank가 동일한 전체 가중치를 보유한다.
    # 작은 레이어나 TP 이점이 없는 레이어(예: 어텐션 후 작은 projection)에 사용.
    # tp_dim=None으로 LinearBase를 초기화하여 샤딩 없음을 명시.
    def __init__(
        self,
        input_size: int,
        output_size: int,
        bias: bool = False,
    ) -> None:
        super().__init__(input_size, output_size, bias)
        # [한국어] tp_dim=None(기본값)으로 LinearBase 초기화 — 샤딩 없이 전체 가중치 보유

    # [한국어]
    # weight_loader - 복제형 레이어의 가중치 로드 (모든 rank에 동일하게 복사)
    #
    # @param          : 이 rank의 파라미터
    # @loaded_weight  : 체크포인트에서 읽은 전체 가중치 텐서
    #
    # 샤딩 없이 loaded_weight 전체를 param에 복사한다.
    # 모든 rank가 동일한 가중치를 가지므로 집합 통신 없이도 일관성 유지.
    def weight_loader(
        self, param: nn.Parameter, loaded_weight: torch.Tensor, *args, **kwargs
    ) -> None:
        """Load replicated weights (same across all ranks)."""
        param.data.copy_(loaded_weight)
        # [한국어] loaded_weight 전체를 param.data에 복사 — TP 분할 없이 모든 rank가 동일 가중치 보유

    # [한국어]
    # forward - 복제형 선형 변환 수행 (TP 통신 없음)
    #
    # @x     : 입력 텐서, shape=(..., input_size)
    # @return: F.linear(x, W, b) 결과, shape=(..., output_size)
    #
    # 모든 rank가 동일한 연산을 수행하므로 all_reduce 불필요.
    # F.linear(x, W, b)는 내부적으로 x @ W.T + b를 계산한다.
    # 호출 체인: 상위 레이어 forward → ReplicatedLinear.forward → F.linear
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply linear transformation."""
        return F.linear(x, self.weight, self.bias)
        # [한국어] y = x @ W.T + b (bias=None이면 편향 없음) — 복제이므로 통신 없음


class ColumnParallelLinear(LinearBase):
    """Column-parallel linear layer that shards output columns across ranks.

    This layer splits the output dimension across tensor-parallel ranks,
    allowing larger models to fit in distributed memory.
    """

    # [한국어]
    # ColumnParallelLinear.__init__ - 열 방향 병렬 선형 레이어 초기화
    #
    # @input_size  : 전체 입력 차원 수 (모든 rank 공유 — 입력은 분할 안 함)
    # @output_size : 전체 출력 차원 수 (tp_size로 나눠 각 rank가 1/tp_size 담당)
    # @bias        : bias 포함 여부
    #
    # 출력 차원을 tp_size로 균등 분할하여 각 rank는 output_size/tp_size 개의 출력을 계산.
    # 입력은 모든 rank가 동일하게 받는다 (복제 입력 → 분할 출력).
    # all-gather를 통해 전체 출력을 모을 수 있지만, 보통 다음 RowParallel에 직접 연결.
    # tp_dim=0으로 LinearBase 초기화 → weight_loader에서 dim=0(출력 행) 방향으로 슬라이싱.
    # 호출 체인: 모델 레이어 __init__ → ColumnParallelLinear.__init__ → divide() → LinearBase.__init__
    def __init__(
        self,
        input_size: int,
        output_size: int,
        bias: bool = False,
    ) -> None:
        tp_size = get_tensor_parallel_world_size()  # [한국어] 전체 TP 프로세스 수 조회
        super().__init__(input_size, divide(output_size, tp_size), bias, 0)
        # [한국어] output_size를 tp_size로 나눠 이 rank의 출력 샤드 크기 계산 (divide로 나머지 0 검증)
        # tp_dim=0: weight의 dim=0(출력 행) 방향으로 샤딩함을 LinearBase에 알림

    # [한국어]
    # weight_loader - 열 방향 병렬 가중치 로드
    #
    # @param          : 이 rank의 파라미터 (shape: [out/tp_size, in])
    # @loaded_weight  : 전체 체크포인트 가중치 (shape: [out, in])
    #
    # loaded_weight에서 이 rank의 tp_rank번째 슬라이스를 잘라(narrow) param에 복사.
    # narrow(dim=0, start=tp_rank * shard_size, length=shard_size)로 해당 rank의 출력 행만 추출.
    # 호출 체인: models/manager.py → param.weight_loader(param, loaded_weight) → 여기
    def weight_loader(
        self, param: nn.Parameter, loaded_weight: torch.Tensor, *args, **kwargs
    ) -> None:
        """Load column-sharded weights."""
        param_data = param.data  # [한국어] 이 rank의 파라미터 데이터 참조
        if self.tp_dim is None:
            raise ValueError("tp_dim must be set for column-parallel layers")
        shard_size = param_data.size(self.tp_dim)  # [한국어] 이 rank가 담당하는 샤드 크기 (out/tp_size)
        start_idx = self.tp_rank * shard_size       # [한국어] 전체 가중치에서 이 rank의 시작 인덱스
        loaded_weight = loaded_weight.narrow(self.tp_dim, start_idx, shard_size)
        # [한국어] narrow(): dim=0 방향에서 [start_idx : start_idx+shard_size] 범위만 추출 — 메모리 복사 없이 뷰 생성
        param_data.copy_(loaded_weight)
        # [한국어] 추출한 슬라이스를 이 rank의 파라미터에 in-place 복사

    # [한국어]
    # forward - 열 방향 병렬 선형 변환 수행 (통신 없음)
    #
    # @x     : 입력 텐서, shape=(..., input_size). 모든 rank가 동일한 입력을 받음.
    # @return: 부분 출력 텐서, shape=(..., output_size/tp_size). 이 rank의 열 샤드만 포함.
    #
    # 각 rank는 자신이 담당하는 출력 열만 계산하므로 all_reduce 불필요.
    # 결과를 모으려면 호출자가 all-gather를 수행해야 하지만,
    # 보통 바로 다음 RowParallelLinear에 입력으로 전달되어 통신을 줄인다.
    # 호출 체인: 상위 forward → ColumnParallelLinear.forward → F.linear
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply column-parallel linear transformation."""
        return F.linear(x, self.weight, self.bias)
        # [한국어] y = x @ W.T + b. W는 (out/tp_size, in) — 이 rank의 열 샤드만 계산


class MergedColumnParallelLinear(ColumnParallelLinear):
    """Merged column-parallel linear that concatenates multiple column
    outputs (e.g., gate and up projections) into a single weight tensor.
    """

    # [한국어]
    # MergedColumnParallelLinear.__init__ - 복수 ColumnParallel 출력을 하나로 병합한 레이어 초기화
    #
    # @input_size   : 입력 차원 수 (공통)
    # @output_sizes : 각 서브 프로젝션의 출력 크기 목록 (예: [intermediate_size, intermediate_size])
    # @bias         : bias 포함 여부
    #
    # SwiGLU MLP의 gate_proj와 up_proj를 하나의 가중치로 통합하여 커널 런치 수를 줄인다.
    # 총 출력 크기 = sum(output_sizes). 각 rank는 sum/tp_size 개의 출력 담당.
    # weight_loader에서 loaded_shard_id로 어느 서브 프로젝션인지 지정받아 올바른 오프셋에 로드.
    # 호출 체인: QwenBase MLP __init__ → MergedColumnParallelLinear.__init__
    def __init__(
        self,
        input_size: int,
        output_sizes: list[int],
        bias: bool = False,
    ) -> None:
        self.output_sizes: list[int] = output_sizes
        # [한국어] 각 서브 프로젝션의 원래 출력 크기 저장 — weight_loader에서 오프셋 계산에 사용
        super().__init__(input_size, sum(output_sizes), bias)
        # [한국어] 합산된 출력 크기로 ColumnParallelLinear 초기화 — 가중치는 [sum/tp_size, in] 형태

    # [한국어]
    # weight_loader - 병합 열 방향 병렬 가중치 로드
    #
    # @param            : 이 rank의 파라미터 (shape: [sum(output_sizes)/tp_size, in])
    # @loaded_weight    : 한 서브 프로젝션의 전체 체크포인트 가중치 (shape: [output_sizes[i], in])
    # @loaded_shard_id  : 로드할 서브 프로젝션 인덱스 (0=gate_proj, 1=up_proj 등)
    #
    # 병합된 가중치 행렬에서 loaded_shard_id번째 서브 프로젝션의 위치(offset)를 계산하고,
    # loaded_weight에서 이 rank의 tp_rank번째 청크를 추출하여 해당 오프셋에 복사.
    # 예: output_sizes=[4096, 4096], tp_size=2, tp_rank=1, loaded_shard_id=1 →
    #   shard_offset = 4096/2 + 4096/2 = (0 + 4096)//2 = 2048 (rank1의 up_proj 시작)
    # 호출 체인: models/manager.py → param.weight_loader(param, loaded_weight, loaded_shard_id=i)
    def weight_loader(
        self,
        param: nn.Parameter,
        loaded_weight: torch.Tensor,
        loaded_shard_id: int = 0,
        *args,
        **kwargs,
    ) -> None:
        """Load weights for merged column-parallel layers.

        Args:
            param: The parameter to load into.
            loaded_weight: The weight tensor to load from.
            loaded_shard_id: The index of the shard to load (default: 0).
        """
        param_data = param.data  # [한국어] 이 rank의 병합 파라미터 데이터 참조
        if self.tp_dim is None:
            raise ValueError("tp_dim must be set for column-parallel layers")
        shard_offset = sum(self.output_sizes[:loaded_shard_id]) // self.tp_size
        # [한국어] 이 서브 프로젝션이 병합 가중치 내에서 시작하는 오프셋 계산
        # sum(output_sizes[:i])는 이전 서브 프로젝션들의 합산 크기
        # // tp_size: 각 rank의 가중치 행렬에서의 위치로 변환
        shard_size = self.output_sizes[loaded_shard_id] // self.tp_size
        # [한국어] 이 서브 프로젝션에서 이 rank가 담당하는 행 수
        param_data = param_data.narrow(self.tp_dim, shard_offset, shard_size)
        # [한국어] 병합 파라미터에서 이 서브 프로젝션의 위치에 해당하는 뷰(view) 추출
        loaded_weight = loaded_weight.chunk(self.tp_size, self.tp_dim)[self.tp_rank]
        # [한국어] 체크포인트 가중치를 tp_size 청크로 분할 후 이 rank의 청크 선택
        # chunk()는 균등 분할 → 각 rank가 자신의 몫만 추출
        param_data.copy_(loaded_weight)
        # [한국어] 추출한 청크를 병합 파라미터의 해당 위치에 in-place 복사


class QKVParallelLinear(ColumnParallelLinear):
    """Specialized parallel linear layer that packs Q, K, V projections.

    The output layout is: [Q(=num_heads), K(=num_kv_heads), V(=num_kv_heads)]
    spread across TP ranks. This fusion improves performance by reducing
    the number of kernel launches.
    """

    # [한국어]
    # QKVParallelLinear.__init__ - Q/K/V 프로젝션 통합 선형 레이어 초기화
    #
    # @hidden_size         : 모델의 hidden 차원 수 (입력 크기)
    # @head_size           : 어텐션 헤드 하나의 차원 수 (예: 128)
    # @total_num_heads     : 전체 Q 헤드 수 (예: 32)
    # @total_num_kv_heads  : 전체 K/V 헤드 수. None이면 total_num_heads와 동일 (MHA 방식)
    # @bias                : bias 포함 여부
    #
    # GQA(Grouped Query Attention, Qwen2 등) 지원:
    #   Q 헤드와 K/V 헤드 수가 다를 수 있음 (total_num_kv_heads < total_num_heads).
    # 출력 레이아웃: [Q 샤드 | K 샤드 | V 샤드] (dim=0 방향으로 연결)
    #   각 rank에서 Q: num_heads * head_size, K: num_kv_heads * head_size, V: num_kv_heads * head_size
    # 전체 출력 크기 = (total_num_heads + 2 * total_num_kv_heads) * head_size
    # 호출 체인: QwenBase Attention __init__ → QKVParallelLinear.__init__
    def __init__(
        self,
        hidden_size: int,
        head_size: int,
        total_num_heads: int,
        total_num_kv_heads: int | None = None,
        bias: bool = False,
    ) -> None:
        tp_size = get_tensor_parallel_world_size()  # [한국어] 전체 TP 프로세스 수 조회
        total_num_kv_heads = total_num_kv_heads or total_num_heads
        # [한국어] MHA(Multi-Head Attention)의 경우 kv_heads=num_heads, GQA는 kv_heads < num_heads
        self.head_size: int = head_size  # [한국어] 헤드당 차원 수 저장 — weight_loader의 오프셋 계산에 사용
        self.num_heads: int = divide(total_num_heads, tp_size)
        # [한국어] 이 rank가 담당하는 Q 헤드 수 = total_num_heads / tp_size
        self.num_kv_heads: int = divide(total_num_kv_heads, tp_size)
        # [한국어] 이 rank가 담당하는 K/V 헤드 수 = total_num_kv_heads / tp_size
        output_size = (total_num_heads + 2 * total_num_kv_heads) * self.head_size
        # [한국어] Q+K+V 전체 출력 크기: Q 헤드 수 + K 헤드 수 + V 헤드 수, 각 head_size 곱
        # ColumnParallelLinear가 이를 tp_size로 나눠 각 rank의 실제 출력 크기 계산
        super().__init__(hidden_size, output_size, bias)
        # [한국어] ColumnParallelLinear 초기화 — 가중치 shape: [(Q+K+V)//tp_size * head_size, hidden_size]

    # [한국어]
    # weight_loader - Q/K/V 통합 레이어의 가중치 로드
    #
    # @param            : 이 rank의 통합 파라미터 (shape: [(num_heads+2*num_kv_heads)*head_size, hidden_size])
    # @loaded_weight    : Q 또는 K 또는 V 중 하나의 체크포인트 가중치
    # @loaded_shard_id  : 'q', 'k', 'v' 중 하나 — 어느 프로젝션 가중치인지 지정
    #
    # 통합 가중치 내 레이아웃: [Q 블록 | K 블록 | V 블록]
    #   Q 블록: [0, num_heads * head_size)
    #   K 블록: [num_heads * head_size, (num_heads + num_kv_heads) * head_size)
    #   V 블록: [(num_heads + num_kv_heads) * head_size, (num_heads + 2*num_kv_heads) * head_size)
    # 각 블록에서 이 rank의 tp_rank번째 청크를 추출하여 해당 위치에 복사.
    # 호출 체인: models/manager.py → param.weight_loader(param, loaded_weight, loaded_shard_id='q')
    def weight_loader(
        self,
        param: nn.Parameter,
        loaded_weight: torch.Tensor,
        loaded_shard_id: str | None = None,
        *args,
        **kwargs,
    ) -> None:
        """Load QKV weights with proper sharding.

        Args:
            param: The parameter to load into.
            loaded_weight: The weight tensor to load from.
            loaded_shard_id: One of 'q', 'k', 'v' to specify which projection to load.
        """
        if loaded_shard_id is None:
            raise ValueError("loaded_shard_id must be provided for QKVParallelLinear")
            # [한국어] Q/K/V 구분 없이 로드하면 오프셋 계산 불가 — 명시적 지정 필수

        param_data = param.data  # [한국어] 이 rank의 통합 파라미터 데이터 참조
        assert loaded_shard_id in [
            "q",
            "k",
            "v",
        ], f"Invalid shard_id: {loaded_shard_id}"
        # [한국어] 유효하지 않은 shard_id 즉시 차단

        if loaded_shard_id == "q":
            shard_size = self.num_heads * self.head_size
            # [한국어] Q 블록 크기: 이 rank의 Q 헤드 수 × head_size
            shard_offset = 0
            # [한국어] Q 블록은 통합 가중치의 시작(offset=0)에 위치
        elif loaded_shard_id == "k":
            shard_size = self.num_kv_heads * self.head_size
            # [한국어] K 블록 크기: 이 rank의 K 헤드 수 × head_size
            shard_offset = self.num_heads * self.head_size
            # [한국어] K 블록은 Q 블록 바로 뒤에 위치
        else:  # 'v'
            shard_size = self.num_kv_heads * self.head_size
            # [한국어] V 블록 크기: 이 rank의 V 헤드 수 × head_size
            shard_offset = (
                self.num_heads * self.head_size + self.num_kv_heads * self.head_size
            )
            # [한국어] V 블록은 Q+K 블록 뒤에 위치

        if self.tp_dim is None:
            raise ValueError("tp_dim must be set for column-parallel layers")
        param_data = param_data.narrow(self.tp_dim, shard_offset, shard_size)
        # [한국어] 통합 파라미터에서 해당 Q/K/V 블록의 뷰(view) 추출
        loaded_weight = loaded_weight.chunk(self.tp_size, self.tp_dim)[self.tp_rank]
        # [한국어] 체크포인트 가중치를 tp_size 청크로 균등 분할 후 이 rank의 청크 선택
        param_data.copy_(loaded_weight)
        # [한국어] 추출한 청크를 통합 파라미터의 해당 Q/K/V 블록 위치에 in-place 복사

    # [한국어]
    # extra_repr - 디버깅용 QKV 레이어 정보 문자열 반환
    #
    # @return: str — hidden_size, head_size, num_heads, num_kv_heads, bias 유무, tp_size 포함
    #
    # QKVParallelLinear는 ColumnParallelLinear와 다른 구조이므로 extra_repr를 재정의.
    # GQA에서 Q/KV 헤드 수 차이를 명시적으로 보여준다.
    def extra_repr(self) -> str:
        return (
            f"hidden_size={self.input_size}, head_size={self.head_size}, "
            f"num_heads={self.num_heads}, num_kv_heads={self.num_kv_heads}, "
            f"bias={self.bias is not None}, tp_size={self.tp_size}"
        )


class RowParallelLinear(LinearBase):
    """Row-parallel linear layer that shards input features across ranks.

    This layer splits the input dimension across tensor-parallel ranks
    and performs an all-reduce on the output.
    """

    # [한국어]
    # RowParallelLinear.__init__ - 행 방향 병렬 선형 레이어 초기화
    #
    # @input_size  : 전체 입력 차원 수 (tp_size로 나눠 각 rank가 일부 입력 담당)
    # @output_size : 전체 출력 차원 수 (분할 없음 — 모든 rank가 같은 크기 출력 후 all_reduce)
    # @bias        : bias 포함 여부
    #
    # 입력 차원을 tp_size로 분할하여 각 rank는 input_size/tp_size 개의 입력 피처만 처리.
    # 출력은 각 rank의 부분 합산(partial sum) → all_reduce로 전체 합산.
    # ColumnParallelLinear 뒤에 오는 것이 일반적:
    #   ColumnParallel(복제 입력 → 분할 출력) → RowParallel(분할 입력 → all_reduce 출력)
    # tp_dim=1로 LinearBase 초기화 → weight_loader에서 dim=1(입력 열) 방향으로 슬라이싱.
    # 호출 체인: QwenBase Attention/MLP __init__ → RowParallelLinear.__init__
    def __init__(
        self,
        input_size: int,
        output_size: int,
        bias: bool = False,
    ) -> None:
        tp_size = get_tensor_parallel_world_size()  # [한국어] 전체 TP 프로세스 수 조회
        super().__init__(divide(input_size, tp_size), output_size, bias, 1)
        # [한국어] input_size를 tp_size로 나눠 이 rank의 입력 샤드 크기 계산 (divide로 나머지 0 검증)
        # tp_dim=1: weight의 dim=1(입력 열) 방향으로 샤딩함을 LinearBase에 알림
        # weight shape: (output_size, input_size/tp_size)

    # [한국어]
    # weight_loader - 행 방향 병렬 가중치 로드
    #
    # @param          : 이 rank의 파라미터 (shape: [out, in/tp_size] 또는 bias [out])
    # @loaded_weight  : 전체 체크포인트 가중치 (shape: [out, in] 또는 bias [out])
    #
    # bias는 TP 분할 없이 rank 0에만 로드 (나머지 rank는 0 기여 → all_reduce 후 중복 방지).
    # 가중치는 dim=1(입력 축) 방향으로 이 rank의 tp_rank번째 슬라이스를 추출하여 복사.
    # 에러 경로: tp_dim=None이면 ValueError (설정 오류)
    def weight_loader(
        self, param: nn.Parameter, loaded_weight: torch.Tensor, *args, **kwargs
    ) -> None:
        """Load row-sharded weights."""
        # Handle bias (not sharded for RowParallelLinear)
        if param.data.dim() == 1:
            # [한국어] bias는 1차원 벡터 — TP 분할 대상이 아님
            if self.tp_rank == 0:
                param.data.copy_(loaded_weight)
                # [한국어] bias는 rank 0에만 로드 — forward에서 rank 0만 bias를 더하므로 중복 덧셈 방지
            return  # [한국어] bias 처리 완료 — 이후 가중치 슬라이싱 로직 건너뜀

        param_data = param.data  # [한국어] 이 rank의 가중치 파라미터 데이터 참조
        if self.tp_dim is None:
            raise ValueError("tp_dim must be set for row-parallel layers")
        shard_size = param_data.size(self.tp_dim)  # [한국어] 이 rank의 입력 샤드 크기 (in/tp_size)
        start_idx = self.tp_rank * shard_size       # [한국어] 전체 가중치에서 이 rank의 입력 열 시작 인덱스
        loaded_weight = loaded_weight.narrow(self.tp_dim, start_idx, shard_size)
        # [한국어] dim=1 방향에서 [start_idx : start_idx+shard_size] 범위 추출 — 이 rank의 입력 열 샤드
        param_data.copy_(loaded_weight)
        # [한국어] 추출한 슬라이스를 이 rank의 파라미터에 in-place 복사

    # [한국어]
    # forward - 행 방향 병렬 선형 변환 수행 (all_reduce로 전체 출력 합산)
    #
    # @x     : 입력 텐서, shape=(..., input_size/tp_size). ColumnParallel의 출력을 그대로 받음.
    # @return: 전체 출력 텐서, shape=(..., output_size). all_reduce 후 모든 rank가 동일한 값.
    #
    # 각 rank는 자신의 입력 샤드에 대한 부분 합산을 계산:
    #   y_partial = x_shard @ W_shard.T (shape: [..., output_size])
    # all_reduce로 모든 rank의 y_partial을 합산 → y = sum(y_partial_i) = 전체 행렬곱 결과.
    # bias는 rank 0만 더하므로 all_reduce 전에 적용 (rank 0에만 loaded_bias가 있음).
    # tp_size=1 (단일 GPU)이면 all_reduce 생략 — 불필요한 통신 오버헤드 제거.
    # 호출 체인: 상위 forward → RowParallelLinear.forward → F.linear → dist.all_reduce
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply row-parallel linear transformation with all-reduce."""
        y = F.linear(x, self.weight, self.bias if self.tp_rank == 0 else None)
        # [한국어] 부분 합산 계산: y_partial = x_shard @ W_shard.T
        # bias는 rank 0에만 적용 (rank 0만 loaded_weight에서 bias를 로드했으므로)
        # 나머지 rank는 bias=None — 중복 덧셈 방지
        if self.tp_size > 1:
            dist.all_reduce(y)
            # [한국어] NCCL/HCCL/Gloo 집합 통신으로 모든 rank의 y_partial을 합산
            # 기본 연산은 SUM → y = y_0 + y_1 + ... + y_{tp_size-1} = 전체 행렬곱 결과
            # TP=1이면 all_reduce 생략 (단일 GPU에서 불필요한 통신 비용 제거)
        return y  # [한국어] 합산된 전체 출력 반환 — 모든 rank가 동일한 y 보유
