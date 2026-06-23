# [한국어] 임베딩 및 LM Head 레이어 (텐서 병렬 지원) (embed_head.py)
#
# === 파일의 역할 ===
# 이 파일은 LLM의 입출력 레이어를 구현한다.
# VocabParallelEmbedding은 토큰 ID → hidden 벡터 변환(임베딩 조회)을 vocab 차원으로 TP 분할한다.
# ParallelLMHead는 hidden 벡터 → 어휘 전체의 로짓(logit) 변환(언어 모델 헤드)을 TP 분할한다.
# 두 클래스 모두 각 rank가 어휘의 일부(vocab_start_idx~vocab_end_idx)만 담당하고,
# all_reduce(임베딩) 또는 all_gather(LM Head)로 결과를 합산/수집한다.
# mini-vLLM에서는 임베딩 가중치와 LM Head 가중치를 별도로 관리한다.
#
# === 전체 아키텍처에서의 위치 ===
# 호출 체인(상위 → 하위):
#   QwenBase/GPT2/OPT 모델 forward
#     → VocabParallelEmbedding.forward (입력 토큰 → hidden states, 모델 최전단)
#     → [여러 Transformer 레이어]
#     → ParallelLMHead.forward (마지막 hidden → 어휘 로짓, 모델 최후단)
# 가중치 로딩: models/manager.py → weight_loader() 호출
# 실행 컨텍스트: Rank 0 메인 프로세스 및 Rank>0 worker 모두에서 실행.
# ParallelLMHead.forward에서는 Rank 0만 완전한 로짓을 반환하고 나머지 rank는 None 반환.
# CUDA Graph capture 시에도 동일 경로 실행 (입력 버퍼만 교체).
#
# === 타 모듈과의 연결 ===
# - 의존하는 모듈:
#     minivllm/models/layers/linear.py (get_tensor_parallel_rank/size 임포트)
#     minivllm/utils/context.py (get_context — Prefill/Decode 구분)
#     torch.distributed (all_reduce, gather 집합 통신)
# - 이 파일에 의존하는 모듈:
#     minivllm/models/qwen_base.py, opt.py, gpt2.py (VocabParallelEmbedding, ParallelLMHead 사용)
#     minivllm/models/layers/__init__.py (외부 공개)
# - 데이터 흐름:
#     [입력] token_ids (Long) → VocabParallelEmbedding → hidden states (Float)
#     [출력] hidden states → ParallelLMHead → logits (전 어휘 로짓, Rank 0만 완전)
# - Context 공유: get_context().is_prefill로 Prefill/Decode 분기
#                 get_context().cum_seqlens_q로 각 시퀀스의 마지막 토큰 인덱스 추출
#
# === 주요 함수/구조체 요약 ===
# VocabParallelEmbedding         : vocab을 TP 분할한 임베딩 테이블. 각 rank가 담당 범위 토큰의 벡터만 보유.
#   weight_loader()              : 전체 임베딩 행렬에서 이 rank 몫(행)만 로드
#   forward()                    : 마스크로 범위 외 토큰을 0으로 만든 뒤 all_reduce로 합산
# ParallelLMHead(VocabParallel)  : 임베딩 테이블을 공유하는 LM Head (가중치 행렬은 별도)
#   forward()                    : Prefill 시 마지막 토큰만 선택 → F.linear → all_gather → Rank 0에 전달

"""Embedding and LM head utilities with tensor-parallel support.

This module provides vocabulary parallel embedding layers and language model
heads optimized for distributed inference. The implementations support tensor
parallelism by partitioning the vocabulary across multiple devices and
aggregating results during computation.

Key features:
- VocabParallelEmbedding: Distributed token embeddings with automatic sharding
- ParallelLMHead: Language model head with tensor-parallel logit computation
- Support for both embedding lookup and logit computation
- Efficient aggregation of results across tensor-parallel ranks

Performance:
    Vocabulary parallelism is particularly beneficial for:
    - Large vocabulary sizes (>50k tokens)
    - Limited GPU memory per device
    - Models with tied embeddings

    The overhead of all-reduce/gather operations is typically small
    compared to the memory savings and compute distribution benefits.
"""

import torch  # [한국어] 텐서 연산 기반 패키지
import torch.distributed as dist  # [한국어] 집합 통신(all_reduce, gather) — TP 결과 합산
import torch.nn.functional as F  # [한국어] F.embedding, F.linear 등 함수형 API
from torch import nn  # [한국어] nn.Module 기반 클래스

from minivllm.models.layers.linear import (
    get_tensor_parallel_rank,       # [한국어] 현재 프로세스의 TP 랭크 조회 함수 임포트
    get_tensor_parallel_world_size, # [한국어] 전체 TP 프로세스 수 조회 함수 임포트
)
from minivllm.utils.context import get_context  # [한국어] 현재 추론 컨텍스트(Prefill/Decode 정보) 조회

__all__ = [
    "get_tensor_parallel_rank",
    "get_tensor_parallel_world_size",
    "VocabParallelEmbedding",
    "ParallelLMHead",
]


class VocabParallelEmbedding(nn.Module):
    """Vocabulary-parallel embedding layer for distributed inference.

    This layer partitions the vocabulary across tensor-parallel ranks, with each
    rank storing only its portion of the embedding table. During forward pass,
    it handles local embedding lookup and aggregates results across ranks when
    necessary.

    Args:
        num_embeddings: Total vocabulary size across all ranks
        embedding_dim: Dimension of each embedding vector

    Raises:
        ValueError: If num_embeddings is not divisible by tensor-parallel size

    Attributes:
        tp_rank: Current tensor-parallel rank (0 if not distributed)
        tp_size: Total number of tensor-parallel ranks (1 if not distributed)
        num_embeddings_per_partition: Number of embeddings stored on this rank
        vocab_start_idx: Starting index of vocabulary for this rank
        vocab_end_idx: Ending index of vocabulary for this rank
        weight: Embedding weight matrix for this rank's vocabulary partition

    Shape:
        - Input: Long tensor of token IDs
        - Output: Float tensor of embeddings

    Examples:
        >>> embedding = VocabParallelEmbedding(1000, 512)  # 1000 vocab, 512 dims
        >>> x = torch.tensor([0, 5, 10])  # Token IDs
        >>> output = embedding(x)  # Shape: [3, 512]
    """

    # [한국어]
    # VocabParallelEmbedding.__init__ - vocab 병렬 임베딩 레이어 초기화
    #
    # @num_embeddings : 전체 어휘 크기 (예: Qwen2는 151936, Llama3는 128256)
    # @embedding_dim  : 임베딩 벡터 차원 수 = 모델의 hidden_size
    # @return         : 없음
    #
    # 어휘를 tp_size로 균등 분할하여 각 rank가 연속된 토큰 범위를 담당:
    #   rank i: [i * num_per_partition, (i+1) * num_per_partition)
    # 가중치 shape: (num_embeddings_per_partition, embedding_dim)
    # 실행 컨텍스트: 모델 초기화 시 Rank 0 및 모든 worker에서 실행.
    # 호출 체인: QwenBase.__init__ → VocabParallelEmbedding.__init__
    def __init__(
        self,
        num_embeddings: int,
        embedding_dim: int,
    ) -> None:
        super().__init__()  # [한국어] nn.Module 기본 초기화

        # Use common helper functions for TP rank/size
        self.tp_rank: int = get_tensor_parallel_rank()
        # [한국어] 현재 프로세스의 TP 랭크 (0~tp_size-1)
        # 설정자: 모델 초기화 시 get_tensor_parallel_rank()가 설정
        # 읽는 자: forward()에서 TP 마스킹 여부 결정, weight_loader에서 슬라이싱 위치 계산
        # 값 범위: 0 이상, tp_size 미만 정수. 단일 GPU이면 항상 0.
        # 동기화: 읽기 전용 (초기화 후 변경 없음)
        self.tp_size: int = get_tensor_parallel_world_size()
        # [한국어] 전체 TP 프로세스 수
        # 설정자: 모델 초기화 시 get_tensor_parallel_world_size()가 설정
        # 읽는 자: forward()에서 tp_size>1 여부로 all_reduce 실행 결정
        # 값 범위: 1 이상 정수 (단일 GPU=1, 분산=2~8 등)
        # 동기화: 읽기 전용 (초기화 후 변경 없음)

        if num_embeddings % self.tp_size != 0:
            raise ValueError(
                f"num_embeddings ({num_embeddings}) must be divisible by "
                f"tensor-parallel size ({self.tp_size})"
            )
            # [한국어] 어휘를 tp_size로 균등 분할할 수 없으면 에러 — rank별 담당 토큰 수가 달라지면 all_reduce 불가

        self.num_embeddings: int = num_embeddings
        # [한국어] 전체 어휘 크기 저장 — extra_repr 및 범위 계산에 사용
        # 설정자: __init__ 에서 1회 설정. 읽는 자: extra_repr, vocab_start/end_idx 계산
        # 값 범위: tp_size의 양의 배수 (예: 151936 for Qwen2, 50257 for GPT-2)
        # 동기화: 읽기 전용
        self.num_embeddings_per_partition: int = self.num_embeddings // self.tp_size
        # [한국어] 이 rank가 담당하는 어휘 토큰 수 = 전체 어휘 / tp_size
        # 설정자: __init__ 에서 계산. 읽는 자: weight_loader의 슬라이싱 크기, vocab_start/end_idx 계산
        # 값 범위: 양의 정수, 전체 어휘의 1/tp_size
        # 동기화: 읽기 전용
        self.vocab_start_idx: int = self.num_embeddings_per_partition * self.tp_rank
        # [한국어] 이 rank가 담당하는 어휘의 시작 토큰 ID
        # 예: tp_size=2, num_embeddings=4, tp_rank=1 → vocab_start_idx=2
        # 설정자: __init__ 에서 계산. 읽는 자: forward()의 마스킹 로직
        # 값 범위: [0, num_embeddings). tp_rank=0 이면 0.
        # 동기화: 읽기 전용
        self.vocab_end_idx: int = (
            self.vocab_start_idx + self.num_embeddings_per_partition
        )
        # [한국어] 이 rank가 담당하는 어휘의 끝 토큰 ID (exclusive, 포함하지 않음)
        # 예: vocab_start_idx=2, per_partition=2 → vocab_end_idx=4
        # 설정자: __init__ 에서 계산. 읽는 자: forward()의 마스킹 로직
        # 값 범위: (0, num_embeddings]. tp_rank=tp_size-1 이면 num_embeddings.
        # 동기화: 읽기 전용

        # Initialize weight for this rank's vocabulary partition
        self.weight: nn.Parameter = nn.Parameter(
            torch.empty(self.num_embeddings_per_partition, embedding_dim)
        )
        # [한국어] 이 rank의 임베딩 가중치 행렬
        # shape: (num_embeddings_per_partition, embedding_dim)
        # 설정자: __init__ 에서 torch.empty로 초기화 (미지정 값), weight_loader에서 체크포인트로 덮어씀
        # 읽는 자: forward()의 F.embedding 및 ParallelLMHead.forward()의 F.linear
        # 값 범위: 체크포인트에서 로드된 float16/bfloat16/float32 값
        # 동기화: 추론 중 읽기 전용 (학습 없음)
        self.weight.weight_loader = self.weight_loader
        # [한국어] weight_loader 속성을 파라미터에 부착 — 모델 로더(manager.py)가 동적으로 호출

    # [한국어]
    # weight_loader - vocab 병렬 임베딩의 가중치 로드
    #
    # @param          : 이 rank의 임베딩 파라미터 (shape: [num_per_partition, embedding_dim])
    # @loaded_weight  : 전체 임베딩 행렬 (shape: [num_embeddings, embedding_dim])
    #
    # 전체 임베딩 행렬에서 이 rank의 tp_rank번째 행 슬라이스를 추출하여 param에 복사.
    # narrow(0, start_idx, shard_size): dim=0(어휘 축) 방향에서 해당 rank의 토큰 범위만 추출.
    # 호출 체인: models/manager.py → param.weight_loader(param, loaded_weight)
    def weight_loader(
        self, param: nn.Parameter, loaded_weight: torch.Tensor, *args, **kwargs
    ) -> None:
        """Load weights for the vocabulary partition.

        Args:
            param: Parameter to load weights into
            loaded_weight: Complete weight tensor from all ranks
        """
        param_data = param.data  # [한국어] 이 rank의 파라미터 데이터 참조
        shard_size = param_data.size(0)  # [한국어] 이 rank의 어휘 파티션 크기 (num_per_partition)
        start_idx = self.tp_rank * shard_size  # [한국어] 전체 어휘에서 이 rank의 시작 토큰 인덱스
        loaded_weight = loaded_weight.narrow(0, start_idx, shard_size)
        # [한국어] 전체 임베딩 행렬에서 이 rank의 [start_idx : start_idx+shard_size] 행만 추출
        # narrow(dim, start, length): 메모리 복사 없이 뷰(view) 생성
        param_data.copy_(loaded_weight)
        # [한국어] 추출한 임베딩 슬라이스를 이 rank의 파라미터에 in-place 복사

    # [한국어]
    # extra_repr - 디버깅용 임베딩 레이어 정보 문자열 반환
    #
    # @return: str — num_embeddings, embedding_dim, tp_size, tp_rank 포함
    def extra_repr(self) -> str:
        return (
            f"num_embeddings={self.num_embeddings}, "
            f"embedding_dim={self.weight.shape[1]}, "
            f"tp_size={self.tp_size}, tp_rank={self.tp_rank}"
        )
        # [한국어] weight.shape[1]로 embedding_dim 동적 조회 — 초기화 후 변경 가능성에 대응

    # [한국어]
    # forward - 토큰 ID를 임베딩 벡터로 변환 (vocab 병렬 + all_reduce)
    #
    # @x     : 입력 토큰 ID 텐서 (dtype=torch.long). shape는 임의 (예: (batch, seq_len))
    #           값 범위: [0, num_embeddings-1]
    # @return: 임베딩 벡터 텐서 (dtype=weight.dtype). shape=(*x.shape, embedding_dim)
    #
    # TP 분산 환경에서의 동작:
    # 1) 마스킹: 이 rank 담당 범위(vocab_start ~ vocab_end) 외 토큰을 0으로 마스킹
    #    → 범위 외 토큰을 로컬 인덱스 0으로 매핑 (실제 임베딩은 올바른 rank에서 담당)
    # 2) F.embedding: 로컬 인덱스로 임베딩 조회 (담당 외 토큰은 임베딩 값 임의)
    # 3) 마스크 적용: 범위 외 토큰의 임베딩을 0으로 강제
    # 4) all_reduce: 모든 rank에서 sum → 각 토큰은 담당 rank의 임베딩만 비영(非零)이므로 올바른 값
    # 단일 GPU(tp_size=1)이면 마스킹/all_reduce 생략 — 불필요한 오버헤드 제거
    # 실행 컨텍스트: Rank 0 및 모든 worker에서 동시 실행 (TP 동기화 → 모든 rank 같은 결과)
    # 호출 체인: QwenBase.forward → VocabParallelEmbedding.forward → F.embedding → dist.all_reduce
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Look up embeddings with optional tensor-parallel aggregation.

        Args:
            x: Long tensor of input token IDs. Token IDs outside this rank's
               vocabulary range will be masked out.

        Returns:
            Embedded tensor with same batch size as input and embedding_dim channels.
        """
        if self.tp_size > 1:
            # Create mask for tokens belonging to this rank's vocabulary
            mask = (x >= self.vocab_start_idx) & (x < self.vocab_end_idx)
            # [한국어] 이 rank 담당 어휘 범위 내 토큰이면 True, 범위 외면 False
            # shape: x.shape (같은 형태의 bool 텐서)
            # Adjust token indices to local vocabulary space
            x = mask * (x - self.vocab_start_idx)
            # [한국어] 범위 내 토큰은 로컬 인덱스(0~num_per_partition-1)로 변환
            # 범위 외 토큰(mask=False → 0)은 인덱스 0으로 매핑 (이후 임베딩은 마스크로 제거됨)
            # 직접 클리핑 대신 mask 곱을 사용하여 음수 인덱스 방지

        # Perform embedding lookup
        y = F.embedding(x, self.weight)
        # [한국어] 로컬 인덱스 x로 이 rank의 임베딩 가중치에서 벡터 조회
        # shape: (*x.shape, embedding_dim)
        # 범위 외 토큰은 로컬 인덱스 0에 매핑되어 있으므로 weight[0] 벡터가 조회됨 (이후 마스킹)

        if self.tp_size > 1:
            # Zero out embeddings for tokens not in this rank's vocabulary
            y = mask.unsqueeze(-1) * y
            # [한국어] 범위 외 토큰의 임베딩을 0으로 강제
            # mask.unsqueeze(-1): (batch, seq_len) → (batch, seq_len, 1) — embedding_dim에 브로드캐스트
            # mask=False인 위치의 y를 0으로 만들어 all_reduce 후 잘못된 임베딩이 합산되지 않도록 함
            # Aggregate embeddings from all ranks
            dist.all_reduce(y)
            # [한국어] 모든 rank의 임베딩을 합산 (SUM 연산)
            # 각 토큰은 담당 rank에서만 비영 값 → sum = 올바른 임베딩 벡터
            # 통신 백엔드: NCCL(CUDA) / HCCL(NPU) / Gloo(기타)

        return y  # [한국어] 완전한 임베딩 벡터 반환 — 모든 rank가 동일한 y 보유


class ParallelLMHead(VocabParallelEmbedding):
    """Parallel language model head for computing logits.

    This class extends VocabParallelEmbedding to provide logit computation
    from hidden states. It handles tensor-parallel aggregation of logits
    across ranks, ensuring that rank 0 receives the complete vocabulary logits.

    Args:
        num_embeddings: Total vocabulary size across all ranks
        embedding_dim: Hidden dimension of the model
        bias: Whether to include bias (not supported, always False)

    Raises:
        ValueError: If bias is requested (not supported)

    Attributes:
        Inherits all attributes from VocabParallelEmbedding

    Shape:
        - Input: Float tensor of hidden states
        - Output: Float tensor of logits (only on rank 0 in tensor-parallel mode)

    Examples:
        >>> lm_head = ParallelLMHead(1000, 512)
        >>> hidden_states = torch.randn(2, 512)
        >>> logits = lm_head(hidden_states)  # Shape: [2, 1000] (rank 0)
    """

    # [한국어]
    # ParallelLMHead.__init__ - 병렬 언어 모델 헤드 초기화
    #
    # @num_embeddings : 전체 어휘 크기 (VocabParallelEmbedding과 동일)
    # @embedding_dim  : hidden state 차원 수 (모델의 hidden_size)
    # @bias           : bias 포함 여부 (항상 False — LM Head에서 bias 미지원)
    # @return         : 없음
    #
    # VocabParallelEmbedding을 상속하므로 동일한 가중치 분할 로직 재사용.
    # LM Head의 가중치는 임베딩 행렬과 tied weight(공유)되는 경우가 있으나,
    # mini-vLLM에서는 별도 파라미터로 관리하고 weight_loader에서 개별 로드.
    # bias는 지원하지 않음 — 현대 LLM은 LM Head에 bias를 사용하지 않음.
    # 호출 체인: QwenBase.__init__ → ParallelLMHead.__init__ → VocabParallelEmbedding.__init__
    def __init__(
        self,
        num_embeddings: int,
        embedding_dim: int,
        bias: bool = False,
    ) -> None:
        if bias:
            raise ValueError("bias for ParallelLMHead is not supported")
            # [한국어] LM Head에서 bias 요청 시 즉시 에러 — 현재 구현에서 bias 지원 없음
        super().__init__(num_embeddings, embedding_dim)
        # [한국어] VocabParallelEmbedding 초기화로 위임
        # 결과: 가중치 shape=(num_per_partition, embedding_dim), vocab_start/end_idx 설정

    # [한국어]
    # forward - hidden states에서 어휘 로짓(logit) 계산
    #
    # @x     : hidden states 텐서 (dtype=float16/bfloat16/float32)
    #           Prefill: shape=(total_prompt_tokens, hidden_size) — 가변 길이 배치
    #           Decode:  shape=(batch_size, hidden_size) — 배치당 1토큰
    # @return: Rank 0이면 완전한 logits 텐서 shape=(num_selected_tokens, num_embeddings)
    #          Rank>0이면 None (TP 모드에서 Rank 0에만 로짓 집중)
    #
    # Prefill과 Decode의 두 실행 단계 차이:
    # - Prefill: 각 시퀀스에서 마지막 토큰만 logit 계산 필요
    #   cum_seqlens_q[1:] - 1로 각 시퀀스의 마지막 토큰 위치 추출
    # - Decode: 배치 내 모든 1개 토큰의 logit 계산
    #
    # TP 집합 통신: dist.gather (all_gather와 달리 Rank 0에만 결과 집중)
    #   각 rank의 partial logits(num_per_partition 열) → Rank 0에서 cat → 전체 어휘 logits
    #
    # 에러 경로: context.cum_seqlens_q가 None이면 Prefill에서 IndexError 발생
    # 호출 체인: QwenBase.forward 끝부분 → ParallelLMHead.forward → F.linear → dist.gather
    def forward(self, x: torch.Tensor) -> torch.Tensor | None:
        """Compute logits from hidden states.

        This method handles both prefill and decode phases:
        - During prefill: extracts only the final token for each sequence
        - During decode: computes logits for all provided inputs
        - In tensor-parallel mode: gathers all logits on rank 0

        Args:
            x: Float tensor of hidden states

        Returns:
            Float tensor of logits for the complete vocabulary.
            Returns None on non-zero ranks when using tensor parallelism.
        """
        context = get_context()
        # [한국어] 현재 추론 컨텍스트 조회 — Prefill/Decode 구분, 시퀀스 길이 정보 포함
        # Context는 contextvars 기반 스레드-로컬 상태 (utils/context.py 참조)

        # In prefill mode, only compute logits for the final token of each sequence
        if context.is_prefill:
            # [한국어] Prefill 단계: 각 시퀀스의 마지막 토큰만 logit 계산
            # 이유: 다음 토큰 예측에는 마지막 숨김 상태(hidden state)만 필요
            # 중간 토큰의 logit은 KV 캐시 채우기에만 쓰이고 샘플링에 불필요
            last_indices = context.cum_seqlens_q[1:] - 1
            # [한국어] cum_seqlens_q: 각 시퀀스의 누적 토큰 수 배열 (예: [0, 5, 12])
            # cum_seqlens_q[1:] - 1: 각 시퀀스의 마지막 토큰 인덱스 추출 (예: [4, 11])
            # 배치 내 토큰이 flatten된 경우(packed batch) 절대 인덱스로 마지막 토큰 위치 지정
            x = x[last_indices].contiguous()
            # [한국어] 각 시퀀스의 마지막 토큰에 해당하는 hidden state만 선택
            # .contiguous(): 인덱싱 후 비연속 메모리를 연속으로 변환 — F.linear 성능 최적화

        # Compute logits using linear transformation
        logits = F.linear(x, self.weight)
        # [한국어] logits = x @ weight.T
        # x shape: (num_selected_tokens, hidden_size)
        # weight shape: (num_embeddings_per_partition, hidden_size)
        # logits shape: (num_selected_tokens, num_embeddings_per_partition) — 부분 어휘 로짓

        if self.tp_size > 1:
            # Gather logits from all ranks onto rank 0
            all_logits = (
                [torch.empty_like(logits) for _ in range(self.tp_size)]
                if self.tp_rank == 0
                else None
            )
            # [한국어] Rank 0만 수집 버퍼 초기화: tp_size개의 logits와 동일 형태의 빈 텐서 리스트
            # Rank>0은 None — gather 목적지가 아니므로 버퍼 불필요
            dist.gather(logits, all_logits, 0)
            # [한국어] 모든 rank의 partial logits를 Rank 0에 수집
            # gather(tensor, gather_list, dst=0): dst rank의 gather_list에 순서대로 저장
            # 통신 후 Rank 0의 all_logits: [rank0_logits, rank1_logits, ..., rank{n-1}_logits]

            # Concatenate logits from all ranks on rank 0
            logits = torch.cat(all_logits, -1) if self.tp_rank == 0 else None
            # [한국어] Rank 0: 부분 로짓들을 마지막 차원(어휘 축)으로 이어붙여 전체 어휘 로짓 복원
            # shape: (num_selected_tokens, num_embeddings) — 전체 어휘 로짓
            # Rank>0: None 반환 — 샘플링은 Rank 0에서만 수행

        return logits  # [한국어] Rank 0: 완전한 로짓 / Rank>0: None (TP 모드) 또는 완전한 로짓 (단일 GPU)
