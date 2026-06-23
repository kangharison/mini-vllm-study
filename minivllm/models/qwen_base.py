"""
[한국어 설명] Qwen 계열 모델의 공통 베이스 구현 (qwen_base.py)

=== 파일의 역할 ===
이 파일은 Qwen2와 Qwen3 모델이 공유하는 Transformer 블록 구현체를 제공한다.
두 모델은 아키텍처가 동일하고 qkv_bias 기본값(Qwen2: True, Qwen3: False)과
RoPE theta 기본값(Qwen2: 1000000, Qwen3: 10000)만 다르다.
이 파일에 정의된 클래스들을 qwen2.py/qwen3.py가 클래스 변수만 재정의해 상속하므로,
실제 Transformer 연산의 모든 로직은 이 파일에 집중되어 있다.
추론 전용(eval + no_grad)으로 사용되며, TP(Tensor Parallel) 분산 추론을 지원한다.

=== 전체 아키텍처에서의 위치 ===
아키텍처 계층: 사용자 진입점(llm.py) → 엔진(LLMEngine) → ModelRunner →
              InferenceExecutor → [이 파일: QwenForCausalLM.forward()] →
              models/layers/ (Attention, Linear, RoPE, RMSNorm)

호출 체인:
  InferenceExecutor → QwenForCausalLM.forward(input_ids, positions)
                    → QwenModel.forward()
                        → VocabParallelEmbedding (토큰 임베딩)
                        → [QwenDecoderLayer × num_hidden_layers]
                            → QwenAttention.forward() → QKVParallelLinear, RoPE, Attention, RowParallel
                            → QwenMLP.forward()       → MergedColumnParallelLinear, SiluAndMul, RowParallel
                    → ParallelLMHead (logits 계산은 compute_logits()에서 분리)

실행 컨텍스트: Rank 0 메인 프로세스 및 Rank>0 worker 프로세스에서 동일하게 실행된다.
TP 시 ColumnParallel/RowParallel 경계에서 NCCL all-reduce/all-gather가 발생한다.

=== 타 모듈과의 연결 ===
의존(import):
  - minivllm.models.layers: Attention, MergedColumnParallelLinear, ParallelLMHead,
    QKVParallelLinear, RMSNorm, RowParallelLinear, SiluAndMul, VocabParallelEmbedding, get_rope
  - torch.distributed: TP 크기 결정 (dist.get_world_size())

피의존(이 파일을 사용하는 곳):
  - minivllm/models/qwen2.py  → QwenAttention/QwenDecoderLayer/QwenModel/QwenForCausalLM 상속
  - minivllm/models/qwen3.py  → 동일 패턴
  - minivllm/models/registry.py → Qwen2ForCausalLM/Qwen3ForCausalLM 를 통해 간접 참조

데이터 흐름:
  입력 input_ids (torch.Tensor, shape=[total_tokens], dtype=int64) +
       positions  (torch.Tensor, shape=[total_tokens], dtype=int64)
  → token embedding → decoder layers × N → RMSNorm → hidden_states
  → compute_logits() 에서 LM head 적용 → logits (shape=[total_tokens, vocab_size])

KV 캐시: set_kv_cache()로 각 레이어 Attention 객체에 k_cache/v_cache 텐서를 주입한다.
어텐션 컨텍스트(is_prefill, slot_mapping, block_tables, cu_seqlens)는
utils/context.py의 contextvars를 통해 Attention 레이어가 직접 읽는다.

=== 주요 함수/구조체 요약 ===
  _resolve_rope_theta(config, default)   : config에서 rope_theta 값을 안전하게 추출 (여러 저장 위치 대응)
  _resolve_rope_scaling(config)          : rope_scaling 딕셔너리를 정규화 (불필요 키 제거)
  QwenAttention.__init__()               : QKV 병렬 프로젝션, RoPE, Attention, optional QK-Norm 초기화
  QwenAttention.forward()                : 배치(3D) / 플랫(2D) 두 입력 형식 모두 처리 — Prefill/Decode 공용
  QwenMLP.forward()                      : gate/up 병합 프로젝션 → SwiGLU 활성화 → down 프로젝션
  QwenDecoderLayer.forward()             : RMSNorm + Attention + RMSNorm + MLP + 잔차 연결 (Pre-LN)
  QwenModel.forward()                    : 임베딩 → 디코더 레이어 스택 → 최종 RMSNorm
  QwenForCausalLM.load_weights()         : HuggingFace 체크포인트를 packed(merged) 파라미터로 매핑·로드
"""

"""Shared base implementation for Qwen-style models.

Qwen2 and Qwen3 share the same architecture, differing only in defaults:
- qkv_bias default: True (Qwen2) vs False (Qwen3)
- rope_theta default in Attention: 1000000 vs 10000
- attention_bias config fallback: True vs False
"""

from typing import Any

import torch  # [한국어] PyTorch 텐서/모듈 기반 — 모든 신경망 연산의 기반 프레임워크
import torch.distributed as dist  # [한국어] 텐서 병렬(TP) 크기 확인용: dist.get_world_size()로 GPU 수 조회
from torch import nn  # [한국어] nn.Module 상속 기반 계층 정의

from minivllm.models.layers import (
    Attention,                   # [한국어] PagedAttention 래퍼 — KV 캐시 저장 + FlashAttention 커널 호출
    MergedColumnParallelLinear,  # [한국어] gate_proj + up_proj를 하나의 ColumnParallel 레이어로 병합 (TP 지원)
    ParallelLMHead,              # [한국어] vocab 크기로 출력하는 LM 헤드 — TP 시 vocab 분할
    QKVParallelLinear,           # [한국어] Q/K/V 프로젝션을 GQA 비율에 맞게 ColumnParallel 분할
    RMSNorm,                     # [한국어] Root Mean Square LayerNorm — Qwen 계열 표준 정규화 (LayerNorm 아님)
    RowParallelLinear,           # [한국어] 출력을 행 방향으로 분할 후 all-reduce — o_proj/down_proj에 사용
    SiluAndMul,                  # [한국어] SwiGLU 활성화 함수: gate*silu(gate) 형태
    VocabParallelEmbedding,      # [한국어] 어휘 임베딩 — TP 시 vocab 축 분할
    get_rope,                    # [한국어] RoPE(Rotary Position Embedding) 인스턴스 생성 팩토리
)
from minivllm.utils.logger_utils import get_logger  # [한국어] 모듈별 로거 생성 유틸

logger = get_logger(__name__)  # [한국어] 이 모듈 전용 로거 인스턴스 (minivllm.models.qwen_base)


def _resolve_rope_theta(config, default: float) -> float:
    """Resolve rope_theta from config, handling nested storage formats.

    [한국어]
    _resolve_rope_theta - HuggingFace config에서 RoPE 기본 주파수(theta)를 안전하게 추출

    @config : HuggingFace 모델 config 객체 — rope_theta 또는 rope_scaling/rope_parameters 내부에 저장될 수 있음
    @default: config에 값이 없을 때 사용할 기본값 (Qwen2=1000000, Qwen3=10000)
    @return : float형 rope_theta — Attention의 RoPE 사인파 주기 결정에 사용됨

    이 함수가 필요한 이유: HuggingFace 체크포인트마다 rope_theta 저장 위치가 다르다.
    일부 모델은 config.rope_theta에, 일부는 config.rope_scaling.rope_theta에,
    일부는 config.rope_parameters.rope_theta에 저장한다.
    세 위치를 순서대로 탐색해 첫 번째 발견 값을 반환한다.

    호출 체인:
      QwenDecoderLayer.__init__() → [이 함수] → get_rope()의 base 파라미터로 전달
    """
    if hasattr(config, "rope_theta"):  # [한국어] 가장 일반적인 위치: config.rope_theta 직접 존재 시 즉시 반환
        return config.rope_theta
    rope_params = getattr(config, "rope_parameters", None) or {}  # [한국어] 일부 체크포인트의 rope_parameters 딕셔너리
    if isinstance(rope_params, dict) and "rope_theta" in rope_params:  # [한국어] rope_parameters.rope_theta 위치 탐색
        return rope_params["rope_theta"]
    rope_scaling = getattr(config, "rope_scaling", None) or {}  # [한국어] rope_scaling 딕셔너리 내 중첩 저장 위치 탐색
    if isinstance(rope_scaling, dict) and "rope_theta" in rope_scaling:  # [한국어] rope_scaling.rope_theta 위치 탐색
        return rope_scaling["rope_theta"]
    return default  # [한국어] 세 위치 모두 없으면 서브클래스별 기본값(Qwen2=1000000, Qwen3=10000) 반환


def _resolve_rope_scaling(config) -> dict[str, Any] | None:
    """Resolve rope_scaling from config, filtering out non-scaling params.

    [한국어]
    _resolve_rope_scaling - RoPE 스케일링 파라미터만 추출하고 비관련 키를 제거

    @config : HuggingFace 모델 config 객체 — rope_scaling 딕셔너리를 포함할 수 있음
    @return : 정제된 스케일링 파라미터 딕셔너리 또는 None
              (factor/type/low_freq_factor/high_freq_factor/original_max_position_embeddings/
               short_factor/long_factor 중 존재하는 키만 포함)

    이 함수가 필요한 이유: 일부 모델(Qwen3 등)은 rope_scaling 딕셔너리 안에
    rope_theta나 rope_type 같은 비스케일링 파라미터를 함께 저장한다.
    get_rope()에 전달할 때는 순수한 스케일링 파라미터만 필요하므로
    허용 키 집합(scaling_keys)으로 필터링한다.

    호출 체인:
      QwenDecoderLayer.__init__() → [이 함수] → get_rope()의 rope_scaling 파라미터로 전달
    """
    raw = getattr(config, "rope_scaling", None)  # [한국어] config에 rope_scaling 속성이 없으면 None
    if raw is None:  # [한국어] rope_scaling이 없으면 스케일링 없음 → None 반환
        return None
    if isinstance(raw, dict):
        # Some configs (e.g. Qwen3) store rope_theta/rope_type alongside scaling params
        scaling_keys = {
            "factor",                           # [한국어] 컨텍스트 확장 배율 (예: factor=4 → 4배 긴 시퀀스 지원)
            "type",                             # [한국어] 스케일링 유형 ("linear", "dynamic", "yarn", "longrope" 등)
            "low_freq_factor",                  # [한국어] YaRN: 낮은 주파수 대역의 스케일링 비율
            "high_freq_factor",                 # [한국어] YaRN: 높은 주파수 대역의 스케일링 비율
            "original_max_position_embeddings", # [한국어] 원래 사전학습 컨텍스트 길이 (스케일링 기준점)
            "short_factor",                     # [한국어] LongRoPE: 짧은 시퀀스 구간 스케일링 계수
            "long_factor",                      # [한국어] LongRoPE: 긴 시퀀스 구간 스케일링 계수
        }
        scaling = {k: v for k, v in raw.items() if k in scaling_keys}  # [한국어] 비관련 키(rope_theta 등) 제거
        return scaling or None  # [한국어] 유효한 스케일링 키가 하나도 없으면 None 반환 (스케일링 비활성화)
    return None  # [한국어] dict가 아닌 경우 처리 불가 → None


class QwenAttention(nn.Module):
    """Multi-head attention block for Qwen-style models.

    [한국어]
    QwenAttention - Qwen 계열 모델의 GQA(Grouped Query Attention) 멀티헤드 어텐션 블록

    Qwen2/Qwen3 공통 어텐션 구현. 두 클래스 변수(default_qkv_bias, default_rope_theta)만
    서브클래스에서 재정의하면 각 버전의 기본 동작이 결정된다.

    주요 특징:
    - GQA (Grouped Query Attention): num_kv_heads < num_heads — 메모리·대역폭 절약
    - RoPE (Rotary Position Embedding): 상대 위치 정보를 Q/K에 적용
    - QK-Norm (Qwen3 전용): qkv_bias=False 시 Q/K 각각에 RMSNorm 적용 (안정성 향상)
    - TP 지원: QKVParallelLinear(ColumnParallel) + RowParallelLinear(all-reduce)

    필드:
    """
    default_qkv_bias: bool = True
    # [한국어] QKV 프로젝션에 bias를 사용할지 여부의 기본값.
    # 설정자: Qwen2Attention → True (Qwen2 표준), Qwen3Attention → False (Qwen3 표준).
    # 읽는 자: __init__()에서 qkv_bias가 None으로 전달될 때 이 값을 사용.
    # 값 범위: True 또는 False. bias 없을 시 q_norm/k_norm(QK-Norm)이 활성화됨.
    # 동기화: 클래스 변수이므로 인스턴스 간 공유, 런타임에 변경하지 않음.

    default_rope_theta: float = 1000000
    # [한국어] RoPE 사인파의 기본 주파수(θ). 값이 클수록 고주파 성분이 넓어져 긴 컨텍스트에 유리.
    # 설정자: Qwen2Attention → 1000000 (100만), Qwen3Attention → 10000 (기본 GPT 스타일).
    # 읽는 자: __init__()에서 rope_theta가 None으로 전달될 때 이 값을 get_rope()의 base로 전달.
    # 값 범위: 양의 실수. 통상 10000~1000000 범위.
    # 동기화: 클래스 변수, 런타임 불변.

    def __init__(
        self,
        hidden_size: int,
        num_heads: int,
        num_kv_heads: int,
        max_position: int = 4096 * 32,
        head_dim: int | None = None,
        rms_norm_eps: float = 1e-06,
        qkv_bias: bool | None = None,
        rope_theta: float | None = None,
        rope_scaling: dict[str, Any] | None = None,
        use_buffered_page_attention: bool = False,
    ) -> None:
        """
        [한국어]
        QwenAttention.__init__ - GQA 어텐션 블록 초기화

        @hidden_size               : 모델 숨겨진 차원 (= 임베딩 차원). Qwen3-0.6B=1024, Qwen2-7B=4096
        @num_heads                 : 쿼리 헤드 수 (Q head 수). GQA에서는 K/V 헤드 수와 다름
        @num_kv_heads              : 키/밸류 헤드 수. GQA: num_kv_heads < num_heads로 메모리 절약
        @max_position              : 최대 시퀀스 길이 (기본 131072). RoPE 사전계산 버퍼 크기 결정
        @head_dim                  : 헤드당 차원. None이면 hidden_size // num_heads로 자동 계산
        @rms_norm_eps              : QK-Norm 활성화 시 RMSNorm 엡실론. 수치 안정성용 (기본 1e-6)
        @qkv_bias                  : QKV Linear에 bias 추가 여부. None이면 default_qkv_bias 사용
        @rope_theta                : RoPE 기본 주파수. None이면 default_rope_theta 사용
        @rope_scaling              : RoPE 스케일링 파라미터 (yarn/longrope 등). None이면 기본 RoPE
        @use_buffered_page_attention: True면 PagedAttention 백엔드 사용, False면 표준 FlashAttention

        TP(텐서 병렬) 설계:
          - Q/K/V: QKVParallelLinear → ColumnParallel 방식으로 헤드 수를 tp_size로 분할
          - O(out_proj): RowParallelLinear → 분할된 헤드 출력을 all-reduce로 합침
          - num_heads/num_kv_heads는 각 rank가 담당하는 헤드 수 (total // tp_size)

        호출 체인:
          QwenDecoderLayer.__init__() → [이 함수]
        """
        super().__init__()  # [한국어] nn.Module 초기화 — 파라미터 레지스트리, hook 시스템 등 설정
        if qkv_bias is None:  # [한국어] qkv_bias가 명시적으로 전달되지 않으면 서브클래스 기본값 사용
            qkv_bias = self.default_qkv_bias
        if rope_theta is None:  # [한국어] rope_theta가 명시적으로 전달되지 않으면 서브클래스 기본값 사용
            rope_theta = self.default_rope_theta

        tp_size = 1  # [한국어] 기본값: 단일 GPU (tp_size=1)
        if dist.is_available() and dist.is_initialized():
            # [한국어] 분산 환경이 초기화된 경우 실제 TP 크기(world_size)를 가져옴
            # dist.get_world_size()는 전체 프로세스 수 = 텐서 병렬 GPU 수
            tp_size = dist.get_world_size()

        self.total_num_heads = num_heads  # [한국어] 전체 Q 헤드 수 (TP 이전). 가중치 로드 시 사용
        if self.total_num_heads % tp_size != 0:
            # [한국어] num_heads가 tp_size로 나누어지지 않으면 헤드를 균등 분할할 수 없으므로 에러
            raise ValueError(
                f"total_num_heads ({self.total_num_heads}) must be divisible by tp_size ({tp_size})"
            )
        self.num_heads = self.total_num_heads // tp_size  # [한국어] 이 rank가 담당하는 Q 헤드 수
        self.total_num_kv_heads = num_kv_heads  # [한국어] 전체 K/V 헤드 수 (TP 이전)
        if self.total_num_kv_heads % tp_size != 0:
            # [한국어] num_kv_heads도 TP 크기로 나누어져야 rank별 균등 분할 가능
            raise ValueError(
                f"total_num_kv_heads ({self.total_num_kv_heads}) must be divisible by tp_size ({tp_size})"
            )
        self.num_kv_heads = self.total_num_kv_heads // tp_size  # [한국어] 이 rank가 담당하는 K/V 헤드 수
        self.head_dim = int(head_dim or (hidden_size // self.total_num_heads))
        # [한국어] 헤드당 차원. 명시적 head_dim이 없으면 hidden_size / 전체 헤드 수로 계산.
        # 예: Qwen3-0.6B hidden_size=1024, n_heads=16 → head_dim=64
        self.q_size = self.num_heads * self.head_dim
        # [한국어] 이 rank의 Q 프로젝션 출력 크기 (토큰당 바이트가 아닌 차원 수)
        self.kv_size = self.num_kv_heads * self.head_dim
        # [한국어] 이 rank의 K 또는 V 프로젝션 출력 크기
        self.scaling = self.head_dim**-0.5
        # [한국어] Attention 스코어 스케일링 계수: 1/√head_dim. 내적값이 head_dim에 비례해 커지는 것 방지
        self.qkv_bias = qkv_bias  # [한국어] bias 사용 여부 — load_weights()에서 bias 텐서 존재 여부 결정

        self.qkv_proj = QKVParallelLinear(
            # [한국어] Q/K/V 프로젝션을 하나의 레이어로 묶은 ColumnParallelLinear.
            # GQA 비율에 맞게 Q 헤드는 num_heads, K/V 헤드는 num_kv_heads 분할.
            # TP 시 각 rank는 Q:num_heads//tp_size, K:num_kv_heads//tp_size, V:num_kv_heads//tp_size 담당.
            hidden_size,
            self.head_dim,
            self.total_num_heads,
            self.total_num_kv_heads,
            bias=qkv_bias,
        )
        self.o_proj = RowParallelLinear(
            # [한국어] 어텐션 출력 프로젝션 (out_proj).
            # 입력: 각 rank의 num_heads * head_dim → 출력: hidden_size (all-reduce 후).
            # TP 시 각 rank의 부분 결과를 all-reduce로 합쳐 원래 hidden_size 복원.
            self.total_num_heads * self.head_dim,
            hidden_size,
            bias=False,
        )
        self.rotary_emb = get_rope(
            # [한국어] RoPE(Rotary Position Embedding) 인스턴스 생성.
            # head_dim 차원의 각 쌍(pair)에 회전 행렬을 적용해 상대 위치 정보를 Q/K에 인코딩.
            # rope_scaling이 있으면 YaRN/LongRoPE 등 확장 스케일링 적용.
            self.head_dim,
            rotary_dim=self.head_dim,    # [한국어] RoPE를 적용할 차원 수 (head_dim 전체)
            max_position=max_position,   # [한국어] 사전계산 버퍼 크기 (최대 시퀀스 길이)
            base=rope_theta,             # [한국어] 사인파 기본 주파수 θ
            rope_scaling=rope_scaling,   # [한국어] 확장 스케일링 파라미터 (없으면 기본 RoPE)
        )
        self.attn = Attention(
            # [한국어] PagedAttention/FlashAttention 래퍼.
            # KV 캐시에 K/V를 슬롯(slot)에 저장하고, is_prefill에 따라
            # flash_attn_varlen_func (Prefill) 또는 flash_attn_with_kvcache (Decode)를 호출.
            self.num_heads,
            self.head_dim,
            self.scaling,
            self.num_kv_heads,
            use_buffered_page_attention=use_buffered_page_attention,
        )

        if not self.qkv_bias:
            # [한국어] Qwen3 계열(qkv_bias=False)에서 QK-Norm 활성화.
            # Q/K 각각에 RMSNorm을 적용해 헤드 차원에서 스케일 안정화.
            # QK-Norm은 어텐션 스코어의 폭발적 증가를 방지하고 FP16 안정성을 높인다.
            self.q_norm = RMSNorm(self.head_dim, eps=rms_norm_eps)
            # [한국어] Q 헤드 차원(head_dim)에 적용되는 RMSNorm — 헤드별 독립 정규화
            self.k_norm = RMSNorm(self.head_dim, eps=rms_norm_eps)
            # [한국어] K 헤드 차원(head_dim)에 적용되는 RMSNorm — 헤드별 독립 정규화
        else:
            # [한국어] Qwen2 계열(qkv_bias=True)에서는 QK-Norm 비활성화 (None으로 표시)
            self.q_norm = None
            self.k_norm = None

    def forward(
        self, positions: torch.Tensor, hidden_states: torch.Tensor
    ) -> torch.Tensor:
        """
        [한국어]
        QwenAttention.forward - Q/K/V 프로젝션 → RoPE → 어텐션 → 출력 프로젝션

        @positions     : 각 토큰의 시퀀스 내 절대 위치 인덱스.
                         shape=[total_tokens] (플랫) 또는 [batch, seq_len] (배치 3D).
                         dtype=int64. RoPE 사인/코사인 계수 조회에 사용.
        @hidden_states : 입력 은닉 상태.
                         Prefill 플랫: shape=[total_tokens, hidden_size]
                         Prefill 배치: shape=[batch_size, seq_len, hidden_size]
                         Decode 플랫: shape=[num_active_seqs, hidden_size] (총 토큰=시퀀스 수)
        @return        : 어텐션 출력. hidden_states와 동일 shape.
                         shape=[total_tokens, hidden_size] 또는 [batch_size, seq_len, hidden_size]

        두 입력 형식 처리:
          - 3D (dim==3): 배치 형식 [batch, seq, hidden]. 헤드 축 transpose 필요.
          - 2D (dim==2): 플랫 형식 [total_tokens, hidden]. mini-vLLM 내부의 기본 형식.

        Prefill vs Decode 분기:
          - 이 함수 자체에는 분기가 없다. 하위 self.attn이 utils/context.py의 is_prefill을
            읽어 FlashAttention 커널을 선택한다.
          - Prefill: flash_attn_varlen_func — 가변 길이 시퀀스 배치 처리
          - Decode: flash_attn_with_kvcache — KV 캐시 조회, 단일 토큰 처리

        QK-Norm (Qwen3):
          qkv_bias=False이면 Q/K에 RMSNorm을 적용한 뒤 RoPE를 적용한다.
          RoPE 이전에 정규화하는 것이 수치 안정성에 유리하다.

        호출 체인:
          QwenDecoderLayer.forward() → [이 함수] → self.qkv_proj → self.rotary_emb → self.attn → self.o_proj
        """
        qkv = self.qkv_proj(hidden_states)
        # [한국어] QKV 병합 프로젝션: [total_tokens, hidden_size] → [total_tokens, q_size + kv_size * 2]
        # ColumnParallelLinear이므로 각 rank는 자신이 담당하는 헤드 부분만 계산

        if hidden_states.dim() == 3:
            # [한국어] 3D 배치 입력 처리 경로: shape = [batch_size, seq_len, hidden_size]
            # 일반적으로 표준 배치 추론 또는 테스트 시 사용
            batch_size, seq_len, _ = hidden_states.shape  # [한국어] 배치 크기, 시퀀스 길이, 숨겨진 차원 분리
            q, k, v = qkv.split([self.q_size, self.kv_size, self.kv_size], dim=-1)
            # [한국어] QKV 출력을 Q/K/V로 분할. GQA이므로 Q는 q_size, K/V는 각각 kv_size

            q = q.view(batch_size, seq_len, self.num_heads, self.head_dim)
            # [한국어] [batch, seq, q_size] → [batch, seq, num_heads, head_dim] 재형성
            k = k.view(batch_size, seq_len, self.num_kv_heads, self.head_dim)
            # [한국어] [batch, seq, kv_size] → [batch, seq, num_kv_heads, head_dim] 재형성
            v = v.view(batch_size, seq_len, self.num_kv_heads, self.head_dim)
            # [한국어] [batch, seq, kv_size] → [batch, seq, num_kv_heads, head_dim] 재형성

            q = q.transpose(1, 2)
            # [한국어] [batch, seq, heads, dim] → [batch, heads, seq, dim] 전치
            # Attention 백엔드가 기대하는 4D 형식: (batch, heads, seq, dim)
            k = k.transpose(1, 2)
            # [한국어] K도 동일하게 전치 → [batch, num_kv_heads, seq, head_dim]
            v = v.transpose(1, 2)
            # [한국어] V도 동일하게 전치 → [batch, num_kv_heads, seq, head_dim]

            if self.q_norm is not None and self.k_norm is not None:
                # [한국어] Qwen3 QK-Norm 적용 경로 (qkv_bias=False).
                # RoPE 적용 전에 Q/K를 head_dim 차원에서 RMSNorm 정규화.
                q, _ = self.q_norm(q)  # [한국어] Q에 RMSNorm 적용 — 반환값 (normed, residual), residual 버림
                k, _ = self.k_norm(k)  # [한국어] K에 RMSNorm 적용 — 반환값 (normed, residual), residual 버림

            q, k = self.rotary_emb(positions, q, k)
            # [한국어] RoPE 적용: positions에 해당하는 사인/코사인 계수로 Q/K 회전.
            # 상대 위치 정보가 Q·K 내적에 자동으로 인코딩되어 어텐션 스코어에 위치 의존성 부여.
            o = self.attn(q, k, v)
            # [한국어] FlashAttention(또는 PagedAttention) 호출.
            # 내부에서 context.is_prefill을 읽어 Prefill/Decode 경로를 분기.
            # 출력: [batch, heads, seq, head_dim]

            o = o.transpose(1, 2).contiguous()
            # [한국어] [batch, heads, seq, dim] → [batch, seq, heads, dim] 역전치.
            # contiguous() : 이어지는 view()가 연속 메모리를 요구하므로 명시적 연속화
            output = self.o_proj(o.view(batch_size * seq_len, -1))
            # [한국어] 출력 프로젝션(RowParallelLinear):
            # o를 [batch*seq, heads*head_dim]으로 평탄화 후 선형 변환.
            # RowParallel이므로 각 rank의 부분 결과를 all-reduce 후 hidden_size 복원.
            return output.view(batch_size, seq_len, -1)
            # [한국어] [batch*seq, hidden_size] → [batch, seq, hidden_size] 로 복원
        else:
            # [한국어] 2D 플랫 입력 처리 경로: shape = [total_tokens, hidden_size]
            # mini-vLLM 내부 표준 형식 — Prefill(가변 길이 시퀀스 합산)과 Decode 모두 이 경로 사용
            total_tokens, _ = hidden_states.shape  # [한국어] 이번 배치의 총 토큰 수 (모든 시퀀스 합산)
            q, k, v = qkv.split([self.q_size, self.kv_size, self.kv_size], dim=-1)
            # [한국어] [total_tokens, q_size+kv_size+kv_size] → Q/K/V 분할

            q = q.view(total_tokens, self.num_heads, self.head_dim)
            # [한국어] [total_tokens, q_size] → [total_tokens, num_heads, head_dim]
            # StandardAttentionBackend는 3D 입력 (tokens, heads, dim)을 기대함
            k = k.view(total_tokens, self.num_kv_heads, self.head_dim)
            # [한국어] [total_tokens, kv_size] → [total_tokens, num_kv_heads, head_dim]
            v = v.view(total_tokens, self.num_kv_heads, self.head_dim)
            # [한국어] [total_tokens, kv_size] → [total_tokens, num_kv_heads, head_dim]

            if self.q_norm is not None and self.k_norm is not None:
                # [한국어] Qwen3 QK-Norm 적용 (2D 플랫 경로)
                q, _ = self.q_norm(q)  # [한국어] Q head_dim 차원에 RMSNorm 적용
                k, _ = self.k_norm(k)  # [한국어] K head_dim 차원에 RMSNorm 적용

            q, k = self.rotary_emb(positions, q, k)
            # [한국어] RoPE: positions 기반으로 Q/K에 회전 변환 적용 (상대 위치 인코딩)
            o = self.attn(q, k, v)
            # [한국어] 어텐션 계산 + KV 캐시 저장.
            # 출력 형태: [total_tokens, num_heads, head_dim]

            o = o.reshape(total_tokens, self.num_heads * self.head_dim)
            # [한국어] [total_tokens, heads, head_dim] → [total_tokens, heads*head_dim] 평탄화
            # RowParallelLinear 입력 형태 맞춤
            output = self.o_proj(o)
            # [한국어] 출력 프로젝션: [total_tokens, heads*head_dim] → [total_tokens, hidden_size]
            # RowParallel all-reduce로 TP rank 간 결과 합산
            return output  # [한국어] 최종 어텐션 출력: [total_tokens, hidden_size]

    def extra_repr(self) -> str:
        """
        [한국어]
        extra_repr - 모듈 출력 문자열에 헤드 수/차원/bias 정보 추가

        @return: print(model) 시 표시될 추가 정보 문자열

        PyTorch nn.Module의 __repr__ 확장 후크.
        디버깅·로깅 시 모델 구조 파악에 사용.

        호출 체인:
          repr(model) / print(model) → nn.Module.__repr__() → [이 함수]
        """
        return (
            f"num_heads={self.num_heads}, num_kv_heads={self.num_kv_heads}, "
            f"head_dim={self.head_dim}, qkv_bias={self.qkv_bias}"
        )


class QwenMLP(nn.Module):
    """Feed-forward (MLP) block with gated activation.

    [한국어]
    QwenMLP - SwiGLU 활성화 기반 FFN(Feed-Forward Network) 블록

    Qwen 계열의 MLP는 GPT-2/OPT의 단순 FC-GELU-FC와 달리
    gate 경로와 up 경로를 합친 SwiGLU(SiLU + element-wise multiply)를 사용한다.
    gate_proj와 up_proj를 MergedColumnParallelLinear로 병합해 하나의 행렬 곱으로 처리한다.

    연산 흐름:
      x → [gate_proj, up_proj] (MergedColumnParallel, 동시에 계산)
         → gate_out, up_out 분리
         → silu(gate_out) * up_out  (SwiGLU)
         → down_proj (RowParallel, all-reduce)

    필드:
    """
    _ACTIVATION_FN_MAP = {
        "silu": SiluAndMul,
        # [한국어] 지원하는 활성화 함수 매핑.
        # 설정자: 클래스 정의 시 하드코딩. "silu"만 지원 (Qwen 계열 표준).
        # 읽는 자: __init__()에서 hidden_act 문자열로 조회.
        # 값 범위: 현재 "silu" 1개만 지원. 추가 시 이 딕셔너리에 등록.
        # 동기화: 클래스 변수, 인스턴스 간 공유, 런타임 불변.
    }

    def __init__(
        self, hidden_size: int, intermediate_size: int, hidden_act: str
    ) -> None:
        """
        [한국어]
        QwenMLP.__init__ - SwiGLU MLP 블록 초기화

        @hidden_size      : 입/출력 차원 = 모델 숨겨진 차원. gate_up 입력 크기 및 down 출력 크기.
        @intermediate_size: FFN 중간 차원 (일반적으로 hidden_size의 ~2.7배). gate와 up 각각의 출력 크기.
        @hidden_act       : 활성화 함수 이름 문자열 ("silu" 지원). _ACTIVATION_FN_MAP에서 조회.

        TP 설계:
          - gate_up_proj: MergedColumnParallelLinear → [gate, up] 두 파트를 동시에 ColumnParallel 분할
          - down_proj   : RowParallelLinear → all-reduce로 rank 간 결과 합산

        호출 체인:
          QwenDecoderLayer.__init__() → [이 함수]
        """
        super().__init__()  # [한국어] nn.Module 기반 초기화
        self.gate_up_proj = MergedColumnParallelLinear(
            # [한국어] gate_proj와 up_proj를 병합한 ColumnParallelLinear.
            # 입력: [total_tokens, hidden_size]
            # 출력: [total_tokens, intermediate_size * 2] (gate||up 연결)
            # TP 시 각 rank는 intermediate_size*2 // tp_size 크기의 출력 담당
            hidden_size,
            [intermediate_size] * 2,   # [한국어] [intermediate_size, intermediate_size]: gate와 up 각각의 출력 크기
            bias=False,                 # [한국어] Qwen MLP는 bias 없음
        )
        self.down_proj = RowParallelLinear(
            # [한국어] SwiGLU 이후 hidden_size로 투영하는 RowParallelLinear.
            # 입력: [total_tokens, intermediate_size] (각 rank의 부분 결과)
            # 출력: [total_tokens, hidden_size] (all-reduce 후 합산)
            intermediate_size,
            hidden_size,
            bias=False,  # [한국어] Qwen MLP는 bias 없음
        )

        if hidden_act not in self._ACTIVATION_FN_MAP:
            # [한국어] 지원하지 않는 활성화 함수 요청 시 즉시 에러 — 잘못된 config 조기 검출
            raise ValueError(
                f"Unsupported activation function: '{hidden_act}'. "
                f"Supported activations: {list(self._ACTIVATION_FN_MAP.keys())}"
            )

        self.act_fn = self._ACTIVATION_FN_MAP[hidden_act]()
        # [한국어] SiluAndMul 인스턴스 생성.
        # forward 시 gate_up 출력을 반으로 나눠 silu(gate) * up 계산.
        self.hidden_act = hidden_act            # [한국어] 활성화 함수 이름 저장 (extra_repr/직렬화용)
        self.intermediate_size = intermediate_size  # [한국어] FFN 중간 차원 저장 (extra_repr용)
        self.hidden_size = hidden_size          # [한국어] 입출력 차원 저장 (extra_repr용)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        [한국어]
        QwenMLP.forward - SwiGLU FFN 순전파

        @x     : 어텐션 서브레이어 출력.
                 shape=[total_tokens, hidden_size] (플랫) 또는 [batch, seq, hidden_size] (배치)
                 dtype=float16 또는 bfloat16
        @return: FFN 출력 텐서. x와 동일 shape.

        연산 단계:
          1. gate_up_proj(x): hidden_size → intermediate_size * 2 (gate/up 동시 계산)
          2. act_fn(gate_up): SwiGLU = silu(gate) * up 활성화
          3. down_proj(x): intermediate_size → hidden_size (all-reduce)

        호출 체인:
          QwenDecoderLayer.forward() → [이 함수]
          → self.gate_up_proj → self.act_fn → self.down_proj
        """
        gate_up = self.gate_up_proj(x)
        # [한국어] gate/up 병합 프로젝션: [total_tokens, hidden] → [total_tokens, intermediate*2]
        # gate_up[:, :intermediate_size] = gate 부분, gate_up[:, intermediate_size:] = up 부분
        x = self.act_fn(gate_up)
        # [한국어] SwiGLU 활성화: gate_up을 절반으로 분할 후 silu(gate) * up 계산
        # 출력: [total_tokens, intermediate_size] — up 크기로 압축됨
        x = self.down_proj(x)
        # [한국어] down 프로젝션: [total_tokens, intermediate] → [total_tokens, hidden_size]
        # RowParallelLinear all-reduce로 TP rank 간 결과 합산
        return x  # [한국어] FFN 출력: [total_tokens, hidden_size]

    def extra_repr(self) -> str:
        """
        [한국어]
        extra_repr - MLP 구성 정보를 모듈 repr에 추가

        @return: print(model) 시 표시될 MLP 설정 문자열

        호출 체인:
          repr(model) / print(model) → nn.Module.__repr__() → [이 함수]
        """
        return (
            f"hidden_size={self.hidden_size}, "
            f"intermediate_size={self.intermediate_size}, "
            f"hidden_act={self.hidden_act}"
        )


class QwenDecoderLayer(nn.Module):
    """A single transformer decoder layer for Qwen-style models.

    [한국어]
    QwenDecoderLayer - Qwen 스타일 Transformer 디코더 레이어 (Pre-LN 아키텍처)

    표준 Transformer 디코더 레이어를 Pre-LayerNorm(Pre-LN) 방식으로 구현.
    Pre-LN은 잔차 연결 전에 정규화를 적용해 학습 안정성이 높다 (Post-LN 대비).

    연산 흐름 (Pre-LN):
      hidden_states → input_layernorm (RMSNorm) → self_attn (QwenAttention)
                    → 잔차 연결 (residual + attn_out)
                    → post_attention_layernorm (RMSNorm) → mlp (QwenMLP)
                    → 잔차 연결 (residual + mlp_out)

    최적화: residual을 별도 인자로 전달해 fused-RMSNorm+add (RMSNorm이 잔차 더하기를 내부에서 처리)를
    가능하게 한다. 이는 메모리 대역폭 절약 및 커널 융합 기회를 제공한다.

    필드:
    """
    attention_cls = QwenAttention
    # [한국어] 이 레이어에서 사용할 어텐션 클래스.
    # 설정자: Qwen2DecoderLayer → Qwen2Attention, Qwen3DecoderLayer → Qwen3Attention으로 재정의.
    # 읽는 자: __init__()에서 self.self_attn = self.attention_cls(...)로 인스턴스화.
    # 값 범위: QwenAttention의 서브클래스.
    # 동기화: 클래스 변수, 런타임 불변.

    def __init__(self, config) -> None:
        """
        [한국어]
        QwenDecoderLayer.__init__ - 디코더 레이어 구성요소(Attention + MLP + RMSNorm × 2) 초기화

        @config: HuggingFace 모델 config 객체.
                 필요 속성: hidden_size, num_attention_heads, num_key_value_heads,
                           max_position_embeddings, rms_norm_eps, intermediate_size, hidden_act,
                           attention_bias(선택), head_dim(선택), rope_scaling(선택)

        _resolve_rope_theta()/_resolve_rope_scaling()로 config에서 RoPE 파라미터를 안전하게 추출.
        attention_cls 클래스 변수를 통해 Qwen2/Qwen3 차이를 유연하게 처리.

        호출 체인:
          QwenModel.__init__() → [이 함수] (num_hidden_layers번 반복)
        """
        super().__init__()  # [한국어] nn.Module 기반 초기화
        self.self_attn = self.attention_cls(
            # [한국어] 어텐션 서브레이어 인스턴스화.
            # attention_cls는 Qwen2Attention 또는 Qwen3Attention (서브클래스에서 지정).
            hidden_size=config.hidden_size,
            num_heads=config.num_attention_heads,
            num_kv_heads=config.num_key_value_heads,
            max_position=config.max_position_embeddings,
            rms_norm_eps=config.rms_norm_eps,
            qkv_bias=getattr(
                config, "attention_bias", self.attention_cls.default_qkv_bias
                # [한국어] config.attention_bias가 없으면 서브클래스 기본값 사용
                # Qwen2: True(bias 있음), Qwen3: False(QK-Norm 활성화)
            ),
            head_dim=getattr(config, "head_dim", None),
            # [한국어] head_dim을 config에서 명시적으로 지정한 경우 사용, 없으면 None → 자동 계산
            rope_theta=_resolve_rope_theta(
                config, self.attention_cls.default_rope_theta
                # [한국어] config의 여러 위치에서 rope_theta 탐색, 없으면 서브클래스 기본값
            ),
            rope_scaling=_resolve_rope_scaling(config),
            # [한국어] rope_scaling 정제 후 전달 (불필요 키 제거)
            use_buffered_page_attention=getattr(
                config, "use_buffered_page_attention", False
                # [한국어] BufferedPageAttention 백엔드 사용 여부 — Config에서 hf_config에 주입됨
            ),
        )
        self.mlp = QwenMLP(
            # [한국어] SwiGLU MLP 서브레이어 인스턴스화
            hidden_size=config.hidden_size,
            intermediate_size=config.intermediate_size,
            hidden_act=config.hidden_act,  # [한국어] Qwen 계열은 "silu"
        )
        self.input_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        # [한국어] 어텐션 입력 전 RMSNorm (Pre-LN의 첫 번째 정규화).
        # 잔차를 누적하는 fused-add+norm 방식 지원: forward(hidden, residual) → (normed, residual+hidden)
        self.post_attention_layernorm = RMSNorm(
            config.hidden_size, eps=config.rms_norm_eps
        )
        # [한국어] MLP 입력 전 RMSNorm (Pre-LN의 두 번째 정규화).
        # 어텐션 출력 + 잔차 합산 후 정규화 → MLP 입력으로 전달

    def forward(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        residual: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """
        [한국어]
        QwenDecoderLayer.forward - Pre-LN Transformer 디코더 레이어 순전파

        @positions    : 토큰 위치 인덱스. shape=[total_tokens], dtype=int64. RoPE에 전달.
        @hidden_states: 이전 레이어 출력 (또는 임베딩). shape=[total_tokens, hidden_size].
        @residual     : 잔차 연결 누적 텐서. 첫 번째 레이어 호출 시 None, 이후 이전 레이어 residual.
                        fused-add+norm을 위해 RMSNorm에 함께 전달.
        @return       : (hidden_states, residual) 쌍.
                        hidden_states: MLP 출력 (다음 레이어의 입력으로 전달).
                        residual: 이 레이어의 residual (다음 레이어 RMSNorm에 전달).

        잔차 처리 방식:
          - residual is None (첫 번째 레이어):
              residual = hidden_states (초기화)
              hidden_states = RMSNorm(hidden_states) (정규화만)
          - residual is not None:
              hidden_states, residual = RMSNorm(hidden_states, residual)
              → fused-add+norm: residual += hidden_states, then normalize(residual)
              이 방식은 별도 add 커널 없이 RMSNorm 내에서 잔차 합산을 처리

        호출 체인:
          QwenModel.forward() → [이 함수] (layers 루프) → self.self_attn → self.mlp
        """
        if residual is None:
            # [한국어] 첫 번째 디코더 레이어 (임베딩에서 직접 입력):
            # hidden_states를 residual로 저장하고, 정규화는 hidden_states에만 적용
            residual = hidden_states  # [한국어] 잔차 초기화: 임베딩 출력을 residual로 설정
            hidden_states, _ = self.input_layernorm(hidden_states)
            # [한국어] 단순 RMSNorm — 두 번째 반환값(residual 갱신)은 None이므로 버림
        else:
            # [한국어] 이후 레이어: fused-add+norm — RMSNorm이 잔차 합산을 내부에서 처리
            # RMSNorm.forward(hidden_states, residual):
            #   residual = residual + hidden_states  (이전 레이어 출력 더하기)
            #   return normalize(residual), residual
            hidden_states, residual = self.input_layernorm(hidden_states, residual)

        hidden_states = self.self_attn(positions, hidden_states)
        # [한국어] 어텐션 서브레이어: 정규화된 hidden_states → 어텐션 출력
        # 내부에서 KV 캐시 저장 및 FlashAttention 호출

        hidden_states, residual = self.post_attention_layernorm(hidden_states, residual)
        # [한국어] fused-add+norm (두 번째):
        # residual += attn_output, hidden_states = normalize(residual)
        # → MLP 입력 준비

        hidden_states = self.mlp(hidden_states)
        # [한국어] MLP 서브레이어: 정규화된 hidden_states → SwiGLU FFN 출력
        return hidden_states, residual
        # [한국어] (mlp_output, 누적 residual) 반환.
        # 다음 레이어에서 residual에 mlp_output을 더한 후 RMSNorm 적용


class QwenModel(nn.Module):
    """Qwen model backbone: token embedding followed by stacked decoder layers.

    [한국어]
    QwenModel - Qwen 모델 백본: 토큰 임베딩 + 디코더 레이어 스택 + 최종 RMSNorm

    이 클래스는 순수 인코딩 역할만 담당한다. LM Head(logits 계산)는
    상위 QwenForCausalLM에 위임된다.

    필드:
    """
    decoder_layer_cls = QwenDecoderLayer
    # [한국어] 이 모델이 사용하는 디코더 레이어 클래스.
    # 설정자: Qwen2Model → Qwen2DecoderLayer, Qwen3Model → Qwen3DecoderLayer로 재정의.
    # 읽는 자: __init__()에서 nn.ModuleList 생성 시 사용.
    # 값 범위: QwenDecoderLayer의 서브클래스.
    # 동기화: 클래스 변수, 런타임 불변.

    def __init__(self, config) -> None:
        """
        [한국어]
        QwenModel.__init__ - 임베딩 + 디코더 레이어 스택 + 최종 정규화 초기화

        @config: HuggingFace 모델 config.
                 필요 속성: vocab_size, hidden_size, num_hidden_layers, rms_norm_eps

        호출 체인:
          QwenForCausalLM.__init__() → [이 함수]
        """
        super().__init__()  # [한국어] nn.Module 기반 초기화
        self.config = config  # [한국어] config 보존 — 추후 vocab_size 등 참조용
        self.embed_tokens = VocabParallelEmbedding(
            # [한국어] 어휘 임베딩 테이블. input_ids → dense 벡터 변환.
            # TP 시 vocab 축을 분할해 각 rank가 일부 토큰 임베딩만 담당.
            # 가중치는 lm_head와 공유 가능 (tie_word_embeddings=True 시).
            config.vocab_size, config.hidden_size
        )
        self.layers = nn.ModuleList(
            # [한국어] 디코더 레이어 스택: num_hidden_layers개의 QwenDecoderLayer 인스턴스.
            # nn.ModuleList로 관리해 파라미터 자동 등록 + named_parameters() 접근 가능.
            [self.decoder_layer_cls(config) for _ in range(config.num_hidden_layers)]
        )
        self.norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        # [한국어] 최종 출력 RMSNorm. 모든 디코더 레이어 통과 후 hidden_states 정규화.
        # LM Head 입력 전 마지막 정규화 단계.

    def forward(self, input_ids: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
        """
        [한국어]
        QwenModel.forward - 토큰 ID 입력에서 숨겨진 상태 출력까지의 전체 인코딩

        @input_ids : 입력 토큰 ID. shape=[total_tokens], dtype=int64.
                     Prefill: 프롬프트 토큰 전체, Decode: 마지막 생성 토큰만.
        @positions : 각 토큰의 시퀀스 내 위치. shape=[total_tokens], dtype=int64.
                     RoPE 적용 및 KV 캐시 슬롯 결정에 사용.
        @return    : 모든 디코더 레이어 통과 후 정규화된 숨겨진 상태.
                     shape=[total_tokens, hidden_size], dtype=float16/bfloat16.
                     compute_logits()에서 LM Head 적용 전 중간 표현.

        실행 컨텍스트: Rank 0 및 Rank>0 worker 모두 동일하게 실행.
        TP 통신은 각 레이어 내부의 RowParallelLinear at-reduce에서 발생.

        호출 체인:
          QwenForCausalLM.forward() → [이 함수]
          → self.embed_tokens → [layer.forward() × num_hidden_layers] → self.norm
        """
        hidden_states = self.embed_tokens(input_ids)
        # [한국어] 토큰 ID → 임베딩 벡터: [total_tokens] → [total_tokens, hidden_size]
        # TP 시 VocabParallelEmbedding이 vocab 축 분할 후 all-reduce로 합산
        residual = None  # [한국어] 잔차 초기화: 첫 레이어에서 None → embed_tokens 출력이 초기 residual
        for layer in self.layers:
            # [한국어] num_hidden_layers번 반복 — 각 레이어가 hidden_states와 residual을 갱신
            hidden_states, residual = layer(positions, hidden_states, residual)
        hidden_states, _ = self.norm(hidden_states, residual)
        # [한국어] 마지막 레이어 출력에 fused-add+norm 적용:
        # hidden_states = normalize(hidden_states + residual) → 최종 표현
        # 두 번째 반환값(residual)은 불필요하므로 버림
        return hidden_states  # [한국어] [total_tokens, hidden_size] 최종 은닉 상태


class QwenForCausalLM(nn.Module):
    """Causal language-modeling wrapper with LM head.

    [한국어]
    QwenForCausalLM - QwenModel + LM Head로 구성된 언어 모델 최상위 래퍼

    이 클래스가 InferenceExecutor에서 직접 호출되는 모델 진입점이다.
    forward()는 숨겨진 상태만 반환하고, compute_logits()에서 LM Head를 별도 호출한다.
    이 분리는 CUDA Graph 캡처 시 logits 계산을 선택적으로 포함/제외하기 위함이다.

    packed_modules_mapping:
      HuggingFace 체크포인트에는 q_proj, k_proj, v_proj가 별도 파라미터로 저장되어 있다.
      mini-vLLM 내부에서는 이를 QKVParallelLinear의 qkv_proj 하나로 병합한다.
      load_weights()에서 이 매핑을 사용해 HF 이름 → 내부 이름 + shard_id 변환.

    필드:
    """
    model_cls = QwenModel
    # [한국어] 백본 모델 클래스.
    # 설정자: Qwen2ForCausalLM → Qwen2Model, Qwen3ForCausalLM → Qwen3Model로 재정의.
    # 읽는 자: __init__()에서 self.model = self.model_cls(config).
    # 값 범위: QwenModel의 서브클래스.
    # 동기화: 클래스 변수, 런타임 불변.

    packed_modules_mapping = {
        "q_proj": ("qkv_proj", "q"),
        # [한국어] HF q_proj 파라미터 → qkv_proj의 q 샤드로 로드.
        # 설정자: 클래스 정의 시 하드코딩. 서브클래스에서 재정의 가능.
        # 읽는 자: load_weights()에서 HF 체크포인트 파라미터 이름 매핑 시 사용.
        # 값: (병합 대상 파라미터 이름, 샤드 ID). shard_id는 weight_loader에 전달됨.
        "k_proj": ("qkv_proj", "k"),
        # [한국어] HF k_proj → qkv_proj의 k 샤드
        "v_proj": ("qkv_proj", "v"),
        # [한국어] HF v_proj → qkv_proj의 v 샤드
        "gate_proj": ("gate_up_proj", 0),
        # [한국어] HF gate_proj → gate_up_proj의 0번 샤드 (gate 부분)
        "up_proj": ("gate_up_proj", 1),
        # [한국어] HF up_proj → gate_up_proj의 1번 샤드 (up 부분)
    }

    def __init__(self, config) -> None:
        """
        [한국어]
        QwenForCausalLM.__init__ - 모델 백본 + LM Head 초기화, 임베딩 가중치 공유 설정

        @config: HuggingFace 모델 config.
                 tie_word_embeddings: True이면 LM head 가중치 = 임베딩 가중치 (공유)

        호출 체인:
          ModelManager._load_model() → create_model(hf_config) → [이 함수]
        """
        super().__init__()  # [한국어] nn.Module 기반 초기화
        self.config = config  # [한국어] config 보존 — 추후 참조용
        self.model = self.model_cls(config)  # [한국어] 백본 모델 인스턴스화 (임베딩 + 레이어 스택 + norm)
        self.lm_head = ParallelLMHead(config.vocab_size, config.hidden_size)
        # [한국어] LM Head: [hidden_size] → [vocab_size] 선형 변환.
        # TP 시 vocab 축 분할 후 all-gather.
        if getattr(config, "tie_word_embeddings", False):
            # [한국어] 임베딩-LM Head 가중치 공유 (tie_word_embeddings=True 시).
            # 동일 파라미터를 공유해 모델 파라미터 수 절약 (GPT-2 스타일).
            # 가중치 공유이므로 역전파 시 두 경로의 그레디언트가 합산됨 (추론 전용이므로 무관).
            self.lm_head.weight = self.model.embed_tokens.weight

    def forward(self, input_ids: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
        """
        [한국어]
        QwenForCausalLM.forward - 토큰 ID → 숨겨진 상태 (logits 계산은 compute_logits()에서 분리)

        @input_ids : 입력 토큰 ID. shape=[total_tokens], dtype=int64.
        @positions : 토큰 위치 인덱스. shape=[total_tokens], dtype=int64.
        @return    : 숨겨진 상태. shape=[total_tokens, hidden_size].

        CUDA Graph 설계 이유:
          forward()와 compute_logits()를 분리함으로써, CUDA Graph 캡처 시
          forward()만 그래프에 포함하고 compute_logits()는 그래프 밖에서 호출할 수 있다.
          이 분리는 InferenceExecutor에서 선택한 토큰 위치만 logits 계산에 사용하는 패턴을 지원.

        호출 체인:
          InferenceExecutor → [이 함수] → self.model.forward()
        """
        return self.model(input_ids, positions)  # [한국어] 백본 모델에 위임 → hidden_states 반환

    def set_kv_cache(self, kv_cache: list[tuple[torch.Tensor, torch.Tensor]]) -> None:
        """
        [한국어]
        set_kv_cache - 모든 디코더 레이어의 Attention 모듈에 KV 캐시 텐서 주입

        @kv_cache: [(k_cache, v_cache), ...] 리스트. 레이어 인덱스 순서.
                   k_cache: shape=[num_blocks, block_size, num_kv_heads, head_dim]
                   v_cache: shape=[num_blocks, block_size, num_kv_heads, head_dim]
                   사전 할당된 GPU 메모리 텐서 — 추론 중 KV를 이 텐서에 in-place 저장.

        KV 캐시 주입 방식:
          각 레이어의 self_attn.attn(Attention 인스턴스)에 k_cache/v_cache 속성으로 설정.
          Attention 레이어는 forward 시 이 텐서에 직접 K/V를 저장(slot_mapping 기반).

        호출 체인:
          InferenceExecutor._init_kv_cache() → [이 함수]
          → layer.self_attn.attn.k_cache/v_cache 설정
        """
        for layer_idx, layer in enumerate(self.model.layers):
            # [한국어] 레이어 인덱스와 레이어 인스턴스를 순서대로 순회
            if layer_idx < len(kv_cache):
                # [한국어] kv_cache 리스트 범위 초과 방지 (레이어 수 > kv_cache 길이인 경우 스킵)
                k_cache, v_cache = kv_cache[layer_idx]  # [한국어] 이 레이어의 K/V 캐시 텐서 분리
                layer.self_attn.attn.k_cache = k_cache  # [한국어] Attention 객체에 K 캐시 텐서 주입
                layer.self_attn.attn.v_cache = v_cache  # [한국어] Attention 객체에 V 캐시 텐서 주입

    def compute_logits(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """
        [한국어]
        compute_logits - 숨겨진 상태에서 어휘 로짓 계산

        @hidden_states: forward() 출력. shape=[total_tokens, hidden_size] 또는
                        sampling 대상 토큰만 선택된 경우 [num_sampled, hidden_size].
        @return       : 어휘 로짓. shape=[total_tokens, vocab_size] (또는 [num_sampled, vocab_size]).
                        Sampler가 이 로짓으로 다음 토큰을 샘플링.

        forward()와 분리된 이유:
          InferenceExecutor는 Decode 단계에서 마지막 토큰의 hidden_state만 선택해
          compute_logits()에 전달한다. 이 선택 연산이 CUDA Graph 밖에서 이루어지므로
          forward/compute_logits 분리가 필요.

        호출 체인:
          InferenceExecutor → [이 함수] → self.lm_head
        """
        return self.lm_head(hidden_states)  # [한국어] LM Head 선형 변환: hidden → vocab_size

    def load_weights(self, weights: dict[str, Any]) -> None:
        """
        [한국어]
        load_weights - HuggingFace 체크포인트 가중치를 mini-vLLM 내부 파라미터에 로드

        @weights: {파라미터_이름: 텐서} 딕셔너리.
                  loader.py의 load_model()이 safetensors 파일에서 읽어 전달.

        핵심 변환 로직:
          1. rotary_emb.inv_freq 건너뜀: RoPE 주파수는 런타임에 계산하므로 저장 가중치 불필요.
          2. packed_modules_mapping으로 q_proj/k_proj/v_proj/gate_proj/up_proj를
             qkv_proj/gate_up_proj의 샤드로 매핑.
          3. weight_loader가 있는 파라미터(ColumnParallel 등): weight_loader(param, weight, shard_id) 호출
             → TP 샤드 분할 자동 처리.
          4. weight_loader가 없는 파라미터: param.data.copy_(loaded_weight) 직접 복사.

        TP 샤드 분할:
          QKVParallelLinear, MergedColumnParallelLinear 등의 파라미터에는 weight_loader가 있어
          shard_id(q/k/v/0/1/None)에 따라 자신의 rank에 해당하는 슬라이스를 추출해 저장.

        실행 컨텍스트:
          ModelManager._load_model() 내에서 CPU에서 실행 (모델을 GPU로 이동하기 전).

        호출 체인:
          ModelManager._load_model() → load_model() (loader.py) → [이 함수]
        """
        params_dict = dict(self.named_parameters())
        # [한국어] 모든 파라미터를 {이름: 텐서} 딕셔너리로 변환 — O(1) 조회를 위해

        for name, loaded_weight in weights.items():
            # [한국어] 체크포인트의 각 파라미터 이름과 텐서를 순회
            if "rotary_emb.inv_freq" in name:
                # [한국어] RoPE 역주파수 파라미터 건너뜀.
                # inv_freq는 런타임에 get_rope()가 직접 계산하므로 체크포인트 값 불필요.
                continue

            param = None       # [한국어] 매핑된 내부 파라미터 (찾으면 설정)
            loaded_shard_id = None  # [한국어] weight_loader에 전달할 샤드 ID (q/k/v/0/1/None)

            for key, (new_key, shard_id) in self.packed_modules_mapping.items():
                # [한국어] packed_modules_mapping의 각 (HF 키 → 내부 키+샤드ID) 쌍을 검사
                if name.endswith(f"{key}.weight") or name.endswith(f"{key}.bias"):
                    # [한국어] 현재 HF 파라미터 이름이 매핑 키 중 하나와 일치하는지 확인
                    # 예: "model.layers.0.self_attn.q_proj.weight" → "q_proj"
                    parts = name.split(".")  # [한국어] 이름을 "." 기준으로 분리
                    if len(parts) >= 2 and parts[-2] == key:
                        # [한국어] 마지막 두 부분이 key.weight 또는 key.bias 인지 확인
                        parts[-2] = new_key  # [한국어] HF 이름 → 내부 이름으로 치환 (q_proj → qkv_proj)
                        internal_name = ".".join(parts)  # [한국어] 치환된 내부 파라미터 이름 재구성
                        if internal_name in params_dict:
                            # [한국어] 내부 파라미터 딕셔너리에 해당 이름이 존재하는지 확인
                            param = params_dict[internal_name]  # [한국어] 내부 파라미터 텐서 참조
                            loaded_shard_id = shard_id  # [한국어] weight_loader에 전달할 샤드 ID 저장
                        break  # [한국어] 첫 매칭에서 중단 (중복 매칭 방지)

            if param is None and name in params_dict:
                # [한국어] packed_modules_mapping에 없는 일반 파라미터 (예: lm_head.weight, embed_tokens.weight)
                param = params_dict[name]  # [한국어] 이름 그대로 내부 파라미터 참조

            if param is not None:
                # [한국어] 매핑된 내부 파라미터가 있으면 가중치 로드
                if hasattr(param, "weight_loader"):
                    # [한국어] ColumnParallel/RowParallel 파라미터: weight_loader 호출
                    # weight_loader가 TP rank에 맞는 슬라이스 추출 및 param.data 갱신
                    param.weight_loader(param, loaded_weight, loaded_shard_id)
                else:
                    # [한국어] 일반 파라미터: 직접 복사 (bias, norm 가중치 등)
                    param.data.copy_(loaded_weight)
