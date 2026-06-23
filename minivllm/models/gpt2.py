"""
[한국어 설명] GPT-2 모델 구현 (gpt2.py)

=== 파일의 역할 ===
이 파일은 OpenAI GPT-2 모델을 mini-vLLM 빌딩 블록으로 구현한다.
GPT-2는 decoder-only Transformer로, Learned Positional Embedding(오프셋 없음),
Pre-LayerNorm(Pre-LN) 아키텍처, GeLU 활성화, MHA(num_kv_heads == num_heads)를 사용한다.
HuggingFace GPT-2는 가중치를 Conv1D 형식(in, out)으로 저장하므로,
load_weights()에서 전치(transpose)와 이름 재매핑이 필요하다.
QKV를 c_attn 하나로 합쳐 저장하므로 Q/K/V 샤드 분리 로직도 포함한다.

=== 전체 아키텍처에서의 위치 ===
아키텍처 계층: InferenceExecutor → GPT2ForCausalLM.forward(input_ids, positions)
              → GPT2Model.forward()
                  → embed_tokens (VocabParallelEmbedding)  ← token embedding
                  → embed_positions (nn.Embedding)         ← learned pos embedding (offset 없음)
                  → [GPT2Block × n_layer]:
                      ln_1 → GPT2Attention → 잔차(+)
                      ln_2 → GPT2MLP       → 잔차(+)
                  → ln_f (최종 LayerNorm)
              → compute_logits() → ParallelLMHead

호출 체인:
  ModelManager._load_model() → create_model(hf_config) → GPT2ForCausalLM.__init__()
  InferenceExecutor → GPT2ForCausalLM.forward()
  ModelManager._load_model() → load_model() → GPT2ForCausalLM.load_weights()

실행 컨텍스트: Rank 0 메인 프로세스 및 Rank>0 worker 프로세스에서 동일하게 실행.
TP 통신은 QKVParallelLinear, ColumnParallelLinear, RowParallelLinear 경계에서 발생.

=== 타 모듈과의 연결 ===
의존(import):
  - re, typing: 정규식 파라미터 이름 파싱, 타입 힌트
  - minivllm.models.layers: Attention, ColumnParallelLinear, ParallelLMHead,
                            QKVParallelLinear, RowParallelLinear, VocabParallelEmbedding

피의존(이 파일을 사용하는 곳):
  - minivllm/models/registry.py → SUPPORTED_MODELS["GPT2LMHeadModel"] = GPT2ForCausalLM
  - minivllm/models/__init__.py  → 패키지 공개 API로 재수출

데이터 흐름:
  input_ids [total_tokens] + positions [total_tokens]
  → embed_tokens + embed_positions (합산)
  → [GPT2Block × n_layer]: ln_1 → attn → + residual → ln_2 → mlp → + residual
  → ln_f → hidden_states [total_tokens, n_embd]
  → compute_logits() → logits [total_tokens, vocab_size]

HuggingFace 이름 변환 (load_weights):
  transformer.h.{i}.attn.c_attn.weight → (Conv1D 전치) → qkv_proj.weight (q/k/v 샤드 분리)
  transformer.h.{i}.attn.c_proj.weight → (Conv1D 전치) → out_proj.weight
  transformer.h.{i}.mlp.c_fc.weight   → (Conv1D 전치) → fc1.weight
  transformer.h.{i}.mlp.c_proj.weight → (Conv1D 전치) → fc2.weight
  transformer.wte.weight               → embed_tokens.weight (LM head 공유)
  transformer.wpe.weight               → embed_positions.weight

=== 주요 함수/구조체 요약 ===
  GPT2Attention.forward()     : MHA(RoPE 없음), 플랫 2D 입력만 처리 — total_tokens 기준
  GPT2MLP.forward()           : fc1 → GeLU → fc2 (SwiGLU 아님)
  GPT2Block.forward()         : Pre-LN × 2 + 잔차 × 2, residual 외부 관리 안 함
  GPT2Model.forward()         : 임베딩 합산 → 블록 스택 → 최종 LayerNorm
  GPT2ForCausalLM.load_weights(): Conv1D 전치 + c_attn q/k/v 샤드 분리 + HF→내부 이름 재매핑
"""

"""GPT2 model implementation for mini-vLLM.

GPT2 is a decoder-only transformer with:
- Learned absolute positional embeddings (no offset)
- Pre-LayerNorm architecture
- GeLU activation
- Fused QKV projection (Conv1D in HuggingFace)
- Tied input/output embeddings

HuggingFace GPT2 uses Conv1D whose weights are stored as (in, out), i.e. the
transpose of PyTorch nn.Linear (out, in). load_weights handles this transpose.
"""

from __future__ import annotations  # [한국어] Python 3.9 이하에서도 `list[...]` 등 제너릭 타입 힌트 사용 허용

import re   # [한국어] 정규식 — HuggingFace 레이어 이름(transformer.h.{i}.*)에서 레이어 인덱스 추출
from typing import Any  # [한국어] dict[str, Any] 타입 힌트용

import torch  # [한국어] PyTorch 텐서/모듈 기반
from torch import nn  # [한국어] nn.Module, nn.LayerNorm, nn.GELU, nn.Embedding 사용

from minivllm.models.layers import (
    Attention,               # [한국어] PagedAttention+FlashAttention 래퍼 — KV 캐시 저장 + 어텐션 계산
    ColumnParallelLinear,    # [한국어] fc1(FFN 입력 프로젝션)에 사용 — TP 시 출력 차원 분할
    ParallelLMHead,          # [한국어] 최종 vocab 로짓 계산 — TP 시 vocab 분할 + all-gather
    QKVParallelLinear,       # [한국어] Q/K/V 병합 프로젝션 (MHA: num_kv_heads=num_heads)
    RowParallelLinear,       # [한국어] out_proj/fc2에 사용 — TP all-reduce로 결과 합산
    VocabParallelEmbedding,  # [한국어] 어휘 토큰 임베딩 — TP 시 vocab 축 분할
)
from minivllm.utils.logger_utils import get_logger  # [한국어] 모듈별 로거 생성 유틸

logger = get_logger(__name__)  # [한국어] 이 모듈 전용 로거 (minivllm.models.gpt2)

__all__ = ["GPT2ForCausalLM"]  # [한국어] 패키지 공개 API — 외부에서 import 가능한 이름

_LAYER_RE = re.compile(r"transformer\.h\.(\d+)\.(.*)")
# [한국어] HuggingFace GPT-2 레이어 이름 파싱 정규식.
# 패턴: "transformer.h.{layer_idx}.{rest}"
# 예: "transformer.h.0.attn.c_attn.weight" → 그룹(1)="0", 그룹(2)="attn.c_attn.weight"
# load_weights()에서 각 파라미터의 레이어 인덱스(m.group(1))와 세부 경로(m.group(2)) 추출에 사용.


class GPT2Attention(nn.Module):
    """GPT2 multi-head self-attention (no RoPE).

    [한국어]
    GPT2Attention - GPT-2 Multi-Head Attention (MHA, RoPE 없음)

    OPT와 유사하게 MHA(num_kv_heads == num_heads)를 사용하고 RoPE가 없다.
    위치 정보는 GPT2Model에서 embed_positions가 hidden_states에 더해져 전달된다.

    Qwen과의 차이:
      - GQA 없음: num_kv_heads == num_heads
      - RoPE 없음: 위치 임베딩이 입력에 이미 포함
      - 플랫 2D 입력만 처리: [total_tokens, n_embd] — 배치 3D 경로 없음
      - bias: QKV/out_proj 모두 True (GPT-2 원본 설계)

    필드:
    """

    def __init__(self, config, use_buffered_page_attention: bool = False) -> None:
        """
        [한국어]
        GPT2Attention.__init__ - MHA 어텐션 블록 초기화

        @config                     : HuggingFace GPT2Config.
                                      n_embd: 임베딩 차원, n_head: 헤드 수
        @use_buffered_page_attention: BufferedPageAttention 백엔드 사용 여부

        TP 설계:
          - qkv_proj: QKVParallelLinear(ColumnParallel) — 헤드를 rank 수로 분할
          - out_proj : RowParallelLinear — all-reduce로 합산 후 n_embd 복원

        호출 체인:
          GPT2Block.__init__() → [이 함수]
        """
        super().__init__()  # [한국어] nn.Module 기반 초기화
        n_embd: int = config.n_embd   # [한국어] 임베딩 차원 (GPT-2 small=768, medium=1024, large=1280)
        n_head: int = config.n_head   # [한국어] 어텐션 헤드 수 (GPT-2 small=12)
        self.n_head = n_head          # [한국어] 헤드 수 저장 (forward에서 reshape 사용)
        self.head_dim = n_embd // n_head
        # [한국어] 헤드당 차원 = n_embd / n_head. 예: 768/12=64
        self.scale = self.head_dim**-0.5
        # [한국어] 어텐션 스코어 스케일링: 1/√head_dim. 내적값 폭발 방지.

        self.qkv_proj = QKVParallelLinear(n_embd, self.head_dim, n_head, bias=True)
        # [한국어] Q/K/V 병합 ColumnParallelLinear.
        # MHA이므로 num_kv_heads = n_head.
        # bias=True: GPT-2 원본은 QKV에 bias 사용.
        # HF c_attn.weight(Conv1D)는 load_weights()에서 전치 후 q/k/v 샤드로 분리해 여기 로드.
        self.out_proj = RowParallelLinear(n_embd, n_embd, bias=True)
        # [한국어] 어텐션 출력 프로젝션. all-reduce로 n_embd 복원.
        # bias=True: GPT-2 원본은 out_proj에도 bias 사용.
        # HF c_proj.weight(Conv1D)는 load_weights()에서 전치 후 로드.
        self.attn = Attention(
            # [한국어] PagedAttention+FlashAttention 래퍼.
            # MHA: num_kv_heads = n_head. RoPE 없이 Q/K를 그대로 전달.
            n_head,
            self.head_dim,
            self.scale,
            n_head,
            use_buffered_page_attention=use_buffered_page_attention,
        )

    def forward(self, positions: torch.Tensor, hidden_states: torch.Tensor) -> torch.Tensor:
        """
        [한국어]
        GPT2Attention.forward - GPT-2 MHA 어텐션 순전파 (RoPE 없음, 플랫 2D 전용)

        @positions    : 위치 인덱스. shape=[total_tokens], dtype=int64.
                        GPT-2 Attention에서는 위치 정보가 입력 임베딩에 이미 더해져 있으므로
                        이 함수에서는 사용하지 않음. 시그니처 호환성을 위해 유지.
        @hidden_states: Pre-LN 후 정규화된 입력. shape=[total_tokens, n_embd].
                        GPT2Block에서 ln_1 적용 후 전달됨.
        @return       : 어텐션 출력. shape=[total_tokens, n_embd].

        OPT Attention과의 차이:
          - OPT는 3D(배치) 경로 포함, GPT-2는 플랫 2D만 처리
          - 로직은 동일: QKV 프로젝션 → 헤드 재형성 → 어텐션 → 평탄화 → out_proj

        Prefill vs Decode:
          하위 self.attn이 context.is_prefill 읽어 FlashAttention 커널 선택.

        호출 체인:
          GPT2Block.forward() → [이 함수]
          → self.qkv_proj → self.attn → self.out_proj
        """
        total_tokens = hidden_states.shape[0]  # [한국어] 이번 배치 총 토큰 수
        qkv = self.qkv_proj(hidden_states)
        # [한국어] QKV 병합 프로젝션: [total_tokens, n_embd] → [total_tokens, n_embd * 3]
        # ColumnParallelLinear: 각 rank는 (n_embd * 3) // tp_size 크기 출력
        q, k, v = qkv.chunk(3, dim=-1)
        # [한국어] MHA이므로 Q/K/V 크기 동일 → chunk(3)으로 균등 분할
        # 각각: [total_tokens, n_embd] (또는 TP 분할 시 n_embd // tp_size)
        q = q.view(total_tokens, self.n_head, self.head_dim)
        # [한국어] [total_tokens, n_embd] → [total_tokens, n_head, head_dim]
        # Attention 백엔드가 기대하는 3D 형식: (tokens, heads, dim)
        k = k.view(total_tokens, self.n_head, self.head_dim)
        # [한국어] K 재형성
        v = v.view(total_tokens, self.n_head, self.head_dim)
        # [한국어] V 재형성
        o = self.attn(q, k, v)
        # [한국어] FlashAttention 호출: context.is_prefill에 따라 커널 선택.
        # KV 캐시에 K/V 저장 후 어텐션 계산.
        # 출력: [total_tokens, n_head, head_dim]
        o = o.reshape(total_tokens, self.n_head * self.head_dim)
        # [한국어] [total_tokens, heads, head_dim] → [total_tokens, n_embd] 평탄화
        # n_embd = n_head * head_dim
        return self.out_proj(o)
        # [한국어] out_proj: [total_tokens, n_embd] → [total_tokens, n_embd] (all-reduce 포함)


class GPT2MLP(nn.Module):
    """GPT2 feed-forward network with GeLU activation.

    [한국어]
    GPT2MLP - GPT-2 FFN 블록 (fc1 → GeLU → fc2)

    OPT의 ReLU, Qwen의 SwiGLU와 달리 GPT-2는 GeLU(Gaussian Error Linear Unit)를 사용한다.
    gate 경로 없이 단순한 fc1(ColumnParallel) → GeLU → fc2(RowParallel) 구조.

    필드:
    """

    def __init__(self, config) -> None:
        """
        [한국어]
        GPT2MLP.__init__ - FFN 블록 초기화

        @config: HuggingFace GPT2Config.
                 n_embd: 임베딩 차원, n_inner: FFN 중간 차원(없으면 4*n_embd)

        TP 설계:
          - fc1: ColumnParallelLinear — n_inner 축을 TP rank 수로 분할
          - fc2: RowParallelLinear   — all-reduce로 n_embd 복원

        호출 체인:
          GPT2Block.__init__() → [이 함수]
        """
        super().__init__()  # [한국어] nn.Module 기반 초기화
        n_embd: int = config.n_embd  # [한국어] 입출력 차원
        n_inner: int = config.n_inner if config.n_inner is not None else 4 * n_embd
        # [한국어] FFN 중간 차원.
        # config.n_inner가 명시되어 있으면 그 값 사용, 없으면 GPT-2 기본 = 4 * n_embd.
        # 예: GPT-2 small n_embd=768 → n_inner=3072
        self.fc1 = ColumnParallelLinear(n_embd, n_inner, bias=True)
        # [한국어] FFN 첫 번째 레이어: n_embd → n_inner.
        # ColumnParallelLinear: n_inner 축 TP 분할.
        # bias=True: GPT-2 원본 FFN에 bias 사용.
        # HF mlp.c_fc.weight(Conv1D, shape=(n_embd, n_inner))를 전치 후 로드.
        self.fc2 = RowParallelLinear(n_inner, n_embd, bias=True)
        # [한국어] FFN 두 번째 레이어: n_inner → n_embd.
        # RowParallelLinear: all-reduce로 n_embd 복원.
        # bias=True: GPT-2 원본 FFN out에 bias 사용.
        self.act = nn.GELU()
        # [한국어] GeLU 활성화 함수: 0.5 * x * (1 + tanh(√(2/π) * (x + 0.044715*x³))).
        # Qwen의 SiluAndMul, OPT의 ReLU와 달리 가우시안 분포 기반 부드러운 비선형성.

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        [한국어]
        GPT2MLP.forward - FFN 순전파 (fc1 → GeLU → fc2)

        @x     : Pre-LN 후 정규화된 입력. shape=[total_tokens, n_embd].
        @return: FFN 출력. shape=[total_tokens, n_embd].

        연산 단계:
          1. fc1(x): n_embd → n_inner (ColumnParallel, TP 분할)
          2. act(x): GeLU 활성화
          3. fc2(x): n_inner → n_embd (RowParallel, all-reduce)

        호출 체인:
          GPT2Block.forward() → [이 함수]
        """
        return self.fc2(self.act(self.fc1(x)))
        # [한국어] fc1 → GeLU → fc2 단계를 함수 합성으로 표현.
        # fc1: [total_tokens, n_embd] → [total_tokens, n_inner]
        # act: GeLU 적용 → 동일 shape
        # fc2: [total_tokens, n_inner] → [total_tokens, n_embd] (all-reduce 포함)


class GPT2Block(nn.Module):
    """GPT2 decoder block: Pre-LayerNorm → Attention → Pre-LayerNorm → MLP.

    [한국어]
    GPT2Block - GPT-2 디코더 블록 (Pre-LN × 2)

    Pre-LayerNorm 방식으로 어텐션과 MLP 각각 이전에 LayerNorm을 적용한다.
    잔차 연결은 이 함수 내부에서 처리하고 (hidden_states, None)을 반환한다.
    OPT와 동일하게 외부 residual 관리 없음.

    Qwen과의 차이:
      - LayerNorm 대신 RMSNorm 사용하지 않음 (nn.LayerNorm 사용)
      - fused-add+norm 없음 — 잔차를 내부에서 명시적으로 더함
      - 배치 3D 입력 미지원 — 플랫 2D만 처리

    필드:
    """

    def __init__(self, config, use_buffered_page_attention: bool = False) -> None:
        """
        [한국어]
        GPT2Block.__init__ - Pre-LN 디코더 블록 구성요소 초기화

        @config                     : HuggingFace GPT2Config.
                                      n_embd: 차원, layer_norm_epsilon: LN 엡실론
        @use_buffered_page_attention: BufferedPageAttention 백엔드 사용 여부

        구성요소:
          - ln_1: 어텐션 전 LayerNorm (Pre-LN 첫 번째)
          - self_attn: GPT2Attention (MHA)
          - ln_2: MLP 전 LayerNorm (Pre-LN 두 번째)
          - mlp: GPT2MLP (fc1-GeLU-fc2)

        호출 체인:
          GPT2Model.__init__() → [이 함수] (n_layer번)
        """
        super().__init__()  # [한국어] nn.Module 기반 초기화
        n_embd: int = config.n_embd  # [한국어] 임베딩 차원
        eps: float = getattr(config, "layer_norm_epsilon", 1e-5)
        # [한국어] LayerNorm 엡실론. config에 명시되지 않으면 기본값 1e-5.
        # 수치 안정성을 위해 분산에 더하는 소수값.
        self.ln_1 = nn.LayerNorm(n_embd, eps=eps)
        # [한국어] 어텐션 입력 LayerNorm (Pre-LN 첫 번째).
        # 어텐션 전에 hidden_states를 정규화해 기울기 소실/폭발 방지.
        self.self_attn = GPT2Attention(config, use_buffered_page_attention)
        # [한국어] MHA 어텐션 서브레이어
        self.ln_2 = nn.LayerNorm(n_embd, eps=eps)
        # [한국어] MLP 입력 LayerNorm (Pre-LN 두 번째).
        self.mlp = GPT2MLP(config)
        # [한국어] fc1-GeLU-fc2 FFN 서브레이어

    def forward(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        residual: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, None]:
        """
        [한국어]
        GPT2Block.forward - Pre-LN 디코더 블록 순전파

        @positions    : 위치 인덱스. shape=[total_tokens], dtype=int64.
                        GPT2Attention에 전달되지만 위치 임베딩이 이미 포함되어 있으므로 미사용.
                        시그니처 호환용.
        @hidden_states: 이전 블록 출력 또는 임베딩. shape=[total_tokens, n_embd].
        @residual     : 시그니처 호환용, 내부에서 사용 안 함. 항상 None으로 전달됨.
        @return       : (hidden_states, None) 쌍.
                        hidden_states: 이 블록의 최종 출력 (다음 블록 입력).
                        None: OPT/GPT2는 외부 residual 관리 없음.

        Pre-LN 흐름:
          [어텐션 블록]
            hidden_states = hidden_states + self_attn(ln_1(hidden_states))
          [MLP 블록]
            hidden_states = hidden_states + mlp(ln_2(hidden_states))

        실행 컨텍스트: Rank 0 및 worker 프로세스 동일 실행.

        호출 체인:
          GPT2Model.forward() → [이 함수] (layers 루프)
          → ln_1 → self_attn → 잔차(+) → ln_2 → mlp → 잔차(+)
        """
        hidden_states = hidden_states + self.self_attn(positions, self.ln_1(hidden_states))
        # [한국어] 어텐션 블록 Pre-LN:
        # 1. self.ln_1(hidden_states): hidden_states를 LayerNorm 정규화
        # 2. self.self_attn(...): 정규화된 입력으로 MHA 계산
        # 3. hidden_states + ...: 잔차 연결 — 원본 hidden_states에 어텐션 출력 더함
        hidden_states = hidden_states + self.mlp(self.ln_2(hidden_states))
        # [한국어] MLP 블록 Pre-LN:
        # 1. self.ln_2(hidden_states): 어텐션 잔차 결과를 LayerNorm 정규화
        # 2. self.mlp(...): 정규화된 입력으로 FFN 계산
        # 3. hidden_states + ...: 잔차 연결 — 어텐션 잔차 결과에 MLP 출력 더함
        return hidden_states, None
        # [한국어] (블록 출력, None) 반환.
        # GPT2Model.forward() 루프에서 _, 로 None을 버림.


class GPT2Model(nn.Module):
    """GPT2 backbone: embeddings + stacked blocks + final LayerNorm.

    [한국어]
    GPT2Model - GPT-2 백본: 임베딩 + 블록 스택 + 최종 LayerNorm

    token 임베딩과 position 임베딩을 합산해 입력을 구성하고,
    n_layer개의 GPT2Block을 순차적으로 통과시킨 뒤 최종 LayerNorm을 적용한다.

    GPT-2의 Learned Positional Embedding:
      - nn.Embedding(n_positions, n_embd) — 오프셋 없음 (OPT의 offset=2와 다름)
      - 위치 인덱스 0~n_positions-1를 직접 조회
      - 최대 위치: config.n_positions (기본 1024)

    필드:
    """

    def __init__(self, config) -> None:
        """
        [한국어]
        GPT2Model.__init__ - GPT-2 백본 초기화

        @config: HuggingFace GPT2Config.
                 vocab_size, n_embd, n_positions, n_layer, layer_norm_epsilon

        구성요소:
          - embed_tokens    : VocabParallelEmbedding (TP vocab 분할)
          - embed_positions : nn.Embedding (학습형 위치 임베딩, 오프셋 없음)
          - layers          : nn.ModuleList([GPT2Block × n_layer])
          - ln_f            : 최종 LayerNorm

        호출 체인:
          GPT2ForCausalLM.__init__() → [이 함수]
        """
        super().__init__()  # [한국어] nn.Module 기반 초기화
        n_embd: int = config.n_embd  # [한국어] 임베딩 차원
        eps: float = getattr(config, "layer_norm_epsilon", 1e-5)
        # [한국어] LayerNorm 엡실론 — config에 없으면 기본 1e-5
        use_buf = getattr(config, "use_buffered_page_attention", False)
        # [한국어] BufferedPageAttention 백엔드 사용 여부 — ModelManager가 hf_config에 주입

        self.embed_tokens = VocabParallelEmbedding(config.vocab_size, n_embd)
        # [한국어] 어휘 토큰 임베딩. input_ids → n_embd 벡터.
        # TP 시 vocab 축 분할 후 all-reduce.
        # LM head와 가중치 공유 (GPT2ForCausalLM에서 lm_head.weight = embed_tokens.weight).
        self.embed_positions = nn.Embedding(config.n_positions, n_embd)
        # [한국어] 학습형 절대 위치 임베딩.
        # 오프셋 없이 positions를 직접 인덱스로 사용 (OPT의 +2 오프셋과 다름).
        # shape: [n_positions, n_embd] — 위치 0~n_positions-1에 대한 임베딩 저장.
        # HF transformer.wpe.weight로 로드됨.
        self.layers = nn.ModuleList(
            # [한국어] GPT-2 블록 스택: n_layer개의 GPT2Block.
            # nn.ModuleList로 파라미터 자동 등록.
            [GPT2Block(config, use_buf) for _ in range(config.n_layer)]
        )
        self.ln_f = nn.LayerNorm(n_embd, eps=eps)
        # [한국어] 최종 LayerNorm. 모든 블록 통과 후 hidden_states 정규화.
        # GPT-2 Pre-LN 아키텍처의 마지막 정규화 단계.
        # HF transformer.ln_f.weight/bias로 로드됨.

    def forward(self, input_ids: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
        """
        [한국어]
        GPT2Model.forward - 토큰 ID + 위치 → 숨겨진 상태

        @input_ids : 입력 토큰 ID. shape=[total_tokens], dtype=int64.
        @positions : 절대 위치 인덱스. shape=[total_tokens], dtype=int64.
                     embed_positions 조회에 직접 사용 (오프셋 없음).
        @return    : 최종 LayerNorm 후 숨겨진 상태. shape=[total_tokens, n_embd].

        실행 컨텍스트: Rank 0 및 worker 프로세스 동일 실행.

        호출 체인:
          GPT2ForCausalLM.forward() → [이 함수]
          → embed_tokens + embed_positions → [GPT2Block × n_layer] → ln_f
        """
        hidden_states = self.embed_tokens(input_ids) + self.embed_positions(positions)
        # [한국어] 토큰 임베딩 + 위치 임베딩 합산:
        # embed_tokens(input_ids): [total_tokens] → [total_tokens, n_embd]
        # embed_positions(positions): [total_tokens] → [total_tokens, n_embd]
        # 합산 결과: [total_tokens, n_embd] — 토큰+위치 정보를 포함한 초기 hidden_states
        for layer in self.layers:
            # [한국어] n_layer번 GPT2Block 순차 실행
            hidden_states, _ = layer(positions, hidden_states, None)
            # [한국어] (hidden_states, None) 반환 → None(residual) 버림
        return self.ln_f(hidden_states)
        # [한국어] 최종 LayerNorm 적용: [total_tokens, n_embd] → 정규화된 hidden_states


class GPT2ForCausalLM(nn.Module):
    """GPT2 causal language model for mini-vLLM.

    [한국어]
    GPT2ForCausalLM - GPT-2 인과 언어 모델 최상위 클래스

    InferenceExecutor가 직접 호출하는 GPT-2 모델 진입점.
    Qwen/OPT와 동일한 인터페이스(forward, set_kv_cache, compute_logits, load_weights)를
    구현해 InferenceExecutor가 모델 종류에 무관하게 처리할 수 있다.

    특징:
      - pack_modules_mapping이 비어 있음({}): GPT-2는 load_weights() 내부에서 직접 이름 매핑
      - 임베딩 가중치 공유(tie): lm_head.weight = embed_tokens.weight (HF lm_head.weight 건너뜀)
      - Conv1D 전치: load_weights()에서 HF c_attn/c_proj/c_fc/c_proj가 (in, out) 형식이므로 .T 필요
    """
    packed_modules_mapping: dict = {}
    # [한국어] GPT-2 load_weights()는 packed_modules_mapping 없이 자체 c_attn 분리 로직 사용.
    # 설정자: 클래스 정의 시 빈 딕셔너리로 하드코딩.
    # 읽는 자: loader.py의 load_model()이 참조할 수 있으나 실제로는 load_weights()가 직접 처리.
    # 값 범위: 빈 딕셔너리 {} — GPT-2 전용 이름 변환은 load_weights() 내부에 구현.

    def __init__(self, config) -> None:
        """
        [한국어]
        GPT2ForCausalLM.__init__ - GPT-2 모델 + LM Head + 임베딩 가중치 공유 초기화

        @config: HuggingFace GPT2Config.
                 vocab_size, n_embd 등.

        GPT-2는 LM Head 가중치를 입력 임베딩과 항상 공유한다(tie).
        lm_head.weight = embed_tokens.weight 설정으로 파라미터 수 절약.

        호출 체인:
          registry.create_model(hf_config) → [이 함수]
        """
        super().__init__()  # [한국어] nn.Module 기반 초기화
        self.config = config  # [한국어] config 보존
        self.model = GPT2Model(config)  # [한국어] GPT-2 백본 인스턴스화
        self.lm_head = ParallelLMHead(config.vocab_size, config.n_embd, bias=False)
        # [한국어] LM Head: n_embd → vocab_size 선형 변환.
        # bias=False: GPT-2 LM head는 bias 없음.
        # TP 시 vocab 축 분할 + all-gather.
        # GPT2 ties lm_head weights to input token embeddings
        self.lm_head.weight = self.model.embed_tokens.weight
        # [한국어] 임베딩-LM Head 가중치 공유 (항상 적용, config 조건 없음).
        # embed_tokens.weight와 lm_head.weight가 동일 텐서 참조.
        # load_weights()에서 "lm_head.weight" HF 파라미터를 건너뛰는 이유.

    def forward(self, input_ids: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
        """
        [한국어]
        GPT2ForCausalLM.forward - 토큰 ID → 숨겨진 상태 (logits는 compute_logits()에서 분리)

        @input_ids : 입력 토큰 ID. shape=[total_tokens], dtype=int64.
        @positions : 위치 인덱스. shape=[total_tokens], dtype=int64.
        @return    : 숨겨진 상태. shape=[total_tokens, n_embd].

        호출 체인:
          InferenceExecutor → [이 함수] → self.model.forward()
        """
        return self.model(input_ids, positions)  # [한국어] GPT2Model에 완전 위임 → hidden_states

    def compute_logits(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """
        [한국어]
        compute_logits - 숨겨진 상태에서 어휘 로짓 계산

        @hidden_states: forward() 출력 또는 Decode 마지막 토큰 선택 결과.
                        shape=[total_tokens, n_embd] 또는 [num_sampled, n_embd].
        @return       : 어휘 로짓. shape=[..., vocab_size].

        LM Head는 embed_tokens와 가중치를 공유하므로 임베딩의 역변환에 해당.

        호출 체인:
          InferenceExecutor → [이 함수] → self.lm_head
        """
        return self.lm_head(hidden_states)  # [한국어] LM Head: n_embd → vocab_size

    def set_kv_cache(self, kv_cache: list[tuple[torch.Tensor, torch.Tensor]]) -> None:
        """
        [한국어]
        set_kv_cache - 모든 GPT2Block의 Attention에 KV 캐시 텐서 주입

        @kv_cache: [(k_cache, v_cache), ...] 리스트. 블록 인덱스 순서.
                   k_cache/v_cache: shape=[num_blocks, block_size, num_heads, head_dim]
                   사전 할당된 GPU 메모리 — 추론 중 K/V를 in-place 저장.

        호출 체인:
          InferenceExecutor._init_kv_cache() → [이 함수]
        """
        for idx, layer in enumerate(self.model.layers):
            # [한국어] 각 GPT2Block 순회
            if idx < len(kv_cache):
                # [한국어] kv_cache 범위 초과 방지
                layer.self_attn.attn.k_cache = kv_cache[idx][0]
                # [한국어] 이 블록의 GPT2Attention.attn(Attention)에 K 캐시 텐서 주입
                layer.self_attn.attn.v_cache = kv_cache[idx][1]
                # [한국어] V 캐시 텐서 주입

    def load_weights(self, weights: dict[str, Any]) -> None:
        """Load HuggingFace GPT2 weights.

        Key transformations applied:
        - Conv1D weights are transposed: (in, out) → (out, in) for nn.Linear
        - c_attn (fused QKV) is split into q / k / v shards
        - HF name prefix ``transformer.*`` is remapped to ``model.*``

        [한국어]
        load_weights - HuggingFace GPT-2 체크포인트 가중치를 mini-vLLM 내부 파라미터로 로드

        @weights: {HF 파라미터 이름: 텐서} 딕셔너리.
                  loader.py의 load_model()이 safetensors 파일에서 읽어 전달.

        HuggingFace GPT-2 저장 형식 특이점:
          1. Conv1D: HF의 Conv1D는 (in_features, out_features) 형식으로 가중치 저장.
             PyTorch nn.Linear는 (out, in) 형식이므로, .T (전치)가 필요.
             대상: c_attn.weight, c_proj.weight, c_fc.weight, c_proj.weight(mlp)
          2. c_attn: Q/K/V를 하나의 (n_embd, 3*n_embd) 행렬로 병합 저장.
             전치 후 (3*n_embd, n_embd) → q[:n_embd], k[n_embd:2*n], v[2*n:] 로 분리.
             각 샤드를 qkv_proj.weight_loader(param, shard_weight, shard_id) 로 로드.
          3. 이름 재매핑:
             transformer.h.{i}.* → model.layers.{i}.* (정규식 _LAYER_RE 사용)
             transformer.wte → model.embed_tokens
             transformer.wpe → model.embed_positions
             transformer.ln_f → model.ln_f

        rotary_emb.inv_freq: GPT-2에는 RoPE 없으므로 실제로 등장 안 하지만 방어적으로 건너뜀.
        lm_head.weight: 임베딩과 공유이므로 건너뜀 (이미 embed_tokens.weight 참조).

        TP 샤드 분할:
          weight_loader가 있는 파라미터: weight_loader(param, weight, shard_id) 호출
          → TP rank에 맞는 슬라이스 추출 및 param.data 갱신.

        실행 컨텍스트:
          ModelManager._load_model() 내에서 CPU에서 실행.

        호출 체인:
          ModelManager._load_model() → load_model() (loader.py) → [이 함수]
        """
        params = dict(self.named_parameters())
        # [한국어] 모든 내부 파라미터를 {이름: 텐서} 딕셔너리로 변환 — O(1) 조회
        n_embd = self.config.n_embd  # [한국어] 임베딩 차원 — c_attn Q/K/V 분리 경계 계산에 사용

        for name, w in weights.items():
            # [한국어] HuggingFace 체크포인트 파라미터를 순회
            if "rotary_emb.inv_freq" in name:
                # [한국어] RoPE 역주파수 건너뜀 (GPT-2에는 없으나 방어적 처리)
                continue
            # lm_head is tied to embed_tokens — skip to avoid double-copy
            if name == "lm_head.weight":
                # [한국어] LM Head 가중치는 embed_tokens와 공유이므로 별도 로드 불필요
                continue

            m = _LAYER_RE.match(name)
            # [한국어] _LAYER_RE로 "transformer.h.{idx}.{rest}" 패턴 매칭 시도
            if m:
                # [한국어] 레이어별 파라미터 이름 재매핑
                idx = m.group(1)   # [한국어] 레이어 인덱스 문자열 (예: "0", "11")
                rest = m.group(2)  # [한국어] 레이어 내 경로 (예: "attn.c_attn.weight")
                pre = f"model.layers.{idx}."  # [한국어] 내부 이름 접두사 (예: "model.layers.0.")

                if rest in ("ln_1.weight", "ln_1.bias", "ln_2.weight", "ln_2.bias"):
                    # [한국어] LayerNorm 파라미터: 이름만 재매핑 (transpose 불필요)
                    dst = pre + rest

                elif rest == "attn.c_attn.weight":
                    # Conv1D: (n_embd, 3*n_embd) → transpose → (3*n_embd, n_embd)
                    # [한국어] c_attn 가중치 전치 후 Q/K/V 샤드로 분리:
                    # 원본: (n_embd, 3*n_embd) Conv1D 형식
                    # 전치 후: (3*n_embd, n_embd) = nn.Linear 형식
                    # Q 샤드: w_t[:n_embd, :]
                    # K 샤드: w_t[n_embd:2*n_embd, :]
                    # V 샤드: w_t[2*n_embd:, :]
                    w_t = w.T  # [한국어] Conv1D(in, out) → nn.Linear(out, in) 전치
                    for shard, sw in [
                        ("q", w_t[:n_embd, :]),                # [한국어] Q 행 범위
                        ("k", w_t[n_embd : 2 * n_embd, :]),   # [한국어] K 행 범위
                        ("v", w_t[2 * n_embd :, :]),           # [한국어] V 행 범위
                    ]:
                        p_name = pre + "self_attn.qkv_proj.weight"
                        # [한국어] 내부 파라미터 이름: self_attn.qkv_proj.weight
                        if p_name in params:
                            p = params[p_name]
                            if hasattr(p, "weight_loader"):
                                # [한국어] QKVParallelLinear의 weight_loader 호출:
                                # shard_id("q"/"k"/"v")로 이 rank에 해당하는 슬라이스 저장
                                p.weight_loader(p, sw, shard)
                            else:
                                p.data.copy_(sw)
                                # [한국어] weight_loader 없으면 직접 복사 (단일 GPU)
                    continue  # [한국어] c_attn.weight 처리 완료 — dst 경로 진행 없이 다음 파라미터로

                elif rest == "attn.c_attn.bias":
                    # bias: (3*n_embd,) — split q / k / v
                    # [한국어] c_attn bias도 Q/K/V 샤드로 분리:
                    # 원본: (3*n_embd,) 벡터 → q/k/v 각각 n_embd 크기
                    for shard, sb in [
                        ("q", w[:n_embd]),               # [한국어] Q bias 범위
                        ("k", w[n_embd : 2 * n_embd]),   # [한국어] K bias 범위
                        ("v", w[2 * n_embd :]),           # [한국어] V bias 범위
                    ]:
                        p_name = pre + "self_attn.qkv_proj.bias"
                        if p_name in params:
                            p = params[p_name]
                            if hasattr(p, "weight_loader"):
                                p.weight_loader(p, sb, shard)
                                # [한국어] bias shard 로드: weight_loader가 rank별 슬라이스 처리
                            else:
                                p.data.copy_(sb)
                    continue  # [한국어] c_attn.bias 처리 완료

                elif rest == "attn.c_proj.weight":
                    w = w.T  # (n_embd, n_embd)
                    # [한국어] out_proj 가중치 전치: Conv1D(n_embd, n_embd) → Linear(n_embd, n_embd)
                    dst = pre + "self_attn.out_proj.weight"
                    # [한국어] 내부 이름: self_attn.out_proj.weight

                elif rest == "attn.c_proj.bias":
                    dst = pre + "self_attn.out_proj.bias"
                    # [한국어] out_proj bias: 전치 불필요 (1D 벡터)

                elif rest == "mlp.c_fc.weight":
                    w = w.T  # (n_inner, n_embd)
                    # [한국어] fc1 가중치 전치: Conv1D(n_embd, n_inner) → Linear(n_inner, n_embd)
                    dst = pre + "mlp.fc1.weight"

                elif rest == "mlp.c_fc.bias":
                    dst = pre + "mlp.fc1.bias"
                    # [한국어] fc1 bias: 전치 불필요

                elif rest == "mlp.c_proj.weight":
                    w = w.T  # (n_embd, n_inner)
                    # [한국어] fc2 가중치 전치: Conv1D(n_inner, n_embd) → Linear(n_embd, n_inner)
                    dst = pre + "mlp.fc2.weight"

                elif rest == "mlp.c_proj.bias":
                    dst = pre + "mlp.fc2.bias"
                    # [한국어] fc2 bias: 전치 불필요

                else:
                    continue  # [한국어] 알 수 없는 레이어 내 파라미터 건너뜀

            elif name == "transformer.wte.weight":
                dst = "model.embed_tokens.weight"
                # [한국어] 어휘 임베딩: transformer.wte → model.embed_tokens
            elif name == "transformer.wpe.weight":
                dst = "model.embed_positions.weight"
                # [한국어] 위치 임베딩: transformer.wpe → model.embed_positions
            elif name in ("transformer.ln_f.weight", "transformer.ln_f.bias"):
                dst = name.replace("transformer.", "model.")
                # [한국어] 최종 LayerNorm: transformer.ln_f → model.ln_f
            else:
                continue  # [한국어] 알 수 없는 최상위 파라미터 건너뜀

            if dst not in params:
                # [한국어] 내부 파라미터 딕셔너리에 대상 이름이 없으면 건너뜀 (오류 방지)
                continue
            p = params[dst]  # [한국어] 대상 내부 파라미터 텐서 참조
            if hasattr(p, "weight_loader"):
                # [한국어] TP 파라미터: weight_loader 호출로 rank별 슬라이스 저장
                p.weight_loader(p, w, None)
                # [한국어] shard_id=None: 단일 파라미터 (Q/K/V 분리 없음)
            else:
                p.data.copy_(w)
                # [한국어] 일반 파라미터: 직접 복사 (LayerNorm, bias 등)
