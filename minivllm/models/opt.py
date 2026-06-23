"""
[한국어 설명] Meta OPT 모델 구현 (opt.py)

=== 파일의 역할 ===
이 파일은 Meta의 OPT(Open Pre-trained Transformer) 모델을 mini-vLLM 빌딩 블록으로 구현한다.
OPT는 GPT-3 스타일의 decoder-only Transformer로, Qwen 계열과 달리 RMSNorm 대신 LayerNorm,
SwiGLU 대신 ReLU, RoPE 대신 Learned Positional Embedding을 사용한다.
mini-vLLM의 표준 forward 시그니처(input_ids, positions)와 set_kv_cache()/compute_logits() 인터페이스를
따르므로 InferenceExecutor가 다른 모델과 동일하게 처리할 수 있다.

=== 전체 아키텍처에서의 위치 ===
아키텍처 계층: InferenceExecutor → OPTForCausalLM.forward(input_ids, positions)
              → OPTModel → OPTDecoder → [OPTDecoderLayer × num_hidden_layers]
                          → OPTAttention + FFN(fc1-ReLU-fc2)

호출 체인:
  InferenceExecutor → OPTForCausalLM.forward()
                    → OPTModel.forward()
                        → OPTDecoder.forward()
                            → embed_tokens (VocabParallelEmbedding)
                            → embed_positions (OPTLearnedPositionalEmbedding)
                            → (project_in 선택적)
                            → [OPTDecoderLayer × N]: LayerNorm + OPTAttention + LayerNorm + fc1-ReLU-fc2
                            → (final_layer_norm 선택적)
                            → (project_out 선택적)
                    → compute_logits() → ParallelLMHead

실행 컨텍스트: Rank 0 및 worker 프로세스에서 동일하게 실행.
TP 통신은 QKVParallelLinear, ColumnParallelLinear, RowParallelLinear에서 발생.

=== 타 모듈과의 연결 ===
의존(import):
  - transformers.OPTConfig  : HuggingFace OPT 설정 객체 (vocab_size, hidden_size, num_attention_heads 등)
  - minivllm.models.layers  : Attention, ColumnParallelLinear, ParallelLMHead,
                              QKVParallelLinear, RowParallelLinear, VocabParallelEmbedding

피의존(이 파일을 사용하는 곳):
  - minivllm/models/registry.py → SUPPORTED_MODELS["OPTForCausalLM"] = OPTForCausalLM
  - minivllm/models/__init__.py  → 패키지 공개 API로 재수출

데이터 흐름:
  input_ids [total_tokens] + positions [total_tokens]
  → token_embed + pos_embed → (project_in) → decoder layers → (final_norm) → (project_out)
  → hidden_states [total_tokens, hidden_size]
  → compute_logits() → logits [total_tokens, vocab_size]

KV 캐시: set_kv_cache()로 각 레이어 OPTAttention.attn(Attention)에 k_cache/v_cache 주입.
어텐션 컨텍스트(is_prefill, slot_mapping 등)는 utils/context.py contextvars로 전달.

=== 주요 함수/구조체 요약 ===
  OPTLearnedPositionalEmbedding.forward() : offset=2를 더한 위치로 임베딩 조회 (OPT 고유 설계)
  OPTAttention.forward()                  : MHA(num_kv_heads=num_heads) — GQA 없음, RoPE 없음
  OPTDecoderLayer.forward()               : Pre-LN 또는 Post-LN 분기 (do_layer_norm_before 플래그)
  OPTDecoder.forward()                    : word_embed + pos_embed + layers + norm + project_out
  OPTForCausalLM.set_kv_cache()           : 모든 레이어 Attention에 KV 캐시 텐서 주입
  OPTForCausalLM.compute_logits()         : hidden_states → vocab logits
"""

"""OPT model implementation compatible with mini-vLLM.

This module implements the OPT architecture using the mini-vLLM building blocks.
"""

import torch  # [한국어] PyTorch 텐서/모듈 기반
from torch import nn  # [한국어] nn.Module, nn.LayerNorm, nn.ReLU, nn.Embedding, nn.Linear 사용
from transformers import OPTConfig  # [한국어] HuggingFace OPT 설정 클래스 — vocab_size, hidden_size 등 포함

from minivllm.models.layers import (
    Attention,               # [한국어] PagedAttention+FlashAttention 래퍼 — KV 캐시 저장 + 어텐션 계산
    ColumnParallelLinear,    # [한국어] fc1(FFN 입력 프로젝션)에 사용 — 출력 차원을 TP rank 수로 분할
    ParallelLMHead,          # [한국어] 최종 어휘 로짓 계산 — TP 시 vocab 축 분할 + all-gather
    QKVParallelLinear,       # [한국어] OPT Attention의 QKV 병합 프로젝션 (MHA이므로 num_kv_heads=num_heads)
    RowParallelLinear,       # [한국어] fc2(FFN 출력 프로젝션), out_proj에 사용 — all-reduce로 합산
    VocabParallelEmbedding,  # [한국어] 어휘 토큰 임베딩 — TP 시 vocab 축 분할
)
from minivllm.utils.logger_utils import get_logger  # [한국어] 모듈별 로거 생성 유틸

logger = get_logger(__name__)  # [한국어] 이 모듈 전용 로거 (minivllm.models.opt)

__all__ = [
    "OPTAttention",       # [한국어] OPT 어텐션 레이어 공개 API
    "OPTDecoderLayer",    # [한국어] OPT 디코더 레이어 공개 API
    "OPTModel",           # [한국어] OPT 모델 래퍼 공개 API
    "OPTForCausalLM",     # [한국어] OPT 인과 언어 모델 공개 API (InferenceExecutor의 진입점)
]


class OPTLearnedPositionalEmbedding(nn.Embedding):
    """Learned positional embeddings for OPT.

    [한국어]
    OPTLearnedPositionalEmbedding - OPT 전용 학습형 위치 임베딩

    OPT는 RoPE 대신 학습된 절대 위치 임베딩(Learned Positional Embedding)을 사용한다.
    위치 인덱스에 고정 offset(=2)을 더해 임베딩 테이블을 조회한다.

    왜 offset=2인가:
      OPT 원본 구현(Meta)에서 임베딩 테이블의 처음 두 항목을 특수 목적으로 예약했다.
      실제 위치(0, 1, 2, ...)는 임베딩 테이블의 (2, 3, 4, ...)번 행에 저장된다.
      따라서 embedding_dim 테이블 크기는 max_position_embeddings + 2.

    nn.Embedding 상속: nn.Embedding.forward(positions + offset)를 호출하는 얇은 래퍼.
    """

    def __init__(self, num_embeddings: int, embedding_dim: int):
        """
        [한국어]
        OPTLearnedPositionalEmbedding.__init__ - OPT 위치 임베딩 테이블 초기화

        @num_embeddings: 최대 위치 수 = max_position_embeddings. 실제 테이블 크기는 +2.
        @embedding_dim : 임베딩 차원 = hidden_size.

        테이블 크기: num_embeddings + offset = max_position_embeddings + 2로 초기화.
        초과 분(offset)은 OPT 원본 체크포인트와의 호환성을 위해 유지.

        호출 체인:
          OPTDecoder.__init__() → [이 함수]
        """
        # OPT uses offset of 2 for positional embeddings
        self.offset = 2  # [한국어] 위치 인덱스에 더할 고정 오프셋. OPT 원본 체크포인트와의 호환성 유지.
        super().__init__(num_embeddings + self.offset, embedding_dim)
        # [한국어] nn.Embedding 초기화: 테이블 크기 = max_position + 2, 차원 = hidden_size

    def forward(self, positions: torch.Tensor) -> torch.Tensor:
        """Forward pass.

        [한국어]
        OPTLearnedPositionalEmbedding.forward - 위치 인덱스에 offset 적용 후 임베딩 조회

        @positions: 각 토큰의 절대 위치 인덱스. shape=[total_tokens], dtype=int64.
                    값 범위: [0, max_position_embeddings-1].
        @return   : 위치 임베딩 벡터. shape=[total_tokens, embedding_dim].

        offset(=2)을 더한 인덱스로 임베딩 테이블 조회 → OPT 원본과 동일한 위치 인코딩.

        호출 체인:
          OPTDecoder.forward() → [이 함수] → nn.Embedding.forward(positions + 2)
        """
        return super().forward(positions + self.offset)
        # [한국어] positions에 offset=2를 더해 nn.Embedding.forward() 호출
        # 예: position=0 → 임베딩 테이블[2] 조회


class OPTAttention(nn.Module):
    """OPT Attention layer.

    [한국어]
    OPTAttention - OPT 모델의 Multi-Head Attention(MHA) 레이어

    Qwen 계열과의 차이점:
      - MHA (num_kv_heads == num_heads): GQA 없음 → 모든 헤드가 독립 K/V를 가짐
      - RoPE 없음: 위치 정보는 입력 임베딩(OPTLearnedPositionalEmbedding)에서 사전 합산
      - bias 지원: config.enable_bias에 따라 QKV/out_proj에 bias 추가 가능

    필드:
    """

    def __init__(
        self,
        embed_dim: int,
        num_heads: int,
        bias: bool = True,
        use_buffered_page_attention: bool = False,
    ) -> None:
        """
        [한국어]
        OPTAttention.__init__ - MHA 어텐션 블록 초기화

        @embed_dim                  : 모델 임베딩 차원 = hidden_size. QKV 입출력 크기.
        @num_heads                  : 어텐션 헤드 수. MHA이므로 num_kv_heads = num_heads.
        @bias                       : QKV 및 out_proj Linear에 bias 추가 여부. OPT 기본=True.
        @use_buffered_page_attention: BufferedPageAttention 백엔드 사용 여부.

        TP 설계:
          - qkv_proj: QKVParallelLinear(ColumnParallel) — 헤드를 rank 수로 분할
          - out_proj : RowParallelLinear — all-reduce로 합산 후 embed_dim 복원

        OPT는 MHA이므로 QKVParallelLinear의 num_kv_heads = num_heads.

        호출 체인:
          OPTDecoderLayer.__init__() → [이 함수]
        """
        super().__init__()  # [한국어] nn.Module 기반 초기화
        self.embed_dim = embed_dim    # [한국어] 임베딩 차원 저장 (forward에서 reshape에 사용)
        self.num_heads = num_heads    # [한국어] 어텐션 헤드 수 저장 (TP 분할 후 이 rank의 헤드 수)
        self.head_dim = embed_dim // num_heads
        # [한국어] 헤드당 차원 = embed_dim / num_heads.
        # 예: embed_dim=512, num_heads=8 → head_dim=64
        self.scaling = self.head_dim**-0.5
        # [한국어] 어텐션 스코어 스케일링 계수: 1/√head_dim.
        # 내적값이 head_dim에 비례해 커지는 것을 방지해 소프트맥스 기울기 소실 예방

        if self.head_dim * num_heads != self.embed_dim:
            # [한국어] embed_dim이 num_heads로 나누어지지 않으면 헤드당 차원을 균등하게 배분할 수 없음
            raise ValueError(
                f"embed_dim must be divisible by num_heads (got 'embed_dim': {self.embed_dim}"
                f" and 'num_heads': {num_heads})."
            )

        self.qkv_proj = QKVParallelLinear(
            # [한국어] Q/K/V 병합 프로젝션 (MHA: num_kv_heads = num_heads).
            # ColumnParallelLinear 기반 — 헤드 수를 TP rank 수로 분할.
            # bias: OPT는 기본적으로 QKV에 bias 사용.
            embed_dim,
            self.head_dim,
            num_heads,
            bias=bias,
        )
        self.out_proj = RowParallelLinear(
            # [한국어] 어텐션 출력 프로젝션 (Qwen의 o_proj에 해당).
            # 입력: embed_dim (all-reduce 전 각 rank 부분)
            # 출력: embed_dim (all-reduce 후 완전한 표현)
            embed_dim,
            embed_dim,
            bias=bias,  # [한국어] OPT는 out_proj에도 bias 사용 가능
        )
        self.attn = Attention(
            # [한국어] PagedAttention+FlashAttention 래퍼.
            # MHA이므로 num_kv_heads = num_heads로 전달.
            # OPT는 RoPE 없음 → rotary_emb 없이 Q/K를 그대로 전달.
            num_heads,
            self.head_dim,
            self.scaling,
            num_heads,  # OPT uses MHA (num_kv_heads = num_heads)
            use_buffered_page_attention=use_buffered_page_attention,
        )

    def forward(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
    ) -> torch.Tensor:
        """
        [한국어]
        OPTAttention.forward - MHA 어텐션 순전파 (RoPE 없음)

        @positions    : 토큰 위치 인덱스. shape=[total_tokens], dtype=int64.
                        OPT에서는 위치 임베딩이 입력에 이미 더해져 있으므로 이 함수에서는 사용하지 않음.
                        시그니처 호환성을 위해 유지.
        @hidden_states: 레이어 정규화된 입력. shape=[total_tokens, embed_dim] (플랫) 또는
                        [batch_size, seq_len, embed_dim] (배치).
        @return       : 어텐션 출력. hidden_states와 동일 shape.

        Qwen과의 차이:
          - Q/K에 RoPE를 적용하지 않음 (위치 정보가 임베딩에 이미 포함)
          - MHA이므로 GQA 분할 없이 qkv.chunk(3) 사용

        Prefill vs Decode:
          하위 self.attn이 context.is_prefill을 읽어 FlashAttention 커널 선택.
          이 함수 자체는 분기 없음.

        호출 체인:
          OPTDecoderLayer.forward() → [이 함수]
          → self.qkv_proj → (no RoPE) → self.attn → self.out_proj
        """
        qkv = self.qkv_proj(hidden_states)
        # [한국어] QKV 병합 프로젝션: [total_tokens, embed_dim] → [total_tokens, embed_dim * 3]
        # MHA이므로 Q/K/V가 동일 크기: 각각 embed_dim

        # Split qkv and reshape
        if hidden_states.dim() == 3:
            # [한국어] 3D 배치 입력 처리: shape = [batch_size, seq_len, embed_dim]
            batch_size, seq_len, _ = hidden_states.shape  # [한국어] 배치 크기, 시퀀스 길이 추출
            # q, k, v are same size
            q, k, v = qkv.chunk(3, dim=-1)
            # [한국어] MHA이므로 Q/K/V 크기가 동일 → chunk(3)으로 균등 분할
            # 각각 shape: [batch_size, seq_len, embed_dim]

            q = q.view(batch_size, seq_len, self.num_heads, self.head_dim)
            # [한국어] [batch, seq, embed] → [batch, seq, heads, head_dim] 재형성
            k = k.view(batch_size, seq_len, self.num_heads, self.head_dim)
            # [한국어] K도 동일하게 재형성
            v = v.view(batch_size, seq_len, self.num_heads, self.head_dim)
            # [한국어] V도 동일하게 재형성

            # Attention expects (batch, num_heads, seq, dim) ?
            # Wait, Attention backend expects (batch, num_heads, seq, dim)
            # Or flattened (total_tokens, num_heads, dim)
            # The backend handles reshape if 3D input is passed?
            # StandardAttentionBackend handles 3D input (tokens, heads, dim) -> (1, heads, tokens, dim)
            # But here we have (batch, seq, heads, dim).
            # We should pass (batch, heads, seq, dim) to Attention.

            # Let's flatten to (total_tokens, hidden_size) style for consistent processing
            # Or just pass (batch, heads, seq, dim) if supported.
            # Attention.forward calls self.backend.forward(q, k, v)

            # StandardAttentionBackend:
            # if query.dim() == 3: (tokens, heads, dim)
            # else: (batch, heads, seq, dim)

            # So we should reshape to (batch, heads, seq, dim)
            q = q.transpose(1, 2)
            # [한국어] [batch, seq, heads, dim] → [batch, heads, seq, dim] 전치
            # Attention 백엔드(4D 경로)가 기대하는 형식: (batch, heads, seq, dim)
            k = k.transpose(1, 2)
            # [한국어] K도 동일하게 전치
            v = v.transpose(1, 2)
            # [한국어] V도 동일하게 전치

            # No RoPE in OPT
            # [한국어] OPT는 RoPE 미사용 — 위치 정보가 OPTLearnedPositionalEmbedding에서 이미 더해짐

            o = self.attn(q, k, v)
            # [한국어] FlashAttention 호출: context.is_prefill에 따라 커널 선택.
            # 출력: [batch, heads, seq, head_dim]

            # o is (batch, heads, seq, dim)
            o = o.transpose(1, 2).contiguous()
            # [한국어] [batch, heads, seq, dim] → [batch, seq, heads, dim] 역전치
            # contiguous(): 이어지는 view()가 연속 메모리 요구
            output = self.out_proj(o.view(batch_size * seq_len, -1))
            # [한국어] out_proj 입력: [batch*seq, heads*head_dim = embed_dim]
            # RowParallelLinear: 각 rank 부분 결과 all-reduce 후 embed_dim 복원
            return output.view(batch_size, seq_len, -1)
            # [한국어] [batch*seq, embed_dim] → [batch, seq, embed_dim] 복원

        else:
            # Flattened input (total_tokens, hidden_size)
            # [한국어] 2D 플랫 입력 처리: shape = [total_tokens, embed_dim]
            # mini-vLLM 내부 표준 형식 — Prefill/Decode 모두 이 경로
            total_tokens, _ = hidden_states.shape  # [한국어] 총 토큰 수 추출
            q, k, v = qkv.chunk(3, dim=-1)
            # [한국어] MHA: Q/K/V 균등 분할 각각 [total_tokens, embed_dim]

            q = q.view(total_tokens, self.num_heads, self.head_dim)
            # [한국어] [total_tokens, embed_dim] → [total_tokens, heads, head_dim]
            k = k.view(total_tokens, self.num_heads, self.head_dim)
            # [한국어] K 재형성
            v = v.view(total_tokens, self.num_heads, self.head_dim)
            # [한국어] V 재형성

            # No RoPE
            # [한국어] RoPE 적용 없음 — OPT의 위치 정보는 임베딩 레이어에서 처리됨

            o = self.attn(q, k, v)
            # [한국어] FlashAttention/PagedAttention 호출.
            # KV 캐시에 K/V 저장 후 어텐션 계산.
            # 출력: [total_tokens, num_heads, head_dim]

            # o is (total_tokens, num_heads, head_dim)
            o = o.reshape(total_tokens, self.embed_dim)
            # [한국어] [total_tokens, heads, head_dim] → [total_tokens, embed_dim] 평탄화
            # embed_dim = num_heads * head_dim
            output = self.out_proj(o)
            # [한국어] out_proj: [total_tokens, embed_dim] → [total_tokens, embed_dim] (all-reduce 포함)
            return output  # [한국어] 어텐션 출력: [total_tokens, embed_dim]


class OPTDecoderLayer(nn.Module):
    """OPT Decoder Layer.

    [한국어]
    OPTDecoderLayer - OPT 디코더 레이어

    OPT는 두 가지 정규화 방식을 config로 선택 가능:
      - Pre-LN (do_layer_norm_before=True, 기본값): 잔차 연결 전에 정규화 → 학습 안정성 높음
      - Post-LN (do_layer_norm_before=False): 잔차 연결 후 정규화 → 원 Transformer 논문 방식

    Qwen 계열과의 차이:
      - RMSNorm → LayerNorm (nn.LayerNorm 사용)
      - SwiGLU → ReLU (nn.ReLU)
      - gate/up 병합 없음 → fc1(ColumnParallel) + ReLU + fc2(RowParallel) 순차 처리
      - 잔차를 tuple로 반환하지 않음 (OPT는 fused-norm 없음 → residual=None 반환)

    필드:
    """

    def __init__(self, config: OPTConfig):
        """
        [한국어]
        OPTDecoderLayer.__init__ - OPT 디코더 레이어 구성요소 초기화

        @config: HuggingFace OPTConfig.
                 필요 속성: hidden_size, num_attention_heads, enable_bias,
                           do_layer_norm_before, ffn_dim, use_buffered_page_attention(선택)

        구성요소:
          - self_attn: OPTAttention (MHA, RoPE 없음)
          - self_attn_layer_norm: nn.LayerNorm (어텐션 전/후 정규화)
          - fc1: ColumnParallelLinear (FFN 입력 프로젝션: hidden→ffn_dim)
          - activation_fn: nn.ReLU
          - fc2: RowParallelLinear (FFN 출력 프로젝션: ffn_dim→hidden)
          - final_layer_norm: nn.LayerNorm (MLP 전/후 정규화)

        호출 체인:
          OPTDecoder.__init__() → [이 함수] (num_hidden_layers번)
        """
        super().__init__()  # [한국어] nn.Module 기반 초기화
        self.embed_dim = config.hidden_size  # [한국어] 임베딩 차원 = hidden_size 저장
        self.self_attn = OPTAttention(
            # [한국어] MHA 어텐션 서브레이어 인스턴스화
            embed_dim=self.embed_dim,
            num_heads=config.num_attention_heads,
            bias=config.enable_bias,       # [한국어] OPT는 기본 True (bias 사용)
            use_buffered_page_attention=getattr(
                config, "use_buffered_page_attention", False
                # [한국어] Config에서 hf_config에 주입된 BufferedPageAttention 사용 여부
            ),
        )
        self.do_layer_norm_before = config.do_layer_norm_before
        # [한국어] 정규화 타이밍 플래그.
        # True(기본): Pre-LN (정규화 → 어텐션/MLP → 잔차)
        # False: Post-LN (어텐션/MLP → 잔차 → 정규화)
        # 설정자: OPTConfig에서 전달. 읽는 자: forward()에서 조건 분기.
        self.self_attn_layer_norm = nn.LayerNorm(self.embed_dim)
        # [한국어] 어텐션 블록 정규화용 LayerNorm.
        # Pre-LN: 어텐션 입력에 적용, Post-LN: 어텐션 잔차 후 적용.

        self.fc1 = ColumnParallelLinear(
            # [한국어] FFN 첫 번째 레이어 (hidden → ffn_dim).
            # ColumnParallelLinear: ffn_dim 축을 TP rank 수로 분할.
            # OPT ffn_dim은 일반적으로 hidden_size * 4.
            self.embed_dim,
            config.ffn_dim,
            bias=config.enable_bias,
        )
        self.activation_fn = nn.ReLU()
        # [한국어] ReLU 활성화 함수. OPT는 Qwen의 SwiGLU 대신 단순 ReLU 사용.
        self.fc2 = RowParallelLinear(
            # [한국어] FFN 두 번째 레이어 (ffn_dim → hidden).
            # RowParallelLinear: 각 rank의 부분 결과를 all-reduce로 합산.
            config.ffn_dim,
            self.embed_dim,
            bias=config.enable_bias,
        )
        self.final_layer_norm = nn.LayerNorm(self.embed_dim)
        # [한국어] MLP 블록 정규화용 LayerNorm.
        # Pre-LN: MLP 입력에 적용, Post-LN: MLP 잔차 후 적용.

    def forward(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        residual: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """
        [한국어]
        OPTDecoderLayer.forward - Pre-LN 또는 Post-LN Transformer 디코더 레이어 순전파

        @positions    : 위치 인덱스. shape=[total_tokens], dtype=int64.
                        OPTAttention에 전달되지만 OPT에서는 사용 안 함 (시그니처 호환용).
        @hidden_states: 이전 레이어/임베딩 출력. shape=[total_tokens, embed_dim].
        @residual     : 상위 QwenDecoderLayer와 달리 OPT는 잔차를 외부에서 관리하지 않음.
                        시그니처 호환용으로만 존재, 내부에서 사용 안 함.
        @return       : (hidden_states, None) 쌍.
                        잔차는 이 함수 내부에서 처리되고, 외부 residual은 항상 None 반환.

        Pre-LN 흐름 (do_layer_norm_before=True, 기본):
          hidden_states → LayerNorm → self_attn → 잔차(+) → [다음 블록]
          결과 → LayerNorm → fc1 → ReLU → fc2 → 잔차(+) → return

        Post-LN 흐름 (do_layer_norm_before=False):
          hidden_states → self_attn → 잔차(+) → LayerNorm → fc1 → ReLU → fc2 → 잔차(+) → LayerNorm → return

        Qwen과의 차이:
          Qwen은 fused-add+norm으로 residual을 외부에서 관리하지만,
          OPT는 잔차 합산을 이 함수 내부에서 처리하고 (hidden_states, None)을 반환.

        호출 체인:
          OPTDecoder.forward() → [이 함수]
          → self.self_attn → self.fc1 → self.activation_fn → self.fc2
        """
        # OPT can be Pre-LN or Post-LN depending on config, but standard OPT is Pre-LN
        # config.do_layer_norm_before defaults to True for OPT

        if self.do_layer_norm_before:
            # Pre-LN
            # Attention block
            # [한국어] Pre-LN 경로: 정규화 → 어텐션 → 잔차 연결
            temp = self.self_attn_layer_norm(hidden_states)
            # [한국어] 어텐션 입력 LayerNorm 적용: [total_tokens, embed_dim] → 정규화
            temp = self.self_attn(positions, temp)
            # [한국어] MHA 어텐션 계산: 정규화된 hidden_states로 Q/K/V 계산 → 어텐션 출력
            hidden_states = hidden_states + temp
            # [한국어] 잔차 연결: 원본 hidden_states + 어텐션 출력 → 누적된 표현

            # MLP block
            # [한국어] Pre-LN MLP 경로: 정규화 → fc1 → ReLU → fc2 → 잔차 연결
            temp = self.final_layer_norm(hidden_states)
            # [한국어] MLP 입력 LayerNorm 적용 (어텐션 잔차 후 정규화)
            temp = self.fc1(temp)
            # [한국어] FFN 첫 번째 선형 변환: [total_tokens, embed_dim] → [total_tokens, ffn_dim]
            # ColumnParallelLinear: 각 rank는 ffn_dim//tp_size 출력 담당
            temp = self.activation_fn(temp)
            # [한국어] ReLU 활성화: 음수 값 0으로 클리핑
            temp = self.fc2(temp)
            # [한국어] FFN 두 번째 선형 변환: [total_tokens, ffn_dim] → [total_tokens, embed_dim]
            # RowParallelLinear: all-reduce로 TP rank 간 결과 합산
            hidden_states = hidden_states + temp
            # [한국어] 잔차 연결: 어텐션 잔차 결과 + MLP 출력 → 최종 레이어 출력
        else:
            # Post-LN
            # Attention block
            # [한국어] Post-LN 경로: 어텐션 → 잔차 연결 → 정규화
            temp = self.self_attn(positions, hidden_states)
            # [한국어] 정규화 없이 바로 MHA 어텐션 계산 (Post-LN 특성)
            hidden_states = hidden_states + temp
            # [한국어] 잔차 연결 먼저
            hidden_states = self.self_attn_layer_norm(hidden_states)
            # [한국어] 잔차 연결 후 LayerNorm 적용 (Post-LN)

            # MLP block
            # [한국어] Post-LN MLP 경로: fc1 → ReLU → fc2 → 잔차 연결 → 정규화
            temp = self.fc1(hidden_states)
            # [한국어] FFN 첫 번째 선형 변환
            temp = self.activation_fn(temp)
            # [한국어] ReLU 활성화
            temp = self.fc2(temp)
            # [한국어] FFN 두 번째 선형 변환 (all-reduce 포함)
            hidden_states = hidden_states + temp
            # [한국어] MLP 잔차 연결
            hidden_states = self.final_layer_norm(hidden_states)
            # [한국어] 최종 LayerNorm (Post-LN 마지막 단계)

        return hidden_states, None
        # [한국어] (레이어 출력, None) 반환.
        # OPT는 잔차를 내부에서 처리하므로 외부 residual 없음 → None.
        # QwenModel 루프와 동일한 인터페이스(tuple 반환) 유지를 위해 None 포함.


class OPTDecoder(nn.Module):
    """OPT Decoder.

    [한국어]
    OPTDecoder - OPT 모델 디코더 전체 (임베딩 + 레이어 스택 + 선택적 프로젝션)

    OPT는 모델 버전에 따라 word_embed_proj_dim이 hidden_size와 다를 수 있다.
    (예: OPT-125M: word_embed_proj_dim=768, hidden_size=768 → 동일
         OPT 특수 버전: 다를 수 있음 → project_in/project_out 사용)
    이 경우 임베딩 차원을 project_in으로 변환해 hidden_size로 맞추고,
    최종 출력을 project_out으로 다시 word_embed_proj_dim으로 변환한다.

    필드:
    """

    def __init__(self, config: OPTConfig):
        """
        [한국어]
        OPTDecoder.__init__ - OPT 디코더 전체 초기화

        @config: HuggingFace OPTConfig.
                 필요 속성: hidden_size, vocab_size, max_position_embeddings,
                           word_embed_proj_dim, do_layer_norm_before, num_hidden_layers

        선택적 구성요소:
          - project_in/project_out: word_embed_proj_dim != hidden_size 시 활성화
          - final_layer_norm: do_layer_norm_before=True 시 최상위 Pre-LN 추가 적용

        호출 체인:
          OPTModel.__init__() → [이 함수]
        """
        super().__init__()  # [한국어] nn.Module 기반 초기화
        self.config = config            # [한국어] config 보존 (참조용)
        self.embed_dim = config.hidden_size  # [한국어] 내부 hidden 차원

        self.embed_tokens = VocabParallelEmbedding(
            # [한국어] 어휘 토큰 임베딩. input_ids → word_embed_proj_dim 벡터.
            # TP 시 vocab 축 분할.
            config.vocab_size,
            self.embed_dim,
        )

        self.embed_positions = OPTLearnedPositionalEmbedding(
            # [한국어] OPT 전용 학습형 위치 임베딩 (offset=2 적용).
            # positions → 위치 임베딩 벡터 (embed_dim 크기).
            config.max_position_embeddings,
            self.embed_dim,
        )

        if config.word_embed_proj_dim != config.hidden_size:
            # [한국어] 임베딩 차원(word_embed_proj_dim)과 모델 내부 차원(hidden_size)이 다른 경우:
            # 임베딩 출력을 hidden_size로 변환하는 project_in 레이어 추가.
            # 최종 출력을 word_embed_proj_dim으로 다시 변환하는 project_out 레이어 추가.
            self.project_in = nn.Linear(
                config.word_embed_proj_dim, config.hidden_size, bias=False
                # [한국어] 임베딩 차원 → hidden_size 선형 변환 (병렬화 없음)
            )
            self.project_out = nn.Linear(
                config.hidden_size, config.word_embed_proj_dim, bias=False
                # [한국어] hidden_size → 임베딩 차원 선형 변환 (LM head와 dim 맞춤)
            )
        else:
            # [한국어] 임베딩 차원 = hidden_size: 프로젝션 불필요 → None
            self.project_in = None
            self.project_out = None

        if config.do_layer_norm_before:
            # [한국어] Pre-LN 모드: 모든 레이어 통과 후 최상위 LayerNorm 추가.
            # 이 final_layer_norm은 OPTDecoderLayer의 내부 정규화와 별개로 추가됨.
            self.final_layer_norm = nn.LayerNorm(self.embed_dim)
        else:
            # [한국어] Post-LN 모드: 레이어 내부에서 이미 정규화 처리 → 추가 LayerNorm 불필요
            self.final_layer_norm = None

        self.layers = nn.ModuleList(
            # [한국어] OPT 디코더 레이어 스택: num_hidden_layers개 OPTDecoderLayer.
            [OPTDecoderLayer(config) for _ in range(config.num_hidden_layers)]
        )

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
    ) -> torch.Tensor:
        """
        [한국어]
        OPTDecoder.forward - 토큰 ID + 위치 → OPT 디코더 출력 은닉 상태

        @input_ids : 입력 토큰 ID. shape=[total_tokens], dtype=int64.
        @positions : 절대 위치 인덱스. shape=[total_tokens], dtype=int64.
                     OPTLearnedPositionalEmbedding.forward(positions + 2) 조회에 사용.
        @return    : 디코더 최종 출력. shape=[total_tokens, hidden_size] 또는
                     [total_tokens, word_embed_proj_dim] (project_out 있을 경우).

        실행 컨텍스트: Rank 0 및 worker 프로세스 동일 실행.

        호출 체인:
          OPTModel.forward() → [이 함수]
          → embed_tokens → embed_positions → (project_in)
          → [OPTDecoderLayer × N] → (final_layer_norm) → (project_out)
        """
        hidden_states = self.embed_tokens(input_ids)
        # [한국어] 토큰 임베딩: [total_tokens] → [total_tokens, embed_dim]
        # VocabParallelEmbedding: TP 시 vocab 분할 후 all-reduce
        pos_embeds = self.embed_positions(positions)
        # [한국어] 위치 임베딩: [total_tokens] → [total_tokens, embed_dim]
        # OPT 고유: positions + 2 오프셋으로 임베딩 테이블 조회

        if self.project_in is not None:
            # [한국어] word_embed_proj_dim ≠ hidden_size 경우:
            # embed_dim을 hidden_size로 변환 후 위치 임베딩 합산
            hidden_states = self.project_in(hidden_states)
            # [한국어] [total_tokens, word_embed_proj_dim] → [total_tokens, hidden_size]

        hidden_states = hidden_states + pos_embeds
        # [한국어] 토큰 임베딩 + 위치 임베딩 합산: OPT의 위치 인코딩 방식.
        # Qwen/GPT-2와 달리 RoPE 없이 이 합산으로 위치 정보를 hidden_states에 포함.

        for layer in self.layers:
            # [한국어] num_hidden_layers번 디코더 레이어 순차 실행
            hidden_states, _ = layer(positions, hidden_states, None)
            # [한국어] OPTDecoderLayer는 (hidden_states, None) 반환 → residual(None) 버림

        if self.final_layer_norm is not None:
            # [한국어] Pre-LN 모드의 최상위 LayerNorm: 마지막 레이어 출력 정규화
            hidden_states = self.final_layer_norm(hidden_states)

        if self.project_out is not None:
            # [한국어] word_embed_proj_dim ≠ hidden_size 경우: hidden_size → word_embed_proj_dim 변환
            # LM Head 입력 차원과 맞추기 위함
            hidden_states = self.project_out(hidden_states)

        return hidden_states  # [한국어] 디코더 최종 출력: [total_tokens, hidden/embed_dim]


class OPTModel(nn.Module):
    """OPT Model.

    [한국어]
    OPTModel - OPTDecoder 래퍼 + packed_modules_mapping 보유

    OPTDecoder를 감싸고, 가중치 로드에 필요한 packed_modules_mapping을 정의한다.
    HuggingFace OPT 체크포인트는 q_proj/k_proj/v_proj를 별도 파라미터로 저장하지만
    mini-vLLM은 이를 qkv_proj 하나로 병합한다.
    """

    def __init__(self, config: OPTConfig):
        """
        [한국어]
        OPTModel.__init__ - OPT 디코더 + 가중치 매핑 초기화

        @config: HuggingFace OPTConfig.

        호출 체인:
          OPTForCausalLM.__init__() → [이 함수]
        """
        super().__init__()  # [한국어] nn.Module 기반 초기화
        self.decoder = OPTDecoder(config)  # [한국어] OPT 디코더 인스턴스화

        # Mapping for weight loading
        self.packed_modules_mapping = {
            "q_proj": ("qkv_proj", "q"),
            # [한국어] HF q_proj → qkv_proj의 q 샤드.
            # 설정자: 클래스 정의 시 하드코딩. 읽는 자: OPTForCausalLM.load_weights() 위임.
            # 값: (내부 파라미터 이름, 샤드 ID). weight_loader에 shard_id="q" 전달.
            "k_proj": ("qkv_proj", "k"),
            # [한국어] HF k_proj → qkv_proj의 k 샤드
            "v_proj": ("qkv_proj", "v"),
            # [한국어] HF v_proj → qkv_proj의 v 샤드
        }

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
    ) -> torch.Tensor:
        """
        [한국어]
        OPTModel.forward - OPTDecoder에 위임하는 패스스루 forward

        @input_ids : 입력 토큰 ID. shape=[total_tokens], dtype=int64.
        @positions : 위치 인덱스. shape=[total_tokens], dtype=int64.
        @return    : 디코더 출력. shape=[total_tokens, hidden_size].

        호출 체인:
          OPTForCausalLM.forward() → [이 함수] → self.decoder.forward()
        """
        return self.decoder(input_ids, positions)  # [한국어] OPTDecoder에 완전 위임


class OPTForCausalLM(nn.Module):
    """OPT for Causal LM.

    [한국어]
    OPTForCausalLM - OPT 인과 언어 모델 최상위 클래스

    InferenceExecutor가 직접 호출하는 OPT 모델의 진입점.
    QwenForCausalLM과 동일한 인터페이스(forward, set_kv_cache, compute_logits, load_weights)를
    제공해 InferenceExecutor가 모델 종류에 무관하게 동일하게 처리할 수 있다.

    OPT에는 자체 load_weights()가 없다 — ModelManager._load_model()의 기본 흐름
    (loader.py → load_model())에서 packed_modules_mapping을 참조해 처리.
    """

    def __init__(self, config: OPTConfig):
        """
        [한국어]
        OPTForCausalLM.__init__ - OPT 모델 + LM Head 초기화, 임베딩 가중치 공유 설정

        @config: HuggingFace OPTConfig.
                 tie_word_embeddings: True이면 LM head = embed_tokens 가중치 공유

        호출 체인:
          registry.create_model(hf_config) → [이 함수]
        """
        super().__init__()  # [한국어] nn.Module 기반 초기화
        self.config = config  # [한국어] config 보존
        self.model = OPTModel(config)  # [한국어] OPT 모델 (디코더 포함) 인스턴스화
        self.lm_head = ParallelLMHead(
            # [한국어] LM Head: hidden_size → vocab_size 선형 변환.
            # TP 시 vocab 축 분할 + all-gather.
            # OPT는 LM Head에 bias 없음.
            config.vocab_size,
            config.hidden_size,
            bias=False,
        )

        # Tie weights if requested
        if config.tie_word_embeddings:
            # [한국어] 임베딩-LM Head 가중치 공유 (tie_word_embeddings=True).
            # embed_tokens.weight와 lm_head.weight가 동일 텐서를 가리킴 → 파라미터 수 절약
            self.lm_head.weight = self.model.decoder.embed_tokens.weight

        # Support for packed modules mapping (delegate to model)
        self.packed_modules_mapping = self.model.packed_modules_mapping
        # [한국어] OPTModel의 packed_modules_mapping을 상위로 노출.
        # ModelManager의 load_model()이 이 매핑을 참조해 HF 파라미터 이름을 변환.

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
    ) -> torch.Tensor:
        """
        [한국어]
        OPTForCausalLM.forward - 토큰 ID → 숨겨진 상태 (logits는 compute_logits()에서 분리)

        @input_ids : 입력 토큰 ID. shape=[total_tokens], dtype=int64.
        @positions : 위치 인덱스. shape=[total_tokens], dtype=int64.
        @return    : 숨겨진 상태. shape=[total_tokens, hidden_size].

        InferenceExecutor → compute_logits() → Sampler 패턴을 위해 forward와 logits 분리.

        호출 체인:
          InferenceExecutor → [이 함수] → self.model.forward() → OPTDecoder.forward()
        """
        hidden_states = self.model(input_ids, positions)  # [한국어] OPTModel에 위임 → hidden_states
        return hidden_states  # [한국어] [total_tokens, hidden_size]

    def set_kv_cache(self, kv_cache: list[tuple[torch.Tensor, torch.Tensor]]) -> None:
        """Set KV cache for all attention layers.

        [한국어]
        set_kv_cache - 모든 OPTDecoderLayer의 Attention에 KV 캐시 텐서 주입

        @kv_cache: [(k_cache, v_cache), ...] 리스트. 레이어 인덱스 순서.
                   k_cache/v_cache: shape=[num_blocks, block_size, num_kv_heads, head_dim]
                   사전 할당된 GPU 메모리 — 추론 중 K/V를 in-place 저장.

        Attention.k_cache/v_cache 속성으로 주입하면, Attention.forward() 내부에서
        slot_mapping 기반으로 해당 슬롯에 K/V를 저장하고 KV 캐시를 조회한다.

        호출 체인:
          InferenceExecutor._init_kv_cache() → [이 함수]
        """
        for layer_idx, layer in enumerate(self.model.decoder.layers):
            # [한국어] 디코더 레이어를 순서대로 순회
            if layer_idx < len(kv_cache):
                # [한국어] kv_cache 범위 초과 방지
                k_cache, v_cache = kv_cache[layer_idx]  # [한국어] 이 레이어의 K/V 캐시 분리
                if hasattr(layer.self_attn, "attn"):
                    # [한국어] OPTAttention.attn이 Attention 인스턴스인지 확인 (안전 체크)
                    layer.self_attn.attn.k_cache = k_cache  # [한국어] K 캐시 주입
                    layer.self_attn.attn.v_cache = v_cache  # [한국어] V 캐시 주입

    def compute_logits(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """Compute logits from hidden states.

        [한국어]
        compute_logits - 숨겨진 상태에서 어휘 로짓 계산

        @hidden_states: forward() 출력 또는 Decode 단계 마지막 토큰 선택 결과.
                        shape=[total_tokens, hidden_size] 또는 [num_sampled, hidden_size].
        @return       : 어휘 로짓. shape=[..., vocab_size].
                        Sampler가 이 로짓으로 다음 토큰 샘플링.

        호출 체인:
          InferenceExecutor → [이 함수] → self.lm_head
        """
        return self.lm_head(hidden_states)  # [한국어] LM Head: hidden_size → vocab_size
