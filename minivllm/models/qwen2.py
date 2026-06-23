"""
[한국어 설명] Qwen2/Qwen2.5 모델 특화 클래스 (qwen2.py)

=== 파일의 역할 ===
이 파일은 Qwen2 및 Qwen2.5 모델 계열의 특화 설정을 정의한다.
qwen_base.py의 QwenAttention/QwenDecoderLayer/QwenModel/QwenForCausalLM을 상속하고,
Qwen2 고유 기본값(qkv_bias=True, rope_theta=1000000)을 클래스 변수로 재정의한다.
실제 Transformer 연산 로직은 모두 qwen_base.py에 구현되어 있다.

=== 전체 아키텍처에서의 위치 ===
상속 계층:
  Qwen2Attention    ← QwenAttention    (default_qkv_bias=True, default_rope_theta=1000000)
  Qwen2DecoderLayer ← QwenDecoderLayer (attention_cls = Qwen2Attention)
  Qwen2Model        ← QwenModel        (decoder_layer_cls = Qwen2DecoderLayer)
  Qwen2ForCausalLM  ← QwenForCausalLM  (model_cls = Qwen2Model)

이 파일의 역할은 상속 체인을 통해 "Qwen2 기본값"을 전파하는 것 외에 없다.
모든 forward/load_weights/set_kv_cache 로직은 qwen_base.py에 위임된다.

호출 체인:
  registry.create_model(hf_config) → Qwen2ForCausalLM(hf_config) → QwenForCausalLM.__init__()
  InferenceExecutor → Qwen2ForCausalLM.forward() → QwenForCausalLM.forward()

=== 타 모듈과의 연결 ===
의존(import):
  - minivllm.models.qwen_base: 모든 실제 구현 클래스

피의존(이 파일을 사용하는 곳):
  - minivllm.models.registry → SUPPORTED_MODELS["Qwen2ForCausalLM"] = Qwen2ForCausalLM
  - minivllm.models.__init__ → 패키지 공개 API로 재수출

=== 주요 함수/구조체 요약 ===
  Qwen2Attention    : default_qkv_bias=True (QK-Norm 비활성화), default_rope_theta=1000000
  Qwen2MLP          : QwenMLP의 별칭 (변경 없음)
  Qwen2DecoderLayer : attention_cls = Qwen2Attention
  Qwen2Model        : decoder_layer_cls = Qwen2DecoderLayer
  Qwen2ForCausalLM  : model_cls = Qwen2Model (레지스트리 진입점)
"""

"""Qwen2/Qwen2.5 model implementation.

Thin specialization of the shared Qwen base, overriding defaults
for Qwen2 (qkv_bias=True, rope_theta=1000000).
"""

from minivllm.models.qwen_base import (
    QwenAttention,     # [한국어] Qwen2Attention의 부모 클래스 — GQA 어텐션 구현
    QwenDecoderLayer,  # [한국어] Qwen2DecoderLayer의 부모 클래스 — Pre-LN 디코더 레이어
    QwenForCausalLM,   # [한국어] Qwen2ForCausalLM의 부모 클래스 — 최상위 LM 래퍼
    QwenMLP,           # [한국어] Qwen2MLP의 별칭 — SwiGLU FFN
    QwenModel,         # [한국어] Qwen2Model의 부모 클래스 — 백본 모델
)

__all__ = [
    "Qwen2Attention",    # [한국어] Qwen2 어텐션 공개 API
    "Qwen2MLP",          # [한국어] Qwen2 MLP 공개 API (QwenMLP 별칭)
    "Qwen2Model",        # [한국어] Qwen2 백본 모델 공개 API
    "Qwen2ForCausalLM",  # [한국어] Qwen2 인과 언어 모델 공개 API (레지스트리 진입점)
]


class Qwen2Attention(QwenAttention):
    """
    [한국어]
    Qwen2Attention - Qwen2/Qwen2.5 계열 어텐션 기본값 설정

    QwenAttention을 상속하고 Qwen2 고유 클래스 변수를 재정의한다.
    실제 어텐션 연산(__init__, forward)은 QwenAttention에서 상속.

    Qwen2 특징:
      - qkv_bias=True: QKV 프로젝션에 bias 사용 → QK-Norm 비활성화 (q_norm/k_norm = None)
      - rope_theta=1000000: 큰 θ값으로 긴 컨텍스트(최대 128K 등) 지원에 유리
    """
    default_qkv_bias: bool = True
    # [한국어] Qwen2 계열 기본값: QKV bias 사용.
    # 설정자: 이 클래스 정의 시 True로 재정의 (QwenAttention 기본값과 동일).
    # 읽는 자: QwenAttention.__init__()에서 qkv_bias=None 전달 시 이 값 사용.
    # 효과: bias=True → q_norm/k_norm 비활성화(QK-Norm 없음).
    # 동기화: 클래스 변수, 런타임 불변.
    default_rope_theta: float = 1000000
    # [한국어] Qwen2 계열 기본 RoPE 주파수: θ=1,000,000.
    # 설정자: 이 클래스 정의 시 1000000으로 재정의 (QwenAttention 기본값과 동일).
    # 읽는 자: QwenAttention.__init__()에서 rope_theta=None 전달 시 이 값을 get_rope() base로 전달.
    # 효과: 큰 θ값 → 낮은 주파수 성분이 더 넓게 분포 → 긴 시퀀스 외삽(extrapolation) 유리.
    # 동기화: 클래스 변수, 런타임 불변.


Qwen2MLP = QwenMLP
# [한국어] Qwen2MLP는 QwenMLP의 직접 별칭.
# Qwen2와 Qwen3의 MLP 구조(SwiGLU, gate_up_proj + down_proj)가 동일하므로 별도 서브클래스 불필요.
# 설정자: 모듈 레벨에서 참조 할당. 읽는 자: 외부에서 Qwen2MLP 이름으로 접근 시.
# 값: QwenMLP 클래스 객체 자체 (인스턴스가 아닌 클래스 참조).


class Qwen2DecoderLayer(QwenDecoderLayer):
    """
    [한국어]
    Qwen2DecoderLayer - Qwen2 계열 디코더 레이어 (attention_cls 재정의)

    QwenDecoderLayer를 상속하고 attention_cls를 Qwen2Attention으로 재정의한다.
    실제 레이어 연산(Pre-LN, 잔차 연결 등)은 QwenDecoderLayer에서 상속.

    attention_cls = Qwen2Attention으로 설정함으로써 __init__()에서
    self.self_attn = Qwen2Attention(...)가 생성된다.
    """
    attention_cls = Qwen2Attention
    # [한국어] 이 레이어에서 사용할 어텐션 클래스: Qwen2Attention.
    # 설정자: 이 클래스 정의 시 재정의. QwenDecoderLayer의 기본값 QwenAttention을 덮어씀.
    # 읽는 자: QwenDecoderLayer.__init__()에서 self.self_attn = self.attention_cls(...).
    # 효과: Qwen2 기본값(qkv_bias=True, rope_theta=1000000)이 어텐션 초기화에 적용됨.
    # 동기화: 클래스 변수, 런타임 불변.


class Qwen2Model(QwenModel):
    """
    [한국어]
    Qwen2Model - Qwen2 계열 백본 모델 (decoder_layer_cls 재정의)

    QwenModel을 상속하고 decoder_layer_cls를 Qwen2DecoderLayer로 재정의한다.
    실제 forward(임베딩 → 레이어 스택 → RMSNorm)는 QwenModel에서 상속.
    """
    decoder_layer_cls = Qwen2DecoderLayer
    # [한국어] 이 모델이 사용할 디코더 레이어 클래스: Qwen2DecoderLayer.
    # 설정자: 이 클래스 정의 시 재정의. QwenModel 기본값 QwenDecoderLayer를 덮어씀.
    # 읽는 자: QwenModel.__init__()에서 nn.ModuleList([decoder_layer_cls(config) × N]).
    # 효과: Qwen2 특화 어텐션(Qwen2Attention)을 사용하는 레이어 스택 생성.
    # 동기화: 클래스 변수, 런타임 불변.


class Qwen2ForCausalLM(QwenForCausalLM):
    """
    [한국어]
    Qwen2ForCausalLM - Qwen2 인과 언어 모델 최상위 클래스 (레지스트리 진입점)

    QwenForCausalLM을 상속하고 model_cls를 Qwen2Model로 재정의한다.
    registry.py의 SUPPORTED_MODELS["Qwen2ForCausalLM"]에 등록되어
    HF config.architectures = ["Qwen2ForCausalLM"] 모델의 진입점이 된다.

    forward/set_kv_cache/compute_logits/load_weights는 모두 QwenForCausalLM에서 상속.
    """
    model_cls = Qwen2Model
    # [한국어] 이 모델의 백본 클래스: Qwen2Model.
    # 설정자: 이 클래스 정의 시 재정의. QwenForCausalLM 기본값 QwenModel을 덮어씀.
    # 읽는 자: QwenForCausalLM.__init__()에서 self.model = self.model_cls(config).
    # 효과: Qwen2 특화 레이어 스택(Qwen2DecoderLayer + Qwen2Attention)을 사용하는 모델 생성.
    # 동기화: 클래스 변수, 런타임 불변.
