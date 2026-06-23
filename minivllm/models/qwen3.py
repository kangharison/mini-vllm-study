"""
[한국어 설명] Qwen3 모델 특화 클래스 (qwen3.py)

=== 파일의 역할 ===
이 파일은 Qwen3 모델 계열의 특화 설정을 정의한다.
qwen_base.py의 QwenAttention/QwenDecoderLayer/QwenModel/QwenForCausalLM을 상속하고,
Qwen3 고유 기본값(qkv_bias=False, rope_theta=10000)을 클래스 변수로 재정의한다.

Qwen2와 Qwen3의 핵심 차이:
  - qkv_bias=False: QKV 프로젝션에 bias 없음 → QK-Norm 활성화 (q_norm/k_norm = RMSNorm)
  - rope_theta=10000: 기본 GPT 스타일 θ값 (Qwen2의 1000000보다 작음)

=== 전체 아키텍처에서의 위치 ===
상속 계층:
  Qwen3Attention    ← QwenAttention    (default_qkv_bias=False, default_rope_theta=10000)
  Qwen3DecoderLayer ← QwenDecoderLayer (attention_cls = Qwen3Attention)
  Qwen3Model        ← QwenModel        (decoder_layer_cls = Qwen3DecoderLayer)
  Qwen3ForCausalLM  ← QwenForCausalLM  (model_cls = Qwen3Model)

QK-Norm(QwenAttention의 q_norm/k_norm) 활성화 조건:
  not self.qkv_bias → qkv_bias=False이면 q_norm = k_norm = RMSNorm(head_dim) 생성.
  qkv_bias=True(Qwen2)이면 q_norm = k_norm = None.

호출 체인:
  registry.create_model(hf_config) → Qwen3ForCausalLM(hf_config) → QwenForCausalLM.__init__()
  InferenceExecutor → Qwen3ForCausalLM.forward() → QwenForCausalLM.forward()

=== 타 모듈과의 연결 ===
의존(import):
  - minivllm.models.qwen_base: 모든 실제 구현 클래스

피의존(이 파일을 사용하는 곳):
  - minivllm.models.registry → SUPPORTED_MODELS["Qwen3ForCausalLM"] = Qwen3ForCausalLM
  - minivllm.models.__init__ → 패키지 공개 API로 재수출

=== 주요 함수/구조체 요약 ===
  Qwen3Attention    : default_qkv_bias=False (QK-Norm 활성화), default_rope_theta=10000
  Qwen3MLP          : QwenMLP의 별칭 (Qwen2MLP와 동일 구조)
  Qwen3DecoderLayer : attention_cls = Qwen3Attention
  Qwen3Model        : decoder_layer_cls = Qwen3DecoderLayer
  Qwen3ForCausalLM  : model_cls = Qwen3Model (레지스트리 진입점)
"""

"""Qwen3 model implementation.

Thin specialization of the shared Qwen base, overriding defaults
for Qwen3 (qkv_bias=False, rope_theta=10000).
"""

from minivllm.models.qwen_base import (
    QwenAttention,     # [한국어] Qwen3Attention의 부모 클래스 — GQA + QK-Norm 지원 어텐션
    QwenDecoderLayer,  # [한국어] Qwen3DecoderLayer의 부모 클래스 — Pre-LN 디코더 레이어
    QwenForCausalLM,   # [한국어] Qwen3ForCausalLM의 부모 클래스 — 최상위 LM 래퍼
    QwenMLP,           # [한국어] Qwen3MLP의 별칭 — SwiGLU FFN (Qwen2와 구조 동일)
    QwenModel,         # [한국어] Qwen3Model의 부모 클래스 — 백본 모델
)

__all__ = [
    "Qwen3Attention",    # [한국어] Qwen3 어텐션 공개 API
    "Qwen3MLP",          # [한국어] Qwen3 MLP 공개 API (QwenMLP 별칭)
    "Qwen3Model",        # [한국어] Qwen3 백본 모델 공개 API
    "Qwen3ForCausalLM",  # [한국어] Qwen3 인과 언어 모델 공개 API (레지스트리 진입점)
]


class Qwen3Attention(QwenAttention):
    """
    [한국어]
    Qwen3Attention - Qwen3 계열 어텐션 기본값 설정 (QK-Norm 활성화)

    QwenAttention을 상속하고 Qwen3 고유 클래스 변수를 재정의한다.
    실제 어텐션 연산(__init__, forward)은 QwenAttention에서 상속.

    Qwen3 특징:
      - qkv_bias=False: QKV 프로젝션에 bias 없음.
        → QwenAttention.__init__()에서 not self.qkv_bias 조건 True
        → q_norm = k_norm = RMSNorm(head_dim) 활성화 (QK-Norm)
        → forward()에서 RoPE 적용 전 Q/K 각각 RMSNorm 정규화
      - rope_theta=10000: 표준 GPT 스타일 RoPE 주파수 (Qwen2의 1/100 크기)
    """
    default_qkv_bias: bool = False
    # [한국어] Qwen3 계열 기본값: QKV bias 없음.
    # 설정자: 이 클래스 정의 시 False로 재정의. QwenAttention 기본값 True를 덮어씀.
    # 읽는 자: QwenAttention.__init__()에서 qkv_bias=None 전달 시 이 값 사용.
    # 효과: qkv_bias=False → q_norm = k_norm = RMSNorm(head_dim) 생성 (QK-Norm 활성화).
    #       QK-Norm은 어텐션 스코어 안정성 향상 및 FP16 수렴 개선.
    # 동기화: 클래스 변수, 런타임 불변.
    default_rope_theta: float = 10000
    # [한국어] Qwen3 계열 기본 RoPE 주파수: θ=10,000.
    # 설정자: 이 클래스 정의 시 10000으로 재정의. QwenAttention 기본값 1000000을 덮어씀.
    # 읽는 자: QwenAttention.__init__()에서 rope_theta=None 전달 시 이 값을 get_rope() base로 전달.
    # 효과: 표준 RoPE 주파수. 실제 배포 모델(Qwen3-0.6B 등)에서는
    #       config.rope_scaling으로 컨텍스트 확장(YaRN 등)을 추가 적용.
    # 동기화: 클래스 변수, 런타임 불변.


Qwen3MLP = QwenMLP
# [한국어] Qwen3MLP는 QwenMLP의 직접 별칭.
# Qwen3의 MLP 구조(SwiGLU, gate_up_proj + down_proj)는 Qwen2와 완전 동일하므로
# 별도 서브클래스 없이 동일 클래스 참조.
# 설정자: 모듈 레벨에서 참조 할당.
# 읽는 자: 외부에서 Qwen3MLP 이름으로 접근 시 QwenMLP 클래스를 반환.


class Qwen3DecoderLayer(QwenDecoderLayer):
    """
    [한국어]
    Qwen3DecoderLayer - Qwen3 계열 디코더 레이어 (attention_cls 재정의)

    QwenDecoderLayer를 상속하고 attention_cls를 Qwen3Attention으로 재정의한다.
    실제 레이어 연산(Pre-LN, 잔차 연결 등)은 QwenDecoderLayer에서 상속.

    attention_cls = Qwen3Attention으로 설정함으로써 __init__()에서
    self.self_attn = Qwen3Attention(...)이 생성된다.
    QK-Norm(RMSNorm for Q and K)이 Qwen3Attention 내부에서 자동 활성화된다.
    """
    attention_cls = Qwen3Attention
    # [한국어] 이 레이어에서 사용할 어텐션 클래스: Qwen3Attention.
    # 설정자: 이 클래스 정의 시 재정의. QwenDecoderLayer 기본값 QwenAttention을 덮어씀.
    # 읽는 자: QwenDecoderLayer.__init__()에서 self.self_attn = self.attention_cls(...).
    # 효과: Qwen3 기본값(qkv_bias=False, rope_theta=10000, QK-Norm 활성화)이 적용됨.
    # 동기화: 클래스 변수, 런타임 불변.


class Qwen3Model(QwenModel):
    """
    [한국어]
    Qwen3Model - Qwen3 계열 백본 모델 (decoder_layer_cls 재정의)

    QwenModel을 상속하고 decoder_layer_cls를 Qwen3DecoderLayer로 재정의한다.
    실제 forward(임베딩 → 레이어 스택 → RMSNorm)는 QwenModel에서 상속.
    """
    decoder_layer_cls = Qwen3DecoderLayer
    # [한국어] 이 모델이 사용할 디코더 레이어 클래스: Qwen3DecoderLayer.
    # 설정자: 이 클래스 정의 시 재정의. QwenModel 기본값 QwenDecoderLayer를 덮어씀.
    # 읽는 자: QwenModel.__init__()에서 nn.ModuleList([decoder_layer_cls(config) × N]).
    # 효과: Qwen3 특화 어텐션(Qwen3Attention + QK-Norm)을 사용하는 레이어 스택 생성.
    # 동기화: 클래스 변수, 런타임 불변.


class Qwen3ForCausalLM(QwenForCausalLM):
    """
    [한국어]
    Qwen3ForCausalLM - Qwen3 인과 언어 모델 최상위 클래스 (레지스트리 진입점)

    QwenForCausalLM을 상속하고 model_cls를 Qwen3Model로 재정의한다.
    registry.py의 SUPPORTED_MODELS["Qwen3ForCausalLM"]에 등록되어
    HF config.architectures = ["Qwen3ForCausalLM"] 모델의 진입점이 된다.

    forward/set_kv_cache/compute_logits/load_weights는 모두 QwenForCausalLM에서 상속.
    Qwen3 특화 동작(QK-Norm, rope_theta=10000)은 Qwen3Attention 클래스 변수에서 처리.
    """
    model_cls = Qwen3Model
    # [한국어] 이 모델의 백본 클래스: Qwen3Model.
    # 설정자: 이 클래스 정의 시 재정의. QwenForCausalLM 기본값 QwenModel을 덮어씀.
    # 읽는 자: QwenForCausalLM.__init__()에서 self.model = self.model_cls(config).
    # 효과: Qwen3 특화 레이어 스택(Qwen3DecoderLayer + Qwen3Attention + QK-Norm)으로 구성된 모델 생성.
    # 동기화: 클래스 변수, 런타임 불변.
