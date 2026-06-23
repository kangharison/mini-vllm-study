"""
[한국어 설명] 모델 레지스트리 및 팩토리 함수 (registry.py)

=== 파일의 역할 ===
이 파일은 mini-vLLM이 지원하는 모델 클래스를 이름 문자열로 조회할 수 있는
중앙 레지스트리(SUPPORTED_MODELS)와 팩토리 함수(create_model)를 제공한다.
HuggingFace config 객체에서 모델 아키텍처 이름 또는 model_type을 추출해
대응하는 모델 클래스를 찾아 인스턴스화한다.
models/__init__.py와 manager.py 양쪽에서 공유되므로 순환 임포트를 방지하는
단일 진실 공급원(Single Source of Truth) 역할을 한다.

=== 전체 아키텍처에서의 위치 ===
호출 체인:
  ModelManager._load_model() → create_model(hf_config) → SUPPORTED_MODELS[arch_name](hf_config)
  → QwenForCausalLM / OPTForCausalLM / GPT2ForCausalLM 인스턴스 반환

모델 추가 시:
  1. 새 모델 파일(예: llama.py) 구현
  2. 이 파일에서 import 추가
  3. SUPPORTED_MODELS에 HF 아키텍처 이름 추가
  4. TYPE_TO_ARCH에 model_type 문자열 추가

실행 컨텍스트: 초기화 시 Rank 0 및 worker 프로세스 모두에서 실행.

=== 타 모듈과의 연결 ===
의존(import):
  - minivllm.models.gpt2  : GPT2ForCausalLM
  - minivllm.models.opt   : OPTForCausalLM
  - minivllm.models.qwen2 : Qwen2ForCausalLM
  - minivllm.models.qwen3 : Qwen3ForCausalLM

피의존(이 파일을 사용하는 곳):
  - minivllm.models.manager : ModelManager._load_model() → create_model() 호출
  - minivllm.models.__init__ : create_model 재수출

데이터 흐름:
  HuggingFace config (hf_config)
  → config.architectures 리스트 탐색 또는 config.model_type 문자열 조회
  → arch_name 결정
  → SUPPORTED_MODELS[arch_name](hf_config) → 모델 인스턴스

=== 주요 함수/구조체 요약 ===
  SUPPORTED_MODELS : {HF 아키텍처 이름 → 모델 클래스} 딕셔너리 — 지원 모델 전체 목록
  TYPE_TO_ARCH     : {model_type 문자열 → HF 아키텍처 이름} 딕셔너리 — 폴백 조회용
  create_model()   : HF config에서 아키텍처 추출 → SUPPORTED_MODELS 조회 → 인스턴스화
"""

"""Model registry and factory function.

Centralizes model type detection and instantiation so that both
models/__init__.py and models/manager.py can share the same logic
without creating circular imports.
"""

from typing import Any  # [한국어] create_model 파라미터/반환 타입 힌트용

from minivllm.models.gpt2 import GPT2ForCausalLM
# [한국어] GPT-2 모델 클래스 — SUPPORTED_MODELS["GPT2LMHeadModel"] 로 등록
from minivllm.models.opt import OPTForCausalLM
# [한국어] OPT 모델 클래스 — SUPPORTED_MODELS["OPTForCausalLM"] 로 등록
from minivllm.models.qwen2 import Qwen2ForCausalLM
# [한국어] Qwen2 모델 클래스 — SUPPORTED_MODELS["Qwen2ForCausalLM"] 로 등록
from minivllm.models.qwen3 import Qwen3ForCausalLM
# [한국어] Qwen3 모델 클래스 — SUPPORTED_MODELS["Qwen3ForCausalLM"] 로 등록

SUPPORTED_MODELS = {
    "Qwen2ForCausalLM": Qwen2ForCausalLM,
    # [한국어] Qwen2/Qwen2.5 계열 모델 (qkv_bias=True, rope_theta=1000000).
    # HF config.architectures에 "Qwen2ForCausalLM"이 포함된 모델에 대응.
    # 예: Qwen/Qwen2-7B, Qwen/Qwen2.5-14B 등.
    "Qwen3ForCausalLM": Qwen3ForCausalLM,
    # [한국어] Qwen3 계열 모델 (qkv_bias=False, QK-Norm 활성화, rope_theta=10000).
    # HF config.architectures에 "Qwen3ForCausalLM"이 포함된 모델에 대응.
    # 예: Qwen/Qwen3-0.6B, Qwen/Qwen3-8B 등.
    "OPTForCausalLM": OPTForCausalLM,
    # [한국어] Meta OPT 모델 (LayerNorm, ReLU, Learned Positional Embedding).
    # HF config.architectures에 "OPTForCausalLM"이 포함된 모델에 대응.
    # 예: facebook/opt-125m, facebook/opt-6.7b 등.
    "GPT2LMHeadModel": GPT2ForCausalLM,
    # [한국어] OpenAI GPT-2 모델 (LayerNorm, GeLU, Learned Positional Embedding, 임베딩 공유).
    # HF config.architectures에 "GPT2LMHeadModel"이 포함된 모델에 대응.
    # 주의: HF 이름은 "GPT2LMHeadModel"이지만 내부 클래스는 "GPT2ForCausalLM"
    # 예: gpt2, gpt2-medium, gpt2-large, gpt2-xl.
}
# [한국어] SUPPORTED_MODELS: {HF 아키텍처 이름(문자열) → 모델 클래스} 매핑.
# 설정자: 이 파일의 모듈 레벨에서 정의됨. 새 모델 추가 시 이 딕셔너리에 항목 추가.
# 읽는 자: create_model()에서 arch_name으로 조회. 키는 HF config.architectures 값과 일치해야 함.
# 값 범위: mini-vLLM이 구현한 모델 클래스 (forward/set_kv_cache/compute_logits 인터페이스 구현 필수).
# 동기화: 모듈 레벨 상수, 런타임 불변.

TYPE_TO_ARCH = {
    "qwen2": "Qwen2ForCausalLM",
    # [한국어] HF config.model_type = "qwen2" → arch_name = "Qwen2ForCausalLM" 폴백.
    # config.architectures가 없거나 매칭 실패 시 model_type으로 재시도.
    "qwen3": "Qwen3ForCausalLM",
    # [한국어] HF config.model_type = "qwen3" → arch_name = "Qwen3ForCausalLM" 폴백.
    "opt": "OPTForCausalLM",
    # [한국어] HF config.model_type = "opt" → arch_name = "OPTForCausalLM" 폴백.
    "gpt2": "GPT2LMHeadModel",
    # [한국어] HF config.model_type = "gpt2" → arch_name = "GPT2LMHeadModel" 폴백.
    # 주의: 값이 "GPT2LMHeadModel" (HF 이름) — SUPPORTED_MODELS 키와 일치해야 함.
}
# [한국어] TYPE_TO_ARCH: {HF model_type 소문자 문자열 → SUPPORTED_MODELS 키} 매핑.
# 설정자: 이 파일의 모듈 레벨. config.architectures가 None이거나 빈 리스트일 때 사용.
# 읽는 자: create_model()에서 architectures 탐색 실패 시 폴백으로 사용.
# 값 범위: SUPPORTED_MODELS의 키 집합 ⊆ TYPE_TO_ARCH의 값 집합.
# 동기화: 모듈 레벨 상수, 런타임 불변.


def create_model(hf_config: Any) -> Any:
    """Instantiate a model from an HuggingFace config object.

    Detects the architecture from ``hf_config.architectures`` or
    ``hf_config.model_type`` and returns the corresponding model.

    [한국어]
    create_model - HuggingFace config에서 모델 아키텍처를 감지해 인스턴스화하는 팩토리 함수

    @hf_config: HuggingFace config 객체 (AutoConfig.from_pretrained() 반환값).
                필요 속성: architectures(리스트, 선택), model_type(문자열, 선택).
    @return   : 감지된 아키텍처에 해당하는 모델 인스턴스.
                예: Qwen2ForCausalLM(hf_config), OPTForCausalLM(hf_config) 등.
    @raises ValueError: 지원하지 않는 모델 타입이거나 architectures/model_type 모두 미인식 시

    아키텍처 감지 우선순위:
      1. hf_config.architectures 리스트 순서대로 SUPPORTED_MODELS 키 매칭
         예: ["Qwen2ForCausalLM"] → "Qwen2ForCausalLM" 매칭 → Qwen2ForCausalLM 선택
      2. 매칭 실패 시 hf_config.model_type(소문자)로 TYPE_TO_ARCH 조회
         예: "qwen2" → "Qwen2ForCausalLM" → Qwen2ForCausalLM 선택
      3. 두 방법 모두 실패 시 ValueError 발생

    실행 컨텍스트:
      ModelManager._load_model() 내에서 CPU에서 실행 (모델 인스턴스화 = CPU 메모리 할당).

    호출 체인:
      ModelManager._load_model() → [이 함수] → SUPPORTED_MODELS[arch_name](hf_config)
    """
    architectures = getattr(hf_config, "architectures", None) or []
    # [한국어] HF config의 architectures 리스트 추출.
    # 없으면 None → "or []"로 빈 리스트로 대체.
    # 예: ["Qwen2ForCausalLM"] 또는 ["GPT2LMHeadModel"]
    model_type = getattr(hf_config, "model_type", "").lower()
    # [한국어] HF config의 model_type 소문자 추출.
    # 없으면 "" (빈 문자열). 소문자 변환으로 TYPE_TO_ARCH 키와 대소문자 통일.
    # 예: "qwen2", "opt", "gpt2"

    arch_name = None  # [한국어] 최종 결정된 아키텍처 이름 (SUPPORTED_MODELS의 키)
    for arch in architectures:
        # [한국어] architectures 리스트의 각 아키텍처 이름을 순서대로 탐색
        if arch in SUPPORTED_MODELS:
            # [한국어] SUPPORTED_MODELS에 매칭되는 키가 있으면 즉시 선택
            arch_name = arch
            break  # [한국어] 첫 매칭 즉시 탐색 종료 (리스트 첫 번째 지원 아키텍처 사용)
    if arch_name is None and model_type in TYPE_TO_ARCH:
        # [한국어] architectures 탐색 실패(빈 리스트 또는 미지원) 시 model_type 폴백
        arch_name = TYPE_TO_ARCH[model_type]
        # [한국어] model_type 문자열 → 아키텍처 이름 변환
    if arch_name is None:
        # [한국어] 두 방법 모두 실패 시 지원하지 않는 모델 에러
        raise ValueError(
            f"Unsupported model: model_type={model_type!r}, "
            f"architectures={architectures}"
            # [한국어] 어떤 값이 문제인지 명확히 표시 — 사용자가 SUPPORTED_MODELS에 모델 추가할 때 참고
        )

    return SUPPORTED_MODELS[arch_name](hf_config)
    # [한국어] 결정된 아키텍처에 해당하는 모델 클래스를 hf_config로 인스턴스화.
    # 예: SUPPORTED_MODELS["Qwen2ForCausalLM"](hf_config) → Qwen2ForCausalLM(hf_config)
    # 반환 시 모델 파라미터는 랜덤 초기화 상태 — 가중치 로드는 load_model()에서 별도 수행.
