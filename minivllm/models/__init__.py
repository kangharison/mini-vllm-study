"""
[한국어 설명] minivllm.models 패키지 공개 API (models/__init__.py)

=== 파일의 역할 ===
이 파일은 minivllm.models 패키지의 공개 API를 정의하고 재수출(re-export)한다.
외부 코드가 `from minivllm.models import GPT2ForCausalLM` 형태로 접근할 수 있도록
하위 모듈의 핵심 클래스를 한 곳에 모아 노출한다.
패키지 진입점이므로 비즈니스 로직은 포함하지 않는다.

=== 전체 아키텍처에서의 위치 ===
minivllm.models 패키지의 최상위 인터페이스.
외부(engine/, sampling/, 테스트 등)가 모델 클래스를 참조할 때 이 파일을 통해 접근.

의존 방향:
  engine/ → minivllm.models → [qwen2, qwen3, opt, gpt2, manager, registry]

=== 타 모듈과의 연결 ===
이 파일에서 재수출하는 심볼:
  - Qwen2ForCausalLM : Qwen2/Qwen2.5 인과 언어 모델
  - Qwen3ForCausalLM : Qwen3 인과 언어 모델 (QK-Norm 포함)
  - OPTForCausalLM   : Meta OPT 인과 언어 모델
  - GPT2ForCausalLM  : OpenAI GPT-2 인과 언어 모델
  - ModelManager     : 모델 로드/생명주기 관리 클래스
  - create_model     : HF config → 모델 인스턴스 팩토리 함수

=== 주요 함수/구조체 요약 ===
  __all__: 패키지 공개 API 목록 — `from minivllm.models import *` 시 이 심볼들만 노출
"""

from minivllm.models.gpt2 import GPT2ForCausalLM
# [한국어] GPT-2 인과 언어 모델 재수출.
# 외부에서 `from minivllm.models import GPT2ForCausalLM` 으로 접근 가능.
from minivllm.models.manager import ModelManager
# [한국어] 모델 로드/생명주기 관리 클래스 재수출.
# engine/ 에서 ModelManager를 minivllm.models에서 직접 import 가능.
from minivllm.models.opt import OPTForCausalLM
# [한국어] Meta OPT 인과 언어 모델 재수출.
from minivllm.models.qwen2 import Qwen2ForCausalLM
# [한국어] Qwen2/Qwen2.5 인과 언어 모델 재수출.
from minivllm.models.qwen3 import Qwen3ForCausalLM
# [한국어] Qwen3 인과 언어 모델 재수출 (QK-Norm 포함).
from minivllm.models.registry import create_model
# [한국어] HF config → 모델 인스턴스 팩토리 함수 재수출.
# 외부에서 `from minivllm.models import create_model` 으로 사용 가능.

__all__ = [
    "Qwen2ForCausalLM",  # [한국어] Qwen2/Qwen2.5 모델 공개
    "Qwen3ForCausalLM",  # [한국어] Qwen3 모델 공개 (QK-Norm)
    "OPTForCausalLM",    # [한국어] Meta OPT 모델 공개
    "GPT2ForCausalLM",   # [한국어] GPT-2 모델 공개
    "ModelManager",      # [한국어] 모델 매니저 공개
    "create_model",      # [한국어] 모델 팩토리 함수 공개
]
# [한국어] __all__: `from minivllm.models import *` 실행 시 노출되는 심볼 목록.
# 패키지 사용자에게 공식 지원 인터페이스를 명시하는 역할.
# 내부 구현 세부사항(layers/, qwen_base.py 등)은 포함하지 않음.
