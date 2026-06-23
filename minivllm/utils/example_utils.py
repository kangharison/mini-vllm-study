# [한국어] 예제 스크립트 공통 유틸리티 (example_utils.py)
#
# === 파일의 역할 ===
# 이 파일은 `examples/` 디렉토리의 예제 스크립트들이 공통으로 사용하는
# 헬퍼 함수와 기본 프롬프트 목록을 제공한다. 주로 HuggingFace tokenizer의
# 채팅 템플릿(chat template)을 원시 프롬프트 문자열에 자동 적용하는 기능을 담당한다.
# 채팅 템플릿이 없는 모델(GPT-2 등)에는 원본 프롬프트를 그대로 반환해
# 예제 코드를 단순하게 유지한다.
#
# === 전체 아키텍처에서의 위치 ===
# 시스템 계층 최상위 사용자 인터페이스 레이어 — 추론 엔진 외부에서 호출.
# 호출 체인:
#   examples/run_xxx.py
#     → format_prompts_with_chat_template(tokenizer, raw_prompts)
#     → LLM.generate(formatted_prompts, SamplingParams)
# 실행 컨텍스트: 단일 프로세스 사용자 스크립트. 추론 엔진 초기화 전에 호출됨.
#
# === 타 모듈과의 연결 ===
# 의존하는 모듈:
#   - minivllm.utils.logger_utils.get_logger : 채팅 템플릿 적용 상태 로깅
# 이 파일에 의존하는 모듈:
#   - examples/ 하위 스크립트들
# 공유 자료구조: 없음. 상태를 갖지 않는 순수 함수 모음.
#
# === 주요 함수/구조체 요약 ===
# DEFAULT_PROMPTS              : 예제 실행 시 기본으로 사용하는 프롬프트 5개 목록
# format_prompts_with_chat_template() : tokenizer의 chat_template 적용; 없으면 원본 반환

"""Shared utilities for mini-vLLM example scripts."""

from minivllm.utils.logger_utils import get_logger  # [한국어] 채팅 템플릿 적용 여부 등 상태 로깅용

logger = get_logger(__name__)  # [한국어] example_utils 모듈 전용 로거; Rank 0 메인 프로세스 출력

# [한국어] 예제 스크립트에서 모델 동작을 확인할 때 기본으로 사용하는 프롬프트 목록.
# 설정자: 이 파일 정의 시 고정 (변경 불가 상수).
# 읽는 자: examples/ 하위 스크립트 — DEFAULT_PROMPTS를 임포트해 llm.generate()에 전달.
# 값 범위: 영어 일상 대화 / 지식 질문 / 유머 요청 5종.
# 동기화: 읽기 전용 전역 리스트 — 수정하지 않으므로 락 불필요.
DEFAULT_PROMPTS = [
    "Hello, who are you?",              # [한국어] 자기 소개 요청
    "What is your name?",              # [한국어] 이름 질문
    "Where are you from?",             # [한국어] 출신 질문
    "Where is the capital of France?", # [한국어] 사실 지식 질문 (파리)
    "Tell me a joke.",                 # [한국어] 유머 생성 요청
]


def format_prompts_with_chat_template(
    tokenizer: object,
    prompts: list[str],
) -> list[str]:
    """Format prompts using the tokenizer's chat template if available.

    Args:
        tokenizer: Tokenizer with optional chat_template attribute.
        prompts: List of raw prompt strings.

    Returns:
        Formatted prompts with chat template applied, or original prompts
        if no chat template is available.
    """
    # [한국어]
    # format_prompts_with_chat_template - 채팅 템플릿 자동 적용 함수
    #
    # @tokenizer: HuggingFace PreTrainedTokenizer 또는 호환 객체.
    #             chat_template 속성(Jinja2 템플릿 문자열)과
    #             apply_chat_template() 메서드가 있으면 채팅 형식으로 변환.
    # @prompts:   원시 사용자 프롬프트 문자열 리스트 (예: ["Hello, who are you?"])
    # @return:    채팅 템플릿이 적용된 형식화된 프롬프트 리스트.
    #             템플릿 없거나 실패 시 원본 리스트 그대로 반환.
    #
    # 동작 과정:
    # 1) tokenizer.chat_template 속성 존재 확인
    # 2) tokenizer.apply_chat_template() 메서드 존재 확인
    # 3) 각 프롬프트를 {"role": "user", "content": prompt} 메시지로 래핑
    # 4) apply_chat_template()으로 토크나이저 형식 문자열 생성
    # 5) 실패 시 원본 프롬프트 반환 (안전 폴백)
    #
    # 실행 컨텍스트: 단일 프로세스. 추론 엔진 forward() 외부에서 전처리 단계로 호출.
    # caller: examples/ 스크립트의 main() 함수
    # callee: tokenizer.apply_chat_template() (HuggingFace transformers)
    #
    # 호출 체인:
    #   examples/run_xxx.py → [이 함수] → tokenizer.apply_chat_template()

    # [한국어] tokenizer.chat_template 속성이 None이거나 없으면 채팅 템플릿 미지원 모델
    # GPT-2, OPT 등 구형 모델은 chat_template이 없어 원본 프롬프트를 그대로 사용
    if not getattr(tokenizer, "chat_template", None):
        logger.info("Chat template not available, using raw prompts.")
        return prompts  # [한국어] 원본 프롬프트 그대로 반환

    # [한국어] apply_chat_template() 메서드 존재 확인 — 일부 커스텀 토크나이저는 없을 수 있음
    if not hasattr(tokenizer, "apply_chat_template"):
        logger.info("Chat template not available, using raw prompts.")
        return prompts  # [한국어] 메서드 없으면 원본 반환

    logger.info("Applying chat template to prompts...")  # [한국어] 채팅 템플릿 적용 시작 알림
    formatted_prompts: list[str] = []  # [한국어] 형식화된 프롬프트 누적 리스트
    try:
        for prompt in prompts:  # [한국어] 각 원시 프롬프트를 채팅 메시지 형식으로 변환
            # [한국어] OpenAI 채팅 형식: [{"role": "user", "content": "..."}]
            # LLM은 이 형식으로 사용자와 어시스턴트 역할을 구분
            messages = [{"role": "user", "content": prompt}]
            # [한국어] apply_chat_template: messages → 모델 입력 문자열 변환
            # tokenize=False: 토큰 ID 대신 문자열 반환 (LLM.generate()가 내부 토크나이즈)
            # add_generation_prompt=True: 어시스턴트 응답 시작을 알리는 토큰 추가 (예: <|im_start|>assistant)
            formatted = tokenizer.apply_chat_template(
                messages,
                tokenize=False,                # [한국어] 문자열 형태로 반환 (토큰화 X)
                add_generation_prompt=True,    # [한국어] 어시스턴트 답변 유도 프롬프트 추가
            )
            formatted_prompts.append(formatted)  # [한국어] 형식화된 프롬프트 누적
    except Exception as e:
        # [한국어] 템플릿 적용 중 예외 발생 — 경고 후 안전하게 원본 반환
        # Jinja2 템플릿 오류, 인코딩 문제 등 예상치 못한 실패 처리
        logger.warning("Failed to apply chat template (%s), using raw prompts.", e)
        return prompts  # [한국어] 실패 시 원본 프롬프트 폴백

    return formatted_prompts  # [한국어] 채팅 템플릿 적용 완료된 프롬프트 리스트 반환
