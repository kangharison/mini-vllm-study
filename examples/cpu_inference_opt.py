"""
Example of running LLM inference on CPU using mini-vLLM.

This script demonstrates how to:
1. Force execution on CPU by hiding GPU devices
2. Use the LLM high-level API with Config for simplified inference
3. Format prompts with chat template support
4. Run batch inference with progress tracking

Usage:
    python examples/cpu_inference_opt.py
    python examples/cpu_inference_opt.py --model /path/to/model
    python examples/cpu_inference_opt.py --model qwen3
"""

# [한국어 설명] CPU 전용 OPT/Qwen 모델 추론 예제 (examples/cpu_inference_opt.py)
#
# === 파일의 역할 ===
# 이 파일은 GPU/NPU 없이 CPU만으로 mini-vLLM 추론을 실행하는 방법을 보여주는
# 예제 스크립트다. CUDA_VISIBLE_DEVICES=""를 설정해 GPU 디바이스를 숨기고
# MINIVLLM_DEVICE=cpu로 강제 전환한다. 또한 chat template(챗 포맷) 지원 여부에
# 따라 프롬프트를 자동으로 포맷팅하고, 반복 생성 문제를 완화하는 후처리 함수를
# 포함하며, 결과를 박스 형식으로 출력하는 포맷팅 유틸도 제공한다.
#
# === 전체 아키텍처에서의 위치 ===
# 실행 흐름:
#   main() → resolve_model() → run_inference()
#     → Config/LLM 초기화 → format_prompts_with_chat_template()
#     → llm.generate(formatted_prompts, sampling_params)
#     → deduplicate_text() → format_output_box() → 출력
# 이 파일은 사용자 인터페이스 계층에 위치한다.
# 실행 컨텍스트: Rank 0 단일 프로세스, CPU 디바이스.
#
# === 타 모듈과의 연결 ===
# 의존:
#   - minivllm.LLM (llm.py): 고수준 추론 진입점.
#   - minivllm.SamplingParams (sampling_params.py): 샘플링 파라미터.
#   - minivllm.config.Config (config.py): 엔진 설정.
#   - minivllm.utils.example_utils.format_prompts_with_chat_template:
#     토크나이저가 chat template을 지원하면 apply_chat_template()으로 변환,
#     없으면 원본 프롬프트 그대로 반환.
#   - minivllm.utils.logger_utils.get_logger: 모듈별 Python logging.Logger 반환.
# 데이터 흐름:
#   prompts(list[str]) → (chat template) → formatted_prompts → llm.generate()
#   → outputs → deduplicate_text() → format_output_box() → stdout
#
# === 주요 함수/구조체 요약 ===
# resolve_model(name_or_path): 단축명 또는 경로를 실제 모델 경로로 변환.
# deduplicate_text(text, max_repeat): 반복 줄을 최대 max_repeat회로 제한.
# wrap_text(text, width): 텍스트를 지정 너비로 줄바꿈.
# format_output_box(prompt, output, index, token_count): 박스 형식 출력 포맷팅.
# run_inference(model_path): 전체 추론 파이프라인 실행.
# main(): CLI 진입점.

import argparse         # [한국어] CLI 인수 파싱
import os               # [한국어] 환경변수 설정 (CUDA_VISIBLE_DEVICES 등 디바이스 숨기기)
import sys              # [한국어] 프로세스 종료 코드 전달
from pathlib import Path  # [한국어] 로컬 모델 디렉토리 존재 여부 확인
from time import perf_counter  # [한국어] 고정밀 시간 측정

# Force CPU execution by hiding other devices (must be done before importing torch)
os.environ["CUDA_VISIBLE_DEVICES"] = ""
# [한국어] CUDA_VISIBLE_DEVICES를 빈 문자열로 설정 → PyTorch가 GPU를 전혀 인식하지 못하게 함.
# 반드시 torch 임포트 이전에 설정해야 한다. torch.cuda.is_available()이 False를 반환하게 됨.
os.environ["ASCEND_RT_VISIBLE_DEVICES"] = ""
# [한국어] Ascend NPU 런타임의 가시 디바이스 목록을 비워 NPU도 숨김.
os.environ["XPU_VISIBLE_DEVICES"] = ""
# [한국어] Intel XPU(GPU) 가시 디바이스 목록을 비움.
os.environ["MINIVLLM_DEVICE"] = "cpu"
# [한국어] mini-vLLM 디바이스 선택 환경변수를 "cpu"로 명시 설정.
# minivllm/utils/device.py에서 이 값을 읽어 백엔드를 결정한다.

from minivllm import LLM, SamplingParams   # [한국어] 고수준 추론 API
from minivllm.config import Config         # [한국어] 엔진 설정 데이터 클래스
from minivllm.utils.example_utils import format_prompts_with_chat_template
# [한국어] 토크나이저의 chat_template 속성을 활용해 프롬프트를 포맷팅하는 유틸 함수.
# Qwen3, Qwen2 같은 instruction-tuned 모델은 특정 채팅 포맷을 요구한다.
from minivllm.utils.logger_utils import get_logger
# [한국어] 모듈별 logging.Logger를 생성·반환하는 유틸. 표준 print 대신 레벨별 로깅 사용.

logger = get_logger(__name__)
# [한국어] 이 모듈(__name__ == "__main__" 또는 모듈명)에 대한 Logger 생성.
# logger.info(), logger.error() 등으로 레벨별 로그 출력.

# [한국어] 단축명 → HuggingFace Hub 모델 ID 매핑.
# --model 옵션으로 단축명을 입력하면 resolve_model()이 실제 경로로 변환한다.
_MODEL_PATHS: dict[str, str] = {
    "opt": "facebook/opt-125m",     # [한국어] OPT-125M: 소형 causal LM, CPU 테스트 기본값
    "qwen": "Qwen/Qwen3-0.6B",     # [한국어] Qwen3-0.6B: Qwen3 시리즈 최소 모델
    "qwen3": "Qwen/Qwen3-0.6B",    # [한국어] "qwen3" 단축명도 동일 모델로 매핑
    "qwen3-1.7b": "Qwen/Qwen3-1.7B",  # [한국어] Qwen3-1.7B: 중형 모델
    "qwen3-4b": "Qwen/Qwen3-4B",   # [한국어] Qwen3-4B: 대형 모델, CPU에서 느림
}


# [한국어]
# resolve_model - 모델 단축명 또는 경로를 실제 모델 경로로 변환한다.
#
# @name_or_path: "opt", "qwen3" 같은 단축명, 로컬 디렉토리 경로, 또는 HuggingFace Hub ID.
# @return: 변환된 모델 경로 문자열.
#
# 변환 우선순위:
#   1. _MODEL_PATHS에 있는 단축명 → Hub ID로 변환.
#   2. 로컬 디렉토리이면 그대로 반환.
#   3. 위 두 가지도 아니면 입력값 그대로 반환 (Hub ID로 간주).
#
# 호출 체인: main() → resolve_model() → (반환값을) run_inference()에 전달
def resolve_model(name_or_path: str) -> str:
    if name_or_path in _MODEL_PATHS:
        # [한국어] 입력이 알려진 단축명이면 대응하는 Hub ID를 반환
        return _MODEL_PATHS[name_or_path]
    if Path(name_or_path).is_dir():
        # [한국어] 로컬 파일시스템에 해당 디렉토리가 존재하면 그대로 반환
        return name_or_path
    return name_or_path  # [한국어] 그 외는 Hub ID로 간주하고 그대로 반환


# [한국어] 추론에 사용할 5개 프롬프트 목록.
# run_inference()에서 format_prompts_with_chat_template()을 통해
# 모델의 chat template에 맞게 변환될 수 있다.
prompts = [
    "Hello, who are you?",            # [한국어] 자기 소개 질의
    "What is your name?",             # [한국어] 이름 질의
    "Where are you from?",            # [한국어] 출신 질의
    "Where is the capital of France?",   # [한국어] 사실 정보 질의
    "Tell me a joke.",                # [한국어] 창의적 생성 질의
]


# [한국어]
# deduplicate_text - 생성된 텍스트에서 동일 줄이 max_repeat회를 초과해 반복되는
#                   경우 초과분을 제거한다.
#
# @text: 생성 완료된 텍스트 문자열.
# @max_repeat: 동일 줄의 최대 허용 반복 횟수. 기본값=3.
# @return: 반복 제거 후 텍스트. 모든 줄이 빈 줄이면 원본 text 반환.
#
# 배경: 언어 모델은 특히 temperature가 낮을 때 동일 문구를 무한 반복하는
# "반복 함정(repetition trap)"에 빠질 수 있다. 이 함수는 간단한 빈도 카운팅으로
# 최악의 반복 패턴을 완화한다. 완전한 해결책은 아니며, 샘플링 단계의
# repetition_penalty 파라미터가 보다 근본적인 해결책이다.
#
# 실행 컨텍스트: 추론 완료 후 후처리 단계. 단일 스레드, CPU.
#
# 호출 체인: run_inference() → (각 output에 대해) deduplicate_text(output["text"])
def deduplicate_text(text: str, max_repeat: int = 3) -> str:
    """Remove excessive repetition from generated text."""
    lines = text.split("\n")    # [한국어] 텍스트를 줄 단위로 분리
    seen = {}                   # [한국어] 줄 내용 → 현재까지의 등장 횟수 딕셔너리
    result = []                 # [한국어] 필터링 후 유지할 줄들의 리스트

    for line in lines:
        # [한국어] 각 줄에 대해 등장 횟수를 확인하고 max_repeat 이하인 경우만 유지
        line_stripped = line.strip()  # [한국어] 앞뒤 공백 제거 후 비교 (들여쓰기 차이 무시)
        if not line_stripped:
            # [한국어] 빈 줄은 카운트에 포함하지 않고 건너뜀
            continue
        count = seen.get(line_stripped, 0)  # [한국어] 현재 등장 횟수, 처음이면 0
        if count < max_repeat:
            # [한국어] 아직 max_repeat 미만이면 결과에 추가하고 카운트 증가
            result.append(line)
            seen[line_stripped] = count + 1

    return "\n".join(result) if result else text
    # [한국어] 유지된 줄들을 개행으로 합쳐 반환. 모든 줄이 빈 줄이었으면 원본 반환.


# [한국어]
# wrap_text - 텍스트를 지정 너비(width)에 맞게 여러 줄로 나눈다.
#
# @text: 줄바꿈할 텍스트 문자열.
# @width: 각 줄의 최대 문자 수.
# @return: 줄바꿈된 문자열 리스트.
#
# 동작: 공백으로 단어를 분리한 뒤, 현재 줄에 다음 단어를 추가하면
# width를 초과하는 경우 새 줄을 시작한다. 단어 경계에서만 줄바꿈하므로
# 단어가 중간에 잘리지 않는다.
#
# 호출 체인: format_output_box() → wrap_text(output_clean, CONTENT_WIDTH - 2)
def wrap_text(text: str, width: int) -> list[str]:
    """Wrap text into multiple lines of specified width."""
    words = text.split()     # [한국어] 공백으로 텍스트를 단어 목록으로 분리
    lines = []               # [한국어] 완성된 줄 목록
    current_line = []        # [한국어] 현재 줄에 쌓이는 단어 목록
    current_length = 0       # [한국어] 현재 줄의 문자 수 합계 (공백 제외)

    for word in words:
        # [한국어] 각 단어를 처리: 현재 줄에 추가 가능하면 추가, 아니면 새 줄 시작
        word_len = len(word)  # [한국어] 현재 단어의 문자 수
        if current_length + word_len + len(current_line) <= width:
            # [한국어] 현재 줄 문자 수 + 단어 길이 + 공백 수(단어 사이)가 width 이하면 추가.
            # len(current_line)은 단어 사이 공백 수 (단어가 n개면 공백이 n-1개이지만
            # 다음 단어를 추가할 때 공백 1개가 추가되므로 현재 단어 수를 사용).
            current_line.append(word)
            current_length += word_len
        else:
            # [한국어] width를 초과하면 현재 줄을 확정하고 새 줄에서 다시 시작
            if current_line:
                lines.append(" ".join(current_line))  # [한국어] 현재 줄 확정해 목록에 추가
            current_line = [word]    # [한국어] 새 줄을 현재 단어로 초기화
            current_length = word_len  # [한국어] 새 줄의 문자 수를 현재 단어 길이로 초기화

    if current_line:
        lines.append(" ".join(current_line))  # [한국어] 마지막 줄 추가

    return lines if lines else [text[:width]]
    # [한국어] 단어가 없거나 하나인 경우 원본 텍스트를 width까지 자른 단일 줄 반환


# [한국어]
# format_output_box - 프롬프트와 생성 출력을 박스(box) 형식으로 포맷팅한 문자열을 반환한다.
#
# @prompt: 입력 프롬프트 문자열.
# @output: 생성된 출력 텍스트 문자열.
# @index: 배치 내 프롬프트 인덱스 (박스 헤더에 표시).
# @token_count: 생성된 토큰 수. 0이면 토큰 정보 행을 생략.
# @return: 유니코드 박스 그림으로 포맷된 문자열.
#
# 박스 구조:
#   ┌─────...─────┐
#   │ [i] Prompt: <프롬프트> │
#   ├─────...─────┤
#   │                    │
#   │  <줄바꿈된 출력 텍스트> │
#   ...
#   │                    │
#   │ Tokens: N          │   (token_count > 0인 경우)
#   └─────...─────┘
#
# 최대 10줄 출력 후 "... (N more lines)" 메시지로 생략.
#
# 호출 체인: run_inference() → format_output_box(original_prompt, output_text, idx, token_count)
def format_output_box(
    prompt: str, output: str, index: int, token_count: int = 0
) -> str:
    """Format a single prompt-output pair in a nice box."""
    WIDTH = 76          # [한국어] 박스 전체 너비 (내부 콘텐츠 + 테두리 문자 포함)
    CONTENT_WIDTH = WIDTH - 4
    # [한국어] 실제 콘텐츠 너비. WIDTH - 4: 좌우 테두리("│ "와 " │") 각 2자씩 제외.

    lines = [
        f"┌{'─' * WIDTH}┐",
        # [한국어] 박스 상단 테두리: ┌ + ─ × WIDTH + ┐
        f"│ [{index}] Prompt: {prompt[: CONTENT_WIDTH - 12]:<{CONTENT_WIDTH - 12}} │",
        # [한국어] 프롬프트 행: "[인덱스] Prompt: <프롬프트>" 형식.
        # CONTENT_WIDTH - 12: "[N] Prompt: " 접두사(12자) 이후 남은 너비.
        # :<{CONTENT_WIDTH - 12}: 남은 너비만큼 왼쪽 정렬 패딩.
        f"├{'─' * WIDTH}┤",
        # [한국어] 프롬프트와 출력 구분선: ├ + ─ × WIDTH + ┤
        f"│{' ' * CONTENT_WIDTH} │",
        # [한국어] 빈 여백 행 (시각적 여유)
    ]

    output_clean = output.strip().replace("\n", " ")
    # [한국어] 출력 텍스트 정리: 앞뒤 공백 제거, 개행을 공백으로 대체 (박스 내 단일 라인 흐름)
    wrapped_lines = wrap_text(output_clean, CONTENT_WIDTH - 2)
    # [한국어] CONTENT_WIDTH - 2: 좌우 여백(" "각 1자) 제외 너비로 줄바꿈

    for wrapped in wrapped_lines[:10]:
        # [한국어] 최대 10줄만 출력. 초과분은 아래에서 생략 메시지로 처리.
        lines.append(f"│  {wrapped:<{CONTENT_WIDTH - 2}} │")
        # [한국어] "│  <텍스트(왼쪽정렬)> │" 형식으로 각 줄 추가

    if len(wrapped_lines) > 10:
        # [한국어] 11줄 이상이면 생략 메시지 추가
        lines.append(
            f"│  ... ({len(wrapped_lines) - 10} more lines) {' ' * (CONTENT_WIDTH - 25)} │"
        )
        # [한국어] "... (N more lines)" 후 여백으로 CONTENT_WIDTH 맞춤

    lines.append(f"│{' ' * CONTENT_WIDTH} │")  # [한국어] 하단 여백 행

    if token_count > 0:
        # [한국어] 토큰 수가 0보다 크면 토큰 정보 행 추가
        token_info = f"Tokens: {token_count}"
        lines.append(f"│ {token_info:<{CONTENT_WIDTH}} │")
        # [한국어] "Tokens: N" 왼쪽 정렬로 출력

    lines.append(f"└{'─' * WIDTH}┘")
    # [한국어] 박스 하단 테두리: └ + ─ × WIDTH + ┘

    return "\n".join(lines)  # [한국어] 모든 행을 개행으로 연결해 단일 문자열 반환


# [한국어]
# run_inference - 전체 CPU 추론 파이프라인을 실행한다.
#
# @model_path: 모델의 HuggingFace Hub ID 또는 로컬 경로. 비어 있으면 OPT-125M 사용.
# @return: 없음 (None). 결과를 stdout에 직접 출력.
#
# 실행 단계:
#   1. Config 생성 (device_memory_utilization=0.9, dtype=float32, CPU).
#   2. LLM 엔진 초기화 (토크나이저 로드, 모델 가중치 로드).
#   3. format_prompts_with_chat_template()로 프롬프트를 모델 chat template에 맞게 포맷팅.
#   4. llm.generate()로 배치 추론 실행. 경과 시간 측정.
#   5. 처리량 요약과 각 프롬프트별 박스 형식 결과 출력.
#   6. `del llm`으로 메모리 해제.
#
# 실행 컨텍스트: Rank 0 단일 프로세스, CPU 디바이스. 멀티스레딩은 PyTorch 내부에서
# 처리 (torch.set_num_threads 기본값 = 시스템 CPU 코어 수).
#
# 호출 체인: main() → run_inference(model_path)
def run_inference(model_path: str = "") -> None:
    """Run the inference pipeline."""
    if not model_path:
        # [한국어] 모델 경로가 비어 있으면 기본값인 OPT-125M을 사용.
        # main()에서 항상 값을 전달하므로 실제로는 잘 실행되지 않는 분기.
        model_path = _MODEL_PATHS["opt"]
    config = Config(
        model=model_path,                  # [한국어] 모델 경로
        max_num_seqs=8,                    # [한국어] 최대 동시 처리 시퀀스 수
        max_model_len=1024,                # [한국어] 최대 컨텍스트 길이 (CPU에서는 크게 잡아도 됨)
        enforce_eager=True,                # [한국어] CUDA Graph 비활성화 (CPU는 해당 없음)
        trust_remote_code=True,            # [한국어] Hub 커스텀 코드 허용
        device_memory_utilization=0.9,     # [한국어] 메모리 사용률. CPU 모드에서는 RAM 사용률.
        dtype="float32",                   # [한국어] CPU에서는 float32 필수 (float16 미지원)
    )

    sampling_params = SamplingParams(
        temperature=0.6,    # [한국어] 샘플링 온도. 0.6은 품질/다양성 균형점.
        top_p=0.95,         # [한국어] Nucleus sampling: 누적 확률 상위 95% 토큰만 후보.
        top_k=40,           # [한국어] Top-k: 확률 상위 40개 토큰만 후보.
        max_tokens=50,      # [한국어] 최대 생성 토큰 수. CPU에서 빠른 실행을 위해 50으로 제한.
    )

    start_time = perf_counter()  # [한국어] 전체 실행 시작 시각 기록 (초기화 포함)

    logger.info("Starting CPU inference with mini-vLLM")
    # [한국어] 추론 시작 로그. logging 레벨이 INFO 이상이어야 출력됨.
    logger.info("Model: %s", config.model)
    # [한국어] 사용 모델 경로 로그 (%s 포맷으로 문자열 바인딩)
    logger.info(
        "Configuration: max_seqs=%d, max_tokens=%d",
        config.max_num_seqs,
        sampling_params.max_tokens,
    )
    # [한국어] 주요 설정값 로그 출력

    # Initialize LLM engine
    logger.info("Initializing LLM engine...")
    # [한국어] LLM 초기화 시작 로그
    llm = LLM(config)
    # [한국어] LLM 엔진 초기화: 토크나이저 로드, 모델 가중치 CPU로 로드,
    # KV 캐시 블록 풀 메모리 할당. CPU에서는 VRAM 대신 RAM 사용.
    logger.info("LLM engine initialized successfully.")
    # [한국어] 초기화 완료 로그

    # Prepare prompts with optional chat template
    formatted_prompts = format_prompts_with_chat_template(llm.tokenizer, prompts)
    # [한국어] 토크나이저의 chat_template 속성을 확인해 지원하면 apply_chat_template()으로
    # 프롬프트를 채팅 포맷으로 변환. OPT는 chat template 없음 → 원본 그대로.
    # Qwen3 같은 instruction-tuned 모델은 "<|im_start|>user\n..." 형식으로 변환됨.

    if formatted_prompts:
        # [한국어] 포맷팅된 프롬프트가 있으면 첫 번째 항목을 로그로 확인
        logger.info("First prompt: %r", formatted_prompts[0])
        # [한국어] %r: repr() 형식으로 이스케이프 문자 포함 표시 (chat template 구조 확인용)

    # Run inference
    logger.info("Generating completions for %d prompts...", len(formatted_prompts))
    # [한국어] 추론 시작 로그. 처리할 프롬프트 수 명시.
    inference_start = perf_counter()  # [한국어] 추론 단계만의 시작 시각 (초기화 제외)
    outputs = llm.generate(formatted_prompts, sampling_params, use_tqdm=True)
    # [한국어] 배치 추론 실행. use_tqdm=True로 Decode 루프 진행 표시줄 활성화.
    # 내부: Scheduler → 전체 프롬프트 Prefill → 각 시퀀스 Decode(토큰 1개씩) → 완료.
    inference_time = perf_counter() - inference_start
    # [한국어] 추론 단계 경과 시간 (초기화 제외)
    total_time = perf_counter() - start_time
    # [한국어] 전체 경과 시간 (초기화 포함)

    total_tokens = sum(len(output["token_ids"]) for output in outputs)
    # [한국어] 전체 배치에서 생성된 토큰 수 합계

    # Print summary
    print("\n" + "=" * 80)  # [한국어] 구분선
    print("              INFERENCE RESULTS (CPU)")
    print("=" * 80)
    print(f"Model:        {config.model}")         # [한국어] 사용 모델
    print("Device:       CPU")                     # [한국어] 실행 디바이스
    print(f"Prompts:      {len(prompts)}")          # [한국어] 원본 프롬프트 수
    print(f"Inference:    {inference_time:.2f}s")  # [한국어] 순수 추론 시간 (초)
    print(f"Total time:   {total_time:.2f}s")      # [한국어] 초기화 포함 전체 시간
    print(f"Tokens:       {total_tokens}")          # [한국어] 총 생성 토큰 수
    print(f"Throughput:   {total_tokens / inference_time:.1f} tokens/s")
    # [한국어] 추론 시간 기준 처리량 (tok/s)
    print("=" * 80 + "\n")

    # Print detailed results
    for idx, (formatted_prompt, output) in enumerate(
        zip(formatted_prompts, outputs, strict=False)
    ):
        # [한국어] 포맷된 프롬프트와 출력을 인덱스와 함께 순회
        original_prompt = prompts[idx] if idx < len(prompts) else formatted_prompt
        # [한국어] 출력 박스에는 chat template 적용 전 원본 프롬프트를 표시.
        # idx가 범위를 벗어나면 (격리된 경우) 포맷된 프롬프트 사용.
        output_text = deduplicate_text(output["text"])
        # [한국어] 생성 텍스트에서 반복 줄 제거 (후처리)
        token_count = len(output["token_ids"])
        # [한국어] 이 프롬프트에서 생성된 토큰 수

        print(format_output_box(original_prompt, output_text, idx, token_count))
        # [한국어] 박스 형식으로 포맷된 결과 출력
        print()  # [한국어] 박스 사이 빈 줄 구분

    print("=" * 80)  # [한국어] 마무리 구분선
    logger.info("Inference completed successfully.")
    # [한국어] 추론 완료 로그


# [한국어]
# main - CLI 진입점. 인수 파싱 → 모델 경로 해석 → run_inference() 실행.
#
# @return: 성공 시 0, 설정 오류 시 1, 중단 시 1, 예기치 못한 오류 시 1.
#
# 에러 처리 전략:
#   - ValueError: Config 검증 실패 (잘못된 dtype, TP 크기 등). 설정 오류 메시지 출력.
#   - KeyboardInterrupt: Ctrl+C 인터럽트. 사용자 중단 메시지 출력.
#   - Exception: 기타 예외. exc_info=True로 스택 트레이스 포함 출력.
#
# 호출 체인: __main__ → main() → resolve_model() → run_inference()
def main() -> int:
    """Main entry point for the example script."""
    parser = argparse.ArgumentParser(description="CPU Inference Example")
    parser.add_argument(
        "--model",
        default="opt",
        help=f"Model short name ({', '.join(_MODEL_PATHS)}) or path",
        # [한국어] 가능한 단축명 목록을 help 메시지에 포함
    )
    args = parser.parse_args()  # [한국어] CLI 인수 파싱

    model_path = resolve_model(args.model)
    # [한국어] 단축명 → 실제 모델 경로 변환

    try:
        run_inference(model_path)  # [한국어] 전체 추론 파이프라인 실행
        return 0                   # [한국어] 정상 종료 코드

    except ValueError as e:
        # [한국어] Config 검증 실패 (예: 지원하지 않는 dtype, TP 크기 범위 초과 등)
        logger.error("Configuration error: %s", e)
        return 1

    except KeyboardInterrupt:
        # [한국어] Ctrl+C로 사용자가 추론을 중단한 경우. 에러가 아닌 사용자 액션.
        logger.info("Interrupted by user.")
        return 1

    except Exception as e:
        # [한국어] 예기치 못한 모든 예외. exc_info=True로 전체 스택 트레이스 출력.
        logger.error("Unexpected error: %s", e, exc_info=True)
        return 1


if __name__ == "__main__":
    sys.exit(main())  # [한국어] main()의 반환값(0 또는 1)을 프로세스 종료 코드로 전달
