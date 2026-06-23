"""mini-vLLM inference example.

Usage:
    python examples.py
    python examples.py --model qwen --attention-mode buffered
    python examples.py --model /path/to/model --max-tokens 128
"""

# [한국어 설명] mini-vLLM 기본 추론 예제 (examples.py)
#
# === 파일의 역할 ===
# 이 파일은 mini-vLLM의 최상위(루트) 레벨 예제 스크립트로, 사용자가
# 패키지를 처음 접할 때 가장 먼저 실행해보는 진입점이다.
# LLM.generate() 고수준 API를 사용해 복수 프롬프트에 대한 일괄 추론을
# 수행하고, 처리 시간(경과 시간)과 토큰 처리량(tok/s)을 출력한다.
# --attention-mode 옵션으로 "fresh"(기본 FlashAttention) 또는 "buffered"
# (PagedAttention 변형) 어텐션 구현을 선택할 수 있다.
#
# === 전체 아키텍처에서의 위치 ===
# 실행 흐름: examples.py → LLM.generate() [llm.py] → LLMEngine.step() 루프
#   → Scheduler.schedule() → ModelRunner → Attention → Sampler → 텍스트 출력
# 이 파일은 사용자 인터페이스 최상단에 위치하며, 엔진 내부 세부사항을
# 전혀 노출하지 않는다. LLM과 SamplingParams만 알면 사용 가능하다.
# 실행 컨텍스트: Rank 0 메인 프로세스에서 단독 실행.
# tensor_parallel_size=1이므로 멀티프로세스 worker 없음.
#
# === 타 모듈과의 연결 ===
# 의존:
#   - minivllm.LLM (llm.py): LLMEngine을 감싼 고수준 래퍼. generate() 진입점.
#   - minivllm.SamplingParams (sampling_params.py): temperature, top_p, top_k,
#     max_tokens 등 토큰 샘플링 전략을 정의하는 데이터 클래스.
#   - minivllm.config.Config (config.py): 모델 경로, KV 캐시 크기, TP 크기,
#     enforce_eager 등 엔진 전반 설정을 담는 데이터 클래스.
# 데이터 흐름:
#   _PROMPTS(list[str]) → LLM.generate() → outputs(list[dict])
#   outputs[i]["text"]: 생성된 텍스트 / outputs[i]["token_ids"]: 생성 토큰 ID 목록
#
# === 주요 함수/구조체 요약 ===
# main() : argparse로 CLI 인수 파싱 → Config/LLM 초기화 → generate() 호출
#          → 결과/처리량 출력 후 종료 코드 반환.
# _MODELS : 단축 이름(opt, qwen) → HuggingFace 모델 경로 매핑 딕셔너리.
# _PROMPTS: 배치 추론에 사용하는 5개의 짧은 질의 프롬프트 목록.

from __future__ import annotations  # [한국어] Python 3.10 미만 호환을 위한 지연 annotation 평가

import argparse  # [한국어] CLI 인수 파싱 표준 라이브러리
import os        # [한국어] 환경변수 조작(MINIVLLM_DEVICE 등)에 사용
import platform  # [한국어] 운영체제 감지 — macOS(Darwin) 여부를 확인해 MPS 우회
import sys       # [한국어] sys.exit()로 종료 코드 전달, sys.stderr로 오류 출력
import time      # [한국어] perf_counter()로 고정밀 경과 시간 측정
from pathlib import Path  # [한국어] 모델 경로 유효성 확인 및 이름 추출에 사용

if platform.system() == "Darwin" and not os.environ.get("MINIVLLM_DEVICE"):
    # [한국어] macOS(Apple Silicon) 환경에서 MPS(Metal Performance Shaders) 백엔드가
    # 불안정(NaN 발생, 커널 크래시 등)하므로, MINIVLLM_DEVICE가 명시적으로
    # 설정되지 않은 경우 CPU로 강제 전환한다.
    # 이 환경변수는 minivllm/utils/device.py에서 읽혀 백엔드 선택에 반영된다.
    os.environ["MINIVLLM_DEVICE"] = "cpu"  # MPS instability workaround

from minivllm import LLM, SamplingParams   # [한국어] 고수준 추론 진입점과 샘플링 파라미터
from minivllm.config import Config         # [한국어] 엔진 전역 설정 데이터 클래스

# [한국어] 단축 이름 → HuggingFace Hub 모델 ID 매핑.
# --model 옵션으로 "opt" 또는 "qwen"을 지정하면 이 딕셔너리를 통해
# 실제 모델 경로로 변환된다. 키가 없으면 사용자가 입력한 값 그대로 사용.
_MODELS = {
    "opt": "facebook/opt-125m",   # [한국어] OPT-125M: 경량 CPU/GPU 테스트용, float32 권장
    "qwen": "Qwen/Qwen3-0.6B",   # [한국어] Qwen3-0.6B: Qwen3 시리즈 최소 모델
}

# [한국어] 배치 추론에 사용할 5개 프롬프트 목록.
# 서로 다른 유형의 질의(자기 소개, 사실 정보, 농담)를 섞어
# 배치 처리(batch processing)의 동작을 확인할 수 있도록 구성했다.
_PROMPTS = [
    "Hello, who are you?",           # [한국어] 자기 소개 질의
    "What is your name?",            # [한국어] 이름 질의
    "Where are you from?",           # [한국어] 출신 질의
    "Where is the capital of France?",  # [한국어] 사실 정보 질의
    "Tell me a joke.",               # [한국어] 창의적 생성 질의
]


# [한국어]
# main - CLI 진입점. 인수 파싱 → LLM 초기화 → 배치 추론 → 결과 출력.
#
# @return: 성공 시 0, 모델 경로 오류 시 1. sys.exit()에 전달된다.
#
# 이 함수가 전체 예제 스크립트의 실행 흐름을 조율한다:
#   1. argparse로 --model, --dtype, --max-tokens 등 CLI 옵션을 파싱한다.
#   2. _MODELS 딕셔너리로 단축 이름을 모델 경로로 변환하고, 로컬 디렉토리/
#      HuggingFace Hub ID인지 검증한다.
#   3. Config와 LLM을 초기화한다 (토크나이저 로드, KV 캐시 할당 포함).
#   4. llm.generate()를 호출해 _PROMPTS 배치 전체를 Prefill→Decode 루프로 처리한다.
#   5. 각 프롬프트-출력 쌍을 출력하고, 총 토큰 수와 처리량(tok/s)을 보고한다.
#   6. `del llm`으로 GPU/NPU 메모리를 명시적으로 해제한다.
#
# 실행 컨텍스트: Rank 0 메인 프로세스. tensor_parallel_size=1이므로
# worker spawn 없음. 단일 프로세스로 전체 추론 수행.
#
# 호출 체인:
#   __main__ → main() → LLM(Config) → llm.generate(_PROMPTS, SamplingParams)
#           → LLMEngine.step() 루프 → [Scheduler → ModelRunner → Sampler]
def main() -> int:
    p = argparse.ArgumentParser(description="mini-vLLM inference")  # [한국어] ArgumentParser 생성
    p.add_argument("--model", default="opt")  # [한국어] 모델 단축명 또는 절대 경로, 기본값="opt"
    p.add_argument("--dtype", default="float16", choices=["float16", "float32", "auto"])
    # [한국어] 가중치 dtype: float16=GPU 추론 기본, float32=CPU 필수(BFloat16 미지원), auto=모델 기본값
    p.add_argument("--max-tokens", type=int, default=64)
    # [한국어] 시퀀스당 최대 생성 토큰 수. SamplingParams.max_tokens로 전달된다.
    p.add_argument("--temperature", type=float, default=0.7)
    # [한국어] 샘플링 온도. 0.0=greedy(결정론적), 높을수록 무작위성 증가.
    p.add_argument("--max-model-len", type=int, default=512)
    # [한국어] 모델의 최대 컨텍스트 길이(프롬프트+생성 합계). KV 캐시 크기 결정에 사용.
    p.add_argument("--eager", action=argparse.BooleanOptionalAction, default=True)
    # [한국어] True(기본)=enforce_eager=True: CUDA Graph 비활성화, 즉시 실행 모드.
    #          False=enforce_eager=False: Decode 단계 CUDA Graph 캡처/재생 활성화.
    p.add_argument("--attention-mode", default="fresh", choices=["fresh", "buffered"])
    # [한국어] "fresh": 표준 FlashAttention 어텐션 백엔드.
    #          "buffered": use_buffered_page_attention=True, 페이지드 어텐션 변형 사용.
    args = p.parse_args()  # [한국어] sys.argv를 파싱해 Namespace 객체로 반환

    model_path = _MODELS.get(args.model, args.model)
    # [한국어] 단축 이름이면 딕셔너리에서 실제 경로로 변환.
    # 없으면 사용자가 입력한 값(절대 경로 또는 HuggingFace Hub ID) 그대로 사용.

    if not Path(model_path).is_dir() and "/" not in model_path:
        # [한국어] 로컬 디렉토리도 아니고 "/" 슬래시도 없으면 (단순 문자열),
        # 알 수 없는 모델명으로 간주해 에러 출력 후 종료 코드 1 반환.
        # HuggingFace Hub ID("facebook/opt-125m")는 "/"를 포함하므로 통과.
        print(f"Error: model not found: {model_path}", file=sys.stderr)
        return 1

    llm = LLM(
        # [한국어] LLM은 LLMEngine을 상속한 고수준 래퍼.
        # Config를 인수로 받아 내부적으로 토크나이저 로드, KV 캐시 블록 풀 초기화,
        # 모델 가중치 로드, (TP>1이면) worker 프로세스 spawn을 수행한다.
        Config(
            model=model_path,         # [한국어] HuggingFace Hub ID 또는 로컬 모델 디렉토리 경로
            max_num_seqs=8,           # [한국어] 한 번에 동시에 처리할 최대 시퀀스 수 (배치 크기 상한)
            max_model_len=args.max_model_len,  # [한국어] 최대 컨텍스트 길이, KV 캐시 블록 수를 결정
            enforce_eager=args.eager,          # [한국어] True=CUDA Graph 없이 즉시 실행
            trust_remote_code=True,            # [한국어] HuggingFace Hub의 커스텀 모델 코드 실행 허용
            dtype=args.dtype,                  # [한국어] 가중치/활성화 dtype ("float16"/"float32"/"auto")
            use_buffered_page_attention=(args.attention_mode == "buffered"),
            # [한국어] "buffered" 모드: 어텐션 백엔드로 버퍼드 페이지드 어텐션 사용.
            # "fresh"(기본): 표준 FlashAttention 경로 사용.
        )
    )

    print(
        # [한국어] 실행 설정 요약 배너 출력: 모델명, dtype, 어텐션 모드를 한눈에 확인 가능.
        f"\n{'=' * 56}\n  mini-vLLM  |  {Path(model_path).name}  |  "
        f"{args.dtype}  |  attn={args.attention_mode}\n{'=' * 56}"
    )

    t0 = time.perf_counter()  # [한국어] 배치 추론 시작 시각을 nanosecond 정밀도로 기록
    outputs = llm.generate(
        # [한국어] _PROMPTS 5개를 하나의 배치로 처리.
        # 내부적으로 Scheduler가 waiting 큐에 투입 → Prefill 단계에서 모두 처리 →
        # Decode 단계에서 max_tokens까지 토큰을 1개씩 생성 → 완료된 시퀀스 반환.
        _PROMPTS,
        SamplingParams(
            temperature=args.temperature,  # [한국어] 샘플링 온도 (logits 스케일)
            top_p=0.95,   # [한국어] Nucleus sampling: 누적 확률 상위 95% 토큰만 후보로 유지
            top_k=40,     # [한국어] Top-k filtering: 확률 상위 40개 토큰만 후보로 유지
            max_tokens=args.max_tokens,    # [한국어] 시퀀스당 최대 생성 토큰 수
        ),
        use_tqdm=True,   # [한국어] 진행 표시줄(tqdm) 활성화 — Decode 루프 진행 상황을 콘솔에 출력
    )
    elapsed = time.perf_counter() - t0  # [한국어] 배치 전체 처리 경과 시간(초)

    print(f"\n{'=' * 56}\n  Results\n{'=' * 56}")
    for i, (p, o) in enumerate(zip(_PROMPTS, outputs, strict=False)):
        # [한국어] 각 프롬프트와 대응하는 출력을 인덱스 번호와 함께 출력.
        # strict=False: 길이 불일치 시 예외 대신 짧은 쪽에 맞춰 종료.
        print(f"\n  [{i}] {p}\n      {o['text'].strip()[:]}")
        # [한국어] o["text"]: 생성된 텍스트 전체 (디코딩 완료 문자열).
        # .strip(): 앞뒤 공백/개행 제거.

    tokens = sum(len(o["token_ids"]) for o in outputs)
    # [한국어] 전체 배치에서 생성된 토큰 수 합계.
    # o["token_ids"]: 생성된 토큰의 정수 ID 목록. 텍스트 길이가 아닌 실제 토큰 수.
    print(f"\n  {elapsed:.1f}s  |  {tokens} tokens  |  {tokens / elapsed:.0f} tok/s")
    # [한국어] 경과 시간, 총 생성 토큰 수, 초당 토큰 처리량 출력.
    del llm
    # [한국어] LLM 엔진 명시적 해제 → GPU/NPU KV 캐시 메모리, CUDA context 반납.
    # Python GC에만 맡기면 해제 타이밍이 불분명해 VRAM 누수가 발생할 수 있으므로
    # 예제 종료 시 명시적으로 del을 호출하는 관례를 따른다.
    return 0  # [한국어] 정상 종료 코드


if __name__ == "__main__":
    sys.exit(main())  # [한국어] main()의 반환값(0 또는 1)을 프로세스 종료 코드로 전달
