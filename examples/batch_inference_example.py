"""Batch inference example with timing and comparison.

Demonstrates:
- Running batch inference with different sampling strategies
- Comparing greedy vs creative generation
- Per-prompt timing and throughput reporting

Usage:
    python examples/batch_inference_example.py
    python examples/batch_inference_example.py --model Qwen/Qwen3-0.6B
"""

# [한국어 설명] 배치 추론 전략 비교 예제 (examples/batch_inference_example.py)
#
# === 파일의 역할 ===
# 이 파일은 동일한 프롬프트 배치에 대해 세 가지 샘플링 전략(greedy,
# creative, balanced)을 순차적으로 실행하고, 각 전략의 처리 시간과
# 처리량(tok/s)을 비교 출력하는 예제 스크립트이다.
# 사용자가 temperature/top_p/top_k 조합이 생성 품질과 속도에 미치는
# 영향을 직접 관찰할 수 있도록 설계되었다.
#
# === 전체 아키텍처에서의 위치 ===
# 실행 흐름: main() → LLM(Config) → for strategy: run_strategy(llm, ...) 반복
#   → llm.generate(PROMPTS, params) → LLMEngine 내부 Prefill+Decode 루프
#   → outputs → 처리량 출력
# 이 파일은 사용자 인터페이스 계층(최상위 예제)에 위치하며,
# 엔진 내부를 직접 제어하지 않고 공개 API만 사용한다.
# 실행 컨텍스트: Rank 0 단일 프로세스. tensor_parallel_size=1.
#
# === 타 모듈과의 연결 ===
# 의존:
#   - minivllm.LLM (llm.py): 고수준 추론 진입점.
#   - minivllm.SamplingParams (sampling_params.py): 샘플링 전략 파라미터.
#   - minivllm.config.Config (config.py): 엔진 설정.
# 데이터 흐름:
#   PROMPTS(list[str]) → STRATEGIES[name](SamplingParams) →
#   run_strategy() → llm.generate() → outputs(list[dict]) → 결과 출력
#
# === 주요 함수/구조체 요약 ===
# run_strategy(llm, prompts, name, params): 단일 전략으로 배치 추론 실행, 결과+경과 시간 반환.
# main(): CLI 파싱 → LLM 초기화 → 각 전략 순차 실행 → 비교 출력.
# STRATEGIES: 전략 이름 → SamplingParams 매핑 딕셔너리.

from __future__ import annotations  # [한국어] 지연 annotation 평가 (Python 3.10 미만 호환)

import argparse   # [한국어] CLI 인수 파싱
import os         # [한국어] 환경변수 조작 (MINIVLLM_DEVICE 설정)
import platform   # [한국어] OS 감지 (macOS MPS 우회 여부 결정)
import sys        # [한국어] 프로세스 종료 코드 전달
from time import perf_counter  # [한국어] 고정밀(나노초) 시간 측정 함수

if platform.system() == "Darwin" and not os.environ.get("MINIVLLM_DEVICE"):
    # [한국어] macOS(Darwin) 환경에서 MPS 백엔드 불안정 문제를 피하기 위해
    # MINIVLLM_DEVICE 환경변수가 없는 경우 CPU로 강제 전환한다.
    # 이 환경변수는 minivllm/utils/device.py에서 읽어 백엔드를 결정한다.
    os.environ["MINIVLLM_DEVICE"] = "cpu"

from minivllm import LLM, SamplingParams   # [한국어] 고수준 추론 API 및 샘플링 파라미터
from minivllm.config import Config         # [한국어] 엔진 전역 설정 데이터 클래스

# [한국어] 배치 추론에 사용할 6개 프롬프트.
# 다양한 도메인(과학, 프로그래밍, 번역, 창작)을 포함해
# 각 샘플링 전략이 다른 유형의 질의에 어떻게 반응하는지 비교한다.
PROMPTS = [
    "Explain quantum computing in one sentence.",      # [한국어] 과학 개념 요약
    "Write a Python function to check if a number is prime.",  # [한국어] 코드 생성
    "What are the three laws of thermodynamics?",     # [한국어] 사실 정보 나열
    "Translate 'hello world' to French, German, and Japanese.",  # [한국어] 다국어 번역
    "Give me a short poem about the ocean.",           # [한국어] 창의적 생성
    "What is the difference between a list and a tuple in Python?",  # [한국어] 기술 비교 설명
]

# [한국어] 비교 실험에 사용할 세 가지 샘플링 전략 딕셔너리.
# 각 전략은 SamplingParams 인스턴스로 정의되며, main()에서 순차 실행된다.
STRATEGIES = {
    "greedy": SamplingParams(temperature=0.0, max_tokens=64),
    # [한국어] Greedy(탐욕적) 샘플링: temperature=0.0이면 argmax(logits)로
    # 항상 가장 높은 확률의 토큰을 선택 → 결정론적 출력, 반복성 높음.

    "creative": SamplingParams(temperature=0.9, top_p=0.95, top_k=50, max_tokens=64),
    # [한국어] Creative 전략: 높은 temperature(0.9)로 분포를 평탄하게 만들고,
    # top_p=0.95(nucleus)와 top_k=50 필터링을 조합 → 다양성과 창의성 극대화.

    "balanced": SamplingParams(temperature=0.6, top_p=0.9, top_k=40, max_tokens=64),
    # [한국어] Balanced 전략: 중간 temperature(0.6)로 품질과 다양성을 균형 있게 조율.
    # 실무에서 가장 자주 사용하는 파라미터 조합에 해당한다.
}


# [한국어]
# run_strategy - 단일 샘플링 전략으로 배치 추론을 실행하고 결과를 반환한다.
#
# @llm: 이미 초기화된 LLM 엔진 인스턴스. Config로 생성된 후 재사용된다.
#       여러 전략에 걸쳐 동일한 엔진을 공유하므로 재초기화 비용이 없다.
# @prompts: 추론할 프롬프트 문자열 목록. PROMPTS 전역 변수가 전달된다.
# @name: 전략 이름 문자열 (로그 출력용, 실제 추론에는 사용되지 않음).
# @params: 해당 전략의 SamplingParams 인스턴스.
# @return: (outputs, elapsed) 튜플.
#   - outputs: list[dict], 각 dict는 {"text": str, "token_ids": list[int]}.
#   - elapsed: float, 추론 경과 시간(초).
#
# 역할: 시간 측정을 감싸서 llm.generate()를 호출하는 얇은 래퍼.
# 실행 컨텍스트: Rank 0 메인 프로세스, main()에서 동기적으로 호출됨.
#
# 호출 체인:
#   main() → run_strategy() → llm.generate(prompts, params)
#          → LLMEngine.step() 루프 → Scheduler → ModelRunner → Sampler
def run_strategy(
    llm: LLM, prompts: list[str], name: str, params: SamplingParams
) -> tuple[list[dict], float]:
    """Run inference with a given strategy and return results + elapsed time."""
    start = perf_counter()              # [한국어] 추론 시작 시각 기록
    outputs = llm.generate(prompts, params, use_tqdm=False)
    # [한국어] 배치 추론 실행. use_tqdm=False로 콘솔 진행 표시줄 비활성화
    # (여러 전략을 연속 출력할 때 tqdm 출력이 섞이는 것을 방지).
    elapsed = perf_counter() - start   # [한국어] 추론 완료 후 경과 시간(초) 계산
    return outputs, elapsed             # [한국어] 결과 리스트와 경과 시간을 튜플로 반환


# [한국어]
# main - CLI 인수 파싱 → LLM 초기화 → 전략별 배치 추론 실행 → 결과 출력.
#
# @return: 정상 종료 시 0. sys.exit()에 전달된다.
#
# 실행 흐름:
#   1. argparse로 --model, --dtype, --strategies 등 옵션 파싱.
#   2. Config와 LLM을 한 번만 초기화 (모델 로드 비용은 1회).
#   3. --strategies로 선택된 전략 이름 목록을 순회하며 run_strategy() 호출.
#   4. 각 전략의 경과 시간, 처리량, 프롬프트별 출력 텍스트를 출력.
#   5. `del llm`으로 엔진 자원 해제 후 종료.
#
# 실행 컨텍스트: Rank 0 메인 프로세스. worker 없음.
#
# 호출 체인:
#   __main__ → main() → LLM(config) → for strategy: run_strategy() → 출력
def main() -> int:
    parser = argparse.ArgumentParser(description="Batch inference comparison")
    # [한국어] ArgumentParser 생성. 이후 add_argument()로 옵션 등록.
    parser.add_argument("--model", default="facebook/opt-125m")
    # [한국어] HuggingFace Hub 모델 ID 또는 로컬 경로. 기본값은 OPT-125M.
    parser.add_argument("--dtype", default="float32", choices=["float16", "float32"])
    # [한국어] 가중치 dtype. CPU 사용 시 float32 필수, GPU는 float16 권장.
    parser.add_argument("--max-model-len", type=int, default=512)
    # [한국어] 최대 컨텍스트 길이(프롬프트+생성 합계). KV 캐시 블록 수 결정에 사용.
    parser.add_argument(
        "--strategies",
        nargs="+",                      # [한국어] 1개 이상의 값을 리스트로 수집
        choices=list(STRATEGIES),        # [한국어] "greedy", "creative", "balanced" 중에서만 허용
        default=["greedy", "balanced"],  # [한국어] 기본값: greedy와 balanced 두 전략 실행
    )
    args = parser.parse_args()  # [한국어] sys.argv 파싱

    config = Config(
        model=args.model,               # [한국어] 모델 경로
        max_num_seqs=8,                 # [한국어] 최대 동시 처리 시퀀스 수
        max_model_len=args.max_model_len,  # [한국어] 최대 컨텍스트 길이
        enforce_eager=True,             # [한국어] CUDA Graph 비활성화 (CPU/간단 테스트 환경)
        trust_remote_code=True,         # [한국어] Hub의 커스텀 모델 코드 허용
        dtype=args.dtype,               # [한국어] 가중치 dtype
    )

    llm = LLM(config)
    # [한국어] LLM 엔진 초기화: 토크나이저 로드, KV 캐시 블록 풀 할당,
    # 모델 가중치 로드. TP=1이므로 worker 프로세스 spawn 없음.

    print(f"\n{'=' * 70}")  # [한국어] 구분선 출력
    print(f"  Batch Inference  |  {args.model}  |  {args.dtype}")
    # [한국어] 실행 설정 배너: 모델명과 dtype 표시
    print(f"  Prompts: {len(PROMPTS)}  |  Strategies: {', '.join(args.strategies)}")
    # [한국어] 프롬프트 수와 실행할 전략 목록 표시
    print(f"{'=' * 70}")

    for strategy_name in args.strategies:
        # [한국어] --strategies 옵션으로 선택된 전략들을 순차 실행.
        # 각 전략은 동일한 LLM 엔진을 재사용하므로 모델 재로드 없음.
        params = STRATEGIES[strategy_name]
        # [한국어] 전략 이름으로 SamplingParams 인스턴스 조회
        outputs, elapsed = run_strategy(llm, PROMPTS, strategy_name, params)
        # [한국어] 배치 추론 실행 및 결과 수집
        total_tokens = sum(len(o["token_ids"]) for o in outputs)
        # [한국어] 이 전략에서 생성된 전체 토큰 수 (프롬프트 토큰 제외, 생성 토큰만)

        print(f"\n--- {strategy_name.upper()} (temp={params.temperature}) ---")
        # [한국어] 전략 이름과 temperature 값을 헤더로 출력
        print(f"    Time: {elapsed:.2f}s | Tokens: {total_tokens} | "
              f"Throughput: {total_tokens / elapsed:.0f} tok/s")
        # [한국어] 처리 시간, 총 생성 토큰, 처리량(tok/s) 출력

        for i, (prompt, output) in enumerate(zip(PROMPTS, outputs)):
            # [한국어] 각 프롬프트와 대응하는 출력 텍스트를 순서대로 출력
            text = output["text"].strip().replace("\n", " ")
            # [한국어] 생성 텍스트에서 앞뒤 공백 제거, 개행을 공백으로 대체
            if len(text) > 120:
                # [한국어] 출력이 너무 길면 120자까지만 표시하고 "..." 추가
                text = text[:117] + "..."
            print(f"\n  [{i}] {prompt}")   # [한국어] 프롬프트 출력
            print(f"      {text}")         # [한국어] 생성 텍스트 출력 (들여쓰기)

    print(f"\n{'=' * 70}")  # [한국어] 마무리 구분선
    del llm  # [한국어] LLM 엔진 명시적 해제 → GPU 메모리 반환
    return 0  # [한국어] 정상 종료 코드


if __name__ == "__main__":
    sys.exit(main())  # [한국어] main()의 반환값을 프로세스 종료 코드로 전달
