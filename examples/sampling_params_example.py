"""Sampling parameters exploration example.

Demonstrates how different sampling parameters affect generation output:
- Temperature effects (deterministic vs random)
- Top-p (nucleus sampling)
- Top-k filtering
- Min-p filtering

Usage:
    python examples/sampling_params_example.py
    python examples/sampling_params_example.py --model Qwen/Qwen3-0.6B
"""

# [한국어 설명] SamplingParams 다양한 설정 비교 예제 (examples/sampling_params_example.py)
#
# === 파일의 역할 ===
# 이 파일은 동일한 프롬프트에 대해 7가지 샘플링 파라미터 조합을 순차적으로
# 실행하고 생성 결과를 비교 출력하는 교육용 예제 스크립트다.
# temperature(결정론적 vs 무작위), top-p(nucleus sampling), top-k, min-p
# 각각이 LLM 출력 분포에 어떤 영향을 미치는지 직접 관찰할 수 있다.
# mini-vLLM의 샘플링 파이프라인 순서는 다음과 같다:
#   logits → (temperature 스케일) → (top-k 필터) → (top-p 필터) → (min-p 필터)
#   → softmax → multinomial 샘플링
#
# === 전체 아키텍처에서의 위치 ===
# 실행 흐름: main() → LLM(Config) 초기화 → experiments 리스트 순회
#   → for each (name, params): llm.generate([PROMPT], params) → 출력
# 이 파일은 사용자 인터페이스 계층의 최상단 예제로, LLM.generate()만 사용한다.
# 실행 컨텍스트: Rank 0 단일 프로세스. tensor_parallel_size=1.
#
# === 타 모듈과의 연결 ===
# 의존:
#   - minivllm.LLM (llm.py): 고수준 추론 진입점.
#   - minivllm.SamplingParams (sampling_params.py): 샘플링 전략 파라미터 데이터 클래스.
#     temperature, top_p, top_k, min_p, max_tokens 필드를 노출.
#   - minivllm.config.Config (config.py): 엔진 설정 데이터 클래스.
#   - minivllm.sampling.functional (내부): 실제 샘플링 로직.
#     top_k_filter → top_p_filter → min_p_filter → multinomial 순서로 적용.
# 데이터 흐름: PROMPT(str) → [SamplingParams 7종] → outputs → 텍스트 출력
#
# === 주요 함수/구조체 요약 ===
# main(): CLI 파싱 → LLM 초기화 → experiments 순회 → 결과 비교 출력.
# experiments: (이름, SamplingParams) 튜플 리스트. 7가지 실험 조합 정의.
# PROMPT: 모든 실험에 공통으로 사용하는 단일 프롬프트 ("Once upon a time...").

from __future__ import annotations  # [한국어] 지연 annotation 평가 (Python 3.10 미만 호환)

import argparse   # [한국어] CLI 인수 파싱 (--model, --dtype, --max-tokens)
import os         # [한국어] 환경변수 조작 (MINIVLLM_DEVICE)
import platform   # [한국어] OS 감지 (macOS MPS 우회 여부)
import sys        # [한국어] 프로세스 종료 코드 전달
from time import perf_counter  # [한국어] 미사용이나 확장 시를 위해 임포트

if platform.system() == "Darwin" and not os.environ.get("MINIVLLM_DEVICE"):
    # [한국어] macOS(Darwin) 환경에서 MPS 백엔드 불안정 문제를 피하기 위해
    # MINIVLLM_DEVICE가 명시적으로 설정되지 않은 경우 CPU로 강제 전환.
    os.environ["MINIVLLM_DEVICE"] = "cpu"

from minivllm import LLM, SamplingParams   # [한국어] 추론 API 및 샘플링 파라미터
from minivllm.config import Config         # [한국어] 엔진 설정 데이터 클래스

# [한국어] 모든 실험에 공통으로 사용하는 단일 프롬프트.
# 동화 도입부로 시작해 다양한 방향으로 이어갈 수 있는 창의적 생성 유도 텍스트.
# 동일 프롬프트를 사용하면 샘플링 파라미터의 영향을 순수하게 비교할 수 있다.
PROMPT = "Once upon a time in a magical kingdom,"


# [한국어]
# main - CLI 파싱 → LLM 초기화 → 7가지 샘플링 파라미터 실험 순차 실행 → 비교 출력.
#
# @return: 정상 종료 시 0. sys.exit()에 전달된다.
#
# 이 함수의 실행 흐름:
#   1. argparse로 --model, --dtype, --max-tokens 옵션을 파싱한다.
#   2. Config와 LLM을 한 번 초기화 (모델 로드 비용은 1회, 7개 실험에서 재사용).
#   3. experiments 리스트에 정의된 7가지 (이름, SamplingParams) 쌍을 순회한다.
#   4. 각 실험에서 llm.generate([PROMPT], params, use_tqdm=False)를 호출한다.
#   5. 생성 텍스트를 100자까지 자르고, 토큰 수와 함께 출력한다.
#   6. `del llm`으로 GPU/NPU 메모리 해제 후 종료.
#
# 실행 컨텍스트: Rank 0 단일 프로세스.
#
# 호출 체인:
#   __main__ → main() → LLM(Config) → for exp: llm.generate([PROMPT], params)
def main() -> int:
    parser = argparse.ArgumentParser(description="Sampling params exploration")
    # [한국어] ArgumentParser 생성
    parser.add_argument("--model", default="facebook/opt-125m")
    # [한국어] HuggingFace Hub 모델 ID 또는 로컬 경로. 기본값: OPT-125M (CPU에서 빠름).
    parser.add_argument("--dtype", default="float32")
    # [한국어] 가중치 dtype. CPU 사용 시 float32 필수 (float16은 CPU에서 성능 저하).
    parser.add_argument("--max-tokens", type=int, default=40)
    # [한국어] 각 실험에서 생성할 최대 토큰 수. 짧게 설정해 빠른 비교를 허용.
    args = parser.parse_args()  # [한국어] sys.argv 파싱해 Namespace 반환

    config = Config(
        model=args.model,       # [한국어] 모델 경로
        max_num_seqs=8,         # [한국어] 최대 동시 처리 시퀀스 수 (단일 프롬프트이므로 여유 있음)
        max_model_len=512,      # [한국어] 최대 컨텍스트 길이. 짧은 실험용으로 512면 충분.
        enforce_eager=True,     # [한국어] CUDA Graph 비활성화 (단순 예제)
        trust_remote_code=True, # [한국어] Hub 커스텀 코드 허용
        dtype=args.dtype,       # [한국어] 가중치 dtype
    )
    llm = LLM(config)
    # [한국어] LLM 엔진 초기화. 이후 7개 실험에서 동일 인스턴스를 재사용한다.

    # [한국어] 7가지 샘플링 파라미터 실험 정의.
    # 각 튜플: (실험 이름, SamplingParams 인스턴스).
    # 순서: Greedy → 낮은 온도 → 중간 온도 → 높은 온도 → Top-k → Top-p → Min-p
    experiments = [
        ("Greedy (temp=0)", SamplingParams(temperature=0.0, max_tokens=args.max_tokens)),
        # [한국어] Greedy: temperature=0.0 → argmax 샘플링. 항상 동일한 출력.
        # 내부 샘플링 파이프라인: temperature=0이면 logits의 argmax를 바로 선택.

        ("Low temp (0.3)", SamplingParams(temperature=0.3, max_tokens=args.max_tokens)),
        # [한국어] 낮은 온도: logits를 0.3으로 나눔 → 분포가 뾰족해짐 → 고확률 토큰 집중.
        # Greedy보다 다양하지만 여전히 일관성 높음.

        ("Med temp (0.7)", SamplingParams(temperature=0.7, max_tokens=args.max_tokens)),
        # [한국어] 중간 온도: 실무에서 가장 자주 사용하는 값.
        # 품질(일관성)과 다양성(창의성)의 균형점.

        ("High temp (1.2)", SamplingParams(temperature=1.2, max_tokens=args.max_tokens)),
        # [한국어] 높은 온도: logits를 1.2로 나눔 → 분포가 평탄해짐 → 무작위성 증가.
        # 창의적 출력이지만 비문법적 토큰 선택 가능성 있음.

        ("Top-k=5", SamplingParams(temperature=0.7, top_k=5, max_tokens=args.max_tokens)),
        # [한국어] Top-k=5 필터링: 확률 상위 5개 토큰만 후보로 남기고 나머지 차단.
        # 매우 좁은 후보군 → 보수적이고 예측 가능한 출력.
        # 샘플링 순서: temperature 스케일 → top_k 필터(상위 5개 유지) → multinomial.

        ("Top-p=0.5", SamplingParams(temperature=0.7, top_p=0.5, max_tokens=args.max_tokens)),
        # [한국어] Nucleus(Top-p) 샘플링: 누적 확률이 0.5에 도달할 때까지의 토큰만 유지.
        # 낮은 p=0.5: 항상 가장 확률 높은 소수 토큰들만 선택 → 보수적 출력.
        # 높은 p(예: 0.95)일수록 더 많은 토큰이 후보에 포함 → 다양성 증가.

        ("Min-p=0.1", SamplingParams(temperature=0.7, min_p=0.1, max_tokens=args.max_tokens)),
        # [한국어] Min-p 필터링: 최고 확률 토큰의 확률 × min_p 이상인 토큰만 유지.
        # 예: 최고 확률이 0.4이면 0.4 × 0.1 = 0.04 이상 확률의 토큰만 후보.
        # Top-p와 달리 최고 확률에 상대적인 임계값을 사용 → 적응적 필터링.
    ]

    print(f"\n{'=' * 70}")  # [한국어] 구분선 출력
    print(f"  Sampling Parameter Exploration")
    # [한국어] 실험 제목
    print(f"  Model: {args.model}  |  Prompt: {PROMPT!r}")
    # [한국어] 사용 모델과 공통 프롬프트를 repr()로 출력 (따옴표 포함)
    print(f"{'=' * 70}")

    for name, params in experiments:
        # [한국어] 7가지 실험을 순차 실행. 각 실험마다 동일 프롬프트로 generate() 호출.
        outputs = llm.generate([PROMPT], params, use_tqdm=False)
        # [한국어] 단일 프롬프트 배치 추론. use_tqdm=False로 진행 표시줄 비활성화
        # (단일 프롬프트이므로 tqdm 불필요).
        text = outputs[0]["text"].strip().replace("\n", " ")
        # [한국어] 첫 번째(유일한) 출력 텍스트 추출, 공백 정리, 개행을 공백으로 대체.
        if len(text) > 100:
            # [한국어] 출력 텍스트가 100자를 초과하면 97자까지 자르고 "..." 추가
            text = text[:97] + "..."
        tokens = len(outputs[0]["token_ids"])
        # [한국어] 생성된 토큰 수 (token_ids 리스트 길이). max_tokens 이하여야 함.
        print(f"\n  {name}:")                           # [한국어] 실험 이름 출력
        print(f"    [{tokens} tokens] {text}")
        # [한국어] 생성 토큰 수와 텍스트를 한 줄로 출력.
        # 동일 온도라도 실행마다 다른 텍스트가 나올 수 있음 (무작위 샘플링).

    print(f"\n{'=' * 70}")  # [한국어] 마무리 구분선
    del llm  # [한국어] LLM 엔진 명시적 해제 → GPU/NPU 메모리 반환
    return 0  # [한국어] 정상 종료 코드


if __name__ == "__main__":
    sys.exit(main())  # [한국어] main()의 반환값을 프로세스 종료 코드로 전달
