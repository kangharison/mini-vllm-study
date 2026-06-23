"""
Tensor Parallelism Example — verify TP=1/2/4 correctness on NPU.

Runs the same prompt across different TP sizes and compares output quality.
Each TP run produces different random output (no seed synchronization), so
this checks for semantic coherence rather than exact token match.

Usage:
    python examples/npu_tp_example.py                       # TP=1 baseline
    python examples/npu_tp_example.py --all                 # TP=1,2,4
    python examples/npu_tp_example.py --tp 2                # TP=2 only
    python examples/npu_tp_example.py --tp 4 --model qwen   # TP=4 + Qwen
"""

# [한국어 설명] NPU Tensor Parallelism 검증 예제 (examples/npu_tp_example.py)
#
# === 파일의 역할 ===
# 이 파일은 Huawei Ascend NPU에서 Tensor Parallelism(텐서 병렬, TP)의
# 정확성과 성능을 검증하는 예제 스크립트다. 동일 프롬프트를 TP=1/2/4로
# 순차 실행하고 각 설정의 추론 시간과 처리량을 비교 출력한다.
# 동일 모델을 여러 TP 크기로 연속 실행할 때 HCCL 포트 충돌이 발생할 수 있으므로
# MASTER_PORT 초기화와 dist.destroy_process_group() 정리 로직을 포함한다.
#
# === 전체 아키텍처에서의 위치 ===
# 실행 흐름:
#   main() → for tp in tp_sizes:
#     check_tp_available(tp) → run_tp_inference(model_path, tp, ...)
#       → Config(tensor_parallel_size=tp) → LLM(config)
#         → (TP>1이면) DistributedManager.spawn workers
#         → llm.generate(_PROMPTS, params)
#         → DistributedManager.terminate workers
#     → print_result(r) → (정리: dist.destroy_process_group, MASTER_PORT 리셋)
# 이 파일은 mini-vLLM의 TP 기능이 NPU 환경에서 올바르게 동작하는지 검증하는
# 통합 테스트 역할도 겸한다.
# 실행 컨텍스트: Rank 0 메인 프로세스. TP>1이면 worker 프로세스 존재.
#
# === 타 모듈과의 연결 ===
# 의존:
#   - minivllm.LLM/SamplingParams/Config: 고수준 추론 API.
#   - engine/distributed_manager.py: worker 프로세스 spawn, HCCL 통신 그룹 설정.
#   - models/layers/linear.py: ColumnParallelLinear/RowParallelLinear
#     (TP 분산 행렬 연산, 각 rank가 행/열의 일부만 보유).
#   - torch.distributed: 집합 통신 (all-reduce, all-gather, broadcast).
#   - HCCL: Huawei Collective Communication Library. GPU의 NCCL에 해당.
#     TP 경계에서 all-reduce/gather를 수행해 부분 결과를 합산.
#
# === 주요 함수/구조체 요약 ===
# resolve_model(name): 단축명 → 실제 모델 경로 변환.
# parse_args(): CLI 옵션 파싱.
# run_tp_inference(model_path, tp, max_tokens, dtype): 특정 TP 크기로 추론 실행, 통계 반환.
# check_tp_available(tp): 충분한 NPU 디바이스가 있는지 확인.
# print_result(r): 결과 딕셔너리를 포맷하여 출력.
# main(): tp_sizes 목록 순회 → 각 TP 크기 실행 → 요약 비교.

from __future__ import annotations  # [한국어] 지연 annotation 평가

import argparse   # [한국어] CLI 인수 파싱
import os         # [한국어] 환경변수 조작 (MINIVLLM_USE_NPU_FA, MASTER_PORT)
import sys        # [한국어] 프로세스 종료 코드
import time       # [한국어] 경과 시간 측정, TP 전환 후 대기
from pathlib import Path  # [한국어] 모델 경로에서 이름 추출

# [한국어] 단축명 → 로컬 모델 경로 매핑. 환경에 맞게 수정 필요.
_MODEL_PATHS: dict[str, str] = {
    "opt": "/home/jianzhnie/llmtuner/hfhub/models/facebook/opt-125m",
    # [한국어] OPT-125M: 소형 모델, TP 기능 검증에 적합
    "gpt2": "/home/jianzhnie/llmtuner/hfhub/models/openai-community/gpt2",
    # [한국어] GPT-2: 또 다른 소형 causal LM
    "qwen": "/home/jianzhnie/llmtuner/hfhub/models/Qwen/Qwen3-0.6B",
    # [한국어] Qwen3-0.6B: Qwen3 최소 모델
    "qwen3": "/home/jianzhnie/llmtuner/hfhub/models/Qwen/Qwen3-0.6B",
    # [한국어] "qwen3" 단축명도 동일 경로
    "qwen3-1.7b": "/home/jianzhnie/llmtuner/hfhub/models/Qwen/Qwen3-1.7B",
    # [한국어] Qwen3-1.7B: TP=2 테스트에 적합한 중형 모델
    "qwen3-4b": "/home/jianzhnie/llmtuner/hfhub/models/Qwen/Qwen3-4B",
    # [한국어] Qwen3-4B: TP=4에서 각 NPU가 약 1B 파라미터를 담당
}

_DEFAULT_MODEL = "opt"  # [한국어] 기본 모델 단축명

# [한국어] 모든 TP 크기 실험에 공통으로 사용하는 3개 프롬프트.
_PROMPTS = [
    "Hello, who are you?",           # [한국어] 자기 소개
    "What is the capital of China?", # [한국어] 사실 정보
    "Tell me a short joke.",         # [한국어] 창의적 생성
]


# [한국어]
# resolve_model - 단축명을 실제 모델 경로로 변환한다.
#
# @name: 단축명 ("opt", "qwen" 등) 또는 로컬 경로/Hub ID.
# @return: 변환된 경로 문자열. 딕셔너리에 없으면 입력값 그대로 반환.
#
# 호출 체인: main() → resolve_model(args.model)
def resolve_model(name: str) -> str:
    return _MODEL_PATHS.get(name, name)
    # [한국어] 딕셔너리에 있으면 매핑된 경로, 없으면 입력값 그대로 반환


# [한국어]
# parse_args - CLI 인수를 파싱해 Namespace 객체를 반환한다.
#
# @return: argparse.Namespace. 속성:
#   - model: 단축명 또는 경로
#   - tp: 단일 TP 크기 (0이면 --all 또는 기본값 사용)
#   - all: True면 TP=1,2,4 순차 실행
#   - max_tokens: 최대 생성 토큰 수
#   - dtype: 가중치 dtype
#
# 호출 체인: main() → parse_args()
def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="mini-vLLM Tensor Parallelism Example")
    p.add_argument(
        "--model",
        default=_DEFAULT_MODEL,
        help=f"Model short name ({', '.join(_MODEL_PATHS)}) or path",
    )
    p.add_argument(
        "--tp", type=int, default=0, help="Single TP size to test (overrides --all)"
    )
    # [한국어] 0이면 --all 또는 기본값(TP=1) 사용. 양수면 해당 TP만 실행.
    p.add_argument(
        "--all", action="store_true", help="Test TP=1, TP=2, TP=4 sequentially"
    )
    # [한국어] TP=1, TP=2, TP=4를 모두 순차 실행해 성능 비교
    p.add_argument("--max-tokens", type=int, default=48)
    # [한국어] 시퀀스당 최대 생성 토큰 수 (빠른 비교를 위해 48)
    p.add_argument(
        "--dtype", default="float16", choices=["float16", "float32", "bfloat16"]
    )
    # [한국어] 가중치 dtype. NPU는 float16/bfloat16 권장.
    return p.parse_args()


# [한국어]
# run_tp_inference - 지정된 TP 크기로 LLM 추론을 실행하고 통계를 수집한다.
#
# @model_path: 실제 모델 경로.
# @tp: Tensor Parallel 크기 (1이면 단일 NPU).
# @max_tokens: 최대 생성 토큰 수.
# @dtype: 가중치 dtype 문자열.
# @return: 통계 딕셔너리:
#   {"tp": int, "init_s": float, "infer_s": float, "tokens": int,
#    "tok_s": float, "texts": list[str]}
#
# 실행 단계:
#   1. Config(tensor_parallel_size=tp)로 설정 생성.
#   2. LLM(config) 초기화 — TP>1이면 HCCL 통신 그룹 설정 및 worker spawn 포함.
#      초기화 시간을 init_t로 측정.
#   3. llm.generate(_PROMPTS, params) 추론 — 시간을 infer_t로 측정.
#   4. `del llm`으로 worker 프로세스와 HCCL 자원 해제.
#   5. 통계 딕셔너리 반환.
#
# 텐서 병렬 동작 원리:
#   - ColumnParallelLinear: 출력 차원을 tp 개로 분할 → 각 Rank가 1/tp씩 담당.
#   - RowParallelLinear: 입력 차원을 분할 → 각 Rank 결과를 all-reduce로 합산.
#   - LMHead: 출력 어휘 logits를 분할 → all-gather로 전체 어휘 logits 수집.
#   - 통신 백엔드: HCCL (Ascend NPU용 NCCL 대응 라이브러리).
#
# 실행 컨텍스트: Rank 0 메인 프로세스. TP>1이면 내부에서 worker를 spawn.
# 주의: 이 함수는 동기적으로 완료될 때까지 반환하지 않는다.
#
# 호출 체인: main() → run_tp_inference() → LLM(config) → llm.generate()
def run_tp_inference(model_path: str, tp: int, max_tokens: int, dtype: str) -> dict:
    """Run inference at a given TP size and collect stats."""
    from minivllm import LLM, SamplingParams  # [한국어] 이 함수 내에서 임포트 (지연 로드)
    from minivllm.config import Config        # [한국어] 엔진 설정

    config = Config(
        model=model_path,                # [한국어] 모델 경로
        max_num_seqs=8,                  # [한국어] 최대 동시 처리 시퀀스 수
        max_model_len=512,               # [한국어] 최대 컨텍스트 길이
        tensor_parallel_size=tp,         # [한국어] TP 크기: tp개 NPU에 분산
        enforce_eager=True,              # [한국어] CUDA/NPU Graph 비활성화 (비교 목적으로 eager 사용)
        trust_remote_code=True,          # [한국어] Hub 커스텀 코드 허용
        device_memory_utilization=0.8,   # [한국어] NPU HBM의 80%를 KV 캐시에 할당
        dtype=dtype,                     # [한국어] 가중치 dtype
    )

    params = SamplingParams(
        temperature=0.7, top_p=0.95, top_k=40, max_tokens=max_tokens
    )
    # [한국어] 중간 온도(0.7), nucleus sampling(0.95), top-k(40) 조합.

    t0 = time.perf_counter()  # [한국어] 엔진 초기화 시작 시각
    llm = LLM(config)
    # [한국어] LLM 초기화. tp>1이면:
    #   - torch.multiprocessing.spawn으로 Rank 1..tp-1 worker 프로세스 생성
    #   - HCCL 통신 그룹(init_process_group) 설정
    #   - 각 Rank에 모델 가중치의 1/tp 분할 로드
    init_t = time.perf_counter() - t0
    # [한국어] 초기화 완료 후 경과 시간

    t1 = time.perf_counter()  # [한국어] 추론 시작 시각
    outputs = llm.generate(_PROMPTS, params, use_tqdm=False)
    # [한국어] 배치 추론. TP>1이면 Rank 0이 입력을 broadcast하고
    # 각 Rank가 병렬 forward를 실행. RowParallel 경계에서 HCCL all-reduce.
    infer_t = time.perf_counter() - t1
    # [한국어] 추론 완료 후 경과 시간

    total_tokens = sum(len(o["token_ids"]) for o in outputs)
    # [한국어] 전체 배치에서 생성된 토큰 수 합계
    del llm
    # [한국어] worker 프로세스 종료 + HCCL 그룹 해제 + NPU HBM 반환.
    # 이후 torch.distributed 재초기화 또는 다른 TP 크기 실행이 가능해진다.

    return {
        "tp": tp,                   # [한국어] 이 실행의 TP 크기
        "init_s": round(init_t, 1),  # [한국어] 초기화 시간 (소수점 1자리)
        "infer_s": round(infer_t, 2),  # [한국어] 추론 시간 (소수점 2자리)
        "tokens": total_tokens,     # [한국어] 총 생성 토큰 수
        "tok_s": round(total_tokens / infer_t, 1) if infer_t > 0 else 0,
        # [한국어] 처리량 (tok/s). infer_t=0이면 0 반환 (제로 나누기 방지).
        "texts": [o["text"].strip() for o in outputs],
        # [한국어] 각 프롬프트에 대한 생성 텍스트 목록 (앞뒤 공백 제거)
    }


# [한국어]
# check_tp_available - 지정된 TP 크기만큼 NPU 디바이스가 있는지 확인한다.
#
# @tp: 확인할 Tensor Parallel 크기.
# @return: 충분한 NPU 디바이스가 있으면 True, 없으면 False.
#
# 배경: TP=N이면 N개의 NPU 디바이스가 필요하다. 디바이스가 부족하면
# HCCL 초기화 단계에서 오류가 발생하므로, 시작 전에 미리 확인한다.
#
# 호출 체인: main() → check_tp_available(tp) → (False면 해당 TP 건너뜀)
def check_tp_available(tp: int) -> bool:
    """Check if enough NPU devices are available."""
    import torch  # [한국어] torch.npu.device_count() 호출을 위한 임포트

    count = torch.npu.device_count() if hasattr(torch, "npu") else 0
    # [한국어] torch.npu 모듈이 있으면 device_count()로 NPU 수를 확인.
    # torch_npu가 설치되지 않아 npu 속성이 없으면 0으로 간주.
    if count < tp:
        # [한국어] 사용 가능한 NPU 수가 요청한 TP보다 적으면 스킵 메시지 출력
        print(f"  SKIP: need {tp} NPU devices, found {count}")
        return False
    return True  # [한국어] 충분한 NPU 디바이스 존재


# [한국어]
# print_result - 단일 TP 실행 결과 딕셔너리를 포맷하여 콘솔에 출력한다.
#
# @r: run_tp_inference()가 반환한 딕셔너리.
# @return: 없음.
#
# 출력 형식:
#   TP=N: init=Xs  infer=Ys  tokens=Z  throughput=W tok/s
#   [0] Q: <프롬프트>
#       A: <생성 텍스트 (최대 120자)>
#   ...
#
# 호출 체인: main() → print_result(r)
def print_result(r: dict) -> None:
    print(
        f"  TP={r['tp']}: init={r['init_s']}s  infer={r['infer_s']}s  "
        f"tokens={r['tokens']}  throughput={r['tok_s']} tok/s"
    )
    # [한국어] TP 크기, 초기화 시간, 추론 시간, 총 토큰 수, 처리량 한 줄 요약
    for i, (prompt, text) in enumerate(zip(_PROMPTS, r["texts"], strict=False)):
        # [한국어] 각 프롬프트와 생성 텍스트를 인덱스와 함께 출력
        snippet = text[:120]  # [한국어] 출력 너무 길면 120자까지만 표시
        print(f"    [{i}] Q: {prompt[:60]}")  # [한국어] 프롬프트 (최대 60자)
        print(f"        A: {snippet}{'...' if len(text) > 120 else ''}")
        # [한국어] 생성 텍스트. 120자 초과 시 "..." 추가


# [한국어]
# main - CLI 파싱 → TP 크기 목록 결정 → 순차 실행 → 비교 요약.
#
# @return: 하나라도 성공한 실행이 있으면 0, 모두 실패하면 1.
#
# 실행 흐름:
#   1. parse_args()로 CLI 옵션 파싱.
#   2. MINIVLLM_USE_NPU_FA 환경변수 제거 (표준 어텐션 사용).
#   3. tp_sizes 결정: --tp > 0이면 [tp], --all이면 [1,2,4], 기본이면 [1].
#   4. 각 TP 크기에 대해:
#      a. check_tp_available(tp)로 NPU 수 확인.
#      b. run_tp_inference()로 추론 실행.
#      c. print_result()로 결과 출력.
#      d. TP 전환 후 정리: dist.destroy_process_group() + MASTER_PORT 리셋 + sleep(3).
#   5. 2개 이상 결과가 있으면 비교 요약 출력.
#
# HCCL 포트 충돌 처리:
#   --all 모드에서 TP를 순차 전환할 때, 이전 HCCL 통신 그룹이 완전히 해제되지 않아
#   동일 포트를 재사용하려고 하면 "port already bound" 오류가 발생한다.
#   이를 방지하기 위해 MASTER_PORT 환경변수를 초기화하고 3초 대기한다.
#   그래도 오류가 발생하면 각 TP 크기를 별도 프로세스로 실행하도록 안내한다.
#
# 실행 컨텍스트: Rank 0 메인 프로세스.
#
# 호출 체인: __main__ → main() → for tp: check_tp_available → run_tp_inference → print_result
def main() -> int:
    args = parse_args()  # [한국어] CLI 인수 파싱
    os.environ.pop("MINIVLLM_USE_NPU_FA", None)
    # [한국어] NPU FlashAttention 환경변수 제거 → 표준 어텐션 사용.
    # TP 정확성 비교를 위해 FA 최적화 없이 기본 경로를 사용한다.

    model_path = resolve_model(args.model)  # [한국어] 단축명 → 실제 경로 변환
    model_name = Path(model_path).name       # [한국어] 경로에서 모델 디렉토리 이름 추출

    # Determine which TP sizes to test
    if args.tp > 0:
        # [한국어] --tp N: 특정 TP 크기만 실행
        tp_sizes = [args.tp]
    elif args.all:
        # [한국어] --all: TP=1, TP=2, TP=4 순차 실행
        tp_sizes = [1, 2, 4]
    else:
        # [한국어] 기본값: TP=1 단독 실행 (베이스라인 확인)
        tp_sizes = [1]

    print(f"\n{'=' * 70}")  # [한국어] 상단 구분선
    print(f"  Tensor Parallelism Example — {model_name}")
    # [한국어] 예제 제목과 모델 이름
    print(f"  Dtype: {args.dtype}   Max tokens: {args.max_tokens}")
    # [한국어] dtype과 최대 생성 토큰 수
    print(f"  Prompts: {len(_PROMPTS)}")  # [한국어] 사용 프롬프트 수
    print(f"{'=' * 70}")

    results = []  # [한국어] 성공한 실행 결과 딕셔너리 목록
    for tp in tp_sizes:
        # [한국어] 각 TP 크기를 순차 실행
        if not check_tp_available(tp):
            # [한국어] 충분한 NPU 디바이스가 없으면 이 TP 크기 건너뜀
            continue
        print(f"\n  Running TP={tp}...")  # [한국어] 실행 시작 알림
        try:
            r = run_tp_inference(model_path, tp, args.max_tokens, args.dtype)
            # [한국어] TP=tp로 추론 실행. 성공하면 결과 딕셔너리 반환.
            results.append(r)  # [한국어] 성공한 결과를 목록에 추가
            print_result(r)    # [한국어] 결과 출력
        except Exception as e:
            # [한국어] 추론 실패 (HCCL 초기화 오류, 메모리 부족 등)
            print(f"  TP={tp} FAILED: {e}")
            if "HCCL" in str(e) or "port" in str(e).lower():
                # [한국어] HCCL 포트 충돌 오류인 경우, 별도 실행 방법 안내.
                # --all 모드에서 연속 TP 전환 시 발생할 수 있는 공지 오류.
                print(
                    f"  NOTE: HCCL port conflict — try running TP={tp} as a standalone invocation:"
                    f"\n         python examples/npu_tp_example.py --model <model> --tp {tp}"
                )
        # Allow time for worker processes and HCCL to fully release resources
        if len(tp_sizes) > 1:
            # [한국어] --all 모드에서 여러 TP를 연속 실행하는 경우에만 정리 작업 수행.
            # 단일 TP 실행이면 정리 불필요.
            import socket              # [한국어] socket 모듈 (현재 직접 사용하지 않음, 향후 포트 확인용)
            import torch.distributed as dist  # [한국어] 분산 처리 그룹 해제에 사용

            if dist.is_initialized():
                # [한국어] torch.distributed 프로세스 그룹이 초기화되어 있으면 해제.
                # llm 삭제 후에도 잔여 그룹이 남아 있을 수 있으므로 명시적 해제.
                dist.destroy_process_group()

            # Reset MASTER_PORT so the next run gets a fresh free port
            # (avoids HCCL "port already bound" errors on Ascend)
            os.environ.pop("MASTER_PORT", None)
            # [한국어] MASTER_PORT 환경변수 제거. 다음 TP 실행 시 새 포트를 자동 할당받도록.
            # Ascend HCCL은 MASTER_PORT를 통해 랑데부 서버와 통신하므로
            # 이전 포트가 남아있으면 "port already bound" 오류 발생.
            time.sleep(3)
            # [한국어] worker 프로세스와 HCCL 소켓이 완전히 종료될 때까지 3초 대기.
            # OS 수준의 소켓 TIME_WAIT 상태가 끝나야 해당 포트를 재사용할 수 있음.

    # Summary
    if len(results) > 1:
        # [한국어] 2개 이상의 TP 크기 실행 결과가 있으면 비교 요약 출력
        print(f"\n{'=' * 70}")
        print("  Summary")  # [한국어] 요약 섹션 제목
        print(f"{'=' * 70}")
        for r in results:
            # [한국어] 각 TP 크기의 처리량을 한 줄씩 비교 출력
            print(
                f"  TP={r['tp']}: {r['tok_s']} tok/s  ({r['tokens']} tokens, {r['infer_s']}s)"
            )
            # [한국어] TP 크기, 처리량, 총 토큰 수, 추론 시간 요약

    return 0 if results else 1
    # [한국어] 성공한 결과가 하나라도 있으면 0, 모두 실패하면 1 반환


if __name__ == "__main__":
    sys.exit(main())  # [한국어] main()의 반환값을 프로세스 종료 코드로 전달
