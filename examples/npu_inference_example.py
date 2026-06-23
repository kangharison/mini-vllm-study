"""
NPU Inference Example — mini-vLLM on Huawei Ascend NPU.

Demonstrates end-to-end LLM inference on NPU with configurable model,
dtype, and execution mode. Use --flash-attn to enable NPU flash attention,
or --tp N for tensor parallelism.

Usage:
    python examples/npu_inference_example.py                           # eager, opt-125m
    python examples/npu_inference_example.py --model qwen              # Qwen3-0.6B
    python examples/npu_inference_example.py --flash-attn              # NPU FA
    python examples/npu_inference_example.py --tp 2                    # TP=2
    python examples/npu_inference_example.py --model qwen --tp 4 --flash-attn
"""

# [한국어 설명] Huawei Ascend NPU 추론 예제 (examples/npu_inference_example.py)
#
# === 파일의 역할 ===
# 이 파일은 Huawei Ascend NPU 디바이스에서 mini-vLLM 엔드-투-엔드 추론을
# 실행하는 종합 예제 스크립트다. --flash-attn으로 NPU FlashAttention 커널을
# 활성화하거나, --tp N으로 N개 NPU에 모델을 분산하는 텐서 병렬을 설정할 수 있다.
# 실행 시 엔진 초기화 시간, 추론 시간, 처리량(tok/s)을 측정해 출력한다.
# NPU FlashAttention 활성화는 MINIVLLM_USE_NPU_FA 환경변수를 통해 이루어지며,
# torch 임포트 이전에 설정해야 효과가 있다.
#
# === 전체 아키텍처에서의 위치 ===
# 실행 흐름:
#   main() → (환경변수 설정) → resolve_model() → Config 생성 → LLM(config)
#   → llm.generate(prompts, sampling_params) → 결과 출력
# NPU에서 TP>1이면: LLM 초기화 시 DistributedManager가 torch.multiprocessing.spawn으로
# Rank 1..N-1 worker를 생성하고 HCCL(Huawei Collective Communication Library)로
# 집합 통신을 수행한다.
# 실행 컨텍스트: Rank 0 메인 프로세스. TP>1이면 worker 프로세스 존재.
#
# === 타 모듈과의 연결 ===
# 의존:
#   - minivllm.LLM (llm.py): 고수준 추론 진입점.
#   - minivllm.SamplingParams (sampling_params.py): 샘플링 파라미터.
#   - minivllm.config.Config (config.py): tensor_parallel_size, enforce_eager 등 포함.
#   - MINIVLLM_USE_NPU_FA 환경변수: models/layers/attention_backend.py에서 읽혀
#     NPU FlashAttention 백엔드 사용 여부를 결정.
#   - 내부 TP 경로: engine/distributed_manager.py → HCCL/torch.distributed
#     → models/layers/linear.py의 ColumnParallelLinear/RowParallelLinear.
#
# === 주요 함수/구조체 요약 ===
# resolve_model(name_or_path): 단축명/경로를 실제 모델 경로로 변환.
# parse_args(): argparse로 CLI 옵션 파싱 후 Namespace 반환.
# print_banner(title): 구분선과 함께 제목을 출력하는 헬퍼.
# main(): 전체 실행 흐름 조율 — 환경 설정 → LLM 초기화 → 추론 → 출력.

from __future__ import annotations  # [한국어] 지연 annotation 평가

import argparse   # [한국어] CLI 인수 파싱
import os         # [한국어] 환경변수 조작 (MINIVLLM_USE_NPU_FA)
import sys        # [한국어] 프로세스 종료 코드
import time       # [한국어] 경과 시간 측정
from pathlib import Path  # [한국어] 모델 경로에서 모델 이름 추출

# ---------------------------------------------------------------------------
# Model registry — add entries here to make models available via short names
# ---------------------------------------------------------------------------
# [한국어] 단축명 → 로컬 모델 경로 매핑 딕셔너리.
# 이 예제는 특정 서버 경로를 하드코딩하고 있다.
# 범용 실행을 위해서는 Hub ID("facebook/opt-125m")를 사용하거나
# --model 옵션으로 절대 경로를 직접 지정한다.
_MODEL_PATHS: dict[str, str] = {
    "opt": "/home/jianzhnie/llmtuner/hfhub/models/facebook/opt-125m",
    # [한국어] OPT-125M: 경량 causal LM, NPU 기능 검증용
    "qwen": "/home/jianzhnie/llmtuner/hfhub/models/Qwen/Qwen3-0.6B",
    # [한국어] Qwen3-0.6B: 최소 Qwen3 모델
    "qwen3": "/home/jianzhnie/llmtuner/hfhub/models/Qwen/Qwen3-0.6B",
    # [한국어] "qwen3" 단축명도 동일 경로로 매핑
    "qwen3-1.7b": "/home/jianzhnie/llmtuner/hfhub/models/Qwen/Qwen3-1.7B",
    # [한국어] Qwen3-1.7B: 중형 모델
    "qwen3-4b": "/home/jianzhnie/llmtuner/hfhub/models/Qwen/Qwen3-4B",
    # [한국어] Qwen3-4B: TP=4에서 효과적
    "gpt2": "/home/jianzhnie/llmtuner/hfhub/models/openai-community/gpt2",
    # [한국어] GPT-2: 소형 모델, 빠른 NPU 기능 테스트용
}

_DEFAULT_MODEL = "opt"  # [한국어] --model 미지정 시 사용되는 기본 모델 단축명

# [한국어] 배치 추론에 사용할 4개 프롬프트.
_PROMPTS = [
    "Hello, who are you?",                        # [한국어] 자기 소개 질의
    "What is the capital of China?",              # [한국어] 사실 정보 질의
    "Tell me a short joke.",                      # [한국어] 창의적 생성 질의
    "Explain quantum computing in one sentence.", # [한국어] 과학 개념 요약 질의
]


# [한국어]
# resolve_model - 단축명 또는 경로를 실제 모델 경로로 변환한다.
#
# @name_or_path: "opt", "qwen" 같은 단축명, 로컬 디렉토리 경로, 또는 HuggingFace Hub ID.
# @return: 변환된 모델 경로 문자열.
#
# 변환 우선순위:
#   1. _MODEL_PATHS 딕셔너리에 있으면 대응 경로 반환.
#   2. 로컬 디렉토리이면 그대로 반환.
#   3. 그 외 (Hub ID 등): 그대로 반환.
#
# 호출 체인: main() → resolve_model(args.model)
def resolve_model(name_or_path: str) -> str:
    """Resolve a short name to a full path, or return the path unchanged."""
    if name_or_path in _MODEL_PATHS:
        # [한국어] 단축명이면 매핑된 경로 반환
        return _MODEL_PATHS[name_or_path]
    if Path(name_or_path).is_dir():
        # [한국어] 로컬 디렉토리이면 그대로 반환
        return name_or_path
    # Allow HuggingFace hub IDs (e.g. facebook/opt-125m)
    return name_or_path  # [한국어] Hub ID로 간주하고 그대로 반환


# [한국어]
# parse_args - CLI 인수를 파싱해 Namespace 객체를 반환한다.
#
# @return: argparse.Namespace. 속성:
#   - model: 단축명 또는 경로
#   - dtype: "float16" | "float32" | "bfloat16"
#   - max_tokens: 최대 생성 토큰 수
#   - temperature: 샘플링 온도
#   - top_p: Nucleus sampling 임계값
#   - top_k: Top-k 필터링 개수
#   - max_model_len: 최대 컨텍스트 길이
#   - max_seqs: 최대 동시 시퀀스 수
#   - tp: Tensor Parallel 크기 (1이면 단일 NPU)
#   - flash_attn: NPU FlashAttention 활성화 여부
#   - no_eager: True면 enforce_eager=False (CUDA Graph 활성화)
#   - prompt: 추가 프롬프트 목록 (repeatable)
#
# 호출 체인: main() → parse_args()
def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="mini-vLLM NPU Inference Example")
    p.add_argument(
        "--model",
        default=_DEFAULT_MODEL,
        help=f"Model short name ({', '.join(_MODEL_PATHS)}) or path",
        # [한국어] 가능한 단축명 목록을 help에 포함
    )
    p.add_argument(
        "--dtype", default="float16", choices=["float16", "float32", "bfloat16"]
    )
    # [한국어] NPU는 float16 및 bfloat16 지원. 기본값 float16.
    p.add_argument("--max-tokens", type=int, default=64)
    # [한국어] 시퀀스당 최대 생성 토큰 수
    p.add_argument("--temperature", type=float, default=0.7)
    # [한국어] 샘플링 온도
    p.add_argument("--top-p", type=float, default=0.95)
    # [한국어] Nucleus sampling 임계값 (기본 0.95)
    p.add_argument("--top-k", type=int, default=40)
    # [한국어] Top-k 필터링 개수 (기본 40)
    p.add_argument("--max-model-len", type=int, default=512)
    # [한국어] 최대 컨텍스트 길이. KV 캐시 블록 수 결정에 사용.
    p.add_argument("--max-seqs", type=int, default=8)
    # [한국어] 최대 동시 처리 시퀀스 수
    p.add_argument("--tp", type=int, default=1, help="Tensor parallelism size (1-8)")
    # [한국어] Tensor Parallel 크기. 1=단일 NPU, N=N개 NPU에 분산.
    # Config.tensor_parallel_size로 전달되며, DistributedManager가 HCCL로 통신 설정.
    p.add_argument(
        "--flash-attn", action="store_true", help="Enable NPU flash attention"
    )
    # [한국어] NPU FlashAttention 활성화. 설정 시 MINIVLLM_USE_NPU_FA=1 환경변수를 세트.
    # 어텐션 백엔드(attention_backend.py)가 이 변수를 읽어 npu_fused_infer_attention_score 사용.
    p.add_argument(
        "--no-eager",
        action="store_true",
        help="Disable eager mode (enable graph capture)",
    )
    # [한국어] True면 enforce_eager=False → CUDA/NPU Graph 캡처 활성화.
    # Decode 단계 GPU/NPU 연산을 정적 그래프로 캡처해 CPU 오버헤드 절감.
    p.add_argument("--prompt", action="append", help="Add a prompt (repeatable)")
    # [한국어] --prompt를 여러 번 지정하면 리스트로 수집 (action="append").
    # 미지정 시 None → main()에서 _PROMPTS 기본값 사용.
    return p.parse_args()  # [한국어] sys.argv 파싱해 Namespace 반환


# [한국어]
# print_banner - 제목 문자열을 구분선(=) 사이에 출력하는 헬퍼 함수.
#
# @title: 배너에 표시할 제목 문자열.
# @return: 없음.
#
# 호출 체인: main() → print_banner("NPU Inference: ..."), print_banner("Results")
def print_banner(title: str) -> None:
    print(f"\n{'=' * 70}")  # [한국어] 상단 구분선 (70개의 '=')
    print(f"  {title}")     # [한국어] 제목 (2칸 들여쓰기)
    print(f"{'=' * 70}")    # [한국어] 하단 구분선


# [한국어]
# main - CLI 파싱 → 환경 설정 → Config/LLM 초기화 → 추론 → 결과 출력.
#
# @return: 정상 종료 시 0. sys.exit()에 전달된다.
#
# 실행 흐름:
#   1. parse_args()로 CLI 옵션 파싱.
#   2. --flash-attn 지정 시 MINIVLLM_USE_NPU_FA=1 환경변수 설정.
#      이 환경변수는 torch 임포트 전에 설정되어야 attention_backend에서 읽힌다.
#   3. minivllm 모듈 임포트 (환경변수 설정 이후).
#   4. Config 생성: tensor_parallel_size=args.tp, enforce_eager=not args.no_eager.
#   5. LLM 초기화: TP>1이면 worker spawn + HCCL 초기화 포함.
#   6. llm.generate()로 배치 추론. 초기화 시간과 추론 시간 분리 측정.
#   7. 결과 출력: 각 프롬프트별 생성 텍스트와 전체 처리량.
#   8. `del llm`으로 NPU 메모리 및 worker 프로세스 해제.
#
# 실행 컨텍스트: Rank 0 메인 프로세스.
# TP>1이면 LLM(config) 내부에서 worker 프로세스를 spawn하므로
# main()은 Rank 0 역할만 수행한다.
#
# 호출 체인: __main__ → main() → LLM(config) → llm.generate() → 출력
def main() -> int:
    args = parse_args()  # [한국어] CLI 인수 파싱

    # Enable NPU FA if requested (must be set before first import of mini-vllm internals)
    if args.flash_attn:
        # [한국어] --flash-attn 플래그가 설정된 경우 환경변수로 NPU FA를 활성화.
        # minivllm 내부 모듈 임포트 전에 설정해야 attention_backend.py의
        # 모듈 레벨 코드가 이 값을 읽을 수 있다.
        os.environ["MINIVLLM_USE_NPU_FA"] = "1"

    from minivllm import LLM, SamplingParams   # [한국어] 환경변수 설정 후 임포트
    from minivllm.config import Config         # [한국어] 엔진 설정

    model_path = resolve_model(args.model)     # [한국어] 단축명 → 실제 경로 변환

    config = Config(
        model=model_path,                          # [한국어] 모델 경로
        max_num_seqs=args.max_seqs,                # [한국어] 최대 동시 처리 시퀀스 수
        max_model_len=args.max_model_len,          # [한국어] 최대 컨텍스트 길이
        tensor_parallel_size=args.tp,              # [한국어] TP 크기: 1=단일, N=N-way 분산
        enforce_eager=not args.no_eager,           # [한국어] --no-eager 미지정=True(eager 모드)
        trust_remote_code=True,                    # [한국어] Hub 커스텀 코드 허용
        device_memory_utilization=0.85,            # [한국어] NPU HBM 메모리의 85%를 KV 캐시에 할당
        dtype=args.dtype,                          # [한국어] 가중치 dtype (float16 기본)
    )

    sampling_params = SamplingParams(
        temperature=args.temperature,  # [한국어] 샘플링 온도
        top_p=args.top_p,             # [한국어] Nucleus sampling 임계값
        top_k=args.top_k,             # [한국어] Top-k 필터링 개수
        max_tokens=args.max_tokens,   # [한국어] 최대 생성 토큰 수
    )

    prompts = args.prompt if args.prompt else _PROMPTS
    # [한국어] --prompt 옵션으로 사용자 정의 프롬프트가 있으면 사용,
    # 없으면 기본 _PROMPTS 목록 사용

    # Header
    model_short = Path(model_path).name  # [한국어] 경로에서 모델 디렉토리 이름만 추출
    fa_status = "ON" if args.flash_attn else "OFF"
    # [한국어] FlashAttention 활성화 상태를 "ON"/"OFF"로 표시
    print_banner(f"NPU Inference: {model_short}")
    # [한국어] 배너 출력 (모델 단축명 포함)
    print(f"  Model path:    {model_path}")        # [한국어] 전체 모델 경로
    print(f"  Dtype:         {args.dtype}")        # [한국어] 가중치 dtype
    print(f"  Flash-Attn:    {fa_status}")         # [한국어] NPU FlashAttention 상태
    print(f"  TP size:       {args.tp}")           # [한국어] 텐서 병렬 크기
    print(f"  Eager mode:    {not args.no_eager}") # [한국어] CUDA/NPU Graph 비활성화 여부
    print(f"  Max tokens:    {args.max_tokens}")   # [한국어] 최대 생성 토큰 수
    print(f"  Prompts:       {len(prompts)}")      # [한국어] 처리할 프롬프트 수

    # Init
    t0 = time.perf_counter()  # [한국어] 엔진 초기화 시작 시각
    llm = LLM(config)
    # [한국어] LLM 엔진 초기화: 토크나이저 로드, 모델 가중치 NPU로 전송,
    # KV 캐시 블록 풀 NPU HBM에 할당. TP>1이면 HCCL 통신 그룹 초기화 포함.
    init_time = time.perf_counter() - t0
    # [한국어] 초기화 완료 후 경과 시간 기록
    print(f"\n  Engine init:   {init_time:.1f}s")
    # [한국어] 엔진 초기화 시간 출력. TP>1이면 worker spawn 시간 포함.

    # Inference
    t1 = time.perf_counter()  # [한국어] 추론 시작 시각 (초기화 이후)
    outputs = llm.generate(prompts, sampling_params, use_tqdm=True)
    # [한국어] 배치 추론 실행. Prefill → Decode 루프.
    # TP>1이면 Rank 0이 입력을 broadcast하고 각 Rank가 병렬로 forward를 실행한 뒤
    # RowParallel 경계에서 all-reduce로 결과를 합산한다.
    infer_time = time.perf_counter() - t1
    # [한국어] 추론 경과 시간 (초기화 제외)

    total_tokens = sum(len(o["token_ids"]) for o in outputs)
    # [한국어] 전체 배치에서 생성된 토큰 수 합계

    # Results
    print_banner("Results")  # [한국어] 결과 섹션 배너
    for prompt, output in zip(prompts, outputs, strict=False):
        # [한국어] 각 프롬프트와 대응 출력을 순서대로 출력
        text = output["text"].strip()       # [한국어] 생성 텍스트 (앞뒤 공백 제거)
        tokens = len(output["token_ids"])   # [한국어] 이 시퀀스의 생성 토큰 수
        print(f"\n  [{tokens}t] Q: {prompt[:80]}")
        # [한국어] 생성 토큰 수와 프롬프트 (최대 80자) 출력
        print(f"         A: {text[:200]}")
        # [한국어] 생성 텍스트 (최대 200자) 출력

    print(
        f"\n  Total: {total_tokens} tokens in {infer_time:.2f}s "
        f"({total_tokens / infer_time:.1f} tok/s)"
    )
    # [한국어] 총 생성 토큰, 추론 시간, 처리량 출력
    print(f"  Init + Inference: {init_time + infer_time:.1f}s")
    # [한국어] 초기화 포함 전체 시간 출력

    del llm  # [한국어] LLM 엔진 명시적 해제 → NPU HBM 메모리 반환, worker 프로세스 종료
    return 0  # [한국어] 정상 종료 코드


if __name__ == "__main__":
    sys.exit(main())  # [한국어] main()의 반환값을 프로세스 종료 코드로 전달
