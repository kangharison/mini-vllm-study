"""
NPU Flash Attention Example — compare eager vs NPU flash attention.

Runs the same prompts with and without NPU flash attention and reports
speedup. Also exercises the low-level attention layer on NPU.

Usage:
    python examples/npu_flash_attention_example.py                        # quick check
    python examples/npu_flash_attention_example.py --benchmark            # full bench
    python examples/npu_flash_attention_example.py --model qwen --benchmark
    python examples/npu_flash_attention_example.py --skip-low-level       # LLM only
"""

# [한국어 설명] NPU FlashAttention vs Eager 어텐션 비교 예제 (examples/npu_flash_attention_example.py)
#
# === 파일의 역할 ===
# 이 파일은 Huawei Ascend NPU에서 (1) 저수준 Attention 레이어를 직접 호출해
# Prefill/Decode 경로를 검증하고, (2) Eager 어텐션과 NPU FlashAttention의
# 추론 성능을 벤치마크하는 종합 예제 스크립트다.
# --benchmark 플래그로 두 모드를 순차 실행해 속도 향상(speedup)을 측정하며,
# 기본(빠른) 모드에서는 Eager로만 빠른 추론 결과를 확인한다.
# --skip-low-level으로 저수준 Attention 레이어 데모를 생략할 수 있다.
#
# === 전체 아키텍처에서의 위치 ===
# 실행 흐름:
#   main() → check_npu() → torch.npu.set_device(0)
#     → (not skip_low_level) demo_attention_prefill_decode()
#         → Attention 레이어 직접 호출 (Prefill + Decode 경로)
#     → (benchmark) demo_llm_benchmark(model_path, max_tokens)
#         → run_llm_benchmark(model_path, max_tokens, use_fa=False) (Eager)
#         → run_llm_benchmark(model_path, max_tokens, use_fa=True)  (NPU FA)
#         → 속도 비교 출력
#     → (not benchmark) 빠른 Eager 추론
# 이 파일은 사용자 인터페이스 계층에 위치하며, 내부 Attention 레이어에
# 직접 접근하는 드문 예제다.
# 실행 컨텍스트: 단일 프로세스, NPU:0.
#
# === 타 모듈과의 연결 ===
# 의존:
#   - minivllm.models.layers.attention.Attention: 저수준 어텐션 레이어.
#     Prefill 경로: flash_attn_varlen_func 또는 NPU FlashAttention.
#     Decode 경로: flash_attn_with_kvcache 또는 NPU FlashAttention.
#   - minivllm.utils.context.set_context/reset_context: contextvars 기반 추론 컨텍스트.
#     Attention 레이어가 is_prefill 분기, slot_mapping, block_tables 등을 읽는 방식.
#   - minivllm.LLM/SamplingParams/Config: 고수준 추론 API.
#   - MINIVLLM_USE_NPU_FA 환경변수: attention_backend.py에서 읽혀
#     NPU FlashAttention 사용 여부 결정.
#
# === 주요 함수/구조체 요약 ===
# resolve_model(name): 단축명 → 실제 모델 경로 변환.
# check_npu(): NPU 가용성 확인. 없으면 False 반환.
# parse_args(): CLI 옵션 파싱.
# demo_attention_prefill_decode(): Attention 레이어 저수준 Prefill+Decode 검증.
# run_llm_benchmark(model_path, max_tokens, use_fa): 단일 모드(Eager 또는 FA)로 추론 실행.
# demo_llm_benchmark(model_path, max_tokens): Eager vs FA 비교 벤치마크.
# main(): 전체 실행 흐름 조율.

from __future__ import annotations  # [한국어] 지연 annotation 평가

import argparse   # [한국어] CLI 인수 파싱
import os         # [한국어] 환경변수 조작 (MINIVLLM_USE_NPU_FA)
import sys        # [한국어] 프로세스 종료 코드
import time       # [한국어] 경과 시간 측정
from pathlib import Path  # [한국어] 모델 경로에서 이름 추출

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
# [한국어] 단축명 → 로컬 모델 경로 매핑.
# 특정 서버의 로컬 경로가 하드코딩되어 있다. 다른 환경에서는 --model로 절대 경로 지정.
_MODEL_PATHS: dict[str, str] = {
    "opt": "/home/jianzhnie/llmtuner/hfhub/models/facebook/opt-125m",
    # [한국어] OPT-125M: 경량 causal LM
    "qwen": "/home/jianzhnie/llmtuner/hfhub/models/Qwen/Qwen3-0.6B",
    # [한국어] Qwen3-0.6B: FA 벤치마크에 적합한 경량 모델
    "qwen3": "/home/jianzhnie/llmtuner/hfhub/models/Qwen/Qwen3-0.6B",
    # [한국어] "qwen3" 단축명도 동일 경로
    "qwen3-1.7b": "/home/jianzhnie/llmtuner/hfhub/models/Qwen/Qwen3-1.7B",
    # [한국어] Qwen3-1.7B: FA 효과가 더 두드러지는 중형 모델
    "qwen3-4b": "/home/jianzhnie/llmtuner/hfhub/models/Qwen/Qwen3-4B",
    # [한국어] Qwen3-4B: 대형 모델, FA 이점 극대화
}

_DEFAULT_MODEL = "opt"  # [한국어] 기본 모델 단축명

# [한국어] 벤치마크에 사용할 3개 프롬프트.
_PROMPTS = [
    "Hello, who are you?",           # [한국어] 자기 소개
    "What is the capital of China?", # [한국어] 사실 정보
    "Tell me a short joke.",         # [한국어] 창의적 생성
]


# [한국어]
# resolve_model - 단축명을 실제 모델 경로로 변환한다.
#
# @name: 단축명 또는 경로/Hub ID.
# @return: 변환된 경로. 딕셔너리에 없으면 입력값 그대로 반환.
#
# 호출 체인: main() → resolve_model(args.model)
def resolve_model(name: str) -> str:
    return _MODEL_PATHS.get(name, name)
    # [한국어] 딕셔너리에 있으면 매핑된 경로, 없으면 입력값 그대로


# [한국어]
# check_npu - NPU 디바이스 가용성을 확인하고 디바이스 정보를 출력한다.
#
# @return: NPU가 사용 가능하면 True, 없으면 False.
#
# 이 함수는 torch.npu 모듈의 존재 여부와 is_available()을 확인한다.
# 확인 실패 시 에러 메시지를 출력하고 False를 반환해 main()이 일찍 종료하도록 한다.
#
# 호출 체인: main() → check_npu() → (False면 return 1)
def check_npu() -> bool:
    """Verify NPU is available."""
    import torch  # [한국어] NPU API 접근을 위해 임포트

    if not hasattr(torch, "npu") or not torch.npu.is_available():
        # [한국어] torch.npu 모듈이 없거나 NPU 디바이스를 찾을 수 없는 경우
        print("ERROR: NPU not available.")
        return False
    count = torch.npu.device_count()  # [한국어] 인식된 NPU 디바이스 수
    print(f"NPU: {torch.npu.get_device_name(0)}, {count} device(s)")
    # [한국어] NPU 이름과 디바이스 수 출력. 예: "NPU: Ascend 910B, 4 device(s)"
    return True  # [한국어] NPU 사용 가능


# [한국어]
# parse_args - CLI 인수를 파싱해 Namespace 객체를 반환한다.
#
# @return: argparse.Namespace. 속성:
#   - model: 단축명 또는 경로
#   - max_tokens: 최대 생성 토큰 수
#   - skip_low_level: True면 저수준 어텐션 데모 건너뜀
#   - benchmark: True면 Eager vs FA 전체 벤치마크 실행
#
# 호출 체인: main() → parse_args()
def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="NPU Flash Attention Example")
    p.add_argument(
        "--model",
        default=_DEFAULT_MODEL,
        help=f"Model short name ({', '.join(_MODEL_PATHS)}) or path",
    )
    # [한국어] 모델 단축명 또는 절대 경로. 기본값은 OPT-125M.
    p.add_argument("--max-tokens", type=int, default=48)
    # [한국어] 벤치마크 시 최대 생성 토큰 수
    p.add_argument(
        "--skip-low-level",
        action="store_true",
        help="Skip low-level attention layer demos",
    )
    # [한국어] 저수준 Attention 레이어 데모를 건너뛰고 LLM 레벨 추론만 실행
    p.add_argument(
        "--benchmark",
        action="store_true",
        help="Run full benchmark (eager vs FA comparison)",
    )
    # [한국어] True면 Eager와 NPU FA를 모두 실행해 속도 비교.
    # False(기본)면 빠른 Eager 추론만 실행.
    return p.parse_args()  # [한국어] sys.argv 파싱해 Namespace 반환


# ---------------------------------------------------------------------------
# Low-level attention layer demo
# ---------------------------------------------------------------------------


# [한국어]
# demo_attention_prefill_decode - Attention 레이어의 Prefill과 Decode 경로를 직접 검증한다.
#
# @return: 없음. 결과를 stdout에 출력한다.
#
# 이 함수의 목적:
#   mini-vLLM의 Attention 레이어(models/layers/attention.py)가 NPU에서
#   올바르게 동작하는지 LLM 전체 없이 직접 검증한다.
#   set_context()로 추론 컨텍스트를 수동으로 구성하고 attn.forward()를 호출한다.
#
# Prefill 단계 검증:
#   - 2개 시퀀스(길이 4, 6)를 패킹한 total_tokens=10 텐서로 Q/K/V 구성.
#   - set_context(is_prefill=True, cum_seqlens_q, cum_seqlens_k, slot_mapping)으로
#     컨텍스트 설정. Attention 레이어가 cum_seqlens를 사용해 각 시퀀스 경계를 파악.
#   - attn(q, k, v) 호출 → FlashAttention Prefill 커널 실행.
#   - 출력 형상 확인: (total_tokens, num_heads, head_dim).
#
# Decode 단계 검증:
#   - 배치 크기 2, 블록 크기 16, 4개 블록으로 k_cache/v_cache를 수동으로 설정.
#   - set_context(is_prefill=False, slot_mapping, context_lens, block_tables)으로
#     컨텍스트 설정. Attention 레이어가 block_tables로 KV 캐시 블록을 조회.
#   - slot_mapping=[0, 16]: 현재 토큰의 KV를 블록 0의 슬롯 0과 블록 1의 슬롯 0에 저장.
#     (slot = block_id * block_size + offset 공식에서 16 = 1 * 16 + 0)
#   - context_lens=[3, 5]: 각 시퀀스의 현재까지 생성된 토큰 수.
#   - block_tables=[[0,-1],[1,2]]: 시퀀스별 KV 캐시 블록 ID 목록.
#     -1은 미할당 슬롯을 의미.
#
# 실행 컨텍스트: 단일 프로세스, NPU:0.
# 주의: attn.k_cache, attn.v_cache를 수동으로 설정하는 것은 테스트 전용.
#       실제 추론에서는 InferenceExecutor가 이를 관리한다.
#
# 호출 체인: main() → demo_attention_prefill_decode()
#   → set_context() → attn(q, k, v) → reset_context()
def demo_attention_prefill_decode() -> None:
    """Exercise Attention layer prefill and decode paths on NPU."""
    from minivllm.models.layers.attention import Attention
    # [한국어] 저수준 어텐션 레이어 임포트. 어텐션 백엔드(Eager/FlashAttn/NPU FA) 선택 포함.
    from minivllm.utils.context import reset_context, set_context
    # [한국어] contextvars 기반 추론 컨텍스트 설정/해제 함수.
    # Attention 레이어는 get_context()로 이 값을 읽어 Prefill/Decode를 분기한다.

    print("\n" + "=" * 60)
    print("  Low-level: Attention Layer (Prefill + Decode)")
    print("=" * 60)

    import torch  # [한국어] 텐서 생성 및 NPU 디바이스 API

    num_heads, head_dim, num_kv_heads = 8, 64, 8
    # [한국어] num_heads=8: Q 헤드 수. head_dim=64: 각 헤드 차원.
    # num_kv_heads=8: K/V 헤드 수. Multi-Head Attention(MHA)이므로 동일.
    # GQA(Grouped Query Attention)에서는 num_kv_heads < num_heads.
    scale = 1.0 / (head_dim**0.5)
    # [한국어] 어텐션 스케일 팩터: 1/√d_k. Q·K^T 내적 값을 정규화해
    # 소프트맥스 포화(saturation)를 방지한다. d_k=64이므로 scale=0.125.
    device = torch.device("npu:0")  # [한국어] 첫 번째 NPU 디바이스 지정

    attn = Attention(
        num_heads=num_heads,      # [한국어] Q 헤드 수
        head_dim=head_dim,        # [한국어] 헤드 차원 (d_k)
        scale=scale,              # [한국어] 어텐션 스케일 1/√d_k
        num_kv_heads=num_kv_heads,  # [한국어] K/V 헤드 수
    )
    # [한국어] Attention 레이어 초기화. 내부에서 어텐션 백엔드
    # (EagerAttentionBackend / FlashAttentionBackend / NPUFlashAttentionBackend 등)를
    # 환경에 따라 자동 선택한다.
    print(f"  Backend: {attn.backend.__class__.__name__}")
    # [한국어] 선택된 어텐션 백엔드 이름 출력. 예: "NPUFlashAttentionBackend"

    # --- Prefill ---
    print("\n  --- Prefill (packed, 2 sequences) ---")
    # [한국어] Prefill: 2개 시퀀스를 패킹(packing)해 하나의 텐서로 처리.
    # mini-vLLM의 Prefill은 가변 길이 시퀀스를 연결(concatenate)해 배치로 처리한다.
    batch_sizes = [4, 6]  # [한국어] 시퀀스 1: 4토큰, 시퀀스 2: 6토큰
    total_tokens = sum(batch_sizes)   # [한국어] 패킹된 전체 토큰 수 = 10
    max_s = max(batch_sizes)          # [한국어] 최대 시퀀스 길이 = 6 (attention mask 계산에 사용)

    q = torch.randn(
        total_tokens, num_heads, head_dim, device=device, dtype=torch.float16
    )
    # [한국어] Q 텐서: shape=(10, 8, 64), dtype=float16, device=npu:0.
    # 10개 토큰이 패킹되어 있음. (시퀀스 1의 4토큰 + 시퀀스 2의 6토큰)
    k = torch.randn(
        total_tokens, num_kv_heads, head_dim, device=device, dtype=torch.float16
    )
    # [한국어] K 텐서: shape=(10, 8, 64). Q와 동일한 패킹 구조.
    v = torch.randn(
        total_tokens, num_kv_heads, head_dim, device=device, dtype=torch.float16
    )
    # [한국어] V 텐서: shape=(10, 8, 64). Q와 동일한 패킹 구조.

    cum = torch.tensor([0, 4, 10], dtype=torch.int32, device=device)
    # [한국어] 누적 시퀀스 길이(cumulative sequence lengths) 텐서.
    # [0, 4, 10]: 시퀀스 경계를 나타냄.
    #   - 시퀀스 0: 토큰 [0, 4) → cum[0]=0, cum[1]=4
    #   - 시퀀스 1: 토큰 [4, 10) → cum[1]=4, cum[2]=10
    # FlashAttention varlen 커널이 이 정보로 각 시퀀스에 독립적인 인과 마스크 적용.
    set_context(
        is_prefill=True,     # [한국어] Prefill 단계임을 컨텍스트에 명시
        max_seqlen_q=max_s,  # [한국어] Q의 최대 시퀀스 길이 (= 6)
        max_seqlen_k=max_s,  # [한국어] K의 최대 시퀀스 길이 (= 6)
        cum_seqlens_q=cum,   # [한국어] Q의 누적 시퀀스 길이
        cum_seqlens_k=cum,   # [한국어] K의 누적 시퀀스 길이
        slot_mapping=torch.arange(total_tokens, device=device),
        # [한국어] slot_mapping: 각 토큰의 KV를 저장할 물리 슬롯 번호.
        # arange(10) = [0,1,...,9]: i번째 토큰을 KV 캐시의 슬롯 i에 저장.
        # slot = block_id * block_size + intra_block_offset 공식으로 매핑됨.
    )
    with torch.no_grad():
        # [한국어] 추론 중이므로 역전파 불필요. no_grad()로 그래디언트 계산 비활성화.
        out = attn(q, k, v)
        # [한국어] Attention 레이어 순전파. 내부에서 get_context().is_prefill=True를 읽어
        # Prefill 경로(flash_attn_varlen_func 또는 NPU FlashAttention Prefill API)를 선택.
    reset_context()  # [한국어] contextvars 컨텍스트 초기화. 다음 연산을 위해 정리.
    print(f"  q={list(q.shape)}  k={list(k.shape)}  v={list(v.shape)}")
    # [한국어] 입력 텐서 형상 출력: [10, 8, 64]
    print(f"  out={list(out.shape)}  device={out.device}")
    # [한국어] 출력 형상 출력: [10, 8, 64] (입력과 동일 형상), device=npu:0

    # --- Decode ---
    print("\n  --- Decode (batch=2, block_size=16) ---")
    # [한국어] Decode: 배치 크기 2, 각 시퀀스에서 새 토큰 1개씩 처리.
    # KV 캐시에서 과거 토큰들의 K/V를 조회하며 어텐션을 계산한다.
    block_size, num_blocks = 16, 4
    # [한국어] block_size=16: KV 캐시 한 블록에 저장되는 토큰 수.
    # num_blocks=4: 테스트에 사용할 KV 캐시 블록 수.
    attn.k_cache = torch.randn(
        num_blocks,       # [한국어] 블록 수 (4개)
        block_size,       # [한국어] 블록당 토큰 수 (16개)
        num_kv_heads,     # [한국어] K 헤드 수 (8개)
        head_dim,         # [한국어] 헤드 차원 (64)
        device=device,
        dtype=torch.float16,
    )
    # [한국어] K 캐시: shape=(4, 16, 8, 64). 4개 블록 × 16 토큰 × 8 헤드 × 64 차원.
    # 실제 추론에서는 InferenceExecutor가 사전 할당한 캐시를 Attention 레이어에 주입.
    # 여기서는 테스트를 위해 랜덤값으로 직접 초기화.
    attn.v_cache = torch.randn(
        num_blocks,
        block_size,
        num_kv_heads,
        head_dim,
        device=device,
        dtype=torch.float16,
    )
    # [한국어] V 캐시: shape=(4, 16, 8, 64). K 캐시와 동일 구조.
    attn._cache_initialized = True
    # [한국어] 캐시 초기화 완료 플래그. 이 플래그가 없으면 Attention 레이어가
    # 캐시 미할당 상태로 판단해 오류를 발생시킬 수 있다.

    q_d = torch.randn(2, num_heads, head_dim, device=device, dtype=torch.float16)
    # [한국어] Decode의 Q 텐서: shape=(2, 8, 64). 배치 크기 2, 각 시퀀스의 현재 토큰 1개.
    k_d = torch.randn(2, num_kv_heads, head_dim, device=device, dtype=torch.float16)
    # [한국어] 현재 토큰의 K: shape=(2, 8, 64). KV 캐시에 저장될 새 K 값.
    v_d = torch.randn(2, num_kv_heads, head_dim, device=device, dtype=torch.float16)
    # [한국어] 현재 토큰의 V: shape=(2, 8, 64). KV 캐시에 저장될 새 V 값.

    set_context(
        is_prefill=False,   # [한국어] Decode 단계임을 컨텍스트에 명시
        slot_mapping=torch.tensor([0, block_size], dtype=torch.int32, device=device),
        # [한국어] slot_mapping: 현재 토큰의 K/V를 저장할 물리 슬롯.
        #   시퀀스 0: 슬롯 0 → 블록 0의 오프셋 0 (block_id=0, offset=0)
        #   시퀀스 1: 슬롯 16 → 블록 1의 오프셋 0 (block_id=1, offset=0)
        #   공식: slot = block_id * block_size + intra_block_offset
        context_lens=torch.tensor([3, 5], dtype=torch.int32, device=device),
        # [한국어] 각 시퀀스의 현재까지 처리된 토큰 수(컨텍스트 길이).
        #   시퀀스 0: 3개 토큰의 KV가 이미 캐시에 있음.
        #   시퀀스 1: 5개 토큰의 KV가 이미 캐시에 있음.
        #   Decode 어텐션 커널은 이 길이만큼 KV 캐시를 조회한다.
        block_tables=torch.tensor([[0, -1], [1, 2]], dtype=torch.int32, device=device),
        # [한국어] 각 시퀀스가 사용하는 KV 캐시 블록 ID 목록.
        #   시퀀스 0: 블록 [0, -1] → 블록 0만 사용, -1은 미할당.
        #   시퀀스 1: 블록 [1, 2] → 블록 1과 2 사용 (5토큰 = 블록 1의 5개 슬롯).
        #   Decode 커널이 block_tables를 조회해 물리 블록 주소를 찾아 K/V를 로드.
    )
    with torch.no_grad():
        # [한국어] 역전파 불필요, 그래디언트 계산 비활성화
        out = attn(q_d, k_d, v_d)
        # [한국어] Decode 경로 어텐션 실행.
        # 내부에서 is_prefill=False를 읽어 Decode 커널 선택.
        # 1) k_d, v_d를 slot_mapping이 가리키는 캐시 슬롯에 저장.
        # 2) block_tables를 이용해 과거 K/V를 KV 캐시에서 로드.
        # 3) q_d와 캐시의 K/V로 어텐션 계산 → 출력 반환.
    reset_context()  # [한국어] 컨텍스트 초기화
    print(f"  q={list(q_d.shape)}  out={list(out.shape)}")
    # [한국어] 입력 Q 형상 (2, 8, 64)과 출력 형상 (2, 8, 64) 출력
    print("  Low-level attention demo: PASSED")
    # [한국어] 저수준 어텐션 검증 통과 메시지


# ---------------------------------------------------------------------------
# LLM inference benchmark
# ---------------------------------------------------------------------------


# [한국어]
# run_llm_benchmark - Eager 또는 NPU FlashAttention 모드로 LLM 추론을 실행하고 통계를 반환한다.
#
# @model_path: 실제 모델 경로.
# @max_tokens: 최대 생성 토큰 수.
# @use_fa: True면 MINIVLLM_USE_NPU_FA=1 설정 후 NPU FA 사용.
#           False면 환경변수 제거 후 Eager 어텐션 사용.
# @return: 통계 딕셔너리:
#   {"init_s": float, "infer_s": float, "tokens": int, "tok_s": float, "texts": list[str]}
#
# NPU FlashAttention 활성화 방법:
#   MINIVLLM_USE_NPU_FA 환경변수를 "1"로 설정하면 attention_backend.py가
#   이 값을 읽어 NPUFlashAttentionBackend를 선택한다. 이 백엔드는
#   npu_fused_infer_attention_score (최신 API) 또는 npu_prompt/incre_flash_attention
#   (구버전 API)를 사용한다.
#   BNSD(Batch, Num_heads, Sequence, Dim) 레이아웃을 요구하며,
#   일반 NHSD 레이아웃과 다르므로 입력 텐서를 전치(transpose)해야 한다.
#
# 주의: 각 호출마다 LLM을 새로 초기화한다. 두 모드 간 공정한 비교를 위해
#       동일한 Config를 사용하지만 어텐션 백엔드만 다르다.
#
# 실행 컨텍스트: 단일 프로세스, NPU:0. TP=1이므로 worker 없음.
#
# 호출 체인: demo_llm_benchmark() → run_llm_benchmark(model_path, max_tokens, use_fa=False/True)
def run_llm_benchmark(model_path: str, max_tokens: int, use_fa: bool) -> dict:
    """Run LLM inference and return timing stats."""
    if use_fa:
        # [한국어] NPU FlashAttention 활성화: 환경변수 설정.
        # 반드시 LLM 임포트 이전에 설정해야 모듈 레벨 코드에서 읽힌다.
        os.environ["MINIVLLM_USE_NPU_FA"] = "1"
    else:
        # [한국어] Eager 어텐션 모드: 환경변수 제거.
        # pop()으로 변수가 없어도 예외 없이 안전하게 제거.
        os.environ.pop("MINIVLLM_USE_NPU_FA", None)

    from minivllm import LLM, SamplingParams  # [한국어] 환경변수 설정 후 임포트 (지연 로드)
    from minivllm.config import Config        # [한국어] 엔진 설정

    config = Config(
        model=model_path,               # [한국어] 모델 경로
        max_num_seqs=8,                 # [한국어] 최대 동시 처리 시퀀스 수
        max_model_len=512,              # [한국어] 최대 컨텍스트 길이
        enforce_eager=True,             # [한국어] CUDA/NPU Graph 비활성화 (벤치마크 공정성)
        trust_remote_code=True,         # [한국어] Hub 커스텀 코드 허용
        device_memory_utilization=0.85, # [한국어] NPU HBM의 85%를 KV 캐시에 할당
        dtype="float16",                # [한국어] NPU에서 float16 사용 (FA 커널 요구사항)
    )

    params = SamplingParams(
        temperature=0.7, top_p=0.95, top_k=40, max_tokens=max_tokens
    )
    # [한국어] 벤치마크용 중간 온도 샘플링 파라미터

    t0 = time.perf_counter()  # [한국어] 엔진 초기화 시작 시각
    llm = LLM(config)
    # [한국어] LLM 초기화. 어텐션 백엔드는 MINIVLLM_USE_NPU_FA 값에 따라 결정됨.
    init_t = time.perf_counter() - t0  # [한국어] 초기화 경과 시간

    t1 = time.perf_counter()  # [한국어] 추론 시작 시각
    outputs = llm.generate(_PROMPTS, params, use_tqdm=False)
    # [한국어] 배치 추론 실행. 어텐션 레이어에서 Eager 또는 NPU FA 커널 사용.
    infer_t = time.perf_counter() - t1  # [한국어] 추론 경과 시간

    total_tokens = sum(len(o["token_ids"]) for o in outputs)
    # [한국어] 전체 배치에서 생성된 토큰 수 합계
    del llm  # [한국어] LLM 명시적 해제 → NPU HBM 반환

    return {
        "init_s": init_t,    # [한국어] 초기화 시간 (초)
        "infer_s": infer_t,  # [한국어] 추론 시간 (초)
        "tokens": total_tokens,  # [한국어] 총 생성 토큰 수
        "tok_s": total_tokens / infer_t if infer_t > 0 else 0,
        # [한국어] 처리량 (tok/s). infer_t=0이면 0 (제로 나누기 방지).
        "texts": [o["text"].strip()[:80] for o in outputs],
        # [한국어] 각 프롬프트의 생성 텍스트 (최대 80자)
    }


# [한국어]
# demo_llm_benchmark - Eager와 NPU FlashAttention 모드를 순차 실행해 성능을 비교한다.
#
# @model_path: 실제 모델 경로.
# @max_tokens: 최대 생성 토큰 수.
# @return: 없음. 결과를 stdout에 출력한다.
#
# 비교 흐름:
#   1. Eager 모드 실행: MINIVLLM_USE_NPU_FA 없이 run_llm_benchmark(use_fa=False).
#   2. NPU FA 모드 실행: MINIVLLM_USE_NPU_FA=1로 run_llm_benchmark(use_fa=True).
#   3. speedup = eager_infer_s / fa_infer_s 계산 → "FA is Nx faster" 출력.
#   4. 두 모드의 첫 번째 생성 텍스트 샘플 출력.
#
# 기대 결과: 시퀀스 길이가 길고 헤드 수가 많을수록 NPU FA의 속도 향상이 크다.
# 어텐션 연산은 O(n²) 메모리 복잡도를 가지므로 FA의 블록 단위 계산이 메모리
# 대역폭을 크게 절약한다.
#
# 호출 체인: main() → demo_llm_benchmark(model_path, max_tokens)
#   → run_llm_benchmark(use_fa=False) → run_llm_benchmark(use_fa=True) → 비교 출력
def demo_llm_benchmark(model_path: str, max_tokens: int) -> None:
    """Compare eager vs NPU flash attention."""
    print("\n" + "=" * 60)
    print("  LLM Benchmark: Eager vs Flash-Attention")
    print("=" * 60)

    model_name = Path(model_path).name  # [한국어] 경로에서 모델 이름 추출
    print(f"  Model: {model_name}  Prompts: {len(_PROMPTS)}  Max tokens: {max_tokens}")
    # [한국어] 벤치마크 설정 요약 출력

    # Eager (no FA)
    print("\n  [1/2] Running in EAGER mode (no flash-attn)...")
    # [한국어] Eager 어텐션 모드 실행 알림
    eager = run_llm_benchmark(model_path, max_tokens, use_fa=False)
    # [한국어] Eager 어텐션으로 추론. MINIVLLM_USE_NPU_FA 없음.
    print(
        f"  Init: {eager['init_s']:.1f}s  Inference: {eager['infer_s']:.2f}s  "
        f"Tokens: {eager['tokens']}  Throughput: {eager['tok_s']:.1f} tok/s"
    )
    # [한국어] Eager 모드의 초기화 시간, 추론 시간, 토큰 수, 처리량 출력

    # Flash-Attention
    print("  [2/2] Running with NPU Flash-Attention...")
    # [한국어] NPU FlashAttention 모드 실행 알림
    fa = run_llm_benchmark(model_path, max_tokens, use_fa=True)
    # [한국어] NPU FlashAttention으로 추론. MINIVLLM_USE_NPU_FA=1.
    print(
        f"  Init: {fa['init_s']:.1f}s  Inference: {fa['infer_s']:.2f}s  "
        f"Tokens: {fa['tokens']}  Throughput: {fa['tok_s']:.1f} tok/s"
    )
    # [한국어] FA 모드의 초기화 시간, 추론 시간, 토큰 수, 처리량 출력

    # Comparison
    print("\n  --- Comparison ---")
    if eager["infer_s"] > 0:
        # [한국어] Eager 추론 시간이 양수인 경우에만 speedup 계산 (제로 나누기 방지)
        speedup = (
            eager["infer_s"] / fa["infer_s"] if fa["infer_s"] > 0 else float("inf")
        )
        # [한국어] speedup = eager 추론 시간 / FA 추론 시간.
        # FA가 빠를수록 speedup > 1. FA가 느리면 speedup < 1.
        label = (
            f"FA is {speedup:.1f}x faster"
            if speedup >= 1
            else f"FA is {1 / speedup:.1f}x slower"
        )
        # [한국어] speedup >= 1이면 "FA is Nx faster", 아니면 "FA is Nx slower"
        print(f"  Eager:  {eager['infer_s']:.2f}s  ({eager['tok_s']:.1f} tok/s)")
        # [한국어] Eager 모드 추론 시간과 처리량 출력
        print(f"  FA:     {fa['infer_s']:.2f}s  ({fa['tok_s']:.1f} tok/s)")
        # [한국어] FA 모드 추론 시간과 처리량 출력
        print(f"  Result: {label}")
        # [한국어] 속도 비교 결론 출력

    # Show first output from each
    if eager["texts"]:
        # [한국어] Eager 모드의 첫 번째 프롬프트 생성 텍스트 샘플 출력
        print(f"\n  Eager sample: {eager['texts'][0][:100]!r}")
        # [한국어] !r: repr()로 이스케이프 문자 포함 표시
    if fa["texts"]:
        # [한국어] FA 모드의 첫 번째 프롬프트 생성 텍스트 샘플 출력
        print(f"  FA sample:    {fa['texts'][0][:100]!r}")
        # [한국어] 두 샘플을 비교해 의미적 동등성(semantically equivalent) 확인 가능


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


# [한국어]
# main - CLI 파싱 → NPU 확인 → 모드별 실행 → 결과 출력.
#
# @return: 성공 시 0, NPU 미가용 또는 벤치마크 실패 시 1.
#
# 실행 분기:
#   1. check_npu()로 NPU 가용성 확인. 없으면 즉시 1 반환.
#   2. torch.npu.set_device(0)으로 NPU:0 기본 디바이스 설정.
#   3. --skip-low-level 미지정이면 demo_attention_prefill_decode() 실행.
#      예외 발생 시 경고 출력 후 계속 진행.
#   4. --benchmark 지정이면 demo_llm_benchmark() 실행.
#      예외 발생 시 1 반환.
#   5. --benchmark 미지정(기본)이면 Eager 빠른 추론 실행.
#      _PROMPTS[:2]의 2개 프롬프트만 실행해 빠른 결과 확인.
#
# 실행 컨텍스트: 단일 프로세스, NPU:0.
#
# 호출 체인: __main__ → main() → check_npu() → (demo_attention_prefill_decode())
#   → (demo_llm_benchmark() 또는 빠른 추론)
def main() -> int:
    args = parse_args()  # [한국어] CLI 인수 파싱

    if not check_npu():
        # [한국어] NPU 사용 불가 → 에러 메시지 출력 후 종료 코드 1 반환
        return 1

    torch = __import__("torch")
    # [한국어] torch 임포트 (__import__로 지연 임포트 패턴).
    # torch_npu가 등록하는 custom ops가 check_npu() 이후에도 유효함.
    torch.npu.set_device(0)
    # [한국어] 현재 스레드의 기본 NPU 디바이스를 NPU:0으로 설정.
    # 이후 device="npu" 지정 시 NPU:0으로 자동 라우팅.

    model_path = resolve_model(args.model)  # [한국어] 단축명 → 실제 경로 변환

    # Low-level demos (skip with --skip-low-level)
    if not args.skip_low_level:
        # [한국어] --skip-low-level이 없으면 저수준 Attention 레이어 데모 실행
        try:
            demo_attention_prefill_decode()
            # [한국어] Prefill+Decode 경로 저수준 검증
        except Exception as e:
            # [한국어] 저수준 데모 실패 시 경고만 출력하고 계속 진행.
            # LLM 레벨 추론과 독립적이므로 여기서 실패해도 벤치마크는 실행 가능.
            print(f"\n  Low-level demo skipped: {e}")

    # LLM benchmark
    if args.benchmark:
        # [한국어] --benchmark 모드: Eager vs NPU FA 전체 비교
        try:
            demo_llm_benchmark(model_path, args.max_tokens)
        except Exception as e:
            # [한국어] 벤치마크 실패 시 에러 출력 후 1 반환
            print(f"\n  Benchmark failed: {e}")
            return 1
    else:
        # Quick run: single inference with FA
        print("\n" + "=" * 60)
        print("  Quick Inference (Eager, no FA)")
        print("=" * 60)
        os.environ.pop("MINIVLLM_USE_NPU_FA", None)
        # [한국어] NPU FA 환경변수 제거 → Eager 어텐션 모드 사용
        from minivllm import LLM, SamplingParams  # [한국어] 환경변수 설정 후 임포트
        from minivllm.config import Config

        config = Config(
            model=model_path,               # [한국어] 모델 경로
            max_num_seqs=8,                 # [한국어] 최대 동시 처리 시퀀스 수
            max_model_len=512,              # [한국어] 최대 컨텍스트 길이
            enforce_eager=True,             # [한국어] CUDA/NPU Graph 비활성화
            trust_remote_code=True,         # [한국어] Hub 커스텀 코드 허용
            device_memory_utilization=0.85, # [한국어] NPU HBM의 85%를 KV 캐시에 할당
            dtype="float16",               # [한국어] NPU에서 float16 사용
        )
        params = SamplingParams(
            temperature=0.7, top_p=0.95, top_k=40, max_tokens=args.max_tokens
        )
        # [한국어] 중간 온도 샘플링 파라미터

        llm = LLM(config)
        # [한국어] LLM 초기화. Eager 어텐션 백엔드 사용.
        t0 = time.perf_counter()  # [한국어] 추론 시작 시각
        outputs = llm.generate(_PROMPTS[:2], params, use_tqdm=True)
        # [한국어] _PROMPTS의 첫 2개 프롬프트로 빠른 추론 (전체 3개 대신 2개 사용).
        elapsed = time.perf_counter() - t0  # [한국어] 추론 경과 시간
        total = sum(len(o["token_ids"]) for o in outputs)
        # [한국어] 총 생성 토큰 수
        for p, o in zip(_PROMPTS[:2], outputs, strict=False):
            # [한국어] 각 프롬프트와 출력 텍스트 출력
            print(f"\n  Q: {p}")
            print(f"  A: {o['text'].strip()[:150]} ({len(o['token_ids'])} tokens)")
            # [한국어] 생성 텍스트 (최대 150자)와 생성 토큰 수 출력
        print(f"\n  {total} tokens in {elapsed:.2f}s ({total / elapsed:.1f} tok/s)")
        # [한국어] 총 토큰 수, 경과 시간, 처리량 출력
        del llm  # [한국어] LLM 명시적 해제 → NPU 메모리 반환

    return 0  # [한국어] 정상 종료 코드


if __name__ == "__main__":
    sys.exit(main())  # [한국어] main()의 반환값을 프로세스 종료 코드로 전달
