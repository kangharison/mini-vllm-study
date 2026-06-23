"""
NPU Graph quick check — verify NPU runtime and flash attention availability.

Usage:
    python examples/check_npu_graph.py
"""

# [한국어 설명] NPU 환경 및 FlashAttention API 가용성 확인 예제 (examples/check_npu_graph.py)
#
# === 파일의 역할 ===
# 이 파일은 Huawei Ascend NPU 실행 환경을 빠르게 검증하는 진단 스크립트다.
# NPU 디바이스 존재 여부를 확인하고, torch_npu가 제공하는 FlashAttention
# 관련 4가지 API의 가용성을 점검한다. 또한 실제 SDPA(Scaled Dot-Product
# Attention) 순전파를 수행해 기능적 동작 여부를 확인한다.
# 문제가 발생하면 sys.exit(1)로 명확한 실패 신호를 반환한다.
#
# === 전체 아키텍처에서의 위치 ===
# 실행 흐름: check_npu_graph() → is_torch_npu_available() 체크
#   → torch_npu API 목록 순회 → SDPA 순전파 테스트
# 이 파일은 독립 진단 도구로, mini-vLLM 엔진(LLM/LLMEngine)을 전혀
# 사용하지 않는다. NPU 환경 설정 직후 가장 먼저 실행하는 검증 스크립트다.
# 실행 컨텍스트: 단일 프로세스, NPU:0 디바이스.
#
# === 타 모듈과의 연결 ===
# 의존:
#   - minivllm.utils.device.is_torch_npu_available(): NPU 가용성 감지 유틸.
#     내부에서 torch.npu 모듈 존재 여부와 device_count()를 확인한다.
#   - torch_npu (외부 패키지): Huawei Ascend NPU용 PyTorch 확장.
#     npu_fusion_attention, npu_incre_flash_attention 등의 커널을 제공.
#   - torch.nn.functional.scaled_dot_product_attention: PyTorch 표준 SDPA.
#     NPU에서는 torch_npu 백엔드가 이 연산을 가로채(override) 처리한다.
#
# === 주요 함수/구조체 요약 ===
# check_npu_graph(): NPU 환경 전체를 순차 검증하는 메인 함수.
#   1) NPU 디바이스 수/이름 확인
#   2) torch_npu의 4가지 FA API 가용성 출력
#   3) float16 텐서로 SDPA 순전파 수행 후 출력 형상 검증

import sys  # [한국어] sys.exit(1)로 SDPA 테스트 실패 시 명시적 오류 코드 반환

import torch  # [한국어] 텐서 생성(randn) 및 NPU 디바이스 API(torch.npu.*)에 사용

from minivllm.utils.device import is_torch_npu_available
# [한국어] mini-vLLM의 디바이스 추상화 유틸에서 NPU 가용성 감지 함수 임포트.
# 이 함수는 torch.npu 모듈이 존재하고 device_count() > 0인지 확인한다.


# [한국어]
# check_npu_graph - NPU 실행 환경과 FlashAttention API를 순차 검증한다.
#
# @return: 없음 (None). 실패 시 sys.exit(1)로 비정상 종료.
#
# 이 함수의 동작 단계:
#   1. is_torch_npu_available()으로 NPU 디바이스 유무를 확인한다.
#      NPU 없으면 스킵 메시지 출력 후 정상 반환.
#   2. torch.npu.device_count()와 get_device_name(0)으로 NPU 정보를 출력한다.
#   3. torch_npu 임포트를 시도하고, 4가지 FA API 각각에 대해 hasattr()로
#      존재 여부를 확인한 후 "AVAILABLE" / "not available" 상태를 출력한다.
#      API 분류:
#        - npu_fusion_attention: 훈련 + 기본 Prefill 지원
#        - npu_incre_flash_attention: 점증적(Incremental) Decode (구버전)
#        - npu_prompt_flash_attention: Prefill 전용 (구버전)
#        - npu_fused_infer_attention_score: 추론 통합 API (권장, 최신)
#   4. NPU:0에서 float16 Q/K/V 텐서로 SDPA를 실행하고 출력 형상을 검증한다.
#      실패 시 sys.exit(1)로 종료.
#
# 실행 컨텍스트: 단일 메인 프로세스, NPU:0 디바이스.
# 호출 체인: __main__ → check_npu_graph()
def check_npu_graph() -> None:
    print("Checking NPU environment...", flush=True)
    # [한국어] 버퍼 없이 즉시 출력 (flush=True). 리다이렉션된 파이프에서도 실시간 확인 가능.

    if not is_torch_npu_available():
        # [한국어] NPU 디바이스가 없거나 torch.npu 모듈이 설치되지 않은 경우.
        # 에러로 처리하지 않고 스킵 메시지 출력 후 정상 반환(CPU 환경에서도 실행 가능).
        print("NPU not available — skipping NPU checks.", flush=True)
        return

    print(f"NPU devices: {torch.npu.device_count()}", flush=True)
    # [한국어] 시스템에서 인식된 NPU 디바이스 수 출력. 텐서 병렬 사용 가능 수를 확인하는 용도.
    print(f"Device name: {torch.npu.get_device_name(0)}", flush=True)
    # [한국어] NPU:0 디바이스 이름 출력 (예: "Ascend 910B"). 드라이버가 정상 작동 중인지 확인.

    # Check NPU Flash Attention APIs
    print("\nNPU Flash Attention API check:", flush=True)
    # [한국어] torch_npu가 제공하는 FlashAttention 관련 API 가용성 체크 시작.
    try:
        import torch_npu
        # [한국어] Huawei Ascend NPU용 PyTorch 확장 패키지 임포트.
        # 설치되지 않으면 ImportError 발생 → 아래 except 블록에서 처리.

        apis = {
            "npu_fusion_attention": "Training + basic prefill",
            # [한국어] 훈련 및 기본 Prefill 지원 API. 순전파+역전파 모두 지원.
            "npu_incre_flash_attention": "Incremental decode (legacy)",
            # [한국어] Decode 단계의 점증적 FlashAttention. 구버전 API로, 새 코드에서는 비권장.
            "npu_prompt_flash_attention": "Prefill (legacy)",
            # [한국어] Prefill 전용 FlashAttention. 구버전 API로, 새 코드에서는 비권장.
            "npu_fused_infer_attention_score": "Unified inference (recommended)",
            # [한국어] 추론(Prefill+Decode) 통합 API. 최신 버전의 권장 API.
            # mini-vLLM의 models/layers/npu_flash_attention.py에서 이 API를 주로 사용.
        }
        for api, desc in apis.items():
            # [한국어] 각 API 이름에 대해 torch_npu 모듈에 해당 속성이 있는지 확인
            available = hasattr(torch_npu, api)
            # [한국어] hasattr()로 torch_npu에 해당 함수가 존재하는지 동적 검사
            status = "AVAILABLE" if available else "not available"
            # [한국어] 가용성에 따라 상태 문자열 결정
            print(f"  {api}: {status}  ({desc})", flush=True)
            # [한국어] API 이름, 가용성 상태, 설명을 한 줄로 출력
    except ImportError:
        # [한국어] torch_npu 패키지가 설치되지 않은 경우.
        # `pip install torch-npu` 또는 NPU SDK 설치가 필요한 상황임을 알린다.
        print("  torch_npu not importable", flush=True)

    # Quick functional test
    print("\nFunctional check: attention forward pass...", flush=True)
    # [한국어] API 존재 여부를 넘어, 실제로 텐서 연산이 정상 동작하는지 검증.
    device = torch.device("npu:0")
    # [한국어] 첫 번째 NPU 디바이스(인덱스 0)를 대상 디바이스로 설정.
    B, H, S, D = 2, 4, 128, 64
    # [한국어] B=배치크기(2), H=헤드 수(4), S=시퀀스 길이(128), D=헤드 차원(64).
    # 실제 모델보다 소형 치수로 빠른 기능 검증 수행.

    q = torch.randn(B, H, S, D, device=device, dtype=torch.float16)
    # [한국어] Query 텐서: shape=(2,4,128,64), dtype=float16, device=npu:0.
    # float16을 사용하는 이유: NPU FlashAttention 커널이 float16 입력을 요구함.
    k = torch.randn(B, H, S, D, device=device, dtype=torch.float16)
    # [한국어] Key 텐서: Query와 동일한 shape. 어텐션 스코어 계산에 사용.
    v = torch.randn(B, H, S, D, device=device, dtype=torch.float16)
    # [한국어] Value 텐서: Query와 동일한 shape. 어텐션 출력 가중합에 사용.

    try:
        out = torch.nn.functional.scaled_dot_product_attention(q, k, v, is_causal=True)
        # [한국어] PyTorch 표준 SDPA 실행. is_causal=True로 인과 마스크(causal mask) 적용
        # (현재 위치 이후 토큰을 보지 못하도록 상삼각 마스킹).
        # NPU 환경에서는 torch_npu가 이 연산을 가로채 NPU 최적화 커널로 실행한다.
        assert out.shape == (B, H, S, D), f"Unexpected shape: {out.shape}"
        # [한국어] SDPA 출력 형상 검증: (B, H, S, D)를 유지해야 함.
        # 형상이 다르면 커널 구현 버그 또는 NPU 드라이버 문제 가능성.
        print(f"  SDPA output shape: {out.shape} — PASSED", flush=True)
        # [한국어] 검증 통과 메시지 출력
    except Exception as e:
        # [한국어] SDPA 실행 중 예외 발생 (드라이버 오류, 메모리 부족, 형상 불일치 등).
        print(f"  SDPA functional check FAILED: {e}", flush=True)
        # [한국어] 구체적인 예외 메시지를 출력해 디버깅에 활용
        sys.exit(1)
        # [한국어] 기능 검증 실패 시 비정상 종료 코드(1) 반환.
        # CI 파이프라인에서 NPU 환경 이상을 자동 감지하는 용도로 사용.

    print("\nNPU environment: OK", flush=True)
    # [한국어] 모든 검증 통과 → NPU 환경 정상 메시지 출력


if __name__ == "__main__":
    check_npu_graph()
    # [한국어] 스크립트 직접 실행 시 check_npu_graph() 호출.
    # 정상이면 암묵적으로 종료 코드 0 반환, SDPA 실패 시 sys.exit(1).
