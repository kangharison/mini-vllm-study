# [한국어 설명] NPU FlashAttention 통합 테스트 (test_npu_attention.py)
#
# === 파일의 역할 ===
# 이 파일은 mini-vLLM의 Attention 레이어가 NPU(화웨이 Ascend 칩) 환경에서
# 올바르게 동작하는지 검증하는 테스트 모음이다. 구체적으로는 (1) NPU 하드웨어와
# torch_npu 패키지의 가용성 탐지, (2) Attention 객체의 생성 파라미터 검증(MHA/GQA/MQA),
# (3) Prefill·Decode 2단계 forward pass의 출력 텐서 형상 검증, (4) NPU OOM 에러
# 핸들링 로직 검증의 4개 영역을 다룬다. NPU가 없는 환경에서는 CPU 폴백으로
# 실행되므로, CI/CD 환경에서도 대부분의 테스트가 통과할 수 있도록 설계되어 있다.
#
# === 전체 아키텍처에서의 위치 ===
# mini-vLLM 추론 파이프라인에서 Attention 레이어는 모델의 각 Transformer 블록
# 내부에 위치하며, InferenceExecutor가 model.forward()를 호출하는 과정에서
# embed → [Attn + MLP] → logits 경로의 핵심 연산을 담당한다. 이 테스트 파일은
# 그 Attention 레이어를 직접 인스턴스화하여 독립적으로 검증한다. 실행 흐름상
# 이 테스트는 pytest → TestXxx.test_xxx → Attention.__call__ → (NPU 백엔드)
# npu_fusion_attention / npu_incre_flash_attention 순서로 호출 체인이 구성된다.
# contextvars 기반의 Context 객체를 직접 주입하여 Prefill/Decode 분기를 제어하며,
# 실제 추론 엔진(LLMEngine, Scheduler)은 개입하지 않는 단위 테스트 계층에 속한다.
#
# === 타 모듈과의 연결 ===
# - 의존 모듈: `minivllm.models.layers.attention.Attention` — 테스트 대상 클래스.
#   내부적으로 `_NPU_FLASH_ATTN_AVAILABLE` 플래그에 따라 NPUAttentionBackend 또는
#   CPU 호환 백엔드를 선택한다.
# - 의존 모듈: `minivllm.models.layers.attention_backend.NPUAttentionBackend` —
#   NPU 전용 백엔드. `_handle_oom()` 메서드로 RuntimeError 메시지를 파싱해
#   NPU OOM 여부를 판별한다.
# - 의존 모듈: `minivllm.utils.context` — `Context` 데이터클래스와 `_CONTEXT_VAR`
#   ContextVar, `reset_context()` 함수를 제공. Attention 레이어는 `get_context()`로
#   현재 추론 컨텍스트를 읽어 Prefill/Decode 경로를 분기한다.
# - 외부 의존: `transformers.utils.is_torch_npu_available` — NPU 존재 여부 탐지.
#   `torch_npu` 패키지의 `npu_fusion_attention` / `npu_incre_flash_attention`
#   함수 존재 여부를 통해 NPU 융합 커널 가용성을 확인한다.
# - 데이터 흐름: q/k/v 텐서(랜덤 초기화) → Context 주입 → Attention.forward() →
#   출력 텐서 형상 검증 → reset_context() 로 컨텍스트 정리.
#
# === 주요 함수/구조체 요약 ===
# - TestNPUAvailability.test_npu_availability_report: NPU 가용 여부와 torch_npu
#   버전, npu_fusion_attention / npu_incre_flash_attention 함수 존재 여부를
#   콘솔에 출력한다. 환경 진단용 정보성 테스트로, assert가 없다.
# - TestAttentionCreation.test_attention_creation_basic/gqa/mqa: Attention 객체를
#   MHA(8 heads / 8 kv_heads), GQA(8 heads / 2 kv_heads), MQA(8 heads / 1 kv_head)
#   설정으로 생성하고 파라미터가 올바르게 저장되는지 검증한다.
# - TestAttentionForward.test_prefill_forward: Prefill 단계 시뮬레이션. q/k/v를
#   (batch*seq_len, heads, head_dim) 형상으로 준비하고, cum_seqlens_q/k를 포함한
#   Context를 주입한 뒤 출력 형상이 입력과 동일한지 검증한다.
# - TestAttentionForward.test_decode_forward: Decode 단계 시뮬레이션. KV 캐시를
#   수동으로 초기화하고 q/k/v를 (batch, heads, head_dim) 형상으로 준비한 뒤
#   block_tables/context_lens 포함 Context를 주입하여 출력 형상을 검증한다.
# - TestNPUOOMHandling.test_oom_handling_logic: NPUAttentionBackend._handle_oom()이
#   "NPU out of memory" 메시지에서 True를, 그 외 에러에서 False를 반환하는지 검증.

"""Tests for NPU Flash Attention integration.

This module tests the NPU Flash Attention functionality when running on NPU devices.
Tests use CPU fallback when NPU is not available.
"""

import pytest  # [한국어] pytest 프레임워크 — 테스트 수집/실행/스킵/assert 지원
import torch  # [한국어] PyTorch — 텐서 생성(randn, arange, tensor)과 no_grad 컨텍스트에 사용
from transformers.utils import is_torch_npu_available  # [한국어] HuggingFace transformers의 NPU 탐지 유틸 — torch_npu 패키지 임포트 가능 여부를 bool로 반환

import minivllm.utils.context as context_module  # [한국어] 컨텍스트 모듈 전체를 임포트 — _CONTEXT_VAR와 reset_context()에 직접 접근하기 위해 모듈 참조 유지
from minivllm.models.layers.attention import _NPU_FLASH_ATTN_AVAILABLE, Attention  # [한국어] Attention: 테스트 대상 레이어 클래스. _NPU_FLASH_ATTN_AVAILABLE: torch_npu의 npu_fusion_attention 함수 가용 여부를 나타내는 모듈 수준 플래그
from minivllm.utils.context import Context  # [한국어] Context: is_prefill, slot_mapping, block_tables 등 추론 단계 메타데이터를 담는 데이터클래스. Attention 레이어가 get_context()로 읽어 Prefill/Decode 경로를 분기한다


class TestNPUAvailability:
    """Tests for NPU availability detection."""

    # [한국어] NPU 가용성 탐지 테스트 클래스.
    # 이 클래스는 현재 실행 환경에 NPU(화웨이 Ascend)가 존재하는지,
    # torch_npu 패키지에서 NPU 전용 융합 커널 함수들이 노출되어 있는지를
    # 진단하는 단일 테스트 메서드를 포함한다. 환경에 따라 동작이 달라지며,
    # assert 없이 정보만 출력하는 진단용 테스트이다.

    # [한국어]
    # test_npu_availability_report - NPU 가용 여부 및 네이티브 함수 상태를 콘솔에 출력
    #
    # 이 테스트는 현재 Python 환경에서 화웨이 NPU와 torch_npu 패키지가
    # 제대로 설치·인식되고 있는지를 진단한다. CI/CD 파이프라인이나
    # 새 개발 환경에서 NPU 지원 여부를 빠르게 확인하는 용도로 사용된다.
    # assert가 없으므로 NPU 유무와 관계없이 항상 통과하며, 출력을 통해
    # 환경 상태를 파악한다. NPU가 없을 경우 CPU 폴백이 사용됨을 알린다.
    #
    # 호출 체인:
    #   pytest → [이 메서드] → is_torch_npu_available() → (NPU 있을 때) import torch_npu
    def test_npu_availability_report(self):
        """Report NPU availability and native function status."""
        print(f"\nNPU available: {is_torch_npu_available()}")  # [한국어] NPU 장치 존재 여부 출력 — is_torch_npu_available()은 torch_npu 임포트 성공 여부를 bool로 반환
        print(f"Native NPU functions available: {_NPU_FLASH_ATTN_AVAILABLE}")  # [한국어] NPU 융합 어텐션 커널 가용 여부 출력 — attention.py에서 import 시 torch_npu.npu_fusion_attention 존재 여부로 결정된 플래그

        if is_torch_npu_available():  # [한국어] NPU가 탐지된 경우 — torch_npu 패키지 세부 정보를 추가 출력
            try:
                import torch_npu  # [한국어] torch_npu 패키지 임포트 시도 — 화웨이 NPU용 PyTorch 확장 패키지

                version = getattr(torch_npu, "__version__", "unknown")  # [한국어] torch_npu 버전 문자열 추출 — __version__ 속성이 없으면 "unknown"으로 폴백
                print(f"torch_npu version: {version}")  # [한국어] torch_npu 버전 출력 — 패키지 설치 상태 확인용
                print(
                    f"npu_fusion_attention available: {hasattr(torch_npu, 'npu_fusion_attention')}"  # [한국어] Prefill 단계용 NPU 융합 어텐션 커널 존재 여부 — BSND 레이아웃 입력을 받아 전체 시퀀스 어텐션을 한 번에 계산
                )
                print(
                    f"npu_incre_flash_attention available: {hasattr(torch_npu, 'npu_incre_flash_attention')}"  # [한국어] Decode 단계용 NPU 증분 어텐션 커널 존재 여부 — 매 스텝 새 토큰 1개에 대해 기존 KV 캐시와 어텐션 계산
                )
            except ImportError as e:  # [한국어] torch_npu 임포트 실패 시 — NPU 탐지는 됐지만 패키지가 손상됐거나 경로 문제가 있는 예외 상황
                print(f"Error importing torch_npu: {e}")  # [한국어] 임포트 에러 메시지 출력 — 패키지 설치 문제 진단에 사용
        else:
            print("NPU not available - will use CPU fallback")  # [한국어] NPU 없음 알림 — 이 경우 Attention 레이어는 CPU 호환 경로(표준 scaled dot-product attention)를 사용


class TestAttentionCreation:
    """Tests for Attention layer creation."""

    # [한국어] Attention 레이어 생성 파라미터 검증 테스트 클래스.
    # Attention 객체 생성 시 num_heads, head_dim, scale, num_kv_heads가
    # 올바르게 저장되는지 세 가지 어텐션 변형(MHA, GQA, MQA)에 대해 검증한다.
    # forward pass 없이 객체 속성만 확인하므로 NPU 유무에 관계없이 실행된다.

    # [한국어]
    # test_attention_creation_basic - MHA(Multi-Head Attention) 설정으로 Attention 생성 검증
    #
    # num_heads=8, num_kv_heads=8로 Q헤드 수와 KV헤드 수가 동일한
    # 표준 Multi-Head Attention(MHA) 설정을 테스트한다. scale은
    # 1/sqrt(head_dim) = 1/64.0으로 어텐션 점수를 정규화한다.
    # 생성된 Attention 객체의 속성이 파라미터와 일치하는지 assert로 검증한다.
    # 이 테스트가 실패하면 Attention.__init__의 속성 저장 로직에 버그가 있음을 의미한다.
    #
    # 호출 체인:
    #   pytest → [이 메서드] → Attention.__init__(num_heads, head_dim, scale, num_kv_heads)
    def test_attention_creation_basic(self):
        """Test creating an Attention layer with default parameters."""
        attention = Attention(  # [한국어] MHA Attention 객체 생성 — num_heads와 num_kv_heads가 동일해 KV 그룹화 없이 모든 헤드가 독립적으로 동작
            num_heads=8,  # [한국어] Q 헤드 수: 8 — 어텐션이 병렬로 서로 다른 표현 부분공간(subspace)을 학습하는 헤드 수
            head_dim=64,  # [한국어] 헤드당 차원: 64 — Q/K/V 각 헤드의 벡터 차원. hidden_dim = num_heads * head_dim = 512
            scale=1.0 / 64.0,  # [한국어] 어텐션 스케일 팩터: 1/head_dim. Q·K 내적 값이 head_dim에 비례해 커지는 것을 방지하는 정규화 상수
            num_kv_heads=8,  # [한국어] KV 헤드 수: 8 = num_heads — MHA 설정. GQA/MQA와 달리 모든 Q 헤드가 고유한 K/V 헤드를 가짐
        )
        assert attention.num_heads == 8  # [한국어] Q 헤드 수가 8로 저장됐는지 검증
        assert attention.head_dim == 64  # [한국어] 헤드당 차원이 64로 저장됐는지 검증
        assert attention.num_kv_heads == 8  # [한국어] KV 헤드 수가 8로 저장됐는지 검증 — MHA이므로 num_heads와 동일해야 함
        assert attention.scale == 1.0 / 64.0  # [한국어] 스케일 팩터가 1/64로 저장됐는지 검증

    # [한국어]
    # test_attention_creation_gqa - GQA(Grouped Query Attention) 설정으로 Attention 생성 검증
    #
    # num_heads=8, num_kv_heads=2로 Q헤드 8개가 2개의 KV 헤드를 공유하는
    # Grouped Query Attention(GQA) 설정을 테스트한다. 그룹 크기는 8/2=4이므로
    # 각 KV 헤드가 4개의 Q 헤드를 서빙한다. GQA는 Qwen2/Qwen3 등 현대
    # LLM에서 KV 캐시 메모리를 줄이기 위해 널리 사용되는 기법이다.
    # num_kv_heads 속성이 2로 저장되는지만 검증하며, 그 외 파라미터는
    # test_attention_creation_basic에서 이미 검증됐으므로 반복하지 않는다.
    #
    # 호출 체인:
    #   pytest → [이 메서드] → Attention.__init__(num_heads=8, ..., num_kv_heads=2)
    def test_attention_creation_gqa(self):
        """Test creating an Attention layer with GQA."""
        attention = Attention(  # [한국어] GQA Attention 객체 생성 — Q 헤드 8개가 KV 헤드 2개를 그룹별로 공유해 KV 캐시 크기를 MHA 대비 1/4로 절약
            num_heads=8,  # [한국어] Q 헤드 수: 8 — KV 헤드 수보다 많아 그룹화(grouped query)가 발생
            head_dim=64,  # [한국어] 헤드당 차원: 64
            scale=1.0 / 64.0,  # [한국어] 어텐션 스케일 팩터
            num_kv_heads=2,  # GQA  # [한국어] KV 헤드 수: 2 — GQA 설정. 각 KV 헤드가 num_heads/num_kv_heads = 4개의 Q 헤드를 담당
        )
        assert attention.num_kv_heads == 2  # [한국어] KV 헤드 수가 2로 올바르게 저장됐는지 검증 — GQA 설정의 핵심 파라미터

    # [한국어]
    # test_attention_creation_mqa - MQA(Multi-Query Attention) 설정으로 Attention 생성 검증
    #
    # num_heads=8, num_kv_heads=1로 모든 Q 헤드가 단 하나의 KV 헤드를 공유하는
    # Multi-Query Attention(MQA) 설정을 테스트한다. MQA는 GQA의 극단적 형태로,
    # KV 캐시 크기를 MHA 대비 1/num_heads로 최소화한다. 추론 속도는 빠르지만
    # 표현력이 다소 감소할 수 있다. GPT 계열 일부 모델에서 사용된다.
    # num_kv_heads 속성이 1로 저장되는지 검증한다.
    #
    # 호출 체인:
    #   pytest → [이 메서드] → Attention.__init__(num_heads=8, ..., num_kv_heads=1)
    def test_attention_creation_mqa(self):
        """Test creating an Attention layer with MQA."""
        attention = Attention(  # [한국어] MQA Attention 객체 생성 — 모든 Q 헤드(8개)가 단일 KV 헤드를 공유해 KV 캐시를 MHA 대비 1/8로 최소화
            num_heads=8,  # [한국어] Q 헤드 수: 8 — KV 헤드(1개)에 비해 8배 많음
            head_dim=64,  # [한국어] 헤드당 차원: 64
            scale=1.0 / 64.0,  # [한국어] 어텐션 스케일 팩터
            num_kv_heads=1,  # MQA  # [한국어] KV 헤드 수: 1 — MQA 설정. 단 하나의 K/V 헤드가 모든 Q 헤드의 어텐션 계산을 서빙
        )
        assert attention.num_kv_heads == 1  # [한국어] KV 헤드 수가 1로 올바르게 저장됐는지 검증 — MQA 설정의 핵심 파라미터


class TestAttentionForward:
    """Tests for Attention forward pass."""

    # [한국어] Attention 레이어 forward pass 검증 테스트 클래스.
    # Prefill 단계와 Decode 단계 각각의 forward pass를 시뮬레이션하여
    # 출력 텐서의 형상이 기대와 일치하는지 검증한다. 두 테스트 모두
    # contextvars를 통해 Context를 직접 주입하고 finally 블록에서
    # reset_context()를 호출해 다음 테스트로의 컨텍스트 오염을 방지한다.
    # NPU 없는 환경에서는 device="cpu"로 폴백하여 동일한 검증을 수행한다.

    # [한국어]
    # test_prefill_forward - Prefill 단계 forward pass 출력 형상 검증
    #
    # @device: "npu" (NPU 있을 때) 또는 "cpu" (NPU 없을 때) — 텐서 생성 장치
    # @return: 출력 텐서 형상이 (batch*seq_len, num_heads, head_dim)인지 assert로 검증
    #
    # Prefill 단계는 프롬프트 전체(batch_size개 시퀀스, 각 seq_len 토큰)를
    # 한 번에 처리하는 단계이다. q/k/v 텐서는 (batch*seq_len, num_heads, head_dim)
    # 형상으로 평탄화되어 있고, cum_seqlens_q/k=[0, seq_len, seq_len*2]로
    # 시퀀스 경계를 표시한다(varlen flash attention에서 각 배치 항목의 시작/끝 위치).
    # Context.is_prefill=True를 설정하면 Attention 레이어가 npu_fusion_attention(NPU) 또는
    # flash_attn_varlen_func(CUDA/CPU 호환) 경로를 선택한다.
    # try/finally로 reset_context()를 보장해 다음 테스트의 컨텍스트 상태를 보호한다.
    #
    # 실행 컨텍스트: 단일 스레드(pytest 워커), Rank 0 프로세스, CUDA Graph 미사용
    #
    # 호출 체인:
    #   pytest → [이 메서드] → context_module._CONTEXT_VAR.set(context)
    #                        → attention(q, k, v) → Attention.forward()
    #                            → (NPU) npu_fusion_attention
    #                            → (CPU) scaled dot-product attention
    #                        → context_module.reset_context()
    def test_prefill_forward(self):
        """Test forward pass in prefill phase."""
        device = "npu" if is_torch_npu_available() else "cpu"  # [한국어] 실행 장치 결정 — NPU가 있으면 Ascend 칩에서, 없으면 CPU에서 텐서 연산 수행. NPU 없는 CI 환경에서도 테스트가 통과할 수 있도록 폴백

        attention = Attention(  # [한국어] MHA Attention 객체 생성 — Prefill forward를 테스트할 대상 레이어. 생성 시점에 NPU 가용 여부에 따라 내부 백엔드(NPUAttentionBackend 또는 CPU 호환 백엔드)가 선택됨
            num_heads=8,  # [한국어] Q 헤드 수: 8
            head_dim=64,  # [한국어] 헤드당 차원: 64. hidden_dim = 8 * 64 = 512
            scale=1.0 / 64.0,  # [한국어] 어텐션 스케일: 1/sqrt(64) = 1/8 = 0.125. Q·K 내적을 head_dim의 제곱근으로 나눠 소프트맥스 입력 분산을 안정화
            num_kv_heads=8,  # [한국어] KV 헤드 수: 8 — MHA 설정(num_heads와 동일)
        )

        batch_size = 2  # [한국어] 배치 크기: 2 — 동시에 처리할 시퀀스(프롬프트) 수
        seq_len = 16  # [한국어] 시퀀스 길이: 16 토큰 — 각 프롬프트의 토큰 수. Prefill은 이 길이 전체를 한 번에 처리
        num_heads = 8  # [한국어] Q 헤드 수 로컬 변수 — 텐서 형상 계산에 사용
        num_kv_heads = 8  # [한국어] KV 헤드 수 로컬 변수 — k, v 텐서 형상 계산에 사용
        head_dim = 64  # [한국어] 헤드당 차원 로컬 변수 — 텐서 형상 계산과 expected_shape 검증에 사용

        # Create test tensors
        q = torch.randn(batch_size * seq_len, num_heads, head_dim, device=device)  # [한국어] Query 텐서 생성. shape: (32, 8, 64). Prefill에서는 배치*시퀀스 길이로 평탄화된 형상. 정규분포 랜덤값으로 초기화(실제 임베딩 대신 형상/dtype 검증 목적)
        k = torch.randn(batch_size * seq_len, num_kv_heads, head_dim, device=device)  # [한국어] Key 텐서 생성. shape: (32, 8, 64). KV 헤드 수는 num_kv_heads=8이므로 MHA에서는 q와 동일한 형상
        v = torch.randn(batch_size * seq_len, num_kv_heads, head_dim, device=device)  # [한국어] Value 텐서 생성. shape: (32, 8, 64). k와 동일한 형상 — 어텐션 가중치로 가중합할 값 벡터

        # Create context for prefill
        context = Context(  # [한국어] Prefill용 추론 컨텍스트 생성 — Attention 레이어가 get_context()로 읽어 Prefill 경로를 선택하도록 설정
            is_prefill=True,  # [한국어] Prefill 모드 플래그: True — 이 플래그를 보고 Attention이 npu_fusion_attention(NPU) 또는 varlen flash attention(CUDA) 경로를 선택
            max_seqlen_q=seq_len,  # [한국어] Q의 최대 시퀀스 길이: 16 — 배치 내 가장 긴 Q 시퀀스 길이. FlashAttention 커널이 내부 블록 크기를 결정하는 데 사용
            max_seqlen_k=seq_len,  # [한국어] K의 최대 시퀀스 길이: 16 — Prefill에서는 Q와 K 길이가 동일(자기 어텐션). 인과 마스크(causal mask)로 미래 토큰을 가림
            cum_seqlens_q=torch.tensor([0, seq_len, seq_len * 2], device=device),  # [한국어] Q 누적 시퀀스 길이 텐서. shape: (3,), values: [0, 16, 32]. varlen flash attention이 배치 내 각 시퀀스의 시작/끝 위치를 파악하는 데 사용. [0,16)=첫 번째 시퀀스, [16,32)=두 번째 시퀀스
            cum_seqlens_k=torch.tensor([0, seq_len, seq_len * 2], device=device),  # [한국어] K 누적 시퀀스 길이 텐서. shape: (3,), values: [0, 16, 32]. Prefill에서는 Q와 동일
            block_tables=None,  # [한국어] 블록 테이블: None — Prefill 단계에서는 KV 캐시를 아직 할당받지 않았으므로 None. Decode 단계에서만 사용
            slot_mapping=torch.arange(batch_size * seq_len, device=device),  # [한국어] 슬롯 매핑 텐서. shape: (32,), values: [0,1,...,31]. 각 토큰의 K/V가 저장될 KV 캐시 슬롯 번호. slot = block_id * block_size + offset 방식으로 물리 블록 내 위치를 지정
        )

        context_module._CONTEXT_VAR.set(context)  # [한국어] contextvars ContextVar에 Prefill 컨텍스트를 직접 설정 — 공개 API 대신 내부 _CONTEXT_VAR에 직접 접근해 테스트에서 컨텍스트를 주입. Attention.forward()가 get_context()를 호출하면 이 값을 반환

        try:
            with torch.no_grad():  # [한국어] 그래디언트 계산 비활성화 — 추론 전용 테스트이므로 역전파가 불필요. 메모리와 연산을 절약하고 추론 시나리오를 정확히 재현
                output = attention(q, k, v)  # [한국어] Attention forward pass 실행 — 내부에서 get_context()로 Prefill 컨텍스트를 읽고, npu_fusion_attention(NPU) 또는 flash_attn_varlen_func(CUDA) 커널을 호출. 출력 shape: (batch*seq_len, num_heads, head_dim) = (32, 8, 64)
                expected_shape = (batch_size * seq_len, num_heads, head_dim)  # [한국어] 기대 출력 형상: (32, 8, 64) — Prefill 출력은 입력 q와 동일한 형상. 배치*시퀀스 길이개의 토큰 각각에 대해 num_heads개의 head_dim 차원 벡터를 출력
                assert output.shape == expected_shape  # [한국어] 출력 텐서 형상 검증 — 실제 출력이 기대 형상 (32, 8, 64)와 일치하는지 확인. 불일치하면 Attention.forward()의 reshape/view 로직에 버그가 있음을 의미
        finally:
            context_module.reset_context()  # [한국어] 컨텍스트 초기화 — 테스트 종료 후 반드시 ContextVar를 리셋. finally로 보장하여 assert 실패나 예외 발생 시에도 다음 테스트가 이전 컨텍스트(is_prefill=True)를 오염된 상태로 받지 않도록 보호

    # [한국어]
    # test_decode_forward - Decode 단계 forward pass 출력 형상 검증
    #
    # @device: "npu" (NPU 있을 때) 또는 "cpu" (NPU 없을 때) — 텐서 생성 장치
    # @return: 출력 텐서 형상이 (batch_size, num_heads, head_dim)인지 assert로 검증
    #
    # Decode 단계는 프롬프트 처리 이후 토큰을 한 번에 하나씩 생성하는 단계다.
    # 매 스텝 배치 내 각 시퀀스에서 신규 토큰 1개씩만 Q로 입력되므로 q 형상은
    # (batch_size, num_heads, head_dim)이다. 이미 처리된 이전 토큰들의 K/V는
    # KV 캐시(k_cache, v_cache)에 저장되어 있고, block_tables로 어느 블록을
    # 참조하는지 찾아 npu_incre_flash_attention(NPU) 또는
    # flash_attn_with_kvcache(CUDA)로 증분 어텐션을 계산한다.
    # KV 캐시를 직접 주입(_cache_initialized=True)하여 실제 추론 엔진의
    # 캐시 할당 과정을 우회한다.
    #
    # 실행 컨텍스트: 단일 스레드(pytest 워커), Rank 0 프로세스, CUDA Graph 미사용
    #
    # 호출 체인:
    #   pytest → [이 메서드] → context_module._CONTEXT_VAR.set(context)
    #                        → attention(q, k, v) → Attention.forward()
    #                            → (NPU) npu_incre_flash_attention
    #                            → (CPU) scaled dot-product attention + KV 캐시 조회
    #                        → context_module.reset_context()
    def test_decode_forward(self):
        """Test forward pass in decode phase (single token)."""
        device = "npu" if is_torch_npu_available() else "cpu"  # [한국어] 실행 장치 결정 — NPU 있으면 Ascend에서, 없으면 CPU 폴백

        attention = Attention(  # [한국어] MHA Attention 객체 생성 — Decode forward를 테스트할 대상 레이어
            num_heads=8,  # [한국어] Q 헤드 수: 8
            head_dim=64,  # [한국어] 헤드당 차원: 64
            scale=1.0 / 64.0,  # [한국어] 어텐션 스케일: 1/64.0
            num_kv_heads=8,  # [한국어] KV 헤드 수: 8 — MHA 설정
        )

        batch_size = 2  # [한국어] 배치 크기: 2 — Decode에서 동시에 토큰을 생성 중인 시퀀스 수
        num_heads = 8  # [한국어] Q 헤드 수 로컬 변수
        num_kv_heads = 8  # [한국어] KV 헤드 수 로컬 변수
        head_dim = 64  # [한국어] 헤드당 차원 로컬 변수

        # Initialize KV cache for decode phase
        attention.k_cache = torch.randn(10, 16, num_kv_heads, head_dim, device=device)  # [한국어] K 캐시 텐서 직접 주입. shape: (10, 16, 8, 64) = (num_blocks=10, block_size=16, num_kv_heads=8, head_dim=64). 실제 추론에서는 BlockManager가 미리 할당하지만 테스트에서는 랜덤값으로 직접 초기화. 10블록×16토큰=160토큰 용량
        attention.v_cache = torch.randn(10, 16, num_kv_heads, head_dim, device=device)  # [한국어] V 캐시 텐서 직접 주입. shape: (10, 16, 8, 64). k_cache와 동일한 물리 레이아웃. V는 어텐션 가중치로 가중합되는 값 벡터를 캐시
        attention._cache_initialized = True  # [한국어] 캐시 초기화 완료 플래그 설정 — True여야 Attention.forward()의 Decode 경로에서 k_cache/v_cache를 유효한 것으로 취급. False면 캐시 미초기화 오류가 발생

        # Single token decode
        q = torch.randn(batch_size, num_heads, head_dim, device=device)  # [한국어] Query 텐서 생성. shape: (2, 8, 64) — Decode에서는 배치 내 각 시퀀스의 현재 스텝 신규 토큰 1개만 Q로 입력. Prefill의 (32, 8, 64)와 달리 seq_len 차원이 없음
        k = torch.randn(batch_size, num_kv_heads, head_dim, device=device)  # [한국어] Key 텐서 생성. shape: (2, 8, 64) — 현재 스텝에서 새로 생성되는 K 벡터. 이 값은 KV 캐시에 slot_mapping에 따라 저장됨
        v = torch.randn(batch_size, num_kv_heads, head_dim, device=device)  # [한국어] Value 텐서 생성. shape: (2, 8, 64) — 현재 스텝의 신규 V 벡터. k와 함께 캐시에 저장

        context = Context(  # [한국어] Decode용 추론 컨텍스트 생성 — is_prefill=False로 Decode 경로를 활성화. block_tables와 context_lens가 필수
            is_prefill=False,  # [한국어] Decode 모드 플래그: False — Attention 레이어가 npu_incre_flash_attention(NPU) 또는 KV 캐시 조회 경로를 선택
            max_seqlen_q=1,  # [한국어] Q 최대 시퀀스 길이: 1 — Decode에서는 항상 1토큰만 새로 입력
            max_seqlen_k=16,  # [한국어] K 최대 시퀀스 길이: 16 — KV 캐시에 이미 저장된 이전 토큰 수(context_lens 참조). 이 길이만큼 어텐션 계산이 이뤄짐
            cum_seqlens_q=None,  # [한국어] Q 누적 시퀀스 길이: None — Decode에서는 varlen flash attention을 사용하지 않으므로 불필요
            cum_seqlens_k=None,  # [한국어] K 누적 시퀀스 길이: None — Decode에서는 block_tables와 context_lens로 KV 위치를 찾으므로 불필요
            block_tables=torch.tensor([[0, 1], [2, 3]], device=device),  # [한국어] 블록 테이블. shape: (2, 2) = (batch_size, max_blocks). [[0,1],[2,3]]은 첫 번째 시퀀스가 물리 블록 0,1을, 두 번째 시퀀스가 블록 2,3을 사용함을 의미. Attention이 KV 캐시에서 올바른 블록을 참조하는 데 사용
            slot_mapping=torch.arange(batch_size, device=device),  # [한국어] 슬롯 매핑. shape: (2,), values: [0, 1]. 현재 스텝에서 새 K/V를 저장할 KV 캐시 슬롯 번호. slot = block_id * block_size + intra_block_offset 방식으로 계산된 절대 슬롯 인덱스
            context_lens=torch.tensor([16, 16], device=device),  # [한국어] 컨텍스트 길이. shape: (2,), values: [16, 16]. 각 시퀀스의 KV 캐시에 이미 저장된 토큰 수. npu_incre_flash_attention이 각 시퀀스마다 어텐션을 계산할 K/V 범위를 결정하는 데 사용
        )

        context_module._CONTEXT_VAR.set(context)  # [한국어] contextvars ContextVar에 Decode 컨텍스트를 직접 설정 — Attention.forward()가 get_context()를 호출하면 is_prefill=False 컨텍스트를 반환

        try:
            with torch.no_grad():  # [한국어] 그래디언트 계산 비활성화 — 추론 전용 테스트. 역전파 불필요
                output = attention(q, k, v)  # [한국어] Decode 단계 Attention forward pass 실행 — get_context().is_prefill=False를 읽어 npu_incre_flash_attention(NPU) 경로 진입. 신규 K/V를 캐시에 저장하고, block_tables로 이전 K/V를 조회해 전체 어텐션 계산. 출력 shape: (batch_size, num_heads, head_dim) = (2, 8, 64)
                expected_shape = (batch_size, num_heads, head_dim)  # [한국어] 기대 출력 형상: (2, 8, 64) — Decode 출력은 배치 내 각 시퀀스의 현재 토큰에 대한 어텐션 결과. Prefill의 (32, 8, 64)와 달리 seq_len=1이 명시되지 않고 batch_size만 존재
                assert output.shape == expected_shape  # [한국어] 출력 텐서 형상 검증 — 실제 출력이 (2, 8, 64)와 일치하는지 확인. 불일치하면 Decode 경로의 reshape/unsqueeze/squeeze 로직에 버그가 있음
        finally:
            context_module.reset_context()  # [한국어] 컨텍스트 초기화 — Decode 컨텍스트(is_prefill=False, block_tables, context_lens 포함)를 리셋하여 다음 테스트가 깨끗한 상태에서 시작하도록 보장


class TestNPUOOMHandling:
    """Tests for NPU OOM handling."""

    # [한국어] NPU OOM(Out Of Memory) 에러 핸들링 검증 테스트 클래스.
    # NPUAttentionBackend._handle_oom() 메서드가 RuntimeError 메시지를 파싱해
    # NPU OOM 에러를 올바르게 식별하는지 검증한다. NPU 환경에서만 의미있는
    # 테스트이므로 NPU가 없으면 pytest.skip()으로 건너뛴다. OOM 판별
    # 로직은 에러 메시지에 "NPU out of memory" 문자열 포함 여부로 결정된다.

    # [한국어]
    # test_oom_handling_logic - NPUAttentionBackend._handle_oom() OOM 판별 로직 검증
    #
    # @return: None (assert로 검증. NPU 없으면 pytest.skip)
    #
    # 이 테스트는 NPUAttentionBackend가 RuntimeError를 받았을 때 해당 에러가
    # NPU 메모리 부족(OOM)으로 인한 것인지를 올바르게 판별하는지 검증한다.
    # 실제 NPU OOM을 유발하지 않고 RuntimeError를 직접 생성(mocked)하여
    # _handle_oom()의 에러 메시지 파싱 로직만 격리 테스트한다.
    # "NPU out of memory" 메시지는 True, 그 외 메시지는 False를 반환해야 한다.
    # NPU가 없는 환경에서는 NPUAttentionBackend가 존재하지 않으므로 스킵.
    # attention.backend가 NPUAttentionBackend 인스턴스인지도 isinstance로 확인하여
    # 실제 NPU 백엔드가 선택됐을 때만 검증을 수행한다.
    #
    # 실행 컨텍스트: 단일 스레드(pytest 워커), NPU 필수, 실제 NPU 연산 불필요
    #
    # 호출 체인:
    #   pytest → [이 메서드] → Attention.__init__()
    #                        → attention.backend._handle_oom(RuntimeError("NPU out of memory"))
    #                        → attention.backend._handle_oom(RuntimeError("Some other error"))
    def test_oom_handling_logic(self):
        """Test OOM handling logic (mocked)."""
        if not is_torch_npu_available():  # [한국어] NPU 미존재 시 테스트 스킵 — NPUAttentionBackend는 NPU 환경에서만 로드되므로 NPU 없이 이 테스트를 실행하면 임포트 오류 또는 isinstance 검사 실패가 발생. pytest.skip()으로 명시적으로 건너뜀
            pytest.skip("NPU not available")  # [한국어] 스킵 이유 메시지 등록 — pytest 리포트에서 'SKIPPED (NPU not available)'으로 표시됨

        from minivllm.models.layers.attention_backend import NPUAttentionBackend  # [한국어] NPU 전용 어텐션 백엔드 임포트 — NPU가 확인된 후에 임포트하여 NPU 없는 환경에서의 임포트 오류를 방지. 지연 임포트(lazy import) 패턴

        attention = Attention(  # [한국어] Attention 객체 생성 — NPU 환경에서는 내부적으로 NPUAttentionBackend를 백엔드로 선택. attention.backend 속성으로 참조 가능
            num_heads=8,  # [한국어] Q 헤드 수: 8
            head_dim=64,  # [한국어] 헤드당 차원: 64
            scale=1.0 / 64.0,  # [한국어] 어텐션 스케일: 1/64.0
            num_kv_heads=8,  # [한국어] KV 헤드 수: 8 — MHA 설정
        )

        if isinstance(attention.backend, NPUAttentionBackend):  # [한국어] 실제로 NPU 백엔드가 선택됐는지 확인 — NPU가 존재해도 _NPU_FLASH_ATTN_AVAILABLE이 False이면 다른 백엔드가 선택될 수 있으므로 isinstance로 이중 확인. 조건 미충족 시 OOM 테스트는 조용히 넘어감(assert 없음)
            # Test OOM error handling
            oom_error = RuntimeError("NPU out of memory")  # [한국어] NPU OOM 에러 모의(mock) 생성 — 실제 NPU 메모리를 소진하지 않고 OOM 상황을 재현. _handle_oom()이 메시지 문자열 "NPU out of memory"를 보고 True를 반환해야 함
            handled = attention.backend._handle_oom(oom_error)  # [한국어] OOM 에러 핸들러 호출 — RuntimeError 메시지에서 "NPU out of memory" 포함 여부를 파싱해 bool 반환. True이면 OOM으로 판별
            assert handled is True  # [한국어] NPU OOM 에러가 True로 판별됐는지 검증 — False가 반환되면 _handle_oom()의 에러 메시지 파싱 패턴에 버그가 있음

            # Test non-OOM error handling
            other_error = RuntimeError("Some other error")  # [한국어] 비-OOM RuntimeError 모의 생성 — NPU에서 발생 가능한 OOM 외 일반 런타임 에러. _handle_oom()이 False를 반환해 OOM이 아님을 알려야 함
            handled = attention.backend._handle_oom(other_error)  # [한국어] 비-OOM 에러로 핸들러 호출 — "Some other error"는 OOM 메시지가 아니므로 False 반환을 기대
            assert handled is False  # [한국어] 비-OOM 에러가 False로 판별됐는지 검증 — True가 반환되면 에러 종류를 잘못 식별하는 버그로, OOM 복구 로직이 불필요하게 트리거될 수 있음


if __name__ == "__main__":
    pytest.main([__file__, "-v"])  # [한국어] 이 파일을 직접 실행할 때 pytest를 호출 — [__file__]로 현재 파일만 테스트 대상으로 지정하고, "-v"(verbose)로 각 테스트의 이름과 결과를 상세히 출력
