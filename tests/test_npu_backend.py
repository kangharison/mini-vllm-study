# [한국어 설명] NPU 어텐션 백엔드 단위 테스트 (test_npu_backend.py)
#
# === 파일의 역할 ===
# 이 파일은 화웨이 Ascend NPU 전용 어텐션 백엔드인 NPUAttentionBackend의 동작을
# 실제 NPU 하드웨어 없이 검증하기 위한 단위 테스트 모음이다.
# 테스트 대상은 세 가지 핵심 API이다: (1) forward() — Prefill 단계의 FlashAttention
# 연산, (2) store_kv_cache() — Decode 단계의 KV 캐시 슬롯 저장, (3) unified_inference()
# — Decode 단계의 통합 추론 API.
# unittest.mock의 @patch 데코레이터와 MagicMock을 이용해 npu_flash_attn_func,
# npu_fused_infer_attention_score 등 NPU 전용 커널을 목(mock)으로 대체하므로,
# CUDA/NPU 장치가 없는 CI 환경에서도 텐서 형상 변환 로직과 호출 인자를 검증할 수 있다.
# backend._npu_available 플래그를 직접 True로 세팅해 NPU 가용 경로를 강제 진입시킨다.
#
# === 전체 아키텍처에서의 위치 ===
# mini-vLLM 아키텍처에서 NPUAttentionBackend는 models/layers/attention_backend.py에
# 구현된 하드웨어별 어텐션 백엔드 중 NPU 특화 구현체이다.
# 실행 경로 상으로는 Attention 레이어(models/layers/attention.py)가 Context를 참조해
# Prefill/Decode를 구분한 뒤 NPUAttentionBackend.forward() 또는 unified_inference()를
# 호출하고, 결과 logits가 Sampler(sampling/sampler.py)로 전달된다.
# 이 테스트 파일은 그 경로 중 "NPU 백엔드 레이어" 단독 검증을 담당하므로,
# Scheduler·BlockManager·ModelRunner 등 상위 컴포넌트는 모두 격리(mock)된 상태에서 실행된다.
# 테스트 실행 컨텍스트는 CPU 유저스페이스 단일 프로세스이며, torch 텐서는 CPU device를
# 사용한다(NPU device 불필요).
#
# === 타 모듈과의 연결 ===
# 테스트 대상: minivllm/models/layers/attention_backend.py — NPUAttentionBackend 클래스,
# npu_flash_attn_func 함수 심볼.
# 의존 라이브러리: torch(텐서 연산 및 형상 검증), unittest.mock(MagicMock/patch로 NPU 커널 대체),
# pytest(테스트 러너 및 픽스처).
# 데이터 흐름: 테스트가 직접 torch.randn()으로 BNSD/BSND 형상의 더미 텐서를 생성 →
# NPUAttentionBackend의 API에 주입 → mock이 캡처한 호출 인자와 반환값을 assert로 검증.
# 공유 상태: 각 테스트 메서드는 독립적으로 backend 인스턴스를 생성하므로 전역 공유 상태 없음.
# 에러 시나리오: test_fallback_on_npu_error는 side_effect=RuntimeError로 NPU 장치 오류를
# 시뮬레이션해 _fallback_backend 경로가 활성화되는지 확인한다.
#
# === 주요 함수/구조체 요약 ===
# TestNPUBackendForward.test_forward_transposes_correctly:
#   BNSD → BSND 전치 후 npu_flash_attn_func 호출, 출력 BSND → BNSD 역전치를 검증.
# TestNPUBackendForward.test_fallback_on_npu_error:
#   npu_flash_attn_func가 RuntimeError를 일으킬 때 _fallback_backend.forward()가
#   정확히 1회 호출되는지 검증.
# TestNPUBackendKVCache.test_store_kv_cache_basic:
#   slot_mapping=[10,20]으로 key/value를 flat k_cache/v_cache에 scatter 저장하고
#   올바른 슬롯에 값이 기록되고 미사용 슬롯은 0임을 검증.
# TestNPUBackendKVCache.test_store_kv_cache_different_slots:
#   비연속 슬롯(0, 25, 49)에 3개 배치 항목을 scatter 저장하는 경우를 검증.
# TestNPUUnifiedInference.test_unified_inference_calls_correct_function:
#   unified_inference() 호출 시 npu_fused_infer_attention_score에 전달되는 인자 형상과
#   scale 키워드 인자가 올바른지 검증.

"""Tests for NPU Attention Backend.

This module tests the NPUAttentionBackend implementation including:
- Forward pass with flash attention
- Fallback to standard attention on error
- KV cache storage
- Unified inference API
"""

# [한국어] MagicMock: 목 객체 생성 — assert_called_once(), call_args 등 호출 검증 메서드 제공.
# patch: 지정 경로(문자열)의 심볼을 테스트 함수 실행 동안 mock으로 일시 교체하는 데코레이터/컨텍스트 매니저.
from unittest.mock import MagicMock, patch

# [한국어] pytest: 테스트 러너 및 픽스처 프레임워크. 이 파일에서는 pytest.main()으로 단독 실행 지원.
import pytest
# [한국어] torch: 텐서 생성(randn, zeros, tensor)과 형상 검증(allclose)에 사용.
# 실제 NPU/CUDA 연산 없이 CPU 텐서로만 동작하므로 특별한 디바이스 설정 불필요.
import torch

# [한국어] NPUAttentionBackend: 화웨이 Ascend NPU 전용 FlashAttention 백엔드 클래스.
# attention_backend.py 내 npu_flash_attn_func 심볼도 @patch 대상으로 간접 참조됨.
from minivllm.models.layers.attention_backend import NPUAttentionBackend


# [한국어] TestNPUBackendForward: NPUAttentionBackend.forward() 메서드를 검증하는 테스트 클래스.
# forward()는 Prefill 단계에서 호출되며, BNSD 입력을 BSND로 전치 후 npu_flash_attn_func에
# 전달하고, 반환된 BSND 출력을 다시 BNSD로 역전치해 반환한다.
class TestNPUBackendForward:
    """Tests for NPU backend forward pass."""

    # [한국어] @patch 데코레이터: attention_backend 모듈 내 npu_flash_attn_func 심볼을 MagicMock으로
    # 교체한다. 테스트 함수 종료 시 자동으로 원래 심볼로 복원된다.
    # 교체 대상 경로는 import된 위치가 아니라 "사용되는 모듈"의 경로이어야 한다.
    @patch("minivllm.models.layers.attention_backend.npu_flash_attn_func")
    def test_forward_transposes_correctly(self, mock_npu_func):
        """Test that NPU backend correctly transposes inputs and outputs.

        NPU expects BSND format but we use BNSD, so transposing is needed.
        """
        # [한국어] 테스트 목적: forward()가 BNSD(Batch, Num_heads, Seq_len, head_Dim) 입력을
        # BSND(Batch, Seq_len, Num_heads, head_Dim)로 전치한 뒤 npu_flash_attn_func에 전달하고,
        # npu_flash_attn_func가 반환한 BSND 출력을 다시 BNSD로 역전치하여 반환함을 검증한다.
        # 시나리오: NPU가 가용하고(backend._npu_available=True) npu_flash_attn_func는 mock으로
        # 제어된 BSND 출력을 반환한다.
        # 기대 결과: mock 호출 인자의 shape가 BSND이고, forward() 최종 출력 shape가 BNSD이다.

        # [한국어] NPUAttentionBackend 인스턴스 생성 — __init__에서 _npu_available 감지 로직이 실행되나,
        # 아래에서 직접 덮어써 NPU 없는 환경에서도 NPU 경로를 강제 진입시킨다.
        backend = NPUAttentionBackend()
        # [한국어] _npu_available을 True로 강제 설정해 forward() 내부의 NPU 경로 분기를 활성화.
        # 실제 NPU 드라이버가 없어도 mock 덕분에 npu_flash_attn_func 호출 로직이 실행된다.
        backend._npu_available = True

        # [한국어] 테스트용 텐서 차원 파라미터 정의.
        # batch_size=2: 동시에 처리하는 시퀀스 수.
        batch_size = 2
        # [한국어] num_heads=4: 멀티헤드 어텐션의 헤드 수.
        num_heads = 4
        # [한국어] seq_len=8: 시퀀스(토큰) 길이 — Prefill 단계에서 프롬프트 토큰 수에 해당.
        seq_len = 8
        # [한국어] head_dim=16: 각 어텐션 헤드의 차원 크기. hidden_size = num_heads * head_dim = 64.
        head_dim = 16

        # Input in BNSD format
        # [한국어] q: Query 텐서, shape=(2, 4, 8, 16) — BNSD 레이아웃.
        # torch.randn: 정규분포 난수로 채워 실제 어텐션 연산처럼 보이게 하나,
        # npu_flash_attn_func가 mock이므로 실제 연산은 발생하지 않는다.
        q = torch.randn(batch_size, num_heads, seq_len, head_dim)
        # [한국어] k: Key 텐서, shape=(2, 4, 8, 16) — BNSD 레이아웃.
        k = torch.randn(batch_size, num_heads, seq_len, head_dim)
        # [한국어] v: Value 텐서, shape=(2, 4, 8, 16) — BNSD 레이아웃.
        v = torch.randn(batch_size, num_heads, seq_len, head_dim)

        # Mock return in BSND format
        # [한국어] mock_output: npu_flash_attn_func가 반환할 더미 출력 텐서.
        # NPU 커널은 BSND 형식으로 결과를 반환하므로 shape=(2, 8, 4, 16) — BSND 레이아웃.
        # forward()는 이를 받아 BNSD로 역전치해야 한다.
        mock_output = torch.randn(batch_size, seq_len, num_heads, head_dim)
        # [한국어] mock_npu_func.return_value: mock이 호출될 때 반환할 값을 지정.
        # 이후 backend.forward()가 npu_flash_attn_func(...)를 호출하면 mock_output을 돌려받는다.
        mock_npu_func.return_value = mock_output

        # [한국어] backend.forward(q, k, v) 호출: 내부적으로 BNSD→BSND 전치 후 mock 호출,
        # mock 반환값(BSND)을 BSND→BNSD 역전치해 output으로 반환한다.
        output = backend.forward(q, k, v)

        # Verify inputs were transposed to BSND before calling
        # [한국어] mock_npu_func.call_args: mock이 마지막으로 호출될 때 전달된 (args, kwargs) 튜플.
        # 이를 통해 forward()가 npu_flash_attn_func에 실제로 어떤 인자를 넘겼는지 검증한다.
        args, kwargs = mock_npu_func.call_args
        # [한국어] 위치 인자 0,1,2번이 각각 전치된 q, k, v라고 기대한다.
        # forward()는 q.transpose(1,2) 등으로 BNSD → BSND 변환 후 전달했어야 한다.
        q_arg, k_arg, v_arg = args[0], args[1], args[2]

        # [한국어] 전치 후 q_arg의 shape는 (batch, seq_len, num_heads, head_dim) = (2,8,4,16) — BSND.
        # BNSD(2,4,8,16)에서 dim1↔dim2 swap → BSND(2,8,4,16)이 되어야 한다.
        assert q_arg.shape == (batch_size, seq_len, num_heads, head_dim)
        # [한국어] k_arg도 동일한 BNSD→BSND 전치가 적용되어야 한다.
        assert k_arg.shape == (batch_size, seq_len, num_heads, head_dim)
        # [한국어] v_arg도 동일한 BNSD→BSND 전치가 적용되어야 한다.
        assert v_arg.shape == (batch_size, seq_len, num_heads, head_dim)

        # Verify output was transposed back to BNSD
        # [한국어] forward()의 최종 반환값 output은 mock_output(BSND: 2,8,4,16)을 역전치한 결과.
        # BSND(2,8,4,16) → BNSD(2,4,8,16)으로 dim1↔dim2 swap이 이루어져야 한다.
        assert output.shape == (batch_size, num_heads, seq_len, head_dim)

    def test_fallback_on_npu_error(self):
        """Test fallback to standard attention when NPU op fails."""
        # [한국어] 테스트 목적: npu_flash_attn_func가 RuntimeError를 발생시키는 상황에서
        # NPUAttentionBackend.forward()가 _fallback_backend.forward()로 폴백함을 검증한다.
        # 시나리오: NPU 드라이버 또는 커널 실행 오류를 RuntimeError("NPU Error")로 시뮬레이션.
        # 기대 결과: _fallback_backend.forward()가 정확히 1회 호출된다.

        # [한국어] 새로운 NPUAttentionBackend 인스턴스 생성.
        # 이 테스트는 @patch 데코레이터 대신 with patch(...) 컨텍스트 매니저를 사용한다.
        backend = NPUAttentionBackend()
        # [한국어] NPU 가용 경로를 강제 활성화해 forward()가 npu_flash_attn_func 호출을 시도하게 함.
        backend._npu_available = True
        # [한국어] _fallback_backend를 MagicMock으로 교체.
        # 실제 표준 어텐션 백엔드(예: FlashAttentionBackend) 대신 mock을 넣어
        # .forward() 호출 여부를 assert_called_once()로 검증할 수 있게 한다.
        backend._fallback_backend = MagicMock()

        # Simulate NPU error
        # [한국어] patch 컨텍스트: 이 with 블록 내에서만 npu_flash_attn_func를 side_effect가 있는
        # mock으로 교체한다. side_effect=RuntimeError("NPU Error")는 mock이 호출될 때
        # RuntimeError를 raise하게 만들어 NPU 하드웨어 오류 상황을 시뮬레이션한다.
        with patch(
            "minivllm.models.layers.attention_backend.npu_flash_attn_func",
            side_effect=RuntimeError("NPU Error"),
        ):
            # [한국어] 더미 BNSD 텐서 생성: shape=(2,4,8,16). 실제 값은 검증 대상이 아니다.
            q = torch.randn(2, 4, 8, 16)
            # [한국어] 더미 Key 텐서.
            k = torch.randn(2, 4, 8, 16)
            # [한국어] 더미 Value 텐서.
            v = torch.randn(2, 4, 8, 16)

            # [한국어] forward() 호출: 내부에서 npu_flash_attn_func를 시도하다 RuntimeError 발생.
            # forward()의 except 절이 이를 잡아 _fallback_backend.forward(q, k, v)를 호출해야 한다.
            backend.forward(q, k, v)

            # Should have called fallback
            # [한국어] _fallback_backend.forward가 정확히 1회 호출되었는지 검증.
            # 2회 이상이거나 0회이면 테스트 실패 — 폴백 로직이 올바르게 구현된 경우에만 통과한다.
            backend._fallback_backend.forward.assert_called_once()


# [한국어] TestNPUBackendKVCache: NPUAttentionBackend.store_kv_cache() 메서드를 검증하는 테스트 클래스.
# store_kv_cache()는 Decode 단계에서 새로 계산된 Key/Value를 flat KV 캐시 배열의 지정 슬롯에 저장한다.
# slot_mapping이 각 배치 항목의 목적 슬롯 인덱스를 제공하며, scatter 방식으로 k_cache/v_cache에 기록된다.
class TestNPUBackendKVCache:
    """Tests for NPU backend KV cache operations."""

    def test_store_kv_cache_basic(self):
        """Test basic KV cache storage."""
        # [한국어] 테스트 목적: store_kv_cache()가 slot_mapping에 지정된 슬롯 위치에
        # key/value를 올바르게 flat 벡터로 변환(view)하여 저장하는지 검증한다.
        # 시나리오: batch_size=2, slot_mapping=[10, 20] — 0번 배치 → 슬롯10, 1번 배치 → 슬롯20.
        # 기대 결과: k_cache[10] == flat_key[0], k_cache[20] == flat_key[1],
        # 미사용 슬롯(예: 슬롯0)은 zeros 상태를 유지한다.

        # [한국어] 새로운 NPUAttentionBackend 인스턴스 생성.
        backend = NPUAttentionBackend()
        # [한국어] NPU 가용 경로 활성화 — store_kv_cache()가 NPU 경로를 타도록 설정.
        backend._npu_available = True

        # [한국어] 텐서 차원 파라미터.
        batch_size = 2  # [한국어] 동시에 처리 중인 시퀀스(토큰) 수.
        num_heads = 4   # [한국어] 어텐션 헤드 수.
        head_dim = 16   # [한국어] 헤드당 차원 크기.
        # [한국어] hidden_size: key/value를 flat 1D 벡터로 표현할 때의 총 차원.
        # = num_heads * head_dim = 4 * 16 = 64.
        # store_kv_cache()는 key.view(batch, hidden_size)로 헤드 차원을 flatten한다.
        hidden_size = num_heads * head_dim

        # [한국어] key: Decode 단계에서 새로 계산된 Key 텐서, shape=(2, 4, 16) — (batch, num_heads, head_dim).
        # store_kv_cache()는 이를 (batch, hidden_size)=(2, 64)로 view해 슬롯에 저장한다.
        key = torch.randn(batch_size, num_heads, head_dim)
        # [한국어] value: 새로 계산된 Value 텐서, shape=(2, 4, 16) — (batch, num_heads, head_dim).
        value = torch.randn(batch_size, num_heads, head_dim)

        # [한국어] total_slots=100: KV 캐시 flat 배열의 총 슬롯 수.
        # 각 슬롯은 hidden_size=64 차원의 flat 벡터 하나를 저장한다.
        total_slots = 100
        # [한국어] k_cache: flat Key 캐시, shape=(100, 64). 초기값은 0으로 채워 미사용 슬롯 검증에 활용.
        k_cache = torch.zeros(total_slots, hidden_size)
        # [한국어] v_cache: flat Value 캐시, shape=(100, 64). 마찬가지로 0으로 초기화.
        v_cache = torch.zeros(total_slots, hidden_size)

        # [한국어] slot_mapping: 각 배치 항목이 저장될 KV 캐시 슬롯 인덱스, shape=(2,), dtype=long.
        # slot_mapping[0]=10 → batch item 0의 key/value를 슬롯 10에 저장.
        # slot_mapping[1]=20 → batch item 1의 key/value를 슬롯 20에 저장.
        # dtype=torch.long: 슬롯 인덱스로 사용되므로 정수형이어야 한다.
        slot_mapping = torch.tensor([10, 20], dtype=torch.long)

        # [한국어] store_kv_cache() 호출: key/value를 slot_mapping에 따라 k_cache/v_cache에 scatter 저장.
        # 내부 동작: key.view(batch, hidden_size) 후 k_cache[slot_mapping[i]] = flat_key[i] 형태로 기록.
        backend.store_kv_cache(key, value, k_cache, v_cache, slot_mapping)

        # Verify values were stored at correct slots
        # [한국어] flat_key: key를 (batch, hidden_size)=(2, 64)로 view한 참조 텐서.
        # store_kv_cache()가 내부에서 같은 방식으로 변환했을 것이므로 검증 기준으로 사용한다.
        flat_key = key.view(batch_size, hidden_size)
        # [한국어] flat_value: value를 (batch, hidden_size)=(2, 64)로 view한 참조 텐서.
        flat_value = value.view(batch_size, hidden_size)

        # [한국어] 슬롯 10에 batch item 0의 key가 올바르게 저장되었는지 검증.
        # torch.allclose: 두 텐서의 모든 원소가 허용 오차 내에서 같으면 True.
        assert torch.allclose(k_cache[10], flat_key[0])
        # [한국어] 슬롯 10에 batch item 0의 value가 올바르게 저장되었는지 검증.
        assert torch.allclose(v_cache[10], flat_value[0])
        # [한국어] 슬롯 20에 batch item 1의 key가 올바르게 저장되었는지 검증.
        assert torch.allclose(k_cache[20], flat_key[1])
        # [한국어] 슬롯 20에 batch item 1의 value가 올바르게 저장되었는지 검증.
        assert torch.allclose(v_cache[20], flat_value[1])

        # Verify other slots are empty
        # [한국어] 슬롯 0은 slot_mapping에 포함되지 않았으므로 초기값 zeros를 유지해야 한다.
        # store_kv_cache()가 의도치 않은 슬롯에 쓰지 않았음을 확인하는 음성(negative) 검증.
        assert torch.allclose(k_cache[0], torch.zeros(hidden_size))
        # [한국어] v_cache[0]도 마찬가지로 0으로 유지되어야 한다.
        assert torch.allclose(v_cache[0], torch.zeros(hidden_size))

    def test_store_kv_cache_different_slots(self):
        """Test KV cache storage with non-contiguous slots."""
        # [한국어] 테스트 목적: 비연속(non-contiguous) 슬롯 인덱스에 대해서도 store_kv_cache()가
        # 각 배치 항목을 정확한 슬롯에 저장하는지 검증한다.
        # 시나리오: batch_size=3, slot_mapping=[0, 25, 49] — 경계 슬롯(0, 49)과 중간 슬롯(25)을 포함.
        # 기대 결과: k_cache[0]==flat_key[0], k_cache[25]==flat_key[1], k_cache[49]==flat_key[2].
        # "비연속"이라는 점이 핵심: 인덱스가 순차적이지 않아도 scatter가 올바르게 동작해야 한다.

        # [한국어] NPUAttentionBackend 인스턴스 생성 및 NPU 경로 활성화.
        backend = NPUAttentionBackend()
        # [한국어] _npu_available=True: 이 테스트에서도 NPU 코드 경로를 강제 진입.
        backend._npu_available = True

        # [한국어] batch_size=3: 이번 테스트는 3개의 토큰/시퀀스를 동시에 처리하는 상황.
        batch_size = 3
        # [한국어] num_heads=4: 어텐션 헤드 수 (기본 테스트와 동일).
        num_heads = 4
        # [한국어] head_dim=16: 헤드당 차원.
        head_dim = 16
        # [한국어] hidden_size=64: flat 벡터 변환 시 총 차원. key.view(3, 64)로 사용됨.
        hidden_size = num_heads * head_dim

        # [한국어] key: shape=(3, 4, 16) — batch_size=3인 Key 텐서.
        key = torch.randn(batch_size, num_heads, head_dim)
        # [한국어] value: shape=(3, 4, 16) — batch_size=3인 Value 텐서.
        value = torch.randn(batch_size, num_heads, head_dim)

        # [한국어] k_cache/v_cache: 총 50개 슬롯의 flat KV 캐시, shape=(50, 64).
        # 슬롯 49가 배열 끝이므로 경계 케이스도 포함된다.
        k_cache = torch.zeros(50, hidden_size)
        # [한국어] v_cache: shape=(50, 64). 초기값 0으로 유지.
        v_cache = torch.zeros(50, hidden_size)

        # Non-contiguous slots
        # [한국어] slot_mapping: [0, 25, 49] — 배열 시작(0), 중간(25), 끝(49)을 모두 포함.
        # 연속 슬롯(예: [0,1,2])이 아닌 비연속 인덱스로 scatter 동작을 검증하는 것이 이 테스트의 목적.
        slot_mapping = torch.tensor([0, 25, 49], dtype=torch.long)

        # [한국어] store_kv_cache() 호출: 3개 배치 항목을 슬롯 0, 25, 49에 각각 저장.
        backend.store_kv_cache(key, value, k_cache, v_cache, slot_mapping)

        # Verify correct slots
        # [한국어] flat_key: key를 (3, 64)로 flatten한 참조 텐서.
        flat_key = key.view(batch_size, hidden_size)
        # [한국어] k_cache[0]에 batch item 0의 flat key가 저장되었는지 검증 (배열 시작 경계).
        assert torch.allclose(k_cache[0], flat_key[0])
        # [한국어] k_cache[25]에 batch item 1의 flat key가 저장되었는지 검증 (중간 슬롯).
        assert torch.allclose(k_cache[25], flat_key[1])
        # [한국어] k_cache[49]에 batch item 2의 flat key가 저장되었는지 검증 (배열 끝 경계).
        assert torch.allclose(k_cache[49], flat_key[2])


# [한국어] TestNPUUnifiedInference: NPUAttentionBackend.unified_inference() 메서드를 검증하는 테스트 클래스.
# unified_inference()는 Decode 단계의 통합 추론 API로, NPU 전용 커널
# npu_fused_infer_attention_score()를 호출하여 기존 KV 캐시를 참조해 어텐션을 계산한다.
# Decode 단계에서 query는 단일 토큰이므로 seq_dim=1로 unsqueeze되어 전달된다.
class TestNPUUnifiedInference:
    """Tests for NPU unified inference API."""

    def test_unified_inference_calls_correct_function(self):
        """Test that unified inference API calls the correct function."""
        # [한국어] 테스트 목적: unified_inference()가 npu_fused_infer_attention_score를
        # 올바른 인자 형상과 scale 키워드 인자로 정확히 1회 호출하는지 검증한다.
        # 시나리오: batch_size=2, num_heads=4, head_dim=16, seq_len=10(누적 시퀀스 길이), scale=1.0.
        # Decode 단계이므로 query는 shape=(2, 4, 16)이지만, npu_fused_infer_attention_score에는
        # (batch, num_heads, 1, head_dim) = (2, 4, 1, 16)으로 unsqueeze되어 전달된다.
        # 기대 결과: args[0].shape==(2,4,1,16), kwargs["scale"]==1.0.

        # [한국어] NPUAttentionBackend 인스턴스 생성.
        backend = NPUAttentionBackend()
        # [한국어] NPU 가용 경로 활성화 — unified_inference()가 NPU 커널 호출 경로를 타도록 설정.
        backend._npu_available = True

        # Mock the unified inference function
        # [한국어] backend.npu_fused_infer_attention_score를 MagicMock으로 교체.
        # 인스턴스 속성으로 직접 교체하므로, @patch 없이도 해당 메서드 호출을 캡처할 수 있다.
        # 이 방식은 클래스 전역 심볼이 아닌 인스턴스 단위 교체이므로 다른 테스트에 영향을 주지 않는다.
        backend.npu_fused_infer_attention_score = MagicMock()
        # [한국어] return_value: mock이 호출될 때 반환할 더미 텐서.
        # shape=(1,1,1)은 임의의 값이며, 이 테스트에서 반환값 자체는 검증하지 않는다.
        backend.npu_fused_infer_attention_score.return_value = torch.randn(1, 1, 1)

        # [한국어] query: Decode 단계의 Query 텐서, shape=(2, 4, 16) — (batch, num_heads, head_dim).
        # Decode 단계에서 각 시퀀스는 새로운 토큰 1개씩을 처리하므로 seq_dim이 없다.
        # unified_inference() 내부에서 unsqueeze(2)로 (2, 4, 1, 16)으로 확장되어 커널에 전달된다.
        query = torch.randn(2, 4, 16)
        # [한국어] key_cache: 누적된 Key 캐시, shape=(2, 10, 4, 16) — (batch, seq_len, num_heads, head_dim).
        # seq_len=10은 이 시퀀스가 지금까지 생성한 토큰 수 (KV 캐시에 쌓인 항목 수).
        key_cache = torch.randn(2, 10, 4, 16)
        # [한국어] value_cache: 누적된 Value 캐시, shape=(2, 10, 4, 16) — key_cache와 동일 형상.
        value_cache = torch.randn(2, 10, 4, 16)
        # [한국어] seq_len=10: 현재 시퀀스 길이 (KV 캐시에 있는 과거 토큰 수).
        # npu_fused_infer_attention_score의 위치 인자로 전달되어 어텐션 마스크 범위를 결정한다.
        seq_len = 10
        # [한국어] num_kv_heads=4: KV 헤드 수. GQA(Grouped Query Attention) 없는 경우 num_heads와 동일.
        # npu_fused_infer_attention_score에 전달되어 KV 캐시의 헤드 수를 알린다.
        num_kv_heads = 4

        # [한국어] unified_inference() 호출: 내부에서 query를 unsqueeze해 npu_fused_infer_attention_score에
        # positional args와 scale 키워드 인자를 전달한다.
        backend.unified_inference(
            query, key_cache, value_cache, seq_len, num_kv_heads, scale=1.0
        )

        # Verify the function was called
        # [한국어] npu_fused_infer_attention_score가 정확히 1회 호출되었는지 검증.
        # 0회이면 unified_inference()가 NPU 경로를 타지 않은 것, 2회 이상이면 중복 호출 버그.
        backend.npu_fused_infer_attention_score.assert_called_once()

        # Verify argument shapes
        # [한국어] call_args[0]: mock이 마지막 호출 시 받은 위치 인자(positional args) 튜플.
        args = backend.npu_fused_infer_attention_score.call_args[0]
        # [한국어] args[0]: 첫 번째 위치 인자 — Query 텐서.
        # shape=(2, 4, 1, 16): Decode 단계의 단일 토큰을 나타내는 seq_dim=1이 추가된 형태.
        # 원래 query shape=(2,4,16)에서 unsqueeze(2) 또는 reshape로 확장된 것이어야 한다.
        assert args[0].shape == (2, 4, 1, 16)  # Query expanded
        # [한국어] args[1]: 두 번째 위치 인자 — Key 캐시 텐서.
        # 입력으로 받은 key_cache 그대로 전달되어야 한다 (shape=(2,10,4,16)).
        assert args[1].shape == key_cache.shape
        # [한국어] args[2]: 세 번째 위치 인자 — Value 캐시 텐서.
        # value_cache 그대로 전달 (shape=(2,10,4,16)).
        assert args[2].shape == value_cache.shape
        # [한국어] args[4]: 다섯 번째 위치 인자 — seq_len(시퀀스 길이).
        # 어텐션이 참조할 과거 토큰 수를 커널에 알리는 값이다.
        assert args[4] == seq_len
        # [한국어] args[5]: 여섯 번째 위치 인자 — num_kv_heads(KV 헤드 수).
        # npu_fused_infer_attention_score가 KV 캐시의 헤드 수를 파악하는 데 사용한다.
        assert args[5] == num_kv_heads

        # Verify scale kwarg
        # [한국어] call_args[1]: 키워드 인자(kwargs) 딕셔너리.
        kwargs = backend.npu_fused_infer_attention_score.call_args[1]
        # [한국어] scale=1.0: 어텐션 스코어 스케일링 인자. 일반적으로 1/sqrt(head_dim).
        # unified_inference()가 scale 키워드 인자를 그대로 npu_fused_infer_attention_score에
        # 전달했는지 검증한다.
        assert kwargs["scale"] == 1.0


# [한국어] 스크립트 직접 실행 시 pytest 러너를 통해 이 파일의 모든 테스트를 -v(verbose) 모드로 실행.
# `python test_npu_backend.py`로 단독 실행 가능하게 하는 진입점.
if __name__ == "__main__":
    # [한국어] pytest.main([__file__, "-v"]): 현재 파일만 대상으로 pytest를 실행.
    # -v 플래그는 각 테스트 함수명과 PASSED/FAILED 결과를 한 줄씩 출력하는 verbose 모드.
    pytest.main([__file__, "-v"])
