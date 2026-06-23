# [한국어] Qwen3 NPU 백엔드 통합 테스트 (test_qwen3_npu.py)
#
# === 파일의 역할 ===
# 이 파일은 Qwen3 모델이 Huawei NPU 환경에서 올바르게 동작하는지 검증한다.
# NPU 전용 최적화 커널(npu_rms_norm, npu_swiglu, npu_rotary_mul, npu_flash_attn)이
# mock 또는 실제 NPU를 통해 올바르게 디스패치되는지 확인하고,
# RotaryEmbedding의 cos/sin 캐시 구조가 NPU 요구사항에 맞는지 검증한다.
# NPU 하드웨어 없이 실행 가능한 테스트는 mock을 사용하고,
# 실제 NPU 하드웨어가 필요한 테스트는 skipif로 조건부 실행한다.
#
# === 전체 아키텍처에서의 위치 ===
# NPU 최적화 경로: Qwen3ForCausalLM → 각 레이어 → NPU 전용 커널 디스패치
#   - RMSNorm: 일반 → torch_npu.npu_rms_norm (융합 커널)
#   - SiluAndMul: 일반 SiLU+곱셈 → torch_npu.npu_swiglu (융합 활성화)
#   - RoPE(apply_rotary_emb): 일반 → torch_npu.npu_rotary_mul (융합 회전 임베딩)
#   - Attention: FlashAttention → NPUAttentionBackend (NPU 플래시 어텐션)
# 호출 체인: pytest → [이 파일] → Qwen3ForCausalLM / 개별 레이어 → NPU 커널 mock
# 실행 컨텍스트: pytest 수집기 (단일 프로세스, mock 사용 시 NPU 불필요).
#
# === 타 모듈과의 연결 ===
# 의존: minivllm.models.qwen3.Qwen3ForCausalLM — Qwen3 전체 모델
# 의존: minivllm.models.layers.activation.SiluAndMul — NPU swiglu 커널 디스패치
# 의존: minivllm.models.layers.attention.Attention — NPUAttentionBackend 선택
# 의존: minivllm.models.layers.attention_backend.NPUAttentionBackend — NPU 어텐션 구현
# 의존: minivllm.models.layers.layernorm.RMSNorm — NPU rms_norm 커널 디스패치
# 의존: minivllm.models.layers.rotary_embedding.RotaryEmbedding — cos/sin 캐시 구조
# 의존: minivllm.models.layers.rotary_embedding.apply_rotary_emb — NPU rotary_mul 디스패치
# mock 대상: torch_npu (NPU 전용 PyTorch 확장), CUDA 가용 여부, 디바이스 타입
#
# === 주요 함수/구조체 요약 ===
# is_npu_available()                    — 실제 NPU 하드웨어 가용 여부 확인 (skipif용)
# TestQwen3NPUIntegration               — NPU 환경에서 Qwen3 및 개별 레이어 테스트 클래스
#   mock_npu_environment (fixture)      — NPU 환경 플래그를 mock하는 pytest fixture
#   test_qwen3_initialization_on_npu    — 실제 NPU에서 Qwen3 초기화 및 NPUAttentionBackend 검증
#   test_rmsnorm_npu_dispatch           — RMSNorm이 npu_rms_norm 커널을 호출하는지 검증
#   test_silu_and_mul_npu_dispatch      — SiluAndMul이 npu_swiglu를 호출하는지 검증
#   test_rope_npu_dispatch              — apply_rotary_emb이 npu_rotary_mul을 호출하는지 검증
#   test_rotary_embedding_cache_structure — RotaryEmbedding의 cos/sin 분리 캐시 구조 검증
"""Unit tests for Qwen3 model with NPU backend."""

from types import SimpleNamespace  # [한국어] HF config 객체를 간단히 흉내내는 네임스페이스 객체 생성용
from unittest.mock import MagicMock, patch  # [한국어] NPU 모듈과 CUDA 가용성을 mock으로 대체

import pytest   # [한국어] skipif 데코레이터로 NPU 환경 조건부 실행
import torch    # [한국어] 테스트 텐서 생성 및 randn_like 사용
from transformers.utils import is_torch_npu_available  # [한국어] NPU 하드웨어 가용성 확인 (HF 유틸)

from minivllm.models.layers.activation import SiluAndMul
# [한국어] SiluAndMul: SiLU 활성화 + 원소별 곱셈을 융합한 레이어 (FFN gate 메커니즘)
# NPU에서 torch_npu.npu_swiglu로 대체
from minivllm.models.layers.attention import Attention
# [한국어] Attention: 어텐션 레이어 (백엔드: CUDA FlashAttention 또는 NPUAttentionBackend 선택)
from minivllm.models.layers.attention_backend import NPUAttentionBackend
# [한국어] NPUAttentionBackend: Huawei NPU용 어텐션 백엔드 구현
from minivllm.models.layers.layernorm import RMSNorm
# [한국어] RMSNorm: Root Mean Square Layer Normalization — Qwen3, LLaMA 등에 사용
# NPU에서 torch_npu.npu_rms_norm으로 대체
from minivllm.models.qwen3 import Qwen3ForCausalLM
# [한국어] Qwen3ForCausalLM: Qwen3 인과적 언어 모델 (embedding + N decoder layers + lm_head)


def is_npu_available() -> bool:
    """Check if NPU is actually available for testing."""
    # [한국어] is_npu_available - 실제 NPU 하드웨어 가용 여부를 확인하는 헬퍼 함수.
    # @return: NPU 하드웨어가 있으면 True, 없으면 False.
    # 호출자: @pytest.mark.skipif 데코레이터에서 NPU 필요 테스트를 조건부 실행할 때 사용.
    # 도메인 배경: Huawei Ascend NPU (Atlas 800T A2 등)와 CANN 드라이버가 설치됐을 때만 True.
    return is_torch_npu_available()
    # [한국어] transformers.utils의 HF 유틸 함수를 래핑 — torch_npu가 설치됐는지 간접 확인


class TestQwen3NPUIntegration:
    """Tests for Qwen3 model integration with NPU backend."""
    # [한국어] Qwen3와 NPU 백엔드 통합 테스트 클래스.
    # NPU 하드웨어 없이도 mock 환경에서 대부분의 테스트를 실행할 수 있도록 설계됨.
    # 단, test_qwen3_initialization_on_npu는 실제 NPU가 있어야만 실행된다.

    @pytest.fixture
    def mock_npu_environment(self):
        """Mock NPU environment variables and availability."""
        # [한국어] mock_npu_environment - NPU 환경 플래그를 모두 True로 설정하는 pytest fixture.
        # NPU 하드웨어 없이도 NPU 특화 코드 경로를 테스트할 수 있게 한다.
        # @yield: None (patch 적용 중 컨텍스트)
        # 패치 대상:
        #   - _NPU_FLASH_ATTN_AVAILABLE: NPU 플래시 어텐션 가용 여부 플래그
        #   - _NPU_RMS_NORM_AVAILABLE: NPU RMSNorm 커널 가용 여부 플래그
        #   - _NPU_SWIGLU_AVAILABLE: NPU SwiGLU 활성화 커널 가용 여부 플래그
        #   - torch.cuda.is_available: CUDA GPU 없음으로 설정 (NPU 우선 경로 강제)
        #   - torch.Tensor.device: NPU 디바이스로 위장
        with (
            patch("minivllm.models.layers.attention._NPU_FLASH_ATTN_AVAILABLE", True),
            # [한국어] NPU 플래시 어텐션 가용 플래그를 True로 설정 → Attention이 NPUAttentionBackend 선택
            patch("minivllm.models.layers.layernorm._NPU_RMS_NORM_AVAILABLE", True),
            # [한국어] NPU RMSNorm 커널 가용 플래그를 True로 설정 → RMSNorm이 npu_rms_norm 사용
            patch("minivllm.models.layers.activation._NPU_SWIGLU_AVAILABLE", True),
            # [한국어] NPU SwiGLU 커널 가용 플래그를 True로 설정 → SiluAndMul이 npu_swiglu 사용
            patch("torch.cuda.is_available", return_value=False),
            # [한국어] CUDA 불가로 설정 → NPU 경로가 강제로 활성화됨
            patch("torch.Tensor.device", MagicMock(type="npu")),
            # [한국어] 텐서의 device.type을 "npu"로 위장 → NPU 조건 분기 진입
        ):
            yield
            # [한국어] fixture 사용 코드 실행 후 patch 컨텍스트 종료 → 모든 mock 원복

    @pytest.mark.skipif(
        not is_npu_available(),
        reason="NPU not available - requires actual NPU hardware",
    )
    @patch("minivllm.models.layers.npu_flash_attention.npu_flash_attn_func")
    def test_qwen3_initialization_on_npu(self, mock_npu_attn, mock_npu_environment):
        """Test that Qwen3 initializes with NPU backend when NPU is available.

        This test requires actual NPU hardware as the Attention class
        checks for NPU device availability at initialization time.
        """
        # [한국어] 테스트 목적: 실제 NPU 환경에서 Qwen3ForCausalLM이 초기화되고
        #   첫 번째 레이어의 Attention 백엔드가 NPUAttentionBackend인지 확인.
        # 조건: 실제 NPU 하드웨어가 있어야만 실행 (skipif).
        # 시나리오: 소형 Qwen3 설정(레이어 2개, hidden=4096)으로 모델 초기화.
        #   Linear 레이어의 forward는 mock으로 대체하여 초기화 오버헤드를 제거.
        # 기대 결과: first_layer.self_attn.attn가 Attention 인스턴스이고
        #   first_layer.self_attn.attn.backend가 NPUAttentionBackend 인스턴스.
        config = SimpleNamespace(
            # [한국어] SimpleNamespace로 HF config 객체를 흉내냄 — 실제 AutoConfig 로드 불필요
            model_type="qwen3",            # [한국어] 모델 타입 식별자
            hidden_size=4096,              # [한국어] Transformer hidden 차원
            num_hidden_layers=2,           # [한국어] Decoder 레이어 수 (테스트용 최소값)
            num_attention_heads=32,        # [한국어] Q attention head 수
            num_key_value_heads=32,        # [한국어] KV head 수 (=num_attention_heads이면 MHA)
            max_position_embeddings=32768, # [한국어] 최대 위치 임베딩 길이 (RoPE 주기 결정)
            vocab_size=152064,             # [한국어] 어휘 크기 (Qwen3 토크나이저)
            intermediate_size=11008,       # [한국어] FFN 중간 레이어 차원 (SwiGLU gate 포함)
            hidden_act="silu",             # [한국어] FFN 활성화 함수 (SiLU = Sigmoid Linear Unit)
            rms_norm_eps=1e-6,             # [한국어] RMSNorm의 수치 안정성을 위한 epsilon 값
            attention_bias=True,           # [한국어] Attention Q/K/V/O 프로젝션에 bias 사용 여부
            head_dim=128,                  # [한국어] 각 attention head의 차원 = hidden_size / num_heads
            rope_theta=1000000.0,          # [한국어] RoPE(Rotary Position Embedding) 기저 주파수
            rope_scaling=None,             # [한국어] RoPE 스케일링 없음 (긴 컨텍스트 확장 미적용)
            tie_word_embeddings=False,     # [한국어] 입력 임베딩과 lm_head 가중치 공유 여부
        )

        # Mock linear layers to avoid heavy initialization
        # [한국어] 대형 Linear 레이어의 forward를 mock으로 대체하여 초기화 시 메모리/시간 절약
        with (
            patch(
                "minivllm.models.layers.linear.ColumnParallelLinear.forward",
                return_value=torch.randn(1, 10, 4096),
                # [한국어] ColumnParallelLinear.forward를 (1, 10, 4096) 랜덤 텐서 반환으로 대체
            ),
            patch(
                "minivllm.models.layers.linear.RowParallelLinear.forward",
                return_value=torch.randn(1, 10, 4096),
                # [한국어] RowParallelLinear.forward를 (1, 10, 4096) 랜덤 텐서 반환으로 대체
            ),
        ):
            model = Qwen3ForCausalLM(config)
            # [한국어] Qwen3ForCausalLM 초기화 — Linear forward가 mock이므로 실제 가중치 연산 없음

            # Verify Attention backend
            # [한국어] 첫 번째 Decoder 레이어의 self-attention 모듈 접근
            first_layer_attn = model.model.layers[0].self_attn
            # [한국어] model.model.layers[0]: 첫 번째 Decoder 블록
            # [한국어] .self_attn: Qwen3Attention 모듈 (Q/K/V 프로젝션 + 어텐션 계산)
            assert isinstance(first_layer_attn.attn, Attention)
            # [한국어] self_attn.attn이 Attention 클래스 인스턴스인지 확인
            assert isinstance(first_layer_attn.attn.backend, NPUAttentionBackend)
            # [한국어] Attention 백엔드가 NPUAttentionBackend로 선택됐는지 확인
            # [한국어] NPU 환경에서는 FlashAttention 대신 NPUAttentionBackend가 선택되어야 함

    def test_rmsnorm_npu_dispatch(self, mock_npu_environment):
        """Test that RMSNorm dispatches to NPU kernel."""
        # [한국어] 테스트 목적: NPU 환경에서 RMSNorm이 torch_npu.npu_rms_norm을 호출하는지 확인.
        # 시나리오: _NPU_RMS_NORM_AVAILABLE=True인 환경에서 RMSNorm(x) 호출.
        # 기대 결과: torch_npu.npu_rms_norm이 정확히 1번 호출됨.
        # 도메인 배경: NPU의 융합 RMSNorm 커널은 정규화 계산을 하드웨어 최적화된
        #   단일 커널로 수행하여 CUDA 경로보다 빠르다.
        layer = RMSNorm(hidden_size=4096)
        # [한국어] RMSNorm 인스턴스 생성: hidden_size=4096 (Qwen3 모델의 hidden 차원)
        x = torch.randn(1, 10, 4096)
        # [한국어] x: shape=[batch=1, seq_len=10, hidden=4096], dtype=float32

        with patch.dict("sys.modules", {"torch_npu": MagicMock()}):
            # [한국어] sys.modules에 mock torch_npu를 등록 — 실제 NPU 드라이버 없이 동작 시뮬레이션
            import torch_npu
            # [한국어] mock torch_npu import — MagicMock 객체로 대체됨

            torch_npu.npu_rms_norm.return_value = (torch.randn_like(x), x)
            # [한국어] npu_rms_norm의 반환값 설정: (정규화된 텐서, 역분산 텐서)
            # [한국어] 두 번째 원소(x)는 역정규화에 사용되는 텐서 (Qwen3에서 필요)

            layer(x)
            # [한국어] RMSNorm forward 호출 → NPU 경로에서 npu_rms_norm이 호출되어야 함
            torch_npu.npu_rms_norm.assert_called_once()
            # [한국어] npu_rms_norm이 정확히 1번 호출됐는지 검증
            # [한국어] 이 assert가 성공하면 RMSNorm이 NPU 커널로 올바르게 디스패치된 것

    def test_silu_and_mul_npu_dispatch(self, mock_npu_environment):
        """Test that SiluAndMul dispatches to NPU kernel."""
        # [한국어] 테스트 목적: NPU 환경에서 SiluAndMul이 torch_npu.npu_swiglu를 호출하는지 확인.
        # 시나리오: _NPU_SWIGLU_AVAILABLE=True인 환경에서 SiluAndMul(x) 호출.
        # 기대 결과: torch_npu.npu_swiglu가 정확히 1번 호출됨.
        # 도메인 배경: SiLU(x) * y 계산을 NPU 융합 커널(npu_swiglu)로 대체.
        #   FFN의 gate 메커니즘: gate_proj(x)를 SiLU, up_proj(x)를 그대로 곱함.
        layer = SiluAndMul()
        # [한국어] SiluAndMul 인스턴스 생성 (파라미터 없는 함수형 레이어)
        x = torch.randn(1, 10, 8192)
        # [한국어] x: shape=[batch=1, seq_len=10, hidden*2=8192], dtype=float32
        # [한국어] 8192 = intermediate_size * 2 (gate와 up 프로젝션이 concatenate된 형태)

        with patch.dict("sys.modules", {"torch_npu": MagicMock()}):
            # [한국어] mock torch_npu를 sys.modules에 등록
            import torch_npu
            # [한국어] mock torch_npu import

            torch_npu.npu_swiglu.return_value = torch.randn(1, 10, 4096)
            # [한국어] npu_swiglu 반환값: shape=[1, 10, 4096] (입력의 절반 크기 = SwiGLU 출력)

            layer(x)
            # [한국어] SiluAndMul forward → NPU 경로에서 npu_swiglu 호출되어야 함
            torch_npu.npu_swiglu.assert_called_once()
            # [한국어] npu_swiglu가 정확히 1번 호출됐는지 검증

    @patch("minivllm.models.layers.rotary_embedding._USE_NPU_ROPE", True)
    def test_rope_npu_dispatch(self, mock_npu_environment):
        """Test that RoPE dispatches to NPU kernel."""
        # [한국어] 테스트 목적: NPU 환경에서 apply_rotary_emb이 torch_npu.npu_rotary_mul을 호출하는지 확인.
        # 시나리오: _USE_NPU_ROPE=True이고 텐서 device.type=="npu"인 환경에서 apply_rotary_emb 호출.
        # 기대 결과: torch_npu.npu_rotary_mul이 정확히 1번 호출됨.
        # 도메인 배경: RoPE(Rotary Position Embedding)는 각 토큰 위치에 따라
        #   Q/K 텐서를 회전시켜 위치 정보를 인코딩한다.
        #   NPU의 npu_rotary_mul은 cos/sin 행렬 연산을 융합한다.
        from minivllm.models.layers.rotary_embedding import apply_rotary_emb
        # [한국어] apply_rotary_emb: RoPE를 텐서에 적용하는 함수 (local import)

        x = torch.randn(2, 8, 64)
        # [한국어] x: shape=[batch=2, num_heads=8, head_dim=64], dtype=float32
        cos = torch.randn(8, 32)
        # [한국어] cos: shape=[seq_len=8, rotary_dim/2=32] (위치별 코사인 값)
        sin = torch.randn(8, 32)
        # [한국어] sin: shape=[seq_len=8, rotary_dim/2=32] (위치별 사인 값)

        # Mock x.device to report 'npu'
        # [한국어] x.device.type을 "npu"로 위장 — NPU 조건 분기 강제 진입
        mock_device = MagicMock()
        mock_device.type = "npu"
        # [한국어] mock device 객체 생성: device.type == "npu" 조건을 만족하게 설정

        with patch.dict("sys.modules", {"torch_npu": MagicMock()}):
            # [한국어] mock torch_npu를 sys.modules에 등록
            import torch_npu
            # [한국어] mock torch_npu import

            torch_npu.npu_rotary_mul.return_value = torch.randn_like(x)
            # [한국어] npu_rotary_mul 반환값: x와 동일 shape의 랜덤 텐서

            with patch.object(x, "device", mock_device):
                # [한국어] x.device 속성을 mock_device로 대체 — "npu" 타입으로 위장
                apply_rotary_emb(x, cos, sin)
                # [한국어] apply_rotary_emb 호출 → NPU 경로에서 npu_rotary_mul 호출되어야 함
            torch_npu.npu_rotary_mul.assert_called_once()
            # [한국어] npu_rotary_mul이 정확히 1번 호출됐는지 검증

    def test_rotary_embedding_cache_structure(self, mock_npu_environment):
        """Test that RotaryEmbedding uses separated cos/sin caches."""
        # [한국어] 테스트 목적: RotaryEmbedding이 NPU 요구사항에 맞게 cos/sin 캐시를 분리 저장하는지 확인.
        # 시나리오: head_size=128, rotary_dim=128, max_position=1024, base=10000 설정.
        # 기대 결과:
        #   - cos_cache와 sin_cache 속성이 존재함 (분리 저장)
        #   - cos_sin_cache 속성은 없음 (CUDA 경로에서는 합쳐서 저장하지만 NPU는 분리)
        #   - cos_cache.shape == sin_cache.shape == (max_position, rotary_dim // 2)
        # 도메인 배경: CUDA 경로는 cos와 sin을 [max_position, rotary_dim]으로 합쳐 저장하지만,
        #   NPU의 npu_rotary_mul API는 cos와 sin을 별도로 입력받으므로 분리 캐시가 필요하다.
        from minivllm.models.layers.rotary_embedding import RotaryEmbedding
        # [한국어] RotaryEmbedding: RoPE 회전 행렬을 미리 계산하여 캐시하는 레이어 (local import)

        head_size = 128    # [한국어] 각 attention head의 차원 크기 (Qwen3 기본값)
        rotary_dim = 128   # [한국어] RoPE가 적용되는 차원 수 (보통 head_size와 동일)
        max_position = 1024  # [한국어] 미리 계산할 최대 위치 수 (실제 모델은 32768 이상)
        base = 10000.0     # [한국어] RoPE 기저 주파수 (Qwen3는 1000000.0이지만 테스트용 기본값)

        rope = RotaryEmbedding(head_size, rotary_dim, max_position, base)
        # [한국어] RotaryEmbedding 초기화: cos/sin 회전 행렬을 미리 계산하여 캐시에 저장

        assert hasattr(rope, "cos_cache")
        # [한국어] cos_cache 속성 존재 확인 — NPU 분리 저장 방식
        assert hasattr(rope, "sin_cache")
        # [한국어] sin_cache 속성 존재 확인 — NPU 분리 저장 방식
        assert not hasattr(rope, "cos_sin_cache")
        # [한국어] cos_sin_cache 속성이 없어야 함 — CUDA 합산 저장 방식과 구별

        expected_shape = (max_position, rotary_dim // 2)
        # [한국어] 기대 형상: (max_position=1024, rotary_dim/2=64)
        # [한국어] rotary_dim // 2: cos와 sin 각각 head_dim의 절반만 저장 (나머지 절반에 적용)
        assert rope.cos_cache.shape == expected_shape
        # [한국어] cos_cache 형상이 (1024, 64)인지 확인
        assert rope.sin_cache.shape == expected_shape
        # [한국어] sin_cache 형상이 (1024, 64)인지 확인
