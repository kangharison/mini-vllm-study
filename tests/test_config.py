# [한국어] Config 검증 단위 테스트 (test_config.py)
#
# === 파일의 역할 ===
# 이 파일은 minivllm.config.Config 데이터클래스의 유효성 검증 로직과 기본값을
# 테스트한다. Config의 __post_init__ 메서드가 잘못된 인수에 대해 ValueError를
# 올바르게 발생시키는지, 올바른 인수에 대해 정상 생성되는지를 검증한다.
# 또한 하위 호환성 속성(gpu_memory_utilization)이 device_memory_utilization에
# 올바르게 위임되는지도 확인한다.
#
# === 전체 아키텍처에서의 위치 ===
# Config는 mini-vLLM 엔진 전체의 전역 설정을 담당한다. LLMEngine, Scheduler,
# BlockManager, ModelRunner 모두 Config 인스턴스를 참조하여 동작한다.
# 따라서 Config 검증이 올바르지 않으면 엔진 전체가 잘못 초기화될 수 있다.
# 호출 체인: pytest → [이 파일] → minivllm.config.Config.__post_init__
# 실행 컨텍스트: pytest 테스트 수집기 (단일 프로세스, 개발자/CI 환경).
#
# === 타 모듈과의 연결 ===
# 의존: minivllm.config.Config (검증 대상)
# 의존: conftest.py의 temp_minimal_model_dir fixture
#       (HF config.json이 포함된 임시 디렉토리를 제공 — Config 생성에 필요)
# Config 검증 통과 시 LLMEngine이 이 Config를 받아 Scheduler, BlockManager,
# ModelRunner 초기화에 사용한다.
#
# === 주요 함수/구조체 요약 ===
# TestConfigValidation — device_memory_utilization, tensor_parallel_size,
#                        kvcache_block_size, max_num_batched_tokens,
#                        gpu_memory_utilization(하위 호환) 검증 테스트 모음.
# TestConfigDefaults  — Config 기본값(max_num_seqs=512, kvcache_block_size=64 등)
#                       이 올바른지 검증하는 테스트 모음.
# TestConfigInvalidPaths — 존재하지 않는 모델 경로에 대한 오류 처리 검증.
"""Unit tests for configuration module.

Tests the Config dataclass to ensure proper validation and initialization.
"""

from pathlib import Path  # [한국어] fixture가 반환하는 임시 디렉토리 경로 타입으로 사용

import pytest  # [한국어] ValueError 발생 검증을 위한 pytest.raises 사용

from minivllm.config import Config  # [한국어] 테스트 대상: 엔진 전역 설정 데이터클래스


class TestConfigValidation:
    """Test Config validation and parameter constraints."""
    # [한국어] Config.__post_init__ 검증 로직 테스트 클래스.
    # Config는 @dataclass이며 __post_init__에서 모든 필드 값 범위를 검증한다.
    # 검증 실패 시 ValueError를 발생시켜 잘못된 설정으로 엔진이 초기화되는 것을 방지한다.

    def test_device_memory_utilization_valid_range(
        self, temp_minimal_model_dir: Path
    ) -> None:
        """Test that device_memory_utilization validation works correctly."""
        # [한국어] 테스트 목적: device_memory_utilization=0.5가 정상 생성되는지 확인.
        # 시나리오: 유효 범위(0.1~1.0) 안의 값을 전달했을 때 Config가 정상 생성되어야 한다.
        # 기대 결과: ValueError 없이 Config 객체가 생성되고 설정값이 그대로 저장됨.
        # 도메인 배경: device_memory_utilization은 GPU/NPU 메모리 중 KV 캐시에 할당할
        #   비율(0.0~1.0)이다. 너무 낮으면 KV 블록이 부족하고, 1.0 초과는 불가능하다.
        config = Config(str(temp_minimal_model_dir), device_memory_utilization=0.5)
        # [한국어] temp_minimal_model_dir: conftest.py가 생성한 HF config.json이 있는 임시 디렉토리
        # [한국어] device_memory_utilization=0.5: 디바이스 메모리의 50%를 KV 캐시에 할당
        assert config.device_memory_utilization == 0.5
        # [한국어] 설정된 값이 그대로 저장됐는지 확인 — __post_init__이 값을 바꾸지 않음을 검증

    def test_device_memory_utilization_too_low(
        self, temp_minimal_model_dir: Path
    ) -> None:
        """Test that device_memory_utilization validation rejects too-low values."""
        # [한국어] 테스트 목적: 최소 허용값(0.1) 미만인 0.05 입력 시 ValueError 발생 확인.
        # 시나리오: device_memory_utilization=0.05 (5%)는 너무 낮아 KV 캐시를 거의 못 만들므로
        #   Config.__post_init__이 즉시 거부해야 한다.
        # 기대 결과: ValueError이 발생하며 오류 메시지에 "device_memory_utilization" 포함.
        with pytest.raises(ValueError, match="device_memory_utilization"):
            # [한국어] pytest.raises: 블록 안의 코드가 ValueError를 발생시키는지 검증
            # [한국어] match="device_memory_utilization": 오류 메시지에 해당 필드명이 포함됐는지 확인
            Config(str(temp_minimal_model_dir), device_memory_utilization=0.05)

    def test_device_memory_utilization_too_high(
        self, temp_minimal_model_dir: Path
    ) -> None:
        """Test that device_memory_utilization validation rejects too-high values."""
        # [한국어] 테스트 목적: 최대 허용값(1.0) 초과인 1.5 입력 시 ValueError 발생 확인.
        # 시나리오: 물리 메모리의 150%는 할당 불가능하므로 Config가 즉시 거부해야 한다.
        # 기대 결과: ValueError 발생, 오류 메시지에 "device_memory_utilization" 포함.
        with pytest.raises(ValueError, match="device_memory_utilization"):
            Config(str(temp_minimal_model_dir), device_memory_utilization=1.5)

    def test_tensor_parallel_size_valid_range(
        self, temp_minimal_model_dir: Path
    ) -> None:
        """Test that tensor_parallel_size validation works correctly."""
        # [한국어] 테스트 목적: tensor_parallel_size=4가 정상 허용되는지 확인.
        # 시나리오: TP=4는 4개의 GPU에 모델을 분산하는 유효한 설정이다.
        # 도메인 배경: Tensor Parallelism(TP)은 모델 가중치를 여러 GPU에 분산하는 기법.
        #   ColumnParallelLinear는 출력 차원을, RowParallelLinear는 입력 차원을 분할한다.
        #   mini-vLLM에서 허용 범위는 [1, 8] (1=단일 GPU, 최대 8 GPU 병렬).
        # 기대 결과: ValueError 없이 Config가 생성되고 tensor_parallel_size=4로 저장됨.
        # Valid values
        config = Config(str(temp_minimal_model_dir), tensor_parallel_size=4)
        assert config.tensor_parallel_size == 4  # [한국어] 설정값이 그대로 보존됐는지 검증

    def test_tensor_parallel_size_too_high(self, temp_minimal_model_dir: Path) -> None:
        """Test that tensor_parallel_size validation rejects too-high values."""
        # [한국어] 테스트 목적: tensor_parallel_size=16이 최대치(8) 초과로 거부되는지 확인.
        # 시나리오: TP=16은 mini-vLLM이 지원하지 않는 범위이므로 Config가 거부해야 한다.
        # 기대 결과: ValueError 발생, 오류 메시지에 "tensor_parallel_size" 포함.
        with pytest.raises(ValueError, match="tensor_parallel_size"):
            Config(str(temp_minimal_model_dir), tensor_parallel_size=16)

    def test_kvcache_block_size_divisibility(
        self, temp_minimal_model_dir: Path
    ) -> None:
        """Test that kvcache_block_size must be divisible by 256."""
        # [한국어] 테스트 목적: kvcache_block_size=512(256의 배수)가 정상 허용되는지 확인.
        # 도메인 배경: KV 캐시 블록 크기는 FlashAttention의 메모리 정렬 요구사항을 충족해야 한다.
        #   CUDA의 경우 warp 크기(32)와 FlashAttention 타일 크기를 고려하여
        #   kvcache_block_size는 64의 배수(또는 256의 배수)여야 한다.
        #   기본값은 64이며, 더 큰 블록은 메모리 할당 단위를 키워 단편화를 줄인다.
        # 기대 결과: ValueError 없이 Config가 생성되고 kvcache_block_size=512로 저장됨.
        # Valid size (divisible by 256)
        config = Config(str(temp_minimal_model_dir), kvcache_block_size=512)
        assert config.kvcache_block_size == 512  # [한국어] 설정값이 변경 없이 저장됐는지 검증

    def test_kvcache_block_size_not_divisible(
        self, temp_minimal_model_dir: Path
    ) -> None:
        """Test that kvcache_block_size validation rejects non-divisible values."""
        # [한국어] 테스트 목적: kvcache_block_size=300(64나 256의 배수가 아님)이 거부되는지 확인.
        # 시나리오: 300은 FlashAttention 정렬 요구사항을 위반하므로 Config가 거부해야 한다.
        # 기대 결과: ValueError 발생, 오류 메시지에 "kvcache_block_size" 포함.
        with pytest.raises(ValueError, match="kvcache_block_size"):
            Config(str(temp_minimal_model_dir), kvcache_block_size=300)

    def test_max_num_batched_tokens_positive(
        self, temp_minimal_model_dir: Path
    ) -> None:
        """Test that max_num_batched_tokens must be positive."""
        # [한국어] 테스트 목적: max_num_batched_tokens=0이 거부되는지 확인.
        # 도메인 배경: max_num_batched_tokens는 한 step에서 Prefill+Decode 합산으로
        #   처리할 수 있는 최대 토큰 수이다. 0이면 어떤 요청도 처리할 수 없으므로 유효하지 않다.
        # 기대 결과: ValueError 발생, 오류 메시지에 "max_num_batched_tokens" 포함.
        with pytest.raises(ValueError, match="max_num_batched_tokens"):
            Config(str(temp_minimal_model_dir), max_num_batched_tokens=0)

    def test_gpu_memory_utilization_backward_compatibility(
        self, temp_minimal_model_dir: Path
    ) -> None:
        """Test backward compatibility property for gpu_memory_utilization."""
        # [한국어] 테스트 목적: gpu_memory_utilization 속성이 device_memory_utilization에
        #   올바르게 위임(getter/setter)되는지 확인.
        # 시나리오: 구버전 API는 gpu_memory_utilization이라는 이름을 사용했다.
        #   하위 호환성을 위해 이 속성이 내부적으로 device_memory_utilization과 동기화되어야 한다.
        # 기대 결과: getter는 device_memory_utilization 값을 반환하고,
        #   setter는 device_memory_utilization을 갱신한다.
        config = Config(str(temp_minimal_model_dir), device_memory_utilization=0.7)
        assert config.gpu_memory_utilization == 0.7
        # [한국어] getter: gpu_memory_utilization이 device_memory_utilization(0.7)을 반환

        # Test setter
        # [한국어] setter: gpu_memory_utilization에 대입하면 device_memory_utilization이 갱신됨
        config.gpu_memory_utilization = 0.8
        assert config.device_memory_utilization == 0.8
        # [한국어] setter 적용 후 device_memory_utilization이 0.8로 갱신됐는지 확인


class TestConfigDefaults:
    """Test Config default values."""
    # [한국어] Config 인스턴스를 인수 없이 생성했을 때 기본값이 올바른지 검증.
    # 기본값은 일반적인 LLM 추론 환경에서 합리적인 성능/메모리 균형을 제공하도록 설계됐다.

    def test_default_values(self, temp_minimal_model_dir: Path) -> None:
        """Test that Config has reasonable default values."""
        # [한국어] 테스트 목적: Config()를 모델 경로만 지정하고 생성했을 때
        #   모든 기본값이 예상과 일치하는지 검증.
        # 시나리오: 사용자가 Config(model_path)만 호출하는 최소 사용 케이스.
        # 기대 결과: 아래 6개 기본값이 모두 올바른 값으로 설정됨.
        config = Config(str(temp_minimal_model_dir))
        # [한국어] 모델 경로만 지정, 나머지는 모두 dataclass 기본값으로 초기화
        assert config.max_num_batched_tokens == 16384
        # [한국어] 한 step에서 처리 가능한 최대 토큰 수: 16384 = 2^14, Prefill+Decode 합산
        assert config.max_num_seqs == 512
        # [한국어] 동시에 처리할 수 있는 최대 시퀀스(요청) 수: Scheduler의 running 큐 상한
        assert config.max_model_len == 4096
        # [한국어] 단일 시퀀스의 최대 토큰 길이 (프롬프트 + 생성 토큰 합산)
        assert config.device_memory_utilization == 0.9
        # [한국어] 디바이스 메모리의 90%를 KV 캐시에 할당 — 나머지 10%는 모델 가중치 등에 예비
        assert config.tensor_parallel_size == 1
        # [한국어] 기본값은 단일 GPU (TP 없음) — 멀티 GPU는 명시적으로 지정해야 함
        assert config.enforce_eager is False
        # [한국어] CUDA Graph 최적화 활성화 (enforce_eager=False → 그래프 캡처/replay 사용)
        assert config.kvcache_block_size == 64
        # [한국어] KV 캐시 블록 1개당 64 토큰 — FlashAttention 정렬 요구사항 충족 최소값


class TestConfigInvalidPaths:
    """Test Config validation for invalid paths."""
    # [한국어] 모델 디렉토리 경로 검증 테스트.
    # Config는 __post_init__에서 model 경로가 실제로 존재하는 디렉토리인지 확인하며,
    # 유효하지 않은 경로는 즉시 ValueError로 거부한다.

    def test_invalid_model_path(self) -> None:
        """Test that invalid model path raises appropriate error."""
        # [한국어] 테스트 목적: 존재하지 않는 모델 경로가 즉시 거부되는지 확인.
        # 시나리오: /nonexistent/path/to/model은 파일시스템에 없는 경로.
        # 기대 결과: ValueError 발생, 오류 메시지에 "not a valid directory" 포함.
        # 도메인 배경: Config는 초기화 시 HF config.json을 이 경로에서 로드해야 하므로
        #   경로가 유효하지 않으면 이후 모든 초기화가 실패한다. 조기에 거부하는 것이 안전하다.
        with pytest.raises(ValueError, match="not a valid directory"):
            Config(model="/nonexistent/path/to/model")
            # [한국어] fixture 없이 직접 잘못된 경로 전달 — 경로 검증이 fixture 의존 없이 동작해야 함


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
    # [한국어] 이 파일을 직접 실행할 때 verbose 모드로 pytest 실행 (IDE 디버깅 시 편의)
