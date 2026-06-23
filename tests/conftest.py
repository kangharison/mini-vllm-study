"""
# [한국어 설명] pytest 공통 픽스처 및 설정 모듈 (conftest.py)

=== 파일의 역할 ===
이 파일은 mini-vLLM 테스트 스위트 전체에 걸쳐 공유되는 pytest 픽스처(fixture)를
한 곳에 정의하여 코드 중복을 줄이고 테스트 유지보수성을 높이는 설정 모듈이다.
pytest는 conftest.py를 자동 발견하여 같은 디렉토리 및 하위 디렉토리의 모든 테스트에
여기서 정의된 픽스처를 자동으로 주입한다. 실제 GPU, 모델 가중치, 네트워크가 없어도
테스트를 실행할 수 있도록 MagicMock 기반 목(mock) 객체를 중심으로 구성한다.

=== 전체 아키텍처에서의 위치 ===
tests/ 디렉토리의 최상위에 위치하여 아래 4개 테스트 파일이 공통으로 사용하는
인프라 레이어를 담당한다:
  - test_model_runner.py  : ModelRunner(ModelManager, DistributedManager, InferenceExecutor) 단위 테스트
  - test_llm_engine.py    : LLMEngine(Scheduler + ModelRunner) 시나리오 테스트
  - test_page_attention.py: PageAttention Decode 정확성 테스트
  - test_scheduler.py     : Scheduler(BlockManager + 2단계 스케줄링) 단위 테스트
이 파일의 픽스처가 올바르지 않으면 모든 하위 테스트가 연쇄 실패한다.

=== 타 모듈과의 연결 ===
의존하는 minivllm 모듈:
  - minivllm.config.Config             : 전역 추론 설정(모델 경로, KV 캐시 크기, TP 크기 등)
  - minivllm.engine.sequence.Sequence  : 토큰 ID + SamplingParams 를 묶은 추론 상태 단위
  - minivllm.sampling_params.SamplingParams : 사용자 샘플링 파라미터 (temperature, max_tokens 등)
patch 대상(테스트 격리):
  - transformers.AutoTokenizer.from_pretrained : HuggingFace 토크나이저 로드 차단
  - minivllm.engine.model_runner.ModelRunner   : 실제 GPU 모델 실행 차단
  - minivllm.engine.model_runner.ModelManager  : 모델 가중치 로드 차단
  - minivllm.engine.model_runner.DistributedManager : NCCL/HCCL 초기화 차단
  - minivllm.engine.model_runner.InferenceExecutor  : CUDA Graph 캡처 차단

=== 주요 함수/구조체 요약 ===
픽스처 그룹 (pytest fixture):
  - model_config_json / minimal_config_json / short_model_config_json : JSON 문자열 (모델 설정 변형)
  - temp_model_dir / temp_model_dir_with_blocks / temp_minimal_model_dir / temp_short_model_dir :
      임시 디렉토리에 config.json을 배치하는 모의 모델 디렉토리 (pytest tmp_path 사용)
  - default_config / small_batch_config / limited_cache_config : Config 인스턴스 변형
  - simple_sequence / short_sequence / long_sequence / single_block_sequence / multi_block_sequence :
      다양한 길이의 Sequence 인스턴스
  - mock_tokenizer / mock_model_runner / mock_model_manager / mock_distributed_manager /
    mock_inference_executor / fully_mocked_model_runner :
      실제 GPU/모델 없이 인터페이스 동작만 검증하기 위한 MagicMock 기반 mock 픽스처
pytest_configure(): pytest 실행 시 커스텀 마커(slow, integration, cuda, npu)를 등록한다.
"""

"""Pytest configuration and shared fixtures for mini-vLLM tests.

This module provides common fixtures used across multiple test files
to reduce code duplication and improve test maintainability.
"""

from collections.abc import Generator  # [한국어] Generator 타입 힌트: yield 기반 픽스처의 반환 타입에 사용 (픽스처가 컨텍스트 관리자처럼 setup/teardown을 분리)
from pathlib import Path  # [한국어] 파일 시스템 경로 추상화: 임시 모델 디렉토리(tmp_path) 생성 및 config.json 파일 쓰기에 사용
from unittest.mock import MagicMock, patch  # [한국어] MagicMock: 실제 클래스의 인터페이스를 흉내 내는 mock 객체 생성; patch: 특정 심볼을 mock으로 일시 교체하는 컨텍스트 관리자/데코레이터

import pytest  # [한국어] pytest 테스트 프레임워크: fixture 데코레이터, 마커, Config 클래스 사용

from minivllm.config import Config  # [한국어] 전역 추론 설정 클래스: 모델 경로, max_num_seqs, kvcache_block_size, tensor_parallel_size 등을 담는다
from minivllm.engine.sequence import Sequence  # [한국어] 추론 상태 단위: token_ids + SamplingParams + block_table + SequenceStatus를 관리
from minivllm.sampling_params import SamplingParams  # [한국어] 사용자 샘플링 파라미터: temperature, max_tokens, top_p 등 생성 전략을 정의

# =============================================================================
# Model Configuration Fixtures
# =============================================================================


@pytest.fixture
def model_config_json() -> str:
    """Return a standard model configuration JSON string."""
    # [한국어] 표준 LLaMA 형식 모델 설정 JSON 문자열을 반환하는 픽스처.
    # hidden_size=768, 12 레이어, 12 어텐션 헤드는 작은 검증용 모델 크기 (실제 GPU 불필요).
    # max_position_embeddings=4096: 시퀀스가 최대 4096 토큰까지 처리 가능함을 의미.
    # torch_dtype="float32": 정밀도 타입; CPU 테스트에서 float32를 사용해 GPU 없이도 동작.
    return (
        '{"model_type": "llama", '  # [한국어] 모델 아키텍처 식별자: LLaMA 계열 (Qwen2/3도 이 타입 기반)
        '"hidden_size": 768, '  # [한국어] 임베딩 및 히든 레이어 차원 수 (실제 LLaMA-7B는 4096)
        '"num_hidden_layers": 12, '  # [한국어] Transformer 블록(레이어) 개수 (실제는 32)
        '"num_attention_heads": 12, '  # [한국어] Multi-head Attention의 쿼리 헤드 수
        '"max_position_embeddings": 4096, '  # [한국어] RoPE 위치 인코딩 최대 시퀀스 길이 상한
        '"torch_dtype": "float32"}'  # [한국어] 파라미터 저장 dtype; 테스트에서는 float32로 정밀도 손실 없이 검증
    )


@pytest.fixture
def minimal_config_json() -> str:
    """Return a minimal model configuration JSON string."""
    # [한국어] 최소한의 필수 필드만 포함한 설정 JSON 픽스처.
    # hidden_size, num_hidden_layers, num_attention_heads가 누락된 상태.
    # Config 클래스가 이 필드들 없이도 초기화를 허용하는지(디폴트값 처리) 테스트하는 데 사용.
    return (
        '{"model_type": "llama", '  # [한국어] 필수 모델 타입 식별자 (registry 조회 키)
        '"max_position_embeddings": 4096, '  # [한국어] 위치 인코딩 상한만 포함; 나머지는 Config 기본값
        '"torch_dtype": "float32"}'  # [한국어] 필수 dtype 지정; 없으면 Config 파싱 오류 가능
    )


@pytest.fixture
def short_model_config_json() -> str:
    """Return a model configuration with short max_position_embeddings."""
    # [한국어] max_position_embeddings=128로 제한한 짧은 컨텍스트 설정 픽스처.
    # Scheduler의 max_num_batched_tokens 상한 검증 시 사용: Config는 max_model_len을
    # max_position_embeddings로 설정하므로, 128 토큰 초과 시 오류가 발생해야 한다.
    return (
        '{"model_type": "llama", '  # [한국어] 모델 타입 (registry 조회 키)
        '"max_position_embeddings": 128, '  # [한국어] 최대 컨텍스트 128 토큰으로 제한 — 배치 토큰 상한 테스트 목적
        '"torch_dtype": "float32"}'  # [한국어] 부동소수점 형식
    )


# =============================================================================
# Temporary Model Directory Fixtures
# =============================================================================


@pytest.fixture
def temp_model_dir(tmp_path: Path, model_config_json: str) -> Path:
    """Create a temporary model directory with config.json.

    Returns:
        Path to the temporary model directory.
    """
    # [한국어] pytest가 제공하는 임시 디렉토리(tmp_path) 아래에 모의 모델 디렉토리를 생성하는 픽스처.
    # Config 클래스는 초기화 시 model 경로 아래의 config.json을 HuggingFace 형식으로 파싱하므로,
    # 실제 모델 파일(가중치) 없이도 Config 객체를 생성할 수 있도록 config.json만 배치한다.
    # 이 픽스처를 사용하는 다른 픽스처: temp_model_dir_with_blocks, default_config 등.
    model_dir = tmp_path / "test_model"  # [한국어] 임시 경로 하위에 'test_model' 서브디렉토리 경로 정의
    model_dir.mkdir()  # [한국어] 실제 디렉토리 생성 (없으면 Config 초기화 시 'not a valid directory' 오류)
    (model_dir / "config.json").write_text(model_config_json)  # [한국어] HuggingFace 형식의 config.json 작성; Config가 이 파일을 json.loads()로 파싱
    return model_dir  # [한국어] 생성된 모의 모델 디렉토리 경로 반환 (테스트에서 str(model_dir)로 Config에 전달)


@pytest.fixture
def temp_model_dir_with_blocks(tmp_path: Path, model_config_json: str) -> Path:
    """Create a temporary model directory with config.json and extra KV cache blocks.

    Returns:
        Path to the temporary model directory with more cache blocks.
    """
    # [한국어] KV 캐시 블록을 더 많이 쓰는 시나리오 테스트를 위한 별도 임시 모델 디렉토리 픽스처.
    # temp_model_dir과 동일한 config.json 내용이지만 디렉토리 이름이 달라
    # tmp_path 충돌 없이 두 픽스처가 동시에 사용될 수 있다.
    # 실제로 블록 수 차이는 Config(num_kvcache_blocks=...)로 조정하므로, 이 픽스처 자체에는 블록 수 변경 없음.
    model_dir = tmp_path / "test_model_blocks"  # [한국어] 'test_model_blocks' 이름으로 별도 임시 디렉토리
    model_dir.mkdir()  # [한국어] 디렉토리 생성
    (model_dir / "config.json").write_text(model_config_json)  # [한국어] 표준 config.json 배치
    return model_dir  # [한국어] 모의 모델 디렉토리 경로 반환


@pytest.fixture
def temp_minimal_model_dir(tmp_path: Path, minimal_config_json: str) -> Path:
    """Create a minimal temporary model directory with config.json.

    Returns:
        Path to the temporary model directory.
    """
    # [한국어] 최소 설정 JSON(minimal_config_json)을 사용하는 임시 모델 디렉토리 픽스처.
    # Config가 hidden_size 등 선택적 필드 없이도 정상 초기화되는지 검증하는 테스트에 사용.
    model_dir = tmp_path / "test_model"  # [한국어] 표준 'test_model' 이름 사용 (tmp_path가 테스트마다 격리됨)
    model_dir.mkdir()  # [한국어] 디렉토리 생성
    (model_dir / "config.json").write_text(minimal_config_json)  # [한국어] 최소 필드만 포함한 config.json 배치
    return model_dir  # [한국어] 경로 반환


@pytest.fixture
def temp_short_model_dir(tmp_path: Path, short_model_config_json: str) -> Path:
    """Create a temporary model directory with short max_position_embeddings.

    Returns:
        Path to the temporary model directory.
    """
    # [한국어] max_position_embeddings=128인 짧은 컨텍스트 모델 디렉토리 픽스처.
    # Scheduler에서 max_num_batched_tokens가 max_model_len(=128)을 초과하는 상황을 검증할 때 사용.
    # Config 생성 시 max_num_batched_tokens > max_model_len 이면 경고 또는 조정이 일어나야 한다.
    model_dir = tmp_path / "test_model"  # [한국어] 임시 디렉토리 경로
    model_dir.mkdir()  # [한국어] 디렉토리 생성
    (model_dir / "config.json").write_text(short_model_config_json)  # [한국어] max_position_embeddings=128 설정 배치
    return model_dir  # [한국어] 경로 반환


# =============================================================================
# Config Fixtures
# =============================================================================


@pytest.fixture
def default_config(temp_model_dir: Path) -> Config:
    """Create a default Config instance with standard settings.

    Returns:
        Config instance with num_kvcache_blocks=100.
    """
    # [한국어] 대부분의 단위 테스트에서 사용하는 표준 Config 픽스처.
    # num_kvcache_blocks=100: BlockManager가 관리하는 KV 캐시 블록 총 개수.
    # 기본 kvcache_block_size=64 토큰이므로 총 6400 토큰 분량의 KV 캐시.
    # max_num_seqs, max_num_batched_tokens는 Config 기본값(각각 256, 8192) 사용.
    return Config(str(temp_model_dir), num_kvcache_blocks=100)  # [한국어] 임시 모델 경로 + 100 블록으로 Config 인스턴스 생성


@pytest.fixture
def small_batch_config(temp_model_dir: Path) -> Config:
    """Create a Config instance with small batch settings for testing.

    Returns:
        Config instance with limited resources.
    """
    # [한국어] 배치 크기와 토큰 수가 작은 제한적 리소스 Config 픽스처.
    # max_num_seqs=2: 한 번에 최대 2개 시퀀스만 배치에 포함 (Scheduler 상한 테스트).
    # max_num_batched_tokens=128: 배치 내 전체 토큰 수 상한 (Prefill 단계 토큰 수 제한 테스트).
    # num_kvcache_blocks=10: 블록 풀이 매우 작아 선점(preemption) 테스트에 유용.
    return Config(
        str(temp_model_dir),  # [한국어] 임시 모델 디렉토리 경로
        max_num_seqs=2,  # [한국어] 배치 내 최대 시퀀스 수: 2 (Scheduler.max_num_seqs 설정)
        max_num_batched_tokens=128,  # [한국어] 배치 내 최대 토큰 수: 128 (Prefill 시 합산 토큰 수 상한)
        num_kvcache_blocks=10,  # [한국어] KV 캐시 블록 풀 크기: 10 (블록 부족 → 선점 시나리오용)
    )


@pytest.fixture
def limited_cache_config(temp_model_dir: Path) -> Config:
    """Create a Config instance with very limited KV cache.

    Returns:
        Config instance for testing cache pressure scenarios.
    """
    # [한국어] KV 캐시가 극단적으로 적은 Config 픽스처: 블록 부족(cache pressure) 시나리오 전용.
    # num_kvcache_blocks=2: 단 2개의 블록만 사용 가능 → 여러 시퀀스 실행 시 필연적으로 선점 발생.
    # max_num_seqs=10, max_num_batched_tokens=4096: 시퀀스/토큰 수 상한은 넉넉하게 설정.
    # → KV 캐시 부족이 선점의 원인임을 격리해서 테스트하기 위한 구성.
    return Config(
        str(temp_model_dir),  # [한국어] 임시 모델 경로
        max_num_seqs=10,  # [한국어] 배치 내 최대 시퀀스 10개 (캐시 압박의 원인은 시퀀스 수가 아님을 명시)
        max_num_batched_tokens=4096,  # [한국어] 토큰 수는 충분히 허용
        num_kvcache_blocks=2,  # [한국어] 블록 풀을 극단적으로 2개로 제한 → BlockManager.allocate() 실패 유발
    )


# =============================================================================
# Sequence Fixtures
# =============================================================================


@pytest.fixture
def simple_sequence() -> Sequence:
    """Create a simple sequence with default sampling params.

    Returns:
        Sequence with 5 tokens.
    """
    # [한국어] 5개 토큰([1,2,3,4,5])으로 구성된 기본 Sequence 픽스처.
    # Scheduler, BlockManager 단위 테스트에서 가장 자주 사용하는 최소 크기 시퀀스.
    # SamplingParams() 기본값: temperature=1.0, max_tokens=256 (Config에 따라 다를 수 있음).
    return Sequence(token_ids=[1, 2, 3, 4, 5], sampling_params=SamplingParams())  # [한국어] 5개 토큰 + 기본 샘플링 파라미터로 Sequence 생성


@pytest.fixture
def short_sequence() -> Sequence:
    """Create a short sequence for testing.

    Returns:
        Sequence with 3 tokens.
    """
    # [한국어] 3개 토큰으로 구성된 최소 크기 Sequence 픽스처.
    # 블록 할당이 1 블록 이내에서 완료되는 경우(3 < block_size=64)를 검증할 때 사용.
    return Sequence(token_ids=[1, 2, 3], sampling_params=SamplingParams())  # [한국어] 3토큰 시퀀스


@pytest.fixture
def long_sequence() -> Sequence:
    """Create a long sequence for testing.

    Returns:
        Sequence with 10 tokens.
    """
    # [한국어] 10개 토큰으로 구성된 Sequence 픽스처.
    # 여전히 1 블록(64 토큰) 이내이지만, 다양한 토큰 값(1~10)을 포함하므로
    # 프리픽스 캐시 해시(xxhash) 계산 시 다양한 경우를 검증하는 데 유용.
    return Sequence(
        token_ids=[1, 2, 3, 4, 5, 6, 7, 8, 9, 10], sampling_params=SamplingParams()  # [한국어] 10개 서로 다른 토큰 + 기본 샘플링 파라미터
    )


@pytest.fixture
def single_block_sequence() -> Sequence:
    """Create a sequence that fits exactly in one block (256 tokens).

    Returns:
        Sequence with 256 identical tokens.
    """
    # [한국어] 정확히 256개 토큰으로 구성된 Sequence 픽스처.
    # 기본 block_size=64 기준으로는 4 블록을 정확히 채우는 크기.
    # (주의: 픽스처 이름의 'single_block'은 block_size=256을 가정한 명칭으로,
    #  기본 block_size=64 환경에서는 4 블록이 필요하다.)
    # BlockManager.allocate()가 여러 블록을 연속 할당하는 경로를 검증할 때 사용.
    return Sequence(token_ids=[1] * 256, sampling_params=SamplingParams())  # [한국어] [1,1,...,1] 256개 동일 토큰 — 프리픽스 캐시 히트 시 동일 해시 반복 확인 가능


@pytest.fixture
def multi_block_sequence() -> Sequence:
    """Create a sequence spanning multiple blocks.

    Returns:
        Sequence with 512 tokens (2 blocks).
    """
    # [한국어] 512개 토큰으로 구성된 멀티 블록 Sequence 픽스처.
    # block_size=64 기준으로 정확히 8 블록 사용. block_size=256이면 2 블록.
    # Sequence.block_table이 여러 블록 ID를 담는 경우를 검증: 인덱스 산술이 올바른지 확인.
    # list(range(512)): 토큰 ID가 0부터 511까지 모두 달라 프리픽스 해시 다양성 확보.
    return Sequence(token_ids=list(range(512)), sampling_params=SamplingParams())  # [한국어] 0~511 토큰 512개 — 멀티 블록 할당 및 블록 테이블 구성 검증


# =============================================================================
# SamplingParams Fixtures
# =============================================================================


@pytest.fixture
def default_sampling_params() -> SamplingParams:
    """Return default sampling parameters."""
    # [한국어] 기본 SamplingParams 픽스처.
    # temperature=1.0, max_tokens=256 (기본값): 중립적 샘플링 설정.
    # 샘플링 파이프라인(temperature → top_k → top_p → multinomial)을 특별히 제어하지 않는 상황에 사용.
    return SamplingParams()  # [한국어] 모든 값이 기본값인 SamplingParams 인스턴스


@pytest.fixture
def greedy_sampling_params() -> SamplingParams:
    """Return sampling parameters for greedy decoding (low temperature)."""
    # [한국어] 그리디(greedy) 디코딩에 가까운 SamplingParams 픽스처.
    # temperature=0.1: 매우 낮은 온도 → softmax 출력이 최댓값 토큰에 집중 → 결정론적 생성에 가까움.
    # max_tokens=50: 생성 토큰 수 상한 50개 — postprocess() 완료 판정 기준.
    return SamplingParams(temperature=0.1, max_tokens=50)  # [한국어] 저온(거의 greedy) + 50 토큰 제한


@pytest.fixture
def creative_sampling_params() -> SamplingParams:
    """Return sampling parameters for creative generation (high temperature)."""
    # [한국어] 창의적(고온) 생성을 위한 SamplingParams 픽스처.
    # temperature=1.5: 높은 온도 → 낮은 확률 토큰도 샘플링될 가능성 증가 (다양성 ↑).
    # max_tokens=100: 더 긴 생성 허용.
    # top_p=0.9: nucleus 샘플링 — 누적 확률 90% 이내 토큰 집합에서만 샘플링 (꼬리 절단).
    return SamplingParams(temperature=1.5, max_tokens=100, top_p=0.9)  # [한국어] 고온 + nucleus 샘플링 + 100 토큰


# =============================================================================
# Mock Fixtures
# =============================================================================


@pytest.fixture
def mock_tokenizer() -> Generator[MagicMock, None, None]:
    """Provide a mocked tokenizer for testing.

    Yields:
        MagicMock: Mocked tokenizer instance.
    """
    # [한국어] HuggingFace AutoTokenizer.from_pretrained()를 MagicMock으로 교체하는 픽스처.
    # 실제 모델 파일(tokenizer.json, vocab 등)이 없어도 토크나이저 인터페이스를 모의 구현.
    # patch() 컨텍스트: yield 이전에 patch 적용, yield 이후(테스트 종료 후) 자동 복원.
    # 호출자: test_llm_engine.py (LLMEngine.add_request(), generate() 등 토크나이저 의존 테스트).
    with patch("transformers.AutoTokenizer.from_pretrained") as mock:  # [한국어] 'transformers.AutoTokenizer.from_pretrained' 심볼을 MagicMock으로 일시 교체
        mock_tokenizer = MagicMock()  # [한국어] 토크나이저 인스턴스를 흉내 내는 MagicMock 객체 생성
        mock_tokenizer.encode.return_value = [1, 2, 3, 4, 5]  # [한국어] encode("임의의 문자열") 호출 시 항상 [1,2,3,4,5] 반환 (실제 토크나이징 없음)
        mock_tokenizer.decode.return_value = "Generated text"  # [한국어] decode([토큰 ID들]) 호출 시 항상 "Generated text" 반환
        mock_tokenizer.eos_token_id = 2  # [한국어] EOS(End-of-Sequence) 토큰 ID = 2; Scheduler.postprocess()가 EOS 도달 시 시퀀스를 완료 처리하는 데 사용
        mock.return_value = mock_tokenizer  # [한국어] from_pretrained()가 호출되면 위에서 설정한 mock 인스턴스 반환
        yield mock_tokenizer  # [한국어] 테스트 함수에 mock_tokenizer 객체를 주입; 테스트 종료 후 with 블록 종료 시 patch 자동 해제


@pytest.fixture
def mock_model_runner() -> Generator[MagicMock, None, None]:
    """Provide a mocked ModelRunner for testing.

    Yields:
        MagicMock: Mocked ModelRunner class.
    """
    # [한국어] minivllm.engine.model_runner.ModelRunner 클래스 자체를 MagicMock으로 교체하는 픽스처.
    # LLMEngine은 내부적으로 ModelRunner를 생성하므로, 이 patch로 실제 GPU/프로세스 초기화를 막는다.
    # 주의: 클래스 자체를 mock하므로 mock() 호출이 mock 인스턴스를 반환한다.
    with patch("minivllm.engine.model_runner.ModelRunner") as mock:  # [한국어] ModelRunner 클래스를 MagicMock 클래스로 교체 (LLMEngine.__init__에서 ModelRunner(config, ...) 호출 가로채기)
        yield mock  # [한국어] mock(클래스) 자체를 테스트에 주입; mock_runner.return_value로 인스턴스 mock에 접근 가능


@pytest.fixture
def mock_llm_engine_deps(
    mock_model_runner: MagicMock, mock_tokenizer: MagicMock
) -> tuple[MagicMock, MagicMock]:
    """Provide both mocked dependencies for LLMEngine testing.

    Returns:
        Tuple of (mock_model_runner, mock_tokenizer).
    """
    # [한국어] LLMEngine의 두 주요 의존성(ModelRunner, Tokenizer)을 동시에 mock하는 편의 픽스처.
    # mock_model_runner: ModelRunner 클래스 mock → GPU 초기화 차단.
    # mock_tokenizer: AutoTokenizer.from_pretrained mock → 토크나이저 파일 로드 차단.
    # 두 픽스처를 함께 의존하므로 두 patch가 동시에 활성화된다.
    return mock_model_runner, mock_tokenizer  # [한국어] 두 mock 객체를 튜플로 반환 (테스트에서 개별 접근 가능)


@pytest.fixture
def mock_model_manager() -> Generator[MagicMock, None, None]:
    """Provide a mocked ModelManager for testing.

    Yields:
        MagicMock: Mocked ModelManager class.
    """
    # [한국어] ModelManager 클래스를 MagicMock으로 교체하는 픽스처.
    # ModelManager는 모델 가중치 로드, 검증, 디바이스 이동을 담당하므로,
    # 이 mock 없이는 실제 모델 파일(safetensors)과 GPU 메모리가 필요하다.
    # fully_mocked_model_runner 픽스처의 구성 요소로 사용된다.
    with patch("minivllm.engine.model_runner.ModelManager") as mock:  # [한국어] ModelManager 클래스를 mock으로 교체
        mock_instance = MagicMock()  # [한국어] ModelManager 인스턴스를 흉내 내는 mock 객체
        mock_instance.initialize = MagicMock()  # [한국어] initialize() 메서드 mock: 모델 가중치 로드 및 디바이스 이동 차단
        mock_instance.model = MagicMock()  # [한국어] model 속성 mock: 실제 nn.Module 없이 참조 허용
        mock_instance.tokenizer = MagicMock()  # [한국어] tokenizer 속성 mock: 실제 Tokenizer 없이 참조 허용
        mock_instance.tokenizer.eos_token_id = 2  # [한국어] EOS 토큰 ID 고정: Scheduler postprocess()가 완료 판정에 사용
        mock_instance.tokenizer.encode.return_value = [1, 2, 3, 4, 5]  # [한국어] encode() 고정 반환값: 토크나이징 없이 항상 동일 결과
        mock_instance.tokenizer.decode.return_value = "Generated text"  # [한국어] decode() 고정 반환값: 디토크나이징 없이 항상 동일 텍스트
        mock.return_value = mock_instance  # [한국어] ModelManager() 생성자 호출 시 위 mock 인스턴스 반환
        yield mock  # [한국어] mock(클래스)를 테스트에 주입; patch는 yield 이후 자동 해제


@pytest.fixture
def mock_distributed_manager() -> Generator[MagicMock, None, None]:
    """Provide a mocked DistributedManager for testing.

    Yields:
        MagicMock: Mocked DistributedManager class.
    """
    # [한국어] DistributedManager 클래스를 MagicMock으로 교체하는 픽스처.
    # DistributedManager는 NCCL/HCCL/Gloo 프로세스 그룹 초기화, GPU 간 동기화(all-reduce 등)를 담당한다.
    # 단일 GPU 또는 CPU 테스트 환경에서 분산 통신 초기화 없이 ModelRunner를 테스트하기 위해 필요.
    # fully_mocked_model_runner 픽스처의 구성 요소.
    with patch("minivllm.engine.model_runner.DistributedManager") as mock:  # [한국어] DistributedManager 클래스를 mock으로 교체 (프로세스 그룹 초기화 차단)
        mock_instance = MagicMock()  # [한국어] DistributedManager 인스턴스 mock
        mock_instance.initialize = MagicMock()  # [한국어] initialize() mock: torch.distributed.init_process_group() 호출 차단
        mock_instance.synchronize = MagicMock()  # [한국어] synchronize() mock: barrier/동기화 호출 차단
        mock.return_value = mock_instance  # [한국어] 생성자 호출 시 mock 인스턴스 반환
        yield mock  # [한국어] patch 적용 상태로 테스트에 주입; 테스트 종료 후 자동 복원


@pytest.fixture
def mock_inference_executor() -> Generator[MagicMock, None, None]:
    """Provide a mocked InferenceExecutor for testing.

    Yields:
        MagicMock: Mocked InferenceExecutor class.
    """
    # [한국어] InferenceExecutor 클래스를 MagicMock으로 교체하는 픽스처.
    # InferenceExecutor는 slot_mapping/block_tables 구성, model.forward() 호출, CUDA Graph 캡처/재실행을 담당한다.
    # 실제 GPU 커널 실행과 CUDA Graph 캡처를 차단해 CPU 환경에서도 ModelRunner 초기화를 테스트 가능.
    # fully_mocked_model_runner 픽스처의 세 번째 구성 요소.
    with patch("minivllm.engine.model_runner.InferenceExecutor") as mock:  # [한국어] InferenceExecutor 클래스를 mock으로 교체 (model.forward() 및 CUDA Graph 캡처 차단)
        mock_instance = MagicMock()  # [한국어] InferenceExecutor 인스턴스 mock
        mock_instance.initialize = MagicMock()  # [한국어] initialize() mock: KV 캐시 버퍼 할당 및 초기화 차단
        mock_instance.capture_device_graphs = MagicMock()  # [한국어] capture_device_graphs() mock: CUDA Graph 캡처(배치 크기별 사전 캡처) 차단
        mock.return_value = mock_instance  # [한국어] 생성자 호출 시 mock 인스턴스 반환
        yield mock  # [한국어] patch 적용 상태로 테스트에 주입


@pytest.fixture
def fully_mocked_model_runner(
    mock_model_manager: MagicMock,
    mock_distributed_manager: MagicMock,
    mock_inference_executor: MagicMock,
) -> Generator[None, None, None]:
    """Provide fully mocked ModelRunner dependencies.

    This fixture mocks all major components of ModelRunner to prevent
    actual model loading and initialization.

    Yields:
        None
    """
    # [한국어] ModelRunner의 세 핵심 의존성을 모두 mock하는 통합 픽스처.
    # 이 픽스처를 의존하면 mock_model_manager, mock_distributed_manager, mock_inference_executor가
    # 동시에 활성화되어 실제 GPU/모델 없이 LLMEngine 전체를 초기화할 수 있다.
    # 호출 관계:
    #   LLMEngine.__init__()
    #     → ModelRunner.__init__()
    #         → ModelManager()        ← mock_model_manager가 가로챔
    #         → DistributedManager()  ← mock_distributed_manager가 가로챔
    #         → InferenceExecutor()   ← mock_inference_executor가 가로챔
    # 반환값(None): 의존성 픽스처들이 이미 patch를 적용했으므로 별도로 제공할 객체가 없음.
    yield  # [한국어] 세 mock 픽스처가 이미 patch를 활성화했으므로, 이 픽스처는 단순히 생명주기 연장(yield)만 담당


# =============================================================================
# Pytest Configuration
# =============================================================================


def pytest_configure(config: pytest.Config) -> None:
    """Configure pytest with custom markers."""
    # [한국어] pytest 실행 시 커스텀 마커(marker)를 등록하는 훅 함수.
    # 마커가 등록되지 않으면 pytest는 알 수 없는 마커에 대해 경고를 출력한다.
    # 호출 시점: pytest 세션 시작 시 conftest.py를 로드하면서 자동 호출.
    # 등록된 마커들:
    #   - slow: 실행 시간이 긴 테스트 (예: 실제 모델 로드, 긴 시퀀스 추론)
    #     '-m "not slow"' 옵션으로 제외 가능
    #   - integration: 여러 컴포넌트를 함께 테스트하는 통합 테스트
    #   - cuda: CUDA GPU가 필요한 테스트 (CPU-only 환경에서 skip)
    #   - npu: 화웨이 NPU(torch-npu)가 필요한 테스트
    config.addinivalue_line(
        "markers", "slow: marks tests as slow (deselect with '-m \"not slow\"')"  # [한국어] 'slow' 마커 등록 — CI에서 빠른 피드백을 위해 제외 가능
    )
    config.addinivalue_line("markers", "integration: marks tests as integration tests")  # [한국어] 'integration' 마커 등록 — 단위 테스트와 구분하여 선택적 실행 가능
    config.addinivalue_line("markers", "cuda: marks tests as requiring CUDA")  # [한국어] 'cuda' 마커 등록 — torch.cuda.is_available() 확인 후 skip하는 패턴에 사용
    config.addinivalue_line("markers", "npu: marks tests as requiring NPU")  # [한국어] 'npu' 마커 등록 — 화웨이 Ascend NPU 환경에서만 실행되는 테스트
