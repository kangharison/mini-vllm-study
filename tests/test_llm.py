# [한국어] LLM 공개 API 단위 테스트 (test_llm.py)
#
# === 파일의 역할 ===
# 이 파일은 mini-vLLM의 사용자 진입점인 LLM 클래스의 초기화,
# SamplingParams 검증, Config 설정 전파를 검증하는 단위 테스트 모음이다.
# 실제 모델 로드 없이 mock(가짜 토크나이저, 가짜 ModelRunner)을 사용하여
# LLM 클래스의 공개 인터페이스와 내부 컴포넌트 초기화를 검증한다.
# LLM.generate()의 실제 추론은 slow 테스트로 분리되어 있다.
#
# === 전체 아키텍처에서의 위치 ===
# LLM은 LLMEngine을 상속하며 사용자가 직접 호출하는 최상위 클래스이다.
# 호출 체인: pytest → [이 파일] → LLM.__init__ → LLMEngine.__init__
#            → Scheduler 초기화 + ModelRunner 초기화 + Tokenizer 로드
# 실행 컨텍스트: pytest 수집기 (단일 프로세스, mock으로 GPU/모델 불필요).
# 실제 사용 흐름: LLM(config) → llm.generate(prompts, SamplingParams) →
#   LLMEngine.add_request() → LLMEngine.step() 반복 → 결과 반환.
#
# === 타 모듈과의 연결 ===
# 의존: minivllm.llm.LLM — 사용자 진입점 (LLMEngine 상속)
# 의존: minivllm.engine.llm_engine.LLMEngine — 엔진 오케스트레이터
# 의존: minivllm.config.Config — 엔진 전역 설정
# 의존: minivllm.sampling_params.SamplingParams — 샘플링 하이퍼파라미터
# 의존: conftest.py의 mock_tokenizer, fully_mocked_model_runner fixture
#       (실제 토크나이저/모델 없이 LLM 초기화를 테스트하기 위한 mock 객체)
# LLM 초기화 시 생성되는 Scheduler는 config.max_num_seqs와
# config.max_num_batched_tokens를 사용하여 스케줄링 정책을 결정한다.
#
# === 주요 함수/구조체 요약 ===
# TestLLMBasics           — LLM이 LLMEngine의 서브클래스인지, import가 정상인지 검증
# TestLLMInitialization   — mock 환경에서 LLM 초기화, 내부 컴포넌트(scheduler, model_runner,
#                           tokenizer) 존재 여부, 커스텀 파라미터 전파 검증
# TestLLMGenerate         — SamplingParams 유효성 검증 (temperature, max_tokens 경계 조건)
# TestLLMConfigPropagation— Config 파라미터(tensor_parallel_size, max_model_len)가
#                           올바르게 저장되는지 검증
"""Tests for LLM interface.

This module tests the LLM class which is the main user-facing interface
for the mini-vLLM engine.
"""

from pathlib import Path  # [한국어] 임시 모델 디렉토리 경로 타입으로 사용
from unittest.mock import MagicMock  # [한국어] 토크나이저 mock 객체 타입 힌트로 사용

import pytest  # [한국어] raises 데코레이터로 ValueError 예외 검증에 사용

from minivllm.config import Config  # [한국어] 엔진 전역 설정 데이터클래스
from minivllm.llm import LLM  # [한국어] 테스트 대상: 사용자 진입점 클래스 (LLMEngine 상속)
from minivllm.sampling_params import SamplingParams  # [한국어] 샘플링 하이퍼파라미터


class TestLLMBasics:
    """Basic tests for LLM class."""
    # [한국어] LLM 클래스의 기본 구조를 검증하는 테스트 클래스.
    # LLM은 LLMEngine을 상속하므로 issubclass() 검증을 통해
    # 상속 관계가 올바르게 유지되는지 확인한다.

    def test_llm_is_subclass_of_llmengine(self):
        """Test that LLM is a subclass of LLMEngine."""
        # [한국어] 테스트 목적: LLM 클래스가 LLMEngine의 서브클래스인지 확인.
        # 시나리오: mini-vLLM의 클래스 계층 구조 검증.
        # 도메인 배경: LLM은 사용자에게 편리한 generate() API를 제공하는 래퍼이며,
        #   실제 추론 로직(step(), add_request() 등)은 LLMEngine에 구현되어 있다.
        #   이 상속 관계가 깨지면 LLM이 엔진 기능을 상실한다.
        # 기대 결과: issubclass(LLM, LLMEngine) == True.
        from minivllm.engine.llm_engine import LLMEngine
        # [한국어] LLMEngine import: 이 테스트 함수 내에서만 필요하므로 지역 import

        assert issubclass(LLM, LLMEngine)
        # [한국어] LLM이 LLMEngine을 상속하는지 확인 — 상속 관계가 API 계약의 일부

    def test_llm_imports(self):
        """Test that LLM can be imported."""
        # [한국어] 테스트 목적: LLM 클래스가 정상적으로 import되는지 확인.
        # 시나리오: minivllm.llm 모듈에서 LLM 클래스를 import할 수 있어야 함.
        # 기대 결과: LLM is not None (import 실패 없이 클래스 객체가 존재).
        assert LLM is not None
        # [한국어] LLM 클래스가 None이 아님을 확인 — 모듈 로드 실패 감지


class TestLLMInitialization:
    """Tests for LLM initialization."""
    # [한국어] LLM 초기화 테스트 클래스.
    # mock_tokenizer와 fully_mocked_model_runner fixture를 사용하여
    # 실제 HuggingFace 모델 파일 없이 LLM 초기화를 테스트한다.
    # 초기화 후 scheduler, model_runner, tokenizer 속성이 존재하고
    # 설정 파라미터가 올바르게 전파되는지 검증한다.

    def test_llm_initialization_with_defaults(
        self,
        temp_model_dir: Path,
        mock_tokenizer: MagicMock,
        fully_mocked_model_runner: None,
    ):
        """Test LLM initialization with default parameters."""
        # [한국어] 테스트 목적: 기본 Config로 LLM을 초기화했을 때 내부 컴포넌트가 올바르게 생성되는지 확인.
        # 시나리오: mock 환경(가짜 토크나이저, 가짜 ModelRunner)에서 LLM(config) 호출.
        # 기대 결과: LLM 객체가 생성되고 scheduler, model_runner, tokenizer 속성을 가짐.
        # 도메인 배경: LLM.__init__ → LLMEngine.__init__ 호출 체인에서
        #   Scheduler(config), ModelRunner(config) 초기화가 발생한다.
        #   num_kvcache_blocks=100: 테스트용 KV 캐시 블록 수 (실제 GPU 메모리 계산 생략)
        config = Config(str(temp_model_dir), num_kvcache_blocks=100)
        # [한국어] num_kvcache_blocks=100: 메모리 프로파일링 없이 고정된 블록 수 설정
        llm = LLM(config)
        # [한국어] LLM(config): mock 환경에서 초기화 — 실제 GPU/모델 불필요

        assert llm is not None  # [한국어] LLM 객체가 생성됐는지 확인
        assert hasattr(llm, "scheduler")
        # [한국어] scheduler: Scheduler 인스턴스 — WAITING/RUNNING 큐 관리, KV 블록 할당
        assert hasattr(llm, "model_runner")
        # [한국어] model_runner: ModelRunner 인스턴스 — 추론 실행, CUDA Graph 관리
        assert hasattr(llm, "tokenizer")
        # [한국어] tokenizer: HF Tokenizer — 프롬프트 텍스트 → 토큰 ID 변환

    def test_llm_initialization_with_custom_params(
        self,
        temp_model_dir: Path,
        mock_tokenizer: MagicMock,
        fully_mocked_model_runner: None,
    ):
        """Test LLM initialization with custom parameters."""
        # [한국어] 테스트 목적: 커스텀 Config 파라미터가 LLM의 내부 컴포넌트에 올바르게 전파되는지 확인.
        # 시나리오: max_num_seqs=256, max_num_batched_tokens=8192, device_memory_utilization=0.8 설정.
        # 기대 결과: llm.scheduler.max_num_seqs==256,
        #   llm.scheduler.max_num_batched_tokens==8192.
        config = Config(
            str(temp_model_dir),
            max_num_seqs=256,
            # [한국어] 동시에 처리할 수 있는 최대 시퀀스(요청) 수: Scheduler 큐 크기 상한
            max_num_batched_tokens=8192,
            # [한국어] 한 step에서 처리할 수 있는 최대 토큰 수 (Prefill+Decode 합산)
            device_memory_utilization=0.8,
            # [한국어] 디바이스 메모리의 80%를 KV 캐시에 할당 (기본값 0.9보다 보수적)
            num_kvcache_blocks=100,
            # [한국어] 테스트용 고정 블록 수 (실제 메모리 계산 생략)
        )
        llm = LLM(config)
        # [한국어] 커스텀 Config로 LLM 초기화

        assert llm is not None  # [한국어] LLM 객체 생성 확인
        assert llm.scheduler.max_num_seqs == 256
        # [한국어] Config.max_num_seqs가 Scheduler에 올바르게 전달됐는지 확인
        assert llm.scheduler.max_num_batched_tokens == 8192
        # [한국어] Config.max_num_batched_tokens가 Scheduler에 올바르게 전달됐는지 확인


class TestLLMGenerate:
    """Tests for LLM.generate method."""
    # [한국어] LLM.generate() 메서드 관련 테스트 클래스.
    # 실제 generate() 호출(모델 추론 포함)은 slow 테스트로 분리되어 있으므로,
    # 이 클래스는 SamplingParams 입력 검증에 집중한다.

    def test_sampling_params_validation(self):
        """Test that SamplingParams validates inputs correctly."""
        # [한국어] 테스트 목적: generate()에 전달되는 SamplingParams의 입력 검증 동작 확인.
        # 시나리오 1: 유효한 파라미터 (temperature=0.7, max_tokens=100) — 정상 생성.
        # 시나리오 2: 음수 temperature (-1.0) — ValueError 발생.
        # 시나리오 3: 음수 max_tokens (-10) — ValueError 발생.
        # 기대 결과: 유효 파라미터는 저장되고, 무효 파라미터는 ValueError.
        # 도메인 배경: SamplingParams는 LLM.generate() 인수로 사용자가 직접 지정하므로,
        #   잘못된 값이 엔진 내부까지 전파되기 전에 조기 검증해야 한다.

        # Valid params
        # [한국어] 정상 범위의 파라미터 검증
        params = SamplingParams(temperature=0.7, max_tokens=100)
        assert params.temperature == 0.7   # [한국어] temperature 저장 확인
        assert params.max_tokens == 100    # [한국어] max_tokens 저장 확인

        # Invalid temperature (too low)
        # [한국어] 음수 temperature는 확률 분포를 뒤집는 의미 없는 값 → 거부
        with pytest.raises(ValueError):
            SamplingParams(temperature=-1.0)
            # [한국어] temperature=-1.0: 음수 temperature는 softmax 계산에서 분포를 반전시켜 무의미

        # Invalid max_tokens (negative)
        # [한국어] 음수 max_tokens는 생성할 토큰 수가 음수라는 의미 → 거부
        with pytest.raises(ValueError):
            SamplingParams(max_tokens=-10)
            # [한국어] max_tokens=-10: 음수 토큰 수 요청은 유효하지 않음

    def test_sampling_params_defaults(self):
        """Test SamplingParams default values."""
        # [한국어] 테스트 목적: SamplingParams()를 인수 없이 생성했을 때 기본값이 올바른지 확인.
        # 시나리오: 사용자가 아무 설정 없이 LLM.generate(prompts, SamplingParams()) 호출.
        # 기대 결과: 아래 5개 기본값이 모두 올바른 값으로 설정됨.
        params = SamplingParams()
        # [한국어] 인수 없이 SamplingParams 생성 — 모든 필드가 기본값으로 초기화

        assert params.temperature == 1.0
        # [한국어] temperature=1.0: 원래 모델 출력 분포 그대로 사용 (평탄화/날카로화 없음)
        assert params.top_p == 1.0
        # [한국어] top_p=1.0: Nucleus Sampling 비활성화 (전체 분포 사용)
        assert params.top_k == -1
        # [한국어] top_k=-1: Top-K 샘플링 비활성화 (모든 후보 토큰 고려)
        assert params.max_tokens == 64
        # [한국어] max_tokens=64: 기본 생성 길이 (짧은 응답에 적합한 기본값)
        assert params.ignore_eos is False
        # [한국어] ignore_eos=False: EOS 토큰에서 생성 중단 (기본 동작)


class TestLLMConfigPropagation:
    """Tests for config parameter propagation."""
    # [한국어] Config 파라미터가 LLM 내부에 올바르게 저장되는지 검증하는 테스트 클래스.
    # LLM 초기화 시 Config 객체가 그대로 저장되므로,
    # Config의 각 파라미터 설정이 유지되는지 확인한다.

    def test_tensor_parallel_size_propagation(self, temp_model_dir: Path):
        """Test that tensor_parallel_size is passed to config."""
        # [한국어] 테스트 목적: tensor_parallel_size=4가 Config에 올바르게 저장되는지 확인.
        # 시나리오: TP=4 설정 (4개 GPU에 모델 분산) — Config 레벨 검증.
        # 기대 결과: config.tensor_parallel_size == 4.
        # 도메인 배경: tensor_parallel_size는 ModelRunner가 DistributedManager를 초기화할 때
        #   worker 프로세스 수를 결정하는 데 사용된다.
        config = Config(str(temp_model_dir), tensor_parallel_size=4)
        # [한국어] tensor_parallel_size=4: 4개 GPU worker 프로세스로 모델 분산
        assert config.tensor_parallel_size == 4
        # [한국어] Config에 tensor_parallel_size=4가 저장됐는지 확인

    def test_max_model_len_propagation(self, temp_model_dir: Path):
        """Test that max_model_len is passed to config."""
        # [한국어] 테스트 목적: max_model_len=8192가 Config에 올바르게 저장되는지 확인.
        # 시나리오: 긴 컨텍스트 설정 (8K 토큰 = 기본 4K의 2배).
        # 기대 결과: config.max_model_len == 8192.
        # 도메인 배경: max_model_len은 단일 시퀀스의 최대 길이 (프롬프트+생성 합산).
        #   KV 캐시 블록 수는 이 값에 비례하여 커진다.
        config = Config(str(temp_model_dir), max_model_len=8192)
        # [한국어] max_model_len=8192: 8192 토큰까지 처리 가능 (기본값 4096의 2배)
        assert config.max_model_len == 8192
        # [한국어] Config에 max_model_len=8192가 저장됐는지 확인


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
    # [한국어] 이 파일을 직접 실행할 때 verbose 모드로 pytest 실행 (IDE 디버깅 시 편의)
