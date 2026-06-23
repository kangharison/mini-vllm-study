"""
# [한국어 설명] LLMEngine 단위/시나리오 테스트 모듈 (test_llm_engine.py)

=== 파일의 역할 ===
이 파일은 mini-vLLM의 핵심 오케스트레이터인 LLMEngine 클래스에 대한 포괄적인 테스트를 정의한다.
LLMEngine은 사용자의 텍스트/토큰 요청을 받아, Scheduler(2단계 스케줄링 + BlockManager)와
ModelRunner(InferenceExecutor + DistributedManager)를 조율해 텍스트를 생성하는 중앙 컨트롤러다.
각 테스트 클래스는 초기화, 시퀀스 관리, 추론 스텝 실행, 텍스트 생성, 리소스 정리,
오류 처리 등 LLMEngine의 주요 책임을 독립적으로 검증한다.

=== 전체 아키텍처에서의 위치 ===
LLMEngine은 추론 실행 흐름의 중간 계층을 담당한다:
  LLM.generate() [llm.py]
    → LLMEngine.add_request()   ← 이 테스트: 문자열/토큰 ID 입력 → Sequence 생성 → 대기 큐
    → LLMEngine.is_finished()  ← 이 테스트: 스케줄러가 빈지 확인
    → LLMEngine.step()         ← 이 테스트: schedule() → call("run") → postprocess() 1 사이클
    → LLMEngine.generate()     ← 이 테스트: is_finished() 루프 + step() 반복 + 결과 디토크나이징
    → LLMEngine.exit()         ← 이 테스트: call("exit") + 워커 프로세스 join
이 테스트는 conftest.py의 fully_mocked_model_runner를 통해 실제 GPU/모델 없이 동작한다.

=== 타 모듈과의 연결 ===
테스트 대상: minivllm.engine.llm_engine.LLMEngine
공유 픽스처 (conftest.py에서 주입):
  - temp_model_dir: 임시 모델 디렉토리(config.json 포함)
  - mock_tokenizer: AutoTokenizer.from_pretrained mock
  - fully_mocked_model_runner: ModelManager + DistributedManager + InferenceExecutor 전부 mock
  - mock_model_runner: ModelRunner 클래스 자체 mock (일부 테스트용)
patch 대상 (테스트 내 직접 사용):
  - engine.model_runner.call: 추론 실행 가로채기
  - engine.is_finished: 루프 탈출 제어
  - engine.step: generate() 내부 루프 제어
의존 도메인 클래스: Config, SamplingParams, Sequence

=== 주요 함수/구조체 요약 ===
TestLLMEngineInitialization:
  test_engine_initialization_with_valid_config(): scheduler/model_runner/tokenizer 속성 확인
  test_engine_config_parameters_propagation()  : Config → Scheduler 파라미터 전파 검증
  test_engine_with_tensor_parallelism()        : TP=4 초기화 시 ps/events 속성 존재 확인
TestLLMEngineSequenceManagement:
  test_add_request_with_string_prompt(): 문자열 프롬프트 → 토크나이징 → scheduler.waiting 추가
  test_add_request_with_token_ids()   : 토큰 ID 직접 입력 → scheduler.waiting 추가
  test_finished_status_check()        : 빈 엔진의 is_finished() == True 확인
TestLLMEngineInferenceStep:
  test_step_with_no_sequences()      : 빈 스케줄러에서 step() → RuntimeError 검증
  test_step_with_mocked_execution()  : step() 호출 흐름 및 반환 타입 검증
TestLLMEngineTextGeneration:
  test_generate_with_string_prompts()     : generate() 전체 흐름 검증 (루프 mock)
  test_generate_with_custom_sampling_params(): SamplingParams 전달 및 반환 타입 검증
  test_generate_with_mismatched_params()  : 프롬프트/파라미터 수 불일치 → ValueError 검증
TestLLMEngineCleanup:
  test_engine_exit_cleanup()                : exit() → call("exit") 호출 검증
  test_engine_cleanup_with_multiple_workers(): TP=4 종료 시 워커 프로세스 join 검증
TestLLMEngineErrorHandling:
  test_invalid_model_path()        : 존재하지 않는 경로 → ValueError 검증
  test_sampling_params_validation(): 잘못된 temperature/max_tokens → ValueError 검증
  test_config_validation_errors()  : 잘못된 device_memory_utilization/tensor_parallel_size 검증
"""

"""Unit tests for LLM Engine module.

This module contains comprehensive tests for the LLMEngine class,
including initialization, request management, inference steps,
and sequence scheduling.

Tests cover:
    - Engine initialization with various configurations
    - Adding requests and managing sequences
    - Inference step execution
    - Completion tracking
    - Memory management
    - Error handling and edge cases
"""

from pathlib import Path  # [한국어] 파일 시스템 경로 추상화: 임시 모델 디렉토리 픽스처(temp_model_dir)의 타입 힌트에 사용
from unittest.mock import MagicMock, Mock, patch  # [한국어] MagicMock/Mock: 의존성 mock; patch: patch.object()로 메서드 단위 mock에 사용

import pytest  # [한국어] pytest: 테스트 프레임워크, pytest.raises()로 예외 검증

from minivllm.config import Config  # [한국어] 전역 추론 설정: 모델 경로, max_num_seqs, device_memory_utilization, tensor_parallel_size 등
from minivllm.engine.llm_engine import LLMEngine  # [한국어] 테스트 대상: Scheduler + ModelRunner 조율 중앙 컨트롤러
from minivllm.engine.sequence import Sequence  # [한국어] 추론 상태 단위 (Mock(spec=Sequence) 형태로도 사용)
from minivllm.sampling_params import SamplingParams  # [한국어] 사용자 샘플링 파라미터 (temperature, max_tokens, top_p 등)

# Pytest fixtures used from conftest.py:
# - temp_model_dir
# - mock_tokenizer
# - mock_model_manager
# - mock_distributed_manager
# - mock_inference_executor
# - fully_mocked_model_runner


class TestLLMEngineInitialization:
    """Test cases for LLM engine initialization."""
    # [한국어] LLMEngine 초기화 시나리오를 검증하는 테스트 클래스.
    # LLMEngine.__init__()는 Config를 받아 다음을 수행한다:
    #   1) AutoTokenizer.from_pretrained() → self.tokenizer
    #   2) Scheduler(config) → self.scheduler
    #   3) ModelRunner(config, rank=0, event=...) → self.model_runner
    #   4) TP>1이면 spawn으로 Rank 1..N-1 워커 프로세스 생성 → self.ps, self.events
    # fully_mocked_model_runner 픽스처가 모든 ModelRunner 의존성을 mock하므로
    # 실제 GPU 없이 초기화 완료 가능.

    def test_engine_initialization_with_valid_config(
        self,
        temp_model_dir: Path,  # [한국어] conftest.py: 임시 모델 디렉토리 픽스처 (config.json 포함)
        mock_tokenizer: MagicMock,  # [한국어] conftest.py: AutoTokenizer.from_pretrained mock
        fully_mocked_model_runner: None,  # [한국어] conftest.py: ModelManager+DistributedManager+InferenceExecutor 전부 mock
    ) -> None:
        """Test engine initialization with valid configuration."""
        # [한국어]
        # 유효한 Config로 LLMEngine을 초기화했을 때 필수 속성이 모두 설정되는지 검증.
        # 검증 항목:
        #   - engine is not None: 초기화 자체가 성공했는지
        #   - hasattr(engine, "scheduler"): Scheduler가 생성됐는지
        #   - hasattr(engine, "model_runner"): ModelRunner가 생성됐는지
        #   - hasattr(engine, "tokenizer"): 토크나이저가 설정됐는지
        config = Config(str(temp_model_dir), num_kvcache_blocks=100)  # [한국어] 임시 모델 경로 + 100 KV 블록으로 Config 생성
        engine = LLMEngine(config)  # [한국어] LLMEngine 초기화: 내부에서 Tokenizer/Scheduler/ModelRunner 생성
        assert engine is not None  # [한국어] 초기화 성공 (예외 없이 인스턴스 생성됨)
        assert hasattr(engine, "scheduler")  # [한국어] Scheduler 인스턴스 속성 존재 확인
        assert hasattr(engine, "model_runner")  # [한국어] ModelRunner 인스턴스 속성 존재 확인
        assert hasattr(engine, "tokenizer")  # [한국어] 토크나이저 속성 존재 확인 (decode에 사용)

    def test_engine_config_parameters_propagation(
        self,
        temp_model_dir: Path,  # [한국어] 임시 모델 디렉토리 픽스처
        mock_tokenizer: MagicMock,  # [한국어] 토크나이저 mock
        fully_mocked_model_runner: None,  # [한국어] ModelRunner 의존성 전부 mock
    ) -> None:
        """Test that configuration parameters are properly propagated to engine."""
        # [한국어]
        # Config의 파라미터가 Scheduler에 올바르게 전파되는지 검증하는 테스트.
        # LLMEngine은 Scheduler(config)를 생성 시 Config 인스턴스 전체를 넘기고,
        # Scheduler는 config.max_num_seqs, config.max_num_batched_tokens를 내부 속성으로 저장한다.
        # 검증 항목: engine.scheduler.max_num_seqs == 256,
        #           engine.scheduler.max_num_batched_tokens == 8192
        config = Config(
            str(temp_model_dir),  # [한국어] 임시 모델 경로
            max_num_seqs=256,  # [한국어] 배치 내 최대 시퀀스 수 256 (Config → Scheduler 전파 대상)
            max_num_batched_tokens=8192,  # [한국어] 배치 내 최대 토큰 수 8192 (Prefill 단계 토큰 상한)
            device_memory_utilization=0.8,  # [한국어] GPU 메모리 사용률 80% (이 테스트에서는 KV 캐시 크기에 영향 없음)
            num_kvcache_blocks=100,  # [한국어] KV 캐시 블록 수 100
        )
        engine = LLMEngine(config)  # [한국어] LLMEngine 초기화 (Config 파라미터가 Scheduler로 전파되어야 함)
        assert engine.scheduler.max_num_seqs == 256  # [한국어] Config.max_num_seqs=256이 Scheduler.max_num_seqs에 올바르게 설정됐는지 확인
        assert engine.scheduler.max_num_batched_tokens == 8192  # [한국어] Config.max_num_batched_tokens=8192가 Scheduler에 올바르게 설정됐는지 확인

    def test_engine_with_tensor_parallelism(
        self,
        temp_model_dir: Path,  # [한국어] 임시 모델 디렉토리 픽스처
        mock_tokenizer: MagicMock,  # [한국어] 토크나이저 mock
        fully_mocked_model_runner: None,  # [한국어] ModelRunner 의존성 전부 mock
    ) -> None:
        """Test engine initialization with tensor parallelism."""
        # [한국어]
        # TP=4 설정으로 LLMEngine을 초기화했을 때 워커 프로세스 관련 속성이 생성되는지 검증.
        # TP>1이면 LLMEngine은 spawn으로 Rank 1..N-1 워커 프로세스를 생성하고
        # self.ps (프로세스 목록), self.events (이벤트 목록)를 초기화한다.
        # fully_mocked_model_runner 덕분에 실제 프로세스 spawn 없이 테스트 가능.
        config = Config(
            str(temp_model_dir), tensor_parallel_size=4, num_kvcache_blocks=100  # [한국어] TP=4: 4개 GPU에 텐서 병렬 분산 (Rank 0 + 워커 3개)
        )
        engine = LLMEngine(config)  # [한국어] LLMEngine 초기화 (TP=4이므로 ps, events 속성 생성)
        # Check that worker processes attributes exist
        assert hasattr(engine, "ps")  # [한국어] ps(프로세스 목록) 속성 존재 확인 (TP>1 시 워커 프로세스 관리)
        assert hasattr(engine, "events")  # [한국어] events(동기화 이벤트 목록) 속성 존재 확인 (Rank 0↔워커 신호 전달)


class TestLLMEngineSequenceManagement:
    """Test cases for sequence management in LLM engine."""
    # [한국어] LLMEngine의 시퀀스(요청) 관리 기능을 검증하는 테스트 클래스.
    # add_request(): 프롬프트(문자열 또는 토큰 ID 목록)를 받아
    #   1) 문자열이면 tokenizer.encode()로 토크나이징
    #   2) Sequence(token_ids, sampling_params) 생성
    #   3) Scheduler.add(seq) → scheduler.waiting 큐에 추가
    # is_finished(): scheduler.waiting + scheduler.running이 모두 비어있으면 True

    def test_add_request_with_string_prompt(
        self,
        temp_model_dir: Path,  # [한국어] 임시 모델 디렉토리
        mock_tokenizer: MagicMock,  # [한국어] 토크나이저 mock: encode() = [1,2,3,4,5]
        fully_mocked_model_runner: None,  # [한국어] ModelRunner 의존성 mock
    ) -> None:
        """Test adding a request with a string prompt."""
        # [한국어]
        # 문자열 프롬프트("Hello, world!")를 add_request()로 추가했을 때
        # scheduler.waiting 큐에 시퀀스가 추가되는지 검증하는 테스트.
        # mock_tokenizer.encode.return_value = [1,2,3,4,5]: 토크나이징 결과 고정.
        # → Sequence(token_ids=[1,2,3,4,5], ...)가 생성되어 waiting 큐에 들어가야 한다.
        mock_tokenizer.encode.return_value = [1, 2, 3, 4, 5]  # [한국어] encode("Hello, world!") 결과를 [1,2,3,4,5]로 고정 (실제 토크나이저 불필요)

        config = Config(str(temp_model_dir), num_kvcache_blocks=100)  # [한국어] 100 블록 Config
        engine = LLMEngine(config)  # [한국어] LLMEngine 초기화
        engine.add_request("Hello, world!", SamplingParams())  # [한국어] 문자열 프롬프트 + 기본 SamplingParams로 요청 추가

        # Verify sequence was added to scheduler
        assert len(engine.scheduler.waiting) > 0  # [한국어] scheduler.waiting 큐에 최소 1개 시퀀스가 있는지 확인

    def test_add_request_with_token_ids(
        self,
        temp_model_dir: Path,  # [한국어] 임시 모델 디렉토리
        mock_tokenizer: MagicMock,  # [한국어] 토크나이저 mock (이 테스트에서는 encode 미호출)
        fully_mocked_model_runner: None,  # [한국어] ModelRunner 의존성 mock
    ) -> None:
        """Test adding a request with pre-tokenized input."""
        # [한국어]
        # 이미 토크나이징된 토큰 ID 목록([1,2,3,4,5])을 add_request()로 직접 추가하는 테스트.
        # 이 경우 tokenizer.encode()는 호출되지 않고 바로 Sequence를 생성한다.
        # 미리 토크나이징된 입력을 지원하는지 확인하는 시나리오.
        config = Config(str(temp_model_dir), num_kvcache_blocks=100)  # [한국어] 100 블록 Config
        engine = LLMEngine(config)  # [한국어] LLMEngine 초기화
        engine.add_request([1, 2, 3, 4, 5], SamplingParams())  # [한국어] 토큰 ID 목록 직접 전달 → tokenizer.encode() 없이 Sequence 생성

        # Verify sequence was added to scheduler
        assert len(engine.scheduler.waiting) > 0  # [한국어] waiting 큐에 시퀀스가 추가됐는지 확인

    def test_finished_status_check(
        self,
        temp_model_dir: Path,  # [한국어] 임시 모델 디렉토리
        mock_tokenizer: MagicMock,  # [한국어] 토크나이저 mock
        fully_mocked_model_runner: None,  # [한국어] ModelRunner 의존성 mock
    ) -> None:
        """Test checking if engine has finished all sequences."""
        # [한국어]
        # 아무 요청도 추가하지 않은 빈 엔진의 is_finished() == True인지 확인하는 테스트.
        # is_finished()는 scheduler.waiting과 scheduler.running이 모두 비어 있을 때 True를 반환한다.
        # 초기 상태에서 두 큐 모두 비어 있으므로 is_finished() == True여야 한다.
        config = Config(str(temp_model_dir), num_kvcache_blocks=100)  # [한국어] Config 생성
        engine = LLMEngine(config)  # [한국어] LLMEngine 초기화 (waiting, running 큐 모두 비어있음)
        # Initially, no sequences so should be finished
        assert engine.is_finished()  # [한국어] 빈 스케줄러에서 is_finished() == True 확인


class TestLLMEngineInferenceStep:
    """Test cases for inference step execution."""
    # [한국어] LLMEngine.step() 메서드를 검증하는 테스트 클래스.
    # step() 1 사이클:
    #   1) scheduler.schedule() → (seqs, is_prefill)
    #   2) model_runner.call("run", seqs, is_prefill) → 토큰 ID 목록
    #   3) scheduler.postprocess(seqs, token_ids) → 토큰 추가 + 완료 판정
    #   4) 완료된 시퀀스 목록과 처리된 토큰 수 반환
    # 빈 스케줄러에서 step() 호출 시 RuntimeError가 발생해야 한다.

    def test_step_with_no_sequences(
        self,
        temp_model_dir: Path,  # [한국어] 임시 모델 디렉토리
        mock_tokenizer: MagicMock,  # [한국어] 토크나이저 mock
        fully_mocked_model_runner: None,  # [한국어] ModelRunner 의존성 mock
    ) -> None:
        """Test that step() raises RuntimeError when no sequences are scheduled."""
        # [한국어]
        # 시퀀스 없는 상태에서 step()을 호출하면 RuntimeError가 발생하는지 검증.
        # Scheduler.schedule()은 waiting과 running이 모두 비어 있으면
        # "No sequences scheduled" 메시지와 함께 RuntimeError를 발생시킨다.
        # LLMEngine.step()은 이 예외를 그대로 전파해야 한다.
        config = Config(str(temp_model_dir), num_kvcache_blocks=100)  # [한국어] Config 생성
        engine = LLMEngine(config)  # [한국어] LLMEngine 초기화 (시퀀스 없음)
        # Without any sequences, step should raise RuntimeError
        with pytest.raises(RuntimeError, match="No sequences scheduled"):  # [한국어] "No sequences scheduled" 메시지를 포함한 RuntimeError 발생 기대
            engine.step()  # [한국어] 빈 스케줄러에서 step() 호출 → RuntimeError 유발

    def test_step_with_mocked_execution(
        self,
        temp_model_dir: Path,  # [한국어] 임시 모델 디렉토리
        mock_tokenizer: MagicMock,  # [한국어] 토크나이저 mock
        fully_mocked_model_runner: None,  # [한국어] ModelRunner 의존성 mock
    ) -> None:
        """Test step execution with mocked model runner."""
        # [한국어]
        # 시퀀스를 추가하고 step()을 호출했을 때 반환값 타입을 검증하는 테스트.
        # model_runner.call을 patch.object로 mock하여 [4]를 반환하게 설정.
        # step()의 반환값: (output, num_tokens) 형태여야 하며
        #   - output: list (완료된 시퀀스 정보 목록)
        #   - num_tokens: int 또는 float (처리된 토큰 수)
        config = Config(str(temp_model_dir), num_kvcache_blocks=100)  # [한국어] Config 생성
        engine = LLMEngine(config)  # [한국어] LLMEngine 초기화

        # Add a request first
        engine.add_request([1, 2, 3], SamplingParams(max_tokens=10))  # [한국어] 3개 토큰 시퀀스 추가 (max_tokens=10으로 생성 토큰 수 제한)

        # Mock the model runner's call method to return tokens
        with patch.object(engine.model_runner, "call", return_value=[4]):  # [한국어] model_runner.call() mock: 실제 forward() 없이 [4] (토큰 ID 목록) 반환
            output, num_tokens = engine.step()  # [한국어] step() 호출: schedule → mock call → postprocess 1 사이클
            assert isinstance(output, list)  # [한국어] output이 리스트 타입인지 확인 (완료 시퀀스 정보 목록)
            assert isinstance(num_tokens, int | float)  # [한국어] num_tokens가 숫자 타입인지 확인 (처리된 토큰 수)


class TestLLMEngineTextGeneration:
    """Test cases for text generation functionality."""
    # [한국어] LLMEngine.generate() 메서드의 전체 생성 흐름을 검증하는 테스트 클래스.
    # generate()는 여러 프롬프트를 받아 is_finished() 루프로 step()을 반복하고
    # 모든 시퀀스가 완료되면 디토크나이징 결과를 반환한다.
    # 테스트에서는 is_finished와 step을 mock하여 루프를 제어하고 반환 형식을 검증한다.

    def test_generate_with_string_prompts(
        self,
        temp_model_dir: Path,  # [한국어] 임시 모델 디렉토리
        mock_tokenizer: MagicMock,  # [한국어] 토크나이저 mock (encode=[1,2,3], decode="Generated text")
        fully_mocked_model_runner: None,  # [한국어] ModelRunner 의존성 mock
    ) -> None:
        """Test generate() method with string prompts."""
        # [한국어]
        # 문자열 프롬프트로 generate()를 호출했을 때 결과 형식을 검증하는 테스트.
        # is_finished를 side_effect=[False, True]로 mock → 루프 1회 실행 후 종료.
        # step을 mock → ([(0, [1,2,3])], 3) 반환.
        # 결과 results는 리스트이며, 각 항목에 "text"와 "token_ids" 키가 있어야 한다.
        # generate() 내부 흐름:
        #   add_request("Hello, world!") → tokenizer.encode() → Sequence 생성
        #   while not is_finished(): step() 반복 → 결과 수집
        #   결과 디토크나이징 → [{"text": ..., "token_ids": ...}] 반환
        mock_tokenizer.encode.return_value = [1, 2, 3]  # [한국어] "Hello, world!" → [1,2,3] 토크나이징 결과 고정
        mock_tokenizer.decode.return_value = "Generated text"  # [한국어] [1,2,3] → "Generated text" 디토크나이징 결과 고정

        config = Config(str(temp_model_dir), num_kvcache_blocks=100)  # [한국어] Config 생성
        engine = LLMEngine(config)  # [한국어] LLMEngine 초기화

        # Mock the generation loop
        with (
            patch.object(engine, "is_finished", side_effect=[False, True]),  # [한국어] is_finished() 첫 호출 → False(루프 진입), 두 번째 → True(루프 탈출)
            patch.object(engine, "step") as mock_step,  # [한국어] step() mock: 실제 schedule/forward/postprocess 없이 결과 직접 반환
        ):
            seq = Mock(spec=Sequence)  # [한국어] Sequence 인터페이스를 흉내 내는 Mock 객체 (spec=Sequence로 속성/메서드 목록 제한)
            seq.seq_id = 0  # [한국어] 시퀀스 ID = 0 (결과 수집 시 식별자)
            seq.is_finished = True  # [한국어] 완료 상태로 설정 (postprocess에서 완료 판정 완료된 상태 모의)
            seq.completion_token_ids = [1, 2, 3]  # [한국어] 생성 완료 토큰 ID (디토크나이징 대상)
            mock_step.return_value = ([(0, [1, 2, 3])], 3)  # [한국어] step() 반환값: (완료 시퀀스 목록, 처리 토큰 수) — (seq_id=0, token_ids=[1,2,3])

            results = engine.generate(["Hello, world!"], use_tqdm=False)  # [한국어] 문자열 1개로 generate() 호출 (tqdm 진행 표시 비활성화)

            assert isinstance(results, list)  # [한국어] 반환값이 리스트인지 확인
            if results:  # [한국어] 결과가 있는 경우에만 내용 확인 (mock 설정에 따라 빈 리스트일 수 있음)
                assert "text" in results[0]  # [한국어] 결과 딕셔너리에 "text" 키(디토크나이징된 텍스트) 포함 확인
                assert "token_ids" in results[0]  # [한국어] 결과 딕셔너리에 "token_ids" 키(생성 토큰 ID 목록) 포함 확인

    def test_generate_with_custom_sampling_params(
        self,
        temp_model_dir: Path,  # [한국어] 임시 모델 디렉토리
        mock_tokenizer: MagicMock,  # [한국어] 토크나이저 mock
        fully_mocked_model_runner: None,  # [한국어] ModelRunner 의존성 mock
    ) -> None:
        """Test generate() with custom sampling parameters."""
        # [한국어]
        # 커스텀 SamplingParams(temperature=0.7, max_tokens=100)로 generate()를 호출하는 테스트.
        # SamplingParams가 올바르게 전달되는지(각 Sequence에 주입되는지) 검증한다.
        # 이 테스트는 반환 타입(리스트)만 확인하며, SamplingParams 내용은
        # Sampler가 실제로 사용할 때(InferenceExecutor → Sampler) 검증한다.
        mock_tokenizer.encode.return_value = [1, 2, 3]  # [한국어] 토크나이징 결과 고정
        mock_tokenizer.decode.return_value = "Generated text"  # [한국어] 디토크나이징 결과 고정

        config = Config(str(temp_model_dir), num_kvcache_blocks=100)  # [한국어] Config 생성
        engine = LLMEngine(config)  # [한국어] LLMEngine 초기화

        # Create custom sampling parameters
        params = SamplingParams(temperature=0.7, max_tokens=100)  # [한국어] temperature=0.7 (중간 다양성), max_tokens=100 (생성 토큰 상한)

        with (
            patch.object(engine, "is_finished", side_effect=[False, True]),  # [한국어] 루프 1회 실행 제어
            patch.object(engine, "step") as mock_step,  # [한국어] step() mock
        ):
            mock_step.return_value = ([(0, [1, 2, 3])], 3)  # [한국어] step() 반환값 고정

            results = engine.generate(
                ["Hello, world!"], sampling_params=params, use_tqdm=False  # [한국어] 커스텀 params 전달 + tqdm 비활성화
            )

            assert isinstance(results, list)  # [한국어] 반환값 타입 확인

    def test_generate_with_mismatched_params(
        self,
        temp_model_dir: Path,  # [한국어] 임시 모델 디렉토리
        mock_tokenizer: MagicMock,  # [한국어] 토크나이저 mock
        fully_mocked_model_runner: None,  # [한국어] ModelRunner 의존성 mock
    ) -> None:
        """Test generate() raises error for mismatched sampling parameters."""
        # [한국어]
        # 프롬프트 2개에 SamplingParams 1개만 전달했을 때 ValueError가 발생하는지 검증.
        # generate()는 sampling_params가 리스트이면 prompts 길이와 일치하는지 확인한다.
        # 불일치 시 "Length of sampling_params" 메시지와 함께 ValueError 발생.
        # 이 검증이 없으면 일부 프롬프트에 SamplingParams가 누락되어
        # 예기치 않은 동작이 발생할 수 있다.
        config = Config(str(temp_model_dir), num_kvcache_blocks=100)  # [한국어] Config 생성
        engine = LLMEngine(config)  # [한국어] LLMEngine 초기화

        # Mismatched number of prompts and sampling params
        with pytest.raises(ValueError, match="Length of sampling_params"):  # [한국어] "Length of sampling_params" 메시지를 포함한 ValueError 발생 기대
            engine.generate(
                ["Prompt 1", "Prompt 2"],  # [한국어] 프롬프트 2개
                sampling_params=[SamplingParams()],  # Only 1, should be 2  # [한국어] SamplingParams 1개만 전달 (2개여야 함) → 불일치 → ValueError
                use_tqdm=False,  # [한국어] tqdm 비활성화
            )


class TestLLMEngineCleanup:
    """Test cases for engine cleanup and resource management."""
    # [한국어] LLMEngine 리소스 정리 로직을 검증하는 테스트 클래스.
    # exit()는 다음을 수행한다:
    #   1) model_runner.call("exit") → ModelRunner에 종료 신호 전달
    #   2) TP>1이면: 각 워커 프로세스(self.ps)에 대해 p.join() 호출 → 정상 종료 대기
    # 이 테스트는 exit() 호출 시 위 단계가 올바르게 수행되는지 확인한다.

    def test_engine_exit_cleanup(
        self,
        temp_model_dir: Path,  # [한국어] 임시 모델 디렉토리
        mock_tokenizer: MagicMock,  # [한국어] 토크나이저 mock
        fully_mocked_model_runner: None,  # [한국어] ModelRunner 의존성 mock
    ) -> None:
        """Test that engine properly cleans up resources on exit."""
        # [한국어]
        # exit() 호출 시 model_runner.call("exit")가 1번 호출되는지 검증하는 테스트.
        # patch.object(engine.model_runner, "call")로 call 메서드를 mock으로 교체하고
        # engine.exit() 후 mock_call.assert_called_once_with("exit")로 확인.
        # 이 테스트는 LLMEngine이 ModelRunner에 종료 신호를 올바르게 전달하는지 검증한다.
        config = Config(str(temp_model_dir), num_kvcache_blocks=100)  # [한국어] Config 생성
        engine = LLMEngine(config)  # [한국어] LLMEngine 초기화

        # Mock the model runner's call method before exit
        with patch.object(engine.model_runner, "call") as mock_call:  # [한국어] model_runner.call을 mock으로 교체: 실제 프로세스 종료 없이 호출 추적
            # Call exit and verify cleanup was attempted
            engine.exit()  # [한국어] LLMEngine.exit() 호출: model_runner.call("exit") + 워커 join

            # Verify model runner was called to exit
            mock_call.assert_called_once_with("exit")  # [한국어] call("exit")가 정확히 1번 호출됐는지 확인

    def test_engine_cleanup_with_multiple_workers(
        self,
        temp_model_dir: Path,  # [한국어] 임시 모델 디렉토리
        mock_tokenizer: MagicMock,  # [한국어] 토크나이저 mock
        fully_mocked_model_runner: None,  # [한국어] ModelRunner 의존성 mock
    ) -> None:
        """Test cleanup with multiple worker processes."""
        # [한국어]
        # TP=4 환경에서 exit() 호출 시 모든 워커 프로세스에 p.join()이 호출되는지 검증.
        # engine.ps: 워커 프로세스 목록 (Rank 1,2,3 총 3개).
        # 각 프로세스의 is_alive()를 False(이미 종료됨)로, join()을 MagicMock으로 설정.
        # exit() 후 모든 p.join()이 호출됐는지 assert_called()로 확인.
        config = Config(
            str(temp_model_dir), tensor_parallel_size=4, num_kvcache_blocks=100  # [한국어] TP=4: 워커 3개(Rank 1,2,3)를 가지는 구성
        )
        engine = LLMEngine(config)  # [한국어] LLMEngine 초기화 (mock 덕분에 실제 프로세스 없음)

        # Mock worker processes
        for p in engine.ps:  # [한국어] engine.ps: TP>1 시 생성되는 워커 프로세스 목록을 순회
            p.is_alive = MagicMock(return_value=False)  # [한국어] is_alive() → False: 워커가 이미 종료된 상태 시뮬레이션
            p.join = MagicMock()  # [한국어] p.join() mock: 실제 프로세스 join 없이 호출 추적 가능

        engine.model_runner.call = MagicMock()  # [한국어] model_runner.call mock: exit 신호 전달 호출 추적

        # Call exit
        engine.exit()  # [한국어] LLMEngine.exit() 호출: call("exit") + 각 워커 p.join()

        # Verify cleanup was attempted for all workers
        for p in engine.ps:  # [한국어] 모든 워커 프로세스에 대해 join 호출 여부 확인
            p.join.assert_called()  # [한국어] p.join()이 최소 1번 호출됐는지 확인 (정상 종료 대기 검증)


class TestLLMEngineErrorHandling:
    """Test cases for error handling in LLM engine."""
    # [한국어] LLMEngine 및 관련 클래스의 입력 유효성 검사를 검증하는 테스트 클래스.
    # Config, SamplingParams, LLMEngine 각각의 생성자/메서드가
    # 잘못된 입력에 대해 적절한 예외(ValueError)를 발생시키는지 확인한다.

    def test_invalid_model_path(self) -> None:
        """Test that invalid model path raises appropriate error."""
        # [한국어]
        # 존재하지 않는 모델 경로("/nonexistent/path/to/model")로 Config 생성 시
        # "not a valid directory" 메시지를 포함한 ValueError가 발생하는지 검증.
        # Config.__init__()의 경로 유효성 검사 로직을 검증한다.
        # 이 검사 덕분에 잘못된 경로로 LLMEngine을 생성하면 모델 로드 단계까지
        # 가지 않고 초기화 단계에서 즉시 실패한다.
        with pytest.raises(ValueError, match="not a valid directory"):  # [한국어] "not a valid directory" 메시지 포함 ValueError 기대
            Config(model="/nonexistent/path/to/model")  # [한국어] 존재하지 않는 경로: Config 유효성 검사 실패 유발

    def test_sampling_params_validation(self) -> None:
        """Test that invalid sampling parameters are caught."""
        # [한국어]
        # 잘못된 SamplingParams 생성 시 ValueError가 발생하는지 검증하는 테스트.
        # 두 가지 무효 값을 각각 테스트:
        #   1) temperature=-1.0 (음수 온도): 소프트맥스에서 의미 없음 → ValueError
        #   2) max_tokens=0 (0개 토큰 생성): 생성 자체가 불가 → ValueError
        # SamplingParams.__init__()의 입력 유효성 검사 로직을 검증한다.
        with pytest.raises(ValueError, match="temperature"):  # [한국어] "temperature" 관련 ValueError 기대 (음수 temperature)
            SamplingParams(temperature=-1.0)  # Negative  # [한국어] 음수 temperature: 소프트맥스 분포가 역전되어 의미 없음

        with pytest.raises(ValueError, match="max_tokens"):  # [한국어] "max_tokens" 관련 ValueError 기대 (0개 토큰)
            SamplingParams(max_tokens=0)  # Must be positive  # [한국어] max_tokens=0: 생성 토큰 0개는 의미 없음 (양수여야 함)

    def test_config_validation_errors(self, temp_model_dir: Path) -> None:
        """Test configuration validation catches errors."""
        # [한국어]
        # Config 생성 시 잘못된 파라미터에 대해 ValueError가 발생하는지 검증하는 테스트.
        # 두 가지 무효 값을 각각 테스트:
        #   1) device_memory_utilization=2.0 (GPU 메모리 사용률 200%): 1.0 초과 불가 → ValueError
        #   2) tensor_parallel_size=16 (16-way TP): Config 지원 범위 초과 → ValueError
        # Config.__init__()의 파라미터 범위 유효성 검사를 검증한다.
        # Test invalid device memory utilization
        with pytest.raises(ValueError, match="device_memory_utilization"):  # [한국어] "device_memory_utilization" 관련 ValueError 기대
            Config(str(temp_model_dir), device_memory_utilization=2.0)  # [한국어] device_memory_utilization=2.0: GPU 메모리의 200% 사용은 불가 (0.1~1.0 범위 검사)

        # Test invalid tensor parallel size
        with pytest.raises(ValueError, match="tensor_parallel_size"):  # [한국어] "tensor_parallel_size" 관련 ValueError 기대
            Config(str(temp_model_dir), tensor_parallel_size=16)  # [한국어] tensor_parallel_size=16: 지원 최대치(8) 초과 → ValueError


if __name__ == "__main__":
    pytest.main([__file__, "-v"])  # [한국어] 이 파일을 직접 실행했을 때 (-v: 상세 출력 모드로) pytest 실행
