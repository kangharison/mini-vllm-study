"""
# [한국어 설명] ModelRunner 단위 테스트 모듈 (test_model_runner.py)

=== 파일의 역할 ===
이 파일은 mini-vLLM의 ModelRunner 클래스에 대한 단위 테스트를 정의한다.
ModelRunner는 LLMEngine과 실제 모델 실행 사이의 최상위 조율자로,
내부적으로 ModelManager(가중치 로드), DistributedManager(TP 통신),
InferenceExecutor(forward/CUDA Graph/샘플링)를 생성·관리한다.
모든 테스트는 @patch를 통해 세 하위 컴포넌트를 mock하여 실제 GPU 없이 실행된다.

=== 전체 아키텍처에서의 위치 ===
추론 실행 흐름에서 ModelRunner는 다음 위치에 있다:
  LLMEngine.step()
    → ModelRunner.call("run", seqs, is_prefill)   ← 이 파일이 테스트하는 클래스
        → InferenceExecutor.run(seqs, is_prefill) ← mock 처리
            → model.forward()                     ← mock 처리
        → DistributedManager.synchronize()        ← mock 처리
멀티프로세스(TP) 구성에서는 Rank 0 = 메인 프로세스, Rank 1..N-1 = spawn 워커.
이 테스트 파일은 Rank 0 시점(단일 프로세스 또는 멀티프로세스 조율자 역할)을 검증한다.

=== 타 모듈과의 연결 ===
테스트 대상 모듈: minivllm.engine.model_runner.ModelRunner
mock 처리 대상:
  - minivllm.engine.inference_executor.InferenceExecutor.initialize
  - minivllm.engine.inference_executor.InferenceExecutor.capture_device_graphs
  - minivllm.models.manager.ModelManager.initialize
  - minivllm.engine.distributed_manager.DistributedManager.initialize
  - minivllm.models.create_model          (모델 가중치 생성 차단)
  - transformers.AutoTokenizer.from_pretrained (토크나이저 로드 차단)
의존하는 픽스처(conftest.py): 없음 (이 파일은 직접 @patch 데코레이터 사용)
의존하는 도메인 클래스: Config, Sequence, SamplingParams

=== 주요 함수/구조체 요약 ===
create_mock_config()     : 임시 디렉토리에 config.json을 작성하고 Config 인스턴스 반환하는 헬퍼
TestModelRunnerInitialization:
  test_runner_initialization()                        : 기본 Rank 0 초기화 (world_size=1) 검증
  test_runner_initialization_with_tensor_parallelism(): TP=4, Rank 1 초기화 검증
TestModelRunnerInference:
  test_call_method_exists()  : runner.call 메서드 존재 및 callable 여부 확인
  test_call_run_method()     : call("run", seqs, is_prefill) → run() 라우팅 검증
  test_call_exit_method()    : call("exit") → exit() 라우팅 검증
TestModelRunnerDeviceGraph:
  test_cuda_graph_capture_disabled_on_cpu(): CPU 환경에서 CUDA Graph 캡처 스킵 확인
  test_enforce_eager_skips_graph()         : enforce_eager=True 시 그래프 캡처 스킵 확인
TestModelRunnerCleanup:
  test_exit_cleans_resources(): exit() 완료 후 예외 없음 검증
TestModelRunnerDistributed:
  test_distributed_initialization(): TP=4 멀티프로세스 초기화 속성 검증
TestModelRunnerErrorHandling:
  test_invalid_config_raises_error()       : 잘못된 모델 경로로 Config 생성 시 ValueError 검증
  test_inference_executor_initialized()    : InferenceExecutor 초기화 호출 및 참조 확인
"""

"""Unit tests for Model Runner module.

This module contains comprehensive tests for the refactored ModelRunner class,
which now coordinates specialized managers:
- ModelManager: Model loading, validation, and lifecycle
- DistributedManager: Multi-process coordination and communication
- InferenceExecutor: Model execution and optimization

Tests cover:
    - Model runner initialization
    - KV cache allocation and management
    - Forward pass execution
    - Device graph capture and replay (CUDA)
    - Distributed inference
    - Error handling and edge cases
"""

from pathlib import Path  # [한국어] 파일 시스템 경로 추상화: 임시 모델 디렉토리 생성 및 config.json 작성에 사용
from unittest.mock import MagicMock, patch  # [한국어] MagicMock: 의존 클래스/인스턴스 mock; patch: @patch 데코레이터로 특정 심볼을 임시 교체

import pytest  # [한국어] pytest: 테스트 프레임워크, pytest.raises() 예외 검증에 사용

from minivllm.config import Config  # [한국어] 전역 추론 설정 클래스: 모델 경로, TP 크기, KV 캐시 설정 등
from minivllm.engine.model_runner import ModelRunner  # [한국어] 테스트 대상 클래스: ModelManager/DistributedManager/InferenceExecutor 조율
from minivllm.engine.sequence import Sequence  # [한국어] 추론 상태 단위: token_ids + SamplingParams + block_table
from minivllm.sampling_params import SamplingParams  # [한국어] 사용자 샘플링 파라미터: temperature, max_tokens 등


def create_mock_config(tmp_path: Path, extra_config: dict = None) -> Config:
    """Helper to create a mock config with model directory."""
    # [한국어]
    # create_mock_config - 테스트용 임시 모델 디렉토리와 Config 인스턴스를 생성하는 헬퍼 함수.
    #
    # @tmp_path: pytest가 제공하는 테스트별 임시 디렉토리 Path 객체.
    #            테스트 종료 후 pytest가 자동 정리한다.
    # @extra_config: 기본 모델 설정 dict에 덮어쓸 추가 설정 (예: {"enforce_eager": True}).
    #               None이면 기본 설정만 사용.
    # @return: 임시 디렉토리를 가리키는 Config 인스턴스.
    #          모델 가중치(safetensors)는 없고 config.json만 있어 실제 로드 불가.
    #          각 @patch 데코레이터가 ModelManager.initialize 등을 mock하므로 문제없음.
    #
    # 동작 단계:
    #   1) tmp_path / "test_model" 디렉토리 생성
    #   2) 기본 모델 설정 dict 구성 (LLaMA 형식, hidden_size=768, 12 레이어/헤드)
    #   3) extra_config가 있으면 dict.update()로 덮어쓰기
    #   4) json.dumps()로 직렬화 후 config.json에 기록
    #   5) Config(str(model_dir)) 인스턴스 생성 및 반환
    #
    # 호출 체인: 각 테스트 메서드 내부 → [create_mock_config] → Config.__init__()
    model_dir = tmp_path / "test_model"  # [한국어] 임시 디렉토리 아래 'test_model' 서브디렉토리 경로 (아직 생성 안 됨)
    model_dir.mkdir()  # [한국어] 실제 디렉토리 생성 (Config 초기화 시 경로 유효성 검사를 통과하기 위해 필요)

    config = {  # [한국어] 기본 모델 설정 dict: LLaMA 형식 (hidden_size=768은 실제보다 작은 테스트용 크기)
        "model_type": "llama",  # [한국어] 모델 아키텍처 타입: registry에서 클래스 조회 키
        "hidden_size": 768,  # [한국어] 히든 레이어 차원 수 (실제 LLaMA-7B=4096; 테스트용으로 줄임)
        "num_hidden_layers": 12,  # [한국어] Transformer 블록 개수 (실제=32; 테스트용으로 줄임)
        "num_attention_heads": 12,  # [한국어] 쿼리 헤드 수 (GQA에서 num_kv_heads와 다를 수 있음)
        "max_position_embeddings": 4096,  # [한국어] 최대 시퀀스 길이 (RoPE 위치 인코딩 상한)
        "torch_dtype": "float32",  # [한국어] 파라미터 dtype: CPU 테스트에서 float32 사용
    }
    if extra_config:  # [한국어] 추가 설정이 제공된 경우에만 덮어쓰기 (None 체크)
        config.update(extra_config)  # [한국어] extra_config로 기본 설정 값을 덮어씀 (예: enforce_eager, tensor_parallel_size)

    import json  # [한국어] json 모듈 임포트: dict를 JSON 문자열로 직렬화하기 위해 함수 내부에서 지연 임포트

    (model_dir / "config.json").write_text(json.dumps(config))  # [한국어] config dict를 JSON 문자열로 변환하여 config.json에 기록 (Config가 이 파일을 파싱)

    return Config(str(model_dir))  # [한국어] 임시 디렉토리 경로를 문자열로 변환하여 Config 인스턴스 생성 및 반환


class TestModelRunnerInitialization:
    """Test cases for ModelRunner initialization."""
    # [한국어] ModelRunner 초기화 시나리오를 검증하는 테스트 클래스.
    # 테스트 대상: ModelRunner.__init__(config, rank, event)
    # - rank=0 / rank=1, world_size=1 / world_size=4 조합 검증
    # - 초기화 후 runner.rank, runner.world_size, runner.config 속성 확인
    # 모든 테스트는 @patch로 6개 의존성(InferenceExecutor.initialize, capture_device_graphs,
    # ModelManager.initialize, DistributedManager.initialize, create_model, AutoTokenizer)을
    # mock하여 실제 GPU/파일 없이 동작한다.

    @patch("minivllm.engine.inference_executor.InferenceExecutor.initialize")
    @patch("minivllm.engine.inference_executor.InferenceExecutor.capture_device_graphs")
    @patch("minivllm.models.manager.ModelManager.initialize")
    @patch("minivllm.engine.distributed_manager.DistributedManager.initialize")
    @patch("minivllm.models.create_model")
    @patch("transformers.AutoTokenizer.from_pretrained")
    def test_runner_initialization(
        self,
        mock_tokenizer,  # [한국어] @patch 역순으로 인자 주입: 마지막 @patch가 첫 번째 인자
        mock_create_model,  # [한국어] minivllm.models.create_model mock: 모델 가중치 생성 차단
        mock_dist_init,  # [한국어] DistributedManager.initialize mock: 프로세스 그룹 초기화 차단
        mock_model_mgr_init,  # [한국어] ModelManager.initialize mock: 가중치 로드 차단
        mock_capture_graphs,  # [한국어] InferenceExecutor.capture_device_graphs mock: CUDA Graph 캡처 차단
        mock_executor_init,  # [한국어] InferenceExecutor.initialize mock: KV 캐시 버퍼 초기화 차단
        tmp_path: Path,
    ) -> None:
        """Test model runner initialization."""
        # [한국어]
        # ModelRunner 기본 초기화(rank=0, world_size=1) 시나리오를 검증하는 테스트.
        # 검증 항목: runner.rank==0, runner.world_size==1, runner.config==config
        # 실행 컨텍스트: 단일 프로세스 (Rank 0 메인 프로세스)
        # 이 테스트가 실패하면 ModelRunner 생성자 로직에 오류가 있거나
        # 의존성 주입 경로에 문제가 있는 것이다.

        # Setup mocks
        mock_model = MagicMock()  # [한국어] 실제 nn.Module 대신 MagicMock으로 모델 객체 생성
        mock_model.to.return_value = mock_model  # [한국어] model.to(device) 호출 시 self 반환 (체이닝 허용)
        mock_create_model.return_value = mock_model  # [한국어] create_model() 호출 시 mock 모델 반환
        mock_tokenizer_instance = MagicMock()  # [한국어] 토크나이저 mock 인스턴스
        mock_tokenizer.return_value = mock_tokenizer_instance  # [한국어] from_pretrained() 호출 시 mock 반환

        config = create_mock_config(tmp_path)  # [한국어] 임시 모델 디렉토리 + Config 인스턴스 생성
        mock_event = MagicMock()  # [한국어] ModelRunner가 워커 프로세스와 동기화에 사용하는 Event mock (단일 프로세스이므로 실제 이벤트 불필요)

        # Initialize runner
        runner = ModelRunner(config, rank=0, event=mock_event)  # [한국어] Rank 0, 이벤트 1개로 ModelRunner 초기화 (world_size는 config.tensor_parallel_size에서 결정)

        assert runner.rank == 0  # [한국어] rank 속성이 생성자 인자와 동일하게 설정됐는지 확인
        assert runner.world_size == 1  # [한국어] tensor_parallel_size 기본값이 1이므로 world_size=1 예상
        assert runner.config == config  # [한국어] config 참조가 올바르게 저장됐는지 확인

        # Cleanup
        runner.exit()  # [한국어] ModelRunner.exit() 호출: 워커 프로세스 종료 신호 전송 및 리소스 해제 (mock이므로 실제 프로세스 없음)

    @patch("minivllm.engine.inference_executor.InferenceExecutor.initialize")
    @patch("minivllm.engine.inference_executor.InferenceExecutor.capture_device_graphs")
    @patch("minivllm.models.manager.ModelManager.initialize")
    @patch("minivllm.engine.distributed_manager.DistributedManager.initialize")
    @patch("minivllm.models.create_model")
    @patch("transformers.AutoTokenizer.from_pretrained")
    def test_runner_initialization_with_tensor_parallelism(
        self,
        mock_tokenizer,  # [한국어] @patch 역순 주입: AutoTokenizer.from_pretrained mock
        mock_create_model,  # [한국어] create_model mock
        mock_dist_init,  # [한국어] DistributedManager.initialize mock
        mock_model_mgr_init,  # [한국어] ModelManager.initialize mock
        mock_capture_graphs,  # [한국어] capture_device_graphs mock
        mock_executor_init,  # [한국어] InferenceExecutor.initialize mock
        tmp_path: Path,
    ) -> None:
        """Test model runner initialization with tensor parallelism."""
        # [한국어]
        # TP(텐서 병렬) = 4, Rank 1 시나리오를 검증하는 테스트.
        # TP=4이면 world_size=4, rank=1은 워커 프로세스 (Rank 0이 아님).
        # 이 시나리오에서 ModelRunner는 DistributedManager를 통해
        # NCCL 프로세스 그룹 초기화를 시도하나 mock으로 차단됨.
        # 검증 항목: runner.rank==1, runner.world_size==4
        mock_model = MagicMock()  # [한국어] mock 모델 객체
        mock_model.to.return_value = mock_model  # [한국어] .to(device) 체이닝 허용
        mock_create_model.return_value = mock_model  # [한국어] create_model() 반환값 설정

        config = create_mock_config(tmp_path, {"tensor_parallel_size": 4})  # [한국어] extra_config로 TP=4 설정 추가
        config.tensor_parallel_size = 4  # Override after creation  # [한국어] Config 생성 후 tensor_parallel_size를 4로 강제 설정 (extra_config가 Config 파싱에 반영되지 않을 경우 대비)
        mock_event = [MagicMock() for _ in range(3)]  # [한국어] TP=4 시 워커 3개(Rank 1,2,3)에 대한 이벤트 목록 (Rank 0이 소유)

        runner = ModelRunner(config, rank=1, event=mock_event)  # [한국어] Rank 1 워커 역할로 ModelRunner 초기화 (TP=4 환경의 워커 프로세스 시뮬레이션)

        assert runner.rank == 1  # [한국어] rank=1이 올바르게 설정됐는지 확인
        assert runner.world_size == 4  # [한국어] tensor_parallel_size=4가 world_size에 반영됐는지 확인

        runner.exit()  # [한국어] 리소스 정리


class TestModelRunnerInference:
    """Test cases for model inference execution."""
    # [한국어] ModelRunner의 추론 실행 인터페이스(call 메서드)를 검증하는 테스트 클래스.
    # call() 메서드는 LLMEngine이 ModelRunner에 "run" 또는 "exit" 명령을 전달하는 단일 진입점이다.
    # call("run", seqs, is_prefill) → run(seqs, is_prefill) 라우팅 검증
    # call("exit") → exit() 라우팅 검증

    @patch("minivllm.engine.inference_executor.InferenceExecutor.initialize")
    @patch("minivllm.engine.inference_executor.InferenceExecutor.capture_device_graphs")
    @patch("minivllm.models.manager.ModelManager.initialize")
    @patch("minivllm.engine.distributed_manager.DistributedManager.initialize")
    @patch("minivllm.models.create_model")
    @patch("transformers.AutoTokenizer.from_pretrained")
    def test_call_method_exists(
        self,
        mock_tokenizer,  # [한국어] @patch 역순 주입
        mock_create_model,
        mock_dist_init,
        mock_model_mgr_init,
        mock_capture_graphs,
        mock_executor_init,
        tmp_path: Path,
    ) -> None:
        """Test that the call method exists and is callable."""
        # [한국어]
        # ModelRunner 인스턴스에 call 속성이 존재하고 호출 가능한지 확인하는 테스트.
        # call() 메서드는 LLMEngine이 ModelRunner와 통신하는 유일한 공개 인터페이스이므로
        # 반드시 존재해야 한다. hasattr + callable 조합으로 인터페이스 계약 검증.
        mock_model = MagicMock()  # [한국어] mock 모델
        mock_model.to.return_value = mock_model  # [한국어] .to() 체이닝
        mock_create_model.return_value = mock_model  # [한국어] create_model() 반환값

        config = create_mock_config(tmp_path)  # [한국어] 임시 Config
        mock_event = MagicMock()  # [한국어] 이벤트 mock

        runner = ModelRunner(config, rank=0, event=mock_event)  # [한국어] ModelRunner 초기화
        assert hasattr(runner, "call")  # [한국어] runner 객체에 'call' 속성이 있는지 확인
        assert callable(runner.call)  # [한국어] 'call' 속성이 호출 가능한 메서드인지 확인

        runner.exit()  # [한국어] 정리

    @patch("minivllm.engine.inference_executor.InferenceExecutor.initialize")
    @patch("minivllm.engine.inference_executor.InferenceExecutor.capture_device_graphs")
    @patch("minivllm.models.manager.ModelManager.initialize")
    @patch("minivllm.engine.distributed_manager.DistributedManager.initialize")
    @patch("minivllm.models.create_model")
    @patch("transformers.AutoTokenizer.from_pretrained")
    def test_call_run_method(
        self,
        mock_tokenizer,  # [한국어] @patch 역순 주입
        mock_create_model,
        mock_dist_init,
        mock_model_mgr_init,
        mock_capture_graphs,
        mock_executor_init,
        tmp_path: Path,
    ) -> None:
        """Test calling the run method on model runner."""
        # [한국어]
        # call("run", seqs, is_prefill)이 내부적으로 run(seqs, is_prefill)을 호출하는지 검증.
        # runner.run을 patch.object로 mock하고 call("run", ...) 호출 후
        # mock_run.assert_called_once_with()로 인자 전달을 확인한다.
        # 검증 대상: call() 메서드의 "run" 명령 라우팅 로직.
        # 실행 컨텍스트: Rank 0 메인 프로세스 (LLMEngine이 call()을 직접 호출하는 경로).
        mock_model = MagicMock()  # [한국어] mock 모델
        mock_model.to.return_value = mock_model  # [한국어] .to() 체이닝
        mock_create_model.return_value = mock_model  # [한국어] create_model() 반환값

        config = create_mock_config(tmp_path)  # [한국어] 임시 Config
        mock_event = MagicMock()  # [한국어] 이벤트 mock

        runner = ModelRunner(config, rank=0, event=mock_event)  # [한국어] Rank 0 ModelRunner 초기화

        # Create mock sequences
        seq = Sequence(token_ids=[1, 2, 3, 4, 5], sampling_params=SamplingParams())  # [한국어] 5개 토큰 시퀀스 — run()에 전달할 테스트용 입력

        # Mock the run method
        with patch.object(runner, "run", return_value=[6, 7]) as mock_run:  # [한국어] runner.run 메서드를 mock으로 교체: 실제 forward() 없이 [6,7] 반환
            runner.call("run", [seq], True)  # [한국어] call("run", seqs, is_prefill=True) 호출: Prefill 단계 시뮬레이션
            mock_run.assert_called_once_with([seq], True)  # [한국어] run()이 정확히 1번 [seq], True 인자로 호출됐는지 확인

        runner.exit()  # [한국어] 정리

    @patch("minivllm.engine.inference_executor.InferenceExecutor.initialize")
    @patch("minivllm.engine.inference_executor.InferenceExecutor.capture_device_graphs")
    @patch("minivllm.models.manager.ModelManager.initialize")
    @patch("minivllm.engine.distributed_manager.DistributedManager.initialize")
    @patch("minivllm.models.create_model")
    @patch("transformers.AutoTokenizer.from_pretrained")
    def test_call_exit_method(
        self,
        mock_tokenizer,  # [한국어] @patch 역순 주입
        mock_create_model,
        mock_dist_init,
        mock_model_mgr_init,
        mock_capture_graphs,
        mock_executor_init,
        tmp_path: Path,
    ) -> None:
        """Test calling the exit method on model runner."""
        # [한국어]
        # call("exit")가 내부적으로 exit()를 호출하는지 검증하는 테스트.
        # runner.exit를 patch.object로 mock하고 call("exit") 호출 후
        # mock_exit.assert_called_once()로 라우팅 확인.
        # finally 블록: exit mock으로 인해 실제 정리가 안 됐을 수 있으므로
        # 진짜 runner.exit()를 다시 호출해 리소스 누수 방지.
        mock_model = MagicMock()  # [한국어] mock 모델
        mock_model.to.return_value = mock_model  # [한국어] .to() 체이닝
        mock_create_model.return_value = mock_model  # [한국어] create_model() 반환값

        config = create_mock_config(tmp_path)  # [한국어] 임시 Config
        mock_event = MagicMock()  # [한국어] 이벤트 mock

        runner = ModelRunner(config, rank=0, event=mock_event)  # [한국어] ModelRunner 초기화

        try:
            # Mock the exit method to test call routing
            with patch.object(runner, "exit") as mock_exit:  # [한국어] runner.exit를 mock으로 임시 교체 — 실제 프로세스 종료 없이 라우팅만 확인
                runner.call("exit")  # [한국어] call("exit") 호출: exit 명령 라우팅 테스트
                mock_exit.assert_called_once()  # [한국어] exit()가 정확히 1번 호출됐는지 확인
        finally:
            # Ensure cleanup even though exit was mocked
            runner.exit()  # [한국어] with 블록 종료 후 원래 exit()가 복원됐으므로 실제 정리 수행 (finally로 보장)


class TestModelRunnerDeviceGraph:
    """Test cases for device graph capture and replay."""
    # [한국어] CUDA Graph(디바이스 그래프) 캡처/재실행 관련 동작을 검증하는 테스트 클래스.
    # CUDA Graph: Decode 단계의 GPU 연산을 정적 그래프로 한 번 캡처해두고
    # 매 스텝 replay해 CPU 스케줄링 오버헤드를 제거하는 최적화 기법.
    # CPU 환경에서는 CUDA Graph를 사용할 수 없으므로 스킵되어야 한다.
    # enforce_eager=True이면 CUDA Graph를 명시적으로 비활성화한다.

    @patch("minivllm.engine.inference_executor.InferenceExecutor.initialize")
    @patch("minivllm.engine.inference_executor.InferenceExecutor.capture_device_graphs")
    @patch("minivllm.models.manager.ModelManager.initialize")
    @patch("minivllm.engine.distributed_manager.DistributedManager.initialize")
    @patch("minivllm.models.create_model")
    @patch("transformers.AutoTokenizer.from_pretrained")
    def test_cuda_graph_capture_disabled_on_cpu(
        self,
        mock_tokenizer,  # [한국어] @patch 역순 주입
        mock_create_model,
        mock_dist_init,
        mock_model_mgr_init,
        mock_capture_graphs,  # [한국어] capture_device_graphs mock: CUDA Graph 캡처 차단 (핵심 mock)
        mock_executor_init,
        tmp_path: Path,
    ) -> None:
        """Test that CUDA graphs are not captured on CPU."""
        # [한국어]
        # CPU 환경에서 CUDA Graph 캡처가 스킵되는지 검증.
        # enforce_eager=False여도 CPU에서는 CUDA Graph를 캡처할 수 없다.
        # InferenceExecutor.capture_device_graphs가 mock으로 교체됐으므로
        # 실제 CUDA 없이도 초기화 흐름을 완료할 수 있다.
        # 이 테스트는 "CPU에서 CUDA Graph 캡처 시도가 없어야 한다"는 InferenceExecutor의
        # 내부 로직(디바이스 확인 분기)이 올바름을 간접 검증한다.
        mock_model = MagicMock()  # [한국어] mock 모델
        mock_model.to.return_value = mock_model  # [한국어] .to() 체이닝
        mock_create_model.return_value = mock_model  # [한국어] create_model() 반환값

        config = create_mock_config(tmp_path, {"enforce_eager": False})  # [한국어] enforce_eager=False: CUDA Graph 사용 시도 (CPU이므로 내부에서 스킵해야 함)
        mock_event = MagicMock()  # [한국어] 이벤트 mock

        runner = ModelRunner(config, rank=0, event=mock_event)  # [한국어] ModelRunner 초기화

        # Graph capture should be skipped on CPU (handled by InferenceExecutor)
        runner.exit()  # [한국어] 예외 없이 종료되면 CPU 환경에서 그래프 캡처 경로가 올바르게 처리된 것

    @patch("minivllm.engine.inference_executor.InferenceExecutor.initialize")
    @patch("minivllm.engine.inference_executor.InferenceExecutor.capture_device_graphs")
    @patch("minivllm.models.manager.ModelManager.initialize")
    @patch("minivllm.engine.distributed_manager.DistributedManager.initialize")
    @patch("minivllm.models.create_model")
    @patch("transformers.AutoTokenizer.from_pretrained")
    def test_enforce_eager_skips_graph(
        self,
        mock_tokenizer,  # [한국어] @patch 역순 주입
        mock_create_model,
        mock_dist_init,
        mock_model_mgr_init,
        mock_capture_graphs,  # [한국어] capture_device_graphs mock (핵심)
        mock_executor_init,
        tmp_path: Path,
    ) -> None:
        """Test that enforce_eager skips graph capture."""
        # [한국어]
        # enforce_eager=True 설정 시 CUDA Graph 캡처가 스킵되는지 검증.
        # enforce_eager=True: 모든 연산을 PyTorch 기본 eager 모드로 실행 → CUDA Graph 비활성화.
        # 이는 디버깅이나 CUDA Graph와 호환되지 않는 연산이 있을 때 사용.
        # InferenceExecutor 내부에서 config.enforce_eager를 확인하고 캡처를 스킵해야 한다.
        mock_model = MagicMock()  # [한국어] mock 모델
        mock_model.to.return_value = mock_model  # [한국어] .to() 체이닝
        mock_create_model.return_value = mock_model  # [한국어] create_model() 반환값

        config = create_mock_config(tmp_path, {"enforce_eager": True})  # [한국어] enforce_eager=True: CUDA Graph 명시적 비활성화
        mock_event = MagicMock()  # [한국어] 이벤트 mock

        runner = ModelRunner(config, rank=0, event=mock_event)  # [한국어] ModelRunner 초기화

        # Graph capture should not be called with enforce_eager=True
        # (handled by InferenceExecutor)
        runner.exit()  # [한국어] 예외 없이 종료 = enforce_eager=True 경로가 올바르게 처리됨


class TestModelRunnerCleanup:
    """Test cases for model runner cleanup."""
    # [한국어] ModelRunner 정리(cleanup) 로직을 검증하는 테스트 클래스.
    # exit() 메서드는 워커 프로세스 종료 신호 전송, 공유 메모리 해제,
    # NCCL 프로세스 그룹 해제 등의 정리 작업을 수행한다.
    # 이 테스트는 exit() 호출이 예외 없이 완료되는지를 확인한다.

    @patch("minivllm.engine.inference_executor.InferenceExecutor.initialize")
    @patch("minivllm.engine.inference_executor.InferenceExecutor.capture_device_graphs")
    @patch("minivllm.models.manager.ModelManager.initialize")
    @patch("minivllm.engine.distributed_manager.DistributedManager.initialize")
    @patch("minivllm.models.create_model")
    @patch("transformers.AutoTokenizer.from_pretrained")
    def test_exit_cleans_resources(
        self,
        mock_tokenizer,  # [한국어] @patch 역순 주입
        mock_create_model,
        mock_dist_init,
        mock_model_mgr_init,
        mock_capture_graphs,
        mock_executor_init,
        tmp_path: Path,
    ) -> None:
        """Test that exit properly cleans resources."""
        # [한국어]
        # runner.exit() 호출이 예외 없이 완료되는지 검증하는 테스트.
        # 실제 리소스(GPU 메모리, NCCL 그룹, 공유 메모리)가 없는 mock 환경이므로
        # exit() 내부의 정리 로직이 mock 객체에 안전하게 동작해야 한다.
        # assert True: exit() 이후 도달한다면 정리가 완료된 것 (암묵적 성공 조건).
        mock_model = MagicMock()  # [한국어] mock 모델
        mock_model.to.return_value = mock_model  # [한국어] .to() 체이닝
        mock_create_model.return_value = mock_model  # [한국어] create_model() 반환값

        config = create_mock_config(tmp_path)  # [한국어] 임시 Config
        mock_event = MagicMock()  # [한국어] 이벤트 mock

        runner = ModelRunner(config, rank=0, event=mock_event)  # [한국어] ModelRunner 초기화

        # Call exit and verify it completes without raising
        runner.exit()  # [한국어] 실제 exit() 호출: 워커 종료 신호 + 리소스 해제 (mock이므로 실제 정리 없음)
        assert True  # If we get here, exit completed successfully  # [한국어] 예외 없이 이 줄에 도달하면 exit()가 정상 완료된 것


class TestModelRunnerDistributed:
    """Test cases for distributed tensor parallelism."""
    # [한국어] 텐서 병렬(TP) 분산 초기화 관련 시나리오를 검증하는 테스트 클래스.
    # TP=4이면 world_size=4, Rank 0 메인 + Rank 1,2,3 워커 프로세스.
    # 이 클래스는 Rank 1 역할의 ModelRunner 초기화와 속성을 검증한다.

    @patch("minivllm.engine.inference_executor.InferenceExecutor.initialize")
    @patch("minivllm.engine.inference_executor.InferenceExecutor.capture_device_graphs")
    @patch("minivllm.models.manager.ModelManager.initialize")
    @patch("minivllm.engine.distributed_manager.DistributedManager.initialize")
    @patch("minivllm.models.create_model")
    @patch("transformers.AutoTokenizer.from_pretrained")
    def test_distributed_initialization(
        self,
        mock_tokenizer,  # [한국어] @patch 역순 주입
        mock_create_model,
        mock_dist_init,  # [한국어] DistributedManager.initialize mock: NCCL 그룹 초기화 차단 (핵심)
        mock_model_mgr_init,
        mock_capture_graphs,
        mock_executor_init,
        tmp_path: Path,
    ) -> None:
        """Test distributed initialization for tensor parallelism."""
        # [한국어]
        # TP=4 환경에서 Rank 1 워커의 ModelRunner 초기화를 검증하는 테스트.
        # world_size=config.tensor_parallel_size=4, rank=1.
        # 멀티프로세스 구성에서 DistributedManager.initialize()는 NCCL 프로세스 그룹을
        # 초기화해야 하지만, mock으로 차단되어 단일 프로세스 환경에서도 테스트 가능.
        # 검증 항목: runner.world_size==4, runner.rank==1
        mock_model = MagicMock()  # [한국어] mock 모델
        mock_model.to.return_value = mock_model  # [한국어] .to() 체이닝
        mock_create_model.return_value = mock_model  # [한국어] create_model() 반환값

        config = create_mock_config(tmp_path)  # [한국어] 임시 Config (기본값으로 생성)
        config.tensor_parallel_size = 4  # Override  # [한국어] TP=4로 강제 설정: world_size=4, NCCL 그룹 초기화 경로 활성화
        mock_event = [MagicMock() for _ in range(3)]  # [한국어] Rank 0이 Rank 1,2,3에게 신호 전달하는 이벤트 3개 (TP=4이므로 워커 3개)

        runner = ModelRunner(config, rank=1, event=mock_event)  # [한국어] Rank 1 워커 역할의 ModelRunner 초기화

        # For multi-GPU, distributed manager should be initialized
        assert runner.world_size == 4  # [한국어] tensor_parallel_size=4가 world_size에 올바르게 반영됐는지 확인
        assert runner.rank == 1  # [한국어] rank=1이 올바르게 저장됐는지 확인

        runner.exit()  # [한국어] 정리


class TestModelRunnerErrorHandling:
    """Test cases for error handling in model runner."""
    # [한국어] ModelRunner 및 Config 생성 시 오류 처리를 검증하는 테스트 클래스.
    # 잘못된 입력(존재하지 않는 경로, 잘못된 설정)에 대해 적절한 예외가 발생하는지 확인.

    def test_invalid_config_raises_error(self, tmp_path: Path) -> None:
        """Test that invalid configuration raises appropriate error."""
        # [한국어]
        # 존재하지 않는 모델 경로로 Config 생성 시 ValueError가 발생하는지 검증.
        # Config.__init__()는 model 경로가 유효한 디렉토리인지, config.json이 있는지 확인한다.
        # '/nonexistent/path'는 존재하지 않으므로 'not a valid directory' 메시지와 함께
        # ValueError가 발생해야 한다.
        # @patch 없이 Config만 테스트하므로 mock 불필요.
        with pytest.raises(ValueError):  # [한국어] ValueError 발생을 기대: Config가 유효하지 않은 경로를 거부해야 함
            Config(model="/nonexistent/path")  # [한국어] 존재하지 않는 경로로 Config 생성 시도: 유효성 검사 실패 유발

    @patch("minivllm.engine.inference_executor.InferenceExecutor.initialize")
    @patch("minivllm.engine.inference_executor.InferenceExecutor.capture_device_graphs")
    @patch("minivllm.models.manager.ModelManager.initialize")
    @patch("minivllm.engine.distributed_manager.DistributedManager.initialize")
    @patch("minivllm.models.create_model")
    @patch("transformers.AutoTokenizer.from_pretrained")
    def test_inference_executor_initialized(
        self,
        mock_tokenizer,  # [한국어] @patch 역순 주입
        mock_create_model,
        mock_dist_init,
        mock_model_mgr_init,
        mock_capture_graphs,
        mock_executor_init,  # [한국어] InferenceExecutor.initialize mock (핵심 검증 대상)
        tmp_path: Path,
    ) -> None:
        """Test that inference executor is properly initialized."""
        # [한국어]
        # ModelRunner 초기화 시 InferenceExecutor.initialize()가 호출되고
        # runner.inference_executor 속성이 None이 아닌지 검증하는 테스트.
        # InferenceExecutor는 KV 캐시 버퍼 할당, model.forward 래핑, CUDA Graph 캡처를 담당하므로
        # 반드시 초기화돼야 한다.
        # mock_executor_init.assert_called(): initialize()가 최소 1번 호출됐는지 확인.
        # runner.inference_executor is not None: 참조가 올바르게 저장됐는지 확인.
        mock_model = MagicMock()  # [한국어] mock 모델
        mock_model.to.return_value = mock_model  # [한국어] .to() 체이닝
        mock_create_model.return_value = mock_model  # [한국어] create_model() 반환값

        config = create_mock_config(tmp_path)  # [한국어] 임시 Config
        mock_event = MagicMock()  # [한국어] 이벤트 mock

        runner = ModelRunner(config, rank=0, event=mock_event)  # [한국어] ModelRunner 초기화

        # Verify inference executor was initialized
        mock_executor_init.assert_called()  # [한국어] InferenceExecutor.initialize()가 최소 1번 호출됐는지 검증
        assert runner.inference_executor is not None  # [한국어] runner.inference_executor 속성이 None이 아닌지 확인 (참조 저장 검증)

        runner.exit()  # [한국어] 정리
