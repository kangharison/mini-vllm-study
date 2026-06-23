"""Optimized Model Runner module for coordinating model inference.

This module provides the ModelRunner class which orchestrates the complete
inference process using a modular architecture with specialized managers:

Architecture Overview:
- ModelManager: Handles model loading, validation, and lifecycle management
- DistributedManager: Manages multi-process coordination and communication
- InferenceExecutor: Executes model inference with performance optimization

This is a refactored version of the original model_runner.py that splits
functionality into three focused modules for better maintainability.
"""

# [한국어 설명] 모델 실행 조율자 (model_runner.py)
#
# === 파일의 역할 ===
# ModelRunner는 LLM 추론 엔진에서 "실행 조율자(파사드)" 역할을 담당한다.
# 단일 클래스 안에서 ModelManager(모델 로딩), DistributedManager(분산 통신),
# InferenceExecutor(실제 추론 실행)의 세 전문화된 관리자를 초기화하고 연결한다.
# 텐서 병렬(Tensor Parallelism) 환경에서는 멀티프로세스를 직접 스폰하여
# Rank 0(메인)과 Rank 1..N-1(worker) 역할을 모두 이 클래스가 수행한다.
# LLMEngine이 바라보는 추론 인터페이스의 유일한 진입점이기도 하다.
#
# === 전체 아키텍처에서의 위치 ===
# 호출 체인(위에서 아래로):
#   LLMEngine.step() → ModelRunner.call("run", seqs, is_prefill)
#                   → InferenceExecutor.execute_batch()
#                   → model.forward() / FlashAttention / Sampler
# 실행 컨텍스트:
#   - Rank 0: LLMEngine 내부에서 메인 프로세스로 직접 생성 및 호출.
#     `__init__()` 완료 후 `call()` 을 반복 호출한다.
#   - Rank 1..N-1: `mp.Process(target=ModelRunner, ...)` 로 spawn.
#     클래스 자체가 callable이므로 새 프로세스에서 `__init__` 이 실행되고,
#     그 안에서 `_worker_loop()` 에 진입해 무한 대기 → 명령 수신 → 실행 순환한다.
#   - 단일 GPU(world_size==1): worker 루프 없이 메인 프로세스만 사용.
#
# === 타 모듈과의 연결 ===
# 의존(사용):
#   - ModelManager (minivllm/models/manager.py): 모델/토크나이저 로딩 및 lifecycle 관리.
#   - DistributedManager (minivllm/engine/distributed_manager.py): NCCL/HCCL/Gloo 초기화,
#     broadcast_data(), synchronize(), cleanup() 제공.
#   - InferenceExecutor (minivllm/engine/inference_executor.py): KV 캐시 할당,
#     prefill/decode 텐서 준비, CUDA Graph 캡처/replay, 토큰 샘플링.
#   - Config (minivllm/config.py): tensor_parallel_size, max_num_batched_tokens,
#     max_num_seqs, enforce_eager 등 전역 설정.
#   - Sequence (minivllm/engine/sequence.py): 추론 대상 시퀀스 상태 단위.
# 의존받음(호출자):
#   - LLMEngine (minivllm/engine/llm_engine.py): step() 내에서 call("run", ...) 호출.
# 데이터 흐름:
#   Sequence 리스트 (LLMEngine) → call("run") → InferenceExecutor
#   → next_tokens (rank 0만 의미 있는 반환) → LLMEngine.postprocess()
#
# === 주요 함수/구조체 요약 ===
# ModelRunner.__init__()   : 환경변수 주입 → 세 관리자 초기화 → _initialize() 호출.
#                            Rank>0 프로세스는 여기서 _worker_loop()로 진입한다.
# ModelRunner._initialize(): 모델 로드 → 분산 초기화 → InferenceExecutor 생성
#                            → rank==0이면 CUDA Graph 캡처 실행.
# ModelRunner.call()       : Rank 0이 명령을 worker에 broadcast 후 로컬 실행.
#                            반환값은 rank 0의 것만 의미 있다.
# ModelRunner._worker_loop(): Rank>0의 무한 수신 루프. broadcast_data(None) 대기
#                             → 수신한 메서드명 로컬 실행 → "exit" 수신 시 종료.
# ModelRunner.run()        : InferenceExecutor.execute_batch() 호출 →
#                            rank 0은 next_tokens 반환, worker는 None.
# ModelRunner.exit()       : InferenceExecutor → DistributedManager → ModelManager
#                            의존성 역방향으로 정리 (3단계 순서 준수).

import os  # [한국어] 환경변수(RANK/LOCAL_RANK/WORLD_SIZE) 설정에 사용 — torch.distributed 초기화에 필수
from multiprocessing.synchronize import Event  # [한국어] 멀티프로세스 동기화 이벤트 타입 힌트용
from typing import Any  # [한국어] call()의 가변 반환 타입 힌트를 위한 Any

from minivllm.config import Config  # [한국어] 전역 엔진 설정 (TP 크기, 배치 설정 등)
from minivllm.engine.distributed_manager import DistributedManager  # [한국어] 분산 통신 관리자 — NCCL/HCCL/Gloo 추상화
from minivllm.engine.inference_executor import InferenceExecutor  # [한국어] 실제 모델 forward/샘플링 실행자
from minivllm.engine.sequence import Sequence  # [한국어] 추론 상태 단위 — 토큰, 블록 테이블, 상태 포함
from minivllm.models.manager import ModelManager  # [한국어] 모델/토크나이저 로딩 및 lifecycle 관리자
from minivllm.utils.logger_utils import get_logger  # [한국어] 프로젝트 공통 로거 팩토리

logger = get_logger(__name__)  # [한국어] 이 모듈 전용 로거 인스턴스 — __name__ = "minivllm.engine.model_runner"

__all__ = ["ModelRunner"]  # [한국어] 이 모듈의 공개 API — 외부에서 ModelRunner만 임포트 가능


class ModelRunner:
    """Executes model inference with distributed tensor parallelism
    and device graph optimization.

    This refactored ModelRunner coordinates specialized managers:
    - ModelManager: Model loading, validation, and lifecycle
    - DistributedManager: Multi-process coordination and communication
    - InferenceExecutor: Model execution and optimization

    For single-device inference (tensor_parallel_size=1), the ModelRunner runs
    in the main process. For multi-device inference, worker processes are spawned
    that communicate via distributed backend.
    """

    # [한국어] ModelRunner: LLM 추론의 최상위 조율자 클래스.
    # Rank 0(메인)과 Rank>0(worker) 양쪽 역할을 모두 수행하며,
    # 분산 모드에서는 멀티프로세스 IPC(broadcast_data) + barrier(synchronize)로 협력한다.

    def __init__(self, config: Config, rank: int, event: Event | list[Event]) -> None:
        """Initialize the model runner.

        This method:
        1. Sets up distributed environment variables
        2. Initializes managers for model, distributed coordination, and inference
        3. Loads the model and tokenizer
        4. Allocates KV cache memory
        5. Optionally captures device graphs for efficient inference
        6. Sets up IPC for multi-GPU scenarios

        Args:
            config: Engine configuration with model path and settings.
            rank: Device rank (0 = main device in distributed setup).
            event: Synchronization event(s) for distributed coordination.

        Note:
            For multi-device inference, worker processes (rank > 0) will block
            in the __init__ loop waiting for commands from the main process.
        """
        # [한국어]
        # __init__ - ModelRunner 생성자: 환경변수 설정 → 세 관리자 초기화 → 분산 동기화 → worker 루프 진입.
        #
        # @config: LLMEngine이 생성한 전역 설정 객체. tensor_parallel_size로 TP 크기 결정.
        # @rank  : 이 프로세스의 장치 번호. 0=메인, 1..N-1=worker.
        #          spawn 프로세스에서는 mp.Process(target=ModelRunner, args=(config, i, event))
        #          형태로 전달된다.
        # @event : DistributedManager가 IPC 동기화에 쓰는 이벤트(단일 또는 리스트).
        #
        # 동작 흐름:
        #   1. torch.distributed 초기화에 필요한 환경변수(RANK/LOCAL_RANK/WORLD_SIZE) 주입.
        #   2. 세 관리자(ModelManager, DistributedManager, InferenceExecutor) 생성.
        #   3. _initialize() 로 모델 로딩 + 분산 초기화 + CUDA Graph 캡처.
        #   4. world_size>1이면 모든 rank가 barrier에서 동기화.
        #   5. Rank>0은 _worker_loop()로 진입 — 이 지점부터 Rank>0 __init__은 반환하지 않는다.
        #      Rank 0은 정상 반환하여 LLMEngine이 call()을 반복 호출한다.
        #
        # 실행 컨텍스트: spawn된 프로세스에서 __init__이 직접 실행된다.
        # mp.Process(target=ModelRunner)이므로 클래스 자체가 callable로 전달되어
        # 새 프로세스가 시작될 때 ModelRunner(config, rank, event)가 호출된다.
        #
        # 호출 체인:
        #   LLMEngine.__init__() → mp.Process(target=ModelRunner) [Rank>0]
        #   LLMEngine.__init__() → ModelRunner(config, 0, events) [Rank 0 직접 생성]

        # Setup distributed environment variables
        # [한국어] torch.distributed.init_process_group()은 RANK/LOCAL_RANK/WORLD_SIZE 환경변수를 읽어
        # 각 프로세스의 역할(rank)과 전체 프로세스 수(world_size)를 파악한다.
        # 이미 동일한 값이 설정되어 있으면 덮어쓰지 않아 중복 초기화를 방지한다.
        if str(rank) != os.environ.get("RANK"):
            # [한국어] RANK: 전체 분산 그룹에서 이 프로세스의 고유 번호 (0부터 world_size-1까지).
            # torch.distributed는 이 값으로 각 프로세스를 식별한다.
            os.environ["RANK"] = str(rank)
        if str(rank) != os.environ.get("LOCAL_RANK"):
            # [한국어] LOCAL_RANK: 단일 노드 안에서의 rank (멀티노드 환경에서 노드별 GPU 번호).
            # 현재 mini-vLLM은 단일 노드만 지원하므로 RANK == LOCAL_RANK이다.
            # torch.cuda.set_device(LOCAL_RANK) 또는 torch.npu.set_device(LOCAL_RANK)에 사용된다.
            os.environ["LOCAL_RANK"] = str(rank)
        if str(config.tensor_parallel_size) != os.environ.get("WORLD_SIZE"):
            # [한국어] WORLD_SIZE: 전체 프로세스 수 = tensor_parallel_size.
            # TP=4이면 WORLD_SIZE=4, rank 0~3이 각각 GPU 하나씩 담당한다.
            os.environ["WORLD_SIZE"] = str(config.tensor_parallel_size)

        self.config: Config = config  # [한국어] 전역 설정 참조 보관 — _initialize()와 자식 관리자들이 읽는다.
        self.rank: int = rank  # [한국어] 이 인스턴스의 rank 번호 — 0이면 메인, >0이면 worker.
        self.events: Event | list[Event] = event  # [한국어] IPC 동기화 이벤트 — DistributedManager에 전달.
        self.world_size: int = config.tensor_parallel_size  # [한국어] TP 크기 = 총 프로세스 수. 1이면 단일 프로세스.

        # Initialize managers
        # [한국어] 세 관리자를 순서대로 생성한다 (단, 실제 초기화는 _initialize() 내에서 수행).
        self.model_manager: ModelManager = ModelManager(config)
        # [한국어] ModelManager: 모델/토크나이저 로딩, 가중치 로드, lifecycle(cleanup) 담당.
        # 아직 initialize()가 불린 게 아니라 객체만 생성된 상태.

        self.distributed_manager: DistributedManager = DistributedManager(
            config, rank, event
        )
        # [한국어] DistributedManager: torch.distributed 초기화, broadcast_data(), synchronize(),
        # cleanup()을 캡슐화한다. NCCL/HCCL/Gloo 백엔드를 자동 선택한다.

        self.inference_executor: InferenceExecutor | None = None
        # [한국어] InferenceExecutor는 모델이 로드된 후에 생성되어야 하므로
        # 여기서는 None으로 초기화한다. _initialize() 내에서 실제 생성.

        # Initialize all components
        self._initialize()
        # [한국어] _initialize()가 예외 없이 완료되면 모델 로딩, 분산 초기화,
        # KV 캐시 할당, CUDA Graph 캡처까지 모두 완료된 상태가 된다.

        # Setup IPC for distributed inference and enter worker loop if needed
        # [한국어] world_size==1이면 단일 프로세스 — worker 루프 없이 바로 반환한다.
        # world_size>1이면 분산 환경 — 모든 rank가 barrier로 동기화한 뒤,
        # rank>0 프로세스만 _worker_loop()로 진입해 명령 대기 상태가 된다.
        if self.world_size > 1:
            self.distributed_manager.synchronize()
            # [한국어] 모든 rank가 이 barrier에 도달할 때까지 블록한다.
            # 목적: Rank 0이 call()을 호출하기 전에 모든 worker가 완전히 초기화되도록 보장.
            # 이 barrier를 빠져나온 직후부터 Rank 0은 call()로 명령을 broadcast할 수 있다.
            if rank != 0:
                # [한국어] Rank>0: worker 루프에 진입한다.
                # _worker_loop()는 내부에서 무한 루프를 돌며 Rank 0이 보낸 명령을 기다린다.
                # "exit" 명령을 받거나 예외가 발생해야 이 함수가 반환된다.
                # 따라서 이 if 블록 이후의 코드는 Rank>0에서 절대 실행되지 않는다.
                self._worker_loop()

    def _initialize(self) -> None:
        """Initialize all components and prepare for inference."""
        # [한국어]
        # _initialize - 세 관리자를 순서대로 초기화하여 추론 준비를 완료한다.
        #
        # @return: 없음. 예외 발생 시 self.exit()를 호출하고 재발생.
        #
        # 초기화 순서 (의존성 순서를 따름):
        #   1. ModelManager.initialize(): HuggingFace 설정 로드 → 모델 인스턴스화 → 가중치 로드
        #      → TP 레이어(ColumnParallel/RowParallel) 가중치 분할.
        #   2. DistributedManager.initialize(): torch.distributed 프로세스 그룹 생성
        #      → all_reduce 통신 테스트로 NCCL/HCCL 동작 검증.
        #   3. InferenceExecutor() + initialize(): KV 캐시 물리 메모리 할당
        #      (block_size * max_num_seqs 크기의 CUDA 텐서 생성).
        #   4. capture_device_graphs(): Rank 0에서만 CUDA Graph 캡처 실행.
        #      Decode 단계의 GPU 연산 그래프를 정적으로 캡처해두면, 이후 매 decode step에서
        #      CPU 오버헤드 없이 replay만으로 실행 가능.
        #
        # Rank>0에서도 이 함수가 실행된다 (spawn 프로세스가 __init__을 실행하므로).
        # 단, capture_device_graphs()는 rank==0 조건으로 Rank 0만 실행.
        # Rank>0은 모델을 동일하게 로드하고 forward 계산에 참여하지만 CUDA Graph는 불필요하다
        # (Rank 0의 그래프가 all-reduce를 통해 모든 rank에 반영됨).
        #
        # 실행 컨텍스트: 메인 및 spawn 프로세스 모두 (rank에 무관하게).
        # 호출 체인:
        #   ModelRunner.__init__() → [이 함수] → ModelManager.initialize()
        #                                       → DistributedManager.initialize()
        #                                       → InferenceExecutor.__init__() + initialize()
        #                                       → InferenceExecutor.capture_device_graphs() [rank==0만]
        try:
            logger.info("Rank %d: Initializing ModelRunner...", self.rank)

            # Initialize model management (loads model and tokenizer)
            self.model_manager.initialize()
            # [한국어] ModelManager.initialize():
            # - HuggingFace AutoConfig로 모델 설정 로드
            # - 모델 클래스 인스턴스화 (Qwen2, Qwen3, OPT, GPT2 중 하나)
            # - safetensors/bin 형식의 가중치 파일 로드 및 텐서 병렬 가중치 분할
            # - 모델을 지정 디바이스(CUDA/NPU/...)로 이동하고 eval() 모드 설정
            # 완료 후 self.model_manager.model에 추론 준비된 nn.Module 저장됨

            # Initialize distributed coordination
            self.distributed_manager.initialize()
            # [한국어] DistributedManager.initialize():
            # - world_size==1이면 no-op (단일 프로세스, 분산 불필요)
            # - world_size>1이면:
            #   (a) 디바이스 설정: torch.cuda.set_device(rank) 또는 torch.npu.set_device(rank)
            #   (b) dist.init_process_group(backend, rank, world_size)
            #       - NCCL (CUDA), HCCL (NPU Ascend), Gloo (기타/CPU 폴백)
            #   (c) _validate_setup(): all_reduce 통신 테스트로 정상 동작 검증

            # Initialize inference executor with loaded model
            self.inference_executor = InferenceExecutor(
                self.config, self.model_manager.model
            )
            # [한국어] InferenceExecutor 생성:
            # - config: KV 캐시 블록 크기, 최대 시퀀스 수, enforce_eager 플래그 등 참조
            # - self.model_manager.model: 이미 가중치가 로드된 nn.Module 전달
            # InferenceExecutor 내부에서 context(is_prefill, slot_mapping 등) 관리 및
            # Prefill/Decode 입력 텐서 준비 로직을 담당한다.

            self.inference_executor.initialize(
                self.config.max_num_batched_tokens, self.config.max_num_seqs
            )
            # [한국어] InferenceExecutor.initialize():
            # - max_num_batched_tokens: 한 번에 처리할 최대 토큰 수 (Prefill 배치 크기 상한)
            # - max_num_seqs: 동시 처리 시퀀스 수 상한 (KV 캐시 블록 수 결정에 사용)
            # - 내부에서 GPU/NPU 메모리에 KV 캐시 텐서를 사전 할당한다.
            #   (kv_cache[layer][block_id][head][dim] 형태의 4D 텐서 풀)

            # Capture optimization graphs (only on rank 0)
            if self.rank == 0:
                # [한국어] CUDA Graph 캡처를 Rank 0에서만 수행하는 이유:
                # CUDA Graph는 Decode 단계(batch_size=1..N, 단일 토큰)의 GPU 연산 시퀀스를
                # 한 번 녹화(capture)한 뒤, 이후 매 decode step에서 replay만 실행한다.
                # - Prefill은 시퀀스 길이가 가변적이어서 CUDA Graph가 적용되지 않는다.
                # - Rank>0도 동일한 forward를 실행하지만, Rank 0의 그래프 replay가
                #   all-reduce 집합 통신을 통해 Rank>0의 연산을 암묵적으로 트리거한다.
                # - Rank>0에서 별도로 캡처하면 그래프가 중복되고 메모리 낭비가 생긴다.
                # config.enforce_eager==True이면 capture_device_graphs 내부에서 no-op 처리된다.
                self.inference_executor.capture_device_graphs(self.config.max_num_seqs)

            logger.info("Rank %d: ModelRunner initialization completed", self.rank)

        except Exception as e:
            logger.error("Rank %d: ModelRunner initialization failed: %s", self.rank, e)
            self.exit()
            # [한국어] 초기화 실패 시 이미 생성된 자원을 정리한 뒤 예외를 재발생시킨다.
            # exit()는 InferenceExecutor → DistributedManager → ModelManager 순으로 정리한다.
            raise

    def _worker_loop(self) -> None:
        """Main event loop for worker processes.

        Worker processes (rank > 0) wait for commands from the main process
        via distributed communication, execute them, and continue until
        receiving 'exit'.
        """
        # [한국어]
        # _worker_loop - Rank>0 worker 프로세스의 메인 이벤트 루프.
        #
        # @return: 없음. "exit" 명령 수신 또는 예외 발생 시에만 반환한다.
        #
        # 동작 흐름:
        #   1. distributed_manager.broadcast_data(None, src=0) 호출로 수신 대기.
        #      worker는 None을 넘겨 "나는 수신자"임을 알리고,
        #      src=0의 Rank 0이 broadcast_data(cmd) 로 보낸 (method_name, args, kwargs) 튜플을 수신한다.
        #   2. 수신한 cmd의 형식 검사: list 또는 tuple, 길이 3 (method_name, args, kwargs).
        #   3. method_name == "exit"이면 루프 탈출 → finally에서 self.exit() 호출.
        #   4. 그 외: getattr(self, method_name)(*args, **kwargs) 로 로컬 실행.
        #      예: method_name="run", args=(sequences, True) → self.run(sequences, True)
        #      worker의 run() 반환값은 버려진다 (caller가 없으므로).
        #
        # broadcast_data 수신 메커니즘:
        #   Rank 0: broadcast_data((method_name, args, kwargs), src=0) → pickle 직렬화 후 브로드캐스트
        #   Rank>0: broadcast_data(None, src=0) → src=0에서 온 데이터로 대체된 값 반환
        #   두 rank는 반드시 쌍으로 broadcast_data()를 호출해야 한다
        #   (한쪽이 호출하지 않으면 NCCL/HCCL 집합 통신이 데드락에 걸린다).
        #
        # 에러 처리:
        #   - 잘못된 cmd 형식: 에러 로그 후 continue → 다음 명령 대기.
        #   - 메서드 실행 중 예외: 에러 로그 후 continue → crash하지 않고 다음 명령 대기.
        #   - KeyboardInterrupt: 루프 탈출 후 finally에서 exit() 실행.
        #   - 기타 예외: 루프 탈출 후 finally에서 exit() 실행.
        #
        # 실행 컨텍스트: Rank>0 spawn 프로세스. 단일 스레드, 재진입 없음.
        # 호출 체인:
        #   ModelRunner.__init__() → [이 함수] → distributed_manager.broadcast_data(None)
        #                                       → getattr(self, method_name)()
        logger.info("Rank %d: Starting worker loop", self.rank)

        try:
            while True:
                # Receive command from rank 0 via broadcast
                cmd = self.distributed_manager.broadcast_data(None, src=0)
                # [한국어] broadcast_data(None, src=0):
                # - 이 worker는 None을 넘긴다 → "수신 측"임을 나타내는 더미 값.
                # - src=0, 즉 Rank 0이 보낸 데이터가 모든 rank로 전파된다.
                # - 반환값 cmd: Rank 0이 call()에서 보낸 (method_name, args, kwargs) 튜플.
                # - 내부적으로: (1) size 텐서 브로드캐스트 → (2) 데이터 텐서 브로드캐스트
                #               → (3) pickle.loads()로 역직렬화하여 파이썬 객체 복원.
                # - 이 호출은 Rank 0이 대응하는 broadcast_data()를 보낼 때까지 블록된다.

                # Validate command format
                if not isinstance(cmd, list | tuple) or len(cmd) != 3:
                    # [한국어] 예상치 못한 형식의 명령이 수신된 경우.
                    # 프로토콜 위반 — 에러를 로그하고 다음 명령을 기다린다.
                    # crash하지 않는 이유: 단일 잘못된 메시지로 worker가 멈추면
                    # Rank 0의 broadcast_data()가 데드락에 걸릴 수 있다.
                    logger.error("Rank %d: Invalid command format: %s", self.rank, cmd)
                    continue

                method_name, args, kwargs = cmd
                # [한국어] 튜플 언팩:
                # - method_name: str — 호출할 self의 메서드 이름 (예: "run", "exit")
                # - args: tuple — 위치 인수
                # - kwargs: dict — 키워드 인수

                if method_name == "exit":
                    # [한국어] "exit" 명령: worker 루프를 정상 종료한다.
                    # Rank 0의 exit()가 call("exit") 대신 직접 broadcast를 통해 이 값을 보낸다.
                    # break 후 finally 블록에서 self.exit()가 호출되어 자원 정리가 된다.
                    logger.info("Rank %d: Received exit command", self.rank)
                    break

                # Execute command locally
                if hasattr(self, method_name):
                    # [한국어] 알려진 메서드: 동적으로 가져와 실행한다.
                    try:
                        method = getattr(self, method_name)
                        # [한국어] getattr: 문자열 이름으로 self의 메서드 참조를 가져온다.
                        # 주로 "run"이 전달되어 self.run(sequences, is_prefill)이 호출된다.
                        method(*args, **kwargs)
                        # [한국어] worker는 반환값을 버린다. run()이 next_tokens를 반환해도
                        # caller가 없으므로 의미가 없다. rank 0에서만 반환값을 사용한다.
                    except Exception as e:
                        logger.error(
                            "Rank %d: Error executing %s: %s", self.rank, method_name, e
                        )
                        # Continue processing next command instead of crashing
                        # [한국어] 실행 중 예외가 발생해도 worker를 중단하지 않는다.
                        # 이유: 단일 배치 실패가 전체 추론 세션을 종료시키지 않도록.
                        # 단, Rank 0과 Rank>0이 서로 다른 실행 경로에 있으면
                        # all-reduce 등에서 데드락이 발생할 수 있다는 주의가 필요하다.
                else:
                    logger.error(
                        "Rank %d: Unknown method received: %s", self.rank, method_name
                    )
                    # Notify rank 0 about the error if needed
                    # [한국어] 정의되지 않은 메서드가 들어온 경우 — 에러 로그 후 다음 명령 대기.

        except KeyboardInterrupt:
            # [한국어] Ctrl+C 등으로 사용자가 프로세스를 중단한 경우.
            logger.info("Rank %d: Worker interrupted", self.rank)
        except Exception as e:
            # [한국어] broadcast_data() 자체의 실패 등 복구 불가한 예외.
            logger.error("Rank %d: Worker error: %s", self.rank, e, exc_info=True)
        finally:
            # [한국어] 루프 탈출 후 반드시 자원을 정리한다.
            # break("exit" 수신), KeyboardInterrupt, 예외 모두 이 블록을 통과한다.
            logger.info("Rank %d: Worker exiting", self.rank)
            self.exit()

    def call(self, method_name: str, *args: Any, **kwargs: Any) -> Any:
        """Call a method, handling distributed IPC if needed.

        For main process: broadcasts command to workers if distributed,
        then executes locally. For worker processes: executes command
        received via IPC.

        Args:
            method_name: Name of method to call.
            *args: Arguments for the method.
            **kwargs: Keyword arguments for the method.

        Returns:
            Return value of the called method.
        """
        # [한국어]
        # call - Rank 0의 공개 명령 인터페이스: worker에 broadcast 후 로컬 실행.
        #
        # @method_name: 호출할 메서드 이름 (예: "run"). _worker_loop()에서 수신하는 문자열과 동일.
        # @args       : 위치 인수 (예: sequences 리스트, is_prefill 불리언).
        # @kwargs     : 키워드 인수.
        # @return     : 로컬(Rank 0) 메서드의 반환값. worker는 이 함수를 호출하지 않으므로
        #               반환값이 의미 있는 것은 Rank 0뿐이다.
        #               LLMEngine은 call("run", ...) 반환값 = next_tokens를 사용한다.
        #
        # broadcast → 로컬 실행 순서 보장:
        #   1. Rank 0: broadcast_data(cmd) 호출 → NCCL이 모든 rank에 cmd 전송.
        #   2. 동시에 Rank>0은 _worker_loop()의 broadcast_data(None) 수신 대기 중.
        #   3. 모든 rank가 broadcast_data()에서 반환된 후, 각자 cmd를 갖고 로컬 실행.
        #   4. Rank 0만 반환값을 상위(LLMEngine)에 전달하고, Rank>0은 반환값을 버린다.
        #
        # 반환값을 Rank 0만 사용하는 이유:
        #   - run()의 next_tokens: 샘플링은 rank 0에서만 수행 (logits는 모든 rank가 계산).
        #     RowParallelLinear의 all-reduce로 logits는 이미 모든 rank에 동일하지만,
        #     샘플링 결과를 broadcast할 필요 없이 rank 0에서만 추출한다.
        #   - LLMEngine은 None을 체크하여 worker 반환값을 무시한다.
        #
        # 실행 컨텍스트: Rank 0 메인 프로세스. LLMEngine.step()에서 호출된다.
        # 호출 체인:
        #   LLMEngine.step() → [이 함수] → distributed_manager.broadcast_data(cmd) [분산 시]
        #                               → self.run() / self.exit() 등 로컬 실행

        # Broadcast command to workers if in distributed mode
        if self.world_size > 1 and self.rank == 0:
            # [한국어] 분산 모드(world_size>1)이고 자신이 Rank 0인 경우에만 broadcast 실행.
            # Rank>0은 이미 _worker_loop()에서 대기 중이므로 call()이 호출되지 않는다.
            cmd = (method_name, args, kwargs)
            # [한국어] (method_name, args, kwargs) 튜플 패킹:
            # _worker_loop()에서 method_name, args, kwargs = cmd 로 언팩된다.
            self.distributed_manager.broadcast_data(cmd)
            # [한국어] broadcast_data(cmd, src=0 기본):
            # - cmd를 pickle.dumps()로 직렬화 → 크기 텐서 broadcast → 데이터 텐서 broadcast.
            # - Rank>0의 broadcast_data(None)이 이 데이터를 수신하여 cmd를 복원한다.
            # - 이 호출이 완료되면 모든 rank가 cmd를 가진 상태가 된다.

        # Execute locally
        if not hasattr(self, method_name):
            # [한국어] 존재하지 않는 메서드 이름이 전달된 경우 명시적 오류.
            # 이미 broadcast가 완료된 후이므로 worker들은 해당 메서드 실행 중 에러가 날 수 있다.
            raise AttributeError(f"ModelRunner has no method '{method_name}'")

        method = getattr(self, method_name)
        # [한국어] 문자열 이름으로 메서드 참조 획득. 주로 self.run이 반환된다.
        return method(*args, **kwargs)
        # [한국어] 로컬 실행 후 반환값을 상위에 전달한다.
        # Rank 0이면 next_tokens (list[int])가 반환되어 LLMEngine이 사용한다.

    def run(self, sequences: list[Sequence], is_prefill: bool) -> list[int] | None:
        """Execute inference on a batch of sequences.

        Prepares input tensors, runs the model, samples tokens, and updates
        sequence state. For distributed inference, all ranks participate
        in computation but only rank 0 returns tokens.

        Args:
            sequences: Sequences to process.
            is_prefill: Whether this is prefill (True) or decode (False) phase.

        Returns:
            List of sampled token IDs for each sequence (only on rank 0).
            Returns None for worker processes (rank > 0).
        """
        # [한국어]
        # run - 실제 모델 추론 실행 진입점: InferenceExecutor에 배치를 위임한다.
        #
        # @sequences : 이번 배치에서 처리할 Sequence 객체 리스트.
        #              각 Sequence는 token_ids, block_table, status 등 상태 포함.
        # @is_prefill: True이면 Prefill 단계 (프롬프트 전체 처리, KV 캐시 저장).
        #              False이면 Decode 단계 (단일 토큰 생성, KV 캐시 재사용).
        # @return    : Rank 0 — 각 시퀀스의 다음 토큰 ID 리스트 (list[int]).
        #              Rank>0 — None. (worker의 반환값은 버려짐)
        #
        # 두 단계의 차이:
        #   Prefill: 입력 텐서 형상 = (total_prompt_tokens,), 모든 시퀀스의 프롬프트 연결.
        #            flash_attn_varlen_func 사용 (가변 길이 시퀀스 처리).
        #   Decode : 입력 텐서 형상 = (num_seqs, 1), 각 시퀀스에서 단일 토큰.
        #            flash_attn_with_kvcache 사용 (기존 KV 캐시 재사용).
        #
        # 모든 rank가 동일한 forward를 실행하지만, 반환값은 Rank 0만 의미 있다:
        # - RowParallelLinear의 all-reduce로 각 레이어 출력이 모든 rank에 동일.
        # - 최종 logits: LMHead는 Rank 0에서 완전한 어휘 크기 로짓을 계산.
        #   (ColumnParallel LMHead이면 all-gather 후 Rank 0에 집결)
        # - Sampler: Rank 0에서만 multinomial 샘플링 수행 → next_tokens 결정.
        # - Rank>0: forward는 동일하게 수행하지만 샘플링 없이 None 반환.
        #
        # 실행 컨텍스트: 모든 rank (Rank 0은 call()을 통해, Rank>0은 _worker_loop()를 통해).
        # 호출 체인:
        #   ModelRunner.call("run", seqs, is_prefill) → [이 함수]
        #   → InferenceExecutor.execute_batch(sequences, is_prefill)
        #   → (내부) prepare_prefill/decode → model.forward → Sampler.forward

        if self.inference_executor is None:
            # [한국어] _initialize()가 실패했거나 exit() 후 호출된 경우.
            # 방어적 검사 — 정상 흐름에서는 None일 수 없다.
            raise RuntimeError("Inference executor not initialized")

        # Execute inference batch - all ranks participate
        logits, next_tokens = self.inference_executor.execute_batch(
            sequences, is_prefill
        )
        # [한국어] InferenceExecutor.execute_batch():
        # - 내부적으로 Context(contextvars)에 is_prefill, slot_mapping, block_tables,
        #   cu_seqlens 등을 설정한 뒤 model.forward()를 호출한다.
        # - Attention 레이어가 Context를 읽어 Prefill/Decode 분기를 선택한다.
        # - logits: shape (num_seqs, vocab_size) — 각 시퀀스의 다음 토큰 로짓.
        # - next_tokens: list[int] — Sampler가 logits에서 샘플링한 토큰 ID.
        #   (Rank>0에서는 Sampler가 None을 반환하거나 동일 값을 반환할 수 있다)

        # Only rank 0 returns tokens
        if self.rank == 0:
            # [한국어] Rank 0: 샘플링된 토큰을 반환 → LLMEngine.postprocess()에서
            # 각 Sequence에 토큰을 추가하고 완료 여부를 판정한다.
            return next_tokens
        return None
        # [한국어] Rank>0: None을 반환한다.
        # _worker_loop()에서 반환값을 사용하지 않으므로 None은 그냥 버려진다.

    def exit(self) -> None:
        """Cleanup model runner resources.

        This method performs ordered cleanup:
        1. Cleans up inference executor
        2. Cleans up distributed manager
        3. Cleans up model manager
        """
        # [한국어]
        # exit - ModelRunner 자원 정리: 의존성 역방향으로 3단계 cleanup 실행.
        #
        # @return: 없음.
        #
        # 정리 순서 (초기화의 역순):
        #   1. InferenceExecutor.cleanup(): CUDA Graph 해제, KV 캐시 텐서 해제, CUDA 스트림 동기화.
        #      반드시 먼저 정리해야 한다. 아직 실행 중인 forward가 있으면 에러 발생.
        #   2. DistributedManager.cleanup(): dist.barrier() → dist.destroy_process_group().
        #      InferenceExecutor 정리 후에 barrier를 불러야 모든 rank가 안전하게 동기화됨.
        #   3. ModelManager.cleanup(): 모델 가중치 메모리 해제 (del model, torch.cuda.empty_cache 등).
        #      분산 통신이 끝난 후에 가중치를 해제해야 한다.
        #
        # 에러 처리:
        #   각 단계에서 예외가 발생해도 다음 단계를 계속 실행한다.
        #   모든 단계 완료 후 에러가 있었으면 경고 로그로 집계한다.
        #   이유: 한 단계의 실패가 나머지 자원 해제를 막으면 메모리 누수가 발생하므로.
        #
        # 호출자:
        #   1. _worker_loop() finally 블록: worker 루프 종료 시.
        #   2. _initialize() except 블록: 초기화 실패 시.
        #   3. LLMEngine.shutdown(): 정상 종료 시 Rank 0을 통해 호출.
        #
        # 실행 컨텍스트: 모든 rank (각자 독립적으로 호출).
        # 호출 체인:
        #   [이 함수] → InferenceExecutor.cleanup()
        #            → DistributedManager.cleanup() (barrier + destroy_process_group)
        #            → ModelManager.cleanup()
        logger.info("Rank %d: Cleaning up ModelRunner...", self.rank)

        errors: list[str] = []
        # [한국어] 각 단계의 에러 메시지를 수집하여 마지막에 한 번에 로그한다.

        # Step 1: Cleanup inference executor
        if self.inference_executor is not None:
            # [한국어] None 체크: _initialize()가 InferenceExecutor 생성 전에 실패했다면
            # self.inference_executor는 None이므로 건너뛴다.
            try:
                self.inference_executor.cleanup()
                # [한국어] CUDA Graph 캡처 해제, KV 캐시 GPU 메모리 해제,
                # 실행 중인 CUDA 스트림 완료 대기 등.
            except Exception as e:
                errors.append(f"Failed to cleanup inference executor: {e}")
            finally:
                self.inference_executor = None
                # [한국어] 예외 발생 여부와 무관하게 참조를 None으로 설정하여
                # 이중 cleanup 방지 및 GC가 메모리를 회수할 수 있도록 한다.

        # Step 2: Cleanup distributed manager
        try:
            self.distributed_manager.cleanup()
            # [한국어] DistributedManager.cleanup():
            # - dist.barrier(): 모든 rank가 이 시점에 도달할 때까지 대기.
            #   (한 rank가 먼저 destroy하면 다른 rank의 통신이 끊길 수 있음)
            # - dist.destroy_process_group(): NCCL/HCCL 통신 컨텍스트 해제.
        except Exception as e:
            errors.append(f"Failed to cleanup distributed manager: {e}")

        # Step 3: Cleanup model manager
        try:
            self.model_manager.cleanup()
            # [한국어] ModelManager.cleanup():
            # - 모델 가중치 텐서 메모리 해제 (del self.model)
            # - torch.cuda.empty_cache() 또는 torch.npu.empty_cache()로 캐시 반환
        except Exception as e:
            errors.append(f"Failed to cleanup model manager: {e}")

        if errors:
            # [한국어] 하나 이상의 단계에서 에러가 발생한 경우: warning 레벨로 집계 로그.
            # error가 아닌 warning을 쓰는 이유: 이미 cleanup 중이므로 크래시할 필요가 없다.
            logger.warning(
                "Rank %d: Cleanup completed with errors: %s", self.rank, errors
            )
        else:
            # [한국어] 모든 단계가 정상 완료된 경우.
            logger.info("Rank %d: ModelRunner cleanup completed", self.rank)
