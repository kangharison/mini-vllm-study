"""Distributed Manager module for handling distributed inference coordination.

This module provides the DistributedManager class which handles:
- Multi-process coordination
- Shared memory management (optional, for high-performance IPC)
- Distributed communication setup using PyTorch distributed backend
- Synchronization between processes
- Data broadcast and gather operations
"""

# [한국어 설명] 분산 추론 조율자 (distributed_manager.py)
#
# === 파일의 역할 ===
# DistributedManager는 텐서 병렬(Tensor Parallelism) 추론에서 멀티프로세스 간의
# 통신 인프라를 전담하는 클래스다. torch.distributed의 프로세스 그룹 초기화,
# 집합 통신(broadcast, barrier), 그리고 ModelRunner → worker 간 명령 전달을 위한
# pickle 직렬화 IPC 프로토콜을 구현한다. GPU(NCCL), NPU Ascend(HCCL), 기타(Gloo) 세
# 백엔드를 단일 인터페이스로 추상화하여 상위 계층이 백엔드를 몰라도 사용할 수 있게 한다.
#
# === 전체 아키텍처에서의 위치 ===
# 호출 체인(위에서 아래로):
#   ModelRunner.__init__() → DistributedManager.__init__() + initialize()
#   ModelRunner.call()     → DistributedManager.broadcast_data(cmd)   [Rank 0: 명령 송신]
#   _worker_loop()         → DistributedManager.broadcast_data(None)  [Rank>0: 명령 수신]
#   ModelRunner.__init__() → DistributedManager.synchronize()         [초기화 barrier]
#   ModelRunner.exit()     → DistributedManager.cleanup()
#
# 호출받는 계층:
#   모델 레이어(ColumnParallelLinear, RowParallelLinear)는 직접 dist.all_reduce/all_gather를
#   호출하므로 DistributedManager를 통하지 않는다. DistributedManager는 엔진 계층의
#   IPC(명령 전달)와 동기화(barrier)만 담당한다.
#
# 실행 컨텍스트: 모든 rank의 메인 스레드(각 프로세스당 1개 스레드). 멀티스레드 재진입 없음.
#
# === 타 모듈과의 연결 ===
# 의존(사용):
#   - torch.distributed (dist): init_process_group, broadcast, barrier, all_reduce,
#     destroy_process_group 등 집합 통신 API.
#   - minivllm.utils.device.get_distributed_backend(): 환경변수/디바이스 타입으로
#     백엔드 문자열("nccl"/"hccl"/"gloo") 자동 결정.
#   - pickle: broadcast_data()에서 파이썬 객체 직렬화/역직렬화.
#   - Config (minivllm/config.py): tensor_parallel_size(world_size) 참조.
# 의존받음(호출자):
#   - ModelRunner (minivllm/engine/model_runner.py): 유일한 사용자.
#
# 데이터 흐름:
#   Rank 0의 파이썬 객체(cmd 튜플) → pickle.dumps() → torch.uint8 텐서 → NCCL/HCCL broadcast
#   → 모든 rank의 torch.uint8 텐서 → pickle.loads() → 파이썬 객체 복원
#
# === 주요 함수/구조체 요약 ===
# initialize()                : 분산 백엔드를 조건부로 초기화. world_size==1이면 no-op.
# _setup_distributed_backend(): dist.init_process_group() 호출 + HCCL 오류코드 7 처리.
# _validate_setup()           : all_reduce 통신 테스트로 백엔드 정상 동작 검증.
# _move_to_device()           : 백엔드별 텐서 디바이스 이동 (cuda/npu/xpu).
# synchronize()               : dist.barrier()로 모든 rank 동기화.
# broadcast_data()            : pickle 직렬화 → 크기 broadcast → 데이터 broadcast → 역직렬화.
# cleanup()                   : barrier → destroy_process_group 순서로 분산 자원 해제.

import pickle  # [한국어] broadcast_data()에서 파이썬 객체를 바이트열로 직렬화/역직렬화.
               # torch.distributed는 텐서만 전송하므로 임의 파이썬 객체는 pickle이 필요.
from multiprocessing.synchronize import Event  # [한국어] 타입 힌트용. IPC 이벤트 참조 보관에 사용.
from typing import Any  # [한국어] broadcast_data()의 data 파라미터/반환 타입 힌트용.

import torch  # [한국어] 텐서 생성(torch.tensor, torch.empty, torch.frombuffer)에 필요.
import torch.distributed as dist  # [한국어] init_process_group, broadcast, barrier,
                                  # all_reduce, destroy_process_group 등 집합 통신 API.

from minivllm.config import Config  # [한국어] tensor_parallel_size(world_size) 참조.
from minivllm.utils.device import get_distributed_backend  # [한국어] 환경변수/디바이스 타입으로
                                                           # 백엔드 문자열 자동 결정 헬퍼.
from minivllm.utils.logger_utils import get_logger  # [한국어] 프로젝트 공통 로거 팩토리.

logger = get_logger(__name__)  # [한국어] 이 모듈 전용 로거 — __name__ = "minivllm.engine.distributed_manager"

__all__ = ["DistributedManager"]  # [한국어] 공개 API: 외부에서 DistributedManager만 임포트 가능.


class DistributedManager:
    """Manages distributed inference coordination and communication.

    This class handles all aspects of distributed inference including
    process coordination, distributed backend initialization, and
    inter-process communication via PyTorch distributed.

    Attributes:
        config: Engine configuration.
        rank: Current process rank (0 = main process).
        world_size: Total number of processes.
        backend: Distributed backend being used.
        events: Synchronization events.
        is_distributed: Whether running in distributed mode.
    """

    # [한국어] DistributedManager: 분산 추론 통신 인프라 캡슐화 클래스.
    # torch.distributed 프로세스 그룹을 관리하고, ModelRunner의 명령 IPC를
    # pickle → uint8 텐서 → broadcast 방식으로 구현한다.

    def __init__(
        self,
        config: Config,
        rank: int,
        events: Event | list[Event] | None = None,
    ) -> None:
        """Initialize the distributed manager.

        Args:
            config: Engine configuration.
            rank: Process rank in distributed setup.
            events: Synchronization events for coordination.
        """
        # [한국어]
        # __init__ - DistributedManager 생성자: 필드 초기화만 수행. 실제 통신 초기화는 initialize()에서.
        #
        # @config: 전역 설정 — tensor_parallel_size로 world_size 결정.
        # @rank  : 이 프로세스의 rank 번호 (0=메인, 1..N-1=worker).
        # @events: IPC 동기화 이벤트. 현재 구현에서는 참조만 보관하며 broadcast_data()가 주 IPC.
        #
        # 실행 컨텍스트: 모든 rank의 ModelRunner.__init__()에서 호출.
        # 호출 체인:
        #   ModelRunner.__init__() → [이 함수] (단순 필드 초기화, 부작용 없음)

        self.config = config  # [한국어] 설정 참조 보관 — initialize() 등에서 추가 참조 가능성.
        self.rank = rank  # [한국어] 이 인스턴스가 속한 프로세스의 rank. 0이면 메인 프로세스.
        self.world_size = config.tensor_parallel_size  # [한국어] 전체 프로세스 수 = TP 크기.
                                                       # 1이면 단일 프로세스(is_distributed=False).
        self.backend: str | None = None  # [한국어] 결정된 분산 백엔드 이름.
                                         # "nccl"(CUDA), "hccl"(NPU), "gloo"(기타/CPU 폴백).
                                         # initialize() 이전에는 None.
        self.events = events  # [한국어] 멀티프로세스 동기화 이벤트. 현재는 참조만 보관.
                              # 향후 공유 메모리 IPC 확장 시 사용될 수 있다.
        self.is_distributed = self.world_size > 1  # [한국어] True이면 분산 모드.
                                                    # world_size==1이면 단일 프로세스 — 모든 분산 코드가 no-op.
        self._initialized = False  # [한국어] initialize() 완료 플래그.
                                   # 중복 초기화 방지용 (initialize()의 맨 처음에 체크).

        logger.debug(
            f"DistributedManager created with rank {rank}, world_size {self.world_size}"
        )

    def initialize(self) -> None:
        """Initialize distributed communication if needed."""
        # [한국어]
        # initialize - 분산 통신 백엔드를 조건부로 초기화한다.
        #
        # @return: 없음. 실패 시 RuntimeError 발생 (caller인 ModelRunner._initialize()가 catch).
        #
        # 동작 흐름:
        #   1. 이미 초기화됐으면 즉시 반환 (멱등성 보장).
        #   2. world_size==1이면 단일 프로세스 — 분산 초기화 불필요, 플래그만 설정 후 반환.
        #   3. world_size>1이면:
        #      (a) _setup_distributed_backend(): 백엔드 결정 → 디바이스 설정 → init_process_group().
        #      (b) _validate_setup(): all_reduce 통신 테스트로 정상 동작 검증.
        #   4. _initialized = True 설정.
        #
        # 실행 컨텍스트: 모든 rank의 ModelRunner._initialize()에서 호출.
        #   - 모든 rank가 동일한 타임라인으로 init_process_group()을 호출해야 한다.
        #   - 한 rank가 먼저 도달하면 NCCL이 나머지 rank를 기다린다 (집합 통신 특성).
        # 호출 체인:
        #   ModelRunner._initialize() → [이 함수] → _setup_distributed_backend()
        #                                          → _validate_setup()
        if self._initialized:
            # [한국어] 이미 초기화된 경우 즉시 반환. 두 번 호출해도 안전하다.
            return

        if not self.is_distributed:
            # [한국어] 단일 프로세스 모드: torch.distributed 없이 모든 연산을 로컬에서만 수행.
            # 모든 broadcast_data(), synchronize() 호출이 no-op이 된다.
            logger.debug("Running in single-process mode")
            self._initialized = True
            return

        self._setup_distributed_backend()
        # [한국어] 백엔드 결정 + 디바이스 설정 + dist.init_process_group() 실행.
        # 성공하면 모든 rank에 통신 채널이 열린 상태가 된다.

        self._validate_setup()
        # [한국어] all_reduce 통신 테스트: sum(0..world_size-1) 값 검증.
        # 백엔드가 정상 동작하지 않으면 여기서 RuntimeError 발생.

        self._initialized = True
        logger.info(
            f"Distributed manager initialized. "
            f"Rank: {self.rank}, World size: {self.world_size}, "
            f"Backend: {self.backend}"
        )

    def _setup_distributed_backend(self) -> None:
        """Setup the distributed communication backend."""
        # [한국어]
        # _setup_distributed_backend - 분산 통신 백엔드를 결정하고 프로세스 그룹을 초기화한다.
        #
        # @return: 없음. 실패 시 RuntimeError 발생.
        #
        # 동작 흐름:
        #   1. get_distributed_backend(): 환경변수(MINIVLLM_TP_BACKEND) 또는 디바이스 타입으로
        #      백엔드 결정 — CUDA→nccl, NPU Ascend→hccl, 기타→gloo.
        #   2. 이미 dist.is_initialized()이면 건너뛴다 (다른 경로에서 이미 초기화된 경우).
        #   3. 디바이스 설정: HCCL/NCCL은 각 rank가 사용할 디바이스를 미리 설정해야 한다.
        #      - NCCL: torch.cuda.set_device(rank) — rank 번호 = GPU 번호.
        #      - HCCL: torch.npu.set_device(rank) — Ascend NPU 번호.
        #   4. dist.init_process_group(backend, rank, world_size):
        #      - 모든 rank가 동시에 이 함수를 호출해야 완료됨 (집합 초기화).
        #      - 내부적으로 마스터(rank 0)와 나머지 rank가 랑데뷰(rendezvous)한다.
        #
        # HCCL 오류코드 7 처리:
        #   Ascend NPU의 HCCL 백엔드는 포트 16666을 사용한다.
        #   이전 세션이 정상 종료되지 않아 포트가 여전히 점유 중이면 init_process_group이 실패한다.
        #   에러 메시지에 "error code is 7"이 포함되면 사용자에게 3가지 해결책을 안내한다:
        #     1. Docker 재시작 또는 30초 대기 (포트 해제 대기).
        #     2. MINIVLLM_TP_BACKEND=gloo 설정 (CPU 기반 통신, 테스트 전용).
        #     3. TP=1 설정 (단일 디바이스, 분산 없음).
        #
        # 실행 컨텍스트: 모든 rank에서 동시 호출 (집합 초기화).
        # 호출 체인:
        #   initialize() → [이 함수] → get_distributed_backend()
        #                            → torch.cuda.set_device() 또는 torch.npu.set_device()
        #                            → dist.init_process_group()
        try:
            self.backend = get_distributed_backend()
            # [한국어] get_distributed_backend() (utils/device.py):
            # - 환경변수 MINIVLLM_TP_BACKEND가 설정되어 있으면 그 값을 우선 사용.
            # - 없으면 현재 디바이스 타입으로 자동 결정:
            #   CUDA → "nccl", Ascend NPU → "hccl", XPU/MPS/MLU/MUSA/CPU → "gloo".
            if not dist.is_initialized():
                # [한국어] 이미 초기화됐으면 건너뛴다. 동일 프로세스에서 두 번 호출되는 상황 방어.
                # Set device before initializing process group (required for HCCL/NCCL)
                if self.backend == "hccl":
                    torch.npu.set_device(self.rank)
                    # [한국어] HCCL(Ascend NPU): init_process_group 이전에 반드시 현재 rank의
                    # NPU 디바이스를 설정해야 한다. rank 번호 = NPU 디바이스 번호.
                    # set_device 없이 init_process_group을 호출하면 HCCL 초기화 오류가 발생한다.
                elif self.backend == "nccl":
                    torch.cuda.set_device(self.rank)
                    # [한국어] NCCL(CUDA GPU): rank 번호 = GPU 번호 (예: rank 0 → cuda:0).
                    # NCCL은 내부적으로 각 rank가 어느 GPU를 사용하는지 알아야
                    # GPU 간 P2P(Peer-to-Peer) NVLink/PCIe 통신 경로를 최적화할 수 있다.
                    # Gloo는 CPU 텐서를 사용하므로 set_device 불필요.
                dist.init_process_group(
                    backend=self.backend, rank=self.rank, world_size=self.world_size
                )
                # [한국어] dist.init_process_group():
                # - backend: "nccl"(GPU), "hccl"(NPU), "gloo"(CPU/범용)
                # - rank: 이 프로세스의 rank 번호
                # - world_size: 전체 프로세스 수
                # - 마스터 주소/포트: 환경변수 MASTER_ADDR, MASTER_PORT로 설정됨.
                #   (LLMEngine 또는 spawn 이전에 설정되어야 함)
                # - 모든 rank가 동시에 이 함수를 호출해야 한다. 한 rank가 늦으면 timeout 발생.
                # - 완료 후 dist.broadcast(), dist.barrier(), dist.all_reduce() 사용 가능.
            logger.debug("Distributed backend setup: %s", self.backend)
        except RuntimeError as e:
            error_msg = str(e)
            if self.backend == "hccl" and "error code is 7" in error_msg:
                # [한국어] HCCL 오류코드 7: Ascend NPU 드라이버 수준의 소켓/포트 점유 에러.
                # 원인: HCCL은 랑데뷰에 포트 16666을 고정 사용한다.
                # 이전 세션(도커 컨테이너/프로세스)이 정상 종료되지 않으면
                # 해당 포트가 TIME_WAIT 또는 CLOSE_WAIT 상태로 남아 재사용 불가.
                # "error code is 7"은 Ascend 드라이버가 반환하는 소켓 에러 코드다.
                # 해결책 3가지를 포함한 상세 에러 메시지로 래핑하여 사용자 안내.
                raise RuntimeError(
                    f"HCCL initialization failed (error code 7 — socket/port error).\n"
                    f"Port 16666 may still be bound from a previous HCCL session.\n"
                    f"This is a driver-level resource issue on Ascend NPU.\n\n"
                    f"Workarounds:\n"
                    f"  1. Use a fresh Docker container or wait ~30s for the port to release\n"
                    f"  2. Set MINIVLLM_TP_BACKEND=gloo for CPU-based TP (testing only)\n"
                    f"  3. Use TP=1 (single-device inference)\n"
                    f"  4. Run: python examples/npu_tp_example.py --tp {self.world_size} (standalone)\n"
                    f"Original error: {e}"
                ) from e
            raise RuntimeError(f"Failed to setup distributed backend: {e}") from e

    def _validate_setup(self) -> None:
        """Validate distributed setup is working correctly."""
        # [한국어]
        # _validate_setup - all_reduce 통신 테스트로 분산 백엔드가 정상 동작하는지 검증한다.
        #
        # @return: 없음. 검증 실패 시 RuntimeError 발생.
        #
        # 테스트 방법:
        #   - 각 rank가 자신의 rank 번호를 값으로 가진 텐서([rank])를 생성.
        #   - all_reduce(SUM): 모든 rank의 값을 합산 → 결과는 0+1+2+...+(world_size-1).
        #   - 예상값 = sum(range(world_size)).
        #   - 오차 1e-6 이내이면 통신 정상.
        #
        # 왜 all_reduce를 테스트하는가:
        #   - broadcast/barrier보다 all_reduce가 통신 경로를 더 철저히 검증한다.
        #   - RowParallelLinear 등 모델 레이어가 all_reduce를 많이 사용하므로
        #     그 전에 정상 동작을 확인해두면 모델 forward에서 발생하는 에러를 예방한다.
        #
        # 실행 컨텍스트: 모든 rank (집합 연산이므로 동시 호출 필요).
        # 호출 체인:
        #   initialize() → _setup_distributed_backend() → [이 함수] → dist.all_reduce()
        if not self.is_distributed:
            # [한국어] 단일 프로세스 모드: 검증 불필요. (is_distributed==False이면 이 함수가
            # 호출되지 않지만, 방어적 체크로 남겨둔다.)
            return

        try:
            # Simple all_reduce test
            tensor = torch.ones(1) * self.rank
            # [한국어] 테스트 텐서: 값 = 자신의 rank 번호 (예: rank 2 → tensor([2.0])).
            # dtype=float32 (기본값). shape=(1,).

            # Move to appropriate device based on backend
            if self.backend in ("nccl", "hccl", "ccl"):
                tensor = self._move_to_device(tensor)
                # [한국어] NCCL/HCCL/CCL은 GPU/NPU/XPU 텐서만 처리할 수 있다.
                # CPU 텐서를 전달하면 백엔드가 거부한다.
                # Gloo는 CPU 텐서도 처리 가능하므로 이동 불필요.

            dist.all_reduce(tensor, op=dist.ReduceOp.SUM)
            # [한국어] all_reduce(SUM): 모든 rank의 tensor 값을 합산하여 모든 rank에 동일하게 배포.
            # 완료 후 tensor.item() == 0+1+2+...+(world_size-1).
            # 이 연산은 집합 통신 — 모든 rank가 동시에 호출해야 완료됨.
            expected = sum(range(self.world_size))
            # [한국어] 예상값: 0+1+...+(world_size-1) = world_size*(world_size-1)//2.
            # 예: world_size=4 → expected=6 (0+1+2+3).

            if abs(tensor.item() - expected) > 1e-6:
                # [한국어] 수치 오차 1e-6 이상이면 통신 오류로 판단.
                # float32 정밀도 내에서 정수의 합은 정확히 계산되어야 하므로
                # 이 조건이 참이면 실제 통신 오류(데이터 손상/누락)가 발생한 것이다.
                raise RuntimeError(
                    f"Distributed test failed: got {tensor.item()}, expected {expected}"
                )

            logger.debug("Distributed communication test passed")
        except Exception as e:
            raise RuntimeError(f"Distributed validation failed: {e}") from e

    def _move_to_device(self, tensor: torch.Tensor) -> torch.Tensor:
        """Move tensor to appropriate device based on backend.

        Args:
            tensor: The tensor to move.

        Returns:
            Tensor on the appropriate device.
        """
        # [한국어]
        # _move_to_device - 백엔드 종류에 따라 텐서를 올바른 디바이스로 이동한다.
        #
        # @tensor: 이동할 텐서 (일반적으로 CPU 텐서 또는 이미 디바이스 텐서).
        # @return: 해당 백엔드의 디바이스로 이동된 텐서.
        #
        # 왜 필요한가:
        #   NCCL, HCCL, CCL은 각각 CUDA GPU, Ascend NPU, Intel GPU에 특화된 집합 통신 라이브러리다.
        #   이들은 자신이 담당하는 하드웨어의 메모리에 있는 텐서만 처리할 수 있다.
        #   CPU 텐서를 전달하면 "Expected tensor on CUDA device" 같은 에러가 발생한다.
        #   Gloo는 범용 백엔드로 CPU 텐서도 처리하므로 이동 불필요.
        #
        # 실행 컨텍스트: broadcast_data(), _validate_setup()에서 필요 시 호출.
        # 호출 체인:
        #   broadcast_data() / _validate_setup() → [이 함수] → tensor.cuda/npu/xpu()
        if self.backend == "nccl":
            return tensor.cuda()
            # [한국어] NCCL(NVIDIA Collective Communication Library): CUDA GPU 전용.
            # tensor.cuda()는 현재 디바이스(torch.cuda.current_device())로 이동.
            # 앞서 torch.cuda.set_device(rank)를 호출했으므로 rank에 해당하는 GPU로 이동.
        elif self.backend == "hccl":
            return tensor.npu()
            # [한국어] HCCL(Huawei Collective Communication Library): Ascend NPU 전용.
            # torch.npu는 torch-npu 패키지로 제공되는 Ascend 전용 확장.
            # torch.npu.set_device(rank)를 이미 호출했으므로 rank에 해당하는 NPU로 이동.
        elif self.backend == "ccl":
            return tensor.xpu()
            # [한국어] CCL(Collective Communication Library): Intel GPU(XPU) 전용.
            # Intel Extension for PyTorch(IPEX)가 제공하는 XPU 디바이스로 이동.
        return tensor
        # [한국어] Gloo 또는 기타 백엔드: CPU 텐서 그대로 반환.
        # Gloo는 CPU 메모리 기반 통신을 하므로 디바이스 이동 불필요.

    def synchronize(self) -> None:
        """Synchronize all processes."""
        # [한국어]
        # synchronize - dist.barrier()로 모든 rank가 이 지점에 도달할 때까지 블록한다.
        #
        # @return: 없음.
        #
        # barrier 동작:
        #   - 가장 빠른 rank가 barrier에 도달하면 가장 느린 rank가 도달할 때까지 대기.
        #   - 모든 rank가 도달하면 동시에 반환.
        #   - 집합 통신이므로 world_size개의 모든 rank가 반드시 호출해야 한다.
        #     한 rank가 호출하지 않으면 나머지가 영원히 대기(데드락).
        #
        # 호출 시점:
        #   - ModelRunner.__init__(): 모든 rank의 _initialize()가 완료된 후.
        #     이 barrier를 빠져나온 다음에 Rank 0이 call()로 명령을 보내기 시작한다.
        #     worker가 아직 _initialize() 중인데 명령이 오면 에러가 발생하므로 필수.
        #
        # 실행 컨텍스트: 모든 rank에서 동시 호출 (집합 연산).
        # 호출 체인:
        #   ModelRunner.__init__() → [이 함수] → dist.barrier()
        if self.is_distributed and dist.is_initialized():
            dist.barrier()
            # [한국어] 모든 rank가 이 지점에 도달할 때까지 블록.
            # 완료 후 모든 rank가 동시에 barrier를 빠져나간다.
            logger.debug("Rank %d: Distributed barrier completed", self.rank)

    def broadcast_data(self, data: Any, src: int = 0) -> Any:
        """Broadcast data from source to all processes.

        Uses pickle for serialization and PyTorch distributed for
        efficient data transfer.

        Args:
            data: Data to broadcast (only valid on src process).
            src: Source rank.

        Returns:
            Broadcasted data (same on all processes).
        """
        # [한국어]
        # broadcast_data - 소스 rank의 파이썬 객체를 모든 rank로 전파한다.
        #
        # @data: 브로드캐스트할 파이썬 객체. src rank에서만 의미 있는 값.
        #        Rank>0(수신자)은 None을 전달한다 (더미 값, 무시됨).
        #        예: (method_name="run", args=(sequences, True), kwargs={})
        # @src : 데이터를 보낼 소스 rank. 기본값 0 (메인 프로세스).
        # @return: 모든 rank에서 동일한 파이썬 객체.
        #          src rank: 원본 data를 그대로 반환.
        #          비-src rank: 역직렬화된 복원 객체 반환.
        #
        # 프로토콜 상세 (5단계):
        #   1. src(rank 0): pickle.dumps(data) → data_bytes (bytes 객체).
        #      비-src: data_size = tensor([0]) 로 더미 초기화.
        #   2. 크기 브로드캐스트:
        #      data_size = tensor([len(data_bytes)]) → 모든 rank로 broadcast.
        #      이유: 수신측이 버퍼를 미리 할당하려면 데이터 크기를 알아야 한다.
        #            torch.distributed.broadcast()는 동일한 크기의 텐서를 요구하므로
        #            먼저 크기(고정 1개 원소 텐서)를 공유한 뒤 실제 데이터를 전송한다.
        #   3. 버퍼 준비:
        #      src(rank 0): torch.frombuffer(data_bytes, dtype=torch.uint8).clone()
        #                   → data_bytes의 내용을 uint8 텐서로 래핑.
        #                   .clone() 이유: frombuffer는 data_bytes의 메모리를 공유하므로
        #                   broadcast 중 data_bytes가 GC되면 데이터 손상 위험.
        #                   clone()으로 독립 복사본을 만들어 GC로부터 보호.
        #      비-src: torch.empty(data_bytes_len, dtype=torch.uint8) → 수신 버퍼.
        #   4. 데이터 브로드캐스트:
        #      data_tensor → 모든 rank로 broadcast.
        #      src: 자신의 data_tensor를 다른 rank에 전송.
        #      비-src: 빈 텐서가 src의 데이터로 채워진다.
        #   5. 역직렬화:
        #      비-src만 수행: pickle.loads(data_tensor.cpu().numpy().tobytes())
        #      .cpu(): NCCL/HCCL broadcast 후 텐서는 GPU/NPU에 있음 → CPU로 이동.
        #      .numpy(): torch → numpy (zero-copy 가능).
        #      .tobytes(): numpy → bytes → pickle.loads()로 파이썬 객체 복원.
        #
        # 실행 컨텍스트: 모든 rank에서 쌍으로 호출해야 한다.
        #   Rank 0: broadcast_data(cmd) 호출.
        #   Rank>0: broadcast_data(None) 호출.
        #   쌍이 맞지 않으면 NCCL/HCCL 집합 통신 데드락 발생.
        # 호출 체인:
        #   ModelRunner.call() [Rank 0] → [이 함수] (송신)
        #   ModelRunner._worker_loop() [Rank>0] → [이 함수] (수신)
        if not self.is_distributed:
            # [한국어] 단일 프로세스 모드: 데이터를 그대로 반환.
            # broadcast 자체가 의미 없으므로 직렬화/통신 없이 data를 반환한다.
            return data

        try:
            # Serialize data on source
            if self.rank == src:
                data_bytes = pickle.dumps(data)
                # [한국어] pickle.dumps(): 파이썬 객체를 bytes로 직렬화.
                # 임의의 파이썬 객체(리스트, 튜플, Sequence 인스턴스 포함)를 처리 가능.
                # Sequence 클래스는 __getstate__/__setstate__로 IPC 비용을 줄이도록 최적화됨.
                data_size = torch.tensor([len(data_bytes)], dtype=torch.long)
                # [한국어] data_size: 직렬화된 바이트 수를 담는 1-원소 int64 텐서.
                # 비-src rank가 수신 버퍼 크기를 알 수 있도록 먼저 broadcast된다.
            else:
                data_size = torch.tensor([0], dtype=torch.long)
                # [한국어] 비-src rank: 더미 0으로 초기화. broadcast 후 src의 값으로 덮어쓰인다.

            # Move to appropriate device and broadcast size
            data_size = self._move_to_device(data_size)
            # [한국어] NCCL/HCCL은 GPU/NPU 텐서만 broadcast 가능하므로 디바이스로 이동.
            dist.broadcast(data_size, src=src)
            # [한국어] dist.broadcast(tensor, src=src):
            # - src rank의 data_size 값이 모든 rank로 전파된다.
            # - 완료 후 모든 rank에서 data_size == tensor([len(data_bytes)]).
            # - shape/dtype이 모든 rank에서 동일해야 하므로 위에서 동일한 스펙으로 생성함.

            # Prepare buffer
            if self.rank != src:
                data_bytes_len = int(data_size.item())
                # [한국어] 수신 버퍼 크기 = 방금 broadcast로 받은 직렬화 바이트 수.
                # .item(): GPU/NPU 텐서에서 파이썬 스칼라로 추출.
                data_tensor = torch.empty(data_bytes_len, dtype=torch.uint8)
                # [한국어] 수신 버퍼: uint8(바이트) 텐서, 크기 = data_bytes_len.
                # 내용은 garbage — 다음 broadcast로 src의 데이터가 채워진다.
            else:
                data_tensor = torch.frombuffer(data_bytes, dtype=torch.uint8).clone()
                # [한국어] torch.frombuffer(data_bytes, dtype=torch.uint8):
                # - data_bytes(bytes 객체)의 메모리를 직접 참조하는 uint8 텐서 생성 (zero-copy).
                # - 텐서 원소 수 = len(data_bytes).
                # .clone() 필수:
                # - frombuffer는 data_bytes의 원본 메모리를 공유하므로, data_bytes가
                #   함수 범위를 벗어나 GC에 의해 해제되면 텐서가 댕글링 포인터가 된다.
                # - clone()으로 독립된 메모리 복사본을 만들어 GC 영향을 차단한다.
                # - 이후 broadcast 중에도 안전하게 메모리가 유지된다.

            # Move to device and broadcast data
            data_tensor = self._move_to_device(data_tensor)
            # [한국어] NCCL/HCCL broadcast를 위해 텐서를 GPU/NPU로 이동.
            # src: 직렬화된 데이터가 담긴 uint8 텐서를 GPU로.
            # 비-src: 빈 수신 버퍼를 GPU로 (broadcast 후 채워질 준비).
            dist.broadcast(data_tensor, src=src)
            # [한국어] dist.broadcast(data_tensor, src=src):
            # - src rank의 data_tensor(직렬화된 객체)가 모든 rank로 전파된다.
            # - 완료 후 모든 rank의 data_tensor가 동일한 바이트열을 담는다.

            # Deserialize on non-source processes
            if self.rank != src:
                data = pickle.loads(data_tensor.cpu().numpy().tobytes())
                # [한국어] 비-src rank만 역직렬화를 수행한다.
                # src rank는 이미 원본 data를 갖고 있으므로 역직렬화 불필요.
                # 단계별 설명:
                # - data_tensor.cpu(): GPU/NPU → CPU 이동 (pickle.loads는 CPU 메모리 필요).
                # - .numpy(): torch.Tensor → numpy.ndarray (가능하면 zero-copy).
                # - .tobytes(): numpy.ndarray → bytes (pickle이 읽을 수 있는 형태).
                # - pickle.loads(): bytes → 파이썬 객체 복원.
                #   복원된 객체는 src에서 dumps()한 원본 파이썬 객체와 동일.

            return data
            # [한국어] src rank: 원본 data 반환. 비-src rank: 역직렬화된 data 반환.
            # 모든 rank에서 의미상 동일한 객체가 반환된다.
        except Exception as e:
            raise RuntimeError(f"Broadcast failed: {e}") from e

    def cleanup(self) -> None:
        """Clean up distributed resources."""
        # [한국어]
        # cleanup - 분산 통신 자원을 안전하게 해제한다.
        #
        # @return: 없음. 예외는 catch하여 경고 로그로 처리 (caller인 ModelRunner.exit()가 집계).
        #
        # 정리 순서:
        #   1. dist.barrier(): 모든 rank가 cleanup에 진입했음을 동기화.
        #      이유: 한 rank가 destroy_process_group()을 호출하면 나머지 rank의 통신이 끊긴다.
        #            barrier로 모든 rank가 이 시점에 도달한 후에 함께 프로세스 그룹을 해제한다.
        #   2. dist.destroy_process_group(): NCCL/HCCL 통신 컨텍스트 해제, 내부 스레드 종료.
        #      이후 dist.is_initialized() == False.
        #
        # 호출 시점:
        #   - ModelRunner.exit()의 Step 2 (InferenceExecutor 정리 후, ModelManager 정리 전).
        #   - 모든 rank에서 독립적으로 호출된다 (barrier로 동기화 보장).
        #
        # 실행 컨텍스트: 모든 rank. barrier가 포함되므로 모든 rank가 동시에 도달해야 함.
        # 호출 체인:
        #   ModelRunner.exit() → [이 함수] → dist.barrier() → dist.destroy_process_group()
        if not self._initialized:
            # [한국어] initialize()가 완료되지 않은 상태: 정리할 자원이 없으므로 즉시 반환.
            return

        try:
            if self.is_distributed and dist.is_initialized():
                dist.barrier()
                # [한국어] 최종 barrier: 모든 rank가 cleanup에 도달했음을 보장한다.
                # InferenceExecutor.cleanup()이 먼저 실행되고 그 다음 이 barrier에 도달하므로,
                # 모든 rank의 forward 연산이 완료된 상태에서 프로세스 그룹을 해제한다.

            if dist.is_initialized():
                dist.destroy_process_group()
                # [한국어] dist.destroy_process_group():
                # - NCCL 내부 통신 스레드 종료.
                # - 프로세스 그룹 핸들 해제.
                # - 이후 dist.broadcast(), dist.all_reduce() 등 호출 불가.
                # - 단일 프로세스 모드에서는 dist.is_initialized()==False이므로 건너뛴다.

            self._initialized = False
            # [한국어] 초기화 플래그 리셋: 이중 cleanup 방지.
            logger.debug("Rank %d: Distributed manager cleanup completed", self.rank)
        except Exception as e:
            logger.warning(
                "Rank %d: Error during distributed cleanup: %s", self.rank, e
            )
            # [한국어] cleanup 중 예외는 경고로 처리한다.
            # 이미 종료 과정이므로 여기서 예외를 전파해도 복구할 수 없다.
            # ModelRunner.exit()의 에러 집계 목록에 포함된다.
