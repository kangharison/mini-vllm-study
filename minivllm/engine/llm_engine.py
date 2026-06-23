"""LLM Engine module for managing inference and generation.

This module provides the LLMEngine class which orchestrates the inference
pipeline including model loading, scheduling, and token generation.
"""

# [한국어 설명] LLM 추론 엔진 오케스트레이터 (llm_engine.py)
#
# === 파일의 역할 ===
# 이 파일은 mini-vLLM 추론 파이프라인 전체를 조율하는 핵심 오케스트레이터인
# LLMEngine 클래스를 정의한다. 사용자가 제출한 텍스트 프롬프트를 받아
# 토크나이즈 → 스케줄링 → 모델 실행 → 디토크나이즈의 완전한 생성 루프를
# 단일 인터페이스(generate())로 제공한다. LLM(llm.py)은 이 클래스를 상속하여
# vLLM과 호환되는 사용자 API 레이어를 노출한다.
# 멀티-GPU 텐서 병렬(TP) 환경에서는 Rank 0 메인 프로세스로서 Rank 1..N-1
# worker 프로세스를 spawn하고, mp.Event 기반 신호로 각 스텝의 실행을 동기화한다.
#
# === 전체 아키텍처에서의 위치 ===
# 실행 흐름: LLM.generate() [llm.py, LLMEngine 상속]
#              → LLMEngine.generate() [이 파일]
#                  → LLMEngine.add_request() → Scheduler.add()
#                  → while not is_finished():
#                        LLMEngine.step()
#                            → Scheduler.schedule()           [scheduler.py]
#                            → ModelRunner.call("run", ...)   [model_runner.py]
#                            → Scheduler.postprocess()        [scheduler.py]
#
# 실행 컨텍스트: Rank 0 메인 프로세스 (유저스페이스 Python 스레드).
# Rank 1..N-1 worker는 ctx.Process(target=ModelRunner, ...) 로 spawn된 별도 프로세스.
# 호출 방향: LLM(상위) → LLMEngine(이 파일) → ModelRunner/Scheduler(하위)
#
# === 타 모듈과의 연결 ===
# 의존 (이 파일이 사용하는 모듈):
#   - minivllm.config.Config              : 엔진 전역 설정 (TP 크기, KV 블록 크기, EOS 토큰 등)
#   - engine.model_runner.ModelRunner     : 모델 forward 실행 및 TP worker 통신 주체
#   - engine.scheduler.Scheduler          : Prefill/Decode 2단계 스케줄링 + KV 블록 관리
#   - engine.sequence.Sequence            : 요청 1개의 상태 단위 (토큰 목록, 블록 테이블, 상태)
#   - minivllm.sampling_params.SamplingParams : 온도·top-k·최대 토큰 수 등 생성 파라미터
#   - torch.multiprocessing (mp)          : Spawn 방식 멀티프로세스 (CUDA 호환을 위해 fork 대신 spawn)
#   - transformers.PreTrainedTokenizer    : 텍스트 ↔ 토큰 ID 변환 (ModelManager가 로드한 것 재사용)
#
# 이 파일에 의존하는 모듈:
#   - minivllm.llm.LLM                   : LLMEngine을 상속하여 vLLM 호환 API 노출
#
# 데이터 흐름: 사용자 텍스트 → tokenizer.encode() → Sequence → Scheduler 큐
#             → model_runner.call("run") → 토큰 ID → tokenizer.batch_decode() → 텍스트
#
# === 주요 함수/구조체 요약 ===
# __init__() : TP worker 프로세스 spawn → ModelRunner(rank=0) 초기화 →
#              tokenizer 재사용 → config.eos 주입 → Scheduler 생성 → atexit 등록
# exit()     : model_runner.call("exit") → p.join(5s) → terminate → kill 순서로 graceful shutdown
# add_request() : 문자열/토큰 ID 프롬프트를 Sequence로 변환 후 Scheduler 대기 큐에 투입
# step()     : schedule() → call("run") → postprocess() → 완료 시퀀스 수집 + throughput 부호 계산
# is_finished() : 스케줄러의 waiting/running 큐가 모두 비었는지 확인
# generate() : add_request() 일괄 투입 → step() 루프 → seq_id 정렬 → batch_decode() → dict 반환

import atexit  # [한국어] 프로그램 정상 종료 시 등록된 콜백을 자동 호출하는 표준 라이브러리
import os  # [한국어] 환경 변수(MASTER_ADDR/PORT) 설정 등 OS 인터페이스
import socket  # [한국어] 빈 포트 자동 탐지에 사용 — TCP 소켓을 0번 포트에 bind하면 OS가 빈 포트를 배정
import warnings  # [한국어] worker 비정상 종료 등 비치명적 상황을 RuntimeWarning으로 알릴 때 사용
from time import perf_counter  # [한국어] 고해상도 단조 시계 — throughput(토큰/초) 계산에 사용
from typing import Any, TypeAlias  # [한국어] 타입 힌트 지원: Any(tqdm 타입 유연성), TypeAlias(복잡한 타입 별칭)

import torch.multiprocessing as mp  # [한국어] CUDA Tensor를 공유 메모리로 안전하게 전달하기 위해
                                     # Python 표준 multiprocessing 대신 PyTorch 래퍼를 사용한다
from tqdm.auto import tqdm  # [한국어] 자동으로 환경(터미널/Jupyter)에 맞는 프로그레스 바 선택
from transformers import PreTrainedTokenizer  # [한국어] HuggingFace 토크나이저 베이스 타입 힌트

from minivllm.config import Config  # [한국어] 엔진 전역 설정 객체 — TP, KV, 모델 경로 등 모든 하이퍼파라미터 포함
from minivllm.engine.model_runner import ModelRunner  # [한국어] 모델 forward + TP 통신 주체; Rank 0 인스턴스와 worker spawn target 모두 이 클래스
from minivllm.engine.scheduler import Scheduler  # [한국어] Prefill/Decode 2단계 스케줄러 + BlockManager를 내부에 보유
from minivllm.engine.sequence import Sequence  # [한국어] 요청 1개의 상태 단위 — token_ids, block_table, status 등 포함
from minivllm.sampling_params import SamplingParams  # [한국어] 사용자가 지정하는 생성 파라미터 (temperature, top_k, max_tokens, ...)
from minivllm.utils.logger_utils import get_logger  # [한국어] 모듈 이름 기반 Python 표준 Logger 생성 유틸

logger = get_logger(__name__)  # [한국어] "minivllm.engine.llm_engine" 이름의 Logger; 레벨·핸들러는 루트 설정을 상속

__all__ = ["LLMEngine"]  # [한국어] from minivllm.engine.llm_engine import * 시 공개할 심볼 — LLMEngine만 노출

# Type aliases for complex types
SamplingParamsInput: TypeAlias = SamplingParams | list[SamplingParams] | None
# [한국어] generate()의 sampling_params 인자 타입 별칭.
# - SamplingParams 단일 객체: 모든 프롬프트에 동일 파라미터 적용
# - list[SamplingParams]: 프롬프트별 개별 파라미터 (길이가 prompts와 동일해야 함)
# - None: 기본 SamplingParams()를 자동 생성하여 적용

OutputDict: TypeAlias = dict[str, str | list[int]]
# [한국어] generate()의 반환 딕셔너리 타입 별칭.
# 구조: {"text": "생성된 텍스트 문자열", "token_ids": [생성된 토큰 ID 목록]}
# "token_ids"는 completion 부분만 포함(프롬프트 토큰 제외)하며 Sequence.completion_token_ids와 동일


class LLMEngine:
    """Main inference engine for LLM text generation.

    This class orchestrates the entire inference pipeline, managing:
    - Model loading and distributed tensor parallelism
    - Token scheduling and KV cache management
    - Batch processing for efficient inference
    - Token generation with configurable sampling parameters

    The engine supports both single-GPU and multi-GPU execution through
    distributed tensor parallelism, with automatic sequence scheduling
    to maximize throughput.

    Attributes:
        model_runner: ModelRunner instance handling actual model execution
        tokenizer: HuggingFace tokenizer for encoding/decoding text
        scheduler: Scheduler managing sequence queues and KV cache blocks
        ps: List of worker processes for distributed execution
        events: Synchronization events for distributed communication
    """
    # [한국어] LLMEngine 클래스 — mini-vLLM 추론 파이프라인의 최상위 오케스트레이터.
    # LLM(llm.py)이 이 클래스를 상속하여 vLLM 호환 사용자 API를 제공한다.
    #
    # 인스턴스 상태 구조:
    #   self.config        : Config        — 엔진 전역 설정 (변경 불가)
    #   self.model_runner  : ModelRunner   — Rank 0의 모델 실행 주체 (forward, 샘플링, TP 브로드캐스트)
    #   self.tokenizer     : PreTrainedTokenizer — 텍스트 ↔ 토큰 변환 (model_runner.model_manager에서 재사용)
    #   self.scheduler     : Scheduler     — Sequence 큐 관리 + KV 블록 할당 (BlockManager 내포)
    #   self.ps            : list[mp.Process] — Rank 1..N-1 worker 프로세스 목록 (TP=1이면 빈 리스트)
    #   self.events        : list[mp.Event]   — Rank 0→worker 신호 전달용 이벤트 (mp.Event.set/wait)

    def __init__(self, config: Config) -> None:
        """Initialize the LLM engine.

        This method:
        1. Initializes worker processes for tensor parallelism
        2. Loads the model and tokenizer
        3. Sets up the scheduler for batch management
        4. Registers cleanup handler for graceful shutdown

        Args:
            config: Engine configuration (see Config class).

        Raises:
            ValueError: If configuration is invalid.
            RuntimeError: If distributed initialization fails.
        """
        # [한국어]
        # __init__ - LLMEngine 초기화 (4단계: TP worker spawn → ModelRunner → tokenizer → Scheduler)
        #
        # @config: Config 객체. TP 크기, KV 블록 크기, 모델 경로, EOS 토큰 등 엔진 전체 설정을 담는다.
        #          config.eos는 이 시점에 None일 수 있으며, 아래에서 tokenizer.eos_token_id를 주입한다.
        # @return: 없음 (생성자). 실패 시 TypeError / RuntimeError가 호출자로 전파된다.
        #
        # 실행 컨텍스트: Rank 0 메인 프로세스, 단일 호출 (생성자는 재진입 불필요).
        # 호출 체인: LLM.__init__() [llm.py] → [이 함수] → ModelRunner.__init__()
        #                                                   → Scheduler.__init__()
        #
        # 핵심 설계 결정:
        # (1) TP>1일 때 mp.get_context("spawn")을 사용하는 이유:
        #     CUDA는 fork 후 자식 프로세스에서 재초기화가 불가능하다. spawn은 새 Python
        #     인터프리터를 시작하므로 CUDA/torch.distributed 상태가 깔끔하게 초기화된다.
        # (2) 소켓으로 빈 포트를 탐지하는 이유:
        #     HCCL(NPU) 등 일부 분산 백엔드는 "port already bound" 오류를 낸다.
        #     MASTER_PORT를 고정하면 같은 컨테이너/프로세스에서 여러 TP 세션을 순차 실행할 때
        #     충돌이 발생한다. OS에게 0번 포트를 bind시키면 빈 포트를 배정받고,
        #     즉시 close하여 해당 포트 번호를 환경변수로 넘긴다.
        # (3) ctx.Process(target=ModelRunner, args=(config, i, event)):
        #     target에 클래스(callable)를 넘기면 자식 프로세스에서 ModelRunner.__init__()가
        #     호출된다. ModelRunner.__init__() 내부에는 rank>0일 때 무한 이벤트 대기 루프가
        #     있으므로, 이 방식이 곧 worker의 forward 대기 루프를 시작하는 것이다.
        # (4) config.eos를 여기서 주입하는 이유:
        #     Config 초기화 시점에는 tokenizer가 없으므로 eos_token_id를 알 수 없다.
        #     ModelRunner가 tokenizer를 로드한 후에야 config.eos를 설정할 수 있다.
        # (5) atexit.register(self.exit):
        #     정상 종료(sys.exit(), 스크립트 끝) 시 worker 프로세스가 좀비로 남지 않도록
        #     graceful shutdown을 보장한다. 비정상 종료(SIGKILL)에는 효과 없음.

        if not isinstance(config, Config):  # [한국어] config 타입 검증 — 잘못된 인자 조기 감지
            raise TypeError(
                f"config must be a Config instance, got {type(config).__name__}"
            )

        self.config = config  # [한국어] Config 객체를 인스턴스 변수로 보존. 하위 컴포넌트(Scheduler 등)가 같은 객체를 참조한다

        # Initialize distributed processes for tensor parallelism
        self.ps: list[mp.Process] = []  # [한국어] Rank 1..N-1 worker 프로세스 목록. TP=1이면 빈 리스트로 유지
        self.events: list[mp.Event] = []  # [한국어] Rank 0이 각 worker에게 신호를 보내는 mp.Event 목록.
                                           # events[i]는 ps[i](Rank i+1)와 대응한다.
                                           # ModelRunner.call()에서 event.set()으로 신호를 전달하고,
                                           # worker 루프에서 event.wait()으로 수신한다.

        if config.tensor_parallel_size > 1:  # [한국어] 텐서 병렬이 활성화된 경우에만 worker를 spawn한다. TP=1이면 이 블록 전체 건너뜀
            os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
            # [한국어] torch.distributed 초기화에 필요한 MASTER_ADDR 환경변수.
            # setdefault: 이미 설정된 경우(외부에서 지정) 덮어쓰지 않는다.
            # 기본값 "127.0.0.1"은 단일 노드 TP 환경 가정 (멀티 노드는 실제 IP 필요)

            # Always pick a fresh free port for each TP session to avoid
            # HCCL "port already bound" errors when running multiple TP
            # sessions sequentially in the same process or container.
            with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
                # [한국어] AF_INET=IPv4, SOCK_STREAM=TCP 소켓 생성.
                # SOCK_STREAM을 쓰는 이유: HCCL/NCCL이 TCP 소켓으로 랑데부하므로 TCP 포트를 탐지해야 한다.
                sock.bind(("127.0.0.1", 0))
                # [한국어] 0번 포트로 bind하면 OS가 현재 사용 가능한 임의의 빈 포트를 자동 배정한다.
                # 이 bind 자체가 "포트 점유"이므로, 이 with 블록 안에서 번호를 읽고 즉시 close한다.
                port = sock.getsockname()[1]
                # [한국어] getsockname()은 (addr, port) 튜플을 반환. [1]로 배정된 포트 번호를 추출한다.
            os.environ["MASTER_PORT"] = str(port)
            # [한국어] 소켓을 close한 직후 이 번호를 환경변수로 등록.
            # 짧은 시간차에 다른 프로세스가 이 포트를 선점할 가능성이 이론적으로 존재하지만,
            # 실용적으로는 무시할 수준이며, 고정 포트보다 충돌 가능성이 훨씬 낮다.

            ctx: mp.context.SpawnContext = mp.get_context("spawn")
            # [한국어] "spawn" 컨텍스트: 새 Python 인터프리터를 시작해 자식 프로세스를 생성한다.
            # CUDA와 함께 사용 시 "fork"는 GPU 상태를 불완전하게 복제하여 교착/크래시를 유발한다.
            # "forkserver"도 가능하지만 spawn이 가장 안전하고 PyTorch 권장 방식이다.

            for i in range(1, config.tensor_parallel_size):
                # [한국어] Rank 1부터 tensor_parallel_size-1까지 worker 프로세스를 생성한다.
                # 예: TP=4이면 Rank 1, 2, 3 세 개의 worker 프로세스가 생성된다.
                event: mp.Event = ctx.Event()
                # [한국어] spawn 컨텍스트의 Event를 사용해야 공유 메모리로 구현되어 프로세스 간 신호 전달이 가능하다.
                # 표준 threading.Event는 같은 프로세스 내 스레드 간 전용이므로 사용 불가.
                process: mp.Process = ctx.Process(
                    target=ModelRunner, args=(config, i, event)
                )
                # [한국어] target=ModelRunner: 클래스를 callable로 넘기면 자식 프로세스에서
                # ModelRunner(config, i, event) 가 호출된다 = ModelRunner.__init__(config, i, event).
                # ModelRunner.__init__()은 rank>0이면 내부 무한 루프(loop())를 실행하며 Rank 0의 신호를 기다린다.
                # args=(config, i, event): config는 pickle 직렬화로 자식에게 전달되며, i는 이 worker의 rank, event는 mp.Event.
                process.start()  # [한국어] 자식 프로세스 시작. 이 시점부터 ModelRunner.__init__()이 자식에서 실행된다
                self.ps.append(process)  # [한국어] 종료/join 시 참조하기 위해 리스트에 보관
                self.events.append(event)  # [한국어] Rank 0의 ModelRunner.call()이 신호를 전달할 때 이 event를 사용

        # Initialize main model runner on rank 0
        self.model_runner: ModelRunner = ModelRunner(config, 0, self.events)
        # [한국어] Rank 0(메인 프로세스)의 ModelRunner를 직접 생성한다.
        # rank=0이므로 무한 대기 루프에 진입하지 않는다. 대신 Rank 0은 스케줄링/샘플링을 담당하고,
        # call("run", ...)을 통해 events[i].set()으로 각 worker에게 forward 실행을 지시한다.
        # self.events를 넘기는 이유: Rank 0의 ModelRunner.call()이 worker에게 이벤트를 보내야 하기 때문.
        logger.info("Initialized LLM Engine with model: %s", config.model)
        # [한국어] 초기화 완료 로그. config.model은 HuggingFace 모델 ID (예: "Qwen/Qwen3-0.6B").

        # Reuse tokenizer already loaded by ModelManager (avoids duplicate loading)
        self.tokenizer: PreTrainedTokenizer = self.model_runner.model_manager.tokenizer
        # [한국어] ModelRunner → ModelManager가 모델 가중치 로드 과정에서 이미 tokenizer를 로드했다.
        # 여기서 별도로 AutoTokenizer.from_pretrained()를 호출하면 중복 로드가 발생하므로,
        # 이미 로드된 인스턴스를 참조(얕은 복사)하여 재사용한다.
        # 주의: 이 참조가 유효하려면 model_runner가 살아있는 동안 tokenizer도 유효해야 한다.
        config.eos = self.tokenizer.eos_token_id
        # [한국어] EOS(End Of Sequence) 토큰 ID를 Config에 주입한다.
        # Config.__init__() 시점에는 tokenizer가 없으므로 eos를 None으로 두고,
        # tokenizer가 로드된 이 시점에야 비로소 실제 값을 설정할 수 있다.
        # Scheduler.postprocess()와 Sampler가 이 값을 참조하여 시퀀스 완료 여부를 판정한다.
        # 예: Llama-3는 128009, Qwen2는 151645.

        # Initialize scheduler for sequence management
        self.scheduler: Scheduler = Scheduler(config)
        # [한국어] 스케줄러 초기화. Scheduler 내부에 BlockManager(KV 캐시 블록 풀)가 생성된다.
        # 이 시점에는 아직 어떤 요청도 등록되어 있지 않다.
        # Scheduler는 config.max_num_seqs(배치 최대 시퀀스 수), config.kvcache_block_size,
        # config.max_kvcache_blocks 등을 사용해 스케줄 정책과 KV 풀 크기를 결정한다.

        # Register cleanup handler
        atexit.register(self.exit)
        # [한국어] 프로그램 정상 종료 시(sys.exit() 포함) self.exit()가 자동 호출되도록 등록한다.
        # 목적: worker 프로세스가 좀비(zombie) 상태로 남거나 torch.distributed 포트가 잠기지 않도록
        # 보장하는 graceful shutdown 메커니즘이다.
        # 주의: atexit는 SIGKILL이나 os.abort() 같은 비정상 종료에는 실행되지 않는다.

    def exit(self) -> None:
        """Cleanup engine resources.

        This method:
        1. Signals the model runner to exit
        2. Waits for all worker processes to terminate
        3. Cleans up distributed communication resources

        Called automatically at program exit via atexit handler.

        Note:
            This method attempts graceful shutdown with timeouts and
            forced termination as fallback. Errors are logged as warnings.
        """
        # [한국어]
        # exit - 엔진 리소스 정리 (graceful → terminate → kill 순서로 단계적 종료)
        #
        # @return: 없음. 오류는 warnings.warn(RuntimeWarning)으로 수집하여 마지막에 일괄 보고한다.
        #
        # 종료 순서가 중요한 이유:
        #   1) model_runner.call("exit") 먼저: worker 프로세스들이 이벤트를 수신하고
        #      torch.distributed.destroy_process_group()을 호출하여 NCCL/HCCL 자원을 해제한다.
        #   2) p.join(5초): worker가 스스로 종료할 시간을 준다.
        #   3) p.terminate(): 5초 내 종료 안 하면 SIGTERM 전송 (Python atexit, signal 핸들러 실행).
        #   4) p.kill(): terminate 후 2초 내 종료 안 하면 SIGKILL (강제 종료, 정리 불가).
        #
        # 실행 컨텍스트: Rank 0 메인 프로세스, atexit 또는 명시 호출.
        # 호출 체인: atexit 런타임 → [이 함수] → model_runner.call("exit") → worker 프로세스 종료

        errors: list[str] = []  # [한국어] 종료 과정에서 발생한 오류 메시지를 수집. 개별 오류가 다른 정리 단계를 중단시키지 않도록 누적 후 일괄 보고

        try:
            # Step 1: Signal model runner to exit
            if hasattr(self, "model_runner"):  # [한국어] __init__이 중간에 실패한 경우 model_runner가 없을 수 있으므로 존재 여부 확인
                try:
                    self.model_runner.call("exit")
                    # [한국어] Rank 0의 ModelRunner를 통해 모든 worker 프로세스에 종료 신호를 전달한다.
                    # 내부적으로 각 events[i].set()을 호출하여 worker의 대기 루프를 깨우고,
                    # "exit" 명령을 수신한 worker가 torch.distributed.destroy_process_group()을
                    # 호출한 뒤 루프를 탈출하여 프로세스를 종료한다.
                    del self.model_runner
                    # [한국어] model_runner 참조를 즉시 해제하여 CUDA 메모리와 NCCL 핸들을 반환한다.
                    # del 후 __del__()이 호출되어 torch 내부 정리가 트리거된다.
                except Exception as e:
                    errors.append(f"Failed to exit model runner: {e}")
                    # [한국어] model_runner 종료 실패는 치명적이지 않으므로 오류를 기록하고 계속 진행한다.
                    # worker 프로세스 정리 단계(Step 2)는 여전히 수행해야 한다.

            # Step 2: Terminate worker processes
            if hasattr(self, "ps"):  # [한국어] __init__ 실패로 ps가 없을 수 있으므로 확인
                for i, p in enumerate(self.ps):  # [한국어] 각 worker 프로세스를 순서대로 정리
                    try:
                        p.join(timeout=5)
                        # [한국어] 최대 5초 동안 worker가 스스로 종료할 때까지 대기한다.
                        # model_runner.call("exit") 신호를 받은 worker는 이 시간 안에 종료되어야 한다.
                        if p.is_alive():  # [한국어] 5초 후에도 살아있으면 강제 종료로 전환
                            warnings.warn(
                                f"Worker process {i} did not terminate gracefully, "
                                f"forcing termination",
                                RuntimeWarning,
                                stacklevel=2,
                            )
                            # [한국어] 사용자에게 비정상 종료 경고. RuntimeWarning은 프로그램 종료를 막지 않는다.
                            p.terminate()
                            # [한국어] SIGTERM 전송. Python 프로세스는 signal 핸들러가 있다면 처리할 수 있다.
                            # CUDA 자원을 일부 정리할 수 있으나 보장되지 않는다.
                            p.join(timeout=2)
                            # [한국어] SIGTERM 후 2초 더 대기. 정상 종료되면 이후 kill은 건너뜀
                            if p.is_alive():  # [한국어] SIGTERM에도 응답 없으면 SIGKILL로 강제 종료
                                p.kill()
                                # [한국어] SIGKILL: 프로세스를 즉시 강제 종료. 어떤 정리 코드도 실행되지 않는다.
                                # GPU 메모리 누수가 발생할 수 있으나 프로세스 소유권이 OS로 반환된다.
                    except Exception as e:
                        errors.append(f"Failed to terminate worker {i}: {e}")
                        # [한국어] 개별 worker 종료 실패를 기록하고 다음 worker 정리를 계속한다

        except Exception as e:
            errors.append(f"Unexpected error during engine cleanup: {e}")
            # [한국어] try 블록 자체의 예외 (hasattr 등 예상치 못한 오류) 를 최상위에서 포착

        finally:
            if errors:  # [한국어] 수집된 오류가 있으면 하나의 경고로 통합하여 보고
                warnings.warn(
                    f"Errors during engine cleanup: {'; '.join(errors)}",
                    RuntimeWarning,
                    stacklevel=2,
                )
                # [한국어] finally는 예외 발생 여부와 무관하게 항상 실행된다.
                # atexit 컨텍스트에서는 이 경고가 stderr에 출력된다.

    def add_request(
        self,
        prompt: str | list[int],
        sampling_params: SamplingParams | None = None,
    ) -> int:
        """Add a new generation request to the engine.

        Args:
            prompt: Either a text string or list of token IDs.
                If string, it will be tokenized using the engine's tokenizer.
            sampling_params: SamplingParams controlling generation behavior.
                Defaults to SamplingParams() if not provided.

        Returns:
            The sequence ID of the added request.
        """
        # [한국어]
        # add_request - 생성 요청을 Sequence로 변환하여 스케줄러 대기 큐에 투입
        #
        # @prompt: 텍스트 문자열 또는 토큰 ID 목록.
        #          str: tokenizer.encode()로 토큰화 (BOS/EOS 토큰 자동 처리는 tokenizer 설정에 따름).
        #          list[int]: 이미 토큰화된 경우 그대로 사용 (예: 벤치마크, 프로그래밍 방식 사용).
        # @sampling_params: 생성 파라미터. None이면 기본값(temperature=1.0, top_k=50, max_tokens=512 등)을 사용.
        # @return: 생성된 Sequence의 seq_id (자동 증가 정수). generate()에서 완료 순서와 입력 순서를
        #          매핑하는 키로 사용된다.
        #
        # 실행 컨텍스트: Rank 0 메인 프로세스, generate() 루프 시작 전 일괄 호출.
        # 호출 체인: LLMEngine.generate() → [이 함수] → Scheduler.add()

        if sampling_params is None:  # [한국어] SamplingParams 미제공 시 기본값 인스턴스 생성
            sampling_params = SamplingParams()
            # [한국어] 기본 SamplingParams: temperature=1.0, top_k=50, top_p=1.0, max_tokens=512 등.
            # 구체적 기본값은 SamplingParams.__init__() 정의에 따름.

        # Convert string prompts to token IDs
        if isinstance(prompt, str):  # [한국어] 텍스트 입력인 경우 토큰화
            prompt_tokens: list[int] = self.tokenizer.encode(prompt)
            # [한국어] HuggingFace tokenizer.encode()는 텍스트를 정수 토큰 ID 목록으로 변환한다.
            # 특수 토큰(BOS) 추가 여부는 tokenizer 설정에 따라 다르다.
            # add_special_tokens 기본값은 True이므로 BOS가 자동 추가될 수 있다.
        else:
            prompt_tokens = prompt
            # [한국어] 이미 토큰화된 list[int] 입력은 그대로 사용.
            # 호출자가 토큰화 방식을 완전히 제어할 때 유용 (예: 멀티턴 대화, 캐시 재사용).

        # Create sequence and add to scheduler
        sequence: Sequence = Sequence(
            prompt_tokens, sampling_params, block_size=self.config.kvcache_block_size
        )
        # [한국어] Sequence 객체 생성. 이 단계에서:
        # - token_ids = prompt_tokens (프롬프트 토큰만, completion은 아직 없음)
        # - status = SequenceStatus.WAITING (스케줄링 전)
        # - block_table = [] (KV 블록 미할당)
        # - seq_id = 자동 증가 전역 카운터에서 할당
        # - block_size: KV 캐시 블록 1개당 담을 수 있는 토큰 수 (예: 64).
        #   Sequence는 이 값으로 필요한 블록 수를 미리 계산한다.
        self.scheduler.add(sequence)
        # [한국어] Sequence를 Scheduler의 waiting 큐에 추가한다.
        # 이후 schedule()이 호출되면 waiting → running으로 전환하고 KV 블록을 할당한다.
        return sequence.seq_id
        # [한국어] 호출자(generate())는 seq_id를 키로 완료된 시퀀스를 outputs 딕셔너리에서 찾는다.

    def step(self) -> tuple[list[tuple[int, list[int]]], int]:
        """Execute one inference step.

        This method:
        1. Schedules sequences for prefill or decode
        2. Runs the model on scheduled sequences
        3. Samples tokens from logits
        4. Updates sequence state and collects finished outputs

        Returns:
            A tuple containing:
            - List of (seq_id, completion_token_ids) for finished
              sequences
            - Number of tokens processed (positive for prefill,
              negative for decode)

        The token count is used for throughput measurement and distinguishes
        between prefill (compute-bound) and decode (memory-bound) phases.
        """
        # [한국어]
        # step - 추론 파이프라인의 단일 스텝 실행 (schedule → forward → postprocess → 완료 수집)
        #
        # @return: tuple(완료 시퀀스 목록, num_tokens)
        #   - 완료 시퀀스 목록: [(seq_id, completion_token_ids), ...]. 이 스텝에서 완료된 시퀀스만 포함.
        #   - num_tokens: Prefill이면 양수(처리한 토큰 총합), Decode이면 음수(-시퀀스 수).
        #     부호 규칙의 이유: Prefill throughput = 토큰/초, Decode throughput = 시퀀스/초로
        #     단위가 다르기 때문에 부호로 두 단계를 구분하고 generate()에서 각각 계산한다.
        #
        # 실행 컨텍스트: Rank 0 메인 프로세스. generate()의 while 루프에서 반복 호출된다.
        # 호출 체인: generate() → [이 함수]
        #                            → Scheduler.schedule()
        #                            → ModelRunner.call("run", seqs, is_prefill)
        #                                 → (Rank 1..N-1 worker도 동기 실행)
        #                            → Scheduler.postprocess()
        #
        # Prefill vs Decode:
        #   Prefill: Scheduler가 waiting에서 시퀀스를 꺼내 프롬프트 전체를 처리.
        #            텐서 형상: 가변 길이(packed sequence). flash_attn_varlen_func 사용.
        #   Decode: running 시퀀스들이 각자 1토큰씩 생성.
        #           텐서 형상: 시퀀스 수 = 배치 크기, 각 시퀀스 길이 = 1.
        #           flash_attn_with_kvcache 사용 (기존 KV 캐시를 조회).

        # Get sequences to process this step
        sequences: list[Sequence]
        is_prefill: bool
        sequences, is_prefill = self.scheduler.schedule()
        # [한국어] Scheduler.schedule()은 이번 스텝에서 처리할 시퀀스 목록과
        # 이 배치가 Prefill인지 Decode인지를 반환한다.
        # 스케줄러 정책: Prefill 우선 (waiting 큐가 비어있으면 Decode).
        # 한 스텝에서 Prefill과 Decode를 동시에 처리하지 않는다 (is_prefill이 한 값만 가짐).
        # KV 블록 부족 시 최신 running 시퀀스를 preempt하여 waiting으로 복귀시킬 수 있다.

        # Run model inference (may return None on worker processes)
        token_ids_opt: list[int] | None = self.model_runner.call(
            "run", sequences, is_prefill
        )
        # [한국어] Rank 0의 ModelRunner.call("run", sequences, is_prefill) 호출.
        # 내부 동작:
        #   1) sequences와 is_prefill을 직렬화하여 공유 메모리에 저장
        #   2) 각 events[i].set()으로 Rank 1..N-1 worker를 깨움
        #   3) Rank 0에서 model.forward() 실행 (InferenceExecutor 경유)
        #   4) RowParallelLinear/LMHead에서 all-reduce/all-gather로 worker 결과 집계
        #   5) 샘플러(Sampler)가 logits에서 token_ids 샘플링
        #   6) 결과(list[int]) 반환 — Rank 0만 반환값을 가짐
        # worker(Rank>0): 동일한 forward를 실행하지만 반환값은 None (Rank 0이 집계)

        if token_ids_opt is None:  # [한국어] Rank 0은 항상 유효한 token_ids를 받아야 한다. None이면 내부 오류
            raise RuntimeError("ModelRunner returned no tokens on rank 0")
            # [한국어] 이 오류는 Rank 0에서 ModelRunner.call()이 예상치 않게 None을 반환한 경우.
            # 정상 경로에서는 발생하지 않아야 한다. worker(Rank>0)에서는 이 코드가 실행되지 않는다
            # (worker는 무한 루프에서 분기하고 step()을 호출하지 않는다).

        token_ids: list[int] = token_ids_opt
        # [한국어] None 체크 후 타입 확정. 이후 코드에서 Optional 처리 없이 사용 가능.
        # 길이: len(sequences)와 동일. token_ids[i]가 sequences[i]의 다음 토큰 ID.

        # Update sequences with new tokens
        self.scheduler.postprocess(sequences, token_ids)
        # [한국어] 각 시퀀스에 새 토큰을 추가하고 완료 판정 + 자원 해제를 수행한다.
        # 내부 동작:
        #   - seq.token_ids.append(token_ids[i]) : 생성 토큰을 시퀀스에 추가
        #   - EOS 토큰이거나 max_tokens에 도달하면 seq.status = FINISHED
        #   - FINISHED 시퀀스는 BlockManager.deallocate()로 KV 블록 반환
        #   - Decode 단계에서 새 토큰이 블록 경계를 넘으면 새 KV 블록 할당

        # Collect finished sequences
        outputs: list[tuple[int, list[int]]] = [
            (seq.seq_id, seq.completion_token_ids)
            for seq in sequences
            if seq.is_finished
        ]
        # [한국어] 이 스텝에서 완료된 시퀀스의 (seq_id, completion_token_ids) 쌍을 수집한다.
        # seq.is_finished: status == SequenceStatus.FINISHED인 경우 True.
        # seq.completion_token_ids: 프롬프트를 제외한 생성 토큰 ID 목록.
        # 한 스텝에서 여러 시퀀스가 동시에 완료될 수 있다 (Decode 배치에서).

        # Compute token count for throughput tracking
        num_tokens: int = (
            sum(len(seq) for seq in sequences) if is_prefill else -len(sequences)
        )
        # [한국어] throughput 계산을 위한 토큰 수 (부호 있음).
        # Prefill: sum(len(seq) for seq in sequences)
        #   = 이 스텝에서 처리한 프롬프트 토큰 총합. 양수.
        #   len(seq)는 Sequence.__len__() = num_prompt_tokens - num_cached_tokens
        #   (프리픽스 캐시 히트로 건너뛴 토큰은 제외).
        # Decode: -len(sequences) = -(이 스텝에서 처리한 시퀀스 수). 음수.
        #   Decode에서는 시퀀스당 항상 1토큰을 생성하므로 토큰 수 = 시퀀스 수이지만,
        #   음수 부호로 Prefill과 Decode를 구분한다.
        # generate()에서 num_tokens > 0이면 prefill_throughput, < 0이면 decode_throughput 계산.
        return outputs, num_tokens

    def is_finished(self) -> bool:
        """Check if all sequences have finished generation.

        Returns:
            True if no sequences are waiting or running.
        """
        # [한국어]
        # is_finished - 모든 시퀀스 생성이 완료되었는지 확인
        #
        # @return: True이면 waiting 큐와 running 큐가 모두 비어있음.
        #          generate()의 while 루프 종료 조건으로 사용된다.
        #
        # 실행 컨텍스트: Rank 0 메인 프로세스, generate() 루프 조건 평가마다 호출.
        # 호출 체인: generate() → [이 함수] → Scheduler.is_finished()
        return self.scheduler.is_finished()
        # [한국어] Scheduler.is_finished()는 len(self.waiting) == 0 and len(self.running) == 0을 반환한다.
        # waiting에 시퀀스가 있더라도 KV 블록 부족으로 running이 비었을 수 있는데,
        # 그 경우 이 함수는 False를 반환하여 루프를 계속한다.
        # (Scheduler.preempt()가 시퀀스를 running→waiting으로 옮기고 다음 스텝에서 재스케줄)

    def generate(
        self,
        prompts: list[str] | list[list[int]],
        sampling_params: SamplingParamsInput = None,
        use_tqdm: bool = True,
    ) -> list[OutputDict]:
        """Generate text completions for multiple prompts.

        This is the main API for text generation. It handles:
        1. Adding all prompts as requests
        2. Running inference steps until all sequences finish
        3. Decoding token IDs back to text
        4. Optionally showing progress with tqdm

        Args:
            prompts: List of text strings or token ID lists to
                generate from.
            sampling_params: Sampling parameters for generation.
                If a single SamplingParams is provided, it applies to
                all prompts.
                If a list, it should match the length of prompts.
                Defaults to SamplingParams() for all prompts if not provided.
            use_tqdm: Whether to show a progress bar. Default: True.

        Returns:
            List of dictionaries, one per prompt, containing:
            - 'text': The decoded text completion
            - 'token_ids': The list of generated token IDs

        Example:
            >>> from minivllm.config import Config
            >>> config = Config(model="meta-llama/Llama-2-7b")
            >>> engine = LLMEngine(config)
            >>> results = engine.generate(
            ...     ["Once upon a time", "Hello world"],
            ...     sampling_params=SamplingParams(max_tokens=50)
            ... )
            >>> print(results[0]['text'])
        """
        # [한국어]
        # generate - 복수 프롬프트에 대한 텍스트 생성 메인 API
        #
        # @prompts: 입력 프롬프트 목록. list[str] 또는 list[list[int]].
        #           혼합(str과 list[int] 공존)은 지원하지 않는다.
        # @sampling_params: 생성 파라미터. 단일 SamplingParams, 목록, None 허용.
        #                   None → 모든 프롬프트에 기본 SamplingParams 적용.
        #                   SamplingParams(단일) → 모든 프롬프트에 동일 파라미터 적용.
        #                   list[SamplingParams] → 프롬프트별 개별 파라미터 (길이 일치 필수).
        # @use_tqdm: True이면 완료된 시퀀스 수를 tqdm 프로그레스 바로 표시하고
        #            Prefill/Decode throughput을 실시간 갱신한다.
        # @return: list[OutputDict]. 입력 prompts와 동일한 순서로 정렬된 결과.
        #          각 딕셔너리: {"text": str, "token_ids": list[int]}.
        #
        # 반환값 순서 보장:
        #   시퀀스는 스케줄링에 따라 완료 순서가 입력 순서와 다를 수 있다.
        #   seq_id는 add_request() 호출 순서대로 단조 증가하므로,
        #   sorted(outputs.keys())로 seq_id 오름차순 정렬하면 입력 순서가 복원된다.
        #
        # 실행 컨텍스트: Rank 0 메인 프로세스. 한 번에 하나의 generate() 호출만 지원
        #   (Scheduler 상태가 공유되므로 병렬 호출은 경쟁 조건 발생).
        # 호출 체인: LLM.generate() → [이 함수]
        #                               → add_request() (N번)
        #                               → while loop: step()
        #                               → tokenizer.batch_decode()

        # Setup progress bar if requested
        pbar: Any | None = None  # [한국어] tqdm 프로그레스 바 인스턴스. use_tqdm=False면 None으로 유지
        if use_tqdm:
            pbar = tqdm(total=len(prompts), desc="Generating", dynamic_ncols=True)
            # [한국어] total=len(prompts): 완료 대상 시퀀스 총 수 (각 시퀀스 완료 시 pbar.update(1) 호출).
            # desc="Generating": 진행바 앞에 표시되는 레이블.
            # dynamic_ncols=True: 터미널 너비가 바뀌어도 자동으로 레이아웃을 조정한다.
            # set_postfix()로 Prefill/Decode throughput을 실시간 표시한다.

        # Normalize sampling parameters to list
        if sampling_params is None:  # [한국어] None이면 프롬프트 수만큼 기본 SamplingParams 인스턴스 생성
            sampling_params_list: list[SamplingParams] = [
                SamplingParams() for _ in prompts
            ]
            # [한국어] 리스트 컴프리헨션으로 각 프롬프트마다 독립된 SamplingParams 인스턴스를 생성한다.
            # 같은 인스턴스를 공유하면 내부 상태가 공유될 수 있으므로 별도 생성한다.
        elif not isinstance(sampling_params, list):  # [한국어] 단일 SamplingParams를 모든 프롬프트에 복제
            sampling_params_list = [sampling_params] * len(prompts)
            # [한국어] 동일 인스턴스를 N번 참조하는 리스트 생성. 얕은 복사이므로 변경 불가 필드만 있는
            # 경우 안전하다. SamplingParams는 불변(immutable) 의도로 설계된 것으로 가정한다.
        else:  # [한국어] 이미 list[SamplingParams]인 경우 길이 검증 후 사용
            if len(sampling_params) != len(prompts):
                raise ValueError("Length of sampling_params list must match prompts")
                # [한국어] 길이 불일치는 zip()에서 조용히 truncate되어 디버깅이 어렵다.
                # 조기에 명확한 오류를 발생시켜 사용자 실수를 방지한다.
            sampling_params_list = sampling_params

        # Add all requests to the engine
        for prompt, sp in zip(prompts, sampling_params_list, strict=False):
            # [한국어] 모든 프롬프트를 한꺼번에 Scheduler 대기 큐에 투입한다.
            # strict=False: sampling_params_list가 이미 길이 검증됐으므로 strict는 불필요하지만 명시적으로 끔.
            self.add_request(prompt, sp)
            # [한국어] 각 add_request()는 Sequence를 생성하고 scheduler.waiting에 추가한다.
            # 이 루프 종료 시 waiting 큐에 len(prompts)개의 시퀀스가 대기 중이다.

        # Run inference loop
        outputs: dict[int, list[int]] = {}
        # [한국어] 완료된 시퀀스의 {seq_id → completion_token_ids} 매핑.
        # 시퀀스는 완료 순서대로 여기에 삽입되므로 순서는 입력과 다를 수 있다.
        # 루프 종료 후 sorted(outputs.keys())로 seq_id 오름차순 정렬하여 입력 순서를 복원한다.
        prefill_throughput: float = 0.0  # [한국어] 가장 최근 Prefill 스텝의 throughput (토큰/초). tqdm set_postfix에 표시
        decode_throughput: float = 0.0  # [한국어] 가장 최근 Decode 스텝의 throughput (시퀀스/초 * 시퀀스 수). tqdm에 표시

        while not self.is_finished():  # [한국어] waiting과 running 큐가 모두 빌 때까지 반복
            t: float = perf_counter()  # [한국어] 스텝 시작 시각. perf_counter()는 wall clock 고해상도 타이머 (monotonic)
            output, num_tokens = self.step()
            # [한국어] 추론 스텝 실행. output은 이 스텝에서 완료된 시퀀스 목록, num_tokens는 부호 있는 토큰 수.

            # Update throughput metrics
            if use_tqdm and pbar is not None:  # [한국어] tqdm이 활성화된 경우에만 throughput 계산 (비활성 시 오버헤드 제거)
                elapsed: float = perf_counter() - t
                # [한국어] 이 스텝에 소요된 시간 (초). GPU forward + CPU 오버헤드 포함.
                if num_tokens > 0:  # [한국어] Prefill 스텝 (양수 = 처리한 토큰 수)
                    prefill_throughput = num_tokens / elapsed
                    # [한국어] Prefill throughput = 처리 토큰 수 / 소요 시간 (토큰/초).
                    # Prefill은 compute-bound: 긴 프롬프트일수록 높은 throughput 기대.
                else:  # [한국어] Decode 스텝 (음수 = -(시퀀스 수))
                    decode_throughput = -num_tokens / elapsed
                    # [한국어] Decode throughput = 시퀀스 수 / 소요 시간.
                    # -num_tokens로 음수를 양수로 변환. Decode는 memory-bound: 배치 크기에 제한됨.
                pbar.set_postfix(
                    {
                        "Prefill": f"{int(prefill_throughput)} token/s",
                        "Decode": f"{int(decode_throughput)} token/s",
                    }
                )
                # [한국어] tqdm 진행바의 우측에 Prefill/Decode throughput을 실시간 표시한다.
                # set_postfix는 딕셔너리를 받아 "key=value" 형식으로 이어 붙여 표시한다.
                # int()로 소수점 이하를 버려 깔끔하게 표시한다.
                # 값은 직전 스텝의 throughput이며, 평균이 아닌 순간값이다.

            # Collect outputs and update progress
            for seq_id, token_ids in output:
                # [한국어] 이 스텝에서 완료된 시퀀스들을 outputs 딕셔너리에 기록
                outputs[seq_id] = token_ids
                # [한국어] seq_id를 키로 completion_token_ids를 저장한다.
                # 같은 seq_id가 두 번 완료될 수 없으므로 덮어쓰기 충돌은 발생하지 않는다.
                if use_tqdm and pbar is not None:
                    pbar.update(1)
                    # [한국어] 완료된 시퀀스 1개당 프로그레스 바를 1칸 전진시킨다.
                    # total=len(prompts)이므로 모든 시퀀스 완료 시 100%가 된다.

        if use_tqdm and pbar is not None:
            pbar.close()
            # [한국어] tqdm 프로그레스 바를 정상 종료한다. close() 없이 스크립트가 끝나면
            # 터미널에 잔여 출력이 남을 수 있다. with 문 대신 명시적 close()를 사용한 이유는
            # pbar가 조건부로 생성되어 컨텍스트 매니저 패턴이 어색하기 때문이다.

        # Sort outputs by sequence ID to match input order
        sorted_outputs: list[list[int]] = [
            outputs[seq_id] for seq_id in sorted(outputs.keys())
        ]
        # [한국어] outputs.keys()는 완료 순서로 삽입된 seq_id 집합이다.
        # sorted()로 seq_id 오름차순 정렬하면 add_request() 호출 순서 = 입력 prompts 순서가 복원된다.
        # 이유: seq_id는 Sequence 생성 시 전역 카운터에서 단조 증가하며 할당되기 때문이다.
        # 완료 순서와 입력 순서가 다를 수 있는 이유: 짧은 프롬프트는 Decode에서 먼저 완료되고,
        # KV 블록 부족으로 preempt된 시퀀스는 늦게 완료될 수 있다.

        # Decode token IDs to text
        texts = self.tokenizer.batch_decode(
            sorted_outputs, skip_special_tokens=True, clean_up_tokenization_spaces=True
        )
        # [한국어] HuggingFace tokenizer.batch_decode()로 토큰 ID 목록을 한꺼번에 텍스트로 변환한다.
        # skip_special_tokens=True: EOS, PAD, BOS 등 특수 토큰을 텍스트에 포함하지 않는다.
        # clean_up_tokenization_spaces=True: BPE 토크나이저의 공백 아티팩트(예: " ▁")를 정리한다.
        # batch_decode는 단일 decode()를 N번 호출하는 것보다 약간 효율적이다.
        result_dicts: list[dict[str, str | list[int]]] = [
            {"text": text, "token_ids": token_ids}
            for text, token_ids in zip(texts, sorted_outputs, strict=False)
        ]
        # [한국어] 텍스트와 토큰 ID를 딕셔너리로 묶어 최종 반환값을 구성한다.
        # texts[i]와 sorted_outputs[i]는 동일 입력 프롬프트 i의 결과이므로 zip으로 대응시킨다.
        # 반환 타입 list[OutputDict] = list[dict[str, str | list[int]]].

        return result_dicts
        # [한국어] 입력 prompts와 동일한 순서로 정렬된 결과 딕셔너리 목록을 반환한다.
        # 호출자(LLM.generate())는 이 목록을 그대로 사용자에게 반환한다.
