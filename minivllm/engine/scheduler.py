# [한국어 설명] 시퀀스 스케줄링 및 KV 캐시 블록 할당 관리자 (scheduler.py)
#
# === 파일의 역할 ===
# 이 파일은 LLM 추론 엔진에서 "어떤 요청을 이번 GPU 스텝에서 처리할지"를 결정하는
# 스케줄러(Scheduler)를 구현한다. 스케줄러는 크게 두 가지 역할을 수행한다.
# 첫째, 두 단계(Prefill / Decode)로 나뉘는 LLM 추론의 실행 순서를 제어한다.
# 둘째, BlockManager를 통해 각 시퀀스의 KV 캐시 블록을 할당·해제·선점(preempt)하여
# GPU 메모리 한도 안에서 최대 처리량을 달성한다.
# 메모리가 부족할 때는 가장 최근에 배정된 시퀀스를 먼저 희생(선점)해,
# 오래된 시퀀스의 전진 진도(forward progress)를 보장한다.
#
# === 전체 아키텍처에서의 위치 ===
# 호출 체인:
#   LLMEngine.step() [llm_engine.py]
#       → Scheduler.schedule()      ← 이 파일
#       → Scheduler.postprocess()   ← 이 파일
#   ModelRunner / InferenceExecutor 는 Scheduler 가 반환한 시퀀스 목록을 받아 GPU 연산 실행.
#
# 실행 컨텍스트:
#   Rank 0 (메인 프로세스) 에서만 실행된다.
#   Rank 1..N-1 worker 는 스케줄링 로직에 관여하지 않는다.
#   schedule()과 postprocess()는 단일 스레드에서 순차적으로 호출되므로
#   별도 락(lock) 없이 deque를 안전하게 조작할 수 있다.
#
# 두 단계 스케줄링 정책 요약:
#   1. Prefill 우선: schedule()은 먼저 _schedule_prefill()을 시도한다.
#      Prefill이 하나라도 스케줄되면 그 스텝은 전용 Prefill 스텝이 된다.
#      Prefill과 Decode를 같은 스텝에 혼합하지 않는다 (mini-vLLM 단순화 설계).
#   2. Decode 단계: Prefill 대상이 없을 때만 _schedule_decode()를 실행한다.
#      KV 블록이 부족하면 running 큐 끝(가장 최근)의 시퀀스를 선점하여 공간을 확보한다.
#
# === 타 모듈과의 연결 ===
# 의존 모듈:
#   - minivllm/engine/block_manager.py (BlockManager):
#     KV 캐시 블록 풀을 관리. allocate()/deallocate()/can_allocate()/
#     can_append()/may_append()/get_num_free_blocks() API를 통해 블록 수명 제어.
#   - minivllm/engine/sequence.py (Sequence, SequenceStatus):
#     요청 1개의 상태(토큰 목록, 블록 테이블, 상태 머신). 스케줄러는 상태를
#     WAITING → RUNNING → FINISHED 로 전이시킨다.
#   - minivllm/config.py (Config): max_num_seqs, max_num_batched_tokens, eos,
#     num_kvcache_blocks, kvcache_block_size 등 전역 설정을 읽는다.
#   - minivllm/utils/logger_utils.py (get_logger): 선점/디버그 이벤트 로깅.
#
# 이 파일에 의존하는 모듈:
#   - minivllm/engine/llm_engine.py (LLMEngine):
#     step() 안에서 schedule() → GPU 실행 → postprocess() 순으로 호출.
#
# 데이터 흐름:
#   add(sequence) → waiting 큐 투입
#   schedule() → (scheduled_seqs, is_prefill) 반환 → LLMEngine이 GPU 실행에 전달
#   postprocess(seqs, token_ids) → 각 시퀀스에 토큰 추가 + 완료 시 자원 해제
#
# === 주요 함수/구조체 요약 ===
# Scheduler.__init__()  : Config로부터 파라미터 초기화, BlockManager 생성, 큐 초기화.
# Scheduler.add()       : 새 시퀀스를 waiting 큐에 투입. tokenize 후 LLMEngine이 호출.
# Scheduler.schedule()  : 핵심 스케줄링 진입점. Prefill 우선 → Decode 순서로 시도.
# Scheduler._schedule_prefill() : waiting 큐에서 FIFO로 Prefill 대상 선발, 블록 할당.
# Scheduler._schedule_decode()  : running 큐에서 Decode 대상 선발, 선점 처리.
# Scheduler.preempt()   : 선점 대상 시퀀스의 KV 블록 해제 후 waiting 큐 앞에 복귀.
# Scheduler.postprocess(): GPU가 생성한 토큰을 시퀀스에 추가, 완료 판정 및 자원 해제.

"""Scheduler module for managing sequence scheduling and KV cache allocation.

This module provides the Scheduler class which handles scheduling sequences
for prefill and decode phases, managing the KV cache blocks through the
BlockManager, and handling sequence preemption when needed.

Scheduling Strategy:
    The scheduler implements a two-phase policy:

    1. Prefill Phase:
       - Processes new sequences with their full prompts
       - Computes initial KV cache for each sequence
       - Schedules as many sequences as batch/cache constraints allow
       - Priority: FIFO (first-in-first-out)

    2. Decode Phase:
       - Generates one token per running sequence
       - Uses cached KV values from previous steps
       - Handles cache pressure via sequence preemption
       - Priority: Fair scheduling among running sequences

Preemption Policy:
    When KV cache is exhausted:
    - Preempt the most recently scheduled sequence
    - Deallocate its cache blocks
    - Move back to waiting queue
    - Will be rescheduled when cache space is available

    This ensures:
    - Forward progress for older sequences
    - Fair treatment of all sequences
    - Efficient cache utilization

Performance Considerations:
    - Prefill is compute-bound (large batches preferred)
    - Decode is memory-bound (cache size limits batch)
    - Balancing prefill/decode affects throughput
    - Cache pressure may cause sequence starvation
"""

# [한국어] Python 3.10 이하에서도 `from __future__ import annotations`를 통해
# 타입 힌트에서 `list[Sequence]` 같은 PEP 585 표현을 사용할 수 있도록 한다.
# 런타임에서 어노테이션이 문자열로 지연 평가되므로 순환 임포트 문제도 완화된다.
from __future__ import annotations

# [한국어] collections.deque: 양쪽 끝에서 O(1) 삽입/삭제를 제공하는 이중 연결 리스트 기반 큐.
# waiting/running 큐로 사용한다. list보다 popleft()가 O(1)이므로 FIFO 큐에 적합하다.
from collections import deque

# [한국어] Config: 엔진 전역 설정 객체. max_num_seqs, max_num_batched_tokens, eos,
# num_kvcache_blocks, kvcache_block_size 등 스케줄링에 필요한 파라미터를 담고 있다.
from minivllm.config import Config
# [한국어] BlockManager: KV 캐시 블록 풀(pool) 관리자.
# allocate/deallocate/can_allocate/can_append/may_append API로 블록 수명을 제어한다.
# 내부적으로 프리픽스 캐시(xxhash), 참조 카운트(ref_count), CoW(Copy-on-Write)를 구현한다.
from minivllm.engine.block_manager import BlockManager
# [한국어] Sequence: 요청 1개의 추론 상태 단위 (토큰 목록, 블록 테이블, 상태 머신).
# SequenceStatus: WAITING(대기) / RUNNING(실행 중) / FINISHED(완료) 3개 상태 enum.
from minivllm.engine.sequence import Sequence, SequenceStatus
# [한국어] get_logger: 모듈명 기반 표준 logger 팩토리.
# DEBUG 레벨은 Prefill 차단 사유, INFO 레벨은 선점 이벤트를 기록한다.
from minivllm.utils.logger_utils import get_logger

# [한국어] 모듈 레벨 logger 인스턴스 생성.
# __name__ == "minivllm.engine.scheduler" 로 로그 출처가 명확히 식별된다.
logger = get_logger(__name__)

# [한국어] 공개 API 목록. `from minivllm.engine.scheduler import *` 시
# Scheduler 클래스만 노출한다.
__all__ = ["Scheduler"]


# [한국어]
# Scheduler - 시퀀스 스케줄링 및 KV 캐시 블록 할당 관리 클래스
#
# 이 클래스는 LLM 추론 엔진의 "제어 센터"로, 두 가지 핵심 책임을 진다.
# (1) 어떤 시퀀스를 이번 스텝에서 실행할지 결정한다 (schedule 메서드).
# (2) GPU 메모리(KV 캐시 블록)를 가용 범위 안에서 최대한 활용하도록 관리한다.
#
# 상태 머신 전이:
#   add(seq) → waiting
#   _schedule_prefill() → waiting → running (WAITING → RUNNING, 블록 할당)
#   _schedule_decode()  → running 내 유지 (블록 부족 시 preempt → waiting 복귀)
#   postprocess()       → running → 제거 (RUNNING → FINISHED, 블록 해제)
#
# 스레드 안전성:
#   단일 프로세스(Rank 0)에서 단일 스레드로 실행되므로 내부 자료구조는 락 없이 사용한다.
#
# 호출 체인:
#   LLMEngine.step()
#       → Scheduler.schedule()           ← 스케줄링 결정
#       → InferenceExecutor(GPU 연산)    ← 스케줄러 외부
#       → Scheduler.postprocess()        ← 토큰 반영 + 완료 처리
class Scheduler:
    """Schedules sequences for execution and manages KV cache allocation.

    The scheduler implements a two-phase scheduling policy:
    1. Prefill phase: Process new sequences, computing initial KV cache
    2. Decode phase: Generate one token per sequence, filling KV cache

    This policy balances compute and memory efficiency by:
    - Maximizing compute utilization during prefill
    - Maintaining decode throughput with memory constraints
    - Preempting sequences when cache memory is exhausted
    - Using fair scheduling when multiple sequences are ready

    Attributes:
        max_num_seqs: Maximum sequences in a single batch.
        max_num_batched_tokens: Maximum total tokens per batch.
        eos: End-of-sequence token ID for generation termination.
        block_manager: Manages KV cache block allocation.
        waiting: Queue of sequences awaiting initialization.
        running: Queue of sequences currently being decoded.
    """

    # [한국어]
    # __init__ - 스케줄러 초기화
    #
    # @config: LLMEngine이 로드한 전역 설정 객체.
    #          max_num_seqs, max_num_batched_tokens, eos, num_kvcache_blocks,
    #          kvcache_block_size 필드를 직접 참조한다.
    # @return: None (생성자)
    #
    # Config에서 스케줄링 파라미터를 추출하고, BlockManager와 두 개의 큐를 초기화한다.
    # BlockManager는 GPU VRAM의 KV 캐시 블록 풀 전체를 여기서 한 번만 생성한다.
    # 이후 모든 블록 할당/해제는 block_manager를 통해 이루어진다.
    #
    # 실행 컨텍스트: Rank 0 메인 프로세스에서 LLMEngine 초기화 시점에 단 1회 호출.
    #
    # 호출 체인:
    #   LLMEngine.__init__() → [이 함수] → BlockManager.__init__()
    def __init__(self, config: Config) -> None:
        """Initialize the scheduler.

        Args:
            config: Engine configuration containing scheduling parameters.

        Raises:
            ValueError: If configuration is invalid.
        """
        self.max_num_seqs: int = config.max_num_seqs
        # [한국어] 한 배치에 동시에 처리할 수 있는 최대 시퀀스 수.
        # 설정자: __init__()에서 Config.max_num_seqs로 초기화. 이후 변경 없음.
        # 읽는 자: _schedule_prefill()/_schedule_decode()에서 num_seqs 카운터의 상한으로 사용.
        # 값 범위: 양의 정수. 클수록 처리량 증가하지만 KV 캐시 메모리 소모 증가.
        # 동기화: 읽기 전용 상수. schedule() 실행 중 변경되지 않으므로 락 불필요.

        self.max_num_batched_tokens: int = config.max_num_batched_tokens
        # [한국어] Prefill 배치 내 총 처리 토큰 수 상한 (캐시 히트 토큰 제외).
        # 설정자: __init__()에서 Config.max_num_batched_tokens로 초기화. 이후 변경 없음.
        # 읽는 자: _schedule_prefill()에서 num_batched_tokens 누적 합산의 상한으로 사용.
        # 값 범위: 양의 정수 (보통 max_num_seqs × 평균 프롬프트 길이 이상으로 설정).
        # 동기화: 읽기 전용 상수. 락 불필요.
        # 주의: 프리픽스 캐시 히트 토큰(num_cached_tokens)은 실제 GPU 연산이 필요 없으므로
        #       이 상한 계산에서 제외한다 (실제 연산 토큰 기준 상한).

        self.eos: int = config.eos
        # [한국어] 생성 종료 토큰(EOS, End-of-Sequence)의 토큰 ID.
        # 설정자: __init__()에서 Config.eos로 초기화. tokenizer의 eos_token_id와 일치.
        # 읽는 자: postprocess()에서 생성된 token_id와 비교해 시퀀스 종료 여부를 판정.
        # 값 범위: 0 이상의 정수 (모델마다 다름, 예: GPT2=50256, Qwen2=151643).
        # 동기화: 읽기 전용 상수. 락 불필요.
        # 예외: Sequence.ignore_eos=True이면 EOS 토큰을 받아도 종료하지 않는다.

        self.block_manager: BlockManager = BlockManager(
            config.num_kvcache_blocks, config.kvcache_block_size
        )
        # [한국어] KV 캐시 블록 풀 관리자 인스턴스.
        # 설정자: __init__()에서 num_kvcache_blocks(전체 블록 수)와
        #         kvcache_block_size(블록당 토큰 수)로 BlockManager 생성.
        # 읽는 자: _schedule_prefill() (can_allocate, allocate),
        #           _schedule_decode() (can_append, may_append),
        #           preempt() (deallocate),
        #           postprocess() (deallocate),
        #           schedule() 내 디버그 출력 (get_num_free_blocks).
        # 값 범위: 생성 후 내부 상태(free_block_ids, used_block_ids, hash_to_block_id)가
        #           변화하며, 최대 num_kvcache_blocks 개의 블록을 관리한다.
        # 동기화: schedule()과 postprocess() 모두 단일 스레드에서 호출되므로 락 불필요.

        self.waiting: deque[Sequence] = deque()
        # [한국어] Prefill을 기다리는 시퀀스 큐 (FIFO 대기열).
        # 설정자: add()에서 append(), preempt()에서 appendleft()로 원소 추가.
        #         _schedule_prefill()에서 popleft()로 원소 제거.
        # 읽는 자: _schedule_prefill()이 큐 앞에서 시퀀스를 꺼내 Prefill 대상으로 선발.
        #           is_finished()가 큐 비어 있음 여부로 종료 판정.
        #           schedule()의 안전 체크에서 len(self.waiting)으로 진단 정보 생성.
        # 값 범위: 0개~무한대의 Sequence 객체. 상태는 WAITING.
        # 동기화: 단일 스레드 접근. 락 불필요.
        # 선점 복귀: preempt()는 appendleft()로 큐 앞에 삽입해 다음 사이클에서 우선 재시도.

        self.running: deque[Sequence] = deque()
        # [한국어] 현재 Decode 중인 시퀀스 큐 (실행 큐).
        # 설정자: _schedule_prefill()에서 Prefill 완료 후 append()로 추가.
        #         _schedule_decode()에서 popleft()로 꺼내고 extendleft()로 복원.
        #         _schedule_decode()에서 선점 시 pop()으로 제거.
        #         postprocess()에서 완료 시 remove()로 제거.
        # 읽는 자: _schedule_decode()가 Decode 대상 순서를 결정.
        #           is_finished()가 큐 비어 있음 여부로 종료 판정.
        # 값 범위: 0개~max_num_seqs 개의 Sequence 객체. 상태는 RUNNING.
        # 동기화: 단일 스레드 접근. 락 불필요.
        # 순서 의미: 큐 앞(왼쪽)이 가장 오래된(oldest) 시퀀스. Decode 선점 시에는
        #            큐 끝(오른쪽, pop())에서 가장 최신 시퀀스를 희생하여 앞 시퀀스의
        #            전진 진도(forward progress)를 보장한다.

    # [한국어]
    # is_finished - 모든 시퀀스가 완료되었는지 확인
    #
    # @return: bool — waiting과 running이 모두 비어 있으면 True (더 처리할 시퀀스 없음).
    #          False이면 아직 처리 중인 시퀀스가 있음을 의미한다.
    #
    # 이 함수는 LLMEngine.step() 루프의 종료 조건으로 사용된다.
    # waiting이 비어 있어도 running에 시퀀스가 남아 있으면 Decode를 계속해야 하므로,
    # 두 큐 모두 비어 있어야 True를 반환한다.
    #
    # 실행 컨텍스트: Rank 0, 단일 스레드.
    #
    # 호출 체인:
    #   LLMEngine.step() → [이 함수]
    #   schedule() → [이 함수] (안전 체크)
    def is_finished(self) -> bool:
        """Check if all sequences have finished generation.

        Returns:
            True if no sequences are waiting or running.
        """
        return not self.waiting and not self.running
        # [한국어] Python에서 빈 deque는 falsy(거짓값)이므로
        # `not deque()` → True, `not deque([x])` → False.
        # 두 조건이 모두 True(둘 다 비어 있음)일 때만 True를 반환한다.

    # [한국어]
    # add - 새로운 시퀀스를 대기 큐에 추가
    #
    # @sequence: LLMEngine.add_request()에서 토크나이즈 후 생성한 Sequence 객체.
    #            상태는 SequenceStatus.WAITING.
    # @return: None
    #
    # 사용자 요청이 들어오면 LLMEngine이 토크나이즈하여 Sequence를 생성하고,
    # 이 메서드를 호출해 waiting 큐에 투입한다.
    # waiting 큐는 FIFO이므로 먼저 추가된 시퀀스가 먼저 Prefill 대상이 된다.
    #
    # 실행 컨텍스트: Rank 0, 단일 스레드.
    #
    # 호출 체인:
    #   LLMEngine.add_request() → [이 함수] → self.waiting.append()
    def add(self, sequence: Sequence) -> None:
        """Add a new sequence to the waiting queue.

        Args:
            sequence: Sequence to add for processing.
        """
        self.waiting.append(sequence)
        # [한국어] deque.append()는 O(1). 큐의 오른쪽(tail)에 삽입하여 FIFO 순서를 유지한다.
        # 이후 _schedule_prefill()이 popleft()(왼쪽, head)로 꺼내므로 FIFO가 보장된다.

    # [한국어]
    # schedule - 현재 추론 스텝에서 처리할 시퀀스를 결정하는 핵심 스케줄링 함수
    #
    # @return: tuple[list[Sequence], bool]
    #   - list[Sequence]: 이번 스텝에서 GPU에 전달할 시퀀스 목록.
    #   - bool: True → Prefill 스텝 (waiting → running, KV 캐시 초기 할당).
    #           False → Decode 스텝 (running 유지, 토큰 1개 생성).
    #
    # 두 단계 정책 상세:
    #   Phase 1 (Prefill 우선):
    #     _schedule_prefill()을 먼저 시도한다. Prefill 시퀀스가 하나라도 있으면
    #     해당 목록을 즉시 반환하고 Decode를 시도하지 않는다.
    #     이유: Prefill은 GPU 연산 집약적(compute-bound). 전용 스텝으로 분리하면
    #     GPU 활용률이 극대화된다. mini-vLLM은 Prefill+Decode 혼합 배치를 지원하지 않는다.
    #
    #   Phase 2 (Decode):
    #     Prefill 대상이 없을 때만 _schedule_decode()를 실행한다.
    #     KV 블록 부족 시 선점(preemption)이 내부에서 처리된다.
    #
    #   안전 체크:
    #     두 단계 모두 아무것도 스케줄되지 않고 is_finished()도 false인 비정상 상황을 감지.
    #     이론상 발생 불가하지만, 구현 버그 디버깅을 위해 상세 오류 메시지를 포함한다.
    #
    # 실행 컨텍스트: Rank 0, 단일 스레드. LLMEngine.step() 루프에서 반복 호출.
    #
    # 호출 체인:
    #   LLMEngine.step() → [이 함수] → _schedule_prefill() 또는 _schedule_decode()
    def schedule(self) -> tuple[list[Sequence], bool]:
        """Schedule sequences for the current inference step.

        This method implements the two-phase scheduling policy:

        Phase 1 - Prefill: Process waiting sequences with their full prompt,
        computing initial KV cache. Continues until:
        - No more waiting sequences
        - Batch size limit reached
        - Token limit reached
        - Cache memory exhausted

        Phase 2 - Decode: Generate one token for running sequences. Handles
        cache memory constraints by preempting sequences if needed.

        Returns:
            A tuple containing:
            - List of sequences to process this step
            - Boolean: True for prefill phase, False for decode

        Raises:
            AssertionError: If scheduling invariants are violated.
        """
        if self.is_finished():
            raise RuntimeError("No sequences scheduled")
            # [한국어] 빈 상태에서 schedule()이 호출되면 RuntimeError를 발생시킨다.
            # LLMEngine은 while not scheduler.is_finished(): 루프로 이 조건을 방지해야 하지만,
            # 방어적 프로그래밍으로 명시적 오류를 낸다.

        # Phase 1: Prefill phase for waiting sequences
        scheduled_sequences = self._schedule_prefill()
        # [한국어] Prefill 대상 시퀀스를 선발한다. waiting 큐에서 FIFO로 꺼내
        # 배치 토큰/시퀀스 수 상한과 KV 블록 가용성을 검사하여 선발 가능한 시퀀스 목록을 반환.
        # 선발된 시퀀스는 이미 running 큐로 이동하고 KV 블록이 할당된 상태다.
        if scheduled_sequences:
            return scheduled_sequences, True
            # [한국어] Prefill 시퀀스가 1개라도 있으면 Prefill 스텝임을 나타내는 True와 함께 반환.
            # 이 스텝에서 Decode는 실행하지 않는다 (Prefill 전용 스텝).

        # Phase 2: Decode phase for running sequences
        scheduled_sequences = self._schedule_decode()
        # [한국어] Prefill 대상이 없을 때만 Decode를 시도한다.
        # running 큐에서 시퀀스를 선발하고, KV 블록이 부족하면 내부적으로 선점을 수행한다.
        if scheduled_sequences:
            return scheduled_sequences, False
            # [한국어] Decode 시퀀스 목록과 Decode 스텝임을 나타내는 False를 반환.

        # Safety check: ensure we scheduled something
        if not self.is_finished():
            # This should never happen if is_finished() is checked properly
            # Provide detailed debugging information
            error_msg = (
                "No sequences scheduled, but scheduler is not finished. "
                f"State: waiting={len(self.waiting)}, running={len(self.running)}, "
                f"max_num_seqs={self.max_num_seqs}, max_num_batched_tokens={self.max_num_batched_tokens}"
            )
            # [한국어] 비정상 상태 기본 메시지 구성.
            # waiting/running 큐 크기와 배치 한도를 포함해 원인 파악에 도움을 준다.
            if self.waiting:
                first_waiting = self.waiting[0]
                error_msg += f", first_waiting_seq_len={len(first_waiting)}"
                # [한국어] waiting 큐에 시퀀스가 있는데 Prefill에 실패한 경우,
                # 첫 번째 시퀀스의 길이를 출력해 max_num_batched_tokens 초과 여부를 확인할 수 있다.
            if self.running:
                error_msg += (
                    f", running_seq_lens={[len(s) for s in list(self.running)[:5]]}"
                )
                # [한국어] running 큐에 시퀀스가 있는데 Decode에 실패한 경우,
                # 최대 5개 시퀀스의 길이를 출력해 can_append 실패 원인을 추정할 수 있다.
            raise RuntimeError(error_msg)
            # [한국어] 이 경로는 이론상 도달 불가하다.
            # is_finished()가 False인데 Prefill도 Decode도 아무것도 선발되지 않으면
            # 스케줄러 로직에 버그가 있다는 뜻이므로 RuntimeError로 즉시 중단한다.

        return [], False
        # [한국어] is_finished()가 True인 경우(waiting과 running 모두 비어 있음).
        # 정상적인 완료 상태이므로 빈 목록과 False(Decode 플래그)를 반환한다.
        # LLMEngine은 이 반환값을 받으면 루프를 종료한다.

    # [한국어]
    # _schedule_prefill - waiting 큐에서 Prefill 대상 시퀀스를 선발하는 내부 메서드
    #
    # @return: list[Sequence] — 이번 Prefill 스텝에서 처리할 시퀀스 목록.
    #          비어 있으면 Prefill 대상 없음 (Decode로 넘어감).
    #
    # 동작 과정:
    #   1. waiting 큐 앞에서 시퀀스를 하나씩 꺼내(peek) 다음 두 조건을 검사한다.
    #      - 배치 토큰 수 상한: num_batched_tokens + len(seq) > max_num_batched_tokens
    #        (캐시 히트 토큰은 num_cached_tokens로 빼서 실제 연산 토큰만 카운트)
    #      - KV 블록 가용성: block_manager.can_allocate(seq)
    #   2. 두 조건 중 하나라도 실패하면 즉시 break (이후 시퀀스도 중단).
    #      이유: FIFO 큐이므로 앞 시퀀스가 들어가야 뒤 시퀀스도 배치에 포함될 수 있음.
    #   3. 조건 통과 시: 블록 할당 → num_batched_tokens 갱신 → 상태 RUNNING으로 변경
    #      → waiting에서 popleft() → running에 append() → 반환 목록에 추가.
    #   4. num_seqs가 max_num_seqs에 도달하면 루프 종료.
    #
    # 실행 컨텍스트: Rank 0, 단일 스레드. schedule()에서만 호출.
    #
    # 호출 체인:
    #   schedule() → [이 함수] → block_manager.can_allocate()
    #                           → block_manager.allocate()
    def _schedule_prefill(self) -> list[Sequence]:
        """Schedule waiting sequences for prefill."""
        # Phase 1: Prefill phase for waiting sequences
        # Process new sequences with their full prompt to compute initial KV cache

        scheduled_sequences: list[Sequence] = []
        # [한국어] 이번 Prefill 스텝에서 선발된 시퀀스를 담는 반환 목록.
        # 초기값은 빈 리스트. 루프를 돌며 조건을 통과한 시퀀스가 추가된다.

        num_seqs: int = 0
        # [한국어] 현재 배치에 누적된 시퀀스 수. max_num_seqs를 초과하면 루프 종료.
        # Prefill과 Decode 모두 이 카운터를 사용하지만, 이 함수에서는 Prefill 전용으로 관리한다.

        num_batched_tokens: int = 0
        # [한국어] 현재 배치에 누적된 처리 토큰 수 (프리픽스 캐시 히트 토큰 제외).
        # 설명: Prefill은 프롬프트 전체 토큰을 한 번에 처리하므로 한 시퀀스가 수백~수천
        # 토큰을 소비할 수 있다. 이 상한(max_num_batched_tokens)을 초과하면 GPU 메모리나
        # 연산 시간이 한도를 벗어날 수 있으므로 배치 진입을 차단한다.

        while self.waiting and num_seqs < self.max_num_seqs:
            # [한국어] waiting 큐가 비어 있지 않고, 아직 최대 시퀀스 수에 도달하지 않은 동안 반복.
            sequence: Sequence = self.waiting[0]
            # [한국어] waiting 큐의 맨 앞 시퀀스를 peek(꺼내지 않고 참조)한다.
            # popleft()가 아닌 인덱스 접근(O(1))이므로, 조건 실패 시 큐에 그대로 남아 있다.

            # Check if sequence fits in current batch constraints
            # - Total token limit (including cached tokens)
            # - Available KV cache blocks
            if num_batched_tokens + len(
                sequence
            ) > self.max_num_batched_tokens or not self.block_manager.can_allocate(
                sequence
            ):
                # [한국어] 두 가지 조건 중 하나라도 실패하면 이 시퀀스를 배치에 포함하지 않는다.
                # 조건 1: num_batched_tokens + len(sequence) > max_num_batched_tokens
                #   → 이 시퀀스를 추가하면 배치 토큰 수 상한 초과. GPU 연산량 제한 목적.
                #   → len(sequence): 시퀀스 전체 토큰 수 (프롬프트 + 지금까지 생성된 토큰).
                #   → 주의: num_batched_tokens는 나중에 캐시 히트 토큰(num_cached_tokens)을 빼서
                #     실제 GPU 연산이 필요한 토큰만 카운트하지만, 여기서 peek 검사는 전체 길이로 한다.
                # 조건 2: not block_manager.can_allocate(sequence)
                #   → 이 시퀀스에 필요한 KV 블록을 할당할 여유 공간 부족.
                #   → can_allocate()는 시퀀스가 필요로 하는 블록 수와 프리 블록 수를 비교한다.
                logger.debug(
                    f"Cannot schedule sequence {sequence.seq_id} (prefill): "
                    f"len={len(sequence)}, "
                    f"tokens={num_batched_tokens + len(sequence)}/{self.max_num_batched_tokens}, "
                    f"free_blocks={self.block_manager.get_num_free_blocks()}"
                )
                # [한국어] 차단된 시퀀스의 ID, 길이, 토큰 사용량, 잔여 블록 수를 DEBUG 레벨로 기록.
                # 프로덕션에서는 출력되지 않지만, 스케줄링 튜닝 시 병목 원인 파악에 유용하다.
                break
                # [한국어] 현재 시퀀스에서 즉시 루프 종료. 이후 waiting 큐에 있는 시퀀스도 시도하지 않는다.
                # 이유: FIFO 큐이므로 앞 시퀀스가 이미 조건 실패 → 뒤 시퀀스는 더 크거나 같은
                # 블록이 필요할 가능성이 높으므로 추가 시도는 낭비다 (정확히는 FIFO 공정성 보장).

            num_seqs += 1
            # [한국어] 이번 배치에 추가된 시퀀스 수를 1 증가시킨다. max_num_seqs 상한 카운트용.

            # Allocate KV cache blocks for this sequence
            self.block_manager.allocate(sequence)
            # [한국어] 시퀀스가 필요로 하는 KV 캐시 블록을 물리 블록 풀에서 할당한다.
            # 내부적으로: (1) 프리픽스 캐시 히트 여부 확인 (hash 조회) → 히트 시 기존 블록 공유,
            # (2) 새 블록 필요 시 free_block_ids에서 꺼내 sequence.block_table에 추가,
            # (3) 히트된 블록의 ref_count 증가.
            # 이 호출 후 sequence.num_cached_tokens가 갱신된다.

            # Only count uncached tokens for batch size limit
            num_batched_tokens += len(sequence) - sequence.num_cached_tokens
            # [한국어] 실제 GPU 연산이 필요한 토큰 수만 num_batched_tokens에 누적한다.
            # len(sequence): 시퀀스 전체 토큰 수 (프롬프트 길이).
            # sequence.num_cached_tokens: 프리픽스 캐시 히트로 이미 KV가 준비된 토큰 수.
            #   → 프리픽스 캐시 히트 토큰은 재연산이 불필요하므로 GPU 연산량 상한에서 제외.
            #   → 예: len(seq)=512, num_cached_tokens=256이면 256 토큰만 실제 처리.
            # allocate() 호출 후 num_cached_tokens가 설정되므로, 이 순서가 반드시 지켜져야 한다.

            sequence.status = SequenceStatus.RUNNING
            # [한국어] 시퀀스 상태를 WAITING → RUNNING으로 변경.
            # 이 시점부터 이 시퀀스는 "실행 중" 상태이며, is_finished() 검사나
            # 선점(preempt) 로직에서 RUNNING으로 처리된다.

            # Move from waiting to running queue
            self.waiting.popleft()
            # [한국어] waiting 큐의 맨 앞에서 이 시퀀스를 제거한다. O(1) 연산.
            # 위에서 self.waiting[0]으로 peek한 시퀀스와 동일한 시퀀스가 제거된다.

            self.running.append(sequence)
            # [한국어] running 큐의 오른쪽(tail)에 시퀀스를 추가한다. O(1) 연산.
            # Decode 단계에서 popleft()로 왼쪽부터 처리하므로 FIFO 순서가 유지된다.

            scheduled_sequences.append(sequence)
            # [한국어] 반환 목록에도 추가한다.
            # schedule()이 이 목록을 LLMEngine에 전달하고, LLMEngine은 이를
            # InferenceExecutor에 넘겨 실제 GPU Prefill 연산을 수행한다.

        return scheduled_sequences
        # [한국어] 선발된 시퀀스 목록을 반환한다. 비어 있으면 Decode로 넘어간다.

    # [한국어]
    # _schedule_decode - running 큐에서 Decode 대상 시퀀스를 선발하는 내부 메서드
    #
    # @return: list[Sequence] — 이번 Decode 스텝에서 처리할 시퀀스 목록.
    #          비어 있으면 Decode 대상 없음 (정상 완료 또는 비정상 상황).
    #
    # 동작 과정:
    #   1. running 큐에서 popleft()로 시퀀스를 하나씩 꺼낸다.
    #   2. 해당 시퀀스에 KV 블록을 추가 할당할 수 있는지 can_append()로 확인한다.
    #   3. 할당 불가 시(KV 블록 부족):
    #      a. running 큐에 다른 시퀀스가 있으면 pop()(큐 끝, 가장 최신)을 선점한다.
    #         선점된 시퀀스는 preempt()를 통해 waiting 큐 앞으로 복귀한다.
    #         선점 후 can_append() 조건을 다시 검사한다 (while 루프 재진입).
    #      b. running 큐가 비어 있으면(유일한 시퀀스) 현재 시퀀스 자신을 선점하고 break.
    #   4. can_append() 통과 시(while-else): may_append()로 필요 시 새 블록 할당 후 선발.
    #   5. 루프 종료 후 선발된 시퀀스를 running 큐 앞(왼쪽)에 원래 순서로 복원한다.
    #
    # while-else 패턴 설명:
    #   Python의 while-else에서 else 블록은 "break 없이 루프가 끝났을 때" 실행된다.
    #   여기서 `while not can_append(): ... else: ...`는
    #   "can_append()가 True가 되어 while 조건이 거짓이 되었을 때(break 없이 탈출)"를 의미한다.
    #   break(현재 시퀀스 선점)가 발생하면 else 블록은 실행되지 않는다.
    #
    # 실행 컨텍스트: Rank 0, 단일 스레드. schedule()에서만 호출.
    #
    # 호출 체인:
    #   schedule() → [이 함수] → block_manager.can_append()
    #                           → preempt() (선점 시)
    #                           → block_manager.may_append() (정상 선발 시)
    def _schedule_decode(self) -> list[Sequence]:
        """Schedule running sequences for decode."""
        # Phase 2: Decode phase for running sequences
        # Generate one token per sequence while managing cache constraints
        scheduled_sequences: list[Sequence] = []
        # [한국어] 이번 Decode 스텝에서 선발된 시퀀스를 담는 반환 목록.
        # Prefill과 달리 Decode는 시퀀스당 토큰 1개만 생성하므로 토큰 카운터가 없다.

        num_seqs: int = 0
        # [한국어] 현재 배치에 누적된 시퀀스 수. max_num_seqs를 초과하면 루프 종료.

        while self.running and num_seqs < self.max_num_seqs:
            # [한국어] running 큐가 비어 있지 않고, 최대 시퀀스 수에 도달하지 않은 동안 반복.
            sequence: Sequence = self.running.popleft()
            # [한국어] running 큐의 맨 앞에서 시퀀스를 꺼낸다. O(1) 연산.
            # 루프 끝에서 선발된 시퀀스를 다시 running 큐 앞에 복원(extendleft)하므로,
            # popleft()로 꺼낸 시퀀스는 임시로 큐에서 분리된 상태다.

            # Ensure space for appending next token during decode
            # Handle cache pressure by preempting sequences when necessary
            while not self.block_manager.can_append(sequence):
                # [한국어] 현재 시퀀스에 다음 토큰을 위한 KV 블록을 추가할 수 없는 동안 반복.
                # can_append(sequence): 현재 마지막 블록이 꽉 찼고(블록 경계 도달 시 새 블록 필요),
                # 또는 새 블록을 할당할 여유 블록이 없을 때 False를 반환한다.
                # 이 상황은 KV 캐시 메모리 고갈을 의미한다.

                # If we cannot allocate KV cache for this sequence (insufficient resources),
                # try to preempt another sequence to free up space
                if self.running:
                    # Preempt another sequence to make space for current one
                    # This maintains fairness by preempting the most recently scheduled
                    # sequence (from the back of the queue), releasing its KV blocks
                    preempted_seq = self.running.pop()
                    # [한국어] running 큐의 맨 끝(오른쪽, 가장 최근에 추가된) 시퀀스를 꺼낸다.
                    # pop()은 deque의 오른쪽 끝에서 제거. O(1) 연산.
                    # "가장 최신" 시퀀스를 희생함으로써, 큐 앞에 있는 "오래된" 시퀀스의
                    # 전진 진도(forward progress)를 보장한다.
                    # 선점된 시퀀스는 나중에 waiting 앞에서 재시도되므로 영구 기아(starvation)는 없다.
                    self.preempt(preempted_seq)
                    # [한국어] 선점: KV 블록 해제 → 상태 WAITING → waiting 큐 앞에 복귀.
                    # 이후 while 루프가 can_append()를 다시 검사한다.
                    # 선점으로 블록이 회수되면 can_append()가 True가 되어 루프를 탈출한다.
                else:
                    # No other sequences available: preempt current sequence
                    # It will be rescheduled when cache space becomes available
                    # If there are no other sequences to preempt, we must preempt
                    # the current sequence and move it back to the waiting queue
                    self.preempt(sequence)
                    # [한국어] running 큐가 비어 있음 → 현재 시퀀스가 유일한 실행 중 시퀀스.
                    # 이 극단적 상황(단일 시퀀스인데 KV 블록 부족)에서는 현재 시퀀스 자신을 선점한다.
                    # 이후 waiting 큐에서 다음 스케줄 사이클을 기다린다.
                    break
                    # [한국어] break로 내부 while 루프(can_append 검사)를 탈출한다.
                    # break가 실행되면 while-else의 else 블록이 실행되지 않으므로
                    # 현재 시퀀스는 scheduled_sequences에 추가되지 않는다.
            else:
                # Sufficient cache space: prepare sequence for decode
                num_seqs += 1
                # [한국어] else 블록은 "break 없이 while 루프의 조건이 거짓이 되었을 때" 실행.
                # 즉, can_append()가 True가 되어 내부 while 루프를 정상 탈출한 경우.
                # 이번 배치에 포함된 시퀀스 수를 1 증가시킨다.

                # May allocate new block if we've crossed a block boundary
                self.block_manager.may_append(sequence)
                # [한국어] 필요 시 새 KV 블록을 할당한다 (may = 조건부).
                # Decode는 토큰을 1개씩 생성하며, 블록 경계를 넘는 토큰이 생성될 때만 새 블록이 필요.
                # 예: block_size=16, 현재 블록의 15번 슬롯까지 사용 중이면 다음 토큰에서 새 블록 필요.
                # can_append()가 True이고 블록 경계에 해당하면 실제 블록을 할당하고,
                # 그렇지 않으면 아무 작업도 하지 않는다.

                scheduled_sequences.append(sequence)
                # [한국어] 정상 선발된 시퀀스를 반환 목록에 추가한다.

        # Restore running sequences order (put back those not scheduled)
        if scheduled_sequences:
            self.running.extendleft(reversed(scheduled_sequences))
            # [한국어] 선발된 시퀀스를 running 큐 앞에 원래 순서로 복원한다.
            # 이유: 루프에서 popleft()로 꺼낸 시퀀스는 임시로 running 큐 밖에 있다.
            # GPU 연산 후에도 이 시퀀스들은 계속 Decode 중이므로 running 큐에 남아 있어야 한다.
            #
            # extendleft(iterable)의 동작:
            #   iterable의 각 원소를 하나씩 deque 왼쪽에 삽입한다.
            #   결과적으로 iterable의 "역순"이 deque 앞에 배치된다.
            #   따라서 reversed(scheduled_sequences)로 역순을 먼저 만들면
            #   extendleft 후 원래 순서(scheduled_sequences 순)가 deque 앞에 복원된다.
            #
            # 예: scheduled = [A, B, C]
            #   reversed → [C, B, A]
            #   extendleft: deque.appendleft(C) → deque.appendleft(B) → deque.appendleft(A)
            #   결과: deque = [A, B, C, ...]  ← 원래 순서 복원

        return scheduled_sequences
        # [한국어] Decode 대상 시퀀스 목록을 반환한다.
        # 이 목록은 schedule()을 통해 LLMEngine에 전달되고,
        # GPU Decode 연산 후 postprocess()의 인자로 사용된다.

    # [한국어]
    # preempt - KV 캐시 메모리 부족으로 인해 시퀀스를 선점(preemption)하는 메서드
    #
    # @sequence: 선점할 Sequence 객체. _schedule_decode()에서 running.pop() 또는
    #            현재 처리 중인 시퀀스 자신이 전달된다.
    # @return: None
    #
    # 선점이란 실행 중인 시퀀스를 강제로 중단하고 KV 블록을 해제한 뒤,
    # 나중에 다시 처음부터(recomputation) 또는 프리픽스 캐시로 빠르게 재개할 수 있도록
    # waiting 큐에 되돌리는 과정이다.
    #
    # 동작 단계:
    #   1. 로그: INFO 레벨로 선점 사실과 seq_id를 기록한다.
    #   2. 상태 변경: RUNNING → WAITING.
    #   3. 블록 해제: block_manager.deallocate(sequence)
    #      → ref_count 감소; 공유 블록(프리픽스 캐시)은 ref_count가 0이 되어야 실제 회수.
    #      → 이후 다른 시퀀스가 동일 프리픽스를 요청하면 이 블록이 재활용될 수 있음.
    #   4. 큐 복귀: waiting.appendleft(sequence)
    #      → 큐 앞에 삽입하여 다음 Prefill 사이클에서 우선적으로 재시도.
    #      → appendleft는 O(1). 여러 시퀀스가 선점되면 마지막 선점된 것이 큐 맨 앞에 위치.
    #
    # 실행 컨텍스트: Rank 0, 단일 스레드. _schedule_decode()에서만 호출.
    #
    # 호출 체인:
    #   _schedule_decode() → [이 함수] → block_manager.deallocate()
    #                                   → self.waiting.appendleft()
    def preempt(self, sequence: Sequence) -> None:
        """Preempt a sequence due to cache memory constraints.

        Preempted sequences are returned to the waiting queue and will
        be re-executed from scratch (recomputation) when cache space is available.
        Any previously cached blocks for this sequence are released, but may be
        recovered via prefix caching if they haven't been overwritten.

        Args:
            sequence: Sequence to preempt.
        """
        logger.info(
            "Preempting sequence %d due to memory constraints.", sequence.seq_id
        )
        # [한국어] 선점 이벤트를 INFO 레벨로 기록한다.
        # 선점은 비정상적인 상황(메모리 부족)이므로 DEBUG보다 높은 INFO 레벨을 사용한다.
        # sequence.seq_id로 어떤 시퀀스가 선점되었는지 추적할 수 있다.

        sequence.status = SequenceStatus.WAITING
        # [한국어] 시퀀스 상태를 RUNNING → WAITING으로 되돌린다.
        # 이 시점부터 이 시퀀스는 "대기 중" 상태이며,
        # 다음 _schedule_prefill()에서 다시 Prefill 대상으로 선발될 수 있다.

        self.block_manager.deallocate(sequence)
        # [한국어] 이 시퀀스가 점유한 KV 캐시 블록의 참조 카운트를 감소시킨다.
        # 내부 동작:
        #   - 각 블록의 ref_count를 1 감소.
        #   - ref_count가 0이 된 블록은 free_block_ids로 반환되어 다른 시퀀스에 재할당 가능.
        #   - ref_count > 0인 블록은 다른 시퀀스와 공유 중(프리픽스 캐시)이므로 실제 회수 안 됨.
        # 재스케줄 시:
        #   - allocate()에서 동일한 프리픽스 해시를 가진 블록을 발견하면 재활용(캐시 히트).
        #   - 블록이 이미 다른 시퀀스에 덮어씌워졌다면 처음부터 재계산(recomputation).
        # sequence.block_table도 여기서 초기화된다.

        self.waiting.appendleft(sequence)
        # [한국어] waiting 큐의 맨 앞(왼쪽)에 선점된 시퀀스를 삽입한다.
        # appendleft는 O(1) 연산.
        # 큐 앞에 넣는 이유: 이 시퀀스는 이미 일부 처리가 되었으므로,
        # 새 요청보다 우선순위를 높여 다음 사이클에서 빠르게 재시도한다.
        # 단, 여러 시퀀스가 연속으로 선점되면 마지막 선점된 시퀀스가 큐 최앞에 위치하므로
        # 선점 역순으로 재시도된다.

    # [한국어]
    # postprocess - GPU가 생성한 토큰을 시퀀스에 반영하고 완료 여부를 처리하는 메서드
    #
    # @sequences: 이번 스텝에서 처리된 Sequence 목록 (schedule()이 반환한 목록과 동일).
    # @token_ids: 각 시퀀스에 대해 GPU가 생성한 토큰 ID 목록.
    #             sequences[i] ↔ token_ids[i] 대응이 보장되어야 한다.
    # @return: None
    #
    # 동작 단계 (시퀀스별로 반복):
    #   1. sequence.append_token(token_id): 새 토큰을 시퀀스의 token_ids에 추가.
    #   2. EOS 판정: 생성된 토큰이 EOS 토큰이고 ignore_eos=False이면 종료.
    #   3. 최대 길이 판정: num_completion_tokens >= max_tokens이면 종료.
    #   4. 종료 시: RUNNING → FINISHED, 블록 해제, running 큐에서 제거.
    #
    # 주의사항:
    #   - zip(..., strict=True): 두 목록의 길이가 다르면 ValueError 발생.
    #     sequences와 token_ids의 개수가 반드시 일치해야 한다.
    #   - running.remove(sequence): O(n) 선형 탐색.
    #     단, 완료 시퀀스는 스텝당 드물므로 성능 영향은 미미하다.
    #   - deallocate() 후 remove() 순서: 블록을 먼저 해제하고 큐에서 제거.
    #     역순이면 미해제 상태로 참조가 소실될 위험이 있다.
    #
    # 실행 컨텍스트: Rank 0, 단일 스레드. LLMEngine.step()이 GPU 연산 후 호출.
    #
    # 호출 체인:
    #   LLMEngine.step() → (GPU 연산) → [이 함수] → sequence.append_token()
    #                                               → block_manager.deallocate()
    #                                               → self.running.remove()
    def postprocess(self, sequences: list[Sequence], token_ids: list[int]) -> None:
        """Update sequences with newly generated tokens and handle completion.

        This method:
        1. Appends new tokens to each sequence
        2. Checks for sequence completion (EOS or max tokens reached)
        3. Deallocates cache blocks for finished sequences
        4. Removes finished sequences from running queue

        Args:
            sequences: Sequences that were just processed.
            token_ids: Newly generated token IDs for each sequence.
        """
        for sequence, token_id in zip(sequences, token_ids, strict=True):
            # [한국어] sequences와 token_ids를 동시에 순회한다.
            # strict=True: 두 이터러블의 길이가 다르면 ValueError를 발생시킨다.
            # 이는 GPU가 반환한 token_ids 수와 실행된 sequences 수의 불일치를 즉시 감지하는 방어 코드다.

            # Append new token to sequence
            sequence.append_token(token_id)
            # [한국어] 이번 스텝에서 생성된 token_id를 시퀀스의 token_ids 리스트에 추가한다.
            # 내부적으로 num_completion_tokens도 1 증가한다.
            # 이 토큰은 다음 Decode 스텝에서 입력으로 사용되고,
            # 시퀀스 완료 후에는 디토크나이즈(detokenize)되어 사용자에게 반환된다.

            # Check if sequence is finished
            is_eos: bool = (token_id == self.eos) and not sequence.ignore_eos
            # [한국어] EOS 토큰 종료 조건 판정.
            # token_id == self.eos: 생성된 토큰이 EOS 토큰 ID와 일치.
            # not sequence.ignore_eos: ignore_eos=False일 때만 EOS로 종료.
            #   ignore_eos=True이면 EOS 토큰을 무시하고 계속 생성한다.
            #   이는 특정 응용(예: 강제로 더 긴 출력 생성)에서 사용된다.
            # 두 조건이 모두 True일 때 is_eos=True.

            is_max_len: bool = sequence.num_completion_tokens >= sequence.max_tokens
            # [한국어] 최대 생성 토큰 수 도달 여부 판정.
            # sequence.num_completion_tokens: 지금까지 생성된 토큰 수 (append_token 후 갱신).
            # sequence.max_tokens: 사용자가 SamplingParams.max_tokens로 지정한 상한.
            # num_completion_tokens >= max_tokens이면 강제 종료.

            if is_eos or is_max_len:
                # Mark as finished and free resources
                sequence.status = SequenceStatus.FINISHED
                # [한국어] 시퀀스 상태를 RUNNING → FINISHED로 변경한다.
                # 이 시점부터 LLMEngine이 이 시퀀스를 완료로 처리하고 결과를 반환한다.

                self.block_manager.deallocate(sequence)
                # [한국어] 이 시퀀스의 KV 캐시 블록을 해제한다.
                # ref_count 감소 → 0이 된 블록은 free_block_ids로 반환.
                # deallocate()를 remove()보다 먼저 호출하는 이유:
                #   블록을 먼저 해제해야 다음 시퀀스가 즉시 이 블록을 사용할 수 있다.
                #   remove() 후 deallocate()를 호출하면 block_table이 여전히 유효하므로
                #   논리적 오류는 없지만, 관례상 자원을 먼저 해제한다.

                self.running.remove(sequence)
                # [한국어] running 큐에서 이 시퀀스를 제거한다.
                # deque.remove()는 O(n) 선형 탐색으로, 첫 번째 일치 원소를 제거한다.
                # running 큐 내 시퀀스 수가 크지 않고, 완료 시퀀스는 스텝당 드무므로
                # 성능 영향은 허용 범위 내다.
                # 제거 후 is_finished()가 True가 될 수 있으며, 이 경우 LLMEngine 루프가 종료된다.
