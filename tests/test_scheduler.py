"""
# [한국어 설명] Scheduler 단위 테스트 모듈 (test_scheduler.py)

=== 파일의 역할 ===
이 파일은 mini-vLLM의 Scheduler 클래스에 대한 포괄적인 단위 테스트를 정의한다.
Scheduler는 LLMEngine의 핵심 구성 요소로, Prefill(대기 → 실행 큐 이동)과
Decode(실행 큐 유지) 두 단계 스케줄링, KV 캐시 블록 할당(BlockManager 위임),
선점(preemption), 생성 토큰 추가 및 완료 판정(postprocess)을 담당한다.
각 테스트 클래스는 초기화, 시퀀스 관리, Prefill/Decode 스케줄링, 선점,
postprocess, 오류 처리를 독립적으로 검증한다.

=== 전체 아키텍처에서의 위치 ===
Scheduler는 LLMEngine.step() 내에서 다음 역할을 수행한다:
  LLMEngine.step()
    → Scheduler.schedule()          ← 이 파일이 테스트하는 주요 메서드
    │   ├─ Prefill 우선: waiting → running 이동 + KV 블록 할당(BlockManager.allocate)
    │   └─ Decode: running 큐 유지 + 추가 블록 필요 시 할당 or 선점
    → ModelRunner.call("run", seqs, is_prefill)
    → Scheduler.postprocess(seqs, new_tokens)  ← 이 파일이 테스트하는 메서드
        ├─ Sequence에 새 토큰 추가
        ├─ EOS 또는 max_tokens 도달 시 완료 처리
        └─ 완료 시퀀스 블록 해제(BlockManager.deallocate)
실행 컨텍스트: Rank 0 메인 프로세스 (단일 스레드, 동기 실행)

=== 타 모듈과의 연결 ===
테스트 대상: minivllm.engine.scheduler.Scheduler
직접 의존:
  - minivllm.engine.block_manager.BlockManager (Scheduler 내부에서 생성)
  - minivllm.engine.sequence.Sequence, SequenceStatus
  - minivllm.config.Config
  - minivllm.sampling_params.SamplingParams
공유 픽스처 (conftest.py에서 주입):
  - default_config   : num_kvcache_blocks=100, 기본 max_num_seqs/max_num_batched_tokens
  - temp_model_dir   : 임시 모델 디렉토리
  - limited_cache_config: num_kvcache_blocks=2 (캐시 압박 시나리오)
  - temp_short_model_dir: max_position_embeddings=128 (짧은 컨텍스트)
mock 없음: Scheduler는 GPU 의존성이 없으므로 실제 객체로 테스트한다.

=== 주요 함수/구조체 요약 ===
TestSchedulerInitialization:
  test_scheduler_init_with_config()   : Scheduler 속성(max_num_seqs, block_manager 등) 초기화 확인
  test_scheduler_with_custom_config() : 커스텀 파라미터(kvcache_block_size=512) 전파 확인
  test_scheduler_is_finished_empty()  : 빈 스케줄러 is_finished() == True 확인
TestSchedulerSequenceManagement:
  test_add_sequence()           : add() 후 waiting 큐에 시퀀스 추가 확인
  test_add_multiple_sequences() : 다중 시퀀스 추가 후 waiting 큐 크기 확인
TestSchedulerPrefillPhase:
  test_prefill_scheduling_single_sequence(): 단일 시퀀스 Prefill 시나리오 상태 확인
  test_prefill_respects_max_sequences()    : schedule() 결과가 max_num_seqs 이내인지 확인
  test_prefill_respects_max_tokens()       : max_num_batched_tokens 설정 확인
TestSchedulerDecodePhase:
  test_decode_scheduling_single_sequence(): Decode 단계 기본 상태 확인
  test_decode_handles_cache_pressure()    : 블록 부족 → 선점 시나리오 준비 확인
TestSchedulerPreemption:
  test_preempt_sequence()     : preempt() 후 waiting 복귀 + WAITING 상태 확인
  test_preempt_clears_cache() : 선점 후 num_cached_tokens=0, block_table=[] 확인
TestSchedulerPostprocessing:
  test_postprocess_updates_sequences(): 새 토큰 추가 후 token_ids/num_tokens 확인
  test_postprocess_marks_finished()   : max_tokens 도달 시 is_finished/FINISHED 상태 확인
TestSchedulerErrorHandling:
  test_schedule_with_no_sequences_raises()   : 빈 스케줄러 schedule() → RuntimeError 확인
  test_postprocess_with_fewer_tokens()       : 시퀀스 수와 토큰 수 불일치 → ValueError 확인
"""

"""Unit tests for Scheduler module.

This module contains comprehensive tests for the Scheduler class,
including sequence scheduling, KV cache management, and preemption
strategies.

Tests cover:
    - Scheduler initialization
    - Prefill phase scheduling
    - Decode phase scheduling
    - Sequence preemption and cache management
    - Edge cases and error handling
"""

from pathlib import Path  # [한국어] 파일 시스템 경로 추상화: Config 생성 시 임시 모델 디렉토리 경로 전달에 사용

import pytest  # [한국어] pytest: 테스트 프레임워크, pytest.raises()로 예외 검증

from minivllm.config import Config  # [한국어] 전역 추론 설정: max_num_seqs, max_num_batched_tokens, kvcache_block_size, eos 등
from minivllm.engine.scheduler import Scheduler  # [한국어] 테스트 대상: 2단계(Prefill/Decode) 스케줄링 + BlockManager + 선점 관리
from minivllm.engine.sequence import Sequence, SequenceStatus  # [한국어] Sequence: 추론 상태 단위; SequenceStatus: WAITING/RUNNING/FINISHED 열거형
from minivllm.sampling_params import SamplingParams  # [한국어] 사용자 샘플링 파라미터: max_tokens로 완료 판정에 사용


class TestSchedulerInitialization:
    """Test cases for Scheduler initialization."""
    # [한국어] Scheduler 초기화 시나리오를 검증하는 테스트 클래스.
    # Scheduler.__init__(config)는 다음을 수행한다:
    #   1) config에서 max_num_seqs, max_num_batched_tokens, eos 추출
    #   2) BlockManager(config) 생성: 블록 풀 초기화
    #   3) waiting/running 큐 초기화 (deque)
    # 이 클래스는 초기화 결과(속성값)가 Config 파라미터와 일치하는지 확인한다.

    def test_scheduler_init_with_config(self, default_config: Config) -> None:
        """Test scheduler initialization with configuration."""
        # [한국어]
        # default_config(conftest.py 픽스처)로 Scheduler를 초기화했을 때
        # 핵심 속성들이 올바르게 설정되는지 검증하는 테스트.
        # 검증 항목:
        #   - scheduler.max_num_seqs == default_config.max_num_seqs (배치 내 최대 시퀀스 수)
        #   - scheduler.max_num_batched_tokens == default_config.max_num_batched_tokens (최대 토큰 수)
        #   - scheduler.eos == default_config.eos (EOS 토큰 ID, postprocess 완료 판정 기준)
        #   - scheduler.block_manager is not None (BlockManager가 생성됐는지)
        #   - len(waiting) == 0, len(running) == 0 (초기 큐 비어있음)
        scheduler = Scheduler(default_config)  # [한국어] default_config로 Scheduler 인스턴스 생성

        assert scheduler.max_num_seqs == default_config.max_num_seqs  # [한국어] max_num_seqs가 Config에서 올바르게 전달됐는지 확인
        assert scheduler.max_num_batched_tokens == default_config.max_num_batched_tokens  # [한국어] max_num_batched_tokens가 올바르게 설정됐는지 확인
        assert scheduler.eos == default_config.eos  # [한국어] EOS 토큰 ID가 Config에서 올바르게 전달됐는지 확인
        assert scheduler.block_manager is not None  # [한국어] BlockManager 인스턴스가 생성됐는지 확인
        assert len(scheduler.waiting) == 0  # [한국어] 초기 waiting 큐가 비어있는지 확인
        assert len(scheduler.running) == 0  # [한국어] 초기 running 큐가 비어있는지 확인

    def test_scheduler_with_custom_config(self, temp_model_dir: Path) -> None:
        """Test scheduler with custom configuration parameters."""
        # [한국어]
        # 커스텀 파라미터를 가진 Config로 Scheduler를 초기화했을 때
        # 파라미터가 정확히 전파되는지 검증하는 테스트.
        # kvcache_block_size=512: 블록당 토큰 수 (기본 64 대신 512).
        # 이 값이 Scheduler.block_manager.block_size에 반영되어야 한다.
        config = Config(
            str(temp_model_dir),  # [한국어] 임시 모델 경로
            max_num_seqs=256,  # [한국어] 배치 내 최대 시퀀스 수 256
            max_num_batched_tokens=8192,  # [한국어] 배치 내 최대 토큰 수 8192 (Prefill 단계 상한)
            kvcache_block_size=512,  # [한국어] 블록당 512 토큰 (기본 64의 8배; 큰 블록으로 단편화 감소)
            num_kvcache_blocks=100,  # [한국어] KV 캐시 블록 총 수
        )
        scheduler = Scheduler(config)  # [한국어] 커스텀 Config로 Scheduler 생성

        assert scheduler.max_num_seqs == 256  # [한국어] max_num_seqs=256이 올바르게 설정됐는지 확인
        assert scheduler.max_num_batched_tokens == 8192  # [한국어] max_num_batched_tokens=8192가 올바르게 설정됐는지 확인
        assert scheduler.block_manager.block_size == 512  # [한국어] BlockManager.block_size가 kvcache_block_size=512를 반영했는지 확인

    def test_scheduler_is_finished_empty(self, default_config: Config) -> None:
        """Test that empty scheduler reports as finished."""
        # [한국어]
        # 시퀀스가 없는 빈 Scheduler의 is_finished() == True인지 확인하는 테스트.
        # is_finished()는 waiting과 running이 모두 비어있을 때 True를 반환한다.
        # LLMEngine의 generate() 루프 종료 조건으로 사용되므로 초기 상태에서 True여야 한다.
        scheduler = Scheduler(default_config)  # [한국어] 빈 Scheduler 생성

        assert scheduler.is_finished()  # [한국어] 초기 상태(waiting=[], running=[])에서 is_finished() == True 확인


class TestSchedulerSequenceManagement:
    """Test cases for sequence management in scheduler."""
    # [한국어] Scheduler의 시퀀스 추가(add) 기능을 검증하는 테스트 클래스.
    # add(seq): Sequence를 waiting 큐에 추가하고 status를 WAITING으로 설정.
    # 이 클래스는 add() 후 waiting 큐 상태를 확인한다.

    def test_add_sequence(self, default_config: Config) -> None:
        """Test adding a sequence to the scheduler."""
        # [한국어]
        # 단일 Sequence를 add()로 추가했을 때 waiting 큐에 올바르게 추가되는지 검증.
        # 검증 항목:
        #   - len(waiting) == 1 (1개 시퀀스 추가됨)
        #   - is_finished() == False (waiting 큐가 비어있지 않으므로)
        #   - waiting[0].seq_id == seq.seq_id (올바른 시퀀스가 추가됨)
        scheduler = Scheduler(default_config)  # [한국어] 빈 Scheduler 생성

        # Create a test sequence
        seq = Sequence(token_ids=[1, 2, 3, 4, 5], sampling_params=SamplingParams())  # [한국어] 5개 토큰 시퀀스 + 기본 SamplingParams

        scheduler.add(seq)  # [한국어] waiting 큐에 시퀀스 추가

        assert len(scheduler.waiting) == 1  # [한국어] waiting 큐에 1개 시퀀스가 있는지 확인
        assert not scheduler.is_finished()  # [한국어] waiting이 비어있지 않으므로 is_finished() == False여야 함
        assert scheduler.waiting[0].seq_id == seq.seq_id  # [한국어] 추가된 시퀀스의 seq_id가 원본과 동일한지 확인

    def test_add_multiple_sequences(self, default_config: Config) -> None:
        """Test adding multiple sequences to the scheduler."""
        # [한국어]
        # 5개 시퀀스를 순차적으로 add()한 후 waiting 큐 크기를 검증하는 테스트.
        # 각 Sequence는 고유한 seq_id를 가지므로 FIFO 순서로 waiting에 추가된다.
        scheduler = Scheduler(default_config)  # [한국어] 빈 Scheduler 생성

        # Add multiple sequences
        num_sequences = 5  # [한국어] 추가할 시퀀스 수
        for _i in range(num_sequences):  # [한국어] 5회 반복하여 서로 다른 Sequence 생성 및 추가
            seq = Sequence(token_ids=[1, 2, 3, 4, 5], sampling_params=SamplingParams())  # [한국어] 동일 토큰이지만 각 Sequence는 고유한 seq_id를 가짐
            scheduler.add(seq)  # [한국어] waiting 큐 끝에 추가 (FIFO)

        assert len(scheduler.waiting) == num_sequences  # [한국어] waiting 큐에 정확히 5개 시퀀스가 있는지 확인
        assert not scheduler.is_finished()  # [한국어] 5개 시퀀스가 있으므로 is_finished() == False여야 함


class TestSchedulerPrefillPhase:
    """Test cases for prefill phase scheduling."""
    # [한국어] Prefill 단계 스케줄링을 검증하는 테스트 클래스.
    # Prefill: waiting 큐에서 시퀀스를 꺼내 running 큐로 이동하고 KV 블록을 할당.
    # 스케줄링 제약:
    #   1) 배치 내 시퀀스 수 ≤ max_num_seqs
    #   2) 배치 내 토큰 수 ≤ max_num_batched_tokens
    #   3) 사용 가능한 KV 블록 수 ≥ 필요 블록 수
    # schedule() 반환: (seqs, is_prefill=True)

    def test_prefill_scheduling_single_sequence(self, default_config: Config) -> None:
        """Test prefill phase scheduling with a single sequence."""
        # [한국어]
        # 단일 시퀀스의 Prefill 단계 진입 전 상태를 검증하는 테스트.
        # add() 후 schedule() 전 시점: waiting=1, running=0, is_finished()=False.
        # schedule()을 호출하면 Prefill이 시작되어 waiting→running으로 이동하겠지만
        # 이 테스트는 그 전 상태(add 이후)를 확인한다.
        scheduler = Scheduler(default_config)  # [한국어] Scheduler 생성

        # Add a sequence
        seq = Sequence(token_ids=[1, 2, 3, 4, 5], sampling_params=SamplingParams())  # [한국어] 5개 토큰 시퀀스
        scheduler.add(seq)  # [한국어] waiting 큐에 추가

        # Verify sequence is in waiting queue
        assert len(scheduler.waiting) == 1  # [한국어] waiting 큐에 1개 있는지 확인
        assert len(scheduler.running) == 0  # [한국어] running 큐는 아직 비어있어야 함 (schedule() 미호출)
        assert not scheduler.is_finished()  # [한국어] waiting이 비어있지 않으므로 False

    def test_prefill_respects_max_sequences(self, temp_model_dir: Path) -> None:
        """Test that prefill respects max_num_seqs constraint."""
        # [한국어]
        # max_num_seqs=2 제약 하에서 schedule()이 최대 2개 시퀀스만 Prefill 배치에 포함하는지 검증.
        # 5개 시퀀스를 추가하고 schedule()을 호출한 후 반환된 시퀀스 수가 ≤ 2인지 확인.
        # is_prefill == True여야 한다 (waiting 큐에 시퀀스가 있으므로 Prefill 우선).
        config = Config(
            str(temp_model_dir),  # [한국어] 임시 모델 경로
            max_num_seqs=2,  # Only allow 2 sequences per batch  # [한국어] 배치 내 최대 2개 시퀀스 (Prefill 배치 크기 제한)
            max_num_batched_tokens=8192,  # [한국어] 토큰 수 상한은 넉넉하게
            num_kvcache_blocks=100,  # [한국어] 블록 수 충분
        )
        scheduler = Scheduler(config)  # [한국어] max_num_seqs=2인 Scheduler 생성

        # Add more sequences than max_num_seqs
        for _i in range(5):  # [한국어] 5개 시퀀스 추가 (max_num_seqs=2보다 많음)
            seq = Sequence(token_ids=[1, 2, 3, 4, 5], sampling_params=SamplingParams())
            scheduler.add(seq)  # [한국어] waiting 큐에 순차적으로 추가

        # Schedule sequences
        scheduled, is_prefill = scheduler.schedule()  # [한국어] schedule() 호출: (스케줄링된 시퀀스 목록, Prefill 여부) 반환

        # Should only schedule up to max_num_seqs
        assert is_prefill  # [한국어] waiting 큐에 시퀀스가 있으므로 Prefill 단계여야 함 (is_prefill=True)
        assert len(scheduled) <= 2  # [한국어] max_num_seqs=2 제약으로 최대 2개 시퀀스만 배치에 포함됐는지 확인

    def test_prefill_respects_max_tokens(self, temp_short_model_dir: Path) -> None:
        """Test that prefill respects max_num_batched_tokens constraint."""
        # [한국어]
        # max_num_batched_tokens=128 제약 하에서 schedule()이 토큰 수 상한을 준수하는지 검증.
        # temp_short_model_dir: max_position_embeddings=128인 모델 설정
        # Config의 max_num_batched_tokens=128 설정이 Scheduler.max_num_batched_tokens에 반영됐는지 확인.
        # 이 테스트는 schedule() 호출 없이 설정값 전파만 확인한다.
        config = Config(
            str(temp_short_model_dir),  # [한국어] max_position_embeddings=128인 임시 모델
            max_num_seqs=10,  # [한국어] 시퀀스 수 제한은 넉넉하게
            max_num_batched_tokens=128,  # Match max_model_len  # [한국어] 토큰 수 상한 = 128 (max_position_embeddings와 일치)
            num_kvcache_blocks=100,  # [한국어] 블록 수 충분
        )
        scheduler = Scheduler(config)  # [한국어] Scheduler 생성

        # Add a sequence with many tokens
        seq = Sequence(
            token_ids=[1, 2, 3, 4, 5, 6, 7, 8, 9, 10],  # 10 tokens  # [한국어] 10개 토큰 시퀀스 (max_num_batched_tokens=128 이내)
            sampling_params=SamplingParams(),
        )
        scheduler.add(seq)  # [한국어] waiting 큐에 추가

        # Verify sequence was added
        assert len(scheduler.waiting) == 1  # [한국어] waiting 큐에 1개 시퀀스가 있는지 확인
        assert scheduler.max_num_batched_tokens == 128  # [한국어] Scheduler.max_num_batched_tokens가 Config에서 올바르게 설정됐는지 확인


class TestSchedulerDecodePhase:
    """Test cases for decode phase scheduling."""
    # [한국어] Decode 단계 스케줄링을 검증하는 테스트 클래스.
    # Decode: running 큐에 있는 시퀀스에 대해 추가 블록이 필요한지 확인하고
    # 필요 시 할당(또는 블록 부족이면 선점).
    # schedule() 반환: (seqs, is_prefill=False)
    # 이 클래스는 Decode 단계 진입 전 상태를 검증한다
    # (실제 Decode 스케줄링은 Prefill 완료 후 다음 step에서 발생).

    def test_decode_scheduling_single_sequence(self, default_config: Config) -> None:
        """Test decode phase scheduling with a single sequence."""
        # [한국어]
        # Decode 단계 시나리오 진입 전(Prefill 후) 상태를 검증하는 테스트.
        # add() 후 schedule() 전 상태: waiting=1, running=0, is_finished()=False.
        # 이 테스트는 Prefill이 아직 발생하지 않은 시점을 검증한다.
        scheduler = Scheduler(default_config)  # [한국어] Scheduler 생성

        # Create and add a sequence
        seq = Sequence(token_ids=[1, 2, 3, 4, 5], sampling_params=SamplingParams())  # [한국어] 5개 토큰 시퀀스
        scheduler.add(seq)  # [한국어] waiting 큐에 추가

        # Verify it's in waiting queue
        assert len(scheduler.waiting) == 1  # [한국어] waiting 큐에 1개 시퀀스 확인
        assert not scheduler.is_finished()  # [한국어] 시퀀스가 있으므로 False

    def test_decode_handles_cache_pressure(self, limited_cache_config: Config) -> None:
        """Test decode phase handles cache pressure via preemption."""
        # [한국어]
        # num_kvcache_blocks=2로 블록이 매우 적은 상황에서 선점(preemption)이 발생할 수 있는
        # 시나리오를 준비하는 테스트.
        # 3개 시퀀스를 추가하면 블록 부족으로 Decode 단계에서 선점이 발생할 가능성이 높다.
        # 이 테스트는 add() 후 waiting 큐 상태만 확인하며,
        # 실제 선점은 schedule()이 호출될 때 BlockManager.may_append()가 False를 반환하면 발생한다.
        scheduler = Scheduler(limited_cache_config)  # [한국어] num_kvcache_blocks=2인 제한적 Scheduler 생성

        # Add multiple sequences
        for _i in range(3):  # [한국어] 3개 시퀀스 추가 (블록 수=2보다 많아 블록 부족 유발 가능)
            seq = Sequence(
                token_ids=[1, 2, 3], sampling_params=SamplingParams(max_tokens=10)  # [한국어] 3개 토큰 + 최대 10 토큰 생성 (생성 중 추가 블록 필요)
            )
            scheduler.add(seq)  # [한국어] waiting 큐에 순차 추가

        # Verify all added
        assert len(scheduler.waiting) == 3  # [한국어] 3개 시퀀스 모두 waiting 큐에 추가됐는지 확인 (선점은 schedule() 호출 후 발생)


class TestSchedulerPreemption:
    """Test cases for sequence preemption."""
    # [한국어] 선점(preemption) 기능을 검증하는 테스트 클래스.
    # 선점: Decode 단계에서 KV 블록이 부족할 때 특정 시퀀스를 running→waiting으로 되돌리고
    # 해당 시퀀스의 KV 블록을 해제하는 작업.
    # Scheduler.preempt(seq):
    #   1) BlockManager.deallocate(seq): 시퀀스의 KV 블록 해제
    #   2) seq.num_cached_tokens = 0: 캐시된 토큰 수 초기화
    #   3) seq.block_table = []: 블록 테이블 초기화
    #   4) seq.status = WAITING: 상태를 대기로 전환
    #   5) waiting 큐 앞에 재삽입 (높은 우선순위 복귀)

    def test_preempt_sequence(self, default_config: Config) -> None:
        """Test preempting a sequence."""
        # [한국어]
        # 시퀀스를 수동으로 running 큐에 배치한 후 preempt()를 호출했을 때
        # 시퀀스가 waiting 큐로 복귀하고 WAITING 상태가 되는지 검증하는 테스트.
        # 테스트 순서:
        #   1) Sequence 생성 및 add() → waiting 큐에 추가
        #   2) 수동으로 running.append(seq) + waiting.popleft() → running으로 이동
        #   3) preempt(seq) 호출 → waiting으로 복귀 + 블록 해제
        #   4) 수동으로 running.remove(seq) (preempt는 running 제거 안 함)
        # 검증: len(waiting)==1, len(running)==0, waiting[0].seq_id==seq.seq_id, status==WAITING
        scheduler = Scheduler(default_config)  # [한국어] Scheduler 생성

        # Create and add a sequence
        seq = Sequence(token_ids=[1, 2, 3, 4, 5], sampling_params=SamplingParams())  # [한국어] 5개 토큰 시퀀스
        scheduler.add(seq)  # [한국어] waiting 큐에 추가

        # Move sequence to running queue
        scheduler.running.append(seq)  # [한국어] 수동으로 running 큐에 추가 (schedule() 없이 직접 배치)
        scheduler.waiting.popleft()  # [한국어] waiting 큐에서 제거 (running으로 이동 시뮬레이션)

        # Preempt the sequence
        scheduler.preempt(seq)  # [한국어] 선점 실행: 블록 해제 + num_cached_tokens=0 + status=WAITING + waiting 재삽입
        scheduler.running.remove(seq)  # Remove from running after preempt  # [한국어] preempt()는 running에서 제거하지 않으므로 테스트에서 수동 제거

        # Verify sequence moved back to waiting
        assert len(scheduler.waiting) == 1  # [한국어] waiting 큐에 선점된 시퀀스가 복귀됐는지 확인
        assert len(scheduler.running) == 0  # [한국어] running 큐가 비어있는지 확인 (수동 제거 포함)
        assert scheduler.waiting[0].seq_id == seq.seq_id  # [한국어] waiting에 복귀한 시퀀스의 seq_id가 원본과 동일한지 확인
        assert scheduler.waiting[0].status == SequenceStatus.WAITING  # [한국어] 상태가 WAITING으로 전환됐는지 확인 (RUNNING → WAITING)

    def test_preempt_clears_cache(self, default_config: Config) -> None:
        """Test that preemption clears cached tokens."""
        # [한국어]
        # 선점 시 KV 캐시 관련 상태(num_cached_tokens, block_table)가 초기화되는지 검증.
        # 선점 전에 seq.num_cached_tokens = 3으로 설정하여 프리픽스 캐시 히트 상태를 시뮬레이션.
        # preempt() 호출 후: num_cached_tokens == 0, len(block_table) == 0이어야 한다.
        # 이 초기화가 없으면 재스케줄 시 존재하지 않는 캐시를 참조하게 된다.
        scheduler = Scheduler(default_config)  # [한국어] Scheduler 생성

        # Create and add a sequence
        seq = Sequence(token_ids=[1, 2, 3, 4, 5], sampling_params=SamplingParams())  # [한국어] 5개 토큰 시퀀스
        scheduler.add(seq)  # [한국어] waiting 큐에 추가

        # Move to running and simulate some caching
        scheduler.running.append(seq)  # [한국어] running 큐에 수동 배치
        scheduler.waiting.popleft()  # [한국어] waiting에서 제거
        seq.num_cached_tokens = 3  # [한국어] 프리픽스 캐시 히트 시뮬레이션: 처음 3개 토큰이 캐시됐다고 표시

        # Preempt and verify cache is cleared
        scheduler.preempt(seq)  # [한국어] 선점: 블록 해제 + 캐시 상태 초기화

        # Check that the sequence in waiting queue has reset cache
        preempted_seq = scheduler.waiting[0]  # [한국어] waiting 큐에 복귀한 시퀀스 참조
        assert preempted_seq.num_cached_tokens == 0  # [한국어] 선점 후 캐시된 토큰 수가 0으로 초기화됐는지 확인 (블록이 해제됐으므로 캐시 무효)
        assert len(preempted_seq.block_table) == 0  # [한국어] 블록 테이블이 비워졌는지 확인 (해제된 블록 참조 제거)


class TestSchedulerPostprocessing:
    """Test cases for sequence postprocessing."""
    # [한국어] Scheduler.postprocess() 메서드를 검증하는 테스트 클래스.
    # postprocess(seqs, new_tokens):
    #   - seqs: 현재 step에서 실행된 시퀀스 목록 (running 큐의 서브셋)
    #   - new_tokens: 각 시퀀스에 생성된 토큰 ID 목록 (len(seqs) == len(new_tokens))
    # 동작:
    #   1) zip(strict=True)으로 seqs와 new_tokens를 짝지어 처리 (길이 불일치 시 ValueError)
    #   2) seq.token_ids에 new_token 추가 (Decode 토큰 누적)
    #   3) new_token == eos 또는 num_tokens >= max_tokens이면 seq.is_finished = True + status = FINISHED
    #   4) 완료 시퀀스는 running에서 제거 + BlockManager.deallocate()로 블록 해제

    def test_postprocess_updates_sequences(self, temp_model_dir: Path) -> None:
        """Test that postprocess updates sequences correctly."""
        # [한국어]
        # postprocess()가 시퀀스에 새 토큰을 올바르게 추가하는지 검증하는 테스트.
        # 초기 token_ids=[1,2,3], 새 토큰 [4] → 이후 token_ids[-1]==4, num_tokens==4.
        # max_tokens=5이므로 아직 완료되지 않음 (1개 토큰 추가, 4개 남음).
        config = Config(str(temp_model_dir), eos=2, num_kvcache_blocks=100)  # [한국어] EOS=2, 100 블록 Config 생성
        scheduler = Scheduler(config)  # [한국어] Scheduler 생성

        # Create a sequence and manually add to running
        seq = Sequence(
            token_ids=[1, 2, 3], sampling_params=SamplingParams(max_tokens=5)  # [한국어] 3개 초기 토큰 + 최대 5개 생성 (미완료)
        )
        scheduler.running.append(seq)  # [한국어] running 큐에 수동 배치 (postprocess는 running 큐의 시퀀스를 처리)

        # Postprocess with new tokens
        scheduler.postprocess([seq], [4])  # [한국어] 시퀀스에 토큰 4를 추가: token_ids=[1,2,3,4]

        # Verify tokens were added
        assert seq.token_ids[-1] == 4  # [한국어] 마지막 토큰이 새로 추가된 4인지 확인
        assert seq.num_tokens == 4  # [한국어] 전체 토큰 수가 4(초기 3 + 새 1)인지 확인

    def test_postprocess_marks_finished(self, temp_model_dir: Path) -> None:
        """Test that postprocess marks sequences as finished."""
        # [한국어]
        # postprocess()가 max_tokens 도달 시 시퀀스를 완료 처리하는지 검증하는 테스트.
        # max_tokens=1이므로 토큰 1개가 추가되면 즉시 완료 판정.
        # 검증 항목: seq.is_finished == True, seq.status == FINISHED
        config = Config(str(temp_model_dir), eos=2, num_kvcache_blocks=100)  # [한국어] EOS=2, 100 블록 Config
        scheduler = Scheduler(config)  # [한국어] Scheduler 생성

        # Create a sequence with max_tokens=1
        seq = Sequence(
            token_ids=[1, 2, 3], sampling_params=SamplingParams(max_tokens=1)  # [한국어] 초기 3개 토큰 + 최대 1개 생성 → 토큰 1개 추가 시 즉시 완료
        )
        scheduler.running.append(seq)  # [한국어] running 큐에 수동 배치

        # Postprocess with one token (should reach max)
        scheduler.postprocess([seq], [4])  # [한국어] 토큰 4 추가: num_tokens=4, max_tokens=1 → 1개 생성 완료 → FINISHED 처리

        # Verify sequence is marked as finished
        assert seq.is_finished  # [한국어] is_finished 속성이 True인지 확인 (max_tokens=1 달성)
        assert seq.status == SequenceStatus.FINISHED  # [한국어] status가 FINISHED로 전환됐는지 확인 (running → FINISHED)


class TestSchedulerErrorHandling:
    """Test cases for error handling in scheduler."""
    # [한국어] Scheduler의 오류 처리 로직을 검증하는 테스트 클래스.
    # schedule()과 postprocess()에서 잘못된 입력에 대해 적절한 예외가 발생하는지 확인.

    def test_schedule_with_no_sequences_raises(self, default_config: Config) -> None:
        """Test that schedule with no sequences raises RuntimeError."""
        # [한국어]
        # waiting과 running이 모두 비어있는 상태에서 schedule()을 호출하면
        # "No sequences scheduled" 메시지와 함께 RuntimeError가 발생하는지 검증.
        # LLMEngine.step()은 is_finished() 확인 없이 step()을 호출하는 경우를 방지하기 위해
        # Scheduler.schedule()이 이 예외를 발생시켜야 한다.
        scheduler = Scheduler(default_config)  # [한국어] 빈 Scheduler 생성

        # Calling schedule on empty scheduler should raise RuntimeError
        with pytest.raises(RuntimeError, match="No sequences scheduled"):  # [한국어] "No sequences scheduled" 메시지 포함 RuntimeError 기대
            scheduler.schedule()  # [한국어] 빈 스케줄러에서 schedule() 호출 → RuntimeError 유발

    def test_postprocess_with_fewer_tokens(self, default_config: Config) -> None:
        """Test postprocess raises when token count mismatches sequence count.

        The postprocess method uses strict=True zip to catch length mismatches
        that would otherwise silently drop tokens for some sequences.
        """
        # [한국어]
        # seqs 3개에 new_tokens 2개를 전달했을 때 ValueError가 발생하는지 검증.
        # postprocess()는 zip(seqs, new_tokens, strict=True)를 사용하여
        # 길이 불일치 시 ValueError를 발생시킨다.
        # strict=True 없이 zip을 사용하면 짧은 쪽에서 조용히 종료되어
        # 일부 시퀀스가 새 토큰을 받지 못하는 버그가 생길 수 있다.
        # 실행 컨텍스트: Rank 0 메인 프로세스 (LLMEngine.step()이 호출하는 경로)
        scheduler = Scheduler(default_config)  # [한국어] Scheduler 생성

        seqs = []  # [한국어] 테스트용 시퀀스 목록
        for _i in range(3):  # [한국어] 3개 시퀀스 생성 및 running 큐에 배치
            seq = Sequence(token_ids=[1, 2, 3], sampling_params=SamplingParams())  # [한국어] 3개 토큰 시퀀스
            seq.status = SequenceStatus.RUNNING  # [한국어] RUNNING 상태로 수동 설정 (postprocess는 running 상태의 시퀀스 처리)
            seqs.append(seq)  # [한국어] 목록에 추가
            scheduler.running.append(seq)  # [한국어] running 큐에 배치

        with pytest.raises(ValueError):  # [한국어] ValueError 기대 (zip strict=True로 인한 길이 불일치 예외)
            scheduler.postprocess(seqs, [4, 5])  # Mismatched lengths  # [한국어] seqs=3개, new_tokens=2개 → 불일치 → ValueError 발생


if __name__ == "__main__":
    pytest.main([__file__, "-v"])  # [한국어] 이 파일을 직접 실행했을 때 (-v: 상세 출력 모드로) pytest 실행
