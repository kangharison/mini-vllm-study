# [한국어] Sequence 클래스 단위 테스트 (test_sequence.py)
#
# === 파일의 역할 ===
# 이 파일은 minivllm.engine.sequence.Sequence 클래스의 초기화, 토큰 관리,
# 블록 기반 메모리 관리, 상태 속성, 인덱스 접근을 검증하는 단위 테스트 모음이다.
# Sequence는 mini-vLLM에서 하나의 추론 요청 상태를 나타내는 핵심 자료구조로,
# Scheduler, BlockManager, ModelRunner가 모두 Sequence를 통해 상태를 공유한다.
#
# === 전체 아키텍처에서의 위치 ===
# Sequence는 LLM 추론의 논리적 상태 단위이다.
# 호출 체인: LLMEngine.add_request() → Sequence 생성 → Scheduler 큐 투입
#            → Scheduler.schedule() → BlockManager.allocate(seq) → ModelRunner 실행
#            → seq.append_token() → Scheduler.postprocess() → FINISHED 전환
# 실행 컨텍스트: pytest 수집기 (단일 프로세스, GPU/모델 불필요).
# Sequence 자체는 순수 Python 객체이므로 GPU 없이 완전한 단위 테스트가 가능하다.
#
# === 타 모듈과의 연결 ===
# 의존: minivllm.engine.sequence.Sequence (테스트 대상)
# 의존: minivllm.engine.sequence.SequenceStatus (WAITING/RUNNING/FINISHED enum)
# 의존: minivllm.sampling_params.SamplingParams (Sequence에 전달되는 샘플링 설정)
# Sequence.block_table: BlockManager가 할당한 물리 KV 캐시 블록 ID 목록
# Sequence.num_cached_tokens: 프리픽스 캐시에서 재사용된 토큰 수
# Sequence.__getstate__/__setstate__: TP 멀티프로세스 IPC를 위한 최적화된 직렬화
#
# === 주요 함수/구조체 요약 ===
# TestSequenceInitialization    — 기본 생성, SamplingParams 전달, 빈 시퀀스 거부, unique ID 검증
# TestSequenceTokenManagement   — append_token(), FINISHED 상태에서 추가 거부, 음수 ID 거부, 완료 토큰 추적
# TestSequenceProperties        — prompt/completion 토큰 분리, is_finished, num_blocks, block() 메서드
# TestSequenceGetItem           — __getitem__ 양수/음수 인덱스 접근
"""Unit tests for Sequence class.

Tests sequence management functionality including token tracking,
block management, and state properties.
"""

import pytest  # [한국어] raises 데코레이터로 예외 발생 검증

from minivllm.engine.sequence import Sequence, SequenceStatus
# [한국어] Sequence: 추론 요청 상태 단위 (토큰, 상태, 블록 테이블, 샘플링 파라미터)
# [한국어] SequenceStatus: WAITING(대기), RUNNING(처리 중), FINISHED(완료) 상태 enum
from minivllm.sampling_params import SamplingParams  # [한국어] 샘플링 하이퍼파라미터


class TestSequenceInitialization:
    """Test Sequence initialization and basic properties."""
    # [한국어] Sequence 초기화 테스트 클래스.
    # Sequence 생성 시 토큰 수, 상태, SamplingParams 전달, 고유 ID 부여 등
    # 초기화 동작의 정확성을 검증한다.

    def test_sequence_creation(self) -> None:
        """Test basic sequence creation."""
        # [한국어] 테스트 목적: Sequence([1,2,3,4,5])가 올바르게 초기화되는지 확인.
        # 시나리오: 5개 토큰으로 Sequence 생성 (SamplingParams 없는 기본 케이스).
        # 기대 결과: num_tokens=5, num_prompt_tokens=5, status=WAITING, len(seq)=5.
        # 도메인 배경: 새 Sequence는 항상 WAITING 상태로 시작 — 스케줄러가
        #   RUNNING으로 전환하기 전까지 waiting 큐에서 대기한다.
        token_ids = [1, 2, 3, 4, 5]  # [한국어] 5개 프롬프트 토큰 ID 목록
        seq = Sequence(token_ids)
        # [한국어] Sequence 생성: SamplingParams 없이 토큰 ID만으로 초기화
        # [한국어] 기본 SamplingParams(temperature=1.0, max_tokens=64)가 사용됨

        assert seq.num_tokens == 5
        # [한국어] num_tokens: 전체 토큰 수 (프롬프트 + 생성 토큰 합산) = 5
        assert seq.num_prompt_tokens == 5
        # [한국어] num_prompt_tokens: 프롬프트 길이 = 5 (아직 생성 토큰 없음)
        assert seq.status == SequenceStatus.WAITING
        # [한국어] 초기 상태는 항상 WAITING — 스케줄러의 waiting 큐에서 대기
        assert len(seq) == 5
        # [한국어] __len__: num_tokens와 동일한 값을 반환해야 함

    def test_sequence_with_sampling_params(self) -> None:
        """Test sequence creation with sampling parameters."""
        # [한국어] 테스트 목적: SamplingParams가 전달될 때 Sequence에 올바르게 저장되는지 확인.
        # 시나리오: temperature=0.8, max_tokens=100, ignore_eos=True로 Sequence 생성.
        # 기대 결과: seq.temperature==0.8, seq.max_tokens==100, seq.ignore_eos is True.
        token_ids = [1, 2, 3]  # [한국어] 3개 프롬프트 토큰
        params = SamplingParams(temperature=0.8, max_tokens=100, ignore_eos=True)
        # [한국어] temperature=0.8: 기본(1.0)보다 낮아 더 집중된 샘플링
        # [한국어] max_tokens=100: 최대 100개 토큰 생성
        # [한국어] ignore_eos=True: EOS 무시하고 max_tokens까지 강제 생성
        seq = Sequence(token_ids, params)
        # [한국어] Sequence(token_ids, params): 토큰 ID와 SamplingParams 함께 전달

        assert seq.temperature == 0.8
        # [한국어] SamplingParams.temperature가 Sequence에 올바르게 전달됐는지 확인
        assert seq.max_tokens == 100
        # [한국어] SamplingParams.max_tokens가 Sequence에 올바르게 전달됐는지 확인
        assert seq.ignore_eos is True
        # [한국어] SamplingParams.ignore_eos가 Sequence에 올바르게 전달됐는지 확인

    def test_empty_sequence_raises_error(self) -> None:
        """Test that empty token_ids raises ValueError."""
        # [한국어] 테스트 목적: 빈 토큰 목록으로 Sequence 생성 시 ValueError가 발생하는지 확인.
        # 시나리오: token_ids=[] — 프롬프트가 없는 시퀀스.
        # 기대 결과: ValueError 발생, 오류 메시지에 "must contain at least one token" 포함.
        # 도메인 배경: 빈 시퀀스는 Prefill 단계에서 처리할 토큰이 없어
        #   KV 캐시를 채울 수 없고, Sampler도 next-token logits를 계산할 수 없다.
        with pytest.raises(ValueError, match="must contain at least one token"):
            Sequence([])
            # [한국어] 빈 토큰 목록 → __init__ 검증에서 즉시 거부

    def test_sequence_last_token(self) -> None:
        """Test that last_token is correctly set."""
        # [한국어] 테스트 목적: last_token 속성이 마지막 토큰 ID를 반환하는지 확인.
        # 시나리오: [1, 2, 3, 4, 5] 토큰 목록의 마지막 토큰 = 5.
        # 기대 결과: seq.last_token == 5.
        # 도메인 배경: last_token은 Decode 단계에서 다음 step의 입력 토큰으로 사용된다.
        token_ids = [1, 2, 3, 4, 5]  # [한국어] 5개 토큰, 마지막 = 5
        seq = Sequence(token_ids)
        assert seq.last_token == 5
        # [한국어] token_ids[-1] = 5 — Decode 입력 토큰 확인

    def test_sequence_unique_ids(self) -> None:
        """Test that sequences have unique IDs."""
        # [한국어] 테스트 목적: 동일한 토큰으로 두 개의 Sequence를 생성했을 때 seq_id가 다른지 확인.
        # 시나리오: [1, 2, 3]으로 두 개의 Sequence 생성.
        # 기대 결과: seq1.seq_id != seq2.seq_id.
        # 도메인 배경: seq_id는 Scheduler와 BlockManager가 시퀀스를 구분하는 고유 식별자.
        #   동일한 프롬프트에서 여러 요청이 들어와도 서로 독립적으로 관리되어야 한다.
        seq1 = Sequence([1, 2, 3])  # [한국어] 첫 번째 Sequence (자동 증가 ID 할당)
        seq2 = Sequence([1, 2, 3])  # [한국어] 두 번째 Sequence (다른 ID 할당)
        assert seq1.seq_id != seq2.seq_id
        # [한국어] 두 시퀀스의 ID가 다른지 확인 — 글로벌 카운터나 UUID로 구현됨


class TestSequenceTokenManagement:
    """Test token-level operations on sequences."""
    # [한국어] 토큰 단위 연산 테스트 클래스.
    # Decode 단계에서 ModelRunner가 새 토큰을 생성할 때마다 append_token()을 호출한다.
    # 완료 상태나 잘못된 토큰 ID에 대해서는 예외를 발생시켜 안전성을 보장한다.

    def test_append_token(self) -> None:
        """Test appending a token to a sequence."""
        # [한국어] 테스트 목적: RUNNING 상태의 Sequence에 토큰을 추가하면 num_tokens가 증가하는지 확인.
        # 시나리오: [1,2,3] 프롬프트 → RUNNING 전환 → 토큰 4 추가.
        # 기대 결과: num_tokens=4, last_token=4, len(seq)=4.
        seq = Sequence([1, 2, 3])
        seq.status = SequenceStatus.RUNNING
        # [한국어] WAITING → RUNNING 전환 (스케줄러가 수행하는 작업을 시뮬레이션)

        seq.append_token(4)
        # [한국어] Decode 단계에서 생성된 토큰 4를 시퀀스에 추가
        assert seq.num_tokens == 4
        # [한국어] 프롬프트 3개 + 생성 1개 = 전체 4개 토큰
        assert seq.last_token == 4
        # [한국어] 마지막 토큰이 방금 추가한 4인지 확인
        assert len(seq) == 4
        # [한국어] __len__이 num_tokens와 동일한지 확인

    def test_append_token_to_finished_sequence_raises_error(self) -> None:
        """Test that appending to finished sequence raises error."""
        # [한국어] 테스트 목적: FINISHED 상태의 Sequence에 토큰 추가 시 RuntimeError가 발생하는지 확인.
        # 시나리오: FINISHED 상태로 전환 후 append_token() 호출.
        # 기대 결과: RuntimeError 발생, 오류 메시지에 "Cannot append token to finished" 포함.
        # 도메인 배경: FINISHED 상태는 추론이 완료된 시퀀스를 나타내며,
        #   이 상태에서 토큰을 추가하면 데이터 불일치가 발생한다.
        seq = Sequence([1, 2, 3])
        seq.status = SequenceStatus.FINISHED
        # [한국어] WAITING → FINISHED 직접 전환 (완료 시뮬레이션)

        with pytest.raises(RuntimeError, match="Cannot append token to finished"):
            seq.append_token(4)
            # [한국어] FINISHED 상태에서 append_token() 호출 → RuntimeError 발생해야 함

    def test_append_invalid_token_id(self) -> None:
        """Test that negative token IDs are rejected."""
        # [한국어] 테스트 목적: 음수 토큰 ID가 즉시 거부되는지 확인.
        # 시나리오: RUNNING 상태에서 token_id=-1 추가 시도.
        # 기대 결과: ValueError 발생, 오류 메시지에 "Token ID must be non-negative" 포함.
        # 도메인 배경: 토큰 ID는 어휘 사전의 인덱스이므로 항상 0 이상이어야 한다.
        #   음수 ID는 샘플러 오류나 데이터 손상을 나타낼 수 있으므로 조기에 거부한다.
        seq = Sequence([1, 2, 3])
        seq.status = SequenceStatus.RUNNING
        # [한국어] RUNNING 상태로 전환 (append_token 허용 상태)

        with pytest.raises(ValueError, match="Token ID must be non-negative"):
            seq.append_token(-1)
            # [한국어] 음수 토큰 ID → append_token() 검증에서 거부

    def test_completion_tokens(self) -> None:
        """Test tracking of completion tokens."""
        # [한국어] 테스트 목적: 생성 토큰이 추가될수록 num_completion_tokens가 올바르게 증가하는지 확인.
        # 시나리오: [1,2,3] 프롬프트 → RUNNING → 토큰 4, 5 순차 추가.
        # 기대 결과: 초기 0, 토큰 추가 후 순서대로 1, 2.
        # 도메인 배경: num_completion_tokens는 Scheduler.postprocess()에서
        #   max_tokens 도달 여부를 판단하는 데 사용된다.
        seq = Sequence([1, 2, 3])
        seq.status = SequenceStatus.RUNNING
        # [한국어] RUNNING 상태로 전환

        assert seq.num_completion_tokens == 0
        # [한국어] 초기 상태: 생성 토큰 없음 (Prefill만 완료)
        seq.append_token(4)
        # [한국어] 첫 번째 생성 토큰 추가
        assert seq.num_completion_tokens == 1
        # [한국어] 생성 토큰 1개 (토큰 ID=4)
        seq.append_token(5)
        # [한국어] 두 번째 생성 토큰 추가
        assert seq.num_completion_tokens == 2
        # [한국어] 생성 토큰 2개 (토큰 ID=4, 5)


class TestSequenceProperties:
    """Test sequence properties and block management."""
    # [한국어] Sequence의 다양한 속성과 블록 관리 기능을 테스트하는 클래스.
    # prompt/completion 토큰 분리, is_finished 속성, num_blocks 계산,
    # block() 메서드 등을 검증한다.

    def test_prompt_token_ids(self) -> None:
        """Test prompt_token_ids property."""
        # [한국어] 테스트 목적: prompt_token_ids가 원본 프롬프트 토큰만 반환하는지 확인.
        # 시나리오: [1,2,3] 프롬프트로 Sequence 생성.
        # 기대 결과: seq.prompt_token_ids == [1, 2, 3].
        token_ids = [1, 2, 3]  # [한국어] 3개 프롬프트 토큰
        seq = Sequence(token_ids)
        assert seq.prompt_token_ids == [1, 2, 3]
        # [한국어] 원본 프롬프트 토큰 목록이 그대로 반환되는지 확인
        # [한국어] 생성 토큰이 추가되어도 이 값은 변하지 않아야 함

    def test_completion_token_ids_empty(self) -> None:
        """Test completion_token_ids when empty."""
        # [한국어] 테스트 목적: 생성 토큰이 없을 때 completion_token_ids가 빈 리스트를 반환하는지 확인.
        # 시나리오: 새로 생성된 Sequence (아직 Decode 단계 미실행).
        # 기대 결과: seq.completion_token_ids == [].
        token_ids = [1, 2, 3]  # [한국어] 3개 프롬프트 토큰
        seq = Sequence(token_ids)
        assert seq.completion_token_ids == []
        # [한국어] Prefill만 완료된 상태에서 completion_token_ids는 빈 리스트

    def test_completion_token_ids_with_generated(self) -> None:
        """Test completion_token_ids after generating tokens."""
        # [한국어] 테스트 목적: 생성 토큰 추가 후 completion_token_ids가 생성 토큰만 반환하는지 확인.
        # 시나리오: [1,2,3] 프롬프트 → RUNNING → 토큰 4, 5 추가.
        # 기대 결과: completion_token_ids == [4, 5] (프롬프트 토큰은 포함 안 됨).
        token_ids = [1, 2, 3]  # [한국어] 3개 프롬프트 토큰
        seq = Sequence(token_ids)
        seq.status = SequenceStatus.RUNNING
        # [한국어] RUNNING 상태로 전환하여 토큰 추가 허용

        seq.append_token(4)  # [한국어] 첫 번째 생성 토큰 (Decode step 1)
        seq.append_token(5)  # [한국어] 두 번째 생성 토큰 (Decode step 2)
        assert seq.completion_token_ids == [4, 5]
        # [한국어] 생성 단계에서 추가된 토큰만 반환 (프롬프트 [1,2,3]은 제외)

    def test_is_finished_property(self) -> None:
        """Test is_finished property."""
        # [한국어] 테스트 목적: is_finished가 FINISHED 상태에서만 True를 반환하는지 확인.
        # 시나리오: 초기 WAITING 상태 → FINISHED 전환.
        # 기대 결과: WAITING 시 is_finished=False, FINISHED 시 is_finished=True.
        seq = Sequence([1, 2, 3])
        assert seq.is_finished is False
        # [한국어] WAITING 상태에서 is_finished는 False

        seq.status = SequenceStatus.FINISHED
        # [한국어] WAITING → FINISHED 전환 (EOS 또는 max_tokens 도달 시 발생)
        assert seq.is_finished is True
        # [한국어] FINISHED 상태에서 is_finished는 True

    def test_num_blocks_calculation(self) -> None:
        """Test num_blocks calculation."""
        # [한국어] 테스트 목적: num_blocks가 token_count / block_size를 올림한 값인지 확인.
        # 시나리오 1: 64개 토큰 = 정확히 1블록.
        # 시나리오 2: 64개 + 1개 토큰 추가 = 2블록 필요.
        # 기대 결과: 초기 num_blocks=1, 토큰 추가 후 num_blocks=2.
        seq = Sequence([1] * 64)  # Exactly one block
        # [한국어] [1]*64: 64개의 동일 토큰(ID=1)으로 구성된 시퀀스 (기본 블록 크기=64)
        assert seq.num_blocks == 1
        # [한국어] ceil(64/64) = 1 블록

        seq.append_token(2)
        # [한국어] 65번째 토큰 추가 → 두 번째 블록 필요
        seq.status = SequenceStatus.RUNNING
        # [한국어] 상태 전환 (주: 이 특정 테스트에서는 append_token이 상태 확인 없이 실행될 수 있음)
        assert seq.num_blocks == 2  # Now needs 2 blocks
        # [한국어] ceil(65/64) = 2 블록 — 65번째 토큰이 두 번째 블록을 시작

    def test_block_retrieval(self) -> None:
        """Test block() method for retrieving token blocks."""
        # [한국어] 테스트 목적: block(idx) 메서드가 해당 블록의 토큰 목록을 올바르게 반환하는지 확인.
        # 시나리오: 128개 토큰(정확히 2블록) = block(0): 토큰 0~63, block(1): 토큰 64~127.
        # 기대 결과: block(0)==list(range(64)), block(1)==list(range(64,128)).
        # 도메인 배경: block()은 BlockManager가 특정 블록의 내용을 해시하거나
        #   프리픽스 캐시 일치를 검사할 때 사용한다.
        token_ids = list(range(128))  # 2 blocks
        # [한국어] 0~127 범위의 128개 토큰 ID (정확히 2블록 = 블록 크기 64 × 2)
        seq = Sequence(token_ids)

        block_0 = seq.block(0)
        # [한국어] block(0): 첫 번째 블록의 토큰 목록 (토큰 0~63)
        assert len(block_0) == 64          # [한국어] 첫 번째 블록은 64개 토큰으로 가득 참
        assert block_0 == list(range(64))  # [한국어] 토큰 ID 0부터 63까지 순서대로 포함

        block_1 = seq.block(1)
        # [한국어] block(1): 두 번째 블록의 토큰 목록 (토큰 64~127)
        assert len(block_1) == 64              # [한국어] 두 번째 블록도 64개 토큰으로 가득 참
        assert block_1 == list(range(64, 128)) # [한국어] 토큰 ID 64부터 127까지 순서대로 포함

    def test_block_retrieval_out_of_range(self) -> None:
        """Test that accessing invalid block raises IndexError."""
        # [한국어] 테스트 목적: 유효하지 않은 블록 인덱스 접근 시 IndexError가 발생하는지 확인.
        # 시나리오: 64개 토큰 = 1블록만 존재, block(1) 접근 시도.
        # 기대 결과: IndexError 발생, 오류 메시지에 "Block index" 포함.
        seq = Sequence([1] * 64)
        # [한국어] 64개 토큰 = 1개 블록만 존재 (block index: 0만 유효)

        with pytest.raises(IndexError, match="Block index"):
            seq.block(1)
            # [한국어] 존재하지 않는 두 번째 블록(index=1) 접근 → IndexError 발생해야 함


class TestSequenceGetItem:
    """Test sequence indexing with __getitem__."""
    # [한국어] Sequence의 __getitem__ 메서드 테스트 클래스.
    # Sequence는 인덱스로 개별 토큰에 접근할 수 있는 시퀀스 인터페이스를 제공한다.
    # 양수 인덱스와 음수 인덱스(Python 컨벤션) 모두 지원해야 한다.

    def test_getitem_access(self) -> None:
        """Test accessing tokens by index."""
        # [한국어] 테스트 목적: 양수 인덱스로 개별 토큰에 올바르게 접근하는지 확인.
        # 시나리오: [10, 20, 30, 40, 50] 토큰에서 인덱스 0, 2, 4 접근.
        # 기대 결과: seq[0]=10, seq[2]=30, seq[4]=50.
        token_ids = [10, 20, 30, 40, 50]  # [한국어] 식별하기 쉬운 10 단위 토큰 ID 사용
        seq = Sequence(token_ids)

        assert seq[0] == 10   # [한국어] 첫 번째 토큰 (인덱스 0) = 10
        assert seq[2] == 30   # [한국어] 세 번째 토큰 (인덱스 2) = 30
        assert seq[4] == 50   # [한국어] 마지막 토큰 (인덱스 4) = 50

    def test_getitem_negative_index(self) -> None:
        """Test negative indexing."""
        # [한국어] 테스트 목적: 음수 인덱스로 뒤에서부터 토큰에 올바르게 접근하는지 확인.
        # 시나리오: [10, 20, 30, 40, 50] 토큰에서 인덱스 -1, -2 접근.
        # 기대 결과: seq[-1]=50 (마지막), seq[-2]=40 (뒤에서 두 번째).
        # 도메인 배경: Python의 음수 인덱스 컨벤션을 지원하여 last_token 등을 편리하게 접근.
        token_ids = [10, 20, 30, 40, 50]  # [한국어] 5개 토큰
        seq = Sequence(token_ids)

        assert seq[-1] == 50   # [한국어] 마지막 토큰 (Python 음수 인덱스: -1 = 마지막) = 50
        assert seq[-2] == 40   # [한국어] 뒤에서 두 번째 토큰 (-2 = 마지막에서 한 칸 앞) = 40


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
    # [한국어] 이 파일을 직접 실행할 때 verbose 모드로 pytest 실행 (IDE 디버깅 시 편의)
