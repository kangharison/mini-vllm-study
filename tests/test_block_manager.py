"""Unit tests for BlockManager module.

This module tests the BlockManager class, focusing on:
- Block allocation and deallocation
- Prefix caching logic
- Persistence of cache across deallocations
- Block boundary handling
"""

# [한국어 설명] BlockManager 단위 테스트 모음 (test_block_manager.py)
#
# === 파일의 역할 ===
# 이 파일은 mini-vLLM 엔진의 KV 캐시 블록 관리자인 BlockManager 클래스를
# 단위 테스트(unit test)한다. BlockManager는 LLM 추론에서 PagedAttention
# 원리에 따라 KV(Key-Value) 캐시 메모리를 고정 크기 블록으로 쪼개 관리하는
# 핵심 컴포넌트이다. 여기서는 블록 할당(allocate), 해제(deallocate), 프리픽스
# 캐시 히트/미스, 해제 후에도 캐시 엔트리가 유지되는 지속성(persistence),
# Decode 단계 블록 경계 처리(may_append) 등 BlockManager의 핵심 동작을 검증한다.
#
# === 전체 아키텍처에서의 위치 ===
# mini-vLLM 추론 파이프라인은 크게 Scheduler → BlockManager → InferenceExecutor
# → 모델 forward의 흐름으로 이루어진다. BlockManager는 Scheduler가
# schedule()을 호출할 때 새 Sequence의 KV 캐시 블록을 물리적으로 할당하고,
# postprocess()에서 완료된 Sequence의 블록을 해제한다. 이 테스트 파일은
# tests/ 계층에 속하며, 실제 GPU 모델 forward 없이 순수 Python 레벨에서
# BlockManager 내부 상태 머신을 검증한다.
# 실행 컨텍스트: Rank 0 메인 프로세스(CPU), pytest 프레임워크 내 동기 실행.
# 멀티프로세스나 GPU 커널과 무관하며, 단순 자료구조 상태 검증에 집중한다.
#
# === 타 모듈과의 연결 ===
# 이 파일이 직접 의존하는 모듈:
#   - minivllm.engine.block_manager.BlockManager : 테스트 대상. 블록 풀, 프리픽스
#     캐시 인덱스(hash_to_block_id), 사용 중 블록 집합(used_block_ids),
#     회수 가능 집합(_free_set), block_size, 블록 객체 배열(blocks)을 보유.
#   - minivllm.engine.sequence.Sequence : 하나의 추론 요청을 표현하는 자료구조.
#     token_ids[], block_table[], num_cached_tokens, append_token() 메서드를 포함.
#   - minivllm.sampling_params.SamplingParams : 샘플링 하이퍼파라미터(온도, top_k 등).
#     이 테스트에서는 Sequence 생성에 필요한 인자로만 사용되며 기본값을 사용.
# 데이터 흐름: 테스트가 Sequence를 생성 → BlockManager.allocate()가 블록 할당 →
#   Block 객체의 hash/token_ids/ref_count가 갱신 → hash_to_block_id 인덱스 업데이트.
# 공유 자료구조: Block (block_id, ref_count, hash, token_ids), BlockManager 내부
#   _free_set, used_block_ids, hash_to_block_id 딕셔너리가 테스트에서 직접 검사된다.
#
# === 주요 함수/구조체 요약 ===
# TestBlockManagerInitialization : BlockManager 생성자의 정상/비정상 파라미터 검증.
#   num_blocks=0 또는 block_size=0 같은 잘못된 값에 대해 ValueError를 기대한다.
# TestBlockManagerAllocation : allocate() 메서드의 기본 동작 검증.
#   전체 블록(full block), 부분 블록(partial block), 여유 블록 없는 경우를 커버.
# TestPrefixCaching : 동일/상이 내용 시퀀스에 대한 프리픽스 캐시 히트/미스,
#   deallocate 후에도 hash_to_block_id 엔트리가 유지되는 지속성,
#   다른 내용으로 재사용 시 이전 해시 엔트리 무효화를 검증한다.
# TestBlockBoundary : Decode 단계 may_append() 동작 검증.
#   블록이 꽉 차면 새 블록을 할당하고, 부분 블록이 채워지면 해시가 확정됨을 확인.

import pytest  # [한국어] pytest 테스트 프레임워크 — 픽스처, 예외 검사(pytest.raises), 어서션 재작성 제공

from minivllm.engine.block_manager import BlockManager  # [한국어] 테스트 대상 클래스: KV 캐시 블록 풀 관리자
from minivllm.engine.sequence import Sequence  # [한국어] 추론 요청 1건을 표현하는 자료구조 (token_ids, block_table 포함)
from minivllm.sampling_params import SamplingParams  # [한국어] 샘플링 하이퍼파라미터 — 여기서는 Sequence 생성 인자로만 사용 (기본값)


class TestBlockManagerInitialization:
    """Test cases for BlockManager initialization."""

    # [한국어] BlockManager 초기화(생성자) 관련 테스트 클래스.
    # BlockManager는 생성 시 num_blocks개의 Block 객체를 미리 할당하고,
    # 전체를 _free_set에 등록하여 이후 allocate()가 바로 사용할 수 있도록 준비한다.
    # 잘못된 파라미터(num_blocks=0, block_size=0)는 ValueError로 거부해야 한다.

    def test_init(self):
        """Test initialization with valid parameters."""

        # [한국어] 검증 목표:
        #   BlockManager를 num_blocks=10, block_size=16으로 생성했을 때
        #   내부 상태가 "10개 블록 전부 사용 가능, 사용 중 블록 없음"으로 초기화되는지 확인한다.
        #
        # 시나리오: 유효한 파라미터(양수 num_blocks, 양수 block_size)로 생성.
        # 기대 결과: blocks 배열 길이 == 10, block_size == 16,
        #   get_num_free_blocks() == 10, used_block_ids 비어 있음.

        bm = BlockManager(num_blocks=10, block_size=16)  # [한국어] BlockManager 생성: 10개 블록, 블록당 16 토큰 슬롯 — 전체가 _free_set에 등록됨
        assert len(bm.blocks) == 10  # [한국어] blocks 배열이 정확히 num_blocks(10)개의 Block 객체를 가지고 있는지 검증
        assert bm.block_size == 16  # [한국어] 블록 크기(토큰 수)가 생성 인자 그대로 저장되었는지 검증
        assert bm.get_num_free_blocks() == 10  # [한국어] 아직 아무 블록도 할당하지 않았으므로 여유 블록 수 == 총 블록 수(10)
        assert len(bm.used_block_ids) == 0  # [한국어] 사용 중 블록 ID 집합이 비어 있어야 함 — 초기 상태에서 점유된 블록 없음

    def test_init_invalid(self):
        """Test initialization with invalid parameters."""

        # [한국어] 검증 목표:
        #   잘못된 파라미터로 BlockManager를 생성하려 할 때 ValueError가 발생하는지 확인한다.
        #
        # 시나리오 A: num_blocks=0 — 블록이 하나도 없는 매니저는 의미가 없으므로 거부.
        # 시나리오 B: block_size=0 — 토큰을 담을 수 없는 블록은 의미가 없으므로 거부.
        # 기대 결과: 두 경우 모두 ValueError 발생.

        with pytest.raises(ValueError):  # [한국어] num_blocks=0: 블록이 없으면 KV 캐시 관리 자체가 불가능 — ValueError 기대
            BlockManager(num_blocks=0, block_size=16)
        with pytest.raises(ValueError):  # [한국어] block_size=0: 블록당 토큰 0개는 물리적으로 무의미 — ValueError 기대
            BlockManager(num_blocks=10, block_size=0)


class TestBlockManagerAllocation:
    """Test cases for block allocation."""

    # [한국어] BlockManager.allocate() 메서드 관련 테스트 클래스.
    # allocate()는 Sequence의 token_ids를 block_size 단위로 쪼개 각 청크마다
    # 물리 블록을 할당한다. 청크가 block_size만큼 꽉 찬 경우(full block)는
    # xxhash로 해시를 계산하여 프리픽스 캐시 인덱스(hash_to_block_id)에 등록한다.
    # 마지막 청크가 block_size보다 짧은 경우(partial block)는 해시를 -1로 두고
    # token_ids를 Block에 저장하지 않는다(캐시 대상이 아니기 때문).

    def test_allocate_simple(self):
        """Test simple allocation for a sequence."""

        # [한국어] 검증 목표:
        #   token_ids가 정확히 block_size(4)개인 시퀀스를 할당하면
        #   1개의 완전한 블록(full block)이 할당되고, 해시와 token_ids가 블록에
        #   저장되며, hash_to_block_id 인덱스에 등록되는지 확인한다.
        #
        # 시나리오: Sequence([1,2,3,4]), block_size=4 → 청크 1개 = 전체 블록.
        # 기대 결과:
        #   - seq.block_table 길이 == 1
        #   - used_block_ids 길이 == 1 (해당 블록 ID 하나만 사용 중)
        #   - 여유 블록 수 == 9 (10 - 1)
        #   - block.token_ids == [1,2,3,4], block.hash != -1
        #   - hash_to_block_id[block.hash] == 해당 block_id

        bm = BlockManager(num_blocks=10, block_size=4)  # [한국어] 총 10개 블록, 블록당 4 토큰 슬롯으로 매니저 생성
        seq = Sequence([1, 2, 3, 4], SamplingParams())  # 1 block  # [한국어] token_ids=[1,2,3,4]: 정확히 block_size(4)와 일치 → 1개의 완전한 블록만 필요

        bm.allocate(seq)  # [한국어] allocate() 호출: [1,2,3,4]를 block_size(4)로 나누면 1개 청크, 청크가 꽉 찼으므로 해시 계산 후 등록

        assert len(seq.block_table) == 1  # [한국어] 4개 토큰 / block_size(4) = 1개 블록 → block_table에 block_id 1개만 있어야 함
        assert len(bm.used_block_ids) == 1  # [한국어] 방금 할당된 블록 1개가 used_block_ids에 등록됐는지 확인
        assert bm.get_num_free_blocks() == 9  # [한국어] 10개 중 1개 사용 → 남은 여유 블록 9개
        # Check that block has correct hash and tokens
        block_id = seq.block_table[0]  # [한국어] 시퀀스의 첫 번째(유일한) 블록 ID를 꺼냄
        block = bm.blocks[block_id]  # [한국어] block_id로 실제 Block 객체 조회 — block.hash, block.token_ids, block.ref_count 검사용
        assert block.token_ids == [1, 2, 3, 4]  # [한국어] 전체 블록(full block)이므로 allocate()가 block.update([1,2,3,4])를 호출했어야 함 — 토큰 목록 일치 확인
        assert block.hash != -1  # [한국어] 전체 블록이면 xxhash가 계산돼 hash가 -1이 아닌 유효한 정수 값이어야 함
        assert bm.hash_to_block_id[block.hash] == block_id  # [한국어] 프리픽스 캐시 인덱스에 block.hash → block_id 매핑이 등록됐는지 검증

    def test_allocate_partial(self):
        """Test allocation with partial blocks."""

        # [한국어] 검증 목표:
        #   token_ids가 block_size보다 짧은(partial) 시퀀스를 할당하면
        #   블록이 1개 할당되되, 해당 블록의 hash == -1, token_ids == [] 임을 확인한다.
        #
        # 시나리오: Sequence([1,2]), block_size=4 → 청크 1개 = 부분 블록 (2/4 채워짐).
        #   allocate()는 청크 길이가 block_size 미만이면 hash 계산을 건너뛰고
        #   block.update()를 호출하지 않는다. 따라서 Block 객체의 hash는 초기값 -1,
        #   token_ids는 빈 리스트 [] 상태로 남는다.
        #   이는 설계 결정이다: 부분 블록은 프리픽스 캐시 대상이 아니므로
        #   해시/토큰 저장이 불필요하고, 충돌 검사도 수행하지 않아도 된다.
        # 기대 결과: block.hash == -1, block.token_ids == []

        bm = BlockManager(num_blocks=10, block_size=4)  # [한국어] 총 10개 블록, 블록당 4 토큰 슬롯으로 매니저 생성
        seq = Sequence([1, 2], SamplingParams())  # Partial block  # [한국어] token_ids=[1,2]: block_size(4)보다 짧으므로 마지막 블록이 부분적으로 채워짐

        bm.allocate(seq)  # [한국어] allocate() 호출: 청크 길이(2) < block_size(4) → 부분 블록으로 처리, hash 계산 생략

        assert len(seq.block_table) == 1  # [한국어] 2개 토큰도 물리 블록 1개가 필요하므로 block_table 길이 1
        block_id = seq.block_table[0]  # [한국어] 할당된 블록의 ID를 꺼냄
        block = bm.blocks[block_id]  # [한국어] 실제 Block 객체 조회 — hash와 token_ids 상태를 검사하기 위해
        # Partial blocks don't compute hash immediately
        assert block.hash == -1  # [한국어] 부분 블록은 아직 꽉 차지 않았으므로 xxhash 계산이 이루어지지 않아 hash == -1 (초기값)
        assert (
            block.token_ids == []
        )  # Partial blocks don't store tokens until filled/updated?
        # Wait, allocate() calls block.update() only if hash_prev != -1 (which implies full block)
        # Let's check allocate logic:
        # if len(token_ids) == block_size: compute hash
        # else: hash_prev = -1
        # if hash_prev != -1: block.update()
        # So partial blocks are NOT updated with tokens in allocate()!
        # This seems like a potential bug or design choice?
        # Sequence.block(i) gets tokens.
        # But Block object needs to know its tokens?
        # Block.token_ids is used for collision check.
        # If it's partial, we don't cache it, so we don't check for collision.
        # So it's fine.
        # [한국어] token_ids == []: allocate()는 청크 길이 < block_size이면 block.update()를 호출하지 않는다.
        #   Block.token_ids는 해시 충돌 검사에만 사용되는데, 부분 블록은 캐시 대상이 아니므로
        #   충돌 검사 자체가 불필요하다. 따라서 token_ids를 저장하지 않아도 무방하다(설계 결정).
        assert block.hash == -1  # [한국어] 재확인: 부분 블록이므로 여전히 hash == -1이어야 함 — may_append()에서 블록이 꽉 찰 때 비로소 해시가 확정됨

    def test_allocate_no_free_blocks(self):
        """Test allocation fails when no blocks available."""

        # [한국어] 검증 목표:
        #   여유 블록이 없는 상태에서 allocate()를 호출하면 "No free blocks" 메시지를
        #   포함한 ValueError가 발생하는지 확인한다.
        #
        # 시나리오: num_blocks=1인 매니저에서 seq1에게 유일한 블록을 할당한 뒤,
        #   seq2를 위한 블록을 요청하면 더 이상 할당할 블록이 없어 예외가 발생해야 한다.
        # 기대 결과: ValueError(match="No free blocks")

        bm = BlockManager(num_blocks=1, block_size=4)  # [한국어] 총 블록 수를 1로 제한 — 고갈 시나리오를 만들기 위한 최소 구성
        seq1 = Sequence([1, 2, 3, 4], SamplingParams())  # [한국어] 첫 번째 시퀀스: 유일한 블록을 모두 소진할 4개 토큰
        bm.allocate(seq1)  # [한국어] seq1에게 유일한 블록(block_id=0)을 할당 → used_block_ids={0}, 여유 블록 수=0

        seq2 = Sequence([5, 6, 7, 8], SamplingParams())  # [한국어] 두 번째 시퀀스: 다른 내용(5,6,7,8)이므로 프리픽스 캐시 히트 없음
        with pytest.raises(ValueError, match="No free blocks"):  # [한국어] 여유 블록 0개인 상태에서 allocate() 호출 → "No free blocks" 오류 기대
            bm.allocate(seq2)


class TestPrefixCaching:
    """Test cases for prefix caching logic."""

    # [한국어] 프리픽스 캐시(Prefix Caching) 관련 테스트 클래스.
    # 프리픽스 캐시는 동일한 토큰 내용을 가진 블록을 여러 시퀀스가 공유하는 메커니즘이다.
    # BlockManager는 hash_to_block_id 딕셔너리를 인덱스로 사용해, allocate() 시
    # 새 블록 내용의 xxhash가 기존 캐시 엔트리와 일치하면 같은 물리 블록을 재사용한다.
    # 재사용 시 block.ref_count가 증가하고, deallocate() 시 감소(0이 되면 _free_set에 복귀).
    # 중요한 점: deallocate()가 ref_count를 0으로 만들어도 hash_to_block_id 엔트리는
    # 제거되지 않는다. 덕분에 나중에 같은 내용을 요청한 시퀀스가 캐시 히트로 즉시 재사용 가능.
    # 단, 다른 내용으로 해당 블록이 재점유되면 이전 해시 엔트리는 무효화(삭제)된다.

    def test_prefix_caching_hit(self):
        """Test that identical sequences share blocks."""

        # [한국어] 검증 목표:
        #   동일한 token_ids를 가진 두 시퀀스가 같은 물리 블록을 공유하는지,
        #   ref_count가 2로 증가하는지, 두 번째 시퀀스의 num_cached_tokens가
        #   정확히 기록되는지 확인한다.
        #
        # 시나리오:
        #   1) seq1 = Sequence([1,2,3,4]) → allocate() → block A 할당, hash 계산, 캐시 등록
        #   2) seq2 = Sequence([1,2,3,4]) → allocate() → 동일 hash로 캐시 히트 → block A 재사용
        # 기대 결과:
        #   - seq1.block_table[0] == seq2.block_table[0] (같은 물리 블록)
        #   - block A의 ref_count == 2 (두 시퀀스가 공유)
        #   - used_block_ids 길이 == 1 (블록 1개만 실제로 사용 중)
        #   - seq2.num_cached_tokens == 4 (캐시 히트로 건너뛴 토큰 수)

        bm = BlockManager(num_blocks=10, block_size=4)  # [한국어] 충분한 블록(10개)으로 매니저 생성 — 캐시 히트 시 1개만 사용됨을 확인하기 위해
        seq1 = Sequence([1, 2, 3, 4], SamplingParams())  # [한국어] 첫 번째 시퀀스: [1,2,3,4] 전체가 블록 1개에 딱 맞음
        bm.allocate(seq1)  # [한국어] seq1 할당: 새 블록 A 발급, xxhash([1,2,3,4]) 계산 → hash_to_block_id[hash_A] = block_id_A

        seq2 = Sequence([1, 2, 3, 4], SamplingParams())  # [한국어] 두 번째 시퀀스: seq1과 동일한 토큰 목록 → 캐시 히트 예상
        bm.allocate(seq2)  # [한국어] seq2 할당: xxhash([1,2,3,4]) 계산 → hash_to_block_id에서 기존 블록 A 발견 → ref_count++ 후 재사용

        # Should share the same block
        assert seq1.block_table[0] == seq2.block_table[0]  # [한국어] 두 시퀀스의 block_table 첫 엔트리가 동일 → 같은 물리 KV 캐시 블록을 공유
        block_id = seq1.block_table[0]  # [한국어] 공유 중인 블록 ID를 꺼냄
        assert bm.blocks[block_id].ref_count == 2  # [한국어] 두 시퀀스가 같은 블록을 참조 → ref_count == 2여야 함
        assert len(bm.used_block_ids) == 1  # [한국어] 물리적으로 사용 중인 블록은 단 1개(공유) — 새 블록이 추가로 발급되지 않음
        assert seq2.num_cached_tokens == 4  # [한국어] seq2는 캐시 히트로 4개 토큰을 처음부터 Prefill 없이 재사용 → num_cached_tokens == 4

    def test_prefix_caching_miss(self):
        """Test that different sequences use different blocks."""

        # [한국어] 검증 목표:
        #   마지막 토큰 하나만 다른 두 시퀀스가 서로 다른 물리 블록을 사용하는지,
        #   즉 캐시 미스가 올바르게 동작하는지 확인한다.
        #
        # 시나리오:
        #   1) seq1 = Sequence([1,2,3,4]) → allocate() → block A 할당
        #   2) seq2 = Sequence([1,2,3,5]) → allocate() → 마지막 토큰이 달라 다른 hash → block B 할당
        # 기대 결과:
        #   - seq1.block_table[0] != seq2.block_table[0] (다른 물리 블록)
        #   - used_block_ids 길이 == 2 (두 블록 모두 사용 중)

        bm = BlockManager(num_blocks=10, block_size=4)  # [한국어] 충분한 블록(10개)으로 매니저 생성 — 미스 시 블록 2개가 사용됨을 확인
        seq1 = Sequence([1, 2, 3, 4], SamplingParams())  # [한국어] 첫 번째 시퀀스: 토큰 [1,2,3,4]
        bm.allocate(seq1)  # [한국어] seq1 할당: hash = xxhash([1,2,3,4]), 블록 A 등록

        seq2 = Sequence([1, 2, 3, 5], SamplingParams())  # Different last token  # [한국어] 두 번째 시퀀스: 마지막 토큰만 5로 다름 → 전혀 다른 hash → 캐시 미스
        bm.allocate(seq2)  # [한국어] seq2 할당: hash = xxhash([1,2,3,5]), hash_to_block_id에 없음 → 새 블록 B 발급

        assert seq1.block_table[0] != seq2.block_table[0]  # [한국어] 다른 hash → 다른 물리 블록 → block_table 엔트리가 달라야 함
        assert len(bm.used_block_ids) == 2  # [한국어] 두 블록 모두 독립적으로 사용 중 → used_block_ids 크기 == 2

    def test_caching_across_deallocations(self):
        """Test that cache persists after deallocation."""

        # [한국어] 검증 목표:
        #   seq1을 deallocate()한 후에도 hash_to_block_id 엔트리가 유지되어
        #   동일 내용의 seq2가 같은 블록을 캐시 히트로 재사용할 수 있는지 확인한다.
        #   이것이 "프리픽스 캐시 지속성(persistence)"이다.
        #   블록이 _free_set에 있어도 해시 인덱스는 살아 있으므로
        #   다음 번 캐시 히트 시 해당 블록을 _free_set에서 꺼내 재사용한다.
        #
        # 시나리오:
        #   1) seq1 = Sequence([1,2,3,4]) → allocate() → block_id_1 할당, 해시 등록
        #   2) deallocate(seq1) → ref_count==0, _free_set에 추가, used_block_ids에서 제거
        #      — 그러나 hash_to_block_id[hash] == block_id_1은 유지됨
        #   3) seq2 = Sequence([1,2,3,4]) → allocate() → 캐시 히트 → block_id_1 재사용
        #      — ref_count를 다시 1로, _free_set에서 제거, used_block_ids에 재추가
        # 기대 결과: seq2.block_table[0] == block_id_1, ref_count==1, num_cached_tokens==4

        bm = BlockManager(num_blocks=10, block_size=4)  # [한국어] 충분한 블록으로 매니저 생성 — 해제 후 재사용 시나리오 검증
        seq1 = Sequence([1, 2, 3, 4], SamplingParams())  # [한국어] 첫 번째 시퀀스: [1,2,3,4]
        bm.allocate(seq1)  # [한국어] seq1에 블록 할당: hash 계산, hash_to_block_id 등록, used_block_ids 추가
        block_id_1 = seq1.block_table[0]  # [한국어] 할당된 물리 블록 ID를 저장 — 나중에 seq2가 같은 ID를 재사용하는지 비교할 기준값

        # Deallocate seq1
        bm.deallocate(seq1)  # [한국어] seq1 해제: 각 블록의 ref_count 감소 → 0이 되면 _free_set에 추가, used_block_ids에서 제거
        assert bm.blocks[block_id_1].ref_count == 0  # [한국어] 해제 후 ref_count가 0임을 확인 — 더 이상 어떤 시퀀스도 이 블록을 참조하지 않음
        assert block_id_1 in bm._free_set  # [한국어] ref_count==0인 블록은 회수 가능한 _free_set에 있어야 함 — 추후 재할당 가능 상태
        assert block_id_1 not in bm.used_block_ids  # [한국어] 해제된 블록은 used_block_ids에서 제거됐어야 함 — 현재 사용 중이 아님
        # Hash mapping should still exist!
        block_hash = bm.blocks[block_id_1].hash  # [한국어] 해제 후에도 Block 객체의 hash 필드는 변경되지 않음 — 캐시 엔트리가 살아있는지 확인용
        assert block_hash != -1  # [한국어] 전체 블록(full block)이었으므로 hash가 -1이 아닌 유효한 값이어야 함
        assert bm.hash_to_block_id.get(block_hash) == block_id_1  # [한국어] 핵심: deallocate 후에도 hash_to_block_id 엔트리가 유지됨 — 지속성(persistence) 검증

        # Allocate new sequence with same content
        seq2 = Sequence([1, 2, 3, 4], SamplingParams())  # [한국어] seq1과 동일한 토큰 [1,2,3,4] — 캐시 히트로 block_id_1 재사용 기대
        bm.allocate(seq2)  # [한국어] allocate(): xxhash([1,2,3,4])로 hash_to_block_id 검색 → block_id_1 발견 → _free_set에서 제거, ref_count=1, used_block_ids에 재추가

        # Should reuse the same block ID
        assert seq2.block_table[0] == block_id_1  # [한국어] seq2가 block_id_1을 재사용했는지 확인 — 프리픽스 캐시 지속성 동작 검증의 핵심
        assert bm.blocks[block_id_1].ref_count == 1  # [한국어] seq2 혼자 참조 중 → ref_count == 1
        assert block_id_1 in bm.used_block_ids  # [한국어] 재사용된 블록은 다시 used_block_ids에 들어가 있어야 함
        assert block_id_1 not in bm._free_set  # [한국어] 재사용된 블록은 _free_set에서 제거돼야 함 — 현재 활성 상태
        assert seq2.num_cached_tokens == 4  # [한국어] 캐시 히트로 4개 토큰 전부를 재사용 → Prefill 생략, num_cached_tokens == 4

    def test_cache_invalidation_on_reuse(self):
        """Test that cache mapping is removed when block is reused for different content."""

        # [한국어] 검증 목표:
        #   유일한 블록을 해제한 뒤 다른 내용으로 재할당할 때,
        #   이전 해시 엔트리가 무효화(삭제)되고 새 해시 엔트리로 대체되는지 확인한다.
        #
        # 시나리오:
        #   1) num_blocks=1인 매니저에서 seq1=[1,2,3,4] 할당 → block 0, old_hash 등록
        #   2) deallocate(seq1) → block 0이 _free_set으로 이동, hash_to_block_id[old_hash] 유지
        #   3) seq2=[5,6,7,8] 할당 → 캐시 미스(new_hash != old_hash) → 유일한 block 0 재사용
        #      — 재사용 전에 old_hash 엔트리 삭제 후 new_hash 엔트리 추가
        # 기대 결과:
        #   - seq2.block_table[0] == 0 (유일한 블록)
        #   - old_hash가 hash_to_block_id에 없음 (무효화됨)
        #   - new_hash가 hash_to_block_id에 있고 block_id == 0

        bm = BlockManager(num_blocks=1, block_size=4)  # Only 1 block  # [한국어] 총 블록을 1개로 제한 — 해제 후 다른 내용으로 강제 재사용하는 시나리오
        seq1 = Sequence([1, 2, 3, 4], SamplingParams())  # [한국어] 첫 번째 시퀀스: [1,2,3,4] — 유일한 block 0을 점유
        bm.allocate(seq1)  # [한국어] seq1 할당: block 0에 hash=xxhash([1,2,3,4]) 등록
        old_hash = bm.blocks[0].hash  # [한국어] seq1이 사용한 블록(0)의 해시값 저장 — 나중에 이 엔트리가 삭제됐는지 확인하는 기준값

        bm.deallocate(seq1)  # [한국어] seq1 해제: block 0 ref_count=0, _free_set={0}, used_block_ids={} — hash_to_block_id[old_hash]는 아직 남아 있음

        # Allocate sequence with DIFFERENT content
        # Should reuse the only available block (0)
        seq2 = Sequence([5, 6, 7, 8], SamplingParams())  # [한국어] 두 번째 시퀀스: 완전히 다른 내용 [5,6,7,8] → 캐시 미스 → block 0을 물리적으로 재점유해야 함
        bm.allocate(seq2)  # [한국어] allocate(): xxhash([5,6,7,8]) != old_hash → 캐시 미스 → _free_set에서 block 0 꺼냄
        #   block 0에 이미 old_hash 엔트리가 있었으므로 재사용 전에 hash_to_block_id에서 old_hash 키를 삭제하고
        #   block 0의 hash/token_ids를 새 값으로 갱신한 뒤 new_hash 엔트리를 추가함

        assert seq2.block_table[0] == 0  # [한국어] 유일한 블록(block 0)이 seq2에게 할당됐는지 확인
        # Old hash mapping should be gone
        assert old_hash not in bm.hash_to_block_id  # [한국어] 핵심: 다른 내용으로 블록이 재사용되면 이전 해시 엔트리는 hash_to_block_id에서 삭제돼야 함
        # New hash should be there
        new_hash = bm.blocks[0].hash  # [한국어] block 0의 현재 해시값(seq2 내용에 대한 hash = xxhash([5,6,7,8]))
        assert new_hash != old_hash  # [한국어] 다른 토큰 내용 → 다른 해시 값이어야 함
        assert bm.hash_to_block_id[new_hash] == 0  # [한국어] 새 hash 엔트리가 hash_to_block_id에 등록돼 block_id 0을 가리키는지 확인


class TestBlockBoundary:
    """Test cases for block boundary handling."""

    # [한국어] 블록 경계(Block Boundary) 처리 관련 테스트 클래스.
    # Decode 단계에서는 토큰을 하나씩 생성(append)한다. 현재 마지막 블록이 꽉 차면
    # 다음 Decode 스텝을 위해 새 블록을 발급해야 한다. 이 역할을 may_append()가 담당한다.
    # may_append()의 두 가지 책임:
    #   A) 마지막 블록이 block_size만큼 채워졌으면 새 블록을 할당한다.
    #   B) 막 채워진 블록의 hash를 계산하고 hash_to_block_id에 등록한다(최초 캐시 등록 시점).
    # 이를 통해 Decode 중에 채워진 블록이 이후 다른 시퀀스의 프리픽스 캐시로 활용될 수 있다.

    def test_may_append_allocates(self):
        """Test may_append allocates new block at boundary."""

        # [한국어] 검증 목표:
        #   이미 꽉 찬 블록에서 토큰이 하나 더 추가되면 may_append()가
        #   새 블록을 발급하는지 확인한다.
        #
        # 시나리오:
        #   1) block_size=2, seq=[1,2] → allocate() → block 0 (full), block_table=[0]
        #   2) seq.append_token(3) → seq.token_ids=[1,2,3], 길이 3
        #   3) may_append(seq) → token_ids 길이(3) > block_size*1(2) → 새 블록 필요 → block 1 발급
        # 기대 결과:
        #   - seq.block_table 길이 == 2 (기존 block 0 + 새 block 1)
        #   - used_block_ids 길이 == 2

        bm = BlockManager(num_blocks=10, block_size=2)  # [한국어] block_size=2: 블록당 2개 토큰 — 작은 값으로 경계 조건을 빠르게 만들기 위함
        seq = Sequence([1, 2], SamplingParams())  # Full block  # [한국어] token_ids=[1,2]: block_size(2)와 정확히 일치 → 할당 즉시 꽉 찬 블록 1개
        bm.allocate(seq)  # [한국어] allocate(): block 0 할당, full block이므로 hash 계산 및 hash_to_block_id 등록

        assert len(seq.block_table) == 1  # [한국어] 초기 상태: block_table에 block 0만 있어야 함

        # Append token 3 -> seq len 3 -> needs new block
        seq.append_token(3)  # [한국어] Decode 스텝: 토큰 3을 seq.token_ids에 추가 → token_ids=[1,2,3], 길이 3
        bm.may_append(seq)  # [한국어] may_append(): 현재 len(token_ids)=3, block_size=2 → ceil(3/2)=2 블록 필요 → block_table에 block 1개 추가

        assert len(seq.block_table) == 2  # [한국어] 새 블록이 추가됐으므로 block_table 길이 == 2 (block 0: 토큰[1,2], block 1: 토큰[3] 예정)
        assert len(bm.used_block_ids) == 2  # [한국어] 물리적으로 사용 중인 블록이 2개 — may_append()가 block 1을 used_block_ids에 추가했어야 함

    def test_may_append_finalizes_hash(self):
        """Test may_append finalizes hash when block fills up."""

        # [한국어] 검증 목표:
        #   처음에 부분 블록(partial)으로 시작한 블록이 may_append()를 통해
        #   꽉 채워질 때 hash가 계산되어 확정(finalize)되는지 확인한다.
        #
        # 시나리오:
        #   1) block_size=2, seq=[1] → allocate() → block 0 (partial, hash=-1)
        #   2) seq.append_token(2) → seq.token_ids=[1,2], 길이 2 = block_size
        #   3) may_append(seq) → 마지막 블록이 채워짐(길이%block_size==0) → hash 계산
        #      → hash_to_block_id 등록
        # 기대 결과:
        #   - block.hash != -1 (해시가 확정됨)
        #   - hash_to_block_id[block.hash] == block.block_id

        bm = BlockManager(num_blocks=10, block_size=2)  # [한국어] block_size=2: 1개 토큰 추가만으로 블록이 채워지는 최소 시나리오
        seq = Sequence([1], SamplingParams())  # Partial block  # [한국어] token_ids=[1]: block_size(2)보다 짧은 부분 블록 → allocate() 시 hash=-1
        bm.allocate(seq)  # [한국어] allocate(): block 0 할당, 길이(1) < block_size(2) → partial → hash=-1, token_ids=[]로 유지

        block = bm.blocks[seq.block_table[0]]  # [한국어] 할당된 block 0 객체를 직접 참조 — hash 변화를 추적하기 위해
        assert block.hash == -1  # [한국어] 아직 부분 블록이므로 hash가 -1(미확정)임을 확인

        # Append token 2 -> seq len 2 -> fills block
        seq.append_token(2)  # [한국어] Decode 스텝: 토큰 2를 추가 → token_ids=[1,2], 길이 2 = block_size → 블록이 꽉 참
        bm.may_append(seq)  # [한국어] may_append(): 마지막 블록(block 0)이 block_size(2)만큼 채워졌음을 감지
        #   → block.update([1,2]) 호출: xxhash([1,2]) 계산 → block.hash 확정
        #   → hash_to_block_id[block.hash] = block.block_id 등록
        #   새 블록은 아직 불필요(len(token_ids)==block_size*1, 정확히 맞음)

        assert block.hash != -1  # [한국어] may_append() 후 block.hash가 유효한 값으로 확정됐는지 확인 — -1이면 버그
        assert bm.hash_to_block_id[block.hash] == block.block_id  # [한국어] 확정된 hash가 hash_to_block_id에 올바르게 등록됐는지 확인 — 이후 프리픽스 캐시 히트에 사용됨
