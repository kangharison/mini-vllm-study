"""Block Manager module for KV cache management.

This module provides the BlockManager and Block classes which handle
physical block allocation and management for the KV cache, including
block hashing for prefix caching optimization.

The BlockManager uses a hash-based prefix cache to enable memory sharing
between sequences with common token prefixes, reducing total memory usage.
"""
# [한국어] KV 캐시 블록 관리 모듈 (block_manager.py)
#
# === 파일의 역할 ===
# BlockManager는 KV 캐시 메모리를 고정 크기 블록 단위로 관리하는 PagedAttention
# 핵심 구성요소다. 두 가지 주요 역할을 수행한다.
# (1) 블록 풀(pool) 관리: num_blocks개의 Block 객체를 생성하고,
#     free/used 집합으로 할당·해제를 O(1)에 처리한다.
# (2) 프리픽스 캐시(Prefix Cache): 블록이 꽉 찼을 때(block_size 토큰) xxhash로
#     블록 내용의 해시를 계산하고, hash_to_block_id 딕셔너리에 등록한다.
#     새 시퀀스 할당 시 해시 일치하는 블록이 있으면 ref_count를 올려 공유하여
#     중복 KV 계산을 피한다(프리픽스 캐시 히트).
#
# === 전체 아키텍처에서의 위치 ===
# 호출 체인:
#   LLMEngine.__init__()
#     → Scheduler.__init__() → BlockManager.__init__()   ← 초기화
#
#   Scheduler.schedule()
#     → BlockManager.can_allocate() / allocate()         ← Prefill 시 블록 할당
#     → BlockManager.can_append() / may_append()         ← Decode 시 블록 추가
#     → BlockManager.deallocate()                        ← 완료/선점 시 블록 해제
#
# InferenceExecutor는 BlockManager를 직접 호출하지 않는다.
# Sequence.block_table(BlockManager가 채워줌)을 읽어 slot_mapping·block_tables를 구성한다.
#
# 실행 컨텍스트: Rank 0 메인 프로세스 단일 스레드에서만 호출된다.
# Rank > 0 worker는 BlockManager를 사용하지 않는다.
#
# === 타 모듈과의 연결 ===
# 의존:
#   - Sequence (engine/sequence.py): block_table, num_cached_tokens,
#     num_blocks, block() 메서드를 통해 블록 내 토큰을 읽고, block_table에 쓴다.
#   - xxhash: 블록 내 토큰 ID의 빠른 해시 (64비트 비암호화 해시)
#   - struct: 정수 리스트를 바이트로 변환하여 xxhash에 전달
#
# 공유 자료구조:
#   - blocks[]: Block 객체 배열. InferenceExecutor의 kv_cache 텐서와 인덱스 대응.
#     blocks[i].block_id == i이며, kv_cache[:, :, i, ...] 가 이 블록의 KV 슬롯.
#   - hash_to_block_id: 프리픽스 캐시 인덱스. 체인 해시(이전 블록 해시 포함) 사용.
#
# === 주요 함수/구조체 요약 ===
#   Block               : 블록 1개 메타데이터 (block_id, ref_count, hash, token_ids)
#   BlockManager.allocate()   : Prefill 시 시퀀스에 블록 할당 + 프리픽스 캐시 조회
#   BlockManager.deallocate() : 완료 시 ref_count 감소 + 0이면 블록 반환
#   BlockManager.may_append() : Decode 시 블록 경계 감지 + 신규 블록 할당/해시 확정
#   BlockManager.compute_hash(): 블록 토큰의 체인 xxhash 계산 (프리픽스 캐시 키)

from __future__ import annotations  # [한국어] 타입 힌트 순방향 참조 허용 (Block 클래스 내부 참조용)

import struct         # [한국어] struct.pack: 정수 리스트 → 바이트 변환 (xxhash 입력용)
from collections import deque  # [한국어] free_block_ids: O(1) FIFO 큐 (왼쪽 dequeue)

import xxhash         # [한국어] xxh64: 빠른 비암호화 64비트 해시 — 프리픽스 캐시 키 생성

from minivllm.engine.sequence import Sequence        # [한국어] 생성 요청 상태 (block_table 등)
from minivllm.utils.logger_utils import get_logger   # [한국어] rank-aware 로거

logger = get_logger(__name__)


class Block:
    """Represents a physical memory block in the KV cache.

    Each block stores a fixed number of tokens' KV values. Blocks support
    prefix caching by storing a hash of their token sequence, allowing
    physical block sharing when token sequences match.

    Attributes:
        block_id: Unique identifier for this block in the block pool.
        ref_count: Number of sequences referencing this block.
            When 0, the block can be deallocated.
        hash: Hash of the token sequence in this block (-1 if not computed).
            Used for prefix caching to identify matching sequences.
        token_ids: List of token IDs stored in this block.
    """
    # [한국어]
    # Block - KV 캐시 물리 블록 1개를 나타내는 메타데이터 객체
    #
    # KV 캐시 텐서(InferenceExecutor.kv_cache)와의 관계:
    #   kv_cache[k_or_v, layer, block_id, token_offset, head, dim]
    #   이 Block 객체는 block_id에 해당하는 슬롯의 메타데이터만 관리한다.
    #   실제 K/V 텐서 값은 kv_cache에 있으며, Block은 그 주소를 모른다.
    #
    # 필드별 설명:
    #   block_id  : 블록 풀 내 고유 인덱스. kv_cache의 3번째 차원 인덱스와 동일.
    #               값 범위: [0, num_blocks). 변경되지 않는 불변 식별자.
    #
    #   ref_count : 이 블록을 참조하는 시퀀스 수.
    #               - 0: 미사용 (free pool에 있어야 함)
    #               - 1: 단독 사용 중
    #               - ≥2: 프리픽스 캐시로 여러 시퀀스가 공유 중
    #               해제 시 ref_count--, 0이 되면 _deallocate_block() 호출.
    #               동기화: 단일 스레드(Rank 0)에서만 변경되므로 락 불필요.
    #
    #   hash      : 블록 내 token_ids의 체인 xxhash 값.
    #               - -1: 미계산 (partial block 또는 reset 상태)
    #               - 양의 정수: 계산 완료된 해시 (hash_to_block_id 키로 사용)
    #               블록이 꽉 찼을 때(block_size 토큰)만 의미 있는 값.
    #               체인 해시 = xxhash(이전 블록 해시 바이트 || 현재 블록 토큰 바이트)
    #               → 동일한 블록 내용이라도 위치(접두사)가 다르면 해시가 달라짐
    #
    #   token_ids : 이 블록에 저장된 토큰 ID 복사본.
    #               프리픽스 캐시 히트 확인 시 해시 충돌을 검증하는 데 사용.
    #               (해시가 같아도 token_ids가 다르면 히트 아님)
    #               블록 크기 = block_size; partial block이면 len < block_size.

    def __init__(self, block_id: int) -> None:
        """Initialize a new block.

        Args:
            block_id: Unique identifier for this block.
        """
        # [한국어]
        # __init__ - 새 블록 초기화 (BlockManager 생성 시 일괄 호출)
        #
        # @block_id: 풀 내 고유 인덱스 (0 ~ num_blocks-1)
        # 초기 상태: 미할당(ref_count=0), 해시 없음(-1), 토큰 없음([])
        # 이 상태에서 block_id는 free_block_ids deque에 있다.
        self.block_id: int = block_id  # [한국어] 불변 식별자 — kv_cache 3번째 차원 인덱스
        self.ref_count: int = 0        # [한국어] 초기에는 미할당 상태
        self.hash: int = -1            # [한국어] -1: 해시 미계산 상태
        self.token_ids: list[int] = [] # [한국어] 빈 토큰 리스트

    def update(self, hash_val: int, token_ids: list[int]) -> None:
        """Update block with token data and hash.

        Args:
            hash_val: Hash value of the token sequence.
            token_ids: List of token IDs for this block.
        """
        # [한국어]
        # update - 블록 내용(해시 + 토큰)을 업데이트하여 프리픽스 캐시에 등록 가능 상태로 만든다
        #
        # @hash_val : compute_hash()로 계산한 체인 해시 값
        # @token_ids: 이 블록의 토큰 ID 목록 (block_size개, 꽉 찬 블록만 의미 있음)
        # @return   : 없음
        #
        # 호출 시점: 블록에 block_size개의 토큰이 채워졌을 때 (full block)
        #   - allocate() 에서 cache miss 시: 새 블록에 토큰/해시 기록
        #   - may_append() 에서 block_size % boundary == 0 시: 해시 확정
        #
        # list.copy(): token_ids 원본 변경이 캐시에 영향을 미치지 않도록 복사
        self.hash = hash_val             # [한국어] 프리픽스 캐시 키로 사용될 해시 값 저장
        self.token_ids = token_ids.copy()  # [한국어] 방어적 복사 (호출자의 리스트 변경 차단)

    def reset(self) -> None:
        """Reset block to initial allocated state.

        Clears token data and hash, but maintains the block as allocated
        with ref_count=1.
        """
        # [한국어]
        # reset - 블록을 할당된 빈 상태로 초기화
        #
        # _allocate_block(reset=True)에서 호출된다 (기본 경로).
        # ref_count=1로 설정해 "할당됨, 단독 사용" 상태로 만든다.
        # 기존 token_ids·hash는 지워 새 데이터를 받을 준비를 한다.
        # 단, hash_to_block_id에서의 제거는 _allocate_block()이 담당한다.
        self.ref_count = 1    # [한국어] 할당 직후 단독 참조 상태
        self.hash = -1        # [한국어] 해시 미계산 상태로 초기화
        self.token_ids.clear()  # [한국어] 기존 토큰 데이터 제거 (list.clear()로 메모리 재사용)


class BlockManager:
    """Manages physical KV cache blocks and prefix caching.

    This class allocates and deallocates memory blocks for the KV cache,
    implementing prefix caching through token sequence hashing. When multiple
    sequences share the same token prefix, they can reuse the same physical
    block, reducing memory usage.

    The BlockManager tracks:
    - Physical block allocation status
    - Reference counting for shared blocks
    - Hash values for prefix cache matching
    - Block table assignments for sequences

    Attributes:
        block_size: Number of tokens per block.
        blocks: List of all available Block objects.
        hash_to_block_id: Mapping from token hash to physical block ID
            for prefix cache lookups.
        free_block_ids: Queue of unallocated block IDs.
        used_block_ids: Set of currently allocated block IDs.
    """
    # [한국어]
    # BlockManager - KV 캐시 물리 블록 풀 + 프리픽스 캐시 관리자
    #
    # 핵심 자료구조:
    #   blocks[num_blocks]  : Block 객체 배열. blocks[i].block_id == i.
    #                         모든 블록은 항상 free 또는 used 중 하나에 속한다.
    #
    #   _free_set           : set[int] — 현재 할당 가능한 블록 ID 집합.
    #                         O(1) 멤버십 검사용.
    #
    #   free_block_ids      : deque[int] — 할당 순서를 유지하는 FIFO 큐.
    #                         _free_set과 함께 쌍으로 관리한다.
    #                         lazy tombstone 방식: deque에서 꺼낼 때
    #                         _free_set에 없으면 건너뜀(삭제 비용 O(n) 회피).
    #
    #   used_block_ids      : set[int] — 현재 할당된 블록 ID 집합. O(1) 조회.
    #
    #   hash_to_block_id    : dict[int, int] — {체인 해시 → block_id}.
    #                         프리픽스 캐시 인덱스. allocate()가 쓰고,
    #                         _deallocate_block()이 읽지 않음
    #                         (해시 제거는 _allocate_block(reset=True)에서 처리).
    #
    #   stats               : 디버깅용 카운터 (총 할당 수, 캐시 히트/미스 수).
    #
    # 블록 상태 전이:
    #   미할당(ref=0, free_set에 있음)
    #     → _allocate_block() → 할당(ref=1, used_set에 있음)
    #     → ref_count++ (캐시 히트로 공유) → 공유(ref≥2)
    #     → ref_count-- → ref=0 → _deallocate_block() → 미할당
    #
    # 동기화: 모든 메서드는 Rank 0 단일 스레드에서 호출됨. 락 불필요.

    def __init__(self, num_blocks: int, block_size: int) -> None:
        """Initialize the block manager.

        Allocates the block pool and initializes all tracking structures.

        Args:
            num_blocks: Total number of physical blocks in the KV cache.
            block_size: Number of tokens per block.

        Raises:
            ValueError: If num_blocks or block_size is invalid (<=0).
        """
        # [한국어]
        # __init__ - 블록 풀 초기화
        #
        # @num_blocks: 전체 블록 수. InferenceExecutor가 계산한 kv_cache의 3번째 차원 크기.
        # @block_size: 블록당 토큰 수. config.kvcache_block_size (기본 64, 64의 배수).
        # @return    : 없음. ValueError는 잘못된 파라미터 시 즉시 발생.
        #
        # 초기화 후 모든 블록은 free 상태:
        #   free_block_ids = deque([0, 1, ..., num_blocks-1])
        #   _free_set = {0, 1, ..., num_blocks-1}
        #   used_block_ids = {}
        #   hash_to_block_id = {}
        #
        # 호출 체인: Scheduler.__init__() → [이 함수]
        if num_blocks <= 0:
            raise ValueError(f"num_blocks must be positive, got {num_blocks}")
        if block_size <= 0:
            raise ValueError(f"block_size must be positive, got {block_size}")

        self.block_size: int = block_size    # [한국어] 블록당 토큰 수 (불변, 64의 배수)
        self.num_blocks: int = num_blocks    # [한국어] 전체 블록 풀 크기 (불변)
        self.blocks: list[Block] = [Block(i) for i in range(num_blocks)]
        # [한국어] 블록 풀: Block 객체 배열. blocks[i].block_id == i 불변 관계.
        # kv_cache의 3번째 차원(num_blocks)과 1:1 대응.

        self.hash_to_block_id: dict[int, int] = {}
        # [한국어] 프리픽스 캐시 인덱스: {체인 해시 → block_id}
        # compute_hash()가 생성한 해시를 키로, 해당 블록 ID를 값으로 저장.
        # allocate()의 캐시 히트 조회에 사용. 해시 충돌 시 token_ids 비교로 검증.

        self.free_block_ids: deque[int] = deque(range(num_blocks))
        # [한국어] 할당 가능한 블록 ID FIFO 큐.
        # _get_any_free_block()이 왼쪽에서 꺼냄 (deque[0]).
        # _deallocate_block()이 오른쪽에 추가 (append).
        # lazy tombstone: 큐에서 꺼낼 때 _free_set에 없으면 skip (O(1) 유지).

        self._free_set: set[int] = set(range(num_blocks))
        # [한국어] free_block_ids의 보조 집합: O(1) 멤버십 검사용.
        # 두 자료구조를 항상 동기 상태로 유지해야 한다.
        # 추가: _deallocate_block()에서 add(), 제거: _allocate_block()에서 remove()

        self.used_block_ids: set[int] = set()
        # [한국어] 현재 할당된 블록 ID 집합. O(1) 멤버십 검사.
        # allocate()의 캐시 히트 경로에서 "이미 used인가 vs free인가" 구분에 사용.

        self.stats = {
            "total_allocations": 0,  # [한국어] _allocate_block() 호출 횟수
            "cache_hits": 0,         # [한국어] 프리픽스 캐시 히트 횟수
            "cache_misses": 0,       # [한국어] 프리픽스 캐시 미스 횟수
        }

    @classmethod
    def compute_hash(cls, token_ids: list[int], prefix: int = -1) -> int:
        """Compute hash of token sequence for prefix caching.

        Uses xxhash for fast hashing with chained prefix support.

        Args:
            token_ids: List of token IDs to hash. Must not be empty.
            prefix: Hash of the previous block (for chained hashing).
                Default -1 means no prefix.

        Returns:
            Integer hash value of the token sequence.

        Raises:
            ValueError: If token_ids is empty.
        """
        # [한국어]
        # compute_hash - 블록 토큰의 체인 xxhash 계산 (프리픽스 캐시 키)
        #
        # @token_ids: 해시할 토큰 ID 리스트 (블록 하나의 내용, block_size개).
        #             빈 리스트면 ValueError.
        # @prefix   : 이전 블록의 해시값. -1이면 이 블록이 첫 번째.
        # @return   : 64비트 정수 해시 (xxh64.intdigest())
        #
        # 체인 해시(chained hash)의 목적:
        #   동일한 토큰 내용이라도 시퀀스 내 위치(앞에 오는 접두사)가 다르면
        #   해시가 달라져야 한다. 예:
        #     시퀀스 1: [A,B] [C,D]  → block1 hash = H([A,B]), block2 hash = H(H([A,B]) || [C,D])
        #     시퀀스 2: [X,Y] [C,D]  → block1 hash = H([X,Y]), block2 hash = H(H([X,Y]) || [C,D])
        #   block2가 [C,D]로 동일해도 체인 해시가 달라 오염 없이 독립적으로 캐시된다.
        #
        # 해시 구성:
        #   - prefix != -1이면 이전 해시 8바이트(little-endian)를 먼저 입력
        #   - 그 뒤 token_ids를 4바이트 signed int 배열로 직렬화해 입력
        #
        # classmethod: BlockManager 인스턴스 없이도 외부에서 직접 호출 가능.
        # 호출 체인: allocate() → [이 함수]
        #            may_append() → [이 함수]
        if not token_ids:
            raise ValueError("token_ids cannot be empty for hash computation")

        h = xxhash.xxh64()  # [한국어] xxh64 해시 객체 생성 (64비트, 매우 빠른 비암호화 해시)
        if prefix != -1:
            h.update(prefix.to_bytes(8, "little"))
            # [한국어] 이전 블록 해시를 리틀엔디언 8바이트로 직렬화해 입력
            # 이를 통해 "이전 컨텍스트"가 현재 해시에 포함됨 (체인 효과)
        h.update(struct.pack(f"<{len(token_ids)}i", *token_ids))
        # [한국어] struct.pack("<Ni", ...): token_ids를 리틀엔디언 signed int 배열로 직렬화
        # '<': little-endian, 'N'개 'i'(4바이트 signed int)
        # 이 바이트 시퀀스를 xxhash에 입력해 최종 해시 생성
        return h.intdigest()
        # [한국어] 64비트 unsigned 정수로 해시값 반환 (음수 없음, dict 키로 안전)

    def _get_any_free_block(self) -> int:
        """Return an arbitrary free block ID in O(1) amortized time.

        Uses a deque for approximate FIFO ordering with lazy tombstone cleanup.
        """
        # [한국어]
        # _get_any_free_block - 가용 블록 ID 하나를 O(1) 분할상환 시간에 반환
        #
        # @return: 현재 free인 블록의 block_id.
        # @raises RuntimeError: 가용 블록이 없을 때 (OOM 상황).
        #
        # Lazy tombstone 전략:
        #   deque에서 꺼낼 때 _free_set에 없으면 '이미 제거된 항목(tombstone)'이므로
        #   건너뛴다. deque에서 직접 제거하면 O(n)이 되므로, 대신 _free_set으로만
        #   유효성을 관리하고 deque는 FIFO 순서만 제공한다.
        #   결과: 각 블록 ID는 deque에 최대 1번 들어가므로 전체 작업은 O(n) 분할상환.
        #
        # 호출 체인: allocate() → [이 함수]
        #            may_append() → [이 함수]
        while self.free_block_ids:
            block_id = self.free_block_ids[0]  # [한국어] deque 앞에서 ID를 확인 (아직 제거 안 함)
            if block_id in self._free_set:
                return block_id  # [한국어] _free_set에 있으면 유효한 free 블록 → 반환
            self.free_block_ids.popleft()
            # [한국어] _free_set에 없으면 tombstone → deque에서 제거하고 다음 시도
        raise RuntimeError("No free blocks available")
        # [한국어] deque가 비었으면 가용 블록 없음 — OOM 상황

    def _validate_block_id(self, block_id: int) -> None:
        """Raise RuntimeError if block_id is out of valid range."""
        # [한국어]
        # _validate_block_id - block_id 범위 검사 (방어 코드)
        #
        # @block_id: 검사할 블록 ID
        # @raises RuntimeError: 범위 [0, num_blocks) 밖일 때
        #
        # 내부 메서드이므로 정상 흐름에서는 발생하지 않아야 한다.
        # 버그 조기 발견을 위한 assertion 역할.
        if block_id < 0 or block_id >= len(self.blocks):
            raise RuntimeError(
                f"Invalid block_id: {block_id}. Valid range: [0, {len(self.blocks)})"
            )

    def _allocate_block(self, block_id: int, reset: bool = True) -> Block:
        """Allocate a block from the free pool.

        Args:
            block_id: ID of the block to allocate.
            reset: Whether to reset the block state (clear data).
                Set to False when resurrecting a cached block.

        Returns:
            The allocated Block object.

        Raises:
            RuntimeError: If block is already allocated or block_id is invalid.
        """
        # [한국어]
        # _allocate_block - 블록을 free 풀에서 꺼내 할당 상태로 전환
        #
        # @block_id: 할당할 블록 ID (_get_any_free_block()이 반환한 값)
        # @reset   : True(기본): 블록을 초기화하고 기존 hash 매핑을 제거.
        #            False: 프리픽스 캐시에 있던 블록을 "부활"시킬 때 사용.
        #                   token_ids와 hash는 유지한 채 ref_count만 1로 설정.
        # @return  : 할당된 Block 객체
        # @raises  : RuntimeError — 이미 할당된 블록을 다시 할당 시도 (버그)
        #
        # reset=False 사용 경우 (allocate()의 캐시 히트 + used 아닌 경로):
        #   block_id가 _free_set에 있지만 hash_to_block_id에는 등록된 상태.
        #   (ref_count=0인데 캐시에는 살아있음 — 공유 해제 후 캐시 유지 상태)
        #   이때 token_ids를 지우면 캐시 데이터가 손실되므로 reset=False.
        #
        # 호출 체인: allocate() → [이 함수]
        #            may_append() → [이 함수]
        self._validate_block_id(block_id)  # [한국어] 범위 검사
        if block_id not in self._free_set:
            raise RuntimeError(f"Block {block_id} not in free blocks")
            # [한국어] free가 아닌 블록 할당 시도 — 이중 할당 버그

        self._free_set.remove(block_id)
        # [한국어] _free_set에서 제거 (deque는 lazy tombstone으로 나중에 처리)
        actual_id: int = block_id  # [한국어] 변수명 명확화 (블록 ID 그대로 사용)

        block: Block = self.blocks[actual_id]
        if block.ref_count != 0:
            raise RuntimeError(
                f"Block {actual_id} already allocated with ref_count={block.ref_count}"
            )  # [한국어] ref_count != 0인데 free_set에 있었음 — 상태 불일치 버그

        if reset:
            # [한국어] 일반 할당 경로: 기존 hash 매핑 제거 후 블록 초기화
            if block.hash != -1 and self.hash_to_block_id.get(block.hash) == actual_id:
                del self.hash_to_block_id[block.hash]
                # [한국어] 이 블록이 hash_to_block_id에 등록되어 있었으면 제거
                # (다른 블록이 같은 해시로 덮어쓴 경우 self가 아닐 수 있어 == 검사)
            block.reset()  # [한국어] ref_count=1, hash=-1, token_ids.clear()
        else:
            # [한국어] 부활(resurrect) 경로: 캐시 데이터 유지, ref_count만 설정
            block.ref_count = 1  # [한국어] 재활용: 기존 token_ids/hash 보존

        self.used_block_ids.add(actual_id)        # [한국어] used 집합에 추가
        self.stats["total_allocations"] += 1      # [한국어] 할당 통계 증가
        return block

    def _deallocate_block(self, block_id: int) -> None:
        """Deallocate a block back to the free pool.

        Args:
            block_id: ID of the block to deallocate.

        Raises:
            RuntimeError: If block is still in use (ref_count > 0) or invalid.
        """
        # [한국어]
        # _deallocate_block - ref_count=0인 블록을 free 풀로 반환
        #
        # @block_id: 해제할 블록 ID
        # @raises  : RuntimeError — ref_count > 0이면 아직 사용 중이므로 해제 불가
        #
        # 이 함수는 hash_to_block_id에서 해당 블록을 제거하지 않는다.
        # 블록이 free 풀로 돌아가도 해시 매핑은 유지되어
        # 추후 같은 해시의 시퀀스가 요청하면 "부활"(resurrect) 경로로 재사용 가능하다.
        # 단, _allocate_block(reset=True)에서 다른 블록에 할당될 때 매핑이 제거된다.
        #
        # 호출 체인: deallocate() → [이 함수]
        self._validate_block_id(block_id)  # [한국어] 범위 검사

        block: Block = self.blocks[block_id]
        if block.ref_count != 0:
            raise RuntimeError(
                f"Cannot deallocate block {block_id} with "
                f"ref_count={block.ref_count} (must be 0)"
            )  # [한국어] ref_count > 0이면 아직 참조 중 — 해제 금지

        self.used_block_ids.remove(block_id)   # [한국어] used 집합에서 제거
        self.free_block_ids.append(block_id)   # [한국어] deque 오른쪽에 추가 (FIFO)
        self._free_set.add(block_id)           # [한국어] free 집합에 추가

    def get_num_free_blocks(self) -> int:
        # [한국어]
        # get_num_free_blocks - 현재 가용 블록 수 반환
        #
        # @return: int — 할당 가능한 블록 수 (= len(_free_set))
        # Scheduler.get_num_free_blocks()에서 호출해 남은 KV 캐시 용량 확인.
        return len(self._free_set)  # [한국어] _free_set이 항상 정확한 가용 블록 집합

    def can_allocate(self, sequence: Sequence) -> bool:
        """Check if sequence can be allocated.

        Args:
            sequence: Sequence to check allocation feasibility for.

        Returns:
            True if enough free blocks exist for the sequence.
        """
        # [한국어]
        # can_allocate - 이 시퀀스를 위한 블록을 할당할 수 있는지 검사
        #
        # @sequence: 검사할 시퀀스 (block_table은 아직 비어 있어야 함)
        # @return  : True이면 allocate() 호출 가능 (블록 부족 없음)
        #
        # 참고: 프리픽스 캐시 히트가 있으면 실제 필요 블록 수가 줄어들 수 있지만,
        # 이 함수는 최악의 경우(히트 없음)로 검사해 보수적으로 판단한다.
        # Scheduler가 이 함수로 사전 검사하고, 실제 allocate()에서 캐시 활용.
        #
        # 호출 체인: Scheduler.schedule_prefill() → [이 함수]
        required_blocks = sequence.num_blocks  # [한국어] 최악의 경우 필요 블록 수 (캐시 미고려)
        available_blocks = len(self._free_set) # [한국어] 현재 가용 블록 수
        return available_blocks >= required_blocks

    def allocate(self, sequence: Sequence) -> None:
        """Allocate blocks for a sequence, using prefix caching when possible.

        This method implements the core prefix caching logic:
        1. Iterates through the sequence's blocks
        2. For full blocks (block_size tokens), computes hash and checks cache
        3. For cache hits (matching hash and tokens), increments ref count
        4. For cache misses, allocates a new block
        5. Updates the sequence's block table with allocated block IDs

        Prefix caching works by:
        - Full blocks have their hash stored in hash_to_block_id mapping
        - When a new sequence's block matches a cached block's hash and
          tokens, it can reuse the physical block
        - Reference counting ensures blocks are kept alive while in use

        Args:
            sequence: Sequence to allocate blocks for. Must have empty block_table.

        Raises:
            AssertionError: If sequence already has an allocated block table.
            ValueError: If not enough free blocks available for allocation.

        Note:
            After allocation, seq.block_table will contain the physical block
            IDs for each logical block in the sequence.
        """
        # [한국어]
        # allocate - Prefill 시 시퀀스에 블록 할당 (프리픽스 캐시 활용)
        #
        # @sequence: 블록을 할당받을 시퀀스. block_table이 비어 있어야 한다.
        # @return  : 없음. sequence.block_table과 sequence.num_cached_tokens를 갱신.
        #
        # 핵심 로직 — 블록 i마다:
        #   1. sequence.block(i)로 이 블록의 토큰 ID 추출
        #   2. 블록이 꽉 찼으면(len == block_size) 체인 해시 계산
        #   3. hash_to_block_id에서 조회 → 캐시 히트 판정 (해시 일치 + token_ids 일치)
        #      - 히트: ref_count 증가, num_cached_tokens += block_size
        #      - 미스: 새 블록 할당, update()로 해시/토큰 기록, 캐시에 등록
        #   4. block_table에 block_id 추가
        #
        # 체인 해시: 이전 블록의 해시(hash_prev)를 현재 블록 해시에 포함시켜
        #            동일한 토큰 내용이라도 시퀀스 내 위치(접두사)가 다르면 구별.
        #
        # 캐시 히트 검증: 해시 충돌(다른 토큰인데 해시가 같은 경우)을 방지하기 위해
        #                 token_ids를 직접 비교해 최종 확인.
        #
        # 호출 체인: Scheduler.schedule_prefill() → [이 함수]
        if sequence.block_table:
            raise ValueError("Sequence already has allocated blocks")
            # [한국어] 이미 블록이 할당된 시퀀스에 재할당 시도 — 버그

        if len(self._free_set) < sequence.num_blocks:
            raise ValueError(
                f"No free blocks available for allocation: need {sequence.num_blocks}, "
                f"have {len(self._free_set)}"
            )  # [한국어] 가용 블록 부족 — Scheduler가 can_allocate()로 사전 검사해야 함

        hash_prev: int = -1  # [한국어] 체인 해시 누적값: -1은 "이전 블록 없음" 초기 상태

        # [한국어] 시퀀스의 논리 블록 0번부터 순서대로 처리
        for i in range(sequence.num_blocks):
            token_ids: list[int] = sequence.block(i)
            # [한국어] i번째 블록의 토큰 ID 추출 (sequence.token_ids의 슬라이스)

            # [한국어] 꽉 찬 블록(block_size개)만 해시 계산 가능 — 부분 블록은 캐시 불가
            if len(token_ids) == self.block_size:
                hash_prev = self.compute_hash(token_ids, hash_prev)
                # [한국어] 체인 해시: 이전 블록 해시 + 현재 블록 토큰 → 새 해시
            else:
                hash_prev = -1  # [한국어] 부분 블록: 해시 불가 → 캐시 불가

            # [한국어] 프리픽스 캐시 조회
            block_id: int = -1
            if hash_prev != -1:
                block_id = self.hash_to_block_id.get(hash_prev, -1)
                # [한국어] 해시에 해당하는 블록 ID 조회 (-1이면 미등록)

            # [한국어] 캐시 히트 조건:
            #   1. 해시가 계산된 상태 (hash_prev != -1)
            #   2. 해시로 블록을 찾음 (block_id != -1)
            #   3. 유효한 block_id 범위
            #   4. token_ids가 실제로 일치 (해시 충돌 방지)
            cache_hit = (
                hash_prev != -1
                and block_id != -1
                and 0 <= block_id < len(self.blocks)
                and self.blocks[block_id].token_ids == token_ids
            )

            if not cache_hit:
                # [한국어] 캐시 미스: 새 블록 할당
                block_id = self._get_any_free_block()  # [한국어] 가용 블록 ID 획득
                block: Block = self._allocate_block(block_id)  # [한국어] 할당 (reset=True)
                self.stats["cache_misses"] += 1

                if hash_prev != -1:
                    # [한국어] 꽉 찬 블록이면 해시/토큰 기록 후 캐시에 등록
                    block.update(hash_prev, token_ids)
                    self.hash_to_block_id[hash_prev] = block_id
                # [한국어] 부분 블록(hash_prev==-1)이면 update 없이 빈 상태 유지
            else:
                # [한국어] 캐시 히트: 기존 블록 공유
                self.stats["cache_hits"] += 1
                sequence.num_cached_tokens += self.block_size
                # [한국어] 이 블록의 KV는 재계산 불필요 → InferenceExecutor가 건너뜀

                if block_id in self.used_block_ids:
                    # [한국어] 블록이 이미 다른 시퀀스에 의해 사용 중 → ref_count만 증가
                    block = self.blocks[block_id]
                    block.ref_count += 1  # [한국어] 공유 카운트 증가 (2 이상 가능)
                else:
                    # [한국어] 블록이 캐시에는 있지만 현재 used 아님 (ref_count=0, free 상태)
                    # → "부활": 해시/토큰 유지하며 할당 (reset=False)
                    block = self._allocate_block(block_id, reset=False)

            sequence.block_table.append(block_id)
            # [한국어] 논리 블록 i의 물리 블록 ID를 block_table에 기록

        # [한국어] 캐시 히트율 디버그 로그 출력
        total = self.stats["cache_hits"] + self.stats["cache_misses"]
        if total > 0:
            hit_rate = self.stats["cache_hits"] / total * 100
            logger.debug("Prefix cache hit rate: %.1f%%", hit_rate)

    def deallocate(self, sequence: Sequence) -> None:
        """Deallocate blocks for a sequence.

        This method:
        1. Decrements reference count for each block
        2. Deallocates blocks with reference count of 0
        3. Clears the sequence's block table

        Args:
            sequence: Sequence to deallocate blocks for.
        """
        # [한국어]
        # deallocate - 시퀀스 완료/선점 시 블록 반환
        #
        # @sequence: 블록을 반환할 시퀀스
        # @return  : 없음. sequence.block_table을 비우고 num_cached_tokens를 0으로 초기화.
        #
        # 동작:
        #   각 블록의 ref_count를 감소시킨다.
        #   ref_count가 0이 되면 _deallocate_block()으로 free 풀에 반환.
        #   ref_count가 아직 양수이면 다른 시퀀스가 공유 중 → 반환 안 함.
        #
        # reversed() 이유: 역순으로 해제하면 마지막(최신) 블록부터 해제돼
        #   메모리 단편화를 약간 줄이고, 캐시에서 사용 빈도 높은 앞 블록이 더 오래 남는다.
        #
        # hash_to_block_id에서는 제거하지 않는다.
        #   → ref_count=0으로 free 풀에 돌아가도 해시는 캐시에 남아
        #      동일 프리픽스 시퀀스가 오면 "부활"로 재사용 가능.
        #
        # 호출 체인: Scheduler.postprocess() → [이 함수]
        for block_id in reversed(sequence.block_table):
            # [한국어] 역순으로 각 블록 처리 (최신 블록부터)
            block: Block = self.blocks[block_id]
            block.ref_count -= 1  # [한국어] 참조 카운트 감소
            if block.ref_count == 0:
                self._deallocate_block(block_id)  # [한국어] 완전 해제 → free 풀 반환
            # [한국어] ref_count > 0이면 다른 시퀀스가 아직 공유 중 → 해제 안 함

        sequence.num_cached_tokens = 0  # [한국어] 캐시 토큰 수 초기화 (재할당 시 오염 방지)
        sequence.block_table.clear()    # [한국어] 블록 테이블 초기화

    def can_append(self, sequence: Sequence) -> bool:
        """Check if a new block can be allocated for a sequence.

        During decode, sequences grow token by token. When a sequence's
        token count crosses a block boundary (len(seq) % block_size == 0),
        a new block is needed on the next append.

        This method checks if there are enough free blocks to accommodate
        the next block allocation when needed.

        Args:
            sequence: Sequence to check append feasibility for.

        Returns:
            True if a new block can be allocated when the next boundary
            is crossed, False otherwise.

        Note:
            This returns True most of the time (when we're not at a boundary).
            Only when at a block boundary and low on free blocks does it
            return False, triggering sequence preemption.
        """
        # [한국어]
        # can_append - Decode 단계에서 다음 토큰을 추가할 수 있는지 검사
        #
        # @sequence: 토큰을 추가할 Decode 중인 시퀀스
        # @return  : True이면 may_append() 호출 가능 (블록 부족 없음)
        #
        # 블록 경계(block boundary) 개념:
        #   Decode는 토큰 1개씩 추가된다. 현재 토큰 수가 block_size의 배수가 되는 순간
        #   (len(seq) % block_size == 0), 다음 토큰은 새 블록이 필요하다.
        #   경계에 있을 때만 free 블록이 1개 이상 필요하다.
        #   경계 아닐 때는 현재 블록에 그냥 추가하므로 항상 True.
        #
        # Scheduler는 이 함수로 각 시퀀스를 검사하고,
        # False를 반환하면 해당 시퀀스를 선점(preempt)해 waiting으로 되돌린다.
        #
        # 호출 체인: Scheduler.schedule_decode() → [이 함수]
        needs_new_block: bool = len(sequence) % self.block_size == 0
        # [한국어] 현재 길이가 block_size 배수이면 다음 토큰에 새 블록 필요
        required_blocks = 1 if needs_new_block else 0
        # [한국어] 필요 블록: 경계이면 1, 아니면 0

        return len(self._free_set) >= required_blocks
        # [한국어] 가용 블록 >= 필요 블록이면 True

    def may_append(self, sequence: Sequence) -> None:
        """Append tokens to a sequence's last block, allocating new blocks
        as needed.

        This method handles the decode phase where sequences grow incrementally,
        managing block boundaries:
        1. When starting a new block (just moved past block_size boundary):
           - Allocate a new physical block
        2. When filling a block (just reached block_size tokens):
           - Finalize the block's hash for prefix caching
        3. When in a partial block: Do nothing

        Args:
            sequence: Sequence to append tokens to.

        Raises:
            AssertionError: If invariants about block state are violated
                (e.g., trying to allocate when no blocks are free).
        """
        # [한국어]
        # may_append - Decode 단계에서 새 토큰이 추가된 후 블록 상태 갱신
        #
        # @sequence: 방금 토큰 1개가 append된 Decode 시퀀스
        # @return  : 없음. 필요 시 block_table에 새 블록 추가, 해시 확정.
        #
        # 호출 시점: Scheduler.postprocess()가 seq.append_token() 직후 호출.
        # 즉, 이 함수가 불릴 때 시퀀스에는 이미 새 토큰이 추가된 상태다.
        #
        # 세 가지 경우:
        #
        # [경우 1] len(seq) % block_size == 1: 방금 새 블록에 첫 토큰이 들어옴
        #   → 이전 블록 해시가 확정됐는지 검증 후 새 블록 할당
        #   → block_table에 새 block_id 추가
        #   → 예: block_size=4, len=5 → 5%4=1 (4번째 블록 시작)
        #
        # [경우 2] len(seq) % block_size == 0: 현재 블록이 꽉 참
        #   → 이 블록의 체인 해시 계산 후 block.update() + hash_to_block_id 등록
        #   → 예: block_size=4, len=4 → 4%4=0 (첫 블록 완성)
        #         len=8 → 8%4=0 (두 번째 블록 완성)
        #
        # [경우 3] 그 외 (부분 블록 중간): 아무것도 하지 않음
        #   → 해시가 없는 상태(partial)가 맞는지만 검증
        #
        # 호출 체인: Scheduler.postprocess() → [이 함수]
        block_table: list[int] = sequence.block_table
        last_block: Block = self.blocks[block_table[-1]]
        # [한국어] 현재 마지막 블록 (새 토큰이 추가된 블록 또는 이제 가득 찬 블록)

        if len(sequence) % self.block_size == 1:
            # [한국어] 경우 1: 새 블록 시작 (len이 block_size의 배수+1)
            # 이전 블록(last_block)은 이미 가득 찼어야 하므로 해시가 있어야 함
            if last_block.hash == -1:
                raise RuntimeError(
                    f"Previous block {last_block.block_id} hash not finalized"
                )  # [한국어] 경우 2가 먼저 실행되지 않은 상태 — 순서 버그

            # [한국어] 새 블록 할당 후 block_table에 추가
            block_id: int = self._get_any_free_block()  # [한국어] 가용 블록 ID 획득
            self._allocate_block(block_id)              # [한국어] 할당 (reset=True, ref=1)
            block_table.append(block_id)                # [한국어] 시퀀스 블록 테이블에 등록

        elif len(sequence) % self.block_size == 0:
            # [한국어] 경우 2: 현재 블록이 꽉 참 → 해시 확정 및 캐시 등록
            if last_block.hash != -1:
                raise RuntimeError(f"Block {last_block.block_id} hash already set")
                # [한국어] 이미 해시가 있는 블록을 중복 확정 시도 — 버그

            # [한국어] 현재 마지막 블록의 토큰 추출 (꽉 찬 상태)
            token_ids: list[int] = sequence.block(sequence.num_blocks - 1)

            # [한국어] 이전 블록 해시 (체인 해시용): 블록이 2개 이상이면 앞 블록 해시 사용
            prefix: int
            prefix = self.blocks[block_table[-2]].hash if len(block_table) > 1 else -1
            # [한국어] 첫 번째 블록이면 prefix=-1 (이전 블록 없음)

            hash_val: int = self.compute_hash(token_ids, prefix)
            # [한국어] 체인 해시 계산: 이전 블록 해시 + 현재 블록 토큰
            last_block.update(hash_val, token_ids)
            # [한국어] 블록에 해시/토큰 기록 (프리픽스 캐시 등록 준비)
            self.hash_to_block_id[hash_val] = last_block.block_id
            # [한국어] 프리픽스 캐시에 등록: 이후 같은 접두사를 가진 시퀀스가 이 블록을 히트 가능

        else:
            # [한국어] 경우 3: 부분 블록 중간 — 아무것도 하지 않음
            # 불변 조건 검증: 부분 블록에는 해시가 없어야 함
            if last_block.hash != -1:
                raise RuntimeError(
                    f"Partial block {last_block.block_id} should not have hash"
                )  # [한국어] 부분 블록에 해시가 설정됨 — 상태 불일치 버그
