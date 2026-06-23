# [한국어 설명] LLM 엔진의 시퀀스(생성 요청) 상태 관리 모듈 (sequence.py)
#
# === 파일의 역할 ===
# 이 파일은 mini-vLLM 추론 엔진에서 단일 생성 요청(request)의 전체 상태를 표현하는
# Sequence 클래스와 상태 열거형 SequenceStatus를 정의한다.
# Sequence는 프롬프트 토큰부터 생성 토큰, KV 캐시 블록 할당 정보, 샘플링 파라미터,
# 그리고 멀티프로세스 IPC 직렬화 최적화까지 추론 1 요청의 "전체 생명주기"를 담는다.
# LLMEngine이 요청을 수신하면 Sequence 객체를 생성하고, Scheduler가 이 객체를
# waiting → running → finished 순서로 상태를 전이시키며 관리한다.
#
# === 전체 아키텍처에서의 위치 ===
# mini-vLLM 추론 파이프라인 중 '상태 단위(state unit)' 계층에 해당한다.
# 호출 체인 (생성 방향):
#   LLMEngine.add_request() → Sequence.__init__()  (요청 → 객체 생성)
#   Scheduler.schedule()    → Sequence.status 전이, BlockManager.allocate() → seq.block_table 갱신
#   InferenceExecutor       → seq.block_table, seq.token_ids 읽어 forward 입력 구성
#   Scheduler.postprocess() → seq.append_token(), seq.status = FINISHED
# 호출 체인 (IPC 직렬화 방향):
#   ModelRunner(Rank 0)  → pickle(seq) via __getstate__ → 공유 메모리 → worker broadcast
#   worker.forward()     → unpickle(seq) via __setstate__ → model.forward()
# 실행 컨텍스트: Rank 0 메인 프로세스가 Sequence를 생성·조작하며, worker 프로세스는
# __setstate__로만 복원(counter를 사용하지 않음).
#
# === 타 모듈과의 연결 ===
# 의존하는 모듈:
#   - minivllm/sampling_params.py : SamplingParams — 샘플링 하이퍼파라미터 컨테이너.
#     __init__에서 필드를 풀어 저장하고 __setstate__에서 재구성한다.
#   - collections.abc.Iterator, itertools.count : 클래스 변수 counter(단조 증가 ID 생성기).
#   - enum.Enum, enum.auto : SequenceStatus 열거형.
# 이 모듈에 의존하는 모듈:
#   - engine/llm_engine.py   : add_request()에서 Sequence 생성.
#   - engine/scheduler.py    : waiting/running 큐 원소, schedule()/postprocess() 조작 대상.
#   - engine/block_manager.py: allocate()/deallocate() 파라미터, block_table 갱신 주체.
#   - engine/inference_executor.py: token_ids, block_table, num_cached_tokens 읽어
#     slot_mapping / block_tables 텐서 구성.
#   - engine/model_runner.py : pickle 직렬화(broadcast) 및 __getstate__/__setstate__ 진입.
# 데이터 흐름:
#   [프롬프트 입력] → token_ids(prompt) → Prefill forward →
#   append_token() × N → token_ids(prompt+completion) → Decode forward (반복) →
#   status=FINISHED → detokenize → 사용자 반환
#
# === 주요 함수/구조체 요약 ===
# Sequence.__init__()    : 프롬프트 토큰으로 객체를 초기화. seq_id 채번, 상태 WAITING.
# Sequence.append_token(): Decode 단계에서 새로 샘플링된 토큰 1개를 추가. EOS 판정은 외부.
# Sequence.block()       : i번째 블록의 토큰 슬라이스 반환. BlockManager의 해시 계산에 사용.
# Sequence.__getstate__  : pickle 직렬화 — Decode 시 last_token 1개만 전송해 IPC 비용 절감.
# Sequence.__setstate__  : pickle 복원 — worker에서 token_ids 패딩 + sampling_params 재구성.
# SequenceStatus         : WAITING / RUNNING / FINISHED 상태 열거형.

"""Sequence management module for handling LLM input sequences.

This module provides the Sequence class which represents and manages
individual sequences/requests in the LLM engine, including token tracking,
cache management, and state serialization.
"""

# [한국어] Iterator 타입 힌트용. counter 클래스 변수의 정적 타입 표기에 사용.
from collections.abc import Iterator
# [한국어] Enum: 상태 열거형 기반 클래스. auto(): 값을 자동 할당해 WAITING=1, RUNNING=2, FINISHED=3.
from enum import Enum, auto
# [한국어] count(): 0부터 시작하는 무한 단조 증가 이터레이터. seq_id 채번에 사용.
#          멀티스레드/멀티프로세스 안전성은 Rank 0만 생성하는 설계로 보장(락 불필요).
from itertools import count

# [한국어] SamplingParams: 사용자가 지정하는 텍스트 생성 하이퍼파라미터 컨테이너.
#          temperature, top_p, top_k, min_p, max_tokens, ignore_eos 필드를 보유한다.
#          Sequence는 이 객체의 각 필드를 별도 스칼라로 풀어 저장해 직렬화 오버헤드를 줄인다.
from minivllm.sampling_params import SamplingParams

# [한국어] 이 모듈의 공개 API 목록. from minivllm.engine.sequence import * 시 내보낼 이름.
__all__ = ["Sequence", "SequenceStatus"]


# [한국어]
# SequenceStatus - 시퀀스(생성 요청)의 생명주기 상태를 나타내는 열거형.
#
# 상태 전이 다이어그램:
#   WAITING ──(Scheduler.schedule() Prefill 선택)──→ RUNNING
#   RUNNING ──(max_tokens 도달 or EOS 토큰 생성)──→ FINISHED
#   RUNNING ──(블록 부족으로 preempt)────────────→ WAITING  (재대기)
#
# 설정자: Scheduler.schedule() (WAITING→RUNNING), Scheduler.postprocess() (RUNNING→FINISHED),
#         __setstate__ (복원 시 num_completion_tokens 기준으로 WAITING/RUNNING 결정).
# 읽는 자: is_finished 프로퍼티, append_token() 가드 조건, model_runner broadcast 경로.
# 동기화: Rank 0 단일 스레드에서만 상태를 변경하므로 별도 락 불필요.
class SequenceStatus(Enum):
    """Enumeration of possible sequence statuses.

    Attributes:
        WAITING: Sequence is waiting to be processed.
        RUNNING: Sequence is currently being processed.
        FINISHED: Sequence generation is complete.
    """

    # [한국어] 대기 상태. add_request()로 생성된 직후의 초기 상태.
    #          Scheduler.waiting 큐에 있으며, 아직 KV 캐시 블록이 할당되지 않았거나
    #          preempt로 회수된 상태일 수 있다.
    WAITING = auto()
    # [한국어] 실행 중 상태. Prefill을 마치고 Decode 루프에 진입한 상태.
    #          Scheduler.running 큐에 있으며, block_table에 KV 블록이 할당되어 있다.
    #          worker에 broadcast되는 Sequence는 항상 이 상태여야 forward가 올바르게 동작한다.
    RUNNING = auto()
    # [한국어] 완료 상태. max_tokens 도달 또는 EOS 토큰 생성으로 생성이 끝난 상태.
    #          Scheduler.postprocess()가 판정하며, 이후 block_table 블록이 해제된다.
    #          append_token()은 FINISHED 상태에서 RuntimeError를 발생시켜 불변식을 보호한다.
    FINISHED = auto()


# [한국어]
# Sequence - LLM 추론 엔진의 단일 생성 요청(request) 상태 단위 클래스.
#
# 역할:
#   추론 요청 1개의 전체 상태를 단일 객체로 캡슐화한다.
#   (1) 토큰 상태: 프롬프트 + 생성 토큰 배열, 마지막 토큰, 각종 카운터.
#   (2) KV 캐시 상태: block_table(물리 블록 ID 목록), num_cached_tokens(프리픽스 캐시 히트).
#   (3) 샘플링 파라미터: temperature, top_p, top_k, min_p, max_tokens, ignore_eos.
#   (4) 직렬화 최적화: __getstate__/__setstate__로 Decode 시 IPC 비용 절감.
#
# 설계 원칙:
#   - SamplingParams 객체를 통째로 직렬화하지 않고 스칼라 필드로 풀어 저장한다.
#   - Decode 단계의 broadcast에서는 token_ids 전체 대신 last_token 1개만 전송한다.
#   - __init__을 거치지 않는 pickle 복원(worker)을 위해 __setstate__가 모든 필드를 재구성한다.
class Sequence:
    """Manages a single sequence (request) in the LLM engine.

    This class tracks a sequence's tokens, state, KV cache, and sampling
    parameters. It supports token-level operations, block-based cache
    management, and state serialization for distributed processing.

    Class Attributes:
        block_size: Size of each token block (in tokens). Used for
            organizing tokens into fixed-size blocks for efficient
            cache management. Default: 64.
        counter: Global counter for generating unique sequence IDs.

    Attributes:
        seq_id: Unique identifier for this sequence.
        status: Current status of the sequence (WAITING, RUNNING, FINISHED).
        token_ids: List of all token IDs in the sequence.
        last_token: The most recently added token ID.
        num_tokens: Total number of tokens in the sequence.
        num_prompt_tokens: Number of tokens in the original prompt.
        num_cached_tokens: Number of tokens that have been cached.
        block_table: List of physical block IDs for KV cache mapping.
        temperature: Sampling temperature for text generation.
        max_tokens: Maximum number of tokens to generate.
        ignore_eos: Whether to ignore end-of-sequence tokens.
    """

    # [한국어] 글로벌 단조 증가 시퀀스 ID 생성기.
    # 설정자: 클래스 정의 시 1회 초기화 (itertools.count(0) 시작, 0부터 무한 증가).
    # 읽는 자: __init__()에서 next(Sequence.counter)로 seq_id를 채번.
    # 값 범위: 0부터 시작하는 음이 아닌 정수, 이론적으로 무한 증가 (int 오버플로 없음).
    # 동기화: LLMEngine.add_request()는 Rank 0 메인 프로세스에서만 호출되므로
    #         여러 Sequence가 동시에 생성되는 경쟁 조건이 없어 별도 락 불필요.
    #         worker 프로세스는 __setstate__로만 Sequence를 복원하며 counter를 사용하지 않음.
    counter: Iterator[int] = count()

    # [한국어]
    # __init__ - 프롬프트 토큰으로 새 Sequence 객체를 초기화한다.
    #
    # @token_ids     : 프롬프트를 토크나이즈한 정수 토큰 ID 리스트. 최소 1개 이상 필요.
    #                  LLMEngine.add_request()가 tokenizer.encode(prompt)로 생성해 전달한다.
    # @sampling_params: 텍스트 생성 하이퍼파라미터. None이면 기본값(SamplingParams())으로 대체.
    # @block_size    : KV 캐시 블록 1개의 토큰 수(기본 64). Config.kvcache_block_size와 일치해야 한다.
    # @return        : (없음) 생성자이므로 self에 모든 필드를 초기화한다.
    #
    # 동기 배경:
    #   LLM 추론에서 요청 1개는 단일 Sequence 객체로 표현된다. 프롬프트 토큰 전체를 보유하고,
    #   이후 Decode 루프에서 append_token()으로 생성 토큰을 순차적으로 누적한다.
    #   SamplingParams의 각 필드를 스칼라로 풀어 저장함으로써 직렬화 시 불필요한
    #   객체 메타데이터 오버헤드를 제거한다.
    #
    # 동작 과정:
    #   1. sampling_params None 처리 → 기본값 할당.
    #   2. token_ids 빈 리스트 검증 (최소 1개 토큰 필요).
    #   3. counter에서 seq_id 채번 (글로벌 단조 증가).
    #   4. 상태, 토큰, 카운터, 블록 테이블, 샘플링 파라미터 필드 초기화.
    #
    # 실행 컨텍스트: Rank 0 메인 프로세스, LLMEngine.add_request() 호출 경로.
    # 호출 체인: LLMEngine.add_request() → [이 함수] → (이후 Scheduler.add()로 waiting 큐 투입)
    def __init__(
        self,
        token_ids: list[int],
        sampling_params: SamplingParams | None = None,
        block_size: int = 64,
    ) -> None:
        """Initialize a new sequence.

        Args:
            token_ids: List of initial token IDs (the prompt).
            sampling_params: Sampling parameters for generation.
                Defaults to a new SamplingParams() instance if not provided.
        """
        # [한국어] sampling_params가 None이면 기본값(온도 1.0, top_p 1.0, max_tokens 128 등)으로 대체.
        #          사용자가 파라미터를 생략해도 정상 동작 보장.
        if sampling_params is None:
            sampling_params = SamplingParams()

        # [한국어] 프롬프트가 비어있으면 ValueError를 발생. 최소 1개 토큰이 있어야
        #          Prefill forward의 입력 텐서를 구성할 수 있다.
        if not token_ids:
            raise ValueError("token_ids must contain at least one token")

        # [한국어] 글로벌 counter에서 다음 ID를 원자적으로 가져온다(Python GIL 범위 내 안전).
        #          seq_id는 로그, 에러 메시지, 디버깅에 사용되는 불변 식별자다.
        self.seq_id: int = next(Sequence.counter)
        # [한국어] 초기 상태는 WAITING. Scheduler.schedule()이 Prefill 대상으로 선택하면 RUNNING으로 전이.
        self.status: SequenceStatus = SequenceStatus.WAITING
        # [한국어] 프롬프트 토큰 ID 목록을 복사해 저장. 원본 리스트 변경이 시퀀스에 영향 주지 않도록 list() 복사.
        #          append_token() 호출로 Decode 토큰이 뒤에 누적된다.
        self.token_ids: list[int] = list(token_ids)
        # [한국어] 현재 시퀀스의 마지막 토큰 ID. Decode 단계에서 모델 forward의 입력이 되는 값.
        #          append_token()마다 갱신되며, __getstate__에서 Decode 직렬화의 핵심 페이로드다.
        self.last_token: int = self.token_ids[-1]
        # [한국어] 프롬프트 + 생성 토큰의 총 수. append_token() 호출마다 1 증가.
        #          num_blocks, last_block_num_tokens 등 블록 계산의 기준이 된다.
        self.num_tokens: int = len(self.token_ids)
        # [한국어] 프롬프트 토큰의 수. 초기화 후 불변. num_completion_tokens 계산의 기준.
        #          token_ids[:num_prompt_tokens]가 프롬프트, [num_prompt_tokens:]가 생성 결과.
        self.num_prompt_tokens: int = len(self.token_ids)
        # [한국어] 프리픽스 캐시(Prefix Caching) 히트로 이미 캐싱된 토큰 수.
        #          BlockManager.allocate()가 xxhash 매칭으로 재사용 가능한 블록을 찾으면 증가.
        #          Prefill forward에서는 token_ids[num_cached_tokens:] 구간만 실제로 계산한다.
        self.num_cached_tokens: int = 0
        # [한국어] 이 시퀀스가 점유하는 KV 캐시 물리 블록 ID 목록.
        #          설정자: BlockManager.allocate()가 블록을 할당할 때 추가.
        #          읽는 자: InferenceExecutor가 block_tables 텐서를 구성할 때 사용.
        #          슬롯 계산: slot = block_table[i] * block_size + offset (물리 KV 캐시 위치).
        #          초기값 []: 아직 블록이 할당되지 않은 WAITING 상태.
        self.block_table: list[int] = []
        # [한국어] KV 캐시 블록 크기(토큰 단위). Config.kvcache_block_size와 동일해야 한다.
        #          기본값 64는 vLLM의 기본 블록 크기와 동일. 블록 경계 계산의 분모로 사용.
        self.block_size: int = block_size
        # [한국어] 원본 SamplingParams 객체 참조. 직렬화에서는 사용하지 않고 스칼라 필드를 직접 저장.
        #          __setstate__에서 스칼라 필드로 재구성한다.
        self.sampling_params: SamplingParams = sampling_params
        # [한국어] 샘플링 온도(temperature). 0에 가까울수록 greedy(최고 확률 토큰 선택),
        #          높을수록 무작위성 증가. Sampler의 temperature scaling 단계에서 사용.
        self.temperature: float = sampling_params.temperature
        # [한국어] Top-p(nucleus) 샘플링 임계값. 누적 확률이 top_p를 넘는 토큰만 후보로 유지.
        #          1.0이면 전체 어휘 허용. Sampler의 top_p 필터링 단계에서 사용.
        self.top_p: float = sampling_params.top_p
        # [한국어] Top-k 샘플링 값. 확률 상위 k개 토큰만 후보로 유지.
        #          0 또는 음수면 비활성. Sampler의 top_k 필터링 단계에서 사용.
        self.top_k: int = sampling_params.top_k
        # [한국어] 최소 확률 임계값(min_p). 최고 확률 토큰 대비 min_p 미만인 토큰을 제거.
        #          0.0이면 비활성. Top-p/k와 함께 샘플링 분포를 조절하는 추가 필터.
        self.min_p: float = sampling_params.min_p
        # [한국어] 최대 생성 토큰 수. num_completion_tokens >= max_tokens이면 Scheduler가 FINISHED로 전이.
        #          프롬프트 토큰을 포함하지 않는 순수 생성 토큰 수 제한.
        self.max_tokens: int = sampling_params.max_tokens
        # [한국어] EOS(End-of-Sequence) 토큰 무시 여부. True이면 EOS가 생성되어도 max_tokens까지 계속 생성.
        #          False(기본)이면 EOS 토큰이 나오는 즉시 FINISHED로 전이.
        self.ignore_eos: bool = sampling_params.ignore_eos

    # [한국어]
    # __len__ - 시퀀스의 전체 토큰 수(프롬프트 + 생성)를 반환한다.
    #
    # @return: num_tokens (int) — 프롬프트 토큰과 생성 토큰을 합산한 총 토큰 수.
    #
    # 동기 배경:
    #   Python 내장 len() 프로토콜 지원. Scheduler나 로깅 코드에서 len(seq)로 길이를 조회한다.
    #
    # 실행 컨텍스트: Rank 0 메인 프로세스. 읽기 전용, 부작용 없음.
    # 호출 체인: (외부) len(seq) → [이 함수] → self.num_tokens 반환
    def __len__(self) -> int:
        """Return the total number of tokens in the sequence.

        Returns:
            The total number of tokens (prompt + completion).
        """
        # [한국어] num_tokens는 append_token()마다 갱신되는 단순 카운터.
        #          token_ids 리스트의 len()을 매번 계산하는 것보다 효율적이다.
        return self.num_tokens

    # [한국어]
    # __getitem__ - 인덱스로 특정 위치의 토큰 ID를 반환한다.
    #
    # @key   : 토큰 인덱스 (int). 음수 인덱스(-1 = 마지막)도 Python 리스트 규칙으로 지원.
    # @return: 해당 위치의 토큰 ID (int).
    #
    # 동기 배경:
    #   Python 시퀀스 프로토콜 지원. seq[i]로 특정 위치 토큰에 접근하거나,
    #   슬라이싱(seq[a:b])을 통해 블록 범위 토큰을 조회할 수 있다.
    #
    # 실행 컨텍스트: Rank 0 메인 프로세스. 읽기 전용, 부작용 없음.
    # 호출 체인: (외부) seq[i] → [이 함수] → self.token_ids[key] 반환
    def __getitem__(self, key: int) -> int:
        """Get a token by index.

        Args:
            key: Index of the token to retrieve.

        Returns:
            The token ID at the specified index.
        """
        # [한국어] token_ids 리스트의 인덱스 접근을 위임. 범위 초과 시 Python 기본 IndexError 발생.
        return self.token_ids[key]

    # [한국어]
    # is_finished (property) - 시퀀스 생성이 완료되었는지 확인하는 읽기 전용 속성.
    #
    # @return: bool — status == FINISHED이면 True, 그 외(WAITING/RUNNING)이면 False.
    #
    # 동기 배경:
    #   Scheduler.postprocess()와 LLMEngine의 루프 종료 조건 판정에 사용된다.
    #   직접 status 열거형을 비교하는 코드를 한 곳으로 모아 실수를 줄인다.
    #
    # 실행 컨텍스트: Rank 0 메인 프로세스. 읽기 전용, 부작용 없음.
    # 호출 체인: Scheduler.postprocess() / LLMEngine → seq.is_finished → [이 함수]
    @property
    def is_finished(self) -> bool:
        """Check if sequence generation is finished.

        Returns:
            True if the sequence status is FINISHED, False otherwise.
        """
        # [한국어] SequenceStatus.FINISHED와의 열거형 동등 비교. WAITING/RUNNING이면 False.
        return self.status == SequenceStatus.FINISHED

    # [한국어]
    # num_completion_tokens (property) - 프롬프트 이후 생성된 토큰 수를 반환하는 읽기 전용 속성.
    #
    # @return: int — num_tokens - num_prompt_tokens. 생성 시작 전(Prefill)에는 0.
    #
    # 동기 배경:
    #   (1) max_tokens 도달 여부 판정: num_completion_tokens >= max_tokens → FINISHED.
    #   (2) __getstate__에서 Prefill(0) vs Decode(>0) 경로를 구분하는 핵심 조건.
    #   (3) completion_token_ids 슬라이싱 경계 확인에 간접 사용.
    #
    # 실행 컨텍스트: Rank 0 메인 프로세스 및 __getstate__ 호출 경로. 읽기 전용.
    # 호출 체인: Scheduler.postprocess() / __getstate__ → seq.num_completion_tokens → [이 함수]
    @property
    def num_completion_tokens(self) -> int:
        """Get the number of generated completion tokens.

        Returns:
            The number of tokens generated after the prompt.
        """
        # [한국어] 전체 토큰 수에서 프롬프트 토큰 수를 빼면 생성 토큰 수.
        #          append_token()마다 num_tokens가 증가하므로 이 값도 자동으로 갱신된다.
        return self.num_tokens - self.num_prompt_tokens

    # [한국어]
    # prompt_token_ids (property) - 원본 프롬프트를 구성하는 토큰 ID 목록을 반환하는 읽기 전용 속성.
    #
    # @return: list[int] — token_ids[:num_prompt_tokens] 슬라이스. 초기 프롬프트 토큰 목록.
    #
    # 동기 배경:
    #   detokenize(텍스트 복원) 시 프롬프트와 생성 부분을 구분하거나,
    #   프리픽스 해시 계산에서 프롬프트 영역만 추출할 때 사용한다.
    #
    # 실행 컨텍스트: Rank 0 메인 프로세스. 읽기 전용, 새 리스트 객체 반환(슬라이싱).
    # 호출 체인: LLMEngine.detokenize() / 외부 → seq.prompt_token_ids → [이 함수]
    @property
    def prompt_token_ids(self) -> list[int]:
        """Get the token IDs from the original prompt.

        Returns:
            List of token IDs that make up the prompt.
        """
        # [한국어] num_prompt_tokens는 __init__ 이후 불변이므로 슬라이스 경계가 항상 유효하다.
        #          슬라이싱은 새 리스트를 반환하므로 반환값을 수정해도 token_ids에 영향 없음.
        return self.token_ids[: self.num_prompt_tokens]

    # [한국어]
    # completion_token_ids (property) - Decode 단계에서 생성된 토큰 ID 목록을 반환하는 읽기 전용 속성.
    #
    # @return: list[int] — token_ids[num_prompt_tokens:] 슬라이스. 생성 토큰 목록.
    #          생성 전(Prefill 완료 직전)에는 빈 리스트([]).
    #
    # 동기 배경:
    #   사용자에게 반환할 생성 텍스트를 detokenize할 때 이 슬라이스를 decode한다.
    #   생성 후반에 토큰 히스토리를 분석하거나 반복 패널티를 적용할 때도 활용된다.
    #
    # 실행 컨텍스트: Rank 0 메인 프로세스. 읽기 전용, 새 리스트 객체 반환.
    # 호출 체인: LLMEngine.detokenize() / 외부 → seq.completion_token_ids → [이 함수]
    @property
    def completion_token_ids(self) -> list[int]:
        """Get the generated completion token IDs.

        Returns:
            List of token IDs that have been generated (after prompt).
        """
        # [한국어] num_prompt_tokens 이후의 모든 토큰이 생성 결과다. append_token()이 뒤에 누적한 값들.
        return self.token_ids[self.num_prompt_tokens :]

    # [한국어]
    # num_cached_blocks (property) - 프리픽스 캐시로 이미 캐싱된 완전한 블록 수를 반환하는 읽기 전용 속성.
    #
    # @return: int — num_cached_tokens // block_size. 완전히 채워진 캐시 히트 블록 수.
    #
    # 동기 배경:
    #   BlockManager.allocate()가 프리픽스 캐시 히트 블록을 재사용한 후 num_cached_tokens를 설정한다.
    #   InferenceExecutor는 block_table[:num_cached_blocks]는 이미 KV가 있고,
    #   [num_cached_blocks:]는 새로 Prefill forward로 채워야 한다는 정보를 이 속성으로 얻는다.
    #
    # 실행 컨텍스트: Rank 0 메인 프로세스 및 InferenceExecutor. 읽기 전용.
    # 호출 체인: InferenceExecutor.prepare_prefill() → seq.num_cached_blocks → [이 함수]
    @property
    def num_cached_blocks(self) -> int:
        """Get the number of blocks that have been cached.

        Returns:
            Number of complete blocks in the KV cache.
        """
        # [한국어] 정수 나눗셈(//): 부분 블록은 캐시 히트로 간주하지 않는다.
        #          예: block_size=64, num_cached_tokens=128 → 2개 블록 캐시됨.
        #              num_cached_tokens=100 → 1개 블록만 완전 캐시됨 (나머지 36토큰은 미캐시).
        return self.num_cached_tokens // self.block_size

    # [한국어]
    # num_blocks (property) - 전체 토큰을 저장하는 데 필요한 KV 캐시 블록 수(올림)를 반환하는 속성.
    #
    # @return: int — ceil(num_tokens / block_size). 항상 1 이상.
    #
    # 동기 배경:
    #   BlockManager가 이 시퀀스에 몇 개의 블록을 할당해야 하는지 판단하는 기준.
    #   마지막 블록은 block_size보다 적은 토큰을 담을 수 있는 부분 블록일 수 있다.
    #   num_blocks * block_size >= num_tokens 불변식을 항상 만족한다.
    #
    # 실행 컨텍스트: Rank 0 메인 프로세스. 읽기 전용.
    # 호출 체인: BlockManager.allocate() / block() 범위 검사 → seq.num_blocks → [이 함수]
    @property
    def num_blocks(self) -> int:
        """Get the total number of blocks needed for all tokens.

        Calculates the total number of blocks required to store all
        tokens in the sequence, using ceiling division.

        Returns:
            Total number of blocks needed.
        """
        # [한국어] 올림 나눗셈 공식: ceil(a/b) == (a + b - 1) // b.
        #          예: num_tokens=65, block_size=64 → (65+63)//64 = 128//64 = 2 블록.
        #              num_tokens=64, block_size=64 → (64+63)//64 = 127//64 = 1 블록.
        return (self.num_tokens + self.block_size - 1) // self.block_size

    # [한국어]
    # last_block_num_tokens (property) - 마지막 블록에 실제로 들어있는 토큰 수를 반환하는 읽기 전용 속성.
    #
    # @return: int — 1 이상 block_size 이하. 마지막 블록이 가득 찬 경우 block_size, 부분 블록이면 그보다 작음.
    #
    # 동기 배경:
    #   Decode 단계에서 새 토큰을 추가할 때 마지막 블록에 자리가 남아있는지(< block_size)
    #   아니면 새 블록이 필요한지(== block_size)를 BlockManager.may_append()가 판단하는 데 사용한다.
    #   또한 InferenceExecutor가 slot_mapping의 마지막 슬롯 오프셋 계산에 활용한다.
    #
    # 실행 컨텍스트: Rank 0 메인 프로세스. 읽기 전용.
    # 호출 체인: BlockManager.may_append() → seq.last_block_num_tokens → [이 함수]
    @property
    def last_block_num_tokens(self) -> int:
        """Get the number of tokens in the last (possibly incomplete) block.

        Returns:
            Number of tokens in the last block, which may be less than
            block_size if not full.
        """
        # [한국어] 전체 토큰 수에서 완전한 (num_blocks - 1)개 블록의 토큰을 빼면 마지막 블록의 토큰 수.
        #          예: num_tokens=65, block_size=64, num_blocks=2 → 65 - (2-1)*64 = 65 - 64 = 1.
        #              num_tokens=128, block_size=64, num_blocks=2 → 128 - (2-1)*64 = 64 (가득 참).
        return self.num_tokens - (self.num_blocks - 1) * self.block_size

    # [한국어]
    # block - i번째 블록에 속하는 토큰 ID 목록을 반환한다.
    #
    # @i     : 블록 인덱스 (int, 0-indexed). 유효 범위 [0, num_blocks).
    # @return: list[int] — token_ids[i*block_size : (i+1)*block_size] 슬라이스.
    #          블록이 완전히 채워진 경우 block_size개, 마지막 부분 블록이면 그보다 적을 수 있음.
    #
    # 동기 배경:
    #   BlockManager가 프리픽스 캐시를 위해 블록 단위 해시를 계산할 때 이 함수로 토큰을 가져온다.
    #   xxhash(seq.block(i)) 결과를 hash_to_block_id 딕셔너리로 조회해 캐시 히트 여부를 판단한다.
    #
    # 에러 처리:
    #   범위를 벗어난 인덱스(i < 0 또는 i >= num_blocks)에 대해 상세한 진단 정보와 함께 IndexError 발생.
    #
    # 실행 컨텍스트: Rank 0 메인 프로세스 (BlockManager 호출 경로). 읽기 전용.
    # 호출 체인: BlockManager.allocate() [prefix cache hash 계산] → [이 함수] → token_ids 슬라이스
    def block(self, i: int) -> list[int]:
        """Get token IDs for a specific block.

        Args:
            i: Index of the block to retrieve (0-indexed).

        Returns:
            List of token IDs in the specified block.

        Raises:
            IndexError: If block index i is out of valid range [0, num_blocks).
        """
        # [한국어] 범위 검사: i가 [0, num_blocks) 밖이면 상세 에러 메시지와 함께 IndexError 발생.
        #          seq_id, num_tokens, block_size를 포함해 디버깅 시 원인 추적을 돕는다.
        if not (0 <= i < self.num_blocks):
            raise IndexError(
                f"Block index {i} out of range [0, {self.num_blocks}). "
                f"Sequence ID: {self.seq_id}, "
                f"Total tokens: {self.num_tokens}, "
                f"Block size: {self.block_size}"
            )
        # [한국어] i번째 블록의 토큰 구간을 슬라이싱. 마지막 블록은 (i+1)*block_size가 num_tokens를
        #          초과할 수 있지만 Python 슬라이싱은 범위를 자동으로 클리핑하므로 안전하다.
        #          예: i=0, block_size=64 → token_ids[0:64] (첫 블록 64개 토큰).
        return self.token_ids[i * self.block_size : (i + 1) * self.block_size]

    # [한국어]
    # append_token - Decode 단계에서 새로 샘플링된 토큰 1개를 시퀀스에 추가한다.
    #
    # @token_id: 샘플러가 생성한 새 토큰의 ID (int). 0 이상이어야 한다 (어휘 인덱스).
    # @return  : None. self.token_ids, self.last_token, self.num_tokens를 in-place 갱신.
    #
    # 동기 배경:
    #   Decode forward가 완료되면 Sampler가 다음 토큰 ID를 반환하고,
    #   Scheduler.postprocess()가 이 메서드를 호출해 시퀀스 상태를 갱신한다.
    #   EOS 토큰 판정과 max_tokens 도달 검사는 이 메서드 밖에서(Scheduler) 처리한다.
    #
    # 동작 과정:
    #   1. token_id 음수 검사 → ValueError (어휘 인덱스는 항상 0 이상).
    #   2. FINISHED 상태 검사 → RuntimeError (완료 후 추가 불가).
    #   3. token_ids 리스트에 추가, last_token 갱신, num_tokens 증가.
    #
    # 주의사항:
    #   이 메서드는 EOS 여부나 max_tokens 도달을 판단하지 않는다.
    #   완료 조건 판정은 Scheduler.postprocess()의 책임이다.
    #
    # 실행 컨텍스트: Rank 0 메인 프로세스. Scheduler.postprocess() 호출 경로.
    # 호출 체인: Scheduler.postprocess() → [이 함수] → self.token_ids.append() / self.num_tokens += 1
    def append_token(self, token_id: int) -> None:
        """Add a new token to the sequence.

        This method is called during generation to add newly sampled
        tokens to the sequence. It updates all relevant sequence state
        including token tracking and completion counter.

        Args:
            token_id: The token ID to append to the sequence.

        Note:
            This method is called for each token generated during the
            decode phase. It updates token_ids, last_token, and num_tokens
            but does NOT check for sequence completion - that should be
            handled by the scheduler based on EOS tokens or max_tokens.

        Raises:
            ValueError: If token_id is negative (invalid token).
            RuntimeError: If sequence is already finished.
        """
        # [한국어] 어휘 인덱스(token_id)는 음수일 수 없다. 잘못된 샘플러 결과를 조기에 탐지한다.
        #          seq_id를 포함해 어느 시퀀스에서 발생했는지 추적 가능하도록 한다.
        if token_id < 0:
            raise ValueError(
                f"Token ID must be non-negative, got {token_id}. "
                f"Sequence ID: {self.seq_id}"
            )

        # [한국어] FINISHED 상태의 시퀀스에 토큰을 추가하면 불변식이 깨진다.
        #          (이미 블록이 해제된 상태일 수 있고, EOS 이후 생성은 논리 오류)
        if self.status == SequenceStatus.FINISHED:
            raise RuntimeError(
                f"Cannot append token to finished sequence. "
                f"Sequence ID: {self.seq_id}, Token ID: {token_id}"
            )

        # [한국어] 새 토큰을 token_ids 리스트 끝에 추가. O(1) amortized (Python list.append).
        self.token_ids.append(token_id)
        # [한국어] 마지막 토큰을 갱신. Decode forward의 입력, __getstate__의 직렬화 페이로드.
        self.last_token = token_id
        # [한국어] 총 토큰 수를 1 증가. num_blocks, last_block_num_tokens, num_completion_tokens
        #          등 이 값에 의존하는 모든 속성이 자동으로 갱신된 값을 반영한다.
        self.num_tokens += 1

    # [한국어]
    # __getstate__ - pickle 직렬화 시 Sequence 상태를 최적화된 튜플로 반환한다.
    #
    # @return: 12-tuple — (num_tokens, num_prompt_tokens, num_cached_tokens, block_table,
    #          block_size, token_data, temperature, top_p, top_k, min_p, max_tokens, ignore_eos).
    #          token_data는 Prefill(num_completion_tokens==0) 시 token_ids(list), Decode 시 last_token(int).
    #
    # 동기 배경:
    #   ModelRunner(Rank 0)가 worker에 Sequence를 broadcast할 때 pickle 직렬화를 사용한다.
    #   Decode 단계에서 forward에 필요한 것은 현재 스텝의 마지막 토큰 1개뿐이다.
    #   token_ids 전체를 직렬화하면 시퀀스 길이에 비례해 IPC(프로세스 간 통신) 비용이
    #   선형으로 증가하므로, Decode 시에는 last_token 1개만 직렬화해 오버헤드를 O(1)로 유지한다.
    #   SamplingParams 객체를 통째로 직렬화하지 않고 스칼라 필드만 포함해 객체 메타데이터 오버헤드도 제거한다.
    #
    # 직렬화 전략:
    #   - Prefill (num_completion_tokens == 0): token_ids 전체 필요 → list 그대로 직렬화.
    #   - Decode  (num_completion_tokens  > 0): last_token 1개만 필요 → int 1개로 최적화.
    #
    # 실행 컨텍스트: Rank 0 메인 프로세스. ModelRunner.broadcast_data() 호출 경로.
    # 호출 체인: ModelRunner.run() → pickle.dumps(seq) → [이 함수] → 튜플 반환 → 공유 메모리 전송
    def __getstate__(
        self,
    ) -> tuple[
        int,
        int,
        int,
        list[int],
        int,
        list[int] | int,
        float,
        float,
        int,
        float,
        int,
        bool,
    ]:
        """Prepare sequence state for serialization/pickling.

        This method optimizes serialization by only storing complete
        prompt tokens separately; completion tokens are stored as
        just the last generated token to save memory.

        Returns:
            A tuple containing:
            - num_tokens: Total number of tokens
            - num_prompt_tokens: Number of prompt tokens
            - num_cached_tokens: Number of cached tokens
            - block_table: Physical block table for cache mapping
            - token_ids or last_token: Full prompt or just the last
              generated token (for memory efficiency)
            - temperature: Sampling temperature
            - top_p: Top-p sampling threshold
            - top_k: Top-k sampling value
            - min_p: Minimum probability threshold
            - max_tokens: Maximum tokens to generate
            - ignore_eos: Whether to ignore end-of-sequence token
        """
        return (
            # [한국어] 총 토큰 수. __setstate__에서 num_blocks 등 파생 속성 계산의 기준.
            self.num_tokens,
            # [한국어] 프롬프트 토큰 수. __setstate__에서 num_completion_tokens 계산, 상태 복원에 사용.
            self.num_prompt_tokens,
            # [한국어] 프리픽스 캐시 히트 토큰 수. worker에서 num_cached_blocks 계산에 사용.
            self.num_cached_tokens,
            # [한국어] 물리 KV 캐시 블록 ID 목록. worker forward에서 block_tables 텐서 구성에 사용.
            self.block_table,
            # [한국어] KV 캐시 블록 크기(토큰 단위). 슬롯 주소 계산(slot = block_id * block_size + offset)에 사용.
            self.block_size,
            # [한국어] 직렬화 최적화 핵심:
            #   - Prefill (num_completion_tokens == 0): 프롬프트 전체(token_ids list)를 직렬화.
            #     Prefill forward는 전체 프롬프트 토큰이 입력으로 필요하기 때문.
            #   - Decode  (num_completion_tokens  > 0): 마지막 토큰(int 1개)만 직렬화.
            #     Decode forward는 현재 스텝의 토큰 1개만 입력으로 필요하며,
            #     나머지 토큰의 KV는 이미 캐시에 저장되어 있어 재전송이 불필요하다.
            #     시퀀스 길이가 길어져도 IPC 비용이 O(1)으로 유지된다.
            self.token_ids if self.num_completion_tokens == 0 else self.last_token,
            # [한국어] 이하 6개: SamplingParams 스칼라 필드. 객체 통째 직렬화 대신 스칼라만 포함해
            #          SamplingParams 클래스 메타데이터 오버헤드를 제거한다.
            #          __setstate__에서 이 6개 값으로 SamplingParams 객체를 재구성한다.
            self.temperature,  # [한국어] 샘플링 온도.
            self.top_p,        # [한국어] Top-p 누적 확률 임계값.
            self.top_k,        # [한국어] Top-k 후보 수.
            self.min_p,        # [한국어] 최소 확률 임계값.
            self.max_tokens,   # [한국어] 최대 생성 토큰 수.
            self.ignore_eos,   # [한국어] EOS 토큰 무시 여부.
        )

    # [한국어]
    # __setstate__ - pickle 역직렬화(unpickling) 시 __getstate__ 튜플로 Sequence 상태를 복원한다.
    #
    # @state: 12-tuple — __getstate__가 반환한 형식과 동일한 튜플.
    # @return: None. self 필드들을 in-place로 복원한다.
    #
    # 동기 배경:
    #   worker 프로세스가 Rank 0으로부터 수신한 pickle 데이터를 Sequence 객체로 복원할 때 호출된다.
    #   중요: pickle 복원은 __init__을 거치지 않으므로 이 메서드가 모든 필드를 직접 설정해야 한다.
    #   특히 sampling_params 객체는 스칼라 6개에서 직접 재구성하며,
    #   status는 num_completion_tokens 기준으로 WAITING/RUNNING 중 하나로 복원한다.
    #
    # worker 특화 최적화 (Decode 경로):
    #   token_data가 int(last_token)이면 worker는 forward에 실제로 필요한
    #   마지막 토큰 1개만 수신한 것이다. 이 경우 [0]*num_tokens 패딩 후
    #   마지막 원소만 실제 토큰으로 설정해 len(token_ids) == num_tokens 불변식을 유지한다.
    #   앞쪽의 0들은 Decode forward에서 실제로 접근되지 않는 플레이스홀더다.
    #
    # 상태 복원 로직:
    #   - num_completion_tokens == 0 (Prefill): token_data는 list → token_ids로 복원.
    #   - num_completion_tokens  > 0 (Decode):
    #     - token_data가 int → [0]*num_tokens 패딩 후 [-1]에 실제 토큰 설정 (worker 최적화 경로).
    #     - token_data가 list → 그대로 복원 (Rank 0 내부 경로 또는 완전 데이터 전송 경우).
    #   - status: num_completion_tokens > 0 이면 RUNNING, 0이면 WAITING.
    #
    # 실행 컨텍스트: worker 프로세스(Rank > 0). ModelRunner.loop() 내 broadcast 수신 경로.
    # 호출 체인: worker.broadcast_data() 수신 → pickle.loads(data) → [이 함수] → seq 복원 → model.forward()
    def __setstate__(
        self,
        state: tuple[
            int,
            int,
            int,
            list[int],
            int,
            list[int] | int,
            float,
            float,
            int,
            float,
            int,
            bool,
        ],
    ) -> None:
        """Restore sequence state from serialization/unpickling.

        This method reconstructs a sequence from its serialized state,
        restoring all required attributes.

        Args:
            state: A tuple containing serialized sequence state in the
                format returned by __getstate__.
        """
        # [한국어] 튜플을 언패킹해 각 필드를 복원한다.
        #          token_data는 Prefill이면 list, Decode이면 int(last_token)이다.
        #          __init__을 거치지 않으므로 여기서 명시적으로 모든 필드를 설정해야 한다.
        (
            self.num_tokens,        # [한국어] 총 토큰 수 복원.
            self.num_prompt_tokens, # [한국어] 프롬프트 토큰 수 복원.
            self.num_cached_tokens, # [한국어] 프리픽스 캐시 히트 토큰 수 복원.
            self.block_table,       # [한국어] 물리 KV 캐시 블록 ID 목록 복원.
            self.block_size,        # [한국어] KV 캐시 블록 크기(토큰 단위) 복원.
            token_data,             # [한국어] list(Prefill) 또는 int(Decode 최적화) 임시 변수.
            self.temperature,       # [한국어] 샘플링 온도 복원.
            self.top_p,             # [한국어] Top-p 임계값 복원.
            self.top_k,             # [한국어] Top-k 값 복원.
            self.min_p,             # [한국어] 최소 확률 임계값 복원.
            self.max_tokens,        # [한국어] 최대 생성 토큰 수 복원.
            self.ignore_eos,        # [한국어] EOS 무시 여부 복원.
        ) = state

        # Calculate completion tokens count for logic check
        # [한국어] num_completion_tokens를 계산해 Prefill/Decode 경로를 분기한다.
        #          이 값이 0이면 아직 Prefill 단계, 0보다 크면 Decode 단계.
        num_completion_tokens = self.num_tokens - self.num_prompt_tokens

        # [한국어] Prefill 단계: token_data는 프롬프트 토큰 전체 list.
        if num_completion_tokens == 0:
            # [한국어] 정상 경로: token_data가 list → 그대로 token_ids로 복원.
            if isinstance(token_data, list):
                self.token_ids = token_data
            # [한국어] 방어 경로: 단일 토큰 프롬프트가 int로 직렬화된 경우(예외적 상황).
            #          list로 래핑해 token_ids 불변식(리스트 타입) 유지.
            else:
                self.token_ids = [token_data]
            # [한국어] 복원된 token_ids의 마지막 원소를 last_token으로 설정.
            self.last_token = self.token_ids[-1]
        # [한국어] Decode 단계: token_data는 last_token(int) 또는 드물게 전체 list.
        else:
            # [한국어] worker 최적화 경로: Decode 직렬화로 last_token(int) 1개만 수신.
            #          forward에 필요한 것은 마지막 위치의 토큰 1개뿐이므로,
            #          앞쪽 (num_tokens-1)개는 0으로 패딩해 len(token_ids) == num_tokens 불변식을 유지한다.
            #          패딩 값 0은 실제 forward에서 접근되지 않는 플레이스홀더다.
            if isinstance(token_data, int):
                # Worker optimization: only last token is needed for decode;
                # pad with zeros to satisfy len(token_ids) == num_tokens
                # [한국어] num_tokens 크기의 0 패딩 리스트 생성. 메모리는 소비하지만 비용은 O(num_tokens).
                #          IPC 전송 비용(O(num_tokens) 데이터 직렬화)보다 로컬 패딩이 훨씬 저렴하다.
                self.token_ids = [0] * self.num_tokens
                # [한국어] 마지막 원소에만 실제 토큰 ID를 설정. Decode forward 입력의 핵심 값.
                self.token_ids[-1] = token_data
                # [한국어] last_token을 수신한 토큰 ID로 설정.
                self.last_token = token_data
            # [한국어] 완전 데이터 경로: 드물게 전체 token_ids list가 전달된 경우.
            #          Rank 0 내부 테스트 또는 비최적화 경로에서 발생할 수 있다.
            else:
                # [한국어] 수신한 전체 리스트를 그대로 복원.
                self.token_ids = token_data
                # [한국어] 리스트가 비어있는 경우를 방어적으로 처리 (정상적으로는 발생하지 않음).
                self.last_token = self.token_ids[-1] if self.token_ids else 0

        # [한국어] num_completion_tokens > 0이면 이미 Decode 중이므로 RUNNING으로 복원.
        #          worker에서 수신하는 시퀀스는 항상 Decode 단계(RUNNING)여야 forward가 올바르게 동작한다.
        #          0이면 Prefill 직전(WAITING) 상태로 복원 (Rank 0 내부 재사용 경로).
        self.status = (
            SequenceStatus.RUNNING
            if num_completion_tokens > 0
            else SequenceStatus.WAITING
        )

        # [한국어] SamplingParams 객체를 스칼라 6개 필드로 재구성한다.
        #          __init__을 거치지 않은 pickle 복원이므로 sampling_params 필드가 없어
        #          직접 SamplingParams()를 생성해야 한다.
        #          통째로 직렬화하지 않고 스칼라로 저장했으므로 이 단계에서 객체를 재조립한다.
        self.sampling_params = SamplingParams(
            temperature=self.temperature,  # [한국어] 직렬화 시 스칼라로 저장된 온도 값으로 복원.
            top_p=self.top_p,              # [한국어] Top-p 값으로 복원.
            top_k=self.top_k,              # [한국어] Top-k 값으로 복원.
            min_p=self.min_p,              # [한국어] min_p 값으로 복원.
            max_tokens=self.max_tokens,    # [한국어] 최대 생성 토큰 수로 복원.
            ignore_eos=self.ignore_eos,    # [한국어] EOS 무시 여부로 복원.
        )
