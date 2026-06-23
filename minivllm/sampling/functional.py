"""
[한국어 설명] 샘플링 전략 순수 함수 구현 (functional.py)

=== 파일의 역할 ===
이 파일은 LLM 토큰 샘플링에 필요한 순수 함수(stateless functional)들을 모아 놓은
샘플링 파이프라인의 핵심 연산 라이브러리이다. "순수 함수"란 호출 사이에 상태를 보존하지
않으며, 동일한 입력에 대해 항상 동일한 출력을 낸다는 의미이다 (난수 제외).
logits Tensor를 입력으로 받아 필터링/변환된 logits나 샘플 토큰 인덱스를 반환한다.
Sampler(sampler.py)가 이 함수들을 파이프라인 순서로 조합해 실제 토큰을 생성한다.

=== 전체 아키텍처에서의 위치 ===
추론 흐름 내 위치:
  InferenceExecutor.execute_batch()
    → model.forward() → logits [batch_size, vocab_size]
    → Sampler.forward() (sampler.py)          # 파이프라인 조율자
        → (이 파일의 함수들을 순서대로 호출)
            apply_repetition_penalty / apply_frequency_penalty / apply_presence_penalty
            → apply_top_token_restriction
            → apply_temperature
            → apply_typical_filtering
            → apply_top_k
            → apply_top_p
            → apply_min_p
            → sample_from_logits             # 최종 토큰 샘플링

파이프라인 완료 순서:
  penalties(반복·빈도·존재) → avoid_top_k → temperature → typical_p
  → top_k → top_p → min_p → softmax → multinomial sampling

실행 컨텍스트:
  - Rank 0 메인 프로세스 (샘플링은 Rank 0에서만 수행)
  - CPU 또는 CUDA 디바이스에서 실행 (logits와 동일 디바이스)
  - @compiled 데코레이터를 통해 torch.compile 커널 퓨전 대상이 될 수 있음

=== 타 모듈과의 연결 ===
의존하는 모듈:
  - torch, torch.Tensor: 모든 연산의 기반 텐서 라이브러리
  - torch._dynamo: torch.compile 가용 여부 체크

이 파일에 의존하는 모듈:
  - minivllm/sampling/sampler.py: Sampler.forward()가 `import functional as F`로
    이 모듈의 함수들을 직접 호출
  - (간접) minivllm/engine/inference_executor.py: Sampler를 통해 최종적으로 호출

데이터 흐름:
  model.forward() 출력 logits [batch_size, vocab_size] (float, CUDA)
    → 각 필터 함수가 logits를 in-place하지 않고 .clone()해 변환
    → sample_from_logits()가 최종 token_id [batch_size] (long)를 반환
    → Scheduler.postprocess()가 이 token_id를 Sequence.token_ids에 추가

=== 주요 함수/구조체 요약 ===
apply_temperature(logits, temperature)
  - logits / temperature로 분포 날카로움(sharpness)을 조정
  - temperature=0에 가까울수록 greedy (가장 높은 확률에 집중)
  - temperature가 크면 균등 분포에 가까워짐

apply_top_k(logits, top_k)
  - 상위 K개 토큰 외 나머지를 -inf로 마스킹
  - 배치 내 시퀀스별 다른 k 값 지원 (벡터화된 구현)

apply_top_p(logits, top_p) [@compiled]
  - Nucleus sampling: 누적 확률 >= p 인 최소 토큰 집합만 유지
  - 내림차순 정렬 후 cumsum으로 threshold 초과 지점 마스킹

apply_min_p(logits, min_p)
  - min_p * max_prob 미만 토큰 제거 → 매우 낮은 확률 토큰 차단

apply_typical_filtering(logits, tau)
  - 정보량(-log p)이 엔트로피에 가까운 "전형적" 토큰만 유지
  - tau >= 1.0 이면 비활성

apply_repetition_penalty / apply_frequency_penalty / apply_presence_penalty
  - 반복 억제: 이전 토큰에 페널티 적용 (반복률/빈도/단순 존재)

sample_from_logits(logits, generator)
  - softmax → torch.multinomial로 최종 토큰 1개 무작위 추출
  - NaN/zero 확률 방어 처리 포함
"""

import torch
from torch import Tensor

# Constants
# [한국어] 수치 안정성을 위한 최솟값 상수 모음.
MIN_TEMPERATURE = 1e-8
# [한국어] MIN_TEMPERATURE: temperature=0 요청 시 0으로 나누기(ZeroDivisionError)를 막기 위한
# 하한값. apply_temperature()에서 clamp_min()에 사용.

MIN_PROB = 1e-10
# [한국어] MIN_PROB: log(0) = -inf 방지용 확률 하한값.
# 사용처: apply_typical_filtering의 log_probs 계산, sample_from_logits의 surprise 계산.

# Attempt to use torch.compile for kernel fusion on supported devices
# [한국어] torch.compile 가용성 탐지 블록 — 지원 디바이스에서 커널 퓨전을 통해 속도를 높인다.
try:
    import torch._dynamo  # [한국어] torch.compile의 내부 컴파일 엔진; 존재 여부로 버전 호환성 확인

    compile_ops = True  # [한국어] 기본값: compile 활성화

    # Disable compile on NPU to avoid backend errors
    # [한국어] NPU(화웨이 Ascend)나 CUDA가 없는 환경에서는 torch.compile 비활성화.
    # 이유: NPU 백엔드가 dynamo 트레이싱을 지원하지 않아 에러가 발생하고,
    # CUDA 없는 CPU-only 환경은 compile의 이득이 적다.
    if (
        hasattr(torch, "npu") and torch.npu.is_available()  # [한국어] NPU 환경 감지
    ) or not torch.cuda.is_available():                     # [한국어] CUDA 없음 감지
        compile_ops = False  # [한국어] NPU 또는 CPU 전용 환경: compile 비활성화
except ImportError:
    compile_ops = False  # [한국어] torch._dynamo 모듈 자체가 없는 구버전 torch: compile 불가


def compiled(fn):
    """
    [한국어]
    compiled - torch.compile 조건부 적용 데코레이터

    @param fn: 컴파일 대상 함수 (일반 파이썬 함수 또는 nn.Module.forward)
    @return: compile_ops=True이면 torch.compile로 감싼 함수, 아니면 원본 그대로 반환

    torch.compile은 PyTorch 2.0+에서 도입된 JIT 컴파일러로,
    반복 호출되는 함수의 연산 그래프를 추적(tracing)하고 CUDA 커널로 퓨전(fusion)해
    메모리 대역폭 사용을 줄이고 속도를 높인다.
    이 데코레이터는 환경에 따라 compile/no-compile을 투명하게 전환한다.

    실행 컨텍스트: 모듈 로드 시 1회 실행 (데코레이터 적용 단계)
    호출 체인: (데코레이터) → apply_top_p, apply_presence_penalty 등에 적용
    """
    if compile_ops:              # [한국어] CUDA 환경이고 torch._dynamo 사용 가능한 경우
        return torch.compile(fn) # [한국어] torch.compile로 감싸 TorchInductor 백엔드 JIT 컴파일 활성화
    return fn                    # [한국어] compile 불가 환경: 원본 함수 그대로 반환 (동작 동일)


def apply_temperature(logits: Tensor, temperature: Tensor) -> Tensor:
    """
    Apply temperature scaling to logits.

    Lower temperature (< 1.0) makes the distribution more peaked (greedy).
    Higher temperature (> 1.0) makes the distribution more uniform (random).

    Args:
        logits: [batch_size, vocab_size]
        temperature: [batch_size] or scalar

    Returns:
        scaled logits

    Raises:
        ValueError: If logits is not 2D or temperature values are invalid

    [한국어]
    apply_temperature - logits에 temperature 스케일링 적용

    @param logits: 모델 출력 logits, shape=[batch_size, vocab_size],
                   dtype=float32/bfloat16, 디바이스=CUDA 또는 CPU
    @param temperature: 온도 파라미터.
                        - float 스칼라: 배치 전체에 동일 적용
                        - Tensor [batch_size]: 시퀀스별 독립 온도 (배치 처리 핵심)
    @return: temperature로 나눈 logits, 입력과 동일 shape/dtype/디바이스.
             호출자(Sampler.forward)가 이를 다음 필터 함수(apply_typical_filtering)에 전달.

    Temperature scaling 원리:
      - logits / temperature 연산으로 분포의 "날카로움(sharpness)"을 조정한다.
      - temperature < 1.0: logits를 확대 → softmax 후 최고 확률 토큰에 집중 → greedy에 가까움
      - temperature = 1.0: 변환 없음 (단락처리로 즉시 반환)
      - temperature > 1.0: logits를 축소 → softmax 후 균등 분포에 가까워짐 → 다양성 증가
      - temperature → 0: argmax(greedy)와 동일; Sampler에서 아예 argmax로 처리함

    실행 컨텍스트: Rank 0 CPU/CUDA 동기 경로. torch.compile 대상이 아님 (동적 분기 존재).
    호출 체인: Sampler.forward() → [이 함수] → (caller가 반환값을 apply_typical_filtering에 전달)
    """
    if logits.dim() != 2:  # [한국어] 입력 형상 검증: [batch_size, vocab_size] 2D만 허용
        raise ValueError(
            f"logits must be 2D [batch_size, vocab_size], got {logits.shape}"
        )
    if isinstance(temperature, float):
        if temperature == 1.0:  # [한국어] temperature=1.0이면 변환 없음 → 원본 즉시 반환 (단락 최적화)
            return logits
        # [한국어] float 스칼라를 logits와 동일 디바이스·dtype의 0-dim Tensor로 변환
        # (이후 브로드캐스팅을 위해)
        temp = torch.tensor(temperature, device=logits.device, dtype=logits.dtype)
    else:
        # [한국어] Tensor 입력: logits와 같은 dtype으로 캐스팅 (정밀도 mismatch 방지)
        temp = temperature.to(logits.dtype)

    # Avoid division by zero
    # [한국어] temperature=0 또는 음수 방지를 위해 MIN_TEMPERATURE(1e-8)로 하한 클램핑.
    # clamp_min은 원소별 max(x, 1e-8)이므로 0으로 나누기를 방지한다.
    temp = temp.clamp_min(MIN_TEMPERATURE)

    if temp.dim() == 1:
        # [한국어] [batch_size] → [batch_size, 1] 로 unsqueeze하여
        # logits [batch_size, vocab_size]와 브로드캐스팅이 가능하게 만든다.
        # 이를 통해 배치 내 각 시퀀스에 서로 다른 temperature를 독립적으로 적용한다.
        temp = temp.unsqueeze(1)

    return logits / temp  # [한국어] 원소별 나눗셈: 각 시퀀스의 모든 vocab logit을 해당 temperature로 나눔


def apply_top_k(
    logits: Tensor, top_k: Tensor, filter_value: float = -float("inf")
) -> Tensor:
    """
    Apply Top-K filtering.

    Keeps only the k tokens with highest logits for each sequence.

    Args:
        logits: [batch_size, vocab_size]
        top_k: [batch_size] or scalar integer.
               If 0 or >= vocab_size, no filtering is applied for that sample.
        filter_value: Value to set for filtered tokens.

    Returns:
        Filtered logits

    [한국어]
    apply_top_k - 상위 K개 토큰만 남기는 Top-K 필터링

    @param logits: 모델 출력 logits, shape=[batch_size, vocab_size]
    @param top_k: 유지할 상위 토큰 수.
                  - int 스칼라: 배치 전체 동일 적용. 0 또는 vocab_size 이상이면 비활성.
                  - Tensor [batch_size]: 시퀀스별 다른 k 적용 (배치 처리 핵심)
    @param filter_value: 제거할 토큰에 채울 값. 기본값 -inf → softmax 후 확률 ≈ 0
    @return: 상위 K개 외 나머지가 filter_value로 마스킹된 logits. 원본 보존(clone 사용).

    Top-K 알고리즘:
      1. 배치 내 최대 k (max_k)를 구해 모든 시퀀스에 대해 torch.topk 1회 호출 (벡터화)
      2. k_range < top_k[i] 조건으로 시퀀스별 실제 k 위치 마스크 생성
      3. scatter_로 상위 k 위치 마스크를 원래 vocab 인덱스 위치로 복원
      4. active가 아닌 시퀀스(k=0 또는 k>=vocab)는 모든 토큰 유지

    배치 처리 최적화:
      - max_k 기준 단일 topk 호출로 GPU 커널 1회 → 시퀀스별 루프 없음
      - k_range [1, max_k] < top_k [batch, 1] 브로드캐스팅으로 마스크 생성

    실행 컨텍스트: Rank 0. torch.compile 대상 아님 (동적 분기/Python 제어흐름 존재).
    호출 체인: Sampler.forward() → [이 함수] → 반환값이 apply_top_p에 전달
    """
    if logits.dim() != 2:  # [한국어] 입력 형상 검증
        raise ValueError(
            f"logits must be 2D [batch_size, vocab_size], got {logits.shape}"
        )

    vocab_size = logits.size(-1)  # [한국어] vocab_size: 어휘 크기 (예: Qwen 151,936)

    # Handle scalar k
    # [한국어] int 스칼라 처리: top_k <= 0 이거나 vocab 전체 이상이면 필터링 불필요 → 즉시 반환
    if isinstance(top_k, int):
        if top_k <= 0 or top_k >= vocab_size:
            return logits  # [한국어] 비활성 조건: 원본 logits 그대로 반환
        # [한국어] 스칼라 k를 [batch_size] 텐서로 확장하여 이후 벡터화 로직을 공통으로 사용
        top_k = torch.full(
            (logits.size(0),), top_k, device=logits.device, dtype=torch.long
        )

    # Check if any k is active
    # [한국어] active_mask: top_k > 0 이고 vocab_size 미만인 시퀀스만 실제 필터링 대상
    active_mask = (top_k > 0) & (top_k < vocab_size)
    if not active_mask.any():
        return logits  # [한국어] 모든 시퀀스가 비활성이면 필터링 없이 반환

    logits = logits.clone()  # [한국어] 원본 텐서 보존: in-place 수정을 피해 독립적인 복사본 생성

    # Vectorized implementation
    # We use the maximum k across the batch to vectorize the topk call
    # [한국어] 배치 내 활성 시퀀스 중 최대 k를 구해 topk 1회 호출로 벡터화
    # 개별 시퀀스 루프 없이 GPU 병렬 처리를 최대화하기 위함
    max_k = top_k[active_mask].max().item()  # [한국어] 활성 시퀀스 중 가장 큰 k (Python int)

    # Get top-k indices for all sequences
    # [한국어] torch.topk: logits에서 내림차순 상위 max_k개의 (값, 인덱스) 반환
    # top_k_indices: [batch_size, max_k], dtype=long — 각 시퀀스의 상위 토큰 위치
    _, top_k_indices = torch.topk(logits, max_k, dim=-1)

    # Create a mask for valid k positions [batch, max_k]
    # [한국어] k_range: [1, max_k] 범위의 인덱스 텐서. unsqueeze(0) → [1, max_k]
    k_range = torch.arange(max_k, device=logits.device).unsqueeze(0)
    # keep_top_k_mask[i, j] is True if j < top_k[i]
    # [한국어] top_k.unsqueeze(1): [batch_size, 1]. 브로드캐스팅으로 [batch_size, max_k] 마스크 생성.
    # keep_top_k_mask[i, j] = (j < top_k[i]): 시퀀스 i의 j번째 순위 토큰이 k 이내인지
    keep_top_k_mask = k_range < top_k.unsqueeze(1)

    # Create the final mask for logits [batch, vocab]
    # [한국어] 최종 vocab 크기 마스크 초기화: False (모두 제거 대상)
    mask = torch.zeros_like(logits, dtype=torch.bool)

    # Scatter the keep mask to the original positions
    # [한국어] scatter_: top_k_indices 위치에 keep_top_k_mask 값을 기록.
    # 결과: mask[i, top_k_indices[i, j]] = keep_top_k_mask[i, j]
    # → 각 시퀀스에서 상위 k개의 원래 vocab 인덱스 위치만 True로 설정
    mask.scatter_(1, top_k_indices, keep_top_k_mask)

    # For sequences where top-k is disabled, keep all tokens
    # [한국어] top_k 비활성 시퀀스(active_mask=False)는 모든 토큰 유지 → 해당 행을 모두 True로
    mask[~active_mask] = True

    # Apply filter
    # [한국어] mask=False인 위치(상위 k 밖의 토큰)를 -inf로 채움
    # → softmax 후 해당 토큰의 확률이 ≈ 0이 되어 샘플링에서 제외됨
    logits.masked_fill_(~mask, filter_value)

    return logits


@compiled  # [한국어] torch.compile 적용: 이 함수는 정적 형상·dtype이므로 커널 퓨전 효과가 큼
def apply_top_p(
    logits: Tensor, top_p: Tensor, filter_value: float = -float("inf")
) -> Tensor:
    """
    Apply Top-P (Nucleus) filtering.

    Keeps the smallest set of tokens whose cumulative probability >= p.
    This is known as "nucleus sampling" and tends to produce more coherent text.

    Args:
        logits: [batch_size, vocab_size]
        top_p: [batch_size] or scalar float in range [0, 1]

    Returns:
        Filtered logits

    [한국어]
    apply_top_p - Nucleus Sampling (Top-P) 필터링

    @param logits: 모델 출력 logits, shape=[batch_size, vocab_size]
    @param top_p: 누적 확률 임계값.
                  - float 스칼라 (0, 1]: 배치 전체 동일 적용. 1.0이면 비활성.
                  - Tensor [batch_size]: 시퀀스별 독립 p 적용
    @param filter_value: 제거 토큰에 채울 값. 기본값 -inf
    @return: 누적 확률 상위 p 이내 토큰만 남긴 logits. clone()으로 원본 보존.

    Nucleus Sampling 알고리즘 (Holtzman et al., 2020):
      1. softmax(logits) → 확률 분포 probs
      2. 내림차순 정렬: sorted_probs, sorted_indices
      3. cumsum(sorted_probs) → 누적 확률
      4. cumsum > top_p 인 위치 마스킹 대상으로 표시
      5. 핵심 트릭 — 오른쪽으로 1칸 시프트(shift right):
           sorted_indices_to_remove[..., 1:] = sorted_indices_to_remove[..., :-1]
           sorted_indices_to_remove[..., 0] = 0
         이유: cumsum이 p를 막 넘은 그 토큰 자체는 "마지막으로 누적합을 p 이상으로 만든 토큰"이므로
         유지해야 한다. 시프트하면 "p를 초과한 직후 토큰부터" 제거하게 된다.
         → "누적합이 p 이하인 가장 작은 토큰 집합"을 정확히 유지
      6. scatter로 정렬 인덱스를 원래 vocab 인덱스 공간으로 역매핑
      7. masked_fill_로 제거 토큰을 -inf로 채움

    @compiled 이유: softmax, sort, cumsum, scatter 등 GPU 친화적 연산의 연속이라
    torch.compile이 커널 퓨전으로 메모리 왕복을 줄여 속도 향상이 뚜렷하다.

    실행 컨텍스트: Rank 0. torch.compile 대상 (@compiled).
    호출 체인: Sampler.forward() → apply_top_k() → [이 함수] → apply_min_p()
    """
    if logits.dim() != 2:  # [한국어] 입력 형상 검증
        raise ValueError(
            f"logits must be 2D [batch_size, vocab_size], got {logits.shape}"
        )

    # Handle scalar p
    # [한국어] float 스칼라 처리: p >= 1.0 또는 p <= 0.0이면 필터링 불필요
    if isinstance(top_p, float):
        if top_p >= 1.0 or top_p <= 0.0:
            return logits  # [한국어] top_p=1.0(비활성) 또는 유효하지 않은 값: 원본 반환
        # [한국어] 스칼라를 [batch_size] Tensor로 확장. logits와 동일 디바이스/dtype.
        top_p = torch.full(
            (logits.size(0),), top_p, device=logits.device, dtype=logits.dtype
        )

    # Check if any p is active (< 1.0)
    if not (top_p < 1.0).any():  # [한국어] 모든 시퀀스의 top_p >= 1.0이면 필터링 불필요
        return logits

    logits = logits.clone()  # [한국어] 원본 보존을 위한 복사

    # Sort probabilities (descending)
    # [한국어] logits를 softmax로 확률 분포로 변환. 이 시점의 logits는 temperature/top_k 이후 상태.
    probs = torch.softmax(logits, dim=-1)  # [batch_size, vocab_size], dtype=float32
    # [한국어] 내림차순 정렬: sorted_probs[i, 0]이 시퀀스 i에서 가장 높은 확률 토큰
    # sorted_indices[i, j]는 j번째 순위 토큰의 원래 vocab 인덱스
    sorted_probs, sorted_indices = torch.sort(probs, descending=True, dim=-1)
    # [한국어] 누적합: cumulative_probs[i, j] = 시퀀스 i의 상위 j+1개 토큰의 누적 확률
    cumulative_probs = torch.cumsum(sorted_probs, dim=-1)

    # Remove tokens with cumulative probability above the threshold
    # [한국어] 누적 확률이 top_p를 초과한 위치를 제거 대상으로 표시
    # top_p.unsqueeze(1): [batch_size, 1] 브로드캐스팅 → [batch_size, vocab_size]와 비교
    sorted_indices_to_remove = cumulative_probs > top_p.unsqueeze(1)

    # Shift to right to keep first token above threshold
    # [한국어] 오른쪽 시프트 트릭: cumsum이 p를 막 넘은 토큰(첫 번째 초과 토큰)을 유지하기 위해
    # "제거 마스크"를 1칸 오른쪽으로 밀어 직전 위치들을 제거 대상에서 제외한다.
    # before: [False, False, True,  True, ...]  (3번째 토큰에서 cumsum이 p 초과)
    # after:  [False, False, False, True, ...]  (3번째 토큰은 유지, 4번째부터 제거)
    sorted_indices_to_remove[..., 1:] = sorted_indices_to_remove[..., :-1].clone()
    sorted_indices_to_remove[..., 0] = 0  # [한국어] 첫 번째(가장 높은 확률) 토큰은 항상 유지

    # Scatter back to original indexing
    # [한국어] sorted_indices_to_remove는 정렬된 공간의 마스크.
    # scatter를 통해 원래 vocab 인덱스 공간으로 역매핑:
    # indices_to_remove[i, sorted_indices[i, j]] = sorted_indices_to_remove[i, j]
    indices_to_remove = sorted_indices_to_remove.scatter(
        1, sorted_indices, sorted_indices_to_remove
    )
    # [한국어] 제거 대상 토큰의 logit을 -inf로 설정 → softmax 후 확률 ≈ 0
    logits.masked_fill_(indices_to_remove, filter_value)

    return logits


def apply_min_p(
    logits: Tensor, min_p: Tensor, filter_value: float = -float("inf")
) -> Tensor:
    """
    Apply Min-P filtering.

    Filters out tokens with probability < min_p * max_prob.
    This removes very unlikely tokens while keeping relative probabilities.

    Args:
        logits: [batch_size, vocab_size]
        min_p: [batch_size] or scalar float in range [0, 1]

    Returns:
        Filtered logits

    [한국어]
    apply_min_p - Min-P 필터링 (최소 상대 확률 임계값 적용)

    @param logits: 모델 출력 logits (top_k/top_p 필터링 이후), shape=[batch_size, vocab_size]
    @param min_p: 최소 상대 확률 임계값.
                  - float 스칼라 [0, 1]: 0.0이면 비활성
                  - Tensor [batch_size]: 시퀀스별 독립 min_p
    @param filter_value: 제거 토큰에 채울 값. 기본값 -inf
    @return: max_prob * min_p 미만인 토큰이 -inf로 마스킹된 logits

    Min-P 알고리즘:
      1. softmax(logits) → 확률 분포 probs [batch_size, vocab_size]
      2. max_prob = max(probs, dim=-1) [batch_size, 1]: 각 시퀀스의 최대 확률
      3. scaled_min_p = min_p * max_prob: 동적 임계값 (시퀀스별로 다름)
      4. probs < scaled_min_p인 토큰 → -inf로 마스킹

    Min-P의 장점 (Top-P 대비):
      - 최대 확률 토큰 대비 상대적으로 설정되므로 분포가 집중적일 때는 더 엄격하게,
        분포가 넓을 때는 더 느슨하게 필터링한다.
      - min_p=0.05이면 "최고 확률의 5% 미만인 토큰은 제거"를 의미.

    실행 컨텍스트: Rank 0. top_p 이후 마지막 필터링 단계.
    호출 체인: Sampler.forward() → apply_top_p() → [이 함수] → sample_from_logits()
    """
    if logits.dim() != 2:  # [한국어] 입력 형상 검증
        raise ValueError(
            f"logits must be 2D [batch_size, vocab_size], got {logits.shape}"
        )

    # Handle scalar min_p
    # [한국어] float 스칼라 처리: min_p <= 0.0이면 비활성
    if isinstance(min_p, float):
        if min_p <= 0.0:
            return logits  # [한국어] min_p=0 (비활성): 원본 반환
        # [한국어] 스칼라를 [batch_size] Tensor로 확장
        min_p = torch.full(
            (logits.size(0),), min_p, device=logits.device, dtype=logits.dtype
        )

    if not (min_p > 0.0).any():  # [한국어] 모든 시퀀스 min_p=0이면 필터링 불필요
        return logits

    logits = logits.clone()  # [한국어] 원본 보존
    # [한국어] softmax로 확률 분포 계산. 이 시점 logits는 top_k/top_p 이후 필터링된 상태.
    probs = torch.softmax(logits, dim=-1)  # [batch_size, vocab_size]
    # [한국어] 각 시퀀스의 최대 확률 토큰의 확률 값. keepdim=True → [batch_size, 1] (브로드캐스팅 용)
    top_prob, _ = torch.max(probs, dim=-1, keepdim=True)
    # [한국어] scaled_min_p[i] = min_p[i] * top_prob[i]: 시퀀스별 동적 임계값
    # min_p.unsqueeze(1): [batch_size, 1]. top_prob: [batch_size, 1]. 원소별 곱.
    scaled_min_p = min_p.unsqueeze(1) * top_prob
    # [한국어] 각 토큰의 확률이 동적 임계값 미만인지 판정 → True이면 제거 대상
    tokens_to_remove = probs < scaled_min_p
    # [한국어] 제거 대상 토큰의 logit을 -inf로 채움 → 이후 softmax에서 확률 ≈ 0
    logits.masked_fill_(tokens_to_remove, filter_value)

    return logits


def apply_typical_filtering(
    logits: Tensor, tau: float = 1.0, filter_value: float = -float("inf")
) -> Tensor:
    """
    Apply Typical Sampling filtering.

    Typical sampling selects tokens based on how close their information content
    (negative log probability) is to the expected information content (entropy).
    This produces more coherent and diverse text compared to pure top-p sampling.

    Args:
        logits: [batch_size, vocab_size]
        tau: float, typical threshold (default 1.0).
             When tau >= 1.0, typical sampling is effectively disabled (returns original logits).

    [한국어]
    apply_typical_filtering - Typical Sampling 필터링 (엔트로피 기반 전형적 토큰 선택)

    @param logits: 모델 출력 logits (temperature 적용 이후), shape=[batch_size, vocab_size]
    @param tau: 전형적 샘플링 임계값. 0 < tau < 1.0이 활성 범위.
                - tau=1.0 (기본): 비활성 → 원본 반환
                - tau=0.5: "엔트로피의 50% 이내 정보량" 토큰만 유지
    @param filter_value: 제거 토큰에 채울 값. 기본값 -inf
    @return: "전형적 토큰"만 남긴 logits. 모든 시퀀스에서 최소 1개 토큰은 보장.

    Typical Sampling 원리 (Meister et al., 2023):
      - 직관: 언어 모델이 예측할 때 "너무 당연한 토큰(너무 높은 확률)"과
        "너무 엉뚱한 토큰(너무 낮은 확률)"을 모두 배제하고,
        정보량이 평균(엔트로피)에 가까운 "전형적인" 토큰만 선택.
      - 수식:
          H = -Σ p(x) * log p(x)              # 분포의 엔트로피
          condition: | -log p(x) - H | ≤ tau * H
          ≡ | log p(x) + H | ≤ tau * H
      - tau * H가 허용 편차 범위. tau가 작을수록 엔트로피에 가까운 토큰만 통과.

    최소 1개 토큰 보장:
      - 극단적인 tau 값에서 모든 토큰이 제거될 수 있으므로,
        | shifted_info | 가 가장 작은 토큰(가장 "전형적인" 토큰)을 강제로 유지.

    실행 컨텍스트: Rank 0. temperature 이후, top_k 이전.
    호출 체인: Sampler.forward() → apply_temperature() → [이 함수] → apply_top_k()
    """
    if tau >= 1.0:  # [한국어] tau=1.0 이상이면 전형적 샘플링 비활성 → 원본 반환 (단락 최적화)
        return logits

    logits = logits.clone()  # [한국어] 원본 보존
    # [한국어] 확률 분포 계산. temperature 적용 이후 logits 기준.
    probs = torch.softmax(logits, dim=-1)  # [batch_size, vocab_size]

    # Compute entropy: H = -sum(p * log(p))
    # [한국어] log(probs + 1e-10): 수치 안정성을 위해 MIN_PROB(1e-10)를 더해 log(0) 방지
    log_probs = torch.log(probs + 1e-10)  # [batch_size, vocab_size]
    # [한국어] 엔트로피 H = -Σ p * log(p). keepdim=True → [batch_size, 1] (브로드캐스팅 용)
    entropy = -torch.sum(probs * log_probs, dim=-1, keepdim=True)  # [batch_size, 1]

    # Compute KL divergence term (shifted information)
    # condition: | -log(p) - H | < tau * H
    # equivalent to: | log(p) + H | < tau * H
    # [한국어] shifted_info[i, j] = log_probs[i, j] + entropy[i]
    # = "j번째 토큰의 정보량(음수)" + 엔트로피
    # 이 값이 0에 가까울수록 해당 토큰의 정보량이 엔트로피와 일치 = "전형적"
    shifted_info = log_probs + entropy  # [batch_size, vocab_size]

    # Filter
    # [한국어] entropy_threshold: 허용 편차 범위 = tau * H. tau < 1이면 엔트로피보다 작음.
    entropy_threshold = tau * entropy  # [batch_size, 1]
    # [한국어] |shifted_info| <= threshold인 토큰만 유지 (전형적 토큰 마스크)
    mask = shifted_info.abs() <= entropy_threshold  # [batch_size, vocab_size], bool

    # Ensure at least one token is selected per batch item
    # [한국어] 배치 내 어떤 시퀀스도 모든 토큰이 제거되어서는 안 됨
    any_selected = mask.any(dim=-1)  # [batch_size], bool
    if not any_selected.all():  # [한국어] 1개도 선택 안 된 시퀀스가 있는 경우
        # Find indices where nothing is selected
        # [한국어] 선택된 토큰이 없는 시퀀스의 배치 인덱스
        no_selection_indices = torch.where(~any_selected)[0]

        # For these indices, select the token with min |shifted_info|
        # [한국어] 해당 시퀀스에서 |shifted_info|가 가장 작은 토큰 → 가장 "전형적인" 토큰
        diff = shifted_info[no_selection_indices].abs()  # [n_empty, vocab_size]
        min_indices = torch.argmin(diff, dim=-1)  # [n_empty]: 각 시퀀스의 최선 토큰 인덱스

        # Update mask
        # [한국어] 해당 시퀀스의 마스크에서 가장 전형적인 토큰 1개를 True로 설정
        mask[no_selection_indices, min_indices] = True

    # [한국어] mask=False인 위치(비전형적 토큰)를 -inf로 채움
    logits.masked_fill_(~mask, filter_value)

    return logits


def apply_top_token_restriction(
    logits: Tensor,
    avoid_top_k: int,
    filter_value: float = -float("inf"),
) -> Tensor:
    """
    Apply Top Token Restriction (avoid top k).

    [한국어]
    apply_top_token_restriction - 상위 K개 토큰 제거 (Avoid Top-K)

    @param logits: 모델 출력 logits, shape=[batch_size, vocab_size]
    @param avoid_top_k: 제거할 상위 토큰 수. 0 이하이면 비활성.
    @param filter_value: 제거 토큰에 채울 값. 기본값 -inf
    @return: 상위 avoid_top_k개 토큰이 -inf로 마스킹된 logits.

    Top-K 필터링(apply_top_k)과 반대 방향:
      - apply_top_k: 상위 K개만 유지 (나머지 제거)
      - apply_top_token_restriction: 상위 K개를 제거 (나머지 유지)

    사용 시나리오:
      - 워터마킹(watermarking): 특정 상위 토큰을 의도적으로 배제해 생성 텍스트에 패턴 삽입
      - 탐색 다양성 강제: 가장 뻔한 토큰을 제거해 창의적 생성 유도
      - avoid_top_k=0(기본): 비활성 → Sampler.forward()에서 SamplingConfig.avoid_top_k=0이 기본값

    실행 컨텍스트: Rank 0. penalties 이후, temperature 이전.
    호출 체인: Sampler.forward() → [이 함수] → apply_temperature()
    """
    if avoid_top_k <= 0:  # [한국어] 0 이하이면 비활성 → 원본 반환
        return logits

    logits = logits.clone()  # [한국어] 원본 보존
    # [한국어] torch.topk로 상위 avoid_top_k개 토큰의 인덱스 취득.
    # min() 처리: avoid_top_k > vocab_size인 경우 전체 vocab으로 제한.
    _, top_k_indices = torch.topk(logits, min(avoid_top_k, logits.size(-1)), dim=-1)
    # [한국어] scatter_: top_k_indices 위치에 filter_value(-inf)를 기록
    # → 상위 K개 토큰을 모두 제거 (softmax 후 확률 ≈ 0)
    logits.scatter_(-1, top_k_indices, filter_value)
    return logits


def _prepare_penalty_inputs(
    logits: Tensor, tokens: Tensor
) -> tuple[Tensor, Tensor, int, int]:
    """Clone logits and normalize token tensor for penalty application.

    [한국어]
    _prepare_penalty_inputs - 페널티 적용을 위한 입력 텐서 정규화 (내부 헬퍼)

    @param logits: 원본 logits [batch_size, vocab_size]
    @param tokens: 이전 토큰 시퀀스. 1D [seq_len] 또는 2D [batch_size, seq_len].
                   dtype은 long이 아닐 수 있음.
    @return: (cloned_logits, normalized_tokens, batch_size, vocab_size) 튜플
             - cloned_logits: 원본 보존용 복사본
             - normalized_tokens: 2D [batch_size, seq_len], dtype=long, 디바이스 동기화됨
             - batch_size, vocab_size: 이후 계산에 필요한 차원 값

    세 가지 정규화 작업:
      1. 디바이스 동기화: tokens가 CPU에 있고 logits가 GPU에 있는 경우 to(logits.device) 이동
         (Sequence의 token_ids는 CPU에 저장될 수 있음)
      2. 차원 정규화: 1D tokens → 2D. batch_size=1이면 [1, seq_len], 그 이상이면 [batch, seq_len]으로 expand
      3. dtype 강제: tokens는 반드시 long (int64)이어야 gather/scatter 인덱스로 사용 가능

    실행 컨텍스트: Rank 0. apply_repetition_penalty/apply_frequency_penalty/apply_presence_penalty에서 호출.
    호출 체인: apply_*_penalty() → [이 함수] → (반환값으로 마스크/연산 수행)
    """
    logits = logits.clone()  # [한국어] 원본 logits 보존: 이후 in-place 연산을 위한 독립 복사본
    batch_size, vocab_size = logits.shape  # [한국어] [batch_size, vocab_size] 분해

    if tokens.device != logits.device:  # [한국어] 디바이스 불일치 시 logits 디바이스로 이동
        tokens = tokens.to(logits.device)

    # [한국어] 1D [seq_len] 토큰을 2D [batch_size, seq_len]으로 정규화
    if tokens.dim() == 1 and batch_size > 1:
        # [한국어] 단일 시퀀스를 배치 전체에 복제 (expand는 메모리 복사 없음)
        tokens = tokens.unsqueeze(0).expand(batch_size, -1)
    elif tokens.dim() == 1:
        # [한국어] batch_size=1인 경우: [seq_len] → [1, seq_len]
        tokens = tokens.unsqueeze(0)

    if tokens.dtype != torch.long:  # [한국어] 정수 인덱스 타입 강제 (scatter/gather 요구사항)
        tokens = tokens.long()

    return logits, tokens, batch_size, vocab_size


def _build_presence_mask(
    batch_size: int, vocab_size: int, tokens: Tensor, device: torch.device
) -> Tensor:
    """Build boolean mask of shape (batch, vocab) where tokens appear.

    [한국어]
    _build_presence_mask - 시퀀스에 등장한 토큰 위치의 불리언 마스크 생성 (내부 헬퍼)

    @param batch_size: 배치 크기
    @param vocab_size: 어휘 크기 (예: 151,936)
    @param tokens: 이전 토큰 인덱스 [batch_size, seq_len], dtype=long
    @param device: 결과 텐서를 생성할 디바이스 (logits.device)
    @return: mask [batch_size, vocab_size], dtype=bool.
             mask[i, t]=True이면 시퀀스 i에서 토큰 t가 1회 이상 등장.

    두 경로:
      - 모든 토큰이 유효(0 <= t < vocab_size)하면 scatter_(1, tokens, True)로 한 번에 처리
      - 유효하지 않은 인덱스(패딩 등)가 있으면 valid 마스크로 필터링 후 개별 설정
        (out-of-range 인덱스가 scatter에 들어가면 UB/CUDA 에러 발생)

    실행 컨텍스트: apply_repetition_penalty / apply_presence_penalty에서 호출.
    호출 체인: apply_*_penalty() → _prepare_penalty_inputs() → [이 함수]
    """
    # [한국어] False로 초기화된 [batch_size, vocab_size] 마스크
    mask = torch.zeros((batch_size, vocab_size), dtype=torch.bool, device=device)
    # [한국어] 유효 인덱스 필터: 0 <= token < vocab_size 조건
    valid = (tokens >= 0) & (tokens < vocab_size)
    if valid.all():
        # [한국어] 모든 토큰이 유효: scatter로 한 번에 마스크 설정
        # mask[i, tokens[i, j]] = True (중복 설정은 무해)
        mask.scatter_(1, tokens, True)
    else:
        # [한국어] 패딩(-1 등) 토큰이 있는 경우: 유효한 (배치, 토큰) 쌍만 선택적으로 설정
        # batch_idx: tokens와 같은 shape의 배치 인덱스 텐서 (브로드캐스팅)
        batch_idx = (
            torch.arange(batch_size, device=device).unsqueeze(1).expand_as(tokens)
        )
        # [한국어] valid 마스크로 유효 토큰만 인덱싱해 mask에 True 설정
        mask[batch_idx[valid], tokens[valid]] = True
    return mask


def apply_repetition_penalty(
    logits: Tensor, prev_tokens: Tensor, penalty: float
) -> Tensor:
    """Apply repetition penalty.

    [한국어]
    apply_repetition_penalty - 반복 페널티 적용 (이미 생성된 토큰에 로짓 패널티)

    @param logits: 모델 출력 logits [batch_size, vocab_size]
    @param prev_tokens: 이전에 생성된 토큰 시퀀스 [seq_len] 또는 [batch_size, seq_len]
    @param penalty: 반복 페널티 계수. 1.0이면 비활성. >1.0이면 이전 토큰 억제.
                    SamplingConfig.repetition_penalty 에서 전달됨.
    @return: 이전 토큰에 페널티가 적용된 logits.

    반복 페널티 공식 (CTRL 논문 방식):
      - logit > 0 (양수)이면: logit / penalty   → 확률 감소 (페널티)
      - logit < 0 (음수)이면: logit * penalty   → 절댓값 증가 (더 낮은 확률)
      - 이 비대칭 처리는 부호에 따라 확률을 단조적으로 감소시키는 올바른 방법.

    비활성 조건:
      - penalty == 1.0: logit / 1.0 = 동일 → 단락 반환
      - prev_tokens is None: 이전 토큰 없음 → 단락 반환

    실행 컨텍스트: Rank 0. 샘플링 파이프라인의 첫 번째 단계 (penalties 블록).
    호출 체인: Sampler.forward() → [이 함수] → apply_frequency_penalty/apply_presence_penalty
    """
    if penalty == 1.0 or prev_tokens is None:  # [한국어] 비활성 조건: 즉시 반환
        return logits

    # [한국어] 입력 정규화: logits 클론 + tokens 디바이스/dtype/dim 정규화
    logits, prev_tokens, batch_size, vocab_size = _prepare_penalty_inputs(
        logits, prev_tokens
    )
    # [한국어] 이전 토큰이 등장한 vocab 위치의 마스크 [batch_size, vocab_size]
    mask = _build_presence_mask(batch_size, vocab_size, prev_tokens, logits.device)

    # [한국어] 페널티 대상 logit 값만 추출 (마스크된 원소, 1D)
    masked_logits = logits[mask]
    if masked_logits.numel() > 0:  # [한국어] 페널티 대상이 있는 경우에만 처리
        # [한국어] torch.where: 조건에 따라 두 값 중 하나를 원소별 선택
        # - masked_logits > 0이면: / penalty (양수 logit 축소)
        # - 그 외(음수)이면: * penalty (음수 logit 확대 → 더 낮은 확률)
        logits[mask] = torch.where(
            masked_logits > 0,
            masked_logits / penalty,  # [한국어] 양수: 나눔으로 확률 감소
            masked_logits * penalty,  # [한국어] 음수: 곱으로 절댓값 키워 확률 감소
        )
    return logits


def apply_frequency_penalty(logits: Tensor, sequence: Tensor, alpha: float) -> Tensor:
    """Apply frequency penalty.

    [한국어]
    apply_frequency_penalty - 빈도 페널티 적용 (등장 횟수에 비례한 패널티)

    @param logits: 모델 출력 logits [batch_size, vocab_size]
    @param sequence: 이전 생성 토큰 시퀀스 [seq_len] 또는 [batch_size, seq_len]
    @param alpha: 빈도 페널티 계수. 0.0이면 비활성.
                  SamplingConfig.frequency_penalty에서 전달됨.
    @return: 토큰 등장 횟수에 비례한 페널티가 적용된 logits.

    빈도 페널티 공식 (OpenAI GPT 방식):
      logit -= count(token) * alpha
      → 토큰이 여러 번 등장할수록 로짓이 더 크게 감소 → 반복 억제
      → repetition_penalty(이진 유무)와 달리 빈도에 선형 비례

    count 구현 상세:
      - scatter_add_: sequence에 등장한 토큰 위치에 1씩 누산
        → counts[i, t] = 시퀀스 i에서 토큰 t가 등장한 횟수
      - valid 필터: 유효하지 않은 인덱스(패딩) 제외 후 index_put_으로 개별 누산

    비활성 조건:
      - alpha == 0.0: 즉시 반환
      - sequence is None: 이전 토큰 없음 → 즉시 반환

    실행 컨텍스트: Rank 0. repetition_penalty 이후 처리.
    호출 체인: Sampler.forward() → apply_repetition_penalty() → [이 함수] → apply_presence_penalty()
    """
    if alpha == 0.0 or sequence is None:  # [한국어] 비활성 조건: 즉시 반환
        return logits

    # [한국어] 입력 정규화
    logits, sequence, batch_size, vocab_size = _prepare_penalty_inputs(logits, sequence)

    # [한국어] 토큰 등장 횟수 카운터 초기화: [batch_size, vocab_size], dtype=float (logits와 동일)
    counts = torch.zeros(
        (batch_size, vocab_size), dtype=logits.dtype, device=logits.device
    )
    # [한국어] 유효 인덱스 필터
    valid = (sequence >= 0) & (sequence < vocab_size)

    if valid.all():
        # [한국어] 모든 토큰 유효: scatter_add_로 등장 횟수 누산
        # ones_like(sequence): 각 위치마다 1을 누산 → counts[i, sequence[i,j]] += 1
        counts.scatter_add_(1, sequence, torch.ones_like(sequence, dtype=logits.dtype))
    else:
        # [한국어] 유효하지 않은 패딩 토큰이 있는 경우: 유효 원소만 index_put_으로 누산
        batch_idx = (
            torch.arange(batch_size, device=logits.device)
            .unsqueeze(1)
            .expand_as(sequence)
        )
        # [한국어] index_put_(indices, values, accumulate=True): 중복 인덱스에 누산
        counts.index_put_(
            (batch_idx[valid], sequence[valid]),
            torch.ones_like(sequence[valid], dtype=logits.dtype),
            accumulate=True,
        )

    # [한국어] counts > 0인 위치(1회 이상 등장 토큰)에 빈도 기반 페널티 적용
    mask = counts > 0
    if mask.any():
        # [한국어] logit -= count * alpha: 등장 횟수에 선형 비례하는 페널티 차감
        logits[mask] -= counts[mask] * alpha
    return logits


@compiled  # [한국어] torch.compile 적용: 정적 연산 위주라 커널 퓨전 효과 있음
def apply_presence_penalty(logits: Tensor, sequence: Tensor, penalty: float) -> Tensor:
    """Apply presence penalty.

    [한국어]
    apply_presence_penalty - 존재 페널티 적용 (등장 여부에 따른 이진 패널티)

    @param logits: 모델 출력 logits [batch_size, vocab_size]
    @param sequence: 이전 생성 토큰 시퀀스 [seq_len] 또는 [batch_size, seq_len]
    @param penalty: 존재 페널티 계수. 0.0이면 비활성.
                    SamplingConfig.presence_penalty에서 전달됨.
    @return: 이전에 등장한 모든 토큰의 logit에서 penalty를 차감한 텐서.

    존재 페널티 공식 (OpenAI GPT 방식):
      logit -= penalty  (단, 토큰이 시퀀스에 1회 이상 등장한 경우)
      → 등장 횟수와 무관하게 동일한 페널티 (이진 유무 기반)
      → frequency_penalty(횟수 비례)와 달리 단순 억제

    repetition_penalty vs frequency_penalty vs presence_penalty 비교:
      - repetition_penalty: logit에 곱셈/나눗셈 (비선형, 원래 확률 비율 보존)
      - frequency_penalty: logit에서 count*alpha 차감 (횟수 선형 비례)
      - presence_penalty: logit에서 고정 penalty 차감 (이진, 단순)

    비활성 조건:
      - penalty == 0.0: 즉시 반환
      - sequence is None: 즉시 반환

    실행 컨텍스트: Rank 0. frequency_penalty 이후 마지막 페널티 단계.
    호출 체인: Sampler.forward() → apply_frequency_penalty() → [이 함수] → apply_top_token_restriction()
    """
    if penalty == 0.0 or sequence is None:  # [한국어] 비활성 조건: 즉시 반환
        return logits

    # [한국어] 입력 정규화: 디바이스/dtype/dim 정규화 + logits 클론
    logits, sequence, batch_size, vocab_size = _prepare_penalty_inputs(logits, sequence)
    # [한국어] 이전 시퀀스에서 등장한 토큰의 이진 마스크 [batch_size, vocab_size]
    mask = _build_presence_mask(batch_size, vocab_size, sequence, logits.device)

    if mask.any():
        # [한국어] 등장한 모든 토큰의 logit에서 penalty를 일괄 차감
        # 브로드캐스팅 없이 마스크로 선택된 원소에만 스칼라 연산
        logits[mask] -= penalty
    return logits


def sample_from_logits(
    logits: Tensor, generator: torch.Generator | None = None
) -> Tensor:
    """
    Sample one token from logits using multinomial sampling.

    [한국어]
    sample_from_logits - logits에서 multinomial 샘플링으로 최종 토큰 1개 추출

    @param logits: 필터링 완료된 logits [batch_size, vocab_size].
                   이 시점에서 불필요한 토큰은 이미 -inf로 마스킹된 상태.
    @param generator: 재현 가능한 샘플링을 위한 난수 생성기.
                      None이면 전역 PyTorch 난수 상태 사용.
                      Sampler.forward()의 generator 인자로 전달됨.
    @return: 샘플링된 토큰 인덱스 [batch_size], dtype=long.
             각 원소는 어휘 내 토큰 인덱스 (0 ~ vocab_size-1).
             Sampler.forward()가 이 결과를 Scheduler.postprocess()에 반환.

    샘플링 파이프라인 최종 단계:
      1. softmax(logits) → probs [batch_size, vocab_size]: 확률 분포로 변환
         (top_k/top_p/min_p로 -inf인 토큰은 softmax 후 ≈ 0)
      2. NaN 처리: logits가 전부 -inf였다면 probs에 NaN 발생 → 0으로 대체
      3. 확률 합 0 방어: 모든 토큰이 제거된 경우 균등 분포로 폴백
      4. 재정규화: probs / sum(probs) (NaN 처리 후 합이 1이 아닐 수 있음)
      5. torch.multinomial(probs, 1): 확률에 비례해 토큰 1개 무작위 선택
         - replacement=True: 단일 샘플이므로 with/without replacement 무관하나 API 요구사항
         - squeeze(1): [batch_size, 1] → [batch_size]

    방어 처리 상세:
      - torch.isnan(probs).any(): 전체 배치에 NaN 있으면 nan_to_num으로 0 대체
      - zero_sum_mask: 확률 합이 0인 시퀀스 감지 → 균등 분포(1/vocab_size) 폴백
        이 상황은 top_k/top_p/min_p가 모든 토큰을 제거한 극단적 경우에 발생.

    실행 컨텍스트: Rank 0. 샘플링 파이프라인의 마지막 단계.
    호출 체인: Sampler.forward() → apply_min_p() → [이 함수] → (token_ids 반환)
    """
    # [한국어] softmax로 logits → 확률 분포. top_k/top_p로 -inf인 위치는 ≈ 0이 됨.
    probs = torch.softmax(logits, dim=-1)  # [batch_size, vocab_size], float

    # Handle NaNs (e.g., if logits were all -inf)
    # [한국어] 모든 logit이 -inf인 시퀀스: softmax([-inf,...,-inf]) = NaN.
    # 이를 0으로 대체하여 이후 zero_sum 처리로 폴백하게 한다.
    if torch.isnan(probs).any():
        probs = torch.nan_to_num(probs, nan=0.0)  # [한국어] NaN → 0.0으로 대체

    # [한국어] 각 시퀀스의 확률 합. keepdim=True → [batch_size, 1] (브로드캐스팅 용)
    sum_probs = probs.sum(dim=-1, keepdim=True)

    # Check for zero sum (all filtered or all NaN originally)
    # [한국어] 확률 합이 0인 시퀀스 감지. squeeze(-1) → [batch_size] bool 마스크
    zero_sum_mask = (sum_probs == 0.0).squeeze(-1)
    if zero_sum_mask.any():  # [한국어] 확률 합이 0인 시퀀스가 존재하는 경우
        # Fallback to uniform distribution for these cases
        # [한국어] 해당 시퀀스를 균등 분포(1/vocab_size)로 설정 → 무작위 토큰 선택 폴백
        probs[zero_sum_mask] = 1.0 / probs.size(-1)  # [한국어] 균등 확률 할당
        sum_probs[zero_sum_mask] = 1.0               # [한국어] 합을 1.0으로 설정

    # [한국어] 재정규화: NaN→0 대체나 균등 폴백으로 합이 달라질 수 있어 명시적으로 정규화
    probs = probs / sum_probs

    num_samples = 1  # [한국어] 시퀀스당 1개의 다음 토큰을 샘플링
    # [한국어] torch.multinomial: 확률에 비례해 num_samples개 인덱스를 무작위 선택.
    # replacement=True: 복원 추출 (단일 샘플이므로 효과 없지만 API 일관성).
    # generator: 재현성 제어용 난수 생성기 (None이면 전역 상태 사용).
    # 결과: [batch_size, 1] dtype=long
    sample_tokens = torch.multinomial(
        probs, num_samples, replacement=True, generator=generator
    ).squeeze(1)  # [한국어] [batch_size, 1] → [batch_size]: 배치 차원만 남김
    return sample_tokens  # [한국어] [batch_size] dtype=long: 각 시퀀스의 다음 토큰 인덱스
