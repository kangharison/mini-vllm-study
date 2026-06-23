"""Mirostat Sampling for Language Models.

Mirostat is a sampling algorithm that dynamically adjusts the temperature
to maintain a target perplexity. It helps avoid both repetitive text
(too low perplexity) and incoherent text (too high perplexity).

The algorithm works by:
1. Calculating the surprise (negative log probability) of the selected token
2. Adjusting the temperature based on the difference between actual and target surprise
3. Using top-k truncation with the adjusted temperature

[한국어 설명] Mirostat 적응형 샘플링 (mirostat.py)

=== 파일의 역할 ===
이 파일은 생성 텍스트의 복잡도(perplexity, 놀라움 수준)를 목표값(target_perplexity)으로
유지하는 적응형 샘플링 알고리즘 "Mirostat"의 두 가지 버전(V1, V2)을 구현한다.
일반적인 top_k/top_p 필터링과 달리, 매 토큰 샘플링 후 실제 놀라움(surprise)을 측정하고
temperature 또는 mu(추정 복잡도)를 동적으로 갱신한다.
이를 통해 생성 텍스트가 "너무 단조롭지도, 너무 혼돈스럽지도 않은" 수준을 유지한다.

=== 전체 아키텍처에서의 위치 ===
현재 연결 상태: 이 파일의 클래스들은 sampling/__init__.py에 공개 API로 등록되어 있으나,
InferenceExecutor/Sampler에서 직접 호출하지 않는다 (CLAUDE.md의 "Mirostat(미연결)" 언급).
즉, 독립 실험용 모듈 또는 향후 통합 예정 컴포넌트이다.

만약 통합된다면 위치:
  InferenceExecutor.execute_batch()
    → (Sampler 대신) MirostatSampler.forward(logits)
        → temperature 적용 → truncate → multinomial → surprise 계산 → mu/temperature 갱신
    → token_ids [batch_size] → Scheduler.postprocess()

현재 독립 사용:
  외부 코드가 MirostatSampler/MirostatV2Sampler를 직접 인스턴스화하여
  단일 시퀀스(batch_size=1 가정) 추론에 사용.

실행 컨텍스트:
  - CPU 또는 CUDA. 배치 크기를 명시하지 않으나 내부적으로 [batch_size, vocab_size] 텐서를 다룸.
  - 상태(temperature, mu)가 있으므로 멀티 스레드 환경에서 공유 시 레이스 컨디션 가능.
  - nn.Module 서브클래스이므로 to(device), eval() 지원.

=== 타 모듈과의 연결 ===
의존하는 모듈:
  - torch, torch.nn.Module: 텐서 연산 및 모듈 기반 구조
  - (현재) InferenceExecutor, Sampler와 연결되지 않음

이 파일에 의존하는 모듈:
  - minivllm/sampling/__init__.py: MirostatSampler, MirostatV2Sampler를 공개 API로 재수출
  - (향후) 통합 시 InferenceExecutor 또는 Sampler.forward()

데이터 흐름 (단독 사용 시):
  model.forward() → logits [batch_size, vocab_size]
    → MirostatSampler.forward(logits)
        → tempered_logits = logits / self.temperature
        → probs → sort → cumsum → truncate → multinomial → token_idx
        → surprise 계산 → self.temperature 또는 self.mu 갱신 (상태 업데이트)
    → token_idx [batch_size] → 다음 토큰으로 사용

=== 주요 함수/구조체 요약 ===
MirostatSampler(nn.Module)
  - Mirostat V1: temperature를 직접 갱신하는 방식
  - target_surprise = log(target_perplexity): 목표 놀라움 수준
  - forward(): temperature 적용 → truncation → 샘플링 → temperature 갱신

MirostatV2Sampler(nn.Module)
  - Mirostat V2: mu(추정 복잡도)를 갱신하고 temperature = tau/mu로 유도하는 방식
  - V1보다 안정적이고 수렴이 빠름 (mu가 실제 복잡도를 추적)
  - forward(): temperature 적용 → truncation → 샘플링 → mu 갱신 → temperature 재계산

공통 원리 (Basu et al., 2020 "Mirostat: A Neural Text Decoding Algorithm..."):
  - surprise(i) = -log p(token_i): i번째 선택 토큰의 놀라움
  - target_surprise = log(τ): 목표 놀라움 (τ=target_perplexity)
  - error = surprise - target_surprise: 실제 vs 목표 차이
  - temperature 또는 mu를 error에 비례해 조정 (학습률 eta/learning_rate)
"""

import torch
from torch import Tensor, nn


class MirostatSampler(nn.Module):
    """Mirostat Sampler.

    Maintains a target perplexity by dynamically adjusting temperature.

    [한국어]
    MirostatSampler - 목표 perplexity를 유지하는 Mirostat V1 샘플러

    매 토큰 샘플링 후 실제 놀라움(surprise = -log p)을 측정하고,
    목표 놀라움(log(target_perplexity))과의 오차에 비례해 self.temperature를 갱신한다.
    temperature가 상태로 유지되므로 시퀀스 단위로 리셋(reset())이 필요하다.

    V1 vs V2 차이:
      - V1 (이 클래스): temperature를 직접 += learning_rate * error로 조정
      - V2 (MirostatV2Sampler): mu(추정 복잡도)를 갱신하고 temperature = tau/mu로 간접 조정
    """

    def __init__(
        self,
        target_perplexity: float = 3.0,
        learning_rate: float = 1.0,
        max_temperature: float = 2.0,
    ):
        """
        Args:
            target_perplexity: target perplexity (typically 2-7)
            learning_rate: learning rate for temperature adjustment
            max_temperature: maximum allowed temperature

        [한국어]
        __init__ - MirostatSampler 초기화

        @param target_perplexity: 목표 perplexity 값 (τ). 보통 2~7 범위.
                                  낮을수록 생성 텍스트가 집중적(coherent),
                                  높을수록 다양하고 창의적(diverse).
        @param learning_rate: temperature 갱신 학습률 (η). 클수록 빠른 적응,
                              작을수록 안정적이지만 수렴이 느림.
        @param max_temperature: temperature 상한값. 무한 발산 방지.

        실행 컨텍스트: 시퀀스 추론 시작 시 1회 호출.
        호출 체인: (외부 코드) → [이 함수] → forward() 반복 호출
        """
        super().__init__()  # [한국어] nn.Module 초기화

        self.target_perplexity = target_perplexity
        # [한국어] target_perplexity: τ 값 저장. forward()에서 직접 사용하지 않고
        # register_buffer된 target_surprise를 사용.

        self.register_buffer(
            "target_surprise", torch.log(torch.tensor(target_perplexity))
        )
        # [한국어] target_surprise = log(τ): 목표 놀라움 수준.
        # 역할: 매 토큰 후 측정한 실제 surprise와 비교해 error = surprise - target_surprise 계산.
        # register_buffer 이유: to(device) 호출 시 자동으로 디바이스 이동 + state_dict에 포함.
        # 값 범위: log(2) ≈ 0.693 ~ log(7) ≈ 1.946 (target_perplexity 2~7 기준).

        self.learning_rate = learning_rate
        # [한국어] learning_rate (η): temperature 갱신 속도.
        # 설정자: __init__. 읽는 자: forward()의 temperature 갱신 수식.
        # 값 범위: 보통 0.1~1.0. 기본값 1.0은 빠른 수렴이지만 진동 가능.

        self.max_temperature = max_temperature
        # [한국어] max_temperature: temperature 상한 클램핑 값.
        # 설정자: __init__. 읽는 자: forward()의 torch.clamp 호출.
        # 값 범위: 양수 float. 기본 2.0.

        self.temperature = 1.0
        # [한국어] 현재 temperature (동적 상태). 매 forward() 호출 후 갱신됨.
        # 설정자: __init__과 forward()의 갱신 수식, reset().
        # 읽는 자: forward()의 첫 번째 줄 tempered_logits = logits / self.temperature.
        # 값 범위: [0.1, max_temperature]. clamp로 하한 0.1 보장.
        # 동기화: 단일 시퀀스(단일 스레드) 가정. 공유 시 레이스 컨디션 주의.

        self.previous_surprise: Tensor | None = None
        # [한국어] 이전 스텝의 surprise 저장 필드. V1 구현에서는 실제 사용하지 않음.
        # (V2에서 상태 추적을 위해 존재하나 현재 코드에서는 reset()에서만 None으로 초기화)
        # 설정자: reset(). 읽는 자: (현재 미사용).
        # 값 범위: Tensor 스칼라 또는 None.

    def forward(self, logits: Tensor) -> Tensor:
        """Sample from logits using Mirostat algorithm.

        Args:
            logits: Logits of shape ``[..., n_tokens]``.
        Returns:
            Sampled token indices of shape ``[...]``.

        [한국어]
        forward - Mirostat V1 알고리즘으로 토큰 샘플링 및 temperature 갱신

        @param logits: 모델 출력 logits. shape=[..., vocab_size].
                       보통 [batch_size, vocab_size]이나 [...] 형상도 허용.
        @return: 샘플링된 토큰 인덱스. shape=[...] (logits의 마지막 차원 제거).
                 dtype=long.

        V1 알고리즘 단계:
          1. tempered_logits = logits / self.temperature
             → 현재 temperature로 분포 조정
          2. probs = softmax(tempered_logits)
             → 확률 분포로 변환
          3. 내림차순 정렬: sorted_probs, sorted_indices
             → Nucleus 스타일 truncation 준비
          4. cumulative_probs = cumsum(sorted_probs)
             → 누적 확률 계산
          5. cutoff_mask = cumulative_probs > (1 - 1/(temperature*10))
             → 동적 임계값: temperature가 높을수록 더 넓은 분포 허용
          6. 임계값 초과 토큰을 0으로 설정 후 재정규화 → truncated 분포
          7. multinomial로 토큰 1개 샘플링
          8. selected_token의 surprise = -log(selected_prob)
          9. error = surprise - target_surprise
          10. self.temperature += learning_rate * error (clamp로 [0.1, max_temperature])

        주목할 임계값 수식:
          cutoff = 1 - 1/(temperature * 10)
          → temperature가 낮을수록 cutoff가 낮아져 더 많은 토큰이 제거(집중)
          → temperature가 높을수록 cutoff가 높아져 더 많은 토큰 유지(다양성)
          이 adaptive truncation이 V1의 핵심이다.

        실행 컨텍스트: 토큰 생성 루프 내 매 스텝마다 호출됨.
                       상태(self.temperature)가 갱신되므로 순차 호출이어야 함.
        호출 체인: (외부 생성 루프) → [이 함수] (반복) → reset() (시퀀스 완료 후)
        """
        # Apply temperature to logits
        # [한국어] 현재 temperature로 logits를 스케일링. 초기값 1.0에서 시작해 갱신됨.
        tempered_logits = logits / self.temperature

        # Convert to probabilities
        # [한국어] softmax로 확률 분포 변환
        probs = torch.softmax(tempered_logits, dim=-1)

        # Sort probabilities in descending order
        # [한국어] 내림차순 정렬: sorted_probs[..., 0]이 가장 높은 확률 토큰
        # sorted_indices[..., j]: j번째 순위 토큰의 원래 vocab 인덱스
        sorted_probs, sorted_indices = torch.sort(probs, descending=True, dim=-1)

        # Calculate cumulative probabilities
        # [한국어] 누적 확률: cumulative_probs[..., j] = 상위 j+1개 토큰의 확률 합
        cumulative_probs = torch.cumsum(sorted_probs, dim=-1)

        # Find the cutoff point where cumulative probability exceeds threshold
        # [한국어] 동적 임계값 수식: 1 - 1/(temperature * 10)
        # temperature=1.0이면 cutoff=0.9, temperature=2.0이면 cutoff=0.95
        # → temperature가 높을수록 더 많은 토큰을 허용 (더 넓은 nucleus)
        cutoff_mask = cumulative_probs > (1.0 - 1.0 / (self.temperature * 10.0))

        # Create truncated distribution
        # [한국어] 임계값 초과 위치의 확률을 0으로 설정 (truncation)
        truncated_probs = sorted_probs.clone()
        truncated_probs[cutoff_mask] = 0.0

        # Renormalize
        # [한국어] 0으로 설정 후 합이 1이 아니므로 재정규화
        total = truncated_probs.sum(dim=-1, keepdim=True)
        total = total.clamp(min=1e-10)  # [한국어] 0 나누기 방지 (극단적 경우 모든 토큰 제거 시)
        truncated_probs = truncated_probs / total  # [한국어] 재정규화: 합=1 보장

        # Sample from the truncated distribution
        # [한국어] 정규화된 truncated 분포에서 1개 토큰 샘플링
        # 결과: sample_idx [..., 1] → squeeze(-1) → [...] (sorted 공간에서의 인덱스)
        sample_idx = torch.multinomial(truncated_probs, 1).squeeze(-1)

        # Get the actual token index
        # [한국어] sample_idx는 sorted_probs 공간의 인덱스.
        # sorted_indices.gather(-1, sample_idx.unsqueeze(-1))로 원래 vocab 인덱스로 변환.
        # squeeze(-1) → 마지막 차원 제거해 [...] 형상으로
        token_idx = sorted_indices.gather(-1, sample_idx.unsqueeze(-1)).squeeze(-1)

        # Calculate the surprise (negative log probability) of the selected token
        # [한국어] 선택된 토큰의 surprise = -log(p): 해당 토큰의 정보량(놀라움)
        # truncated_probs에서 sample_idx 위치의 확률 추출
        selected_prob = truncated_probs.gather(-1, sample_idx.unsqueeze(-1)).squeeze(-1)
        # [한국어] +1e-10: selected_prob=0인 경우(수치 오류) log(0)=-inf 방지
        surprise = -torch.log(selected_prob + 1e-10)

        # Update temperature based on the difference between actual and target surprise
        # [한국어] Mirostat V1 갱신 수식:
        # error = surprise - target_surprise  (실제 vs 목표 놀라움의 차이)
        # temperature += learning_rate * error
        # → surprise > target: 너무 놀라운 토큰 선택됨 → temperature 증가 → 더 넓은 분포
        # → surprise < target: 너무 당연한 토큰 선택됨 → temperature 감소 → 더 집중된 분포
        error = surprise - self.target_surprise
        self.temperature = torch.clamp(
            self.temperature + self.learning_rate * error,
            min=0.1,             # [한국어] 하한: 0.1 (temperature=0은 greedy라 Mirostat 개념 파괴)
            max=self.max_temperature,  # [한국어] 상한: max_temperature (발산 방지)
        ).item()  # [한국어] .item(): Tensor → Python float로 변환 (self.temperature는 float)

        return token_idx  # [한국어] 샘플링된 토큰의 vocab 인덱스, shape=[...], dtype=long

    def reset(self):
        """Reset the sampler state.

        [한국어]
        reset - 샘플러 상태를 초기값으로 리셋

        새로운 시퀀스 생성을 시작하기 전에 호출해야 한다.
        이전 시퀀스의 temperature 상태가 다음 시퀀스 생성에 영향을 주지 않도록 격리.

        @return: None (in-place 상태 초기화)

        실행 컨텍스트: 각 시퀀스 생성 완료 후, 새 시퀀스 시작 전.
        호출 체인: (외부 생성 루프) → [이 함수] → forward() (새 시퀀스)
        """
        self.temperature = 1.0          # [한국어] temperature를 초기값 1.0으로 복원
        self.previous_surprise = None   # [한국어] 이전 surprise 정보 제거 (미사용 필드이나 명시적 초기화)


class MirostatV2Sampler(nn.Module):
    """Mirostat v2 Sampler.

    An improved version of Mirostat with better stability.

    [한국어]
    MirostatV2Sampler - 안정성이 향상된 Mirostat V2 샘플러

    V1과의 핵심 차이:
      - V1: temperature를 직접 갱신 (temperature += learning_rate * error)
      - V2: mu(추정 복잡도)를 갱신하고, temperature = tau/mu로 간접 설정

    V2의 장점:
      - mu가 실제 텍스트 복잡도를 더 안정적으로 추적
      - temperature가 mu에 의해 결정되므로 갑작스러운 온도 변화가 완화됨
      - learning_rate=0.1(기본)로 V1(1.0)보다 부드러운 갱신

    mu 의미:
      - mu는 현재 생성 중인 텍스트의 "복잡도 추정치"
      - 높은 mu → temperature = tau/mu → 낮은 temperature (집중)
      - 낮은 mu → temperature = tau/mu → 높은 temperature (다양성)
      - mu의 범위: [1.0, 100.0] (clamp)
    """

    def __init__(
        self,
        target_perplexity: float = 3.0,
        learning_rate: float = 0.1,
        tau: float = 5.0,
    ):
        """
        Args:
            target_perplexity: target perplexity (typically 2-7)
            learning_rate: learning rate for temperature adjustment
            tau: smoothing parameter for temperature updates

        [한국어]
        __init__ - MirostatV2Sampler 초기화

        @param target_perplexity: 목표 perplexity (τ). 보통 2~7 범위.
        @param learning_rate: mu 갱신 학습률. V2의 기본값은 0.1 (V1의 1.0보다 부드러움).
        @param tau: temperature 계산용 스케일 파라미터. temperature = tau/mu.
                    tau가 클수록 높은 temperature (더 다양한 생성).

        실행 컨텍스트: 시퀀스 추론 시작 시 1회 호출.
        """
        super().__init__()  # [한국어] nn.Module 초기화

        self.target_perplexity = target_perplexity
        # [한국어] 목표 perplexity τ. 저장용 (reset()에서 self.mu 초기화에 사용).

        self.register_buffer(
            "target_surprise", torch.log(torch.tensor(target_perplexity))
        )
        # [한국어] target_surprise = log(τ): 목표 놀라움 수준.
        # 역할: forward()에서 error = surprise - target_surprise 계산.
        # register_buffer: to(device) 시 자동 이동, state_dict 포함.
        # 값: log(3.0) ≈ 1.099 (기본 target_perplexity=3.0 기준).

        self.learning_rate = learning_rate
        # [한국어] learning_rate: mu 갱신 속도. 기본값 0.1 (V1의 1.0보다 10배 느림 → 안정).
        # 설정자: __init__. 읽는 자: forward()의 mu 갱신 수식.

        self.tau = tau
        # [한국어] tau: temperature = tau/mu 수식의 분자 스케일링 파라미터.
        # 역할: mu와 temperature 사이의 비례 계수.
        # 값 범위: 양수 float. 기본값 5.0.
        # 설정자: __init__. 읽는 자: forward()의 temperature 재계산.

        self.temperature = 1.0
        # [한국어] 현재 temperature (동적 상태). 초기값 1.0.
        # 갱신 방식: self.temperature = self.tau / self.mu (매 forward 후)
        # 직접 학습률로 갱신하지 않고 mu로부터 파생됨 → V2의 안정성 핵심.
        # 설정자: __init__, forward(), reset(). 읽는 자: forward() 첫 줄.

        self.mu = target_perplexity
        # [한국어] mu: 현재 추정 복잡도 (동적 상태). 초기값 = target_perplexity.
        # 의미: 현재까지 생성된 텍스트의 복잡도 추정. target에 수렴하는 방향으로 갱신.
        # 갱신: mu -= learning_rate * error (error=surprise-target_surprise)
        # 범위: [1.0, 100.0] (clamp). mu=1이면 완전 greedy, 100이면 거의 균등.
        # 설정자: __init__, forward(), reset(). 읽는 자: forward()의 cutoff 계산 + temperature 재계산.
        # 동기화: 단일 시퀀스 단일 스레드 가정.

    def forward(self, logits: Tensor) -> Tensor:
        """Sample from logits using Mirostat v2 algorithm.

        Args:
            logits: Logits of shape ``[..., n_tokens]``.
        Returns:
            Sampled token indices of shape ``[...]``.

        [한국어]
        forward - Mirostat V2 알고리즘으로 토큰 샘플링 및 mu/temperature 갱신

        @param logits: 모델 출력 logits. shape=[..., vocab_size].
        @return: 샘플링된 토큰 인덱스. shape=[...] (마지막 차원 제거). dtype=long.

        V2 알고리즘 단계 (V1과 동일한 부분 포함):
          1. tempered_logits = logits / self.temperature  (현재 temperature 적용)
          2. probs = softmax(tempered_logits)
          3. 내림차순 정렬
          4. cumulative_probs = cumsum(sorted_probs)
          5. cutoff_mask = cumulative_probs > (1 - 1/self.mu)   ← V2 핵심: mu 기반 임계값
             (V1은 1 - 1/(temperature*10) 사용)
          6. truncation + 재정규화
          7. multinomial 샘플링
          8. surprise = -log(selected_prob)
          9. error = surprise - target_surprise
          10. self.mu -= learning_rate * error   ← V2 핵심: mu 직접 갱신
          11. self.temperature = self.tau / self.mu  ← temperature는 mu로부터 파생

        V2 임계값 수식 해석:
          cutoff = 1 - 1/mu
          → mu = target_perplexity(초기): cutoff = 1 - 1/3 ≈ 0.667
          → mu가 커지면 cutoff ↑ → 더 많은 토큰 허용 (넓은 nucleus)
          → mu가 작아지면 cutoff ↓ → 더 적은 토큰 허용 (집중적)

        실행 컨텍스트: 토큰 생성 루프 내 매 스텝마다 호출.
                       mu와 temperature가 상태로 유지되므로 순차 호출 필요.
        호출 체인: (외부 생성 루프) → [이 함수] (반복) → reset() (시퀀스 완료 후)
        """
        # Apply temperature to logits
        # [한국어] 현재 temperature(초기=1.0, 이후 tau/mu로 갱신됨)로 logits 스케일링
        tempered_logits = logits / self.temperature

        # Convert to probabilities
        # [한국어] softmax → 확률 분포
        probs = torch.softmax(tempered_logits, dim=-1)

        # Sort probabilities in descending order
        # [한국어] 내림차순 정렬: sorted_probs[..., 0]이 최고 확률 토큰
        sorted_probs, sorted_indices = torch.sort(probs, descending=True, dim=-1)

        # Calculate cumulative probabilities
        # [한국어] 누적 확률
        cumulative_probs = torch.cumsum(sorted_probs, dim=-1)

        # Find cutoff using the current mu value
        # [한국어] V2 임계값: 1 - 1/mu. mu가 클수록 cutoff가 1에 가까워져 더 많은 토큰 유지.
        # V1의 온도 기반 임계값(1 - 1/(temperature*10))보다 mu가 실제 복잡도를 더 잘 반영함.
        cutoff_mask = cumulative_probs > (1.0 - 1.0 / self.mu)

        # Create truncated distribution
        # [한국어] 임계값 초과 위치 0으로 설정 (truncation)
        truncated_probs = sorted_probs.clone()
        truncated_probs[cutoff_mask] = 0.0

        # Renormalize
        # [한국어] truncation 후 재정규화
        total = truncated_probs.sum(dim=-1, keepdim=True)
        total = total.clamp(min=1e-10)  # [한국어] 0 나누기 방지
        truncated_probs = truncated_probs / total

        # Sample from the truncated distribution
        # [한국어] 정규화된 truncated 분포에서 multinomial 샘플링
        # sample_idx: sorted 공간에서의 인덱스 [..., 1] → squeeze → [...]
        sample_idx = torch.multinomial(truncated_probs, 1).squeeze(-1)

        # Get the actual token index
        # [한국어] sorted → 원래 vocab 인덱스 공간으로 역매핑
        token_idx = sorted_indices.gather(-1, sample_idx.unsqueeze(-1)).squeeze(-1)

        # Calculate the surprise of the selected token
        # [한국어] 선택된 토큰의 surprise (정보량) = -log(p)
        selected_prob = truncated_probs.gather(-1, sample_idx.unsqueeze(-1)).squeeze(-1)
        surprise = -torch.log(selected_prob + 1e-10)  # [한국어] +1e-10: log(0) 방지

        # Update mu using the error between actual and target surprise
        # [한국어] V2 mu 갱신 수식:
        # error = surprise - target_surprise
        # mu -= learning_rate * error
        # → surprise > target: 너무 놀라운 토큰 선택 → mu 감소 → temperature 증가 → 더 넓은 분포
        # → surprise < target: 너무 당연한 토큰 선택 → mu 증가 → temperature 감소 → 더 집중
        error = surprise - self.target_surprise
        self.mu = torch.clamp(
            self.mu - self.learning_rate * error,
            min=1.0,    # [한국어] 하한 1.0: mu < 1이면 cutoff = 1 - 1/mu < 0로 수식 붕괴
            max=100.0,  # [한국어] 상한 100.0: 과도한 다양성 방지
        ).item()  # [한국어] Tensor → Python float

        # Update temperature based on mu
        # [한국어] V2 temperature 갱신: temperature = tau/mu
        # mu ↑ → temperature ↓ (집중). mu ↓ → temperature ↑ (다양성).
        # tau는 비례 스케일 파라미터 (기본 5.0).
        self.temperature = self.tau / self.mu

        return token_idx  # [한국어] 샘플링된 토큰 인덱스 [...], dtype=long

    def reset(self):
        """Reset the sampler state.

        [한국어]
        reset - MirostatV2Sampler 상태를 초기값으로 리셋

        새로운 시퀀스 생성 시작 전 반드시 호출해야 한다.
        이전 시퀀스의 mu/temperature 상태가 다음 시퀀스에 영향을 주지 않도록 초기화.

        @return: None (in-place 상태 초기화)

        실행 컨텍스트: 각 시퀀스 생성 완료 후, 새 시퀀스 시작 전.
        호출 체인: (외부 생성 루프) → [이 함수] → forward() (새 시퀀스)
        """
        self.temperature = 1.0             # [한국어] temperature를 초기값 1.0으로 복원
        self.mu = self.target_perplexity   # [한국어] mu를 목표 perplexity 초기값으로 복원
        # [한국어] temperature와 mu를 모두 초기화해야 시퀀스 간 상태 누적이 없음
