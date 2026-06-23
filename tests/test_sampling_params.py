# [한국어] SamplingParams 단위 테스트 (test_sampling_params.py)
#
# === 파일의 역할 ===
# 이 파일은 minivllm.sampling_params.SamplingParams 데이터클래스의
# 필드 검증 로직, 기본값, 경계 조건을 테스트한다.
# SamplingParams는 사용자가 LLM.generate()에 전달하는 샘플링 하이퍼파라미터로,
# __post_init__에서 유효하지 않은 값을 조기에 거부하여 잘못된 설정이
# 엔진 내부까지 전파되는 것을 방지한다.
#
# === 전체 아키텍처에서의 위치 ===
# SamplingParams는 사용자 → LLM.generate() → Sampler의 데이터 흐름에서
# 사용자와 엔진 사이의 계약(contract)을 정의한다.
# 호출 체인: pytest → [이 파일] → minivllm.sampling_params.SamplingParams.__post_init__
# 실행 컨텍스트: pytest 수집기 (단일 프로세스, GPU/모델 불필요).
# Sampler는 SamplingParams에서 temperature, top_k, top_p, min_p, max_tokens,
# ignore_eos 등을 읽어 토큰 샘플링 파이프라인을 구성한다.
# 샘플링 순서: penalties → temperature → top_k → top_p → min_p → multinomial
#
# === 타 모듈과의 연결 ===
# 의존: minivllm.sampling_params.SamplingParams (테스트 대상)
# 사용처: LLM.generate(prompts, sampling_params)의 두 번째 인수.
#   Sequence 초기화 시 SamplingParams가 전달되어 seq.temperature, seq.max_tokens,
#   seq.ignore_eos 등의 속성으로 노출된다.
#   Sampler는 SamplingParams → SamplingConfig로 변환하여 실제 샘플링에 사용한다.
#
# === 주요 함수/구조체 요약 ===
# TestSamplingParamsValidation — temperature/max_tokens/ignore_eos 유효성 검증 테스트 모음
#   - 음수 temperature 거부, temperature=0(그리디) 허용
#   - max_tokens=0/음수 거부, ignore_eos 플래그 설정
#   - 기본값: temperature=1.0, max_tokens=64, ignore_eos=False
# TestSamplingParamsEdgeCases  — 극값 경계 조건 테스트 (매우 낮은/높은 temperature, 대용량 max_tokens)
"""Unit tests for sampling parameters module.

Tests the SamplingParams dataclass to ensure proper validation.
"""

import pytest  # [한국어] raises 데코레이터로 ValueError 예외 발생 검증

from minivllm.sampling_params import SamplingParams  # [한국어] 테스트 대상: 샘플링 하이퍼파라미터 데이터클래스


class TestSamplingParamsValidation:
    """Test SamplingParams validation."""
    # [한국어] SamplingParams 필드 검증 테스트 클래스.
    # __post_init__에서 각 필드의 유효 범위를 검증하며,
    # 유효하지 않은 값에 대해 ValueError를 발생시켜
    # 잘못된 샘플링 설정이 엔진 내부까지 전파되는 것을 방지한다.

    def test_valid_temperature(self) -> None:
        """Test that valid temperature values are accepted."""
        # [한국어] 테스트 목적: 유효한 temperature 값과 max_tokens가 정상 저장되는지 확인.
        # 시나리오: temperature=0.8 (확률 분포 날카롭게), max_tokens=50 (짧은 생성).
        # 기대 결과: ValueError 없이 생성되고 설정값이 그대로 저장됨.
        # 도메인 배경: temperature는 softmax 계산 전 logits를 나누는 값.
        #   > 1.0: 분포를 평탄화 (더 다양한 토큰 선택)
        #   < 1.0: 분포를 날카롭게 (더 확률 높은 토큰 선택)
        #   = 0.0: 그리디 디코딩 (가장 높은 확률 토큰만 선택)
        params = SamplingParams(temperature=0.8, max_tokens=50)
        assert params.temperature == 0.8   # [한국어] temperature가 0.8로 저장됐는지 확인
        assert params.max_tokens == 50     # [한국어] max_tokens가 50으로 저장됐는지 확인

    def test_temperature_negative_rejected(self) -> None:
        """Test that negative temperature is rejected."""
        # [한국어] 테스트 목적: 음수 temperature가 즉시 거부되는지 확인.
        # 시나리오: temperature=-0.1 (유효하지 않은 값).
        # 기대 결과: ValueError 발생, 오류 메시지에 "temperature" 포함.
        # 도메인 배경: 음수 temperature는 logits / temperature 계산에서 부호를 뒤집어
        #   가장 낮은 확률의 토큰을 선택하게 되어 의미 없는 결과를 낳는다.
        with pytest.raises(ValueError, match="temperature"):
            # [한국어] pytest.raises: 블록 내 코드가 ValueError를 발생시키는지 검증
            # [한국어] match="temperature": 오류 메시지에 "temperature" 문자열이 포함됐는지 확인
            SamplingParams(temperature=-0.1)
            # [한국어] -0.1은 음수 temperature → __post_init__ 검증에서 거부

    def test_temperature_zero_greedy(self) -> None:
        """Test that temperature=0 (greedy sampling) is accepted."""
        # [한국어] 테스트 목적: temperature=0과 0.0이 그리디 샘플링으로 허용되는지 확인.
        # 시나리오: temperature=0 (정수) 및 temperature=0.0 (부동소수점) 두 케이스.
        # 기대 결과: ValueError 없이 생성되고 temperature가 0으로 저장됨.
        # 도메인 배경: temperature=0은 가장 높은 확률의 토큰만 선택하는 그리디 디코딩.
        #   확정적(deterministic) 출력이 필요할 때 사용한다.
        params = SamplingParams(temperature=0)
        assert params.temperature == 0      # [한국어] temperature=0(정수)이 허용되고 저장됐는지 확인

        params = SamplingParams(temperature=0.0)
        assert params.temperature == 0.0    # [한국어] temperature=0.0(부동소수점)이 허용되고 저장됐는지 확인

    def test_max_tokens_positive(self) -> None:
        """Test that max_tokens must be positive."""
        # [한국어] 테스트 목적: max_tokens=0이 즉시 거부되는지 확인.
        # 시나리오: max_tokens=0 (생성 토큰 수가 0 — 의미 없는 요청).
        # 기대 결과: ValueError 발생, 오류 메시지에 "max_tokens" 포함.
        # 도메인 배경: max_tokens=0이면 생성 단계를 거치지 않고 빈 응답을 반환하게 되어
        #   사용자의 의도와 다를 가능성이 높다. 최소 1 이상이어야 한다.
        with pytest.raises(ValueError, match="max_tokens"):
            SamplingParams(max_tokens=0)
            # [한국어] max_tokens=0: 생성할 토큰이 없음 → __post_init__ 검증에서 거부

    def test_max_tokens_negative(self) -> None:
        """Test that max_tokens cannot be negative."""
        # [한국어] 테스트 목적: max_tokens=-10이 즉시 거부되는지 확인.
        # 시나리오: max_tokens=-10 (음수 토큰 수 — 물리적으로 불가능).
        # 기대 결과: ValueError 발생, 오류 메시지에 "max_tokens" 포함.
        with pytest.raises(ValueError, match="max_tokens"):
            SamplingParams(max_tokens=-10)
            # [한국어] max_tokens=-10: 음수 토큰 수는 불가능 → __post_init__ 검증에서 거부

    def test_ignore_eos_flag(self) -> None:
        """Test ignore_eos flag can be set."""
        # [한국어] 테스트 목적: ignore_eos=True 설정이 정상 저장되는지 확인.
        # 시나리오: ignore_eos=True로 EOS 토큰 무시 설정.
        # 기대 결과: params.ignore_eos is True.
        # 도메인 배경: ignore_eos=True이면 EOS 토큰이 생성되어도 max_tokens까지 계속 생성한다.
        #   특정 형식의 출력(JSON, 코드 등)에서 EOS가 일찍 나와도 계속 생성해야 할 때 사용.
        params = SamplingParams(temperature=0.7, max_tokens=100, ignore_eos=True)
        # [한국어] temperature=0.7, max_tokens=100: 유효한 기본 설정
        # [한국어] ignore_eos=True: EOS 토큰 무시 (max_tokens까지 강제 생성)
        assert params.ignore_eos is True
        # [한국어] ignore_eos=True가 저장됐는지 확인

    def test_default_values(self) -> None:
        """Test SamplingParams default values."""
        # [한국어] 테스트 목적: SamplingParams()를 인수 없이 생성했을 때 기본값이 올바른지 확인.
        # 시나리오: 아무 인수 없이 SamplingParams() 호출.
        # 기대 결과: temperature=1.0, max_tokens=64, ignore_eos=False.
        # 도메인 배경: 기본값은 일반적인 텍스트 생성에 합리적인 설정을 제공하도록 선택됨.
        params = SamplingParams()
        # [한국어] 인수 없이 SamplingParams 생성 — 모든 필드가 dataclass 기본값으로 초기화
        assert params.temperature == 1.0
        # [한국어] temperature=1.0: 원래 모델 분포 그대로 사용 (기본값)
        assert params.max_tokens == 64
        # [한국어] max_tokens=64: 짧은 응답 기본값 (64 토큰 ≈ 약 50 단어)
        assert params.ignore_eos is False
        # [한국어] ignore_eos=False: EOS에서 정상 중단 (기본 동작)


class TestSamplingParamsEdgeCases:
    """Test edge cases for SamplingParams."""
    # [한국어] SamplingParams의 극값 경계 조건을 검증하는 테스트 클래스.
    # 매우 낮거나 높은 temperature, 대용량 max_tokens 등이 모두 허용되는지 확인한다.
    # 이런 극값들은 특수한 사용 케이스(수치 안정성 테스트, 긴 코드 생성 등)에서 필요하다.

    def test_temperature_very_low(self) -> None:
        """Test very low positive temperature."""
        # [한국어] 테스트 목적: 매우 낮은 양수 temperature(1e-9)가 허용되는지 확인.
        # 시나리오: temperature=1e-9 (0에 가깝지만 양수 — 거의 그리디에 가까운 샘플링).
        # 기대 결과: ValueError 없이 저장됨.
        # 도메인 배경: 매우 낮은 temperature는 분포를 극도로 날카롭게 만들어 그리디와 유사.
        #   단, 완전한 0이 아니므로 극소 확률 토큰도 이론상 선택 가능.
        params = SamplingParams(temperature=1e-9)
        assert params.temperature == 1e-9
        # [한국어] 매우 낮은 양수 temperature가 그대로 저장됐는지 확인

    def test_temperature_very_high(self) -> None:
        """Test very high temperature values."""
        # [한국어] 테스트 목적: 매우 높은 temperature(100.0)가 허용되는지 확인.
        # 시나리오: temperature=100.0 (logits를 100으로 나눔 → 거의 균등 분포).
        # 기대 결과: ValueError 없이 저장됨.
        # 도메인 배경: 매우 높은 temperature는 확률 분포를 거의 균등하게 만들어
        #   무작위에 가까운 토큰을 생성한다. 창의적 생성이나 다양성 테스트에 사용.
        params = SamplingParams(temperature=100.0)
        assert params.temperature == 100.0
        # [한국어] 매우 높은 temperature가 그대로 저장됐는지 확인

    def test_max_tokens_very_large(self) -> None:
        """Test very large max_tokens."""
        # [한국어] 테스트 목적: 매우 큰 max_tokens(1000000)가 허용되는지 확인.
        # 시나리오: max_tokens=1_000_000 (100만 토큰 생성 요청).
        # 기대 결과: ValueError 없이 저장됨.
        # 주의: 실제로는 Config.max_model_len에 의해 제한될 수 있으나,
        #   SamplingParams 자체는 큰 값을 거부하지 않는다.
        params = SamplingParams(max_tokens=1000000)
        assert params.max_tokens == 1000000
        # [한국어] 매우 큰 max_tokens가 그대로 저장됐는지 확인
        # [한국어] 실제 생성 길이는 min(max_tokens, config.max_model_len - prompt_len)으로 제한됨


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
    # [한국어] 이 파일을 직접 실행할 때 verbose 모드로 pytest 실행 (IDE 디버깅 시 편의)
