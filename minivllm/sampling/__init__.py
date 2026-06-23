"""
Sampling module for language models.

This module provides a unified, configurable Sampler class and stateless functional implementations
of various sampling strategies.

Main Classes:
- Sampler: Unified sampler supporting temperature, top-k, top-p, min-p, typical, penalties, etc.
- SamplingConfig: Configuration dataclass for the Sampler.
- MirostatSampler: Mirostat sampling implementation.
- MirostatV2Sampler: Mirostat v2 sampling implementation.

Functional Interface:
- functional: Module containing stateless sampling functions.

[한국어 설명] sampling 패키지 초기화 및 공개 API 정의 (__init__.py)

=== 파일의 역할 ===
이 파일은 minivllm.sampling 패키지의 공개 인터페이스를 정의한다.
패키지 내부 모듈(functional, config, mirostat, sampler)에 흩어진 클래스와 모듈을
하나의 네임스페이스에 모아 re-export하여, 사용자 및 엔진 코드가 단일 임포트 경로로
샘플링 컴포넌트에 접근할 수 있게 한다.

=== 전체 아키텍처에서의 위치 ===
임포트 경로:
  외부 코드(엔진/사용자):
    from minivllm.sampling import Sampler, SamplingConfig    # 통합 샘플러 + 설정
    from minivllm.sampling import MirostatSampler, MirostatV2Sampler  # Mirostat 샘플러
    from minivllm.sampling import functional                 # 순수 함수 모듈
    from minivllm.sampling import functional as F            # 별칭으로 임포트 (sampler.py 방식)

패키지 구조:
  minivllm/sampling/
    __init__.py         ← 이 파일: 공개 API 집합
    functional.py       ← 순수 함수 라이브러리 (apply_temperature, apply_top_k, ...)
    config.py           ← SamplingConfig 데이터클래스
    mirostat.py         ← MirostatSampler, MirostatV2Sampler
    sampler.py          ← Sampler(통합), GreedySampler(레거시)

실행 컨텍스트:
  - 모듈 임포트 시 1회 실행 (Python 모듈 시스템)
  - torch.compile 가용성 체크(functional.py)와 클래스 정의가 이 시점에 완료됨

=== 타 모듈과의 연결 ===
이 파일이 의존하는 모듈(임포트 대상):
  - minivllm.sampling.functional: 순수 함수 모듈 → functional 이름으로 재노출
  - minivllm.sampling.config.SamplingConfig: 내부 샘플링 설정 데이터클래스
  - minivllm.sampling.mirostat.MirostatSampler: Mirostat V1 샘플러
  - minivllm.sampling.mirostat.MirostatV2Sampler: Mirostat V2 샘플러
  - minivllm.sampling.sampler.Sampler: 통합 샘플러

이 파일에 의존하는 모듈:
  - minivllm/engine/inference_executor.py:
      from minivllm.sampling import Sampler, SamplingConfig
  - minivllm/__init__.py:
      from minivllm.sampling import Sampler 등 (최상위 패키지 re-export 가능)

=== 주요 함수/구조체 요약 ===
__all__ 목록:
  - Sampler: 통합 토큰 샘플러 (temperature/top_k/top_p/min_p/penalties/typical 지원)
  - SamplingConfig: Sampler 내부 설정 데이터클래스 (10개 파라미터)
  - MirostatSampler: Mirostat V1 (temperature 직접 갱신, 현재 엔진에 미연결)
  - MirostatV2Sampler: Mirostat V2 (mu→temperature 간접 갱신, 현재 엔진에 미연결)
  - functional: 순수 함수 모듈 (apply_temperature, apply_top_k, apply_top_p, ...)
"""

from minivllm.sampling import functional
# [한국어] functional 모듈 전체를 임포트해 패키지 레벨에서 접근 가능하게 함.
# 사용처: `from minivllm.sampling import functional as F` (sampler.py에서 이미 사용)

from minivllm.sampling.config import SamplingConfig
# [한국어] SamplingConfig: Sampler 내부 파라미터 집합 데이터클래스.
# 임포트 경로 단축: `from minivllm.sampling import SamplingConfig`로 접근 가능.

from minivllm.sampling.mirostat import MirostatSampler, MirostatV2Sampler
# [한국어] Mirostat V1/V2 샘플러 re-export.
# 현재 엔진(InferenceExecutor)에서 직접 호출하지 않으나 공개 API로 노출.

from minivllm.sampling.sampler import Sampler
# [한국어] 통합 샘플러 re-export. InferenceExecutor가 이 경로로 임포트.

__all__ = [
    "Sampler",
    # [한국어] 통합 샘플러: temperature, top_k, top_p, min_p, typical_p, 페널티 등 지원.
    # 엔진의 핵심 컴포넌트. InferenceExecutor.execute_batch()에서 호출.

    "SamplingConfig",
    # [한국어] 내부 샘플링 설정: Sampler 생성 시 또는 forward() 호출 시 전달.
    # 기본값으로 비활성 필터링(top_p=1.0, top_k=-1 등) + 비활성 페널티 설정.

    "MirostatSampler",
    # [한국어] Mirostat V1: temperature 직접 갱신 방식.
    # 현재 엔진 파이프라인에 미연결. 독립 실험용.

    "MirostatV2Sampler",
    # [한국어] Mirostat V2: mu→temperature 간접 갱신 방식 (더 안정적).
    # 현재 엔진 파이프라인에 미연결. 독립 실험용.

    "functional",
    # [한국어] 순수 함수 모듈: apply_temperature, apply_top_k, apply_top_p, apply_min_p,
    # apply_typical_filtering, apply_repetition_penalty, apply_frequency_penalty,
    # apply_presence_penalty, apply_top_token_restriction, sample_from_logits 포함.
    # Sampler 없이 개별 필터 함수만 사용하고 싶을 때 직접 접근 가능.
]
