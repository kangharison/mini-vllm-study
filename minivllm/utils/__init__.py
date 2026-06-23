# [한국어] utils 패키지 초기화 모듈 (utils/__init__.py)
#
# === 파일의 역할 ===
# `minivllm.utils` 패키지를 Python 패키지로 인식시키는 초기화 파일이다.
# 현재 공개 API를 명시적으로 재수출하지 않으므로, 각 서브모듈은
# `from minivllm.utils.context import set_context` 형식으로 직접 임포트해 사용한다.
# 패키지 레벨 공개 심볼 추가가 필요하면 이 파일에 __all__ 및 임포트를 추가한다.
#
# === 전체 아키텍처에서의 위치 ===
# `minivllm/utils/` 패키지의 최상위 네임스페이스.
# 하위 모듈: context, device, loader, logger_utils, example_utils, random_utils.
# 호출자: minivllm 패키지 내 모든 모듈이 `from minivllm.utils.xxx import yyy` 형태로 접근.
#
# === 타 모듈과의 연결 ===
# 이 파일 자체는 의존성이 없음. 하위 모듈들을 번들로 묶는 역할만 수행.
#
# === 주요 함수/구조체 요약 ===
# (현재 공개 API 없음 — 하위 모듈을 직접 임포트하여 사용)
"""Utility modules for the mini-vLLM inference engine."""
