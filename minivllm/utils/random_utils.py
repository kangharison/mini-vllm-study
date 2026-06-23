# [한국어] 재현성을 위한 난수 시드 관리 유틸리티 (random_utils.py)
#
# === 파일의 역할 ===
# 이 파일은 LLM 추론 결과의 재현성(reproducibility)을 보장하기 위해
# Python, NumPy, PyTorch(CPU·CUDA·NPU) 등 모든 난수 생성기에 동일한 시드를
# 한 번에 설정하는 `set_random_seed()` 함수를 제공한다.
# 샘플링(temperature, top_k, top_p) 단계에서 매번 같은 순서로 난수가 생성되어야
# 동일 입력에 대해 동일한 출력 토큰이 나오는 결정론적 추론이 가능하다.
#
# === 전체 아키텍처에서의 위치 ===
# 추론 엔진 초기화 경로의 초기 단계에서 1회 호출됨.
# 호출 체인:
#   LLMEngine.__init__()
#     → set_random_seed(config.seed)   ← 이 파일의 주 진입점
# 실행 컨텍스트: Rank 0 메인 프로세스 및 각 TP worker 프로세스 — 모든 프로세스에서
#   동일 시드로 호출해 각 GPU의 난수 상태를 동기화해야 TP 결과가 일치함.
#
# === 타 모듈과의 연결 ===
# 의존하는 모듈:
#   - random : Python 표준 난수 모듈 (일반 Python 객체 셔플 등)
#   - numpy : NumPy 난수 생성기 (배열 기반 샘플링 등)
#   - torch : PyTorch CPU/CUDA 난수 생성기 (GPU 커널 내 샘플링)
#   - minivllm.utils.device.is_torch_npu_available : NPU 시드 설정 분기용
#     (임포트 실패 시 transformers.utils.is_torch_npu_available으로 폴백)
# 이 파일에 의존하는 모듈:
#   - engine/llm_engine.py : LLMEngine.__init__에서 config.seed != None 이면 호출
# 공유 상태:
#   - 각 라이브러리의 전역 난수 생성기 상태 (프로세스 전역 사이드이펙트)
#
# === 주요 함수/구조체 요약 ===
# set_random_seed() : Python/NumPy/PyTorch CPU·CUDA·NPU 난수 생성기 전부 시드 설정

"""Random number generation utilities.

This module provides utilities for setting random seeds across different
libraries and devices (CPU, GPU, NPU) to ensure reproducibility.
"""

import random  # [한국어] Python 표준 난수 모듈 — random.seed()로 Python 레벨 난수 생성기 초기화

import numpy as np  # [한국어] NumPy 난수 생성기 — np.random.seed()로 배열 기반 샘플링 재현성 보장
import torch        # [한국어] PyTorch 난수 생성기 — torch.manual_seed(), cuda.manual_seed_all()

# [한국어] NPU 가용성 확인 함수 임포트 — NPU 시드 설정 분기에 사용.
# minivllm.utils.device에서 임포트를 시도하고, 패키지 초기화 전(순환 임포트 등)
# 실패하면 transformers.utils에서 직접 임포트하는 방어적 폴백.
try:
    from minivllm.utils.device import is_torch_npu_available  # [한국어] 주 임포트 경로
except ImportError:
    from transformers.utils import is_torch_npu_available     # [한국어] 폴백 임포트 경로

# [한국어] 이 모듈에서 외부로 공개하는 이름 목록 — from random_utils import * 시 적용
__all__ = ["set_random_seed"]


def set_random_seed(seed: int) -> None:
    """Set the random seed for reproducibility.

    This function sets the seed for:
    - Python's random module
    - NumPy's random module
    - PyTorch (CPU and all available devices including CUDA and NPU)

    Args:
        seed: The seed value to use.
    """
    # [한국어]
    # set_random_seed - 모든 난수 생성기에 동일 시드 설정
    #
    # @seed: 설정할 시드 값 (정수).
    #        Config.seed 필드에서 전달 (기본값 None → 호출자가 None 체크 후 호출).
    # @return: 없음 (전역 사이드이펙트만 발생)
    #
    # 동작 과정:
    # 1) Python random 모듈 시드 설정
    # 2) NumPy 시드 설정
    # 3) PyTorch CPU 시드 설정
    # 4) CUDA 가용 시 모든 CUDA 장치 시드 설정
    # 5) NPU 가용 시 모든 NPU 장치 시드 설정
    #
    # 실행 컨텍스트: Rank 0 및 모든 TP worker 프로세스에서 각각 호출.
    # 모든 프로세스가 같은 seed를 받아야 샘플링 결과가 일치.
    # caller: LLMEngine.__init__()
    # callee: random.seed, np.random.seed, torch.manual_seed, torch.cuda.manual_seed_all,
    #         torch.npu.manual_seed_all (또는 manual_seed)
    #
    # 호출 체인:
    #   LLMEngine.__init__() → [이 함수] → torch.cuda.manual_seed_all()

    random.seed(seed)         # [한국어] Python 표준 random 모듈 시드 설정 — random.choice() 등에 영향
    np.random.seed(seed)      # [한국어] NumPy 전역 난수 생성기 시드 설정 — np.random.multinomial() 등
    torch.manual_seed(seed)   # [한국어] PyTorch CPU 난수 생성기 시드 설정 — 모든 CPU 텐서 연산에 영향

    # [한국어] CUDA 가용 시 모든 CUDA 장치(GPU 0..N-1)의 시드를 동시에 설정.
    # manual_seed_all(): 현재 프로세스가 접근하는 모든 CUDA 장치에 동일 시드 적용.
    # TP 환경에서 각 worker 프로세스는 자신의 GPU에 독립적으로 시드를 설정.
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)  # [한국어] 모든 CUDA 장치에 시드 설정 (GPU 커널 내 난수 결정론화)

    # [한국어] NPU(화웨이 Ascend) 가용 시 NPU 장치 시드 설정.
    # torch.npu.manual_seed_all()이 있으면 사용, 없으면 manual_seed()로 폴백.
    # torch-npu 버전에 따라 API가 다를 수 있어 AttributeError를 명시적으로 처리.
    if is_torch_npu_available():
        try:
            torch.npu.manual_seed_all(seed)  # [한국어] 모든 NPU 장치에 시드 설정
        except AttributeError:
            # [한국어] torch-npu 구버전은 manual_seed_all이 없을 수 있음 → 단일 장치 시드 설정
            # Fallback if manual_seed_all is not available
            torch.npu.manual_seed(seed)  # [한국어] 현재 NPU 장치에만 시드 설정
