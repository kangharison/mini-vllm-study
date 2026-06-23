# [한국어] 모델 가중치 로딩 유틸리티 (loader.py)
#
# === 파일의 역할 ===
# 이 파일은 HuggingFace safetensors 또는 PyTorch .bin 체크포인트에서 모델 가중치를
# 로드하는 유틸리티를 제공한다. safetensors(`.safetensors`) 형식을 우선 탐색하고,
# 없으면 `.bin` 파일로 폴백한다. 가중치 이름-파라미터 이름이 1:1 대응하지 않는
# 'packed module' 패턴(예: q_proj/k_proj/v_proj → qkv_proj 단일 파라미터)도 처리한다.
# 또한 각 파라미터에 커스텀 `weight_loader` 속성이 있으면 우선 사용하여 TP(텐서 병렬)
# 샤딩 등 사용자 정의 로딩 로직을 지원한다.
#
# === 전체 아키텍처에서의 위치 ===
# 호출 체인:
#   LLMEngine.__init__()
#     → ModelManager.load_model(model_path)
#         → load_model(model, model_path)   ← 이 파일의 주 진입점
#             → load_weight(model, name, tensor, packed_modules_mapping)
#                 → apply_weight_loader(param, tensor, ...)
#                 ↑ find_parameter(model, name)
#
# 실행 컨텍스트: Rank 0 메인 프로세스에서 엔진 초기화 시 1회 실행.
# TP 환경에서는 각 worker 프로세스가 동일한 파일에서 자신의 shard에 해당하는
# 가중치만 로드하도록 weight_loader가 슬라이싱을 처리한다.
#
# === 타 모듈과의 연결 ===
# 의존하는 모듈:
#   - safetensors.safe_open : .safetensors 파일 읽기 (메모리 매핑, 안전한 역직렬화)
#   - torch.load : .bin 파일 읽기 (weights_only=True로 보안 강화)
#   - huggingface_hub.snapshot_download : HF 모델 ID → 로컬 캐시 경로 변환
#   - minivllm.utils.logger_utils.get_logger : 로딩 진행 상황 및 경고 출력
# 이 파일에 의존하는 모듈:
#   - models/manager.py : load_model()을 호출해 ModelRegistry에서 선택한 모델 초기화
# 공유 자료구조:
#   - PackedModulesMapping = dict[str, tuple[str, Any]] : {체크포인트 가중치 이름 패턴 → (파라미터 이름, shard_id)}
#   - nn.Parameter.weight_loader 속성 : 파라미터별 커스텀 로딩 함수 (TP 샤딩 등)
#
# === 주요 함수/구조체 요약 ===
# get_default_weight_loader() : 기본 weight loader — shape 일치 시 copy_, 불일치 시 경고
# find_parameter()            : 모델에서 이름으로 파라미터 탐색 (get_parameter API 우선, 폴백)
# apply_weight_loader()       : 파라미터의 weight_loader 속성(커스텀) 또는 기본 로더 적용
# load_weight()               : packed mapping 우선 검사 후 직접 로딩
# load_model()                : safetensors/bin 파일 열거, 통계 추적, 에러 보고

"""Model weight loading utilities for mini-vllm.

Provides functionality for loading model weights from safetensors files with support
for packed modules and custom weight loaders.

Example:
    >>> from minivllm.utils.loader import load_model
    >>> model = MyModel()
    >>> load_model(model, "./model_weights")
"""

from __future__ import annotations  # [한국어] 타입 힌트에서 forward reference(| 연산자 등) 허용

from collections.abc import Callable  # [한국어] weight_loader 타입 힌트용 — 호출 가능한 객체
from pathlib import Path              # [한국어] 크로스 플랫폼 파일 경로 처리
from typing import Any                # [한국어] shard_id 등 디바이스별로 다양한 타입 허용

import torch                 # [한국어] nn.Module, nn.Parameter, tensor 조작
from safetensors import safe_open  # [한국어] .safetensors 파일 메모리 매핑 API (악성 코드 실행 위험 없음)
from torch import nn               # [한국어] nn.Module (모델), nn.Parameter (가중치 파라미터)

from minivllm.utils.logger_utils import get_logger  # [한국어] 모듈별 로거

logger = get_logger(__name__)  # [한국어] loader 모듈 전용 로거; Rank 0만 INFO 이상 출력

# [한국어] 체크포인트 가중치 이름 패턴 → (대체 파라미터 이름 접두사, shard_id) 매핑.
# 예: {"q_proj.weight": ("qkv_proj.weight", "q"), "k_proj.weight": ("qkv_proj.weight", "k")}
# 이를 통해 q/k/v가 분리된 체크포인트를 qkv 융합 파라미터로 로드할 수 있음.
# Type aliases
PackedModulesMapping = dict[str, tuple[str, Any]]
# [한국어] weight_loader 함수의 시그니처 타입 별칭.
# 기본: (param: nn.Parameter, tensor: torch.Tensor) → None
# 커스텀: (param: nn.Parameter, tensor: torch.Tensor, shard_id: Any) → None (TP 샤딩 포함)
WeightLoader = Callable[..., None]


def get_default_weight_loader() -> WeightLoader:
    """Get the default weight loader function for copying tensor data."""

    # [한국어] 기본 weight loader 내부 함수 정의.
    # 커스텀 weight_loader가 없는 파라미터에 사용되는 기본 복사 로직.
    # @param param: 대상 모델 파라미터 (nn.Parameter). 이미 초기화된 상태.
    # @param tensor: 체크포인트에서 읽은 가중치 텐서 (CPU에 있음).
    # @param shard_id: TP 샤딩 ID. 기본 로더는 shard_id를 무시하므로 None 가정.
    def default_loader(
        param: nn.Parameter, tensor: torch.Tensor, shard_id: Any = None
    ) -> None:
        # [한국어] 파라미터와 텐서의 형상이 완전히 일치할 때만 복사.
        # 형상 불일치는 모델 정의와 체크포인트 버전 차이로 발생할 수 있음.
        if param.data.shape == tensor.shape:
            param.data.copy_(tensor)  # [한국어] in-place 복사 — param.data에 텐서 값 덮어쓰기
        else:
            # [한국어] 형상 불일치 시 스킵하고 경고 — 치명적 에러로 처리하지 않아 부분 로딩 허용
            logger.warning(
                f"Shape mismatch for parameter: expected {param.data.shape}, "
                f"got {tensor.shape}. Skipping."
            )

    return default_loader  # [한국어] 클로저로 반환 — 호출자는 loader(param, tensor) 형식으로 사용


def find_parameter(model: nn.Module, name: str) -> nn.Parameter | None:
    """Find parameter by name with fallback mechanisms."""
    # [한국어] 모델에서 파라미터 이름으로 nn.Parameter를 탐색.
    # 두 가지 방법 시도:
    # 1) 커스텀 get_parameter() 메서드 (TP 샤딩 모델 등 커스텀 모델이 제공)
    # 2) 표준 named_parameters() 딕셔너리 폴백

    # [한국어] 모델이 커스텀 get_parameter() 메서드를 제공하면 우선 사용.
    # TP 모델에서 rank별로 다른 파라미터 슬라이스를 반환하는 경우 활용.
    # Try custom get_parameter method first
    if hasattr(model, "get_parameter") and callable(model.get_parameter):
        try:
            return model.get_parameter(name)  # [한국어] 커스텀 파라미터 조회
        except Exception as e:
            logger.debug("get_parameter failed for '%s': %s", name, e)
            return None  # [한국어] 커스텀 메서드 실패 시 None 반환 (폴백 없이 중단)

    # [한국어] 커스텀 메서드 없으면 표준 named_parameters()로 전체 파라미터 딕셔너리에서 이름 조회.
    # 대규모 모델에서는 딕셔너리 생성 비용이 있으나 로딩은 1회성이라 허용.
    # Fallback to named_parameters
    return dict(model.named_parameters()).get(name)  # [한국어] 이름이 없으면 None 반환


def apply_weight_loader(
    param: nn.Parameter,
    tensor: torch.Tensor,
    weight_name: str,
    shard_id: Any = None,
    is_packed: bool = False,
) -> bool:
    """Apply weight loader to a parameter, handling both packed and direct loading."""
    # [한국어] 파라미터에 가중치를 적재하는 핵심 함수.
    # 파라미터에 커스텀 weight_loader 속성이 있으면 사용 (TP 샤딩 등 지원),
    # 없으면 get_default_weight_loader()의 기본 copy_ 로더를 사용.
    # @param param: 가중치를 적재할 대상 nn.Parameter
    # @param tensor: 체크포인트에서 읽은 가중치 텐서 (CPU)
    # @param weight_name: 로그 출력용 원본 체크포인트 가중치 이름
    # @param shard_id: packed 모듈의 샤드 ID (q/k/v 구분 등)
    # @param is_packed: packed 모듈 경로인지 여부 (로그 포맷 조정)
    # @return: 성공 시 True, 실패 시 False

    # [한국어] 파라미터에 커스텀 weight_loader 속성이 있으면 사용.
    # ColumnParallelLinear는 출력 차원을 rank에 따라 슬라이싱하는 loader를 가짐.
    # RowParallelLinear는 입력 차원을 슬라이싱하는 loader를 가짐.
    weight_loader = getattr(param, "weight_loader", get_default_weight_loader())

    try:
        if shard_id is not None:
            # [한국어] packed 모듈: shard_id(예: "q", "k", "v")를 전달해 올바른 슬라이스에 복사
            weight_loader(param, tensor, shard_id)
        else:
            # [한국어] 직접 로딩: shard_id 없이 전체 텐서를 파라미터에 복사
            weight_loader(param, tensor)

        # [한국어] 성공 시 디버그 로그 출력 — packed/shard 정보 포함
        packed_prefix = "packed " if is_packed else ""
        shard_suffix = (
            f" (shard_id: {shard_id})" if is_packed and shard_id is not None else ""
        )
        logger.debug("Loaded %sweight '%s'%s", packed_prefix, weight_name, shard_suffix)
        return True  # [한국어] 로딩 성공

    except Exception as e:
        # [한국어] 로딩 실패 시 경고 후 False 반환 — 치명적이지 않은 실패는 계속 진행
        logger.warning("Failed to load weight '%s': %s", weight_name, e)
        return False  # [한국어] 로딩 실패


def load_weight(
    model: nn.Module,
    weight_name: str,
    tensor: torch.Tensor,
    packed_modules_mapping: PackedModulesMapping,
) -> bool:
    """Load a single weight, trying packed mapping first then direct loading."""
    # [한국어] 체크포인트의 단일 가중치 텐서를 모델 파라미터에 로드.
    # 처리 순서:
    # 1) packed_modules_mapping에 패턴 매칭되는 경우 → packed 로딩 (이름 변환 + shard_id 포함)
    # 2) 매칭 없으면 직접 이름으로 파라미터 탐색 → 기본 로딩
    # @param model: 가중치를 로드할 nn.Module
    # @param weight_name: 체크포인트 파일 내 가중치 키 이름
    # @param tensor: 체크포인트에서 읽은 텐서 (CPU)
    # @param packed_modules_mapping: 이름 패턴 → (파라미터 접두사, shard_id) 매핑
    # @return: 성공 True, 실패 False

    # [한국어] packed_modules_mapping의 각 패턴이 weight_name에 포함되어 있는지 검사.
    # 예: pattern="q_proj.weight"가 weight_name="model.layers.0.q_proj.weight"에 포함
    # Check for packed modules mapping
    for pattern, (replacement_prefix, shard_id) in packed_modules_mapping.items():
        if pattern in weight_name:
            # [한국어] 패턴 매칭 성공 — 가중치 이름에서 패턴 부분을 파라미터 이름으로 변환
            # 예: "q_proj.weight" → "qkv_proj.weight" (q 샤드)
            param_name = weight_name.replace(pattern, replacement_prefix)
            param = find_parameter(model, param_name)  # [한국어] 변환된 이름으로 파라미터 탐색

            if param is None:
                # [한국어] 변환된 이름의 파라미터가 없으면 경고 후 실패 반환
                logger.warning(
                    f"Parameter '{param_name}' not found for packed weight '{weight_name}'"
                )
                return False

            # [한국어] 커스텀/기본 weight_loader로 shard_id 포함 로딩
            return apply_weight_loader(
                param, tensor, weight_name, shard_id, is_packed=True
            )

    # [한국어] packed 매핑에 해당하지 않으면 weight_name 그대로 파라미터 탐색 (직접 로딩)
    # Direct loading
    param = find_parameter(model, weight_name)
    if param is None:
        # [한국어] 파라미터가 없으면 경고 — 아키텍처 변경으로 인한 불필요 가중치일 수 있음
        logger.warning("Parameter '%s' not found, skipping weight", weight_name)
        return False

    # [한국어] shard_id 없이 전체 텐서를 파라미터에 직접 로딩
    return apply_weight_loader(param, tensor, weight_name)


def load_model(model: nn.Module, model_path: str | Path) -> None:
    """Load model weights from safetensors files in the specified directory.

    Args:
        model: The model to load weights into.
        model_path: Local directory path or HuggingFace model ID (e.g. "facebook/opt-125m").
    """
    # [한국어] 모델 가중치를 로드하는 최상위 함수.
    # 처리 순서:
    # 1) 로컬 경로 확인 → 없으면 HuggingFace Hub에서 다운로드
    # 2) .safetensors 파일 목록 탐색 → 없으면 .bin 파일 목록
    # 3) 각 파일을 열어 가중치를 load_weight()로 로딩
    # 4) 로딩 통계(성공/실패 건수) 출력
    # @param model: 가중치를 로드할 대상 모델 (빈 상태 또는 기본값 초기화 상태)
    # @param model_path: 로컬 디렉토리 경로 또는 HuggingFace 모델 ID 문자열

    base_path = Path(model_path)  # [한국어] 문자열 경로를 Path 객체로 변환 (크로스 플랫폼)

    # [한국어] 로컬 디렉토리가 아니면 HuggingFace Hub에서 캐시된 모델을 탐색.
    # 로컬 캐시 우선(local_files_only=True), 없으면 다운로드 시도.
    # If not a local directory, try resolving as HuggingFace model ID
    if not base_path.is_dir():
        try:
            from huggingface_hub import snapshot_download  # [한국어] HF Hub 다운로드 유틸리티

            repo_id = str(model_path)  # [한국어] HF 모델 ID (예: "Qwen/Qwen3-0.6B")
            try:
                # [한국어] 네트워크 없이 로컬 캐시에서 먼저 탐색 (오프라인 환경 지원)
                base_path = Path(
                    snapshot_download(repo_id=repo_id, local_files_only=True)
                )
            except OSError:
                # [한국어] 로컬 캐시 없음 → 네트워크에서 다운로드 (최초 실행 시)
                base_path = Path(snapshot_download(repo_id=repo_id))
            logger.info("Resolved HuggingFace model ID to: %s", base_path)
        except Exception as e:
            # [한국어] 로컬 경로도 아니고 HF Hub에도 없으면 FileNotFoundError 발생
            raise FileNotFoundError(
                f"Could not resolve model path: {model_path}. "
                f"Provide a local directory or valid HuggingFace model ID. "
                f"Error: {e}"
            ) from e

    # [한국어] 최종 경로 유효성 재확인 — HF download 후에도 경로가 디렉토리인지 검사
    # Validate resolved path
    if not base_path.is_dir():
        raise FileNotFoundError(f"Model weight directory not found: {base_path}")

    # [한국어] 디렉토리 내 .safetensors 파일 목록 수집 (Hugging Face 표준 형식, 우선)
    # safetensors는 악성 코드 실행 위험이 없고 메모리 매핑으로 빠른 로딩 지원
    # Find safetensors files
    safetensor_files = list(base_path.glob("*.safetensors"))
    # [한국어] .bin 파일 목록 수집 — 구형 PyTorch 체크포인트 형식 (pickle 기반)
    bin_files = list(base_path.glob("*.bin"))

    # [한국어] 가중치 파일이 하나도 없으면 에러 — 잘못된 모델 경로 조기 발견
    if not safetensor_files and not bin_files:
        raise ValueError(f"No .safetensors or .bin files found in {base_path}")

    logger.info(
        "Found %d safetensors file(s) and %d bin file(s) in %s",
        len(safetensor_files),
        len(bin_files),
        base_path,
    )

    # [한국어] 모델이 packed_modules_mapping 속성을 갖고 있으면 취득.
    # 예: QwenBase 모델은 {"q_proj.weight": ("qkv_proj.weight", "q"), ...} 형태의 매핑 보유.
    # 없으면 빈 딕셔너리 → 모든 가중치를 직접 이름으로 로딩.
    # Get packed modules mapping
    packed_modules_mapping = getattr(model, "packed_modules_mapping", {})
    if packed_modules_mapping:
        logger.info(
            "Using packed modules mapping with %d pattern(s)",
            len(packed_modules_mapping),
        )

    # [한국어] 전체 가중치 수(total_weights)와 성공적으로 로드된 수(loaded_weights) 추적
    # Load weights and track statistics
    total_weights = loaded_weights = 0  # [한국어] 카운터 초기화 (tuple unpacking 스타일)

    # [한국어] safetensors 파일 우선 처리 — 파일 단위로 순차 로딩
    for file_path in safetensor_files:
        logger.info('Loading weights from "%s"', file_path.name)

        try:
            # [한국어] safe_open: safetensors 파일을 메모리 매핑으로 열기.
            # framework="pt"는 PyTorch 텐서로 반환, device="cpu"는 CPU에 로드.
            # 컨텍스트 매니저가 종료되면 파일 핸들 자동 해제.
            with safe_open(str(file_path), framework="pt", device="cpu") as f:
                for weight_name in f.keys():  # noqa: SIM118 — safe_open is not a dict
                    # [한국어] safe_open 반환 객체는 dict가 아니므로 .keys() 사용 (noqa 주석)
                    total_weights += 1  # [한국어] 전체 가중치 카운터 증가
                    tensor = f.get_tensor(weight_name)  # [한국어] 해당 가중치 텐서를 CPU로 로드

                    # [한국어] 이름→파라미터 매핑 후 weight_loader 적용
                    if load_weight(model, weight_name, tensor, packed_modules_mapping):
                        loaded_weights += 1  # [한국어] 성공적으로 로드된 가중치 카운터 증가

        except Exception as exc:
            # [한국어] 파일 수준 에러는 치명적 — 스택 트레이스 포함 로깅 후 재발생
            logger.exception('Failed to load weights from "%s"', file_path)
            raise RuntimeError(
                f'Failed to load weights from "{file_path}": {exc}'
            ) from exc

    # [한국어] .bin 파일 처리 — torch.load로 state_dict 로드 후 동일하게 처리
    for file_path in bin_files:
        logger.info('Loading weights from "%s"', file_path.name)

        try:
            # [한국어] torch.load: .bin 파일(pickle)을 CPU로 로드.
            # weights_only=True: 파이썬 객체 역직렬화를 텐서로 제한 → 보안 강화
            state_dict = torch.load(
                str(file_path), map_location="cpu", weights_only=True
            )
            # [한국어] state_dict 딕셔너리를 순회하며 각 가중치 로딩
            for weight_name, tensor in state_dict.items():
                total_weights += 1  # [한국어] 전체 가중치 카운터 증가

                if load_weight(model, weight_name, tensor, packed_modules_mapping):
                    loaded_weights += 1  # [한국어] 성공 카운터 증가

            # [한국어] state_dict 명시적 삭제 — .bin 파일은 전체를 RAM에 올리므로
            # 즉시 해제하여 다음 파일 로딩 전 메모리 회수
            # Clear state_dict to free memory
            del state_dict

        except Exception as exc:
            logger.exception('Failed to load weights from "%s"', file_path)
            raise RuntimeError(
                f'Failed to load weights from "{file_path}": {exc}'
            ) from exc

    # [한국어] 로딩 완료 통계 계산 및 출력
    # Log summary
    success_rate = loaded_weights / max(total_weights, 1)  # [한국어] 0 나누기 방지 (빈 파일 대비)
    missing_params = total_weights - loaded_weights  # [한국어] 로딩 실패(누락) 파라미터 수

    if missing_params > 0:
        # [한국어] 일부 파라미터 누락 — 경고로 처리 (에러 X). 아키텍처 변화나 packed 미매핑 원인 가능.
        logger.warning(
            "Weight loading completed with %d missing parameter(s) out of %d total weights",
            missing_params,
            total_weights,
        )
    else:
        logger.info("All weights loaded successfully")  # [한국어] 모든 가중치 성공적으로 로드

    # [한국어] 최종 요약 로그 — 파일 수, 로드 비율(성공률%) 포함
    logger.info(
        "Loaded %d/%d weights from %d file(s) (success rate: %.1f%%)",
        loaded_weights,
        total_weights,
        len(safetensor_files),
        success_rate * 100,  # [한국어] 소수점 1자리까지 백분율 출력
    )
