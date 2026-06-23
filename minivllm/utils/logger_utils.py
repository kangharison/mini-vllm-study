# [한국어] 분산 학습·추론 지원 로깅 유틸리티 (logger_utils.py)
#
# === 파일의 역할 ===
# 이 파일은 mini-vLLM 전체에서 사용하는 로깅 인프라를 제공한다.
# ANSI 컬러 코드로 로그 레벨을 시각화하는 `ColorfulFormatter`,
# 분산 환경에서 Rank 정보를 자동으로 포함하는 `get_logger()` 팩토리,
# 그리고 출력 디렉토리 관리를 위한 `get_outdir()` 유틸리티를 정의한다.
# Rank 0(메인 프로세스)만 INFO 이상을 출력하고, 나머지 rank는 ERROR만 출력해
# 분산 환경에서의 로그 폭발을 방지한다.
#
# === 전체 아키텍처에서의 위치 ===
# 최하위 공통 유틸리티 — 모든 모듈이 이 파일에 의존한다.
# 호출 체인:
#   모든 모듈 최상단:
#     from minivllm.utils.logger_utils import get_logger
#     logger = get_logger(__name__)    # 모듈 로거 등록
#   실행 중:
#     logger.info("...") / logger.warning("...") / logger.debug("...")
#       → ColorfulFormatter.format() → 컬러 + Rank 정보 추가 → stdout 출력
# 실행 컨텍스트: 모든 프로세스(Rank 0..N-1)에서 모듈 임포트 시 로거가 초기화됨.
# Rank 0만 StreamHandler를 등록, 나머지는 ERROR 레벨 임계값 설정.
#
# === 타 모듈과의 연결 ===
# 이 파일에 의존하는 모듈: minivllm 패키지 내 모든 파일 (loader, device, engine/, models/ 등)
# 의존하는 외부 라이브러리:
#   - colorama.Fore / Style : ANSI 이스케이프 코드 (크로스 플랫폼 터미널 색상)
#   - torch.distributed : 분산 랭크 조회 (초기화 여부 확인 포함)
#   - logging 표준 라이브러리 : Logger, Formatter, Handler, LogRecord
# 공유 상태:
#   - logger_initialized : {logger_name: True} 딕셔너리 — 중복 핸들러 등록 방지
#
# === 주요 함수/구조체 요약 ===
# ColorfulFormatter       : ANSI 컬러 + Rank 정보를 포함하는 커스텀 포맷터
# ColorfulFormatter.format(): 레벨별 색상 적용 및 rank 속성 주입
# get_logger()            : 중복 방지·Rank 기반 레벨 설정을 포함한 로거 팩토리
# _get_distributed_rank() : 분산 초기화 여부를 안전하게 확인 후 현재 rank 반환
# get_outdir()            : 출력 디렉토리 생성 및 증분 버전 관리

"""Logging utilities for distributed training and debugging.

This module provides enhanced logging functionality with color coding,
rank information display, and distributed training support.

Key features:
- Color-coded log messages based on severity level
- Automatic rank information display for distributed setups
- Configurable log levels and output formats
- Integration with both single-process and distributed environments
- Prevention of duplicate log handler initialization

Components:
- ColorfulFormatter: Adds ANSI color codes and rank info to log messages
- get_logger(): Factory function for properly configured loggers
- setup_logging(): Global logging configuration setup

Example usage:
    >>> from minivllm.utils.logger_utils import get_logger, setup_logging
    >>>
    >>> # Setup global logging configuration
    >>> setup_logging(level=logging.INFO)
    >>>
    >>> # Get a logger for your module
    >>> logger = get_logger(__name__)
    >>> logger.info("This message will be color-coded with rank info")

The logger automatically displays format like:
[Rank 0] - module_name - LEVEL: message
"""

import logging          # [한국어] 표준 로깅 모듈 — Logger, Handler, Formatter, LogRecord 등
import os               # [한국어] RANK, LOCAL_RANK 환경변수 조회용
import sys              # [한국어] stdout 스트림 참조 (StreamHandler 대상)
from logging import Formatter, LogRecord  # [한국어] 커스텀 포맷터 구현을 위한 기본 클래스
from pathlib import Path  # [한국어] 출력 디렉토리 경로 처리

import torch.distributed as dist  # [한국어] 분산 랭크 조회 (is_initialized 체크 포함)
from colorama import Fore, Style  # [한국어] 크로스 플랫폼 ANSI 컬러 코드 (Windows도 지원)

# [한국어] 이미 초기화된 로거 이름을 추적하는 전역 딕셔너리.
# 동일 이름으로 get_logger()를 중복 호출해도 핸들러가 중복 등록되지 않도록 방지.
# PyTorch DDP(DistributedDataParallel)는 내부적으로 로거를 다시 초기화할 수 있어
# 이 딕셔너리 없이는 같은 메시지가 여러 번 출력되는 문제가 발생할 수 있다.
# 설정자: get_logger()가 성공적으로 로거를 초기화한 후 logger_initialized[name] = True
# 읽는 자: get_logger() — 이미 초기화된 로거는 그대로 반환
# 동기화: 단일 프로세스 내에서만 사용되므로 별도 락 불필요. 멀티프로세스 환경에서는
#   각 프로세스가 독립적인 딕셔너리를 가짐 (프로세스 메모리 격리).
# Track which loggers have already been initialized to avoid duplicate handlers
logger_initialized: dict[str, bool] = {}


class ColorfulFormatter(Formatter):
    """Formatter that adds ANSI color codes to log messages based on their
    level and includes rank information for distributed training.

    Attributes:
        COLORS: Dictionary mapping log levels to their corresponding color codes

    Example:
        >>> formatter = ColorfulFormatter('%(levelname)s: %(message)s')
        >>> handler = logging.StreamHandler()
        >>> handler.setFormatter(formatter)
    """

    # [한국어] 로그 레벨 이름 → ANSI 컬러 코드 매핑.
    # colorama.Fore는 전경색(텍스트 색), Style.BRIGHT는 굵게.
    # 설정자: 클래스 정의 시 고정 (수정 불가).
    # 읽는 자: format() 메서드에서 record.levelname으로 조회.
    # 값 범위: colorama가 지원하는 Fore.* 상수.
    # 동기화: 클래스 변수로 모든 인스턴스가 공유, 변경하지 않으므로 락 불필요.
    COLORS = {
        "INFO": Fore.GREEN,                    # [한국어] 일반 정보 — 녹색
        "WARNING": Fore.YELLOW,                # [한국어] 경고 — 노란색
        "ERROR": Fore.RED,                     # [한국어] 오류 — 빨간색
        "CRITICAL": Fore.RED + Style.BRIGHT,   # [한국어] 심각한 오류 — 밝은 빨간색(굵게)
        "DEBUG": Fore.LIGHTGREEN_EX,           # [한국어] 디버그 — 연한 녹색
    }

    def format(self, record: LogRecord) -> str:
        """Format a log record with color codes and rank information.

        Args:
            record: The log record to format.

        Returns:
            The formatted log message with color codes.
        """
        # [한국어] LogRecord에 rank 속성을 동적으로 주입 — 포맷 문자열 %(rank)d에서 사용
        # _get_rank()는 분산 초기화 여부를 안전하게 확인 후 현재 프로세스 rank 반환
        # Add rank information to the record
        record.rank = self._get_rank()
        # [한국어] is_main: Rank 0이 메인 프로세스 (스케줄링·샘플링 담당)
        # 포맷에서 추가 정보를 붙이거나 필터링하는 데 활용할 수 있음
        record.is_main = record.rank == 0

        # [한국어] 부모 클래스 Formatter.format()으로 기본 포맷(타임스탬프, 이름, 레벨, 메시지) 생성
        # Format the log message
        log_message = super().format(record)

        # [한국어] 레벨 이름으로 COLORS 딕셔너리에서 컬러 코드 조회 → 메시지 앞에 추가
        # Fore.RESET을 끝에 붙여 이후 출력이 기본색으로 돌아오도록 보장
        # Add color based on log level
        return self.COLORS.get(record.levelname, "") + log_message + Fore.RESET

    def _get_rank(self) -> int:
        """Get the current process rank in a safe way.

        Attempts to retrieve rank from distributed training environment,
        falls back to environment variables, defaults to 0.

        Returns:
            int: The rank of the current process (0 for main process)
        """
        # [한국어] torch.distributed가 초기화되어 있으면 공식 API로 rank 조회.
        # 분산 미초기화 상태에서 dist.get_rank()를 호출하면 예외 발생하므로 is_initialized() 확인 필수.
        try:
            if dist.is_available() and dist.is_initialized():
                return dist.get_rank()  # [한국어] 전역 rank 반환 (0 = 메인 프로세스)
        except Exception:
            pass  # [한국어] 예외 발생 시 환경변수 폴백으로 진행

        # [한국어] 분산 미초기화 상태 — 환경변수에서 rank 조회.
        # torchrun이나 multiprocessing.spawn이 RANK/LOCAL_RANK를 설정함.
        # Fallback to environment variables
        return int(os.environ.get("RANK", os.environ.get("LOCAL_RANK", "0")))


def get_logger(
    name: str,
    log_file: str | Path | None = None,
    log_level: int = logging.INFO,
    file_mode: str = "w",
    force_main_process: bool = False,
) -> logging.Logger:
    """Initialize and get a logger by name with optional file output.

    This function creates or retrieves a logger with the specified configuration.
    It handles distributed training scenarios by managing log levels across different
    process ranks and prevents duplicate logging issues with PyTorch DDP.

    Args:
        name: Logger name for identification and hierarchy
        log_file: Path to the log file. If provided, logs will also be written to this file
                 (only for rank 0 process in distributed training)
        log_level: Logging level (e.g., logging.INFO, logging.DEBUG)
                  Note: Only rank 0 process uses this level; others use ERROR level
        file_mode: File opening mode ('w' for write, 'a' for append)
        force_main_process: If True, only main process (rank 0) will log regardless of log_level

    Returns:
        A configured logging.Logger instance

    Example:
        >>> logger = get_logger("my_model", "training.log", logging.DEBUG)
        >>> logger.info("Training started")
    """
    # [한국어] file_mode 유효성 검사 — 'w'(덮어쓰기)와 'a'(추가)만 허용
    if file_mode not in ("w", "a"):
        raise ValueError("file_mode must be either 'w' or 'a'")

    # [한국어] 이름으로 로거 인스턴스 취득 (없으면 생성, 있으면 기존 반환)
    # logging 모듈은 이름 기반으로 전역 레지스트리를 유지
    # Get or create logger instance
    logger = logging.getLogger(name)

    # [한국어] 이미 초기화된 로거면 핸들러 재등록 없이 그대로 반환 — 중복 출력 방지
    # Return existing logger if already initialized
    if name in logger_initialized:
        return logger

    # [한국어] 부모 로거가 초기화된 경우도 중복 방지 (계층 구조: "minivllm.engine" < "minivllm")
    # Check if parent logger is already initialized
    for logger_name in logger_initialized:
        if name.startswith(logger_name):
            return logger  # [한국어] 부모가 초기화되어 있으면 자식은 propagate로 처리

    # [한국어] 현재 프로세스 rank 조회 — Rank 0만 INFO 출력, 나머지는 ERROR만
    # Get current rank safely
    rank = _get_distributed_rank()
    is_main_process = rank == 0  # [한국어] 스케줄링·샘플링 담당 메인 프로세스 여부

    # [한국어] PyTorch DDP 중복 로깅 방지: 기존 핸들러 모두 제거 후 새로 등록
    # DDP는 자체 로거를 변경할 수 있어 기존 핸들러가 남아 중복 출력이 생길 수 있음
    # Fix PyTorch DDP duplicate logging issue
    # Clear existing handlers to prevent duplicate logging
    if logger.handlers:
        logger.handlers.clear()  # [한국어] 기존 핸들러 제거

    # [한국어] 핸들러 설정 — 메인 프로세스이거나 force_main_process=False인 경우에만
    # Only configure handlers for main process or if explicitly requested
    if is_main_process or not force_main_process:
        # [한국어] 핸들러 목록 초기화
        # Initialize handlers list
        handlers = []

        # [한국어] Rank 0만 stdout StreamHandler 등록 — worker rank는 화면 출력 없음
        # Add StreamHandler for main process only
        if is_main_process:
            stream_handler = logging.StreamHandler(sys.stdout)  # [한국어] stdout으로 출력
            handlers.append(stream_handler)

        # [한국어] log_file이 지정되고 Rank 0이면 파일 핸들러 추가
        # 부모 디렉토리가 없으면 자동 생성 (분산 학습에서 로그 디렉토리 미리 생성 불필요)
        # Add FileHandler for rank 0 process if log_file is specified
        if is_main_process and log_file is not None:
            log_file = Path(log_file)
            log_file.parent.mkdir(parents=True, exist_ok=True)  # [한국어] 로그 디렉토리 자동 생성
            handlers.append(logging.FileHandler(str(log_file), file_mode))  # [한국어] 파일 핸들러 추가

        # [한국어] 포맷 문자열 설정 — Rank 0은 funcName:lineno 포함해 디버깅 용이하게
        # 나머지 rank는 간략한 포맷 (어차피 ERROR만 출력되므로)
        # Configure formatter with rank information
        if is_main_process:
            fmt = "%(asctime)s - [Rank %(rank)d] - %(name)s.%(funcName)s:%(lineno)d - %(levelname)s - %(message)s"
        else:
            fmt = (
                "%(asctime)s - [Rank %(rank)d] - %(name)s - %(levelname)s - %(message)s"
            )

        # [한국어] ColorfulFormatter 인스턴스 생성 — ANSI 컬러 + rank 속성 주입 담당
        formatter = ColorfulFormatter(fmt=fmt, datefmt="%Y-%m-%d %H:%M:%S")

        # [한국어] 모든 핸들러에 포맷터와 레벨 설정 후 로거에 등록
        # Apply configuration to all handlers
        for handler in handlers:
            handler.setFormatter(formatter)  # [한국어] 컬러 포맷터 적용
            # [한국어] Rank 0은 지정 레벨(기본 INFO), 나머지는 ERROR만 출력
            handler.setLevel(log_level if is_main_process else logging.ERROR)
            logger.addHandler(handler)  # [한국어] 로거에 핸들러 등록

    # [한국어] 로거 자체 레벨 설정 — 핸들러 레벨과 조합하여 최종 필터링
    # Set logger level based on rank and configuration
    if force_main_process:
        # [한국어] force_main_process=True: 비메인 프로세스는 CRITICAL+1 이상만 출력 (사실상 모두 억제)
        logger.setLevel(
            log_level if is_main_process else logging.CRITICAL + 1
        )  # Disable logging for non-main processes
    else:
        # [한국어] 기본 동작: Rank 0은 지정 레벨, 나머지는 ERROR 이상
        logger.setLevel(log_level if is_main_process else logging.ERROR)

    # [한국어] propagate=False: 부모 로거("root" 등)로 메시지가 올라가지 않도록 차단.
    # 차단 없이는 루트 로거 핸들러가 중복 출력할 수 있음.
    # Prevent messages from being handled by both this logger and parent loggers
    logger.propagate = False

    # [한국어] 초기화 완료 표시 — 이후 동일 이름으로 get_logger() 재호출 시 조기 반환
    # Mark logger as initialized
    logger_initialized[name] = True

    return logger  # [한국어] 설정 완료된 로거 반환


def _get_distributed_rank() -> int:
    """Safely get the current distributed rank.

    Returns:
        int: The current process rank (0 for main process)
    """
    # [한국어] torch.distributed 초기화 여부를 먼저 확인 후 rank 조회.
    # 초기화 전 dist.get_rank()는 예외를 발생시키므로 안전한 순서 보장.
    try:
        if dist.is_available() and dist.is_initialized():
            return dist.get_rank()  # [한국어] 분산 그룹의 전역 rank
    except Exception:
        pass  # [한국어] 예외(분산 미설정 등) → 환경변수 폴백

    # [한국어] 환경변수 우선순위: RANK(torchrun 설정) > LOCAL_RANK(일부 런처) > 기본값 0
    # Fallback to environment variables (common distributed training variables)
    rank = os.environ.get("RANK")
    if rank is not None:
        return int(rank)  # [한국어] RANK 환경변수로 설정된 전역 rank

    local_rank = os.environ.get("LOCAL_RANK")
    if local_rank is not None:
        return int(local_rank)  # [한국어] LOCAL_RANK 환경변수 (노드 내 로컬 rank)

    return 0  # Default to main process  # [한국어] 모든 폴백 실패 시 0(메인 프로세스) 가정


def get_outdir(path: str, *paths: str, inc: bool = False) -> str:
    """Get the output directory. If the directory does not exist, it will be
    created. If `inc` is True, the directory will be incremented if the
    directory already exists.

    Args:
        path (str): The root root path.
        *paths: The subdirectories.
        inc (bool, optional): Whether to increment the directory. Defaults to False.

    Returns:
        str: The output directory.
    """
    # [한국어] 출력 디렉토리 경로를 Path 객체로 구성 (가변 서브 경로 지원)
    outdir = Path(path, *paths)
    if not outdir.exists():
        # [한국어] 디렉토리가 없으면 생성 (부모 포함) 후 경로 문자열 반환
        outdir.mkdir(parents=True)
        return str(outdir)
    if inc:
        # [한국어] inc=True: 디렉토리가 이미 있으면 "-1", "-2", ... 를 붙인 대안 경로 탐색
        # 실험 결과를 덮어쓰지 않고 버전별로 저장하는 데 활용
        for count in range(1, 100):
            outdir_inc = Path(f"{outdir}-{count}")  # [한국어] 접미사 번호 증가 경로 시도
            if not outdir_inc.exists():
                outdir_inc.mkdir(parents=True)  # [한국어] 새 버전 디렉토리 생성
                return str(outdir_inc)
        # [한국어] 100번 시도 후에도 빈 디렉토리를 찾지 못하면 에러
        raise RuntimeError(
            "Failed to create unique output directory after 100 attempts"
        )
    # [한국어] inc=False이고 디렉토리가 이미 있으면 그대로 반환 (생성 없음)
    return str(outdir)
