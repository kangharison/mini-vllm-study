#!/usr/bin/env python3
# [한국어] mini-vLLM 테스트 스위트 실행 스크립트 (run_tests.py)
#
# === 파일의 역할 ===
# 이 파일은 mini-vLLM 프로젝트의 모든 테스트를 편리하게 실행하기 위한
# CLI 래퍼 스크립트이다. pytest를 직접 호출하는 대신 이 스크립트를 사용하면
# 자주 쓰는 옵션 조합(verbosity, 키워드 필터, 커버리지, slow 테스트 포함/제외 등)을
# 직관적인 CLI 인수로 제어할 수 있다. CI 환경과 개발자 로컬 모두에서 동일한
# 인터페이스로 테스트를 실행하도록 설계되었다.
#
# === 전체 아키텍처에서의 위치 ===
# 호출 체인: 개발자/CI → [이 스크립트] → subprocess.call(["pytest", ...]) → pytest 수집기
# 이 스크립트는 tests/ 디렉토리 최상위에 위치하며, pytest 자체를 subprocess로 실행한다.
# pytest가 tests/ 아래의 conftest.py와 test_*.py 파일들을 자동 수집하여 실행한다.
# 실행 컨텍스트: 개발자 터미널 또는 CI 파이프라인 (Python 인터프리터 직접 실행).
#
# === 타 모듈과의 연결 ===
# 이 스크립트 자체는 minivllm 패키지를 import하지 않는다. pytest를 subprocess로
# 실행하므로 테스트 파일들(test_config.py, test_device.py 등)이 minivllm을 import한다.
# conftest.py에 정의된 fixture(temp_model_dir, mock_tokenizer 등)는 pytest 플러그인
# 메커니즘으로 자동 로드되며, 이 스크립트가 인수로 넘기는 tests/ 디렉토리 경로를
# pytest가 탐색 기점으로 사용한다.
#
# === 주요 함수/구조체 요약 ===
# main() — argparse로 CLI 인수를 파싱한 뒤 pytest 명령어 배열을 조립하여 subprocess로 실행.
#           반환값(pytest 종료 코드)을 sys.exit()으로 전달해 CI가 성공/실패를 판단할 수 있게 함.
"""Test runner script for mini-vLLM tests.

This script provides a convenient way to run tests with various options.

Examples:
    python run_tests.py                 # Run all tests
    python run_tests.py -v              # Verbose output
    python run_tests.py -k test_config  # Run specific test
    python run_tests.py --slow          # Include slow tests
    python run_tests.py --coverage      # Generate coverage report
"""

import argparse  # [한국어] CLI 인수 파싱 표준 라이브러리 — pytest 옵션을 사용자 친화적인 인수로 노출
import subprocess  # [한국어] pytest를 별도 프로세스로 실행하기 위한 모듈 (sys.executable 환경 격리)
import sys  # [한국어] sys.exit()으로 pytest 종료 코드를 그대로 셸/CI에 전파하기 위해 사용
from pathlib import Path  # [한국어] tests/ 디렉토리 경로를 OS 독립적으로 구성하기 위해 사용


def main() -> int:
    """Run pytest with specified arguments."""
    # [한국어] main - CLI 인수를 파싱하고 pytest 명령을 조립하여 실행하는 진입점.
    #
    # @return: pytest 프로세스의 종료 코드 (0=성공, 비0=실패/오류).
    #          호출자(sys.exit)가 이 값을 셸에 전달해 CI 파이프라인이 성공/실패를 판정한다.
    #
    # 동작 단계:
    #   1) argparse로 사용자 CLI 인수를 파싱한다.
    #   2) 파싱된 인수에 따라 pytest 명령어 배열(cmd)을 조립한다.
    #   3) subprocess.call(cmd)으로 pytest를 실행하고 종료 코드를 반환한다.
    # 실행 컨텍스트: 개발자 터미널 또는 CI 환경 — 단일 메인 스레드에서 동기 실행.
    # 에러 경로: argparse가 --help나 잘못된 인수에서 sys.exit()을 호출한다.
    #           subprocess.call()은 pytest를 찾을 수 없을 때 FileNotFoundError를 발생시킨다.
    #
    # 호출 체인:
    #   __main__ → [main()] → subprocess.call(["pytest", ...])

    parser = argparse.ArgumentParser(
        description="Run mini-vLLM tests",  # [한국어] --help 출력에 표시될 프로그램 설명
        formatter_class=argparse.RawDescriptionHelpFormatter,  # [한국어] epilog의 줄바꿈을 그대로 유지하는 포매터
        epilog="""
Examples:
  python run_tests.py                    # Run all tests
  python run_tests.py -v                 # Verbose output
  python run_tests.py -k test_config     # Run specific test pattern
  python run_tests.py -m integration     # Run integration tests only
  python run_tests.py --coverage         # Generate coverage report
  python run_tests.py --slow             # Include slow tests
        """,
    )

    parser.add_argument(
        "-v", "--verbose", action="count", default=0, help="Increase verbosity level"
        # [한국어] action="count": -v마다 정수 1씩 증가 → -vv이면 2, pytest -vv에 대응
    )
    parser.add_argument(
        "-q", "--quiet", action="store_true", help="Decrease verbosity (quiet mode)"
        # [한국어] pytest -q 옵션 — 테스트 이름 대신 .F만 출력하여 출력을 압축
    )
    parser.add_argument(
        "-k",
        "--keyword",
        type=str,
        help="Only run tests matching the given keyword expression",
        # [한국어] pytest -k 옵션 — 함수명/클래스명 키워드 필터 (예: "test_config and not slow")
    )
    parser.add_argument(
        "-m",
        "--marker",
        type=str,
        help="Only run tests matching the given marker expression",
        # [한국어] pytest -m 옵션 — @pytest.mark.XXX 마커 기반 필터 (예: "integration")
    )
    parser.add_argument(
        "--coverage", action="store_true", help="Generate coverage report"
        # [한국어] pytest-cov 플러그인으로 커버리지 측정 — HTML 리포트와 터미널 요약 함께 생성
    )
    parser.add_argument("--slow", action="store_true", help="Include slow tests")
    # [한국어] --slow 미지정 시 @pytest.mark.slow 테스트를 자동 제외 — 빠른 개발 피드백 루프 유지
    parser.add_argument(
        "--failed", action="store_true", help="Run only previously failed tests"
        # [한국어] pytest --lf (last-failed) 옵션 — 이전 실행에서 실패한 테스트만 재실행
    )
    parser.add_argument(
        "--junit", action="store_true", help="Generate JUnit XML report"
        # [한국어] CI(예: Jenkins, GitHub Actions)에서 테스트 결과를 파싱하기 위한 JUnit XML 포맷 리포트 생성
    )
    parser.add_argument(
        "tests", nargs="*", help="Specific test files or directories to run"
        # [한국어] 위치 인수 — 빈 경우 tests/ 전체를 실행, 특정 파일을 지정하면 그것만 실행
    )

    args = parser.parse_args()  # [한국어] sys.argv를 파싱하여 Namespace 객체로 변환; 잘못된 인수면 오류 메시지 후 exit

    # Build pytest command
    # [한국어] pytest 실행 명령어 배열을 빈 상태에서 시작하여 조건에 따라 인수를 추가한다
    cmd = ["pytest"]

    # Add verbosity
    # [한국어] quiet와 verbose는 상호 배타적: quiet가 우선, verbose는 -v 개수만큼 반복 추가
    if args.quiet:
        cmd.append("-q")  # [한국어] pytest -q: 최소 출력 (. = 성공, F = 실패)
    elif args.verbose:
        cmd.extend(["-v"] * args.verbose)  # [한국어] -vv이면 ["-v", "-v"]를 추가 → pytest 이중 상세 모드

    # Add test selection
    # [한국어] -k 키워드 필터를 pytest에 그대로 전달 (예: -k "sequence and not slow")
    if args.keyword:
        cmd.extend(["-k", args.keyword])

    if args.marker:
        cmd.extend(["-m", args.marker])  # [한국어] 사용자가 -m을 지정한 경우 해당 마커 표현식을 전달
    elif not args.slow:
        # Exclude slow tests by default
        # [한국어] --slow 미지정이고 -m도 미지정인 경우 @pytest.mark.slow 테스트를 기본 제외
        # 이유: slow 테스트는 실제 모델 로드나 대규모 연산을 포함해 수 분 이상 소요될 수 있음
        cmd.extend(["-m", "not slow"])

    # Add coverage
    # [한국어] --coverage 지정 시 pytest-cov 플러그인 인수를 추가:
    #   --cov=minivllm: minivllm 패키지만 커버리지 측정 대상으로 지정
    #   --cov-report=html: htmlcov/ 디렉토리에 HTML 리포트 생성
    #   --cov-report=term-missing: 터미널에 미커버 라인 번호 출력
    if args.coverage:
        cmd.extend(["--cov=minivllm", "--cov-report=html", "--cov-report=term-missing"])

    # Add failed tests
    # [한국어] --lf (last-failed): pytest가 .pytest_cache에 저장한 이전 실패 목록을 재실행
    if args.failed:
        cmd.append("--lf")

    # Add JUnit report
    # [한국어] --junit-xml: CI 시스템이 파싱하는 JUnit XML 포맷 리포트를 test_results.xml에 저장
    if args.junit:
        cmd.append("--junit-xml=test_results.xml")

    # Add specific tests or default to tests directory
    # [한국어] 특정 파일/디렉토리가 지정된 경우 그것만 실행, 아니면 이 스크립트가 위치한 tests/ 디렉토리 전체 실행
    if args.tests:
        cmd.extend(args.tests)  # [한국어] 사용자가 지정한 파일/디렉토리 목록을 그대로 추가
    else:
        tests_dir = Path(__file__).parent  # [한국어] 이 스크립트(run_tests.py)의 부모 = tests/ 디렉토리
        cmd.append(str(tests_dir))  # [한국어] Path 객체를 문자열로 변환하여 pytest 인수로 전달

    # Run pytest
    # [한국어] subprocess.call()로 pytest를 별도 프로세스로 실행하고 종료 코드를 반환한다.
    # subprocess.call()은 프로세스가 완료될 때까지 블로킹하며, 종료 코드(int)를 반환한다.
    # 0: 모든 테스트 통과, 1: 일부 실패, 2: 실행 오류, 3: 인터럽트, 4: 사용법 오류, 5: 테스트 없음
    return subprocess.call(cmd)


if __name__ == "__main__":
    # [한국어] python run_tests.py로 직접 실행될 때 진입점.
    # main()의 반환값(pytest 종료 코드)을 sys.exit()에 전달하여 셸이 $?로 성공/실패를 판정할 수 있게 함.
    # CI/CD 파이프라인(GitHub Actions, Jenkins 등)은 이 종료 코드로 빌드 성공 여부를 결정한다.
    sys.exit(main())
