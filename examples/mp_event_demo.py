"""Multiprocessing Event synchronization demo.

Shows how to use multiprocessing.Event for graceful shutdown of worker
processes, which is the same pattern used in mini-vLLM's tensor parallel
workers.

Usage:
    python examples/mp_event_demo.py
"""

# [한국어 설명] multiprocessing.Event 기반 worker 제어 데모 (examples/mp_event_demo.py)
#
# === 파일의 역할 ===
# 이 파일은 Python의 multiprocessing.Event를 사용해 메인 프로세스가
# worker 프로세스에게 종료 신호를 보내는 패턴을 시연하는 최소 예제다.
# mini-vLLM의 Tensor Parallelism(텐서 병렬) 구현에서 Rank 0 프로세스가
# Rank 1..N-1 worker 프로세스에게 신호를 전달하는 동기화 구조와 동일한
# 메커니즘을 사용하므로, 이 패턴을 이해하면 TP worker 생명주기를 파악할 수 있다.
#
# === 전체 아키텍처에서의 위치 ===
# 실행 흐름: __main__ → stop_event 생성 → Process(target=worker) 시작
#   → main: time.sleep(3) → stop_event.set() → p.join() → 종료
# 이 파일은 mini-vLLM 엔진의 어떤 모듈도 임포트하지 않는 순수 Python 예제다.
# 참조: engine/model_runner.py의 TP worker 루프는 이 패턴을 실제로 사용한다.
# 실행 컨텍스트: 메인 프로세스(Rank 0 역할) + spawn된 worker 프로세스(Rank 1 역할).
#
# === 타 모듈과의 연결 ===
# 의존:
#   - multiprocessing.Event: OS 수준 세마포어 위에 구현된 프로세스 간 이벤트 객체.
#     내부적으로 공유 메모리(shared memory)와 세마포어를 사용해 프로세스 간 상태 공유.
#   - multiprocessing.Process: 새 프로세스를 spawn하는 표준 인터페이스.
# 관련 mini-vLLM 코드:
#   - engine/distributed_manager.py: TP worker 프로세스 spawn 및 이벤트 관리.
#   - engine/model_runner.py: worker의 ModelRunner.loop() — stop_event.is_set()
#     루프와 동일한 구조를 사용.
#
# === 주요 함수/구조체 요약 ===
# worker(stop_event): worker 프로세스 진입점. stop_event가 set될 때까지 반복 실행.
# __main__ 블록: 메인 프로세스 로직. Event 생성 → Process 시작 → 신호 전송 → join.

import multiprocessing  # [한국어] 프로세스 생성(Process), 프로세스 간 동기화(Event) 제공
import time             # [한국어] time.sleep()으로 메인 프로세스가 일정 시간 대기


# [한국어]
# worker - worker 프로세스의 진입점 함수. stop_event가 set될 때까지 루프를 돈다.
#
# @stop_event: multiprocessing.Event 인스턴스.
#   - is_set(): 메인 프로세스가 set()을 호출했는지 확인 (공유 메모리 읽기).
#   - wait(timeout): timeout 초 동안 이벤트가 set되길 기다린다.
#     이벤트가 set되면 즉시 반환 (time.sleep()과 달리 조기 깨어남 가능).
# @return: 없음. 루프 종료 후 프로세스가 자연 종료된다.
#
# 역할: mini-vLLM의 TP worker(ModelRunner.loop())의 단순화 버전.
# 실제 TP worker는 이 루프 대신 broadcast_data()로 추론 요청을 수신하고
# model.forward()를 실행하지만, 종료 신호 감지 메커니즘은 동일하다.
#
# 실행 컨텍스트: spawn된 별도 프로세스 (Rank 1..N-1 역할).
# 메인 프로세스와 공유 메모리를 통해 stop_event 상태를 공유한다.
#
# 왜 time.sleep() 대신 stop_event.wait(timeout)를 사용하는가:
#   time.sleep(1)은 1초 동안 무조건 대기 → 메인 프로세스가 신호를 보내도
#   sleep이 끝날 때까지 기다려야 한다. stop_event.wait(timeout=1)은
#   이벤트가 set되는 순간 즉시 반환하므로 응답 지연이 없다.
#
# 호출 체인:
#   multiprocessing.Process(target=worker) → worker(stop_event) → 루프 반복
def worker(stop_event):
    """Worker process that runs until the event is set."""
    print("Worker started...")  # [한국어] worker 프로세스 시작 알림
    while not stop_event.is_set():
        # [한국어] stop_event가 set되지 않은 동안 계속 반복.
        # is_set()은 공유 메모리의 플래그를 원자적으로 읽는다.
        print("Working... +1")  # [한국어] 실제 작업 수행 시뮬레이션 (mini-vLLM에서는 model.forward())
        # wait(timeout) is preferred over time.sleep() because it
        # responds immediately when the event is set
        stop_event.wait(timeout=1)
        # [한국어] 최대 1초 동안 stop_event가 set되길 대기한다.
        # 이벤트가 set되면 즉시 반환하고, timeout 내에 이벤트가 오지 않으면
        # 1초 후에 False를 반환해 다음 루프 반복으로 진행한다.
        # 이 패턴은 시스템 자원을 낭비하는 busy-waiting을 피하면서
        # 종료 신호에 즉각 반응할 수 있게 한다.

    print("Worker received stop signal, shutting down.")
    # [한국어] stop_event.is_set()이 True가 되어 while 루프를 탈출.
    # 종료 메시지 출력 후 함수 반환 → 프로세스 자연 종료.


if __name__ == "__main__":
    stop_event = multiprocessing.Event()
    # [한국어] 프로세스 간 공유 가능한 이벤트 객체 생성.
    # 내부적으로 OS 공유 메모리 세그먼트와 세마포어를 할당한다.
    # 초기 상태: not set (is_set() == False).

    p = multiprocessing.Process(target=worker, args=(stop_event,))
    # [한국어] worker 함수를 target으로 하는 새 프로세스 객체 생성.
    # args=(stop_event,): stop_event를 공유 메모리를 통해 자식 프로세스에 전달.
    # mini-vLLM에서는 DistributedManager가 이와 유사하게 worker 프로세스를 spawn한다.
    p.start()
    # [한국어] 자식 프로세스 시작 (fork 또는 spawn 방식, 플랫폼 기본값에 따름).
    # start() 직후 메인 프로세스와 자식 프로세스가 병렬로 실행된다.

    # Let the worker run for 3 seconds
    time.sleep(3)
    # [한국어] 메인 프로세스가 3초 동안 대기하며 worker가 작업을 수행하도록 허용.
    # 실제 mini-vLLM에서는 이 자리에 LLMEngine.step() 루프가 위치한다.

    print("Main process: sending stop signal")
    # [한국어] 종료 신호 전송 직전 알림 메시지
    stop_event.set()
    # [한국어] 이벤트를 set 상태로 변경 (공유 메모리 플래그 업데이트 + 세마포어 신호).
    # worker 프로세스의 stop_event.wait()가 즉시 반환하고,
    # 다음 is_set() 확인에서 True를 반환해 루프를 종료한다.

    p.join()
    # [한국어] 자식 프로세스(worker)가 완전히 종료될 때까지 메인 프로세스가 대기.
    # worker의 print("Worker received stop signal...") 출력 후 join() 반환.
    # 타임아웃 없이 무한 대기하므로, worker가 무한 루프에 빠지면 여기서 멈춘다.
    print("Main process: all workers stopped")
    # [한국어] 모든 worker 프로세스 종료 확인 메시지. 클린 셧다운 완료.
