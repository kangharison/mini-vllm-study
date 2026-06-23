# Multiprocessing 멀티프로세스 프로그래밍 가이드

> 이 문서는 [`multi-process.md`](multi-process.md)(원문, 중국어)의 한국어 번역본이다.
> 초심자를 위한 보충 설명은 `> 💡 초심자 노트:` 블록으로 표시했다.

> 💡 **초심자 노트:** 멀티프로세스(multiprocessing)는 하나의 프로그램이 여러 개의 독립된 프로세스(process)를 띄워 작업을 나눠 처리하는 방식이다. 파이썬에서 특히 중요한 이유는 **GIL(Global Interpreter Lock, 전역 인터프리터 락)** 때문인데, GIL은 한 프로세스 안에서 한 번에 하나의 스레드만 파이썬 바이트코드를 실행하도록 막는 잠금장치다. 즉 멀티스레드로는 CPU를 여러 코어에 걸쳐 진짜 병렬로 쓰기 어렵다. 반면 프로세스는 각자 독립된 파이썬 인터프리터(따라서 독립된 GIL)를 가지므로, 멀티프로세스로 띄우면 여러 CPU 코어를 진짜로 동시에 활용할 수 있다. mini-vLLM에서도 GPU마다 별도 worker 프로세스를 띄워 텐서 병렬(Tensor Parallelism)을 구현한다.

> 💡 **초심자 노트:** 프로세스들은 메모리가 서로 격리되어 있어서, 한 프로세스가 만든 변수를 다른 프로세스가 그냥 들여다볼 수 없다. 그래서 프로세스끼리 신호를 주고받거나 데이터를 넘기려면 **프로세스 간 통신(IPC, Inter-Process Communication)** 메커니즘이 필요하다. 이 문서가 다루는 `Event`(신호 전달)와 `Shared Memory`(데이터 공유)가 바로 대표적인 IPC 수단이다.

## Multiprocessing의 Event 이벤트 동기화 원시 자료형(synchronization primitive)


파이썬의 `multiprocessing` 모듈에서 `Event`(이벤트)는 매우 기초적이면서도 중요한 **프로세스 간 동기화 원시 자료형(inter-process synchronization primitive)**이다.

이것을 **프로세스를 넘나드는 "신호등" 또는 "출발 신호용 총"**이라고 상상하면 된다.

### 1. `Event`를 어떻게 직관적으로 이해할까?

멀티프로세스 프로그래밍에서 프로세스들은 서로 격리되어 있다(각자 독립된 메모리 공간을 가진다). 만약 프로세스 A가 프로세스 B에게 "이봐, 아직 어떤 조건이 충족되지 않았으니 잠깐 멈춰 있어. 내가 준비되면 그때 계속해"라고 알려주고 싶다면, 일종의 동기화 메커니즘이 필요하다.

`Event`는 바로 그런 단순한 **상태 플래그(Flag)**다.

* **본질:** 내부적으로 불리언 값(True 또는 False)을 하나 유지한다.
* **초기 상태:** 기본값은 `False`다(빨간불 / 대문이 닫힌 상태).
* **상호작용 방식:**
* **`wait()`**: 즉 "빨간불 기다리기". 플래그가 `False`라면, 이 메서드를 호출한 프로세스는 **차단(block)**된다(여기서 멈춰 더 진행하지 않는다). 초록불로 바뀔 때까지 대기한다.
* **`set()`**: 즉 "초록불로 바꾸기". 플래그를 `True`로 설정한다. 이때 `wait()` 중이던 모든 프로세스가 순식간에 깨어나 실행을 이어간다.
* **`clear()`**: 즉 "빨간불로 바꾸기". 플래그를 다시 `False`로 초기화한다.
* **`is_set()`**: 지금이 빨간불인지 초록불인지 그냥 한 번 들여다볼 뿐이다(True/False 반환). 차단되지 않는다.



### 2. 핵심 메서드 상세

| 메서드                           | 설명                                                                                                                                        |
| ------------------------------ | ------------------------------------------------------------------------------------------------------------------------------------------- |
| **`event.wait(timeout=None)`** | **가장 핵심적인 메서드**. `Event` 내부 플래그가 `False`라면, 프로그램은 여기까지 와서 멈춘다(차단). `True`로 바뀌거나 `timeout` 시간에 도달해야 비로소 계속 진행한다. |
| **`event.set()`**              | 내부 플래그를 `True`로 설정한다. `wait()` 중이던 모든 프로세스를 **깨운다**.                                                                   |
| **`event.clear()`**            | 내부 플래그를 `False`로 설정한다. 이후의 `wait()` 호출은 다시 차단된다.                                                                    |
| **`event.is_set()`**           | 현재가 `True`인지 검사한다. 보통 루프 판정에 쓰인다.                                                                                        |


### 3. 사용 방법: 코드 예제

#### 시나리오 1: 출발 신호총 모드(메인 프로세스가 자식 프로세스의 시작을 제어)

이 예제에서 자식 프로세스는 시작된 뒤 곧바로 일하지 않고, 메인 프로세스의 "지시"를 기다린다.

```python
import multiprocessing
import time

def runner(name, event):
    print(f"{name} 출발선에서 준비 중...")
    # 프로세스가 여기서 차단되어, event가 set 될 때까지 대기한다
    event.wait()
    print(f"탕! {name} 출발!")

if __name__ == "__main__":
    # Event 객체를 하나 생성한다
    start_event = multiprocessing.Event()

    # 자식 프로세스 두 개를 시작한다
    p1 = multiprocessing.Process(target=runner, args=("선수A", start_event))
    p2 = multiprocessing.Process(target=runner, args=("선수B", start_event))

    p1.start()
    p2.start()

    print("메인 프로세스: 트랙을 점검 중...")
    time.sleep(2) # 준비 작업을 시뮬레이션

    print("메인 프로세스: 출발!")
    # Event를 True로 설정하여, 대기 중인 모든 자식 프로세스를 순식간에 깨운다
    start_event.set()

    p1.join()
    p2.join()

```

> 💡 **초심자 노트:** 위 코드의 `if __name__ == "__main__":` 가드는 파이썬 멀티프로세싱에서 매우 중요하다. 윈도우나 macOS의 기본 방식인 **spawn** 방식에서는 자식 프로세스가 부모의 메모리를 복제하는 대신, 메인 모듈을 처음부터 다시 `import`해서 새 인터프리터를 띄운다. 이때 이 가드가 없으면 자식이 다시 `Process(...).start()`를 실행해 프로세스가 무한히 늘어난다. 그래서 "프로세스 생성 코드는 반드시 이 가드 안에 둔다"는 규칙이 생긴다.

#### 시나리오 2: 우아한 종료(종료 신호로 사용)

이것은 `Event`의 가장 흔한 용도 중 하나다. 메인 프로세스가, 계속 루프를 돌고 있는 자식 프로세스에게 "이제 퇴근할 시간이야"라고 알려주는 것이다.

```python
import multiprocessing
import time

def worker(stop_event):
    print("작업자가 열심히 벽돌을 나르는 중...")
    # event가 set 되지 않은 동안에는 계속 일한다
    while not stop_event.is_set():
        print("벽돌 나르는 중... +1")
        # 작업 소요 시간을 시뮬레이션하면서, 매초 한 번씩 검사한다
        # 여기서 time.sleep 보다 wait(timeout)을 쓰는 게 더 낫다.
        # sleep 도중에 종료 신호를 받으면 wait는 즉시 반응하므로,
        # sleep이 끝날 때까지 기다릴 필요가 없기 때문이다
        stop_event.wait(timeout=1)

    print("작업자가 퇴근 신호를 받고, 현장을 정리하고, 프로세스를 종료한다.")

if __name__ == "__main__":
    stop_event = multiprocessing.Event()

    p = multiprocessing.Process(target=worker, args=(stop_event,))
    p.start()

    # 작업자를 3초간 일하게 한다
    time.sleep(3)

    print("메인 프로세스: 작업자에게 퇴근을 통지(event.set())")
    stop_event.set()

    p.join()
    print("메인 프로세스: 모든 작업 종료")
```


### 4. 핵심 주의사항

1. **데이터를 전달하는 용도가 아니다**: `Event`는 단순한 "예/아니오" 신호만 전달할 수 있다. 복잡한 데이터(리스트, 객체 등)를 전달해야 한다면 `Queue`나 `Pipe`를 사용하라.
2. **일회성 vs 반복 사용**: `Event`는 `set()`된 후 누군가 `clear()`를 호출하기 전까지 계속 `True`를 유지한다. 반복 사용이 필요하다면(예: 빨간불 -> 초록불 -> 빨간불) 적절한 시점에 `clear()`를 호출하는 것을 잊지 말라. 그렇지 않으면 `wait()`이 작동하지 않는다(계속 초록불이기 때문이다).
3. **다대다(多對多) 통신**: 하나의 `Event`를 여러 프로세스가 동시에 `wait()`할 수 있다. 일단 `set()`되면 대기 중이던 **모든** 프로세스가 깨어난다(브로드캐스트 메커니즘).

### 요약

* **이해:** 프로세스 간의 신호등이다.
* **용도:**
  * 1.  시작 순서 제어(내가 준비될 때까지 기다려).
  * 2.  우아한 종료 제어(자식 프로세스에게 루프를 끝내라고 통지).




## Multiprocessing의 공유 메모리(Shared Memory)


`multiprocessing.shared_memory`(파이썬 3.8+에서 도입)는 파이썬 멀티프로세스 프로그래밍에서 성능을 끌어올리는 **비장의 무기**다. 특히 대량의 데이터(이미지, 행렬, NumPy 배열 등)를 다룰 때 그렇다.

### 1. 공유 메모리(Shared Memory)를 어떻게 직관적으로 이해할까?

#### 전통적인 멀티프로세스(Queue/Pipe) —— "팩스기 모드"

보통 프로세스 A가 큰 파일을 프로세스 B에게 넘기려면, 파일을 한 부 복사해서 파이프(pipe)를 통해 전달하고, 프로세스 B가 다시 그것을 수신해야 한다.

* **단점:** **데이터 복사**(직렬화(serialization)/역직렬화(deserialization))가 발생한다. 1GB짜리 NumPy 배열이 있다면 한 번 전달할 때마다 1GB를 복사해야 하므로, 매우 느리고 메모리도 많이 잡아먹는다.

> 💡 **초심자 노트:** **직렬화(serialization)**란 메모리 속 객체(배열, 리스트 등)를 프로세스 사이로 전송하거나 파일로 저장할 수 있도록 일렬의 바이트 스트림으로 변환하는 작업이다. 파이썬에서는 보통 `pickle`이 이 일을 한다. **역직렬화**는 그 반대로, 받은 바이트를 다시 원래 객체로 복원하는 것이다. Queue/Pipe로 데이터를 주고받을 때는 매번 이 직렬화→전송→역직렬화 과정을 거치므로, 데이터가 클수록 비용이 커진다. 공유 메모리는 이 복사 자체를 없애서 빠른 것이다.

#### 공유 메모리 —— "공용 화이트보드 모드"

프로세스 A가 특별한 메모리 영역(공용 화이트보드)을 신청하고, 그 이름을 벽에 붙여 놓는다. 프로세스 B는 그 이름만 알면 이 화이트보드를 직접 볼 수 있다.

* **장점:** **Zero-copy(무복사)**. 프로세스 A가 화이트보드에 글을 쓰면, 프로세스 B가 즉시 그것을 볼 수 있다. 데이터를 복사할 필요가 없다.
* **본질:** 한 덩어리의 물리 메모리(physical memory)를 여러 프로세스의 가상 주소 공간(virtual address space)에 직접 매핑(mapping)하는 것이다.

> 💡 **초심자 노트:** 공유 메모리(shared memory)와 파이프(pipe)의 차이를 비유하면, 파이프는 "편지를 복사해서 우편으로 부치는 것"이고 공유 메모리는 "둘이 같은 칠판 앞에 서서 함께 보는 것"이다. 파이프/큐는 안전하고 쓰기 쉽지만 데이터 복사 비용이 있고, 공유 메모리는 복사가 없어 빠르지만 누가 언제 쓰고 읽는지를 직접 조율(잠금)해야 한다. 그래서 LLM 추론처럼 GB급 텐서를 프로세스 간에 넘겨야 하는 경우엔 공유 메모리가 거의 필수다.

### 2. 사용 단계(생명주기)

공유 메모리를 사용하는 것은 `Event`나 `Queue`보다 복잡하며, **생명주기**를 엄격히 지켜야 한다. 그렇지 않으면 메모리 누수(memory leak)가 발생한다.

1. **생성(Create)**: 지정한 크기의 메모리를 신청하고, 이름을 하나 설정한다.
2. **연결(Attach)**: 다른 프로세스가 이름을 통해 이 메모리를 찾아 접속한다.
3. **읽기/쓰기(Read/Write)**: `buffer`를 통해 이진(binary) 데이터를 직접 조작한다(보통 NumPy와 함께 쓴다).
4. **닫기(Close)**: 각 프로세스는 다 쓰고 나면 연결을 "닫아야" 한다("나는 더 이상 쓰지 않는다"는 의미).
5. **해제(Unlink)**: **이것이 가장 핵심적인 단계다!** **모든** 프로세스가 다 쓰고 나면, **어느 한 프로세스**(보통 메인 프로세스)가 반드시 이 메모리를 파괴해야 한다. 파괴하지 않으면 이 메모리는 컴퓨터를 재부팅할 때까지 계속 시스템 자원을 점유한다.



### 3. 코드 예제

#### 시나리오 1: 기본 사용법(바이트 읽기/쓰기)

```python
from multiprocessing import Process
from multiprocessing.shared_memory import SharedMemory
import time

def worker(shm_name):
    # 2. 자식 프로세스 연결: 이름을 통해 기존 공유 메모리에 접속
    existing_shm = SharedMemory(name=shm_name)

    # buffer를 통해 데이터를 읽음 (memoryview)
    # 주의: buffer 안의 데이터는 이진(binary) bytes다
    data = existing_shm.buf[:5]
    print(f"자식 프로세스가 읽음: {bytes(data).decode('utf-8')}")

    # 데이터 수정
    existing_shm.buf[:5] = b'World'

    # 4. 자식 프로세스가 연결을 닫음
    existing_shm.close()

if __name__ == "__main__":
    # 1. 메인 프로세스 생성: 10바이트의 메모리를 할당
    shm = SharedMemory(create=True, size=10)

    # 초기화로 데이터를 좀 써 넣음
    shm.buf[:5] = b'Hello'

    print(f"메인 프로세스 쓰기: Hello")

    p = Process(target=worker, args=(shm.name,))
    p.start()
    p.join()

    # 자식 프로세스가 수정한 후의 데이터를 읽음
    print(f"메인 프로세스 재읽기: {bytes(shm.buf[:5]).decode('utf-8')}")

    # 4. 메인 프로세스가 연결을 닫음
    shm.close()

    # 5. 메모리 파괴 (매우 중요!)
    shm.unlink()

```



#### 시나리오 2: 심화 사용법(NumPy와 함께 대형 행렬을 효율적으로 처리)

이것이 공유 메모리의 가장 핵심적인 용도다. AI나 데이터 분석을 한다면 이 패턴은 매우 유용하다.

```python
import numpy as np
from multiprocessing import Process
from multiprocessing.shared_memory import SharedMemory
import time

def modify_array(shm_name, shape, dtype):
    # 공유 메모리에 연결
    existing_shm = SharedMemory(name=shm_name)

    # **핵심 단계**: 공유 메모리의 buffer를 NumPy 배열로 감싼다
    # 여기서는 copy가 필요 없고, 원본 메모리 위에서 직접 조작한다
    np_array = np.ndarray(shape, dtype=dtype, buffer=existing_shm.buf)

    print(f"자식 프로세스: 배열 수정 시작...")
    # 배열을 직접 수정하면, 메인 프로세스가 즉시 변화를 본다
    np_array[:] = np_array + 100

    existing_shm.close()

if __name__ == "__main__":
    # 비교적 큰 배열을 생성 (예: 10개 원소)
    data = np.array([0, 1, 2, 3, 4, 5, 6, 7, 8, 9], dtype=np.int64)

    # 1. 공유 메모리 생성
    # nbytes는 배열이 차지하는 바이트 수다
    shm = SharedMemory(create=True, size=data.nbytes)

    # 2. 공유 메모리에 기반한 NumPy 배열을 생성
    shm_array = np.ndarray(data.shape, dtype=data.dtype, buffer=shm.buf)

    # 원본 데이터를 안으로 복사해 넣음
    shm_array[:] = data[:]

    print(f"메인 프로세스: 원본 데이터 {shm_array}")

    # 자식 프로세스를 시작하면서 메모리 이름, 형상(shape), 타입(dtype)을 전달
    p = Process(target=modify_array, args=(shm.name, data.shape, data.dtype))
    p.start()
    p.join()

    print(f"메인 프로세스: 자식 프로세스 종료 후의 데이터 {shm_array}")

    shm.close()
    shm.unlink()

```



### 4. 핵심 주의사항(함정 회피 가이드)

1. **자원 누수 위험(Resource Leak)**:
`unlink()` 호출을 잊거나, 프로그램이 도중에 크래시되어 `unlink()`까지 도달하지 못하면, 이 메모리는 운영체제에 계속 남는다(리눅스에서는 보통 `/dev/shm` 디렉터리에서 볼 수 있다).
* *해결책:* 가능한 한 `try...finally` 블록을 사용해 `unlink()`가 반드시 실행되도록 보장하라.


2. **데이터 경쟁(Race Condition)**:
공유 메모리는 잠금(lock) 메커니즘을 **포함하지 않는다**. 프로세스 A가 배열의 1번 위치에 쓰는 동안 프로세스 B도 동시에 1번 위치에 쓴다면, 데이터가 엉망이 된다.
* *해결책:* 반드시 `multiprocessing.Lock`이나 `Event`와 함께 사용해 접근 순서를 제어해야 한다.


3. **기본 타입 제한**:
`SharedMemory`가 다루는 것은 저수준의 `bytes`다. **고정 크기**의 연속된 메모리 블록(NumPy 배열 등)을 다루는 데 가장 적합하다. 만약 복잡한 파이썬 객체(리스트, 딕셔너리 등)를 공유하고 싶다면, `SharedMemory`를 쓰는 것은 매우 고통스럽다(직렬화를 직접 처리해야 한다). 이럴 때는 `multiprocessing.Manager`(느리지만 편리하다)를 사용하는 것을 권장한다.

### 요약

| 특성         | Queue / Pipe            | Shared Memory           |
| ------------ | ----------------------- | ----------------------- |
| **원리**     | 데이터 복사 (Pickle)    | 동일한 물리 메모리 매핑 |
| **속도**     | 느림 (데이터양 증가에 따라 느려짐) | **매우 빠름** (무복사)  |
| **적용 시나리오** | 명령 전달, 작은 데이터, 메시지 | 이미지 처리, 대형 행렬 계산 |
| **안전성**   | 프로세스 안전 (잠금 내장) | **안전하지 않음** (수동 잠금 필요) |
| **사용 편의성** | 단순                    | 복잡 (생명주기 관리 필요) |

**다음 단계 제안:**
이제 "동기화 신호"(`Event`)와 "고성능 데이터 공유"(`SharedMemory`)를 이해했으니, 만약 **여러 개**의 자식 프로세스가 동시에 작업을 실행하고 결과를 취합해야 한다면, `Process`의 시작과 정지를 직접 관리하고 싶지 않을 것이다. 이럴 때는 **프로세스 풀(`multiprocessing.Pool`)**이 가장 효율적인 도구다. `Pool`의 사용법을 알아보겠는가?
