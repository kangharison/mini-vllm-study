# `mini`-vLLM: 경량 대규모 언어 모델 추론 엔진

> 이 문서는 [`introduction_minivllm.md`](introduction_minivllm.md)(원문, 중국어)의 한국어 번역본이다.
> 초심자를 위한 보충 설명은 `> 💡 초심자 노트:` 블록으로 표시했다.

## 목차

- [1. 저장소 개요](#1-저장소-개요)
  - [1.1 프로젝트 배경과 위상](#11-프로젝트-배경과-위상)
  - [1.2 핵심 기능](#12-핵심-기능)
  - [1.3 프로젝트 정보](#13-프로젝트-정보)
  - [1.4 의존 환경](#14-의존-환경)
  - [1.5 설치 단계](#15-설치-단계)
  - [1.6 저장소 디렉토리 구조](#16-저장소-디렉토리-구조)
- [2. 핵심 흐름과 최적화 기술](#2-핵심-흐름과-최적화-기술)
  - [2.1 추론 흐름 개요](#21-추론-흐름-개요)
  - [2.2 핵심 최적화 기술](#22-핵심-최적화-기술)
- [3. 코드 파일 상세 설명](#3-코드-파일-상세-설명)
  - [3.1 진입점과 설정](#31-진입점과-설정)
  - [3.2 엔진 핵심 모듈 (engine/)](#32-엔진-핵심-모듈-engine)
  - [3.3 모델 구현 (models/)](#33-모델-구현-models)
  - [3.4 신경망 레이어 (models/layers/)](#34-신경망-레이어-modelslayers)
  - [3.5 샘플링 모듈 (sampling/)](#35-샘플링-모듈-sampling)
  - [3.6 유틸 모듈 (utils/)](#36-유틸-모듈-utils)
- [4. 코드 로직 흐름](#4-코드-로직-흐름)
  - [4.1 초기화 흐름](#41-초기화-흐름)
  - [4.2 생성 흐름](#42-생성-흐름)
  - [4.3 텐서 병렬 흐름](#43-텐서-병렬-흐름)
  - [4.4 접두사 캐시 작업 흐름](#44-접두사-캐시-작업-흐름)
- [5. 사용 가이드](#5-사용-가이드)
  - [5.1 기본 사용법](#51-기본-사용법)
  - [5.2 고급 설정](#52-고급-설정)
  - [5.3 다중 디바이스 지원](#53-다중-디바이스-지원)
  - [5.4 파라미터 튜닝 권장사항](#54-파라미터-튜닝-권장사항)
  - [5.5 문제 해결](#55-문제-해결)
- [6. 라이선스와 감사의 말](#6-라이선스와-감사의-말)

---

## 1. 저장소 개요

### 1.1 프로젝트 배경과 위상

mini-vLLM은 **밑바닥부터(from scratch) 구축한 경량 대규모 언어 모델(LLM) 추론 엔진**으로, vLLM에서 영감을 받았다. 주류 추론 엔진과 비등한 성능을 유지하면서도, 특히 **코드의 가독성과 이해 용이성**을 중시한다.

**해결하려는 핵심 고충(pain point)**:

| 고충 | 설명 |
|------|------|
| 코드 복잡 | 주류 프레임워크는 극한의 성능을 추구하다 보니 구조가 복잡하고 의존성이 많다 |
| 높은 학습 장벽 | 초보자가 내부 원리를 이해하려면 많은 시간이 필요하다 |
| 커스터마이징 어려움 | 코드 복잡도가 높아 필요에 맞게 수정하기 불편하다 |
| 큰 자원 소비 | 배포·실행에 많은 연산 자원이 필요하다 |

**적용 시나리오**: 추론 원리 학습, 빠른 프로토타입 개발, 경량 배포, 연구 실험, 2차 개발 커스터마이징.

### 1.2 핵심 기능

**고성능 추론**

- **CUDA Graph**: decode 단계의 GPU 연산을 계산 그래프로 녹화(record)하여 스케줄링 오버헤드를 줄인다
- **스마트 배치(batching)**: 2단계 스케줄링(Prefill + Decode), 동적 시퀀스 길이 인식
- **KV 캐시**: 블록식 관리 + xxhash 접두사 캐시로 메모리 점유와 중복 계산을 줄인다

> 💡 **초심자 노트:** LLM은 토큰을 하나씩 생성할 때마다 어텐션을 위해 이전 모든 토큰의 Key/Value 벡터가 필요하다. 이를 매번 다시 계산하면 비용이 폭발하므로, 계산해 둔 K/V를 메모리에 저장해 두는 것이 **KV 캐시(Key-Value Cache)**다. 추론에서 메모리 대부분을 차지하는 것이 바로 이 캐시다.

**선진 아키텍처**

- **다중 디바이스**: CUDA, NPU, XPU, MPS, MLU, MUSA
- **텐서 병렬(Tensor Parallelism)**: 1-8 GPU 분산 추론 (NCCL/HCCL/Gloo 백엔드)
- **FlashAttention**: 고성능 어텐션 계산, 가변 길이 시퀀스 지원

**유연한 설정**

- 디바이스 메모리 사용률 10%-100% 조정 가능
- KV 캐시 블록 크기와 개수 설정 가능
- 풍부한 샘플링 파라미터 (temperature / top-p / top-k / min-p)

### 1.3 프로젝트 정보

| 속성 | 값 |
|------|-----|
| 언어 | Python 3.10–3.12 |
| 핵심 코드 | ~9,100행 / 41개 Python 파일 |
| 핵심 의존성 | torch, transformers, safetensors, xxhash |
| 라이선스 | Apache 2.0 |
| 지원 모델 | Qwen2, Qwen3, OPT |

### 1.4 의존 환경

```
torch>=2.2.0            # 딥러닝 프레임워크
transformers>=4.37.0    # HuggingFace 모델 로딩
safetensors>=0.4.0      # 가중치 파일 형식
xxhash                  # 접두사 캐시 해시
colorama                # 터미널 컬러 출력
numpy<2                 # 수치 계산
tqdm>=4.62.0            # 진행 표시줄

# 선택 (CUDA)
flash-attn>=2.6.0       # 고성능 어텐션
triton>=2.3.0           # GPU 커널 컴파일

# 선택 (NPU)
torch-npu>=2.2.0        # 화웨이 어센드(Ascend) 지원
```

### 1.5 설치 단계

```bash
git clone https://github.com/jianzhnie/mini-vllm.git
cd mini-vllm

pip install -e .              # 기본 설치
pip install -e ".[cuda]"      # CUDA 최적화 버전
pip install -e ".[npu]"       # NPU 버전
pip install -e ".[dev]"       # 개발 의존성 (pytest, ruff, black, mypy)

# 검증
python -c "import minivllm; print('OK')"
```

### 1.6 저장소 디렉토리 구조

```
mini-vllm/
├── minivllm/                       # 핵심 패키지
│   ├── __init__.py                 # 핵심 클래스 export
│   ├── llm.py                      # LLM 사용자 인터페이스
│   ├── config.py                   # Config 설정 클래스
│   ├── sampling_params.py          # SamplingParams 샘플링 파라미터
│   ├── engine/                     # 엔진 핵심
│   │   ├── llm_engine.py           # LLMEngine 오케스트레이터
│   │   ├── scheduler.py            # 2단계 스케줄러
│   │   ├── block_manager.py        # KV 캐시 블록 관리
│   │   ├── model_runner.py         # 모델 러너 (최상위 조율)
│   │   ├── inference_executor.py   # 추론 실행 (KV 할당/CUDA Graph/샘플링)
│   │   ├── distributed_manager.py  # 멀티프로세스 통신 조율
│   │   └── sequence.py             # 시퀀스 상태
│   ├── models/                     # 모델 구현
│   │   ├── __init__.py             # 모델 클래스와 팩토리 함수 export
│   │   ├── registry.py             # 모델 레지스트리 + 팩토리 함수
│   │   ├── manager.py              # 모델 로딩과 생명주기 관리
│   │   ├── qwen_base.py            # Qwen 시리즈 공유 기반 클래스
│   │   ├── qwen2.py                # Qwen2ForCausalLM
│   │   ├── qwen3.py                # Qwen3ForCausalLM
│   │   ├── opt.py                  # OPTForCausalLM
│   │   └── layers/                 # 신경망 레이어
│   │       ├── attention.py        # FlashAttention + 폴백(fallback) 구현
│   │       ├── attention_backend.py # 어텐션 백엔드 추상화
│   │       ├── rotary_embedding.py  # RoPE 회전 위치 인코딩
│   │       ├── linear.py           # 텐서 병렬 선형 레이어
│   │       ├── layernorm.py        # RMSNorm
│   │       ├── activation.py       # SiLU + Mul
│   │       ├── embed_head.py       # 병렬 Embedding / LM Head
│   │       └── npu_flash_attention.py # NPU 전용 어텐션
│   ├── sampling/                   # 샘플링 모듈
│   │   ├── sampler.py              # 통합 샘플러
│   │   ├── functional.py           # 무상태(stateless) 샘플링 연산 (torch.compile)
│   │   ├── config.py               # 내부 샘플링 설정
│   │   └── mirostat.py             # Mirostat 샘플러
│   └── utils/                      # 유틸 함수
│       ├── device.py               # 다중 디바이스 추상화
│       ├── context.py              # 추론 컨텍스트 (contextvars)
│       ├── loader.py               # 가중치 로딩 (safetensors + .bin)
│       ├── memory_pool.py          # 메모리 풀 관리
│       ├── random_utils.py         # 라이브러리 간 랜덤 시드 설정
│       ├── logger_utils.py         # 분산 인식 로깅
│       └── example_utils.py        # 예제 보조 함수
├── tests/                          # 테스트 디렉토리
├── examples/                       # 예제 코드
├── .github/workflows/              # CI (pytests.yml + code-quality.yml)
└── pyproject.toml                  # 프로젝트 설정
```

---

## 2. 핵심 흐름과 최적화 기술

### 2.1 추론 흐름 개요

추론은 여섯 단계로 나뉜다:

```
초기화 → 요청 처리 → 스케줄링 → 추론 → 샘플링 → 출력
```

1. **초기화**: 모델 가중치 로딩 → KV 캐시 할당 → CUDA Graph 캡처 → 분산 초기화
2. **요청 처리**: 요청 수신 → tokenize → Sequence 생성 → 대기 큐 투입
3. **스케줄링**:
   - **Prefill**: 프롬프트(prompt)를 최초 처리하여 KV 캐시를 채운다
   - **Decode**: 토큰 단위로 생성하며 기존 KV 캐시를 재사용한다
4. **추론**: 순전파(forward)를 실행하여 logits를 계산한다
5. **샘플링**: penalties → temperature → top-k → top-p → min-p → multinomial
6. **출력**: 토큰 디코드 → 결과 반환 → 자원 해제

> 💡 **초심자 노트:** LLM 추론이 Prefill과 Decode 두 단계로 나뉘는 이유는 연산 특성이 다르기 때문이다. **Prefill(전처리 채우기)** 은 입력 프롬프트의 모든 토큰을 한 번에 병렬로 처리해 KV 캐시를 채우는 단계로, 연산량이 많고 GPU를 가득 채운다. **Decode(디코드)** 는 그 뒤로 토큰을 하나씩 생성하는 단계로, 매 스텝마다 단 1개의 토큰만 계산하고 캐시된 K/V를 재사용한다. 그래서 Decode는 연산보다 메모리 접근이 병목이 되며, CUDA Graph 같은 최적화가 특히 효과적이다.

### 2.2 핵심 최적화 기술

#### 접두사 캐시 (Prefix Caching)

여러 요청이 동일한 접두사(prefix)를 공유할 때, 이미 계산된 KV 캐시 블록을 재사용한다:

- 각 블록마다 xxhash 해시값을 계산하여 `hash → block_id` 매핑을 만든다
- 새 요청은 접두사 해시를 매칭하여 중복 계산을 건너뛴다
- 참조 카운트(reference count)로 블록 생명주기를 관리하여 안전하게 공유·회수한다

> 💡 **초심자 노트:** 챗봇에서 동일한 시스템 프롬프트가 모든 대화 앞에 붙는 경우를 떠올리면 된다. 그 공통 부분의 K/V는 한 번만 계산해 두면 여러 요청이 함께 쓸 수 있다. xxhash는 빠른 비암호화 해시 함수로, 블록의 토큰 시퀀스를 지문(fingerprint)처럼 만들어 "이 접두사를 이미 계산한 적 있는가"를 빠르게 조회하는 데 쓰인다.

#### 블록식 KV 캐시 (Block-wise KV Cache)

- 고정 크기 블록 (기본 64 토큰, 반드시 64의 배수여야 함)
- 각 시퀀스는 블록 테이블(block_table)을 유지하며 동적으로 할당/해제한다
- 메모리 단편화를 줄이고 가변 길이 시퀀스를 지원한다

> 💡 **초심자 노트:** 이것이 vLLM의 핵심 아이디어인 **PagedAttention**이다. 운영체제(OS)의 가상 메모리 페이징에 비유하면 이해하기 쉽다. OS가 메모리를 연속으로 통째로 주는 대신 고정 크기 "페이지"로 쪼개 흩어진 물리 메모리에 매핑하듯, KV 캐시도 연속 공간을 통째로 예약하지 않고 작은 "블록"으로 쪼갠다. block_table은 OS의 페이지 테이블에 해당하여, 논리적으로 연속인 시퀀스를 물리적으로 흩어진 블록들에 매핑한다. 덕분에 메모리 낭비(단편화)가 사라지고 가변 길이 시퀀스를 효율적으로 담을 수 있다.

#### 텐서 병렬 (Tensor Parallelism)

- 모델 가중치를 열/행 방향으로 여러 GPU에 분할한다
- ColumnParallelLinear: 출력 샤딩(sharding)
- RowParallelLinear: 입력 샤딩 + all-reduce 집계
- 1-8 GPU를 지원하여 단일 카드의 메모리 한계를 돌파한다

> 💡 **초심자 노트:** 거대한 행렬 곱 `Y = X·W`를 한 GPU가 다 못 할 때, 가중치 W를 여러 GPU에 쪼개는 것이 텐서 병렬이다. **열 분할(Column Parallel)** 은 W를 세로로 잘라 각 GPU가 출력의 일부 열만 계산한다(결과를 이어 붙이면 됨). **행 분할(Row Parallel)** 은 W를 가로로 잘라 각 GPU가 부분합을 계산하고, 마지막에 **all-reduce**(모든 GPU의 부분합을 더해 동기화)로 합친다. 트랜스포머에서는 QKV/gate-up 투영은 열 분할, 출력/down 투영은 행 분할로 짝지어, 중간 통신 없이 한 번의 all-reduce로 레이어를 끝내도록 설계한다.

#### CUDA Graph 최적화

- decode 단계의 GPU 연산을 정적 계산 그래프로 캡처한다
- batch size [1, 2, 4, 8, 16, 32, ..., max_num_seqs]에 대해 미리 녹화한다
- 재생(replay) 시 CPU 스케줄링 오버헤드를 건너뛰며, `enforce_eager=True`로 비활성화할 수 있다

> 💡 **초심자 노트:** Decode는 토큰 1개를 만들 때마다 수백 개의 작은 GPU 커널을 실행한다. 이때 CPU가 커널을 하나하나 GPU에 제출(launch)하는 비용이 정작 GPU 계산 시간보다 클 수 있다. **CUDA Graph**는 이 커널 실행 순서를 한 번 "녹화"해 하나의 그래프로 묶어 두고, 이후에는 통째로 "재생"한다. 즉 CPU가 매번 커널을 일일이 제출하는 오버헤드를 제거한다. 단 그래프는 입력 형상이 고정돼야 하므로 자주 쓰이는 배치 크기마다 미리 캡처해 둔다.

#### FlashAttention

- 어텐션 행렬을 블록 단위로 계산하여 메모리 접근을 최적화한다
- `flash_attn_varlen_func`(Prefill)와 `flash_attn_with_kvcache`(Decode)를 지원한다
- 자동으로 PyTorch SDPA로 폴백(fallback)한다

> 💡 **초심자 노트:** 일반적인 어텐션은 전체 어텐션 행렬(시퀀스 길이 × 시퀀스 길이)을 GPU의 느린 HBM 메모리에 통째로 만들어 두는데, 길이가 길어지면 메모리와 대역폭이 폭증한다. **FlashAttention**의 핵심 아이디어는 이 거대한 행렬을 절대 통째로 만들지 않고, 작은 타일(블록) 단위로 쪼개 GPU의 빠른 온칩 SRAM 안에서 계산하고 결과만 누적하는 것이다. 그 결과 메모리 사용량이 시퀀스 길이에 선형으로 줄고 속도도 빨라진다.

---

## 3. 코드 파일 상세 설명

### 3.1 진입점과 설정

#### `llm.py` — LLM 사용자 인터페이스

```python
class LLM(LLMEngine):
    """사용자가 직접 사용하는 인터페이스, LLMEngine 상속"""
```

배치 추론을 위한 `generate()` 메서드를 제공하며, 하부의 스케줄링·분산·CUDA Graph 등의 복잡성을 숨긴다.

#### `config.py` — Config 설정 클래스

```python
@dataclass
class Config:
    model: str                          # 모델 경로 또는 HF ID
    max_num_batched_tokens: int = 16384 # 배치당 최대 토큰 수
    max_num_seqs: int = 512             # 배치당 최대 시퀀스 수
    max_model_len: int = 4096           # 최대 시퀀스 길이
    device_memory_utilization: float = 0.9  # 디바이스 메모리 사용률
    tensor_parallel_size: int = 1       # 텐서 병렬 수
    enforce_eager: bool = False         # CUDA Graph 비활성화
    kvcache_block_size: int = 64        # KV 캐시 블록 크기
    dtype: str = 'auto'                 # 가중치 데이터 타입
```

주요 검증: `kvcache_block_size % 64 == 0`, `tensor_parallel_size ∈ [1, 8]`, `device_memory_utilization ∈ [0.1, 1.0]`, `max_num_batched_tokens >= max_model_len`.

#### `sampling_params.py` — 사용자 샘플링 파라미터

```python
@dataclass
class SamplingParams:
    temperature: float = 1.0    # >= 0
    top_p: float = 1.0          # (0, 1.0]
    top_k: int = -1             # -1 비활성화, 또는 > 0
    min_p: float = 0.0          # [0, 1.0]
    max_tokens: int = 64        # > 0
    ignore_eos: bool = False
```

### 3.2 엔진 핵심 모듈 (engine/)

#### `llm_engine.py` — LLMEngine 오케스트레이터

핵심 책임:
1. **초기화**: Config 생성 → 멀티프로세스 시작 → ModelRunner 초기화 → Tokenizer 로딩 → Scheduler 생성
2. **요청 처리**: `add_request()`로 프롬프트를 tokenize → Sequence 생성 → 스케줄 큐 투입
3. **추론 루프**: `step()`이 시퀀스를 스케줄 → 추론 실행 → 상태 갱신
4. **생성 인터페이스**: `generate()`로 배치 처리, 전부 완료될 때까지 step()을 반복

#### `sequence.py` — Sequence 상태

```python
class Sequence:
    seq_id: int                    # 고유 식별자
    status: SequenceStatus         # WAITING / RUNNING / FINISHED
    token_ids: list[int]           # 모든 token ID
    num_cached_tokens: int         # 접두사 캐시 히트 수
    block_table: list[int]         # KV 캐시 블록 ID 목록
```

#### `scheduler.py` — 2단계 스케줄러

1. **Prefill**: `waiting` 큐에서 시퀀스 선택 → `max_num_seqs`와 `max_num_batched_tokens` 검사 → KV 캐시 블록 할당 → 상태를 RUNNING으로 변경
2. **Decode**: `running` 큐에서 시퀀스 선택 → 블록 공간 검사 → 공간 부족 시 최신 시퀀스를 선점(preempt)
3. **Postprocess**: 생성 토큰 추가 → 완료 조건(max_tokens 또는 EOS) 검사 → 자원 해제

#### `block_manager.py` — KV 캐시 블록 관리

```python
class Block:
    block_id: int          # 블록 ID
    ref_count: int         # 참조 카운트
    hash: int              # 접두사 해시
    token_ids: list[int]   # 포함된 tokens
```

핵심 메서드:
- `allocate(seq)`: KV 캐시 할당, 접두사 캐시 우선 재사용
- `deallocate(seq)`: 캐시 해제, 참조 카운트가 0이 되면 회수
- `may_append(seq)`: Decode 단계에서 새 블록 필요 여부 검사

#### `model_runner.py` — 모델 러너

최상위 조율자로, ModelManager / DistributedManager / InferenceExecutor에 위임한다:
- 분산 초기화, 모델 로딩, KV 캐시 할당, CUDA Graph 캡처
- Rank 0이 실행을 조율하고, Rank > 0은 worker 프로세스로 동작

#### `inference_executor.py` — 추론 실행기

- KV 캐시 텐서 할당과 warmup
- Prefill/Decode 데이터 준비 (slot_mapping, block_tables, cu_seqlens)
- 배치 순전파 + CUDA Graph 재생
- Sampler를 호출하여 토큰 생성

#### `distributed_manager.py` — 분산 관리자

```python
class DistributedManager:
    rank: int           # 현재 프로세스 rank
    world_size: int     # 전체 프로세스 수
    backend: str        # nccl / hccl / ccl / gloo
```

백엔드를 자동 선택하며(CUDA → NCCL, NPU → HCCL), broadcast/gather/all_gather 데이터 통신을 제공한다.

### 3.3 모델 구현 (models/)

#### `registry.py` — 모델 레지스트리

`create_model(hf_config)` 팩토리 함수는 HF config의 `architectures` 또는 `model_type`에 따라 대응 모델 클래스를 찾아 인스턴스화한다.

레지스트리 `SUPPORTED_MODELS`:
- `Qwen2ForCausalLM` → `qwen2.py`
- `Qwen3ForCausalLM` → `qwen3.py`
- `OPTForCausalLM` → `opt.py`

`TYPE_TO_ARCH`는 `model_type`에서 아키텍처 이름으로의 매핑을 제공한다.

#### `qwen_base.py` — Qwen 공유 기반 클래스

Qwen2와 Qwen3는 동일한 Transformer 아키텍처를 공유하며, 차이는 기본 파라미터에만 있다:
- `qkv_bias`: Qwen2 기본 True, Qwen3 기본 False
- `rope_theta`: Qwen2 기본 1000000, Qwen3 기본 10000
- `attention_bias` config fallback: Qwen2 기본 True, Qwen3 기본 False

`QwenModel`, `QwenAttention`, `QwenMLP`, `QwenDecoderLayer`, `QwenForCausalLM` 기반 클래스를 포함한다.

#### `manager.py` — ModelManager

모델 로딩, 아키텍처 감지(`_detect_model_type()`), 생명주기 관리. `registry.create_model()`을 통해 모델을 인스턴스화한다.

#### 새 모델 아키텍처 추가

1. `minivllm/models/`에 모델 클래스 생성 (`qwen2.py` 참고)
2. `registry.py`의 `SUPPORTED_MODELS`와 `TYPE_TO_ARCH`에 등록
3. `manager.py`의 `_detect_model_type()`에 감지 로직 추가

### 3.4 신경망 레이어 (models/layers/)

#### `attention.py` — 어텐션 메커니즘

```python
class Attention(nn.Module):
    def forward(self, q, k, v):
        context = get_context()
        self.backend.store_kv_cache(k, v, self.k_cache, self.v_cache, context.slot_mapping)
        if context.is_prefill:
            o = flash_attn_varlen_func(q, k, v, ...)       # Prefill
        else:
            o = flash_attn_with_kvcache(q, self.k_cache, self.v_cache, ...)  # Decode
```

#### `attention_backend.py` — 어텐션 백엔드

ABC 기반 클래스 + 다중 백엔드 구현 (FlashAttention, SDPA, NPU Flash Attention).

#### `linear.py` — 텐서 병렬 선형 레이어

```
LinearBase
├── ReplicatedLinear              # 복제 레이어 (모든 GPU가 동일 가중치)
├── ColumnParallelLinear          # 열 병렬 (출력 샤딩)
│   ├── MergedColumnParallelLinear  # gate_up 병합 열 병렬
│   └── QKVParallelLinear           # QKV 투영 전용
└── RowParallelLinear             # 행 병렬 (입력 샤딩 + all-reduce)
```

#### 기타 레이어

| 파일 | 기능 |
|------|------|
| `rotary_embedding.py` | RoPE 회전 위치 인코딩, cos/sin cache 사전 계산 |
| `layernorm.py` | RMSNorm 정규화 레이어 (NPU 가속 포함) |
| `activation.py` | SiLU + Mul 게이트 활성화 |
| `embed_head.py` | VocabParallelEmbedding + ParallelLMHead |
| `npu_flash_attention.py` | NPU 전용 FlashAttention (BNSD 레이아웃) |

### 3.5 샘플링 모듈 (sampling/)

#### `sampler.py` — 통합 샘플러

```python
class Sampler(nn.Module):
    def forward(self, logits, ...):
        # penalties → avoid_top_k → temperature → typical
        # → top_k → top_p → min_p → multinomial
```

| 전략 | 파라미터 | 설명 |
|------|------|------|
| Top-K | top_k | 확률이 가장 높은 K개만 남긴다 |
| Top-P | top_p | 누적 확률이 P에 도달하면 절단한다 |
| Min-P | min_p | 최대 확률 대비 임계값보다 낮으면 절단한다 |
| Typical | typical_p | 정보 엔트로피 기반 전형적(typical) 샘플링 |
| 반복 페널티 | repetition_penalty | 이미 등장한 token의 확률을 낮춘다 |

> 💡 **초심자 노트:** 샘플링은 모델이 내놓은 logits(다음 토큰별 점수)에서 실제 토큰 하나를 고르는 단계다. 순서가 중요하다. **temperature**는 분포를 평탄/뾰족하게 조절하고(낮으면 보수적, 높으면 다양), **top-k**는 상위 K개만, **top-p**는 누적 확률 P까지만, **min-p**는 최댓값 대비 일정 비율 미만을 잘라 후보를 좁힌다. 그 뒤 **multinomial**(확률에 비례한 무작위 추출)로 최종 토큰을 뽑는다. 이렇게 후보를 좁혀야 엉뚱하고 확률 낮은 토큰이 선택되는 것을 막는다.

#### `config.py` — SamplingConfig (내부 설정)

사용자 `SamplingParams`를 기반으로 `repetition_penalty`, `frequency_penalty`, `presence_penalty`, `typical_p`, `avoid_top_k`, `seed`를 추가한다. 이 파라미터들은 샘플링 파이프라인에 존재하지만 사용자 인터페이스로는 노출되지 않는다.

#### `functional.py` — 무상태 샘플링 연산

`apply_temperature`, `apply_top_k`, `apply_top_p` 등으로, CUDA 상에서 자동으로 `torch.compile`된다.

#### `mirostat.py` — Mirostat 샘플러

독립적인 상태 기반(stateful) 샘플러(MirostatSampler, MirostatV2Sampler)로, 메인 샘플링 파이프라인에는 연결되어 있지 않다.

### 3.6 유틸 모듈 (utils/)

| 파일 | 기능 |
|------|------|
| `device.py` | 다중 디바이스 추상화 (CUDA/NPU/XPU/MPS/MLU/MUSA/CPU), 감지·메모리·백엔드 선택 |
| `context.py` | `contextvars` 기반 스레드 안전 추론 컨텍스트 (is_prefill, slot_mapping, block_tables) |
| `loader.py` | 가중치 로딩 (safetensors + .bin), packed module 매핑 (q/k/v → qkv), HF ID 다운로드 |
| `memory_pool.py` | 메모리 풀 관리 |
| `random_utils.py` | 라이브러리 간 랜덤 시드 설정 (Python/numpy/torch/CUDA/NPU) |
| `logger_utils.py` | 컬러 로깅, 분산 인식 (rank 0만 INFO 출력) |
| `example_utils.py` | 예제 스크립트 보조 함수 |

---

## 4. 코드 로직 흐름

### 4.1 초기화 흐름

```
llm = LLM(model, ...)
  │
  └─> LLMEngine.__init__()
      ├─> Config(model, **kwargs)           # 파라미터 검증 + HF config 로드
      ├─> DistributedManager(config, rank=0) # 분산 백엔드 초기화
      ├─> ModelRunner worker 프로세스 시작 (rank > 0)
      ├─> ModelRunner(config, rank=0)
      │   ├─> ModelManager: 모델 로딩
      │   ├─> InferenceExecutor: warmup → allocate_kv_cache → capture_cudagraph
      │   └─> DistributedManager: worker 등록
      ├─> AutoTokenizer.from_pretrained()
      └─> Scheduler(config)
          └─> BlockManager(num_blocks, block_size)
```

### 4.2 생성 흐름

```
outputs = llm.generate(prompts, sampling_params)
  │
  └─> LLMEngine.generate()
      ├─> tokenize prompts
      ├─> for each prompt: add_request() → Sequence → scheduler.add()
      │
      └─> while not is_finished():
          └─> step()
              ├─> scheduler.schedule()
              │   ├─> PREFILL: waiting → running, KV 캐시 할당
              │   └─> DECODE: running 큐, 블록 공간 검사
              │
              ├─> model_runner.call("run", seqs, is_prefill)
              │   ├─> prepare_prefill/decode()
              │   ├─> model.forward()
              │   │   ├─> embed_tokens
              │   │   ├─> for each layer: self_attn → mlp
              │   │   └─> compute_logits
              │   ├─> sampler(logits)
              │   └─> (CUDA Graph replay if enabled)
              │
              └─> scheduler.postprocess(seqs, token_ids)
                  └─> 상태 갱신, 완료 조건 검사, 자원 해제
```

### 4.3 텐서 병렬 흐름

```
Rank 0 (메인 프로세스):
  run(seqs, is_prefill)
  ├─> prepare_prefill/decode()
  ├─> broadcast_data()                    # 입력 데이터 동기화
  ├─> model.forward()
  │   ├─> embed_tokens (VocabParallelEmbedding)
  │   ├─> per layer:
  │   │   ├─> qkv_proj (ColumnParallelLinear)
  │   │   ├─> attention
  │   │   ├─> o_proj (RowParallelLinear) + all-reduce
  │   │   ├─> gate_up_proj (MergedColumnParallelLinear)
  │   │   └─> down_proj (RowParallelLinear) + all-reduce
  │   └─> lm_head (ParallelLMHead) + gather at rank 0
  └─> synchronize()

Rank > 0 (Worker):
  loop()
  └─> while True:
      ├─> broadcast_data()    # 데이터 수신
      ├─> 모델 연산 실행
      └─> synchronize()
```

> 💡 **초심자 노트:** 텐서 병렬에서는 모든 GPU(rank)가 동시에 같은 forward를 실행하되 각자 가중치의 일부 조각만 가진다. Rank 0(메인 프로세스)만 스케줄링과 샘플링을 담당하고, 입력 데이터를 **broadcast**(동일 데이터를 모든 rank에 복사)로 나눠 준다. 행 분할 레이어의 경계에서 **all-reduce**로 부분합을 합치고, 마지막 lm_head 출력은 **gather**로 rank 0에 모은다. Rank > 0 worker는 결과를 받아 출력하는 주체가 아니라 계산의 일부를 분담하는 일꾼일 뿐이다.

### 4.4 접두사 캐시 작업 흐름

```
Sequence 1: [A, B, C, D, E]
Sequence 2: [A, B, C, F, G]    # 접두사 [A, B, C] 공유

allocate(Sequence 1):
  hash0 = xxhash([A, B, C, D, E])
  → Allocate block_id=0, hash_to_block[hash0] = 0

allocate(Sequence 2):
  hash_prefix = xxhash([A, B, C])
  → Match! block_id=0 재사용 (ref_count += 1)
  → num_cached_tokens += 3

Forward:
  Sequence 1: [A, B, C, D, E]의 KV 계산 → block 0에 저장
  Sequence 2: block 0의 [A, B, C] KV 재사용, [F, G]만 계산
```

---

## 5. 사용 가이드

### 5.1 기본 사용법

```python
from minivllm import LLM, SamplingParams

llm = LLM(model="Qwen/Qwen3-0.6B", enforce_eager=False)
outputs = llm.generate(
    ["Once upon a time", "The future of AI is"],
    SamplingParams(temperature=0.7, max_tokens=128),
)

for output in outputs:
    print(f"Prompt: {output['prompt']}")
    print(f"Generated: {output['text']}")
```

### 5.2 고급 설정

```python
# 다중 GPU
llm = LLM(
    model="Qwen/Qwen2-72B-Instruct",
    tensor_parallel_size=4,
    max_model_len=4096,
    enforce_eager=False,  # CUDA Graph 활성화
)

# 커스텀 샘플링
params = SamplingParams(
    temperature=0.8,
    top_p=0.9,
    top_k=50,
    min_p=0.05,
    max_tokens=256,
    ignore_eos=True,
)
```

### 5.3 다중 디바이스 지원

| 디바이스 | 백엔드 | 어텐션 | 상태 |
|------|------|--------|------|
| NVIDIA CUDA | NCCL | FlashAttention + CUDA Graph + TP | 완전 지원 |
| 화웨이 NPU | HCCL | NPU FlashAttention (BNSD 레이아웃) | 지원 |
| XPU / MPS / MLU / MUSA | Gloo | 기본 SDPA | 기본 지원 |
| CPU | Gloo | PyTorch 네이티브 | 소형 모델 테스트 |

디바이스는 자동 감지되며, 수동 지정이 필요 없다.

### 5.4 파라미터 튜닝 권장사항

**모드 선택**

| 모드 | 파라미터 | 시나리오 |
|------|------|------|
| Eager | `enforce_eager=True` | 디버깅·개발 |
| Graph | `enforce_eager=False` | 프로덕션 환경 |

**메모리 최적화**

- 메모리 충분: `device_memory_utilization=0.9`
- 메모리 빠듯: `0.7-0.8`, `max_num_seqs` 축소
- 긴 시퀀스: `kvcache_block_size` 증대 (128/256)
- 긴 프롬프트: `max_num_seqs` 축소, `max_num_batched_tokens` 증대

**샘플링 온도(temperature)**

| 범위 | 효과 | 시나리오 |
|------|------|------|
| 0.1–0.5 | 결정성 높음 | 코드 생성, 사실 질의응답 |
| 0.6–1.0 | 균형 | 범용 시나리오 |
| 1.0–1.5 | 창의성 | 창작, 브레인스토밍 |

### 5.5 문제 해결

| 문제 | 원인 | 해결 방안 |
|------|------|---------|
| CUDA OOM | 메모리(VRAM) 부족 | `device_memory_utilization` 낮추기, `max_num_seqs` 축소, TP 활성화 |
| 추론 느림 | 최적화 미활성화 | `enforce_eager=False`, flash-attn 설치 |
| 생성 품질 저하 | 샘플링 파라미터 부적절 | temperature / top_p / top_k 조정 |
| 모델 로딩 실패 | 경로 오류 | HF model ID 사용 또는 로컬 경로 확인 |

---

## 6. 라이선스와 감사의 말

**라이선스**: Apache 2.0

**감사의 말**: nano-vllm(설계 참조), vLLM(아키텍처 영감), Transformers(모델 정의), PyTorch(프레임워크), FlashAttention(고성능 어텐션).
