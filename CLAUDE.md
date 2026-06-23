# CLAUDE.md — mini-vllm-study 프로젝트 지침

> 주석 작성 방법론(파일/함수/인라인/구조체 포맷, 핵심 원칙, 공통 작업 원칙, 커밋 규칙)은
> 상위 디렉토리의 [`../CLAUDE.md`](../CLAUDE.md)에서 공통으로 관리한다.
> 이 파일은 **mini-vLLM 도메인에 특화된 지식과 작업 현황**만 정의한다.
>
> 업스트림 원본 개발 지침은 [`CLAUDE.upstream.md`](CLAUDE.upstream.md)에 보존되어 있다(테스트/lint 명령, 디버깅 표 등 개발용 정보). 본 스터디에서는 코드 수정 없이 주석만 추가한다.

## 프로젝트 개요

이 저장소는 [mini-vLLM (jianzhnie)](https://github.com/jianzhnie/mini-vllm) 소스 코드를 분석하고 학습하기 위한 스터디 프로젝트이다. mini-vLLM은 vLLM에서 영감을 받아 **밑바닥부터(from scratch) 구현한 경량 LLM 추론 엔진**으로, 성능보다 **코드 가독성과 추론 원리의 이해**를 우선한다. 원본 코드에 한국어 주석을 추가하여 "주석만 읽어도 LLM 추론 엔진의 전체 아키텍처를 이해할 수 있는" 수준을 목표로 한다.

- **원본**: mini-vLLM (jianzhnie), Apache 2.0
- **업스트림**: https://github.com/jianzhnie/mini-vllm.git (remote `upstream`)
- **스터디 저장소**: https://github.com/kangharison/mini-vllm-study.git (remote `origin`)
- **브랜치**: main
- **언어/규모**: Python 3.10–3.12, 핵심 패키지 `minivllm/` 43개 파일 / ~9,700행 (torch + transformers 기반)
- **설계 참조 계보**: nano-vllm(설계 참조) → vLLM(아키텍처 영감) → HuggingFace Transformers(모델 정의)
- **지원 모델**: Qwen2, Qwen3, OPT, GPT2

### LLM 추론 엔진의 핵심 개념 (도메인 배경)

이 프로젝트를 이해하려면 다음 개념이 전제된다. 주석에서 처음 등장할 때 풀어서 설명한다.

- **Prefill / Decode 2단계**: LLM 추론은 (1) 프롬프트 전체를 한 번에 처리해 KV 캐시를 채우는 **Prefill**과, (2) 토큰을 하나씩 생성하며 기존 KV 캐시를 재사용하는 **Decode**로 나뉜다.
- **KV 캐시 (Key-Value Cache)**: 어텐션의 Key/Value를 토큰별로 저장해 재계산을 피하는 메모리. 추론 메모리의 대부분을 차지한다.
- **PagedAttention / 블록식 KV 캐시**: KV 캐시를 고정 크기 **블록**(기본 64 토큰)으로 쪼개 OS 페이징처럼 관리 → 메모리 단편화 제거, 가변 길이 시퀀스 지원.
- **Prefix Caching**: 여러 요청이 동일 프롬프트 접두사를 공유하면 그 블록의 KV를 재사용(xxhash로 블록 해시 → 참조 카운트로 공유/회수).
- **CUDA Graph**: Decode 단계의 GPU 연산을 정적 그래프로 한 번 캡처(capture)해두고 매 스텝 replay → CPU 스케줄링 오버헤드 제거. `enforce_eager=True`로 비활성화.
- **Tensor Parallelism (텐서 병렬)**: 모델 가중치를 열/행 방향으로 여러 GPU에 분산. ColumnParallel(출력 분할), RowParallel(입력 분할 + all-reduce).
- **FlashAttention**: 어텐션 행렬을 블록 단위로 계산해 메모리 대역폭을 줄이는 커널. Prefill은 `flash_attn_varlen_func`, Decode는 `flash_attn_with_kvcache`.

## mini-vLLM 핵심 아키텍처

### 추론 실행 흐름 (User → Output)

```
User Prompt
  → LLM.generate() [llm.py]                       # 사용자 진입점 (LLMEngine 상속)
      → LLMEngine.add_request() [llm_engine.py]   # tokenize → Sequence 생성 → 대기 큐 투입
      → while not is_finished():
          → LLMEngine.step()
              → Scheduler.schedule() [scheduler.py]        # 2단계 스케줄링
              │     ├─ PREFILL: waiting → running, KV 블록 할당
              │     └─ DECODE : running 큐, 블록 공간 확인 (부족 시 preempt)
              │           └─ BlockManager [block_manager.py] # 블록 할당/해제, xxhash 프리픽스 캐시, CoW
              │
              → ModelRunner.call("run", seqs, is_prefill) [model_runner.py]  # 최상위 조율자
              │     → InferenceExecutor [inference_executor.py]
              │     │     ├─ prepare_prefill/decode() : slot_mapping, block_tables, cu_seqlens 구성
              │     │     ├─ model.forward()          : embed → [layer: attn → mlp] → logits
              │     │     │     └─ Attention [layers/attention.py] : KV 캐시 저장 + FlashAttention
              │     │     ├─ CUDA Graph replay (enforce_eager=False)
              │     │     └─ Sampler [sampling/sampler.py] : 토큰 샘플링
              │     └─ DistributedManager [distributed_manager.py] : TP 시 broadcast/all-reduce/gather
              │
              → Scheduler.postprocess() : 생성 토큰 추가, 완료 판정(max_tokens/EOS), 자원 해제
  → Output (detokenize → 텍스트 반환)
```

### 시스템 계층 구조

```
┌──────────────────────────────────────────────────────────┐
│  사용자 인터페이스                                            │
│    LLM (llm.py) — generate(prompts, SamplingParams)        │
├──────────────────────────────────────────────────────────┤
│  엔진 오케스트레이션 (engine/)                                │
│    LLMEngine → Scheduler(2단계) + BlockManager(KV 블록)     │
│    ModelRunner → InferenceExecutor + DistributedManager    │
│    상태 단위: Sequence / SequenceStatus                     │
├──────────────────────────────────────────────────────────┤
│  모델 구현 (models/)                                         │
│    registry/manager → QwenBase / Qwen2 / Qwen3 / OPT / GPT2 │
├──────────────────────────────────────────────────────────┤
│  신경망 레이어 (models/layers/)                              │
│    Attention(+backend) / Linear(TP) / RoPE / RMSNorm /      │
│    Activation / Embed·LMHead / (NPU 전용 커널)              │
├──────────────────────────────────────────────────────────┤
│  샘플링 (sampling/)                                          │
│    Sampler → functional(top_k/p, min_p, temperature) /      │
│    SamplingConfig(내부) / Mirostat(미연결)                  │
├──────────────────────────────────────────────────────────┤
│  디바이스/유틸 추상화 (utils/)                                │
│    device(멀티 디바이스) / context(contextvars) /           │
│    loader(safetensors) / logger / random                    │
├──────────────────────────────────────────────────────────┤
│  하드웨어 백엔드                                              │
│    CUDA(NCCL) / NPU(HCCL) / XPU·MPS·MLU·MUSA(Gloo) / CPU    │
└──────────────────────────────────────────────────────────┘
```

### 멀티프로세스/텐서 병렬 모델

```
Rank 0 (메인 프로세스)                  Rank 1..N-1 (spawn된 worker 프로세스)
  LLMEngine.step()                        ModelRunner.loop()  (무한 대기 루프)
    → ModelRunner.run(seqs)                 → while True:
        → broadcast_data() ──────공유메모리 IPC + 이벤트 동기화───→ broadcast_data() 수신
        → model.forward()                       → model.forward()  (동일 연산)
            RowParallel/LMHead all-reduce·gather (NCCL/HCCL 집합 통신)
        → synchronize()                         → synchronize()
```
- Rank 0만 스케줄링/샘플링을 수행하고, 입력 데이터를 worker에 broadcast한다.
- worker는 같은 forward를 실행하며, 행/열 병렬 경계에서 all-reduce/gather로 결과를 합친다.

## 핵심 자료구조 관계도

```
Config (config.py)                       # 전역 설정 (model, max_num_seqs, kvcache_block_size, TP size, ...)
  └─ HF config 로드 + 검증 (block_size%64==0, TP∈[1,8], mem_util∈[0.1,1.0])

Sequence (engine/sequence.py)            # 생성 요청 1개 = 추론 상태 단위
  ├─ seq_id            : 고유 ID
  ├─ status            : SequenceStatus(WAITING / RUNNING / FINISHED)
  ├─ token_ids[]       : 프롬프트 + 생성 토큰 전체
  ├─ num_prompt_tokens : 프롬프트 길이 (Prefill 경계)
  ├─ num_cached_tokens : 프리픽스 캐시 히트로 건너뛴 토큰 수
  ├─ block_table[]     : 이 시퀀스가 점유한 KV 캐시 블록 ID 목록
  └─ (pickle 최적화 직렬화: __getstate__/__setstate__ — IPC 전송 비용 절감)

Block (engine/block_manager.py)          # KV 캐시 블록 1개 (기본 64 토큰)
  ├─ block_id   : 물리 블록 번호
  ├─ ref_count  : 참조 카운트 (프리픽스 공유 시 증가, 0이면 회수)
  ├─ hash       : xxhash(블록 토큰) — 프리픽스 캐시 키
  └─ token_ids[]: 블록에 담긴 토큰

BlockManager                              # 블록 풀 관리자
  ├─ free_block_ids / used_block_ids
  ├─ hash_to_block_id : {prefix hash → block_id} (프리픽스 캐시 인덱스)
  ├─ allocate(seq)    : 블록 할당, 프리픽스 캐시 우선 재사용
  ├─ deallocate(seq)  : 해제, ref_count 0 시 회수
  └─ may_append(seq)  : Decode에서 새 블록 필요 여부 판정

Scheduler (engine/scheduler.py)
  ├─ waiting[] / running[]  : 2개 큐
  ├─ schedule()             : Prefill 우선 → 없으면 Decode
  ├─ preempt(seq)           : 블록 부족 시 최신 시퀀스 축출 → waiting 복귀
  └─ postprocess()          : 토큰 추가 + 완료 판정 + 자원 해제

Context (utils/context.py)                # contextvars 기반 스레드-로컬 추론 컨텍스트
  └─ is_prefill / slot_mapping / block_tables / cu_seqlens
     (Attention 레이어가 get_context()로 읽어 Prefill/Decode 분기)
```

`Sequence`(논리 상태) ↔ `block_table`(물리 KV 블록) ↔ `Block`(블록 메타) ↔ `Context.slot_mapping`(forward 시 KV 저장 위치)이 한 요청의 데이터 흐름을 잇는 핵심 4각형이다.

## mini-vLLM 특화 주석 요구사항

이 프로젝트의 주석에는 다음을 **반드시** 포함한다. (공통 §3 인라인 규칙 위에 추가)

1. **실행 컨텍스트 명시**: 함수가 (a) Rank 0 메인 프로세스, (b) Rank>0 worker, (c) GPU 커널 캡처 경로(CUDA Graph), (d) torch.compile 대상 중 어디서 도는지 명시. 멀티프로세스 동기화(공유 메모리, 이벤트)가 개입하면 경쟁 조건을 설명한다.
2. **Prefill vs Decode 분기**: `context.is_prefill` 분기가 나오면 두 경로의 텐서 형상(가변 길이 vs 단일 토큰), KV 캐시 접근 방식(저장 vs 조회), 사용 커널(`flash_attn_varlen_func` vs `flash_attn_with_kvcache`)을 대비해 설명한다.
3. **KV 캐시 블록·슬롯 매핑**: `slot_mapping`, `block_table`, `block_size`, `slot = block_id * block_size + offset` 같은 인덱스 산술은 **왜 그 오프셋인지** 물리 메모리 레이아웃 관점에서 설명한다.
4. **프리픽스 캐시 생명주기**: `hash → block_id` 매핑, `ref_count` 증감, CoW(Copy-on-Write) 분기, 회수 시점을 블록 상태 전이로 설명한다.
5. **텐서 병렬 통신**: `ColumnParallelLinear`/`RowParallelLinear`/`all_reduce`/`all_gather`/`broadcast`가 나오면 어떤 축으로 가중치/활성을 쪼개고 언제 집합 통신으로 합치는지, 통신 백엔드(NCCL/HCCL/Gloo)가 무엇인지 설명한다.
6. **CUDA Graph capture/replay**: 그래프 캡처 시 고정되는 정적 입력 버퍼, 배치 크기별 사전 캡처([1,2,4,8,...]), replay 시 버퍼 in-place 갱신을 설명한다. `enforce_eager` 분기의 의미를 명시한다.
7. **멀티 디바이스 추상화**: `utils/device.py`의 디바이스 감지와 NPU/XPU/MPS 분기, NPU 전용 융합 커널(`npu_rms_norm`, `npu_rotary_mul`, `npu_swiglu`, `npu_*_attention`)이 등장하면 일반 경로 대비 무엇을 융합/최적화하는지 설명한다.
8. **샘플링 파이프라인 순서**: `penalties → temperature → top_k → top_p → min_p → multinomial` 순서와 각 단계가 logits/확률 분포를 어떻게 변형하는지, 어떤 파라미터가 사용자 `SamplingParams`에 노출되고 어떤 것이 내부 `SamplingConfig`에만 있는지(미연결 포함) 명시한다.
9. **torch/PyTorch 텐서 의미**: 주요 텐서의 (이름, dtype, shape, 디바이스)를 주석에 적고, `view`/`reshape`/`index_copy_`/`scatter` 등의 형상 변화 의도를 설명한다.

## 디테일 수준 가이드 (mini-vLLM 구체화)

공통 표(`../CLAUDE.md`)를 이 프로젝트 디렉토리로 치환한다.

| 디렉토리/파일 | 유형 | 상단 블록 | 함수 주석 | 인라인 | 필드 |
|--------------|------|----------|----------|--------|------|
| `minivllm/engine/` (특히 inference_executor, block_manager, scheduler) | 핵심 구현(정수) | 매우 상세 | 모든 함수 | **모든 라인** | 모든 필드 |
| `minivllm/models/layers/` (특히 attention, attention_backend, linear) | 핵심 구현(정수) | 매우 상세 | 모든 함수 | **모든 라인** | 모든 필드 |
| `minivllm/models/` (qwen_base, qwen2/3, opt, gpt2, manager, registry) | 주요 구현 | 매우 상세 | 모든 함수 | **모든 라인** | 모든 필드 |
| `minivllm/sampling/` | 주요 구현 | 매우 상세 | 모든 함수 | **모든 라인** | 모든 필드 |
| `minivllm/utils/` | 유틸/추상화 | 상세 | 모든 함수 | **모든 라인** | 모든 필드 |
| `minivllm/{config,llm,sampling_params,__init__}.py` | 진입/설정 | 상세 | 모든 함수 | **모든 라인** | 모든 필드 |
| `tests/` | 테스트 | 상세 | 모든 함수 | **모든 라인** | 주요 구조체 |
| `examples/`, `examples.py` | 예제 | 상세 | 모든 함수 | **모든 라인** | 주요 구조체 |

## 작업 제외 대상

- `.git/`, `.github/` (CI 설정) — 주석 작업 제외
- `LICENSE`, `pyproject.toml`, `.pre-commit-config.yaml`, `.gitignore` — 주석 작업 제외
- `docs/` (업스트림 중문 문서), `prompt.md`, `README*.md`, `CLAUDE.upstream.md` — 원본 보존, 주석 작업 제외
- `tools/` — 디렉토리만 존재(소스 없음), 해당 없음
- 원본 영어 docstring/라이선스 헤더는 **삭제하지 않고** 한국어 주석을 위/옆에 추가한다.

## 작업 우선순위 (3 → 2 → 1 합의) — **전체 완료**

1. **(#3, ✅ 완료)** 프로젝트별 CLAUDE.md 정비 — 본 파일
2. **(#2, ✅ 완료)** `engine/` 우선 주석 — inference_executor → block_manager → scheduler → sequence → llm_engine → model_runner → distributed_manager
3. **(#1, ✅ 완료)** 핵심 패키지 전체 — `models/layers/` → `models/` → `sampling/` → `utils/` → 루트(config/llm/...) → `tests/` → `examples/`

## 주석 작업 진행 현황

범례: ⬜ 미착수 / 🟨 진행 중 / ✅ 완료

**전체 30,916행 / 100% 완료 (2026-06-23)**

### engine/ (8 files) — ✅ 전체 완료

| 파일 | 원본 행 | 완료 후 행 | 상태 |
|------|--------|-----------|------|
| `engine/inference_executor.py` | 943 | 1,545 | ✅ |
| `engine/block_manager.py` | 450 | 814 | ✅ |
| `engine/llm_engine.py` | 367 | 729 | ✅ |
| `engine/sequence.py` | 365 | 791 | ✅ |
| `engine/scheduler.py` | 293 | 822 | ✅ |
| `engine/model_runner.py` | 266 | 630 | ✅ |
| `engine/distributed_manager.py` | 230 | 580 | ✅ |
| `engine/__init__.py` | 34 | 98 | ✅ |

### models/layers/ (11 files) — ✅ 전체 완료

| 파일 | 원본 행 | 완료 후 행 | 상태 |
|------|--------|-----------|------|
| `models/layers/attention_backend.py` | 850 | 1,491 | ✅ |
| `models/layers/attention.py` | 597 | 1,098 | ✅ |
| `models/layers/linear.py` | 319 | 632 | ✅ |
| `models/layers/rotary_embedding.py` | 242 | 425 | ✅ |
| `models/layers/embed_head.py` | 231 | 425 | ✅ |
| `models/layers/page_attention.py` | 155 | 320 | ✅ |
| `models/layers/attention_gather.py` | 144 | 287 | ✅ |
| `models/layers/layernorm.py` | 130 | 280 | ✅ |
| `models/layers/npu_flash_attention.py` | 123 | 268 | ✅ |
| `models/layers/activation.py` | 96 | 184 | ✅ |
| `models/layers/__init__.py` | 56 | 120 | ✅ |

### models/ (8 files) — ✅ 전체 완료

| 파일 | 원본 행 | 완료 후 행 | 상태 |
|------|--------|-----------|------|
| `models/qwen_base.py` | 387 | 994 | ✅ |
| `models/opt.py` | 343 | 821 | ✅ |
| `models/gpt2.py` | 257 | 735 | ✅ |
| `models/manager.py` | 242 | 555 | ✅ |
| `models/registry.py` | 52 | 169 | ✅ |
| `models/qwen3.py` | 40 | 158 | ✅ |
| `models/qwen2.py` | 40 | 146 | ✅ |
| `models/__init__.py` | 15 | 56 | ✅ |

### sampling/ (6 files) — ✅ 전체 완료

| 파일 | 원본 행 | 완료 후 행 | 상태 |
|------|--------|-----------|------|
| `sampling/functional.py` | 437 | 933 | ✅ |
| `sampling/mirostat.py` | 185 | 491 | ✅ |
| `sampling/sampler.py` | 134 | 330 | ✅ |
| `sampling/config.py` | 53 | 198 | ✅ |
| `sampling/__init__.py` | 28 | 104 | ✅ |
| `sampling_params.py` | 67 | 196 | ✅ |

### utils/ (7 files) — ✅ 전체 완료

| 파일 | 원본 행 | 완료 후 행 | 상태 |
|------|--------|-----------|------|
| `utils/device.py` | 341 | 475 | ✅ |
| `utils/logger_utils.py` | 256 | 352 | ✅ |
| `utils/loader.py` | 239 | 379 | ✅ |
| `utils/context.py` | 143 | 264 | ✅ |
| `utils/example_utils.py` | 53 | 120 | ✅ |
| `utils/random_utils.py` | 43 | 109 | ✅ |
| `utils/__init__.py` | 1 | 19 | ✅ |

### 루트 (4 files) — ✅ 전체 완료

| 파일 | 원본 행 | 완료 후 행 | 상태 |
|------|--------|-----------|------|
| `config.py` | 287 | 495 | ✅ |
| `llm.py` | 106 | 167 | ✅ |
| `__init__.py` | 74 | 123 | ✅ |

### tests/ (22 files) — ✅ 전체 완료

| 파일 | 상태 |
|------|------|
| `tests/conftest.py` | ✅ |
| `tests/run_tests.py` | ✅ |
| `tests/test_block_manager.py` | ✅ |
| `tests/test_config.py` | ✅ |
| `tests/test_device.py` | ✅ |
| `tests/test_integration.py` | ✅ |
| `tests/test_linear.py` | ✅ |
| `tests/test_llm.py` | ✅ |
| `tests/test_llm_engine.py` | ✅ |
| `tests/test_loaders.py` | ✅ |
| `tests/test_model_runner.py` | ✅ |
| `tests/test_npu_attention.py` | ✅ |
| `tests/test_npu_backend.py` | ✅ |
| `tests/test_page_attention.py` | ✅ |
| `tests/test_qwen3_logit_match.py` | ✅ |
| `tests/test_qwen3_npu.py` | ✅ |
| `tests/test_rotary_embedding.py` | ✅ |
| `tests/test_sampler.py` | ✅ |
| `tests/test_sampling_config.py` | ✅ |
| `tests/test_sampling_params.py` | ✅ |
| `tests/test_scheduler.py` | ✅ |
| `tests/test_sequence.py` | ✅ |

### examples/ (9 files + examples.py) — ✅ 전체 완료

| 파일 | 상태 |
|------|------|
| `examples.py` | ✅ |
| `examples/batch_inference_example.py` | ✅ |
| `examples/check_npu_graph.py` | ✅ |
| `examples/cpu_inference_opt.py` | ✅ |
| `examples/mp_event_demo.py` | ✅ |
| `examples/npu_flash_attention_example.py` | ✅ |
| `examples/npu_inference_example.py` | ✅ |
| `examples/npu_tp_example.py` | ✅ |
| `examples/sampling_params_example.py` | ✅ |

## 빌드 / 실행 방법

```bash
pip install -e .              # 기본 설치
pip install -e ".[cuda]"      # CUDA 최적화 (flash-attn, triton)
pip install -e ".[npu]"       # 화웨이 NPU (torch-npu)
pip install -e ".[dev]"       # 개발 도구 (pytest, ruff, black, mypy)

python -c "import minivllm; print('OK')"     # 설치 검증
python -m pytest tests/                       # 테스트 (slow 제외)

# 최소 사용 예
python - <<'PY'
from minivllm import LLM, SamplingParams
llm = LLM(model="Qwen/Qwen3-0.6B", enforce_eager=True)
out = llm.generate(["Once upon a time"], SamplingParams(temperature=0.7, max_tokens=64))
print(out[0]["text"])
PY
```

## 참고 자료

- 업스트림 README: [`README.md`](README.md)(중문), [`README_EN.md`](README_EN.md)(영문)
- 아키텍처 상세(중문): [`docs/introduction_minivllm.md`](docs/introduction_minivllm.md)
- 멀티프로세스 설계: [`docs/multi-process.md`](docs/multi-process.md)
- NPU 최적화: [`docs/npu_optimization.md`](docs/npu_optimization.md), [`docs/npu_flash_attention_guide.md`](docs/npu_flash_attention_guide.md)
- 업스트림 개발 지침(보존본): [`CLAUDE.upstream.md`](CLAUDE.upstream.md)
- vLLM 논문: *Efficient Memory Management for Large Language Model Serving with PagedAttention* (SOSP'23)
