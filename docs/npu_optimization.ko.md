# Mini-vLLM NPU 추론 성능 최적화 문서

> 이 문서는 [`npu_optimization.md`](npu_optimization.md)(원문, 중국어)의 한국어 번역본이다.
> 초심자를 위한 보충 설명은 `> 💡 초심자 노트:` 블록으로 표시했다.

## 개요

이 문서는 mini-vllm을 화웨이 아센드(Ascend) NPU(Ascend 910)에서 추론하기 위한 전반적인 성능 최적화 작업을 기록한다. 최적화는 하위 계층의 어텐션 연산자(attention operator)부터 상위 계층의 추론 실행기(inference executor)에 이르는 전체 추론 파이프라인을 포괄하며, NPU에서의 커널 실행 오버헤드(kernel launch overhead), 메모리 할당(allocation) 오버헤드, 데이터 전송 병목을 중점적으로 해결한다.

**환경 정보:**
- 하드웨어: Ascend 910 (65GB HBM)
- 소프트웨어: CANN 9.0.0, PyTorch 2.12.0, torch_npu 2.12.0rc1
- 이미지: `torchtitan-npu:cann9.0.0-torch2.12.0`

> 💡 **초심자 노트:** NPU(Neural Processing Unit)는 신경망 연산에 특화된 가속기로, 여기서 다루는 NPU는 화웨이 아센드 칩이다. GPU(NVIDIA CUDA)와 역할은 같지만 소프트웨어 스택(CANN, torch_npu)이 다르다. **커널 실행 오버헤드**란, 연산 하나(예: 행렬곱)를 NPU에 보낼 때마다 드는 고정 비용을 말한다. 연산 자체는 빠르더라도 작은 연산을 매 스텝마다 수없이 띄우면(launch) 이 고정 비용이 누적되어 병목이 된다. 그래서 이 문서의 최적화는 대부분 "불필요한 커널을 한 번 미리 만들어 두고 재사용하는" 방향이다.

---

## 최적화 항목 상세 설명

### 1. 어텐션 백엔드 최적화 (`attention_backend.py`)

#### 1.1 어텐션 마스크 캐싱

**문제:** `unified_inference`는 호출될 때마다 `torch.triu`로 인과(causal) 어텐션 마스크를 생성하여, 불필요한 커널 실행과 메모리 할당을 유발한다.

**최적화:** `_attn_mask_cache` 딕셔너리를 도입하여 `q_len`별로 2D 마스크 텐서를 캐싱한다. 이후 호출은 캐시를 곧바로 조회하며, 단 한 번의 `.view()` 무복사(zero-copy) 연산만 필요하다.

```python
# 최적화 전: 매 스텝 생성
atten_mask = torch.triu(torch.ones(q_len, q_len, ...), diagonal=1)

# 최적화 후: 캐시 재사용
if q_len in self._attn_mask_cache:
    atten_mask = self._attn_mask_cache[q_len]
else:
    atten_mask = torch.triu(...)
    self._attn_mask_cache[q_len] = atten_mask
```

**효과:** Prefill 단계에서 매 레이어마다 발생하던 마스크 생성 오버헤드를 제거한다.

> 💡 **초심자 노트:** 인과 어텐션 마스크는 "각 토큰이 자기보다 뒤(미래)에 있는 토큰을 보지 못하게" 막는 삼각형 형태의 행렬이다. 같은 시퀀스 길이(`q_len`)면 이 마스크는 매번 똑같으므로, 한 번 만들어 딕셔너리에 넣어두고 재사용하는 것이 캐싱의 핵심이다.

#### 1.2 위치 그리드(position grid) 캐싱

**문제:** `prepare_npu_cache`는 매 스텝마다 `torch.arange`로 위치 인덱스 텐서를 생성한다.

**최적화:** `_seq_pos_cache`를 도입하여 `(max_seqlen, device)`별로 위치 그리드를 캐싱한다.

**효과:** Decode 단계에서 매 스텝·매 레이어마다 발생하던 `torch.arange` 호출(NPU에서 매번 약 0.1ms의 커널 실행)을 줄인다.

#### 1.3 KV 캐시 저장 최적화

**문제:** 기존 `store_kv_cache`에는 여러 겹의 중복 검사(디바이스 타입 판별, 연속성(contiguity) 검사, try-except 분기)가 있었다.

**최적화:**
- 중복된 `is_contiguous()` 검사 제거 (`reshape` 이후 텐서는 이미 연속이다)
- 디바이스 타입 조건 분기 제거 (이 모듈은 NPU 전용 백엔드이다)
- dtype 변환을 한 번의 판단으로 통합
- `index_copy_`를 직접 사용 (NPU에서 가장 효율적인 scatter 연산)

**효과:** 매 스텝 KV 캐시를 쓸 때마다 발생하던 조건 판단과 중복 연산을 줄인다.

> 💡 **초심자 노트:** `index_copy_`가 쓰이는 이유는, KV 캐시가 PagedAttention 방식으로 비연속적인 블록에 흩어져 저장되기 때문이다. 새로 계산한 Key/Value를 "특정 슬롯 위치에만 골라서 덮어쓰는" scatter 연산이 필요한데, `index_copy_`는 인덱스로 지정한 위치에 in-place(제자리)로 복사해 넣는 NPU 친화적 연산이다. 일반 인덱싱 대입보다 커널이 단순해 빠르다.

---

### 2. 어텐션 모듈 최적화 (`attention.py`)

#### 2.1 일괄 dtype 변환

**문제:** 기존 코드는 q, k, v의 dtype을 각각 검사하고 하나씩 변환했다.

**최적화:** `q.dtype`을 대표값(proxy)으로 삼아 한 번 판단한 뒤 세 텐서를 동시에 변환한다.

```python
# 최적화 후
if q.dtype != target_dtype:
    q = q.to(target_dtype)
    k = k.to(target_dtype)
    v = v.to(target_dtype)
```

#### 2.2 Decode 경로의 중복 변환 제거

**문제:** `npu_incre_flash_attention` 경로는 forward 진입부에서 이미 dtype 일관성이 보장되었음에도, 기존에는 q/k_cache/v_cache를 명시적으로 float16으로 변환했다.

**최적화:** `q.unsqueeze(2)`와 `k_cache`/`v_cache`를 그대로 전달하여, 3번의 `.to()` 호출을 생략한다.

**효과:** 매 decode 스텝마다 잠재적인 dtype 변환 연산 3회를 줄인다.

---

### 3. 추론 실행기 최적화 (`inference_executor.py`)

#### 3.1 Decode 텐서 사전 할당(pre-allocation)

**문제:** 매 decode 스텝마다 Python 리스트로부터 새 텐서를 생성하고 → 고정 메모리(pinned memory)로 옮긴 뒤 → H2D(Host-to-Device) 전송을 하므로, 빈번한 메모리 할당/해제가 발생한다.

**최적화:** 초기화 시 고정 크기의 디바이스 텐서를 미리 할당해 두고, decode 단계에서 그 텐서를 직접 채워 재사용한다.

```python
# 초기화 시
self._decode_input_ids = torch.zeros(max_seqs, dtype=torch.long, device=self.device)
self._decode_positions = torch.zeros(max_seqs, dtype=torch.long, device=self.device)
self._decode_slot_mapping = torch.zeros(max_seqs, dtype=torch.int32, device=self.device)
self._decode_context_lens = torch.zeros(max_seqs, dtype=torch.int32, device=self.device)
```

**효과:** Decode 단계에서 매 스텝 발생하던 텐서 생성 4회 + 고정 메모리 할당 + GC(가비지 컬렉션) 압력을 제거한다.

> 💡 **초심자 노트:** per-step(스텝마다) 텐서 할당이 느린 이유는, decode는 토큰을 1개씩 생성하느라 매우 짧은 스텝이 수천 번 반복되는데, 매 스텝 메모리를 새로 할당·해제하면 그 관리 비용이 실제 연산 시간을 압도하기 때문이다. 입력 형상(배치 크기)이 매 스텝 거의 동일하므로, 버퍼를 한 번 잡아두고 값만 덮어쓰면(in-place) 할당 비용이 0에 수렴한다. `pinned memory`는 CPU↔NPU 전송을 빠르게 하려고 페이지가 고정된 호스트 메모리인데, 이것을 매번 새로 잡는 것도 비싸다.

#### 3.2 핫 패스(hot path) 계측 오버헤드 제거

**문제:** `execute_batch`의 CUDA Event 기반 타이밍 측정은 NPU에서 무효이며 동기화 오버헤드를 유발한다.

**최적화:** CUDA Event 관련 코드를 제거하여 추론 경로를 깔끔하게 유지한다.

#### 3.3 샘플링 파라미터 최적화

**문제:** `_sample_tokens`는 매 스텝마다 `torch.tensor([list])`로 샘플링 파라미터 텐서를 생성한다.

**최적화:** `torch.empty` + 원소 단위 채우기를 사용하여, 중간 Python 리스트 생성을 피한다.

#### 3.4 NPU 컴파일 모드 설정

`npu_set_compile_mode(jit_compile=False)`를 새로 추가하여 eager(즉시) 실행 모드의 안정성을 보장한다.

---

### 4. 페이지드 어텐션(paged attention) 최적화 (`page_attention.py`, `attention_gather.py`)

#### 4.1 위치 그리드 캐싱

**문제:** `PageAttention`과 `BufferedPageAttention`은 호출될 때마다 `torch.arange` 위치 텐서를 생성한다.

**최적화:** 두 클래스 모두 `_seq_pos_cache`를 도입하여, 이미 생성한 위치 그리드를 캐싱한다.

**효과:** 8 배치 decode의 경우, 매 스텝 약 8회의 `torch.arange` 커널 실행을 줄인다.

---

### 5. 회전 위치 인코딩(rotary position encoding) 최적화 (`rotary_embedding.py`)

#### 5.1 NPU RoPE 커널 기본 활성화

**문제:** `npu_rotary_mul` 커널이 기본적으로 꺼져 있어(활성화하려면 `MINIVLLM_USE_NPU_ROPE=1` 필요), 사용자가 수동으로 켜야 했다.

**최적화:** 기본 활성화로 변경하여 opt-out 방식으로 전환한다(`MINIVLLM_USE_NPU_ROPE=0`으로 끔).

**효과:** 순수 PyTorch 구현을 대체하여, NPU 하드웨어로 가속되는 융합(fused) 회전 곱셈을 활용한다.

> 💡 **초심자 노트:** RoPE(Rotary Position Embedding, 회전 위치 임베딩)는 토큰의 위치 정보를 Query/Key 벡터를 회전시키는 방식으로 주입하는 기법이다. **융합 커널(fused kernel)**이 빠른 이유는, RoPE를 순수 PyTorch로 구현하면 곱셈·덧셈·회전 등 여러 연산이 각각 별도 커널로 나뉘고 그때마다 텐서가 메모리(HBM)를 왕복하는데, 융합 커널은 이 연산들을 하나의 커널로 묶어 중간 결과를 빠른 온칩 메모리에 두고 처리하므로 메모리 왕복(round-trip)이 크게 줄기 때문이다. `npu_rotary_mul`은 이 RoPE 회전을 NPU 하드웨어가 한 번에 처리하는 융합 커널이다.

#### 5.2 형상(shape) 연산 축소

**최적화:** cos/sin의 shape 검사, expand, contiguous 연산을 더 적은 단계로 통합한다.

---

### 6. RMSNorm 최적화 (`layernorm.py`)

#### 6.1 In-place(제자리) 잔차(residual) 덧셈

**문제:** `add_rms_forward`의 `x + residual`은 중간 텐서를 생성한다.

**최적화:** `x`가 연속일 때 `x.add_(residual)` in-place 연산을 사용하여, 중간 텐서 할당을 피한다.

```python
x = x.add_(residual) if x.is_contiguous() else x + residual
```

**효과:** 매 레이어·매 스텝마다 텐서 할당 1회를 줄인다(28층 모델 기준, 매 스텝 56회 할당 감소).

> 💡 **초심자 노트:** RMSNorm(Root Mean Square Normalization)은 LayerNorm을 단순화한 정규화 기법으로, 트랜스포머 각 블록에서 활성값을 안정화한다. `x + residual`처럼 새 텐서를 만드는 연산은 메모리를 새로 할당하지만, `x.add_(residual)`(끝에 `_`가 붙은 in-place 버전)은 기존 `x` 메모리에 결과를 덮어써서 할당을 아낀다. 단, in-place는 원본을 파괴하므로 그 텐서가 다른 곳에서 더 쓰이지 않고 메모리 레이아웃이 연속(contiguous)일 때만 안전하다.

---

### 7. NPU Flash Attention 마스크 캐싱 (`npu_flash_attention.py`)

#### 7.1 2의 거듭제곱(power-of-2) 마스크 크기

**문제:** 마스크가 실제 크기(size)에 맞춰 할당되어, 서로 다른 시퀀스 길이마다 다른 마스크를 생성한다.

**최적화:** 마스크 크기를 2의 거듭제곱으로 올림(round up)하여, 여러 시퀀스 길이에 걸친 캐시 적중률(cache hit rate)을 높인다.

```python
new_size = 1 << (new_size - 1).bit_length()
```

> 💡 **초심자 노트:** 마스크를 실제 길이에 딱 맞춰 만들면 길이가 1만 달라도 새 마스크를 만들어야 해 캐시 적중률이 낮다. 크기를 2의 거듭제곱(예: 130 → 256)으로 올려 두면, 그 범위 안의 모든 길이가 같은 마스크 버킷을 공유하게 되어 한 번 만든 마스크를 재사용할 확률이 높아진다. `1 << (n-1).bit_length()`는 n 이상인 가장 작은 2의 거듭제곱을 구하는 비트 연산 관용구다.

---

## 최적화 효과 요약

| 최적화 분류 | 영향 범위 | 주요 효과 |
|---------|---------|---------|
| 마스크/그리드 캐싱 | 매 스텝·매 레이어 | 커널 실행 감소 |
| 텐서 사전 할당 | 매 decode 스텝 | 메모리 할당 제거 |
| dtype 일괄 변환 | 매 스텝·매 레이어 | `.to()` 호출 감소 |
| In-place RMSNorm | 매 스텝·매 레이어×2 | 중간 텐서 감소 |
| NPU RoPE 기본 활성화 | 매 스텝·매 레이어 | 하드웨어 가속 RoPE |
| `index_copy_` 간소화 | 매 스텝·매 레이어 | 조건 분기 감소 |

---

## 활성화된 NPU 전용 연산자

| 연산자 | 출처 | 용도 |
|------|------|------|
| `npu_rms_norm` | torch_npu | RMSNorm 융합 계산 |
| `npu_rotary_mul` | torch_npu | RoPE 회전 곱셈 |
| `npu_swiglu` | torch_npu | SwiGLU 활성화 함수 |
| `npu_fusion_attention` | torch_npu | Prefill 어텐션 |
| `npu_incre_flash_attention` | torch_npu | Decode 증분(incremental) 어텐션 |
| `npu_fused_infer_attention_score` | torch_npu | 통합 추론 어텐션 |
| `scaled_dot_product_attention` | PyTorch | SDPA (GQA 폴백) |

> 💡 **초심자 노트:** SwiGLU(Swish-Gated Linear Unit)는 트랜스포머 MLP에서 쓰이는 게이트형 활성화 함수로, 두 개의 선형 변환과 Swish 게이트를 결합한다. `npu_swiglu`는 이 과정을 융합 커널로 처리한다. GQA(Grouped-Query Attention, 그룹 쿼리 어텐션)는 여러 Query 헤드가 Key/Value 헤드를 그룹 단위로 공유해 KV 캐시 용량과 메모리 대역폭을 줄이는 기법이다. 표 마지막 줄의 SDPA(Scaled Dot-Product Attention)는 NPU 전용 융합 커널을 쓸 수 없는 GQA 상황에서 사용하는 표준 PyTorch 어텐션 폴백(fallback) 경로다.
