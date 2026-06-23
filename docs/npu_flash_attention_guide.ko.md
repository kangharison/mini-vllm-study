# NPU Flash Attention 사용 가이드

> 이 문서는 [`npu_flash_attention_guide.md`](npu_flash_attention_guide.md)(원문, 중국어)의 한국어 번역본이다.
> 초심자를 위한 보충 설명은 `> 💡 초심자 노트:` 블록으로 표시했다.

## 1. 빠른 시작

### 1.1 NPU Flash Attention이란

NPU Flash Attention은 화웨이 어센드(Ascend) NPU가 제공하는 고성능 어텐션(attention) 연산 연산자 라이브러리로, 트랜스포머(Transformer) 모델의 셀프 어텐션(self-attention) 계산을 위해 설계되었다. 플래시 어텐션(FlashAttention) 알고리즘의 아이디어에 기반하여, 하드웨어 수준의 최적화를 통해 뚜렷한 성능 향상을 달성한다:

- 🚀 **성능 향상**: 표준 구현 대비 2~4배 향상
- 💾 **메모리 최적화**: 플래시 어텐션 알고리즘으로 메모리 점유량을 O(N)으로 낮춤
- 🔧 **다중 시나리오 지원**: 학습, 추론, 양자화 전 시나리오 커버
- ⚡ **하드웨어 가속**: 어센드 NPU의 연산력과 저장 계층 구조를 충분히 활용

> 💡 **초심자 노트:** 어텐션이란 한 토큰이 문장 안의 다른 토큰들을 "얼마나 주목할지"를 계산하는 연산이다. 각 토큰은 세 가지 벡터를 만든다 — Query(Q, 내가 찾는 것), Key(K, 내가 가진 특징), Value(V, 실제로 전달할 정보). 어텐션의 핵심 식은 `softmax(QK^T / √d) · V`인데, 직관적으로는 (1) 내 Q와 모든 토큰의 K를 내적해 "유사도 점수"를 구하고, (2) softmax로 점수를 0~1 확률 가중치로 바꾼 뒤, (3) 그 가중치로 각 토큰의 V를 가중 평균한다. 즉 "관련 있는 토큰의 정보를 더 많이 섞어오는" 연산이다.

> 💡 **초심자 노트:** 플래시 어텐션(FlashAttention)의 핵심 아이디어는 거대한 어텐션 행렬(`QK^T`, 크기 N×N)을 메모리에 전부 올리지 않는 것이다. 시퀀스가 길어지면 이 N×N 행렬이 폭발적으로 커지는데, 플래시 어텐션은 Q/K/V를 작은 블록(타일)으로 쪼개 블록 단위로 부분 결과를 계산하고, "online-softmax"라는 기법으로 블록을 순회하며 점진적으로 결과를 누적한다. 덕분에 느린 HBM(고대역폭 메모리) 왕복을 크게 줄여 빠르면서도 메모리를 적게 쓴다.

### 1.2 환경 요구사항

| 구성 요소 | 최소 버전 | 권장 버전 | 설명 |
|------|----------|----------|------|
| **하드웨어 플랫폼** | Ascend 910B | Ascend 910B/A2/A3 | 학습용 시리즈 권장 |
| **운영체제** | Linux 3.10+ | Ubuntu 20.04/22.04 | 주요 Linux 배포판 지원 |
| **CANN** | 7.0 | 8.0.RC1+ | 어센드 컴퓨팅 아키텍처(Ascend Computing Architecture) |
| **PyTorch** | 2.1.0 | 2.3.0+ | torch_npu 확장 포함 |
| **Python** | 3.8 | 3.9/3.10 | 호환성이 더 우수 |

> 💡 **환경 빠른 검증**:
> ```python
> import torch
> import torch_npu
> print(f"PyTorch: {torch.__version__}")
> print(f"NPU가용: {torch.npu.is_available()}")
> ```

### 1.3 API 한눈에 보기

NPU Flash Attention은 완전한 어텐션 계산 솔루션을 제공하며, 사용 시나리오에 따라 크게 두 가지로 나뉜다:

#### 학습 시나리오
```python
torch_npu.npu_fusion_attention  # 융합 어텐션, 가변 길이 시퀀스 지원
```

#### 추론 시나리오
```python
torch_npu.npu_incre_flash_attention        # 증분 디코딩 (단일 token)
torch_npu.npu_prompt_flash_attention       # 최초 처리 (다중 tokens)
torch_npu.npu_fused_infer_attention_score  # 통합 추론 인터페이스 ⭐추천
torch_npu.npu_advance_step_flashattn       # vLLM 전용 인터페이스
```

> 💡 **초심자 노트:** LLM 추론은 두 단계로 나뉜다. **프리필(Prefill)** 은 프롬프트 전체(여러 토큰)를 한 번에 처리해 KV 캐시를 채우는 단계이고, **디코드(Decode)** 는 토큰을 하나씩 생성하는 단계다. 위 인터페이스가 둘로 나뉘는 이유가 여기 있다 — `npu_prompt_flash_attention`은 다중 토큰 프리필용, `npu_incre_flash_attention`은 단일 토큰 디코드용이다. KV 캐시는 이미 계산한 Key/Value를 저장해 두어 매 디코드 스텝마다 과거 토큰의 K/V를 다시 계산하지 않게 해준다. 그래서 어텐션과 KV 캐시는 항상 함께 따라다닌다.

## 2. 핵심 API 상세

### 2.1 학습 시나리오: `npu_fusion_attention`

모델 학습 단계에 적합하며, 완전한 어텐션 계산과 그래디언트 역전파(gradient backpropagation)를 지원한다.

#### 함수 시그니처
```python
torch_npu.npu_fusion_attention(
    query,               # [B,S,N,D] 또는 [T,N,D]
    key,                 # query와 동일
    value,               # query와 동일
    head_num,            # 어텐션 헤드 수
    input_layout,        # 데이터 레이아웃: "BSNH"/"BNSD"/"TND"
    pse=None,            # 위치 인코딩 오프셋
    atten_mask=None,     # 어텐션 마스크
    scale=1.0,           # 스케일링 계수, 권장 1/√D
    keep_prob=1.0,       # Dropout 확률
    sparse_mode=0,       # 희소 모드 (0-8)
    # ... 기타 고급 파라미터
) → (output, softmax_max, softmax_sum, ...)
```

> 💡 **초심자 노트:** 텐서 레이아웃(layout)은 4차원 텐서의 축 순서를 나타낸다. **B**atch(배치), **N**um-heads(헤드 수), **S**eq(시퀀스 길이), **D**im(헤드 차원)의 약자다. 그래서 `BNSD`는 [Batch, Num-heads, Seq, Dim] 순, `BSND`는 [Batch, Seq, Num-heads, Dim] 순이다. 데이터가 메모리에 어떤 순서로 배열되는지가 GPU/NPU 커널이 연속된 메모리를 효율적으로 읽을 수 있는지를 좌우하므로, 레이아웃 선택은 커널 성능에 직접적인 영향을 준다. 어센드 NPU에서는 `BNSD`가 내부적으로 가장 효율적이다.

#### 핵심 파라미터 설명

| 파라미터 | 타입 | 권장값 | 설명 |
|------|------|--------|------|
| `input_layout` | str | `"BNSD"` | 배치×헤드수×시퀀스×차원, NPU 최적 |
| `scale` | float | `1.0/math.sqrt(head_dim)` | 표준 스케일링 계수 |
| `sparse_mode` | int | `3` | 우하단 인과 마스크(causal mask), GPT 계열 모델에 적합 |
| `keep_prob` | float | `0.9` (학습) / `1.0` (추론) | Dropout 보존 확률 |

> 💡 **초심자 노트:** `scale`(softmax 스케일)은 `QK^T`를 √(head_dim)으로 나누는 값이다. 헤드 차원이 커지면 Q와 K의 내적 값이 커져 softmax가 너무 뾰족해지고(한 토큰에만 거의 100% 쏠림) 그래디언트가 사라진다. √d로 나눠 점수의 분산을 일정하게 유지해 학습을 안정화한다. `causal mask`(인과 마스크)는 토큰 i가 미래 토큰(i보다 뒤)을 보지 못하게 가리는 마스크다. 언어 모델은 다음 토큰을 예측해야 하므로 "정답"인 미래 토큰을 보면 안 되기 때문이다.

#### 사용 예시
```python
import torch
import torch_npu
import math

# 기본 설정
batch_size, seq_len, num_heads, head_dim = 2, 512, 8, 64
scale = 1.0 / math.sqrt(head_dim)

# 데이터 준비 (BNSD 레이아웃 권장)
query = torch.randn(batch_size, num_heads, seq_len, head_dim, dtype=torch.float16).npu()
key = torch.randn(batch_size, num_heads, seq_len, head_dim, dtype=torch.float16).npu()
value = torch.randn(batch_size, num_heads, seq_len, head_dim, dtype=torch.float16).npu()

# 융합 어텐션 호출
output, softmax_max, softmax_sum, _, _, _, _ = torch_npu.npu_fusion_attention(
    query, key, value,
    head_num=num_heads,
    input_layout="BNSD",
    scale=scale,
    keep_prob=0.9,  # 학습 시 dropout 활성화
    sparse_mode=3   # 인과 마스크
)

print(f"출력 형상: {output.shape}")  # [2, 8, 512, 64]
```

#### 가변 길이 시퀀스 지원
```python
# TND 레이아웃은 가변 길이 시퀀스에 사용
total_tokens = 1000  # 배치 내 모든 token의 총합
query = torch.randn(total_tokens, num_heads, head_dim, dtype=torch.float16).npu()
key = torch.randn(total_tokens, num_heads, head_dim, dtype=torch.float16).npu()
value = torch.randn(total_tokens, num_heads, head_dim, dtype=torch.float16).npu()

# 실제 시퀀스 길이 (누적값 아님)
actual_seq_qlen = [100, 200, 150, 550]  # 4개 시퀀스의 실제 길이
actual_seq_kvlen = [100, 200, 150, 550]

output, *_ = torch_npu.npu_fusion_attention(
    query, key, value,
    head_num=num_heads,
    input_layout="TND",  # 가변 길이 시퀀스 전용 레이아웃
    scale=scale,
    actual_seq_qlen=actual_seq_qlen,
    actual_seq_kvlen=actual_seq_kvlen,
    sparse_mode=0
)
```

### 2.2 추론 시나리오: 통합 인터페이스 `npu_fused_infer_attention_score`

**사용 권장** - 최적의 계산 분기를 자동으로 선택하며, prefill과 decode 단계를 동시에 지원한다.

#### 적응형 로직
```mermaid
graph TD
    A[Query 시퀀스 길이=1?] -->|예| B[증분 분기<br/>npu_incre_flash_attention]
    A -->|아니오| C[전량 분기<br/>npu_prompt_flash_attention]
    B --> D[Attention 결과 출력]
    C --> D
```

#### 함수 시그니처
```python
torch_npu.npu_fused_infer_attention_score(
    query, key_cache, value_cache,
    *,
    num_heads,
    scale_value,
    input_layout="BNSD",
    actual_seq_lengths=None,      # 각 시퀀스의 유효 길이
    actual_seq_lengths_kv=None,   # KV 시퀀스 길이
    sparse_mode=3,                # 인과 마스크
    pre_tokens=65535,             # 앞으로 볼 수 있는 token 수
    next_tokens=0,                # 뒤로 볼 수 있는 token 수
    softmax_lse_flag=False        # log-sum-exp 반환 여부
) → (attention_output, [optional] lse)
```

#### 완전한 추론 예시
```python
import torch
import torch_npu
import math

class NPUAttentionEngine:
    """NPU Flash Attention 추론 엔진"""

    def __init__(self, num_heads: int, head_dim: int):
        self.num_heads = num_heads
        self.head_dim = head_dim
        self.scale = 1.0 / math.sqrt(head_dim)

    def unified_inference(self, query, key_cache, value_cache, seq_length):
        """통합 추론 인터페이스 - prefill/decode 자동 선택"""
        return torch_npu.npu_fused_infer_attention_score(
            query, key_cache, value_cache,
            num_heads=self.num_heads,
            scale_value=self.scale,
            input_layout="BNSD",
            actual_seq_lengths=[seq_length],
            actual_seq_lengths_kv=[seq_length],
            sparse_mode=3,  # causal mask
            pre_tokens=65535,
            next_tokens=0,
            softmax_lse_flag=True  # 수치 안정성 정보 획득
        )

# 사용 예시
engine = NPUAttentionEngine(num_heads=8, head_dim=64)

# KV Cache 초기화
max_kv_len = 1024
key_cache = torch.randn(1, max_kv_len, 8, 64, dtype=torch.float16).npu()
value_cache = torch.randn(1, max_kv_len, 8, 64, dtype=torch.float16).npu()

# Prefill 단계 - 전체 prompt 처리
prefill_query = torch.randn(1, 64, 8, 64, dtype=torch.float16).npu()  # 64개 token
prefill_out, prefill_lse = engine.unified_inference(
    prefill_query, key_cache[:, :64], value_cache[:, :64], 64
)

# Decode 단계 - token 하나씩 생성
decode_query = torch.randn(1, 1, 8, 64, dtype=torch.float16).npu()  # 1개 token
decode_out, decode_lse = engine.unified_inference(
    decode_query, key_cache, value_cache, 65  # 64+1=65
)
```

> 💡 **초심자 노트:** 여기서 `softmax_lse_flag`가 반환하는 LSE(log-sum-exp)는 플래시 어텐션이 블록 단위로 online-softmax를 계산할 때 사용하는 정규화 항이다. softmax는 큰 지수 값에서 오버플로가 나기 쉬운데, LSE를 추적하면 블록을 순회하며 수치적으로 안정하게 부분 결과를 합칠 수 있다. 통합 인터페이스는 Query 시퀀스 길이가 1이면(= 디코드, 토큰 하나만 생성) 자동으로 증분 분기를, 1보다 크면(= 프리필, 프롬프트 전체) 전량 분기를 선택한다.

### 2.3 전용 추론 인터페이스

#### `npu_prompt_flash_attention` - 최초 처리
```python
# prefill 단계 전용
prefill_out = torch_npu.npu_prompt_flash_attention(
    query, key, value,
    num_heads=8,
    scale_value=scale,
    input_layout="BNSD",
    sparse_mode=3,  # causal mask
    pre_tokens=65535,
    next_tokens=0
)
```

#### `npu_incre_flash_attention` - 증분 디코딩
```python
# decode 단계 전용 (그래프 모드 필요)
decode_out = torch_npu.npu_incre_flash_attention(
    query, key_cache, value_cache,
    num_heads=8,
    scale_value=scale,
    input_layout="BNSD",
    actual_seq_lengths=[current_length]
)
```

#### `npu_advance_step_flashattn` - vLLM 전용
```python
# vLLM 스타일의 step attention
torch_npu.npu_advance_step_flashattn(
    input_tokens, sampled_token_ids, positions,
    seq_lengths, slot_mapping, block_tables,
    num_seqs, num_queries, block_size
)
```

## 3. 버전 호환성과 발전

### 3.1 API 발전 과정

| 버전 | 신규 API | 주요 특성 | 적용 시나리오 |
|------|---------|----------|----------|
| **PyTorch 2.1** | `fusion_attention`, `incre_flash_attention` | 기본 학습/추론 지원 | 전통적 시나리오 |
| **PyTorch 2.3+** | `prompt_flash_attention`, `fused_infer_attention_score` | 통합 추론 인터페이스 | 프로덕션 사용 권장 |
| **PyTorch 2.5+** | `advance_step_flashattn` | vLLM 통합, PageAttention | 고급 서비스 배포 |

### 3.2 하드웨어 지원 매트릭스

| 하드웨어 모델 | 학습 | 추론 | 양자화 | PageAttention | 권장 용도 |
|----------|------|------|------|---------------|----------|
| **Atlas 200I A2** | ❌ | ✅ | 기본 | ❌ | 엣지 추론 |
| **Atlas 300I A2** | ❌ | ✅ | 완성 | ❌ | 클라우드 추론 |
| **Atlas 300T A2** | ✅ | ✅ | 완성 | 부분 | 학습·추론 |
| **Atlas 800 A2** | ✅ | ✅ | 완성 | ✅ | 기업급 학습 |
| **Atlas 900 A3** | ✅ | ✅ | 최적 | ✅ | 초대규모 |

### 3.3 업그레이드 가이드

#### 2.1에서 2.3+로 업그레이드
```python
# 구버전 (2.1)
def old_inference(query, key_cache, value_cache, seq_len):
    if query.shape[1] == 1:  # 단일 token
        return torch_npu.npu_incre_flash_attention(query, key_cache, value_cache)
    else:
        raise NotImplementedError("Prefill not supported")

# 신버전 (2.3+) - 권장
def new_inference(query, key_cache, value_cache, seq_len):
    return torch_npu.npu_fused_infer_attention_score(
        query, key_cache, value_cache,
        actual_seq_lengths=[seq_len],
        sparse_mode=3  # 분기 자동 선택
    )
```

## 4. 고급 기능과 최적화

### 4.1 희소 모드 상세

NPU Flash Attention은 8가지 희소 모드(sparse mode)를 제공하며, 시나리오별로 최적화되어 있다:

| 모드 | 이름 | 적용 시나리오 | 설명 |
|------|------|----------|------|
| `0` | DefaultMask | 범용 시나리오 | atten_mask에 따라 판단 |
| `1` | AllMask | 완전 어텐션 | 마스크 제약 없음 |
| `2` | LeftUpCausal | 인과 변형 | 좌상단 정렬 인과 마스크 |
| `3` | RightDownCausal | **권장** | 표준 우하단 인과 마스크 |
| `4` | Band | 국소 어텐션 | 대역폭 마스크, 긴 시퀀스에 적합 |
| `5` | Prefix | 접두사 모드 | 비압축 접두사 어텐션 |
| `6` | Prefix | 접두사 모드 | 압축 접두사 어텐션 |
| `7` | Varlen | 가변 길이 최적화 | mode3 기반 가변 길이 시퀀스 |
| `8` | Varlen | 가변 길이 최적화 | mode2 기반 가변 길이 시퀀스 |

```python
# 권장 설정 예시
configs = {
    "gpt_training": {"sparse_mode": 3, "pre_tokens": 65535, "next_tokens": 0},
    "bert_training": {"sparse_mode": 0, "atten_mask": segment_mask},
    "local_attention": {"sparse_mode": 4, "pre_tokens": 128, "next_tokens": 128},
    "prefix_lm": {"sparse_mode": 5, "pre_tokens": 65535, "next_tokens": 128}
}
```

> 💡 **초심자 노트:** 인과 마스크에 "좌상단(LeftUp)"과 "우하단(RightDown)" 두 정렬이 있는 이유는, Query와 Key의 길이가 다를 수 있기 때문이다(예: KV 캐시에 과거 토큰이 쌓인 상태에서 새 토큰 몇 개만 Query로 들어올 때). 마스크 삼각형을 행렬의 어느 모서리에 맞추느냐에 따라 "어떤 Query가 어떤 Key까지 볼 수 있는가"의 경계가 달라진다. GPT 계열의 일반적인 자기회귀 생성에는 우하단 정렬(`sparse_mode=3`)이 표준이다.

### 4.2 양자화 추론

FP16→INT8/FP8 양자화를 지원하여 메모리 점유량을 뚜렷하게 줄인다:

```python
def quantized_inference():
    """양자화 추론 예시"""
    batch_size, seq_len, num_heads, head_dim = 1, 1, 8, 64

    # Query는 FP16 유지, KV는 INT8 사용
    query = torch.randn(batch_size, seq_len, num_heads, head_dim, dtype=torch.float16).npu()
    key_int8 = torch.randint(-128, 127, (1, 100, num_heads, head_dim), dtype=torch.int8).npu()
    value_int8 = torch.randint(-128, 127, (1, 100, num_heads, head_dim), dtype=torch.int8).npu()

    # 양자화 파라미터
    dequant_scale = torch.tensor(1.0/127.0, dtype=torch.float32).npu()
    quant_scale = torch.tensor(127.0, dtype=torch.float32).npu()
    quant_offset = torch.tensor(0.0, dtype=torch.float32).npu()

    # 양자화 추론
    output = torch_npu.npu_incre_flash_attention(
        query, key_int8, value_int8,
        dequant_scale1=dequant_scale,    # 첫 번째 역양자화
        quant_scale2=quant_scale,        # 두 번째 양자화
        quant_offset2=quant_offset,     # 두 번째 오프셋
        num_heads=num_heads,
        scale_value=1.0 / math.sqrt(head_dim)
    )

    return output  # 메모리 점유량 약 50% 감소
```

### 4.3 PageAttention과 KV Cache 최적화

고동시성 추론 시나리오에 적합하며, 블록 단위 관리를 통해 메모리 사용을 최적화한다:

```python
class PageAttentionManager:
    """PageAttention KV Cache 관리자"""

    def __init__(self, block_size=16):
        self.block_size = block_size

    def allocate_blocks(self, max_blocks_per_seq=64):
        """블록 매핑 테이블 할당"""
        num_seqs = 4
        block_tables = torch.full((num_seqs, max_blocks_per_seq), -1, dtype=torch.int64).npu()

        # 각 시퀀스에 물리 블록 할당
        for i in range(num_seqs):
            for j in range(max_blocks_per_seq):
                block_tables[i, j] = i * max_blocks_per_seq + j

        return block_tables

    def attention_with_blocks(self, query, key_cache, value_cache,
                              seq_lengths, block_tables):
        """PageAttention을 사용한 어텐션 계산"""
        return torch_npu.npu_incre_flash_attention(
            query, key_cache, value_cache,
            block_table=block_tables,
            actual_seq_lengths=seq_lengths,
            block_size=self.block_size,
            num_heads=self.num_heads,
            scale_value=self.scale,
            input_layout="BNSD"
        )

# 사용 예시
manager = PageAttentionManager(block_size=16)
block_tables = manager.allocate_blocks()

# 더 효율적인 KV Cache 관리, 메모리 활용률 60%+ 향상
output = manager.attention_with_blocks(
    query, key_cache, value_cache,
    seq_lengths=torch.tensor([64, 128, 256, 512]),
    block_tables=block_tables
)
```

> 💡 **초심자 노트:** PageAttention은 KV 캐시를 고정 크기 **블록**(여기서는 16 토큰)으로 쪼개 운영체제의 페이징처럼 관리하는 기법이다. 시퀀스마다 연속된 큰 메모리를 통째로 잡으면 길이를 미리 모를 때 메모리가 낭비되고 단편화되는데, 블록 단위로 필요할 때만 할당하면 이를 해결한다. `block_table`은 "이 시퀀스의 N번째 논리 블록이 실제로 어느 물리 블록에 있는가"를 알려주는 페이지 테이블 역할을 한다.

### 4.4 성능 튜닝 모범 사례

#### 데이터 레이아웃 최적화
```python
def optimize_layout(query, key, value):
    """데이터 레이아웃 최적화 가이드"""

    # ✅ 권장: BNSD 레이아웃 - NPU 내부 최적
    if query.shape[1] == query.shape[-1]:  # BNSD 여부 확인
        return query, key, value

    # ❌ 회피: BSH 레이아웃 - 변환 필요
    if query.dim() == 3 and query.shape[-1] % query.shape[1] == 0:
        num_heads = query.shape[1]
        head_dim = query.shape[-1] // num_heads
        batch_size, seq_len = query.shape[0], query.shape[-1] // (num_heads * head_dim)

        query = query.view(batch_size, num_heads, seq_len, head_dim)
        key = key.view(batch_size, num_heads, seq_len, head_dim)
        value = value.view(batch_size, num_heads, seq_len, head_dim)

    return query.contiguous(), key.contiguous(), value.contiguous()
```

#### 메모리 최적화 전략
```python
def memory_efficient_attention(query, key, value, **kwargs):
    """메모리 최적화 전략"""

    # 1. 그래디언트 체크포인트 - 학습 시 VRAM 절약
    if kwargs.get('training', False):
        return torch.utils.checkpoint.checkpoint(
            torch_npu.npu_fusion_attention,
            query, key, value,
            use_reentrant=False,
            **kwargs
        )

    # 2. 블록 단위 처리 - 긴 시퀀스
    seq_len = query.shape[2] if query.dim() == 4 else query.shape[1]
    if seq_len > 4096:
        return chunked_attention(query, key, value, chunk_size=2048)

    # 3. 양자화 추론 - 메모리 제약 상황
    if kwargs.get('quantize', False):
        return quantized_inference(query, key, value)

    # 표준 계산
    return torch_npu.npu_fusion_attention(query, key, value, **kwargs)
```

## 5. 실제 응용 시나리오

### 5.1 대규모 언어 모델 추론

#### 시나리오 특징
- 7B-70B 파라미터 규모 모델 지원
- 고동시성 요청 처리
- 저지연 요구사항

#### 구현 방안
```python
class LLMInferenceService:
    """대규모 언어 모델 추론 서비스"""

    def __init__(self, model_config):
        self.attention = NPUAttentionEngine(
            num_heads=model_config.num_heads,
            head_dim=model_config.head_dim
        )
        self.kv_cache = KVCacheManager(
            max_batch_size=model_config.max_batch_size,
            max_seq_len=model_config.max_seq_len,
            block_size=16
        )

    def generate_batch(self, input_ids_list, max_new_tokens=100):
        """배치 생성 - 다중 시퀀스 병렬 지원"""
        batch_size = len(input_ids_list)

        # Prefill 단계 - 모든 prompt 병렬 처리
        prefill_results = []
        for i, input_ids in enumerate(input_ids_list):
            seq_len = len(input_ids)
            query, key, value = self.model.encode(input_ids)

            # KV Cache 할당 획득
            kv_slot = self.kv_cache.allocate(i, seq_len + max_new_tokens)

            # Prefill 계산
            prefill_out = self.attention.unified_inference(
                query, key, value, seq_len
            )
            prefill_results.append(prefill_out)

            # KV Cache 갱신
            self.kv_cache.update(i, key, value, 0, seq_len)

        # Decode 단계 - token 하나씩 생성
        generated_tokens = [[] for _ in range(batch_size)]

        for step in range(max_new_tokens):
            decode_queries = []
            seq_lengths = []

            for i in range(batch_size):
                # 다음 token의 query 획득
                next_query = self.model.get_next_query(i, step)
                decode_queries.append(next_query)
                seq_lengths.append(len(input_ids_list[i]) + step)

            # 배치 decode
            batch_decode_out = batch_decode_step(
                decode_queries, seq_lengths, self.kv_cache
            )

            # 디코딩 및 갱신
            for i, decode_out in enumerate(batch_decode_out):
                next_token = self.model.decode(decode_out)
                generated_tokens[i].append(next_token)

                # KV Cache 갱신
                next_kv = self.model.get_kv(i, step + 1)
                self.kv_cache.update(i, next_kv[0], next_kv[1],
                                   len(input_ids_list[i]) + step, 1)

        return generated_tokens

# 성능 이득
# - 처리량: CPU 대비 8-12x 향상
# - 메모리: KV Cache 점유량 60% 감소
# - 지연: 첫 token 지연 -40%, 후속 token 지연 -70%
```

### 5.2 멀티모달 모델 학습

#### 시나리오 특징
- 비전-언어 결합 학습
- 모달리티별 어텐션 패턴 차이
- 큰 메모리 요구량

#### 구현 방안
```python
class MultimodalAttentionTrainer:
    """멀티모달 어텐션 트레이너"""

    def __init__(self):
        self.text_attention = NPUAttentionEngine(num_heads=12, head_dim=64)
        self.vision_attention = NPUAttentionEngine(num_heads=16, head_dim=64)

    def forward(self, text_input, vision_input):
        """멀티모달 순전파"""
        # 텍스트 분기 - 표준 인과 어텐션
        text_qkv = self.text_projection(text_input)
        text_output = torch_npu.npu_fusion_attention(
            *text_qkv,
            head_num=12,
            input_layout="BNSD",
            scale=1.0/math.sqrt(64),
            keep_prob=0.1,  # 학습 dropout
            sparse_mode=3  # causal mask
        )[0]

        # 비전 분기 - 국소 어텐션이 이미지에 더 적합
        vision_qkv = self.vision_projection(vision_input)
        vision_output = torch_npu.npu_fusion_attention(
            *vision_qkv,
            head_num=16,
            input_layout="BNSD",
            scale=1.0/math.sqrt(64),
            keep_prob=0.1,
            sparse_mode=4  # band attention for local features
        )[0]

        # 멀티모달 융합
        fused_output = self.fusion_layer(text_output, vision_output)
        return fused_output

# 학습 효과
# - 속도: 표준 어텐션 대비 3.5x 향상
# - VRAM: 45% 감소, 더 큰 batch 지원
# - 수렴성: 수치 정밀도 일관
```

### 5.3 긴 텍스트 처리

#### 시나리오 도전 과제
- 시퀀스 길이 8K-32K tokens
- 메모리 요구량 O(N²) 증가
- 효율적인 압축 전략 필요

#### 해결 방안
```python
class LongTextProcessor:
    """긴 텍스트 처리기"""

    def __init__(self, seq_len_threshold=4096):
        self.threshold = seq_len_threshold

    def adaptive_attention(self, query, key, value):
        """적응형 어텐션 전략"""
        seq_len = query.shape[2] if query.dim() == 4 else query.shape[1]

        if seq_len <= self.threshold:
            # 짧은 시퀀스: 표준 인과 어텐션
            return self.standard_attention(query, key, value)
        else:
            # 긴 시퀀스: 계층적 처리
            return self.hierarchical_attention(query, key, value, seq_len)

    def hierarchical_attention(self, query, key, value, seq_len):
        """계층적 어텐션 - 초장 시퀀스 처리"""
        chunk_size = self.threshold // 2
        num_chunks = (seq_len + chunk_size - 1) // chunk_size

        outputs = []

        for i in range(num_chunks):
            start = i * chunk_size
            end = min((i + 1) * chunk_size, seq_len)

            # 국소 어텐션
            local_q, local_k, local_v = self.extract_chunk(query, key, value, start, end)
            local_out = torch_npu.npu_fusion_attention(
                local_q, local_k, local_v,
                head_num=self.num_heads,
                input_layout="BNSD",
                scale=self.scale,
                sparse_mode=4  # band attention for local context
            )[0]

            outputs.append(local_out)

        # 전역 요약 어텐션
        if num_chunks > 1:
            global_out = self.global_summary_attention(outputs)
            return torch.cat([global_out] + outputs[1:], dim=2)

        return torch.cat(outputs, dim=2)

# 성능 최적화
# - 메모리: O(N²)에서 O(N)으로 감소
# - 속도: 긴 시퀀스 처리 5-8x 향상
# - 정밀도: 완전 어텐션과 동등 수준 유지
```

## 6. 자주 묻는 문제와 트러블슈팅

### 6.1 기본 문제 진단

#### 문제1: 입력 형상 불일치
```python
# 잘못된 예시
query = torch.randn(2, 8, 512, 64)  # BNSD
out = torch_npu.npu_fusion_attention(
    query, key, value,
    input_layout="BSND"  # 오류: 실제 레이아웃과 불일치
)

# 올바른 해결
out = torch_npu.npu_fusion_attention(
    query, key, value,
    input_layout="BNSD"  # 실제 데이터 레이아웃과 일치
)
```

#### 문제2: 데이터 타입 불일치
```python
# 잘못된 예시
query = torch.randn(..., dtype=torch.float16).npu()
key = torch.randn(..., dtype=torch.float32).npu()  # 타입 불일치

# 올바른 해결
key = key.to(torch.float16)  # 데이터 타입 통일
value = value.to(torch.float16)
```

#### 문제3: 메모리 오버플로(OOM)
```python
def handle_oom(query, key, value, **kwargs):
    """OOM 처리 전략"""
    try:
        return torch_npu.npu_fusion_attention(query, key, value, **kwargs)
    except RuntimeError as e:
        if "out of memory" in str(e).lower():
            # 전략1: 배치 크기 축소
            if query.shape[0] > 1:
                smaller_batch = query.shape[0] // 2
                return process_in_chunks(
                    query[:smaller_batch], key[:smaller_batch],
                    value[:smaller_batch], **kwargs
                )

            # 전략2: 그래디언트 체크포인트
            return torch.utils.checkpoint.checkpoint(
                torch_npu.npu_fusion_attention,
                query, key, value,
                use_reentrant=False, **kwargs
            )
```

### 6.2 성능 최적화 체크리스트

```python
OPTIMIZATION_CHECKLIST = {
    "데이터 레이아웃": "BNSD 또는 TND 레이아웃 사용, BSH 회피",
    "차원 정렬": "head_dim을 16의 배수(64/128/256)로 설정",
    "희소 모드": "sparse_mode를 명시적으로 지정, bool mask 회피",
    "양자화 추론": "메모리 제약 시 INT8/FP8 양자화 사용",
    "PageAttention": "고동시성 시나리오에서 블록 관리 활성화",
    "API 선택": "추론 시나리오는 fused_infer_attention_score 우선 사용",
    "비동기 실행": "sync=False 설정으로 처리량 향상",
    "메모리 재사용": "KV Cache 재사용, 중복 계산 회피"
}

def verify_optimization(query, key, value, config):
    """최적화 검증 함수"""
    issues = []

    # 레이아웃 확인
    if config.get('input_layout') == 'BSH':
        issues.append("더 나은 성능을 위해 BNSD 레이아웃 사용 권장")

    # 차원 정렬 확인
    head_dim = query.shape[-1]
    if head_dim % 16 != 0:
        issues.append(f"head_dim={head_dim}이(가) 16정렬 미충족, {(head_dim//16+1)*16}로 패딩 권장")

    # 희소 모드 확인
    if config.get('sparse_mode') is None and config.get('atten_mask') is None:
        issues.append("sparse_mode 미지정, 성능에 영향 가능")

    return issues
```

### 6.3 버전 호환성 문제

#### API 가용성 확인
```python
def check_api_availability():
    """현재 환경이 지원하는 API 확인"""
    import torch_npu

    available_apis = []

    # 기본 API 확인
    if hasattr(torch_npu, 'npu_fusion_attention'):
        available_apis.append('npu_fusion_attention')

    if hasattr(torch_npu, 'npu_incre_flash_attention'):
        available_apis.append('npu_incre_flash_attention')

    # 신규 API 확인
    if hasattr(torch_npu, 'npu_fused_infer_attention_score'):
        available_apis.append('npu_fused_infer_attention_score')

    if hasattr(torch_npu, 'npu_prompt_flash_attention'):
        available_apis.append('npu_prompt_flash_attention')

    if hasattr(torch_npu, 'npu_advance_step_flashattn'):
        available_apis.append('npu_advance_step_flashattn')

    return available_apis

# 사용 예시
available = check_api_availability()
print(f"지원 API: {available}")

if 'npu_fused_infer_attention_score' in available:
    print("통합 추론 인터페이스 사용 권장")
elif 'npu_incre_flash_attention' in available:
    print("증분 추론 인터페이스 사용")
else:
    print("기본 학습 인터페이스만 지원")
```

## 7. 모범 사례와 배포 가이드

### 7.1 API 선택 결정 트리

```python
def choose_optimal_api(use_case, pytorch_version, environment="production"):
    """API 선택 결정기"""

    # 학습 시나리오
    if use_case == "training":
        return "npu_fusion_attention"

    # 추론 시나리오
    elif use_case == "inference":
        if pytorch_version >= "2.3":
            return "npu_fused_infer_attention_score"  # 최적 선택
        else:
            return "npu_incre_flash_attention"  # 호환 선택

    # vLLM 통합
    elif use_case == "vllm":
        if pytorch_version >= "2.5":
            return "npu_advance_step_flashattn"
        else:
            raise ValueError("vLLM需要PyTorch 2.5+支持")

    # 연구 개발
    elif use_case == "research":
        if pytorch_version >= "2.3":
            return "npu_fused_infer_attention_score"  # 기능 가장 완전
        else:
            return "npu_incre_flash_attention"  # 기본 안정

    else:
        raise ValueError(f"未知使用场景: {use_case}")

# 설정 생성기
def get_optimal_config(api_name, use_case):
    """최적 설정 파라미터 획득"""
    configs = {
        "npu_fusion_attention": {
            "training": {"keep_prob": 0.9, "sparse_mode": 3, "inner_precise": 1},
            "inference": {"keep_prob": 1.0, "sparse_mode": 3, "inner_precise": 0}
        },
        "npu_fused_infer_attention_score": {
            "inference": {"sparse_mode": 3, "softmax_lse_flag": True}
        },
        "npu_incre_flash_attention": {
            "inference": {"sync": False, "inner_precise": 0}
        }
    }

    return configs.get(api_name, {}).get(use_case, {})
```

### 7.2 프로덕션 환경 모니터링

```python
class ProductionMonitor:
    """프로덕션 환경 성능 모니터링"""

    def __init__(self):
        self.metrics = {
            "total_calls": 0,
            "total_time": 0.0,
            "memory_peak": 0.0,
            "error_count": 0,
            "oom_count": 0
        }

    def monitored_attention(self, query, key, value, api_func, **kwargs):
        """모니터링이 포함된 어텐션 계산"""
        import time
        start_time = time.perf_counter()
        start_memory = torch.npu.max_memory_allocated()

        try:
            result = api_func(query, key, value, **kwargs)

            # 성공 지표 갱신
            self.metrics["total_calls"] += 1
            self.metrics["total_time"] += time.perf_counter() - start_time
            current_memory = torch.npu.max_memory_allocated() - start_memory
            self.metrics["memory_peak"] = max(self.metrics["memory_peak"], current_memory)

            return result

        except RuntimeError as e:
            self.metrics["error_count"] += 1
            if "out of memory" in str(e).lower():
                self.metrics["oom_count"] += 1
            raise e

    def get_health_report(self):
        """헬스 리포트 생성"""
        if self.metrics["total_calls"] == 0:
            return {"status": "no_data", "message": "暂无调用记录"}

        avg_time = self.metrics["total_time"] / self.metrics["total_calls"]
        error_rate = self.metrics["error_count"] / self.metrics["total_calls"]
        oom_rate = self.metrics["oom_count"] / self.metrics["total_calls"]

        # 헬스 상태 판단
        if error_rate > 0.05:  # 에러율>5%
            status = "unhealthy"
        elif oom_rate > 0.01:  # OOM율>1%
            status = "warning"
        elif avg_time > 10.0:  # 평균 소요시간>10ms
            status = "warning"
        else:
            status = "healthy"

        return {
            "status": status,
            "metrics": {
                "total_calls": self.metrics["total_calls"],
                "avg_time_ms": round(avg_time * 1000, 2),
                "memory_peak_mb": round(self.metrics["memory_peak"] / 1024**2, 1),
                "error_rate": round(error_rate * 100, 2),
                "oom_rate": round(oom_rate * 100, 2)
            }
        }

# 모니터링 사용 예시
monitor = ProductionMonitor()

def safe_production_attention(query, key, value, **kwargs):
    """프로덕션 환경 안전 호출"""
    return monitor.monitored_attention(
        query, key, value,
        torch_npu.npu_fused_infer_attention_score,
        **kwargs
    )
```

### 7.3 내결함성과 폴백 전략

```python
class RobustAttentionEngine:
    """견고한 어텐션 엔진"""

    def __init__(self, fallback_to_cpu=True, fallback_to_torch=True):
        self.fallback_to_cpu = fallback_to_cpu
        self.fallback_to_torch = fallback_to_torch

    def safe_attention(self, query, key, value, api_func, **kwargs):
        """안전한 어텐션 계산, 다단계 폴백 지원"""

        # 1단계: NPU 네이티브 구현
        try:
            return api_func(query, key, value, **kwargs)

        except RuntimeError as npu_error:
            print(f"NPU계산실패: {npu_error}")

            # 2단계: CPU NPU 구현으로 폴백
            if self.fallback_to_cpu and "npu" in str(npu_error).lower():
                try:
                    query_cpu, key_cpu, value_cpu = query.cpu(), key.cpu(), value.cpu()
                    return api_func(query_cpu, key_cpu, value_cpu, **kwargs).to(query.device)
                except Exception as cpu_error:
                    print(f"CPU로 폴백 실패: {cpu_error}")

            # 3단계: PyTorch 표준 구현
            if self.fallback_to_torch:
                try:
                    print("PyTorch 표준 구현으로 폴백")
                    return torch.nn.functional.scaled_dot_product_attention(
                        query, key, value, **kwargs
                    )
                except Exception as torch_error:
                    print(f"PyTorch 구현 실패: {torch_error}")

            # 폴백 불가, 원래 예외 재발생
            raise npu_error

    def adaptive_batch_size(self, query, key, value, max_batch_size=32):
        """적응형 배치 크기, OOM 회피"""
        original_batch = query.shape[0]

        for batch_size in range(min(max_batch_size, original_batch), 0, -1):
            try:
                if batch_size == original_batch:
                    return self.safe_attention(query, key, value, torch_npu.npu_fusion_attention)
                else:
                    # 분할 처리
                    outputs = []
                    for i in range(0, original_batch, batch_size):
                        end = min(i + batch_size, original_batch)
                        batch_output = self.safe_attention(
                            query[i:end], key[i:end], value[i:end],
                            torch_npu.npu_fusion_attention
                        )
                        outputs.append(batch_output)
                    return torch.cat(outputs, dim=0)

            except RuntimeError as e:
                if "out of memory" in str(e).lower() and batch_size > 1:
                    continue  # 더 작은 배치 시도
                else:
                    raise e

        raise RuntimeError("적절한 배치 크기를 찾을 수 없음")
```

> 💡 **초심자 노트:** 여기서 폴백 마지막 단계로 쓰이는 `torch.nn.functional.scaled_dot_product_attention`(SDPA)는 PyTorch가 기본 제공하는 표준 어텐션 함수다. NPU 전용 커널이 실패하더라도 이 함수로 동일한 `softmax(QK^T/√d)·V` 계산을 수행할 수 있어, 정확도를 희생하지 않고 안전망 역할을 한다. NPU 통합 플래시 어텐션이 일부 구성(예: 특정 GQA 설정)을 지원하지 않을 때 이런 폴백 경로가 유용하다.

> 💡 **초심자 노트:** GQA(Grouped-Query Attention, 그룹 쿼리 어텐션)와 MHA(Multi-Head Attention, 멀티 헤드 어텐션)의 차이를 알아두면 좋다. MHA에서는 모든 Q 헤드가 각자 전용 K/V 헤드를 갖는다. GQA에서는 여러 Q 헤드가 K/V 헤드를 **공유**한다(예: Q 헤드 8개가 K/V 헤드 2개를 공유). K/V 헤드 수가 줄어드니 **KV 캐시 메모리가 크게 절약**되어 긴 시퀀스/대규모 서빙에 유리하다. 다만 통합 플래시 어텐션 커널이 Q와 K/V의 헤드 수가 다른 GQA 형상을 직접 지원하지 않는 경우가 있어, 그럴 때는 K/V를 Q 헤드 수만큼 복제(repeat)하거나 SDPA로 폴백하기도 한다.

## 8. 향후 발전과 트렌드

### 8.1 기술 발전 방향

| 방향 | 현재 상태 | 발전 목표 | 영향력 |
|------|----------|----------|--------|
| **정밀도 지원** | FP16/BF16 | FP8/INT4 양자화 | 메모리 추가 최적화 |
| **시퀀스 길이** | 32K tokens | 100K+ tokens | 긴 문서 처리 지원 |
| **지연 최적화** | 2-5ms/token | <1ms/token | 실시간 응용 지원 |
| **프레임워크 통합** | PyTorch | 다중 프레임워크 통합 | 사용 진입장벽 완화 |

### 8.2 응용 시나리오 확장

#### 신흥 응용 영역
- **멀티모달 융합**: 비전-언어-오디오 통합 어텐션
- **과학 계산**: 비시퀀스 데이터의 어텐션 모델링
- **엣지 컴퓨팅**: 경량화 모델의 효율적 추론
- **연합 학습**: 분산 어텐션 프라이버시 보호

#### 생태계 구축
- **자동화 도구**: 성능 튜닝 및 진단 도구
- **커뮤니티 지원**: 오픈소스 모델 적응 및 예제
- **표준화**: 크로스 플랫폼 API 통합 표준

---

*문서 출처 참고: [어센드 커뮤니티 공식 문서](https://www.hiascend.com/document/detail/zh/Pytorch/)*
- torch_npu.npu_fusion_attention (60RC1)
- torch_npu.npu_prompt_flash_attention (700)
- torch_npu.npu_incre_flash_attention (60RC3)
- torch_npu.npu_fused_infer_attention_score (600)
- torch_npu.npu_advance_step_flashattn (700)
