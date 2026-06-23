# Mini-vLLM NPU 벤치마크 리포트

> 이 문서는 [`npu_benchmark_report.md`](npu_benchmark_report.md)(원문, 중국어)의 한국어 번역본이다.
> 초심자를 위한 보충 설명은 `> 💡 초심자 노트:` 블록으로 표시했다.

## 테스트 환경

| 항목 | 구성 |
|------|------|
| **하드웨어** | Ascend 910 (65GB HBM) x 8 |
| **CANN** | 9.0.0 |
| **PyTorch** | 2.12.0 |
| **torch_npu** | 2.12.0rc1 |
| **triton-ascend** | 3.2.1 |
| **이미지** | `torchtitan-npu:cann9.0.0-torch2.12.0` |
| **테스트 설정** | max_num_seqs=8, max_model_len=512, enforce_eager=True, dtype=float16 |

> 💡 **초심자 노트:** NPU(Neural Processing Unit, 화웨이 Ascend)는 GPU와 비슷하게 딥러닝 연산을 가속하는 전용 칩이다. HBM(High Bandwidth Memory, 고대역폭 메모리)은 칩에 직접 붙은 초고속 메모리로, LLM 추론에서는 모델 가중치와 KV 캐시를 빠르게 읽어들이는 데 결정적이다. CANN은 화웨이 Ascend용 소프트웨어 스택(NVIDIA의 CUDA에 해당)이다. `enforce_eager=True`는 그래프 최적화를 끄고 연산을 한 줄씩 즉시 실행(eager 모드)한다는 뜻이라, 여기 수치는 최적화되지 않은 보수적인(느린 쪽의) 성능에 가깝다.

---

## 1. NPU vs CPU 추론 처리량(throughput)

| 모델 | 파라미터 수 | NPU (tok/s) | CPU (tok/s) | 가속비 |
|------|:------:|:-----------:|:-----------:|:------:|
| GPT2 | 117M | **84.0** | — | — |
| OPT-125M | 125M | **89.5** | 28.6 | **3.1x** |
| Qwen3-0.6B | 600M | **39.9** | 8.7 | **4.6x** |
| Qwen3-1.7B | 1.7B | **43.5** | 3.1 | **14.0x** |
| Qwen3-4B | 4B | **32.9** | — | — |

> 테스트 조건: 4 prompts, max_tokens=16, temperature=0.7, top_p=0.95

**결론:** 모델이 클수록 CPU는 더 느려지고, NPU의 HBM 대역폭 우위가 더욱 뚜렷해진다.

> 💡 **초심자 노트:** 처리량(throughput)은 "초당 몇 개의 토큰(token)을 생성하느냐"를 뜻하며 단위는 토큰/초(tok/s, tokens per second)다. 숫자가 클수록 빠르다. 가속비(speedup)는 같은 작업을 NPU가 CPU 대비 몇 배 빠르게 처리하는지를 나타낸다(예: 14.0x = 14배 빠름). 표의 `—`는 측정하지 않았거나 비교 대상이 없는 칸이다. 모델이 커질수록(파라미터 수가 많을수록) CPU 가속비가 급격히 커지는 이유는, 큰 모델일수록 메모리에서 가중치를 읽어오는 양이 많아져 NPU의 넓은 HBM 대역폭이 더 크게 작용하기 때문이다.

---

## 2. NPU Eager vs Flash-Attention

| 모델 | Eager (tok/s) | FA (tok/s) | 가속비 |
|------|:------------:|:----------:|:------:|
| OPT-125M | 63.5 | 78.4 | **1.1x** |
| Qwen3-0.6B | 34.4 | 39.2 | **1.1x** |
| Qwen3-1.7B | 32.3 | 37.2 | **1.2x** |

> Qwen3는 GQA(Grouped Query Attention)를 사용하며, 통합 추론 경로에서는 SDPA(Scaled Dot-Product Attention)로 폴백(fallback)한다. 그래도 FA는 마스크 캐시와 NPU 융합 연산자(fused operator)를 통해 여전히 가속을 얻는다.

> 💡 **초심자 노트:** Eager는 어텐션을 표준 방식으로 한 단계씩 계산하는 기준선이고, FA(FlashAttention)는 어텐션 행렬을 블록 단위로 쪼개 메모리 접근을 줄이는 최적화된 커널이다. 같은 모델을 FA로 돌리면 더 빠른 처리량이 나오며, 그 비율이 가속비(여기서는 1.1~1.2배)다. GQA는 여러 쿼리 헤드가 Key/Value 헤드를 공유해 KV 캐시 메모리를 줄이는 어텐션 변형이고, SDPA는 PyTorch가 제공하는 표준 어텐션 구현이다.

---

## 3. Example 스크립트 테스트 결과

### 3.1 `check_npu_graph.py`

| 검사 항목 | 결과 |
|--------|------|
| NPU 디바이스 수 | 8 (Ascend910_9392) |
| npu_fusion_attention | ✅ AVAILABLE |
| npu_incre_flash_attention | ✅ AVAILABLE |
| npu_prompt_flash_attention | ✅ AVAILABLE |
| npu_fused_infer_attention_score | ✅ AVAILABLE |
| SDPA 순전파(forward) 계산 | ✅ PASSED |

### 3.2 `npu_inference_example.py`

| 모델 | max_tokens | 처리량(throughput) | 상태 |
|------|:----------:|:------:|:----:|
| OPT-125M | 16 | 89.5 tok/s | ✅ |
| GPT2 | 16 | 84.0 tok/s | ✅ |
| Qwen3-0.6B | 16 | 39.9 tok/s | ✅ |
| Qwen3-4B | 16 | 32.9 tok/s | ✅ |

### 3.3 `npu_flash_attention_example.py`

| 모델 | Eager | FA | FA 가속 | 상태 |
|------|:-----:|:--:|:-------:|:----:|
| OPT-125M | 63.5 | 78.4 | 1.1x | ✅ |
| Qwen3-0.6B | 34.4 | 39.2 | 1.1x | ✅ |
| Qwen3-1.7B | 32.3 | 37.2 | 1.2x | ✅ |
| Low-level Attn (Prefill+Decode) | — | — | — | ✅ PASSED |

> 💡 **초심자 노트:** LLM 추론은 두 단계로 나뉜다. Prefill은 입력 프롬프트 전체를 한 번에 처리해 KV 캐시를 채우는 단계이고, Decode는 그 캐시를 재사용하며 토큰을 하나씩 생성하는 단계다. Prefill은 한 번에 많은 토큰을 병렬로 처리해 연산 집약적이고, Decode는 매 스텝 한 토큰씩 처리하며 메모리 대역폭에 더 민감하다. 위 처리량 수치는 주로 Decode 단계의 토큰 생성 속도를 반영한다.

### 3.4 `cpu_inference_opt.py`

| 모델 | 총 시간 | 처리량(throughput) | 상태 |
|------|:------:|:------:|:----:|
| OPT-125M | 6.69s | 28.6 tok/s | ✅ |
| Qwen3-0.6B | 31.64s | 8.7 tok/s | ✅ |
| Qwen3-1.7B | 87.62s | 3.1 tok/s | ✅ |

### 3.5 `npu_tp_example.py`

| 모델 | TP=1 | 상태 |
|------|:----:|:----:|
| OPT-125M | 63.7 tok/s | ✅ |
| GPT2 | 75.3 tok/s | ✅ |
| Qwen3-0.6B | 30.2 tok/s | ✅ |

### 3.6 `mp_event_demo.py`

| 테스트 항목 | 상태 |
|--------|:----:|
| 멀티프로세스 Event 동기화 | ✅ 정상 종료 |

---

## 4. NPU 전용 연산자(operator) 활성화 상태

```
INFO - NPU SwiGLU kernel available
INFO - NPU Flash Attention available
INFO - NPU RMSNorm kernel available
INFO - NPU RoPE kernel available
```

---

## 5. 테스트 통과율

| 분류 | 테스트 수 | 통과 | 실패 |
|------|:------:|:----:|:----:|
| Example 스크립트 | 7 | 7 | 0 |
| 모델 테스트 조합 | 21 | 21 | 0 |
| NPU API 검출 | 4 | 4 | 0 |
| 기능 검증 | 2 | 2 | 0 |
| **총계** | **34** | **34** | **0** |

---

*리포트 생성일: 2026-06-16*
*테스트 실행 환경: torchtitan-npu:cann9.0.0-torch2.12.0, Ascend 910*
