"""Compare mini-vllm vs HuggingFace logits layer-by-layer for Qwen3.

Usage:
    python tests/test_qwen3_logit_match.py

Requires a local Qwen3-0.6B model at the path specified by MINIVLLM_MODEL
or /Users/robin/hfhub/models/Qwen/Qwen3-0.6B by default.
"""

# [한국어 설명] Qwen3 모델 수치 정확도 검증 스크립트 (test_qwen3_logit_match.py)
#
# === 파일의 역할 ===
# 이 파일은 mini-vLLM의 Qwen3 모델 구현이 HuggingFace Transformers의 동일 모델과
# 수치적으로 일치하는지(logit, hidden state 등) 검증하는 독립 실행 스크립트다.
# pytest 프레임워크가 아니라 `python tests/test_qwen3_logit_match.py` 형태로 직접 실행한다.
# 검증 범위는 3단계로 구성된다: (1) 최종 logit 비교, (2) 레이어별 hidden state 비교,
# (3) 발산 레이어의 서브컴포넌트(임베딩 → LayerNorm → QKV → Q/K Norm → RoPE → 어텐션) 세부 비교.
# CPU-only 모드(CUDA_VISIBLE_DEVICES="", MINIVLLM_DEVICE=cpu)를 사용해 GPU 없이도
# 재현 가능한(deterministic) 결과를 얻는다.
#
# === 전체 아키텍처에서의 위치 ===
# 이 스크립트는 mini-vLLM의 추론 스택 최상단에서 모델 정확도를 end-to-end로 검증한다.
# 실행 흐름: create_model() → load_weights() → set_context() → model.forward() → compute_logits()
# set_context()는 minivllm/utils/context.py의 contextvars 기반 추론 컨텍스트를 설정하며,
# Attention 레이어가 이 컨텍스트를 읽어 Prefill/Decode 분기 및 KV 캐시 슬롯을 결정한다.
# HuggingFace 모델의 레이어에 forward hook을 등록해 중간 hidden state를 캡처하고,
# mini-vLLM은 동일 레이어를 수동으로 스텝하며 같은 위치의 출력을 비교한다.
# 코사인 유사도(cos_sim) > 0.99를 통과 기준으로 사용하며, 미달 시 상세 진단으로 진입한다.
#
# === 타 모듈과의 연결 ===
# 의존 모듈(내부): minivllm.models.create_model — 모델 생성 팩토리 (models/manager.py).
#   minivllm.utils.context.set_context / reset_context — Prefill 컨텍스트 주입/해제 (utils/context.py).
#   minivllm.models.layers.layernorm.RMSNorm — RMSNorm 레이어 (in-place 변조 버그 탐지 대상).
# 의존 모듈(외부): transformers.AutoModelForCausalLM — HuggingFace 레퍼런스 모델.
#   safetensors.torch.load_file — .safetensors 가중치 파일 로드.
#   torch.nn.functional.cosine_similarity — 벡터 방향 유사도 계산.
# 데이터 흐름: MODEL_PATH(로컬 또는 HF Hub) → 가중치 로드 → PROMPT 토큰화 →
#   양쪽 모델 forward → hidden state / logit 비교 → stdout 결과 출력.
# 공유 상태: contextvars(set_context)를 통해 모든 Attention 레이어에 Prefill 정보를 전달.
#   각 검증 함수 종료 시 reset_context()로 컨텍스트를 반드시 초기화해야 다음 호출이 오염되지 않는다.
#
# === 주요 함수/구조체 요약 ===
# load_minivllm_model()   : MODEL_PATH에서 mini-vLLM 모델 생성 및 가중치 로드.
# load_hf_model()         : HuggingFace AutoModelForCausalLM으로 레퍼런스 모델 로드.
# compare_logits()        : Step 1 — 최종 logit 코사인 유사도 및 top-5 토큰 비교.
# compare_layer_by_layer(): Step 2 — 레이어별 hidden state hook + 수동 스텝 비교.
# compare_subcomponents() : Step 3 — 임베딩/LayerNorm/QKV/QKNorm/RoPE/Attn 세부 검증.
# main()                  : 진입점 — 모델 로드 후 위 3단계 검증 순차 실행, 결과 반환.

import os  # [한국어] 환경 변수 읽기/설정 및 파일 경로 조합에 사용
import sys  # [한국어] sys.path 조작(로컬 패키지 우선 import)과 sys.exit(종료 코드 반환)에 사용

# [한국어] CUDA 디바이스를 비워 CPU 전용 모드 강제 설정.
# GPU가 없는 환경에서도 실행 가능하게 하며, 연산 결과가 GPU 비결정성 없이 재현 가능해진다.
# 반드시 torch import 전에 설정해야 PyTorch가 CUDA 초기화를 건너뛴다.
os.environ["CUDA_VISIBLE_DEVICES"] = ""

# [한국어] mini-vLLM 내부 디바이스 감지(utils/device.py)가 CPU를 선택하도록 강제.
# 이 환경 변수는 utils/device.py의 get_device() 함수가 읽어 torch.device("cpu")를 반환한다.
# GPU 환경에서 이 스크립트를 실행해도 CPU 경로로 고정되어 결정적 비교가 가능하다.
os.environ["MINIVLLM_DEVICE"] = "cpu"

import torch  # [한국어] 텐서 연산, no_grad 컨텍스트, topk/softmax 등 모든 수치 계산의 기반
import torch.nn.functional as F  # [한국어] cosine_similarity, linear 등 상태 없는 함수형 연산
from safetensors.torch import load_file  # [한국어] HuggingFace safetensors 포맷 가중치 파일(.safetensors) 로드
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer  # [한국어] HF 레퍼런스 모델 로드에 사용. AutoConfig는 모델 설정, AutoModelForCausalLM은 레퍼런스 모델 인스턴스, AutoTokenizer는 텍스트 토큰화

# [한국어] 이 파일의 상위 디렉토리(프로젝트 루트)를 sys.path 최우선 위치에 삽입.
# `pip install -e .` 없이 소스 트리에서 바로 `minivllm` 패키지를 import할 수 있게 한다.
# os.path.dirname(__file__)는 이 파일의 절대 경로 디렉토리(tests/), ".."으로 한 단계 올라간다.
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from minivllm.models import create_model  # [한국어] 모델 아키텍처를 HF config에서 읽어 mini-vLLM 모델 인스턴스 생성 (models/manager.py의 팩토리)
from minivllm.utils.context import reset_context, set_context  # [한국어] contextvars 기반 추론 컨텍스트 주입/해제. Attention 레이어가 이 컨텍스트로 Prefill/Decode 분기 및 KV 슬롯 결정

# [한국어] 검증에 사용할 모델 경로.
# 환경 변수 MINIVLLM_MODEL이 설정돼 있으면 그 경로를 사용하고, 없으면 HF Hub ID를 기본값으로 사용.
# transformers/safetensors는 HF Hub ID를 받으면 자동으로 다운로드하거나 캐시에서 로드한다.
MODEL_PATH = os.environ.get(
    "MINIVLLM_MODEL",  # [한국어] 로컬 모델 경로 환경 변수 (예: /path/to/Qwen3-0.6B)
    "Qwen/Qwen3-0.6B",  # [한국어] HF Hub 모델 ID — 로컬 경로 미지정 시 HF Hub에서 자동 다운로드
)

# [한국어] 검증에 사용할 고정 프롬프트. Qwen3의 ChatML 포맷(<|im_start|>/<|im_end|>).
# user 역할로 "Hello, who are you?" 를 입력하고 assistant 응답 턴을 시작한 직후 상태.
# 고정 프롬프트를 사용해 양쪽 모델이 동일한 입력을 받도록 보장한다.
PROMPT = "<|im_start|>user\nHello, who are you?<|im_end|>\n<|im_start|>assistant\n"


# [한국어]
# load_minivllm_model - mini-vLLM Qwen3 모델을 로드하고 가중치를 주입한다.
#
# @return: 가중치가 로드된 eval 모드의 mini-vLLM 모델 인스턴스.
#
# HuggingFace AutoConfig로 모델 설정을 읽고, mini-vLLM의 create_model()로 아키텍처 인스턴스를 생성한다.
# 그 후 safetensors 파일에서 가중치를 로드해 model.load_weights()로 주입하고 eval 모드로 전환한다.
# model.load_weights()는 minivllm/models/manager.py 또는 각 모델 클래스에 정의된 커스텀 로더로,
# HF 가중치 키 이름(q_proj.weight 등)을 mini-vLLM 구조에 맞게 매핑한다.
# trust_remote_code=True는 Qwen3의 커스텀 config 파이썬 파일을 허용하기 위해 필요하다.
# 실행 컨텍스트: 메인 프로세스, CPU, 단일 스레드. 그래디언트 계산 불필요(eval 모드).
#
# 호출 체인:
#   main() → [load_minivllm_model] → AutoConfig.from_pretrained() + create_model() + load_file()
def load_minivllm_model():
    config = AutoConfig.from_pretrained(MODEL_PATH, trust_remote_code=True)  # [한국어] MODEL_PATH의 config.json을 읽어 Qwen3 설정 객체 생성. trust_remote_code=True는 Qwen의 커스텀 configuration_qwen3.py 실행 허용
    model = create_model(config)  # [한국어] HF config를 기반으로 mini-vLLM Qwen3 모델 인스턴스 생성. 내부적으로 models/registry.py에서 Qwen3ForCausalLM 등 적절한 클래스를 조회해 반환
    weights = load_file(os.path.join(MODEL_PATH, "model.safetensors"))  # [한국어] model.safetensors 파일을 메모리에 로드해 {파라미터명: 텐서} 딕셔너리로 반환. safetensors는 pickle 없는 안전한 포맷
    model.load_weights(weights)  # [한국어] 로드된 가중치 딕셔너리를 mini-vLLM 모델 파라미터에 주입. HF 키(q_proj.weight 등)를 mini-vLLM 내부 키로 매핑하는 로직 포함
    model.eval()  # [한국어] Dropout, BatchNorm 등 훈련 전용 레이어를 비활성화. 추론 시 항상 eval 모드 필요
    return model  # [한국어] 완전히 초기화된 eval 모드 mini-vLLM 모델 반환


# [한국어]
# load_hf_model - HuggingFace AutoModelForCausalLM으로 레퍼런스 모델을 로드한다.
#
# @return: float32 dtype으로 로드된 eval 모드의 HF Qwen3 모델 인스턴스.
#
# 이 함수는 mini-vLLM 구현의 수치 정확도를 검증하기 위한 레퍼런스(정답) 모델을 제공한다.
# torch_dtype=torch.float32를 명시해 float16/bfloat16 정밀도 손실 없이 비교 가능한 상태로 로드한다.
# CPU 모드이므로 메모리 사용량이 크지만, 0.6B 파라미터 모델(~2.4GB float32)은 현대 PC에서 허용 범위다.
# .eval()을 체이닝해 Dropout 등 훈련 전용 레이어를 비활성화한다.
# 실행 컨텍스트: 메인 프로세스, CPU, 단일 스레드.
#
# 호출 체인:
#   main() → [load_hf_model] → AutoModelForCausalLM.from_pretrained()
def load_hf_model():
    return AutoModelForCausalLM.from_pretrained(
        MODEL_PATH,  # [한국어] 로컬 경로 또는 HF Hub ID. 로컬이면 디스크에서 직접 로드, Hub ID면 캐시 우선
        torch_dtype=torch.float32,  # [한국어] float32 강제 지정 — float16/bfloat16이면 수치 차이가 허용 오차를 넘어 비교 불가
    ).eval()  # [한국어] 훈련 모드 레이어(Dropout 등) 비활성화 — 추론 경로와 동일한 수치 출력을 보장


# [한국어]
# compare_logits - Step 1: mini-vLLM과 HuggingFace 최종 logit을 비교한다.
#
# @param mv_model : 가중치가 로드된 mini-vLLM 모델 인스턴스.
# @param hf_model : 레퍼런스 HuggingFace 모델 인스턴스.
# @param tokenizer: PROMPT를 토큰 ID 시퀀스로 변환하는 HF 토크나이저.
# @return: 마지막 토큰 위치의 logit 벡터 간 코사인 유사도(float). 1.0이면 완전 일치.
#
# 두 모델에 동일한 PROMPT를 입력해 최종 logit(어휘 차원 벡터)을 얻고 코사인 유사도를 계산한다.
# mini-vLLM은 1D 플랫 토큰 ID 입력(shape: [seq_len])을 받지만, HF는 (batch=1, seq_len) 2D 입력이 필요하다.
# set_context()로 Prefill 컨텍스트를 주입하며, cum_seqlens_q/k=[0, seq_len]은 1개 시퀀스를 의미한다.
# slot_mapping=torch.arange(seq_len)은 토큰 i의 KV를 i번 슬롯에 선형 배치함을 뜻한다.
# 비교는 마지막 토큰 위치(-1 또는 [0, -1])의 logit 벡터를 대상으로 한다 — 다음 토큰 예측 분포.
# top-5 softmax 확률을 양쪽 모두 출력해 토큰 선택 분포가 얼마나 일치하는지 시각적으로 확인한다.
# 종료 시 reset_context()로 contextvars를 초기화해 다음 함수 호출이 오염되지 않도록 한다.
# 실행 컨텍스트: 메인 프로세스, CPU, torch.no_grad() 블록 내 단일 스레드.
#
# 호출 체인:
#   main() → [compare_logits] → set_context() / mv_model() / mv_model.compute_logits() /
#                                hf_model() / F.cosine_similarity / reset_context()
def compare_logits(mv_model, hf_model, tokenizer):
    """Step 1: Compare final logits."""
    input_ids = tokenizer.encode(PROMPT, return_tensors="pt")  # [한국어] PROMPT를 토큰 ID 텐서로 변환. shape: (1, seq_len), dtype: torch.long. return_tensors="pt"는 PyTorch 텐서 반환
    seq_len = input_ids.shape[1]  # [한국어] 시퀀스 길이(토큰 수). input_ids의 두 번째 차원(배치=1 제외). set_context와 arange 계산에 사용

    # [한국어] mini-vLLM의 Attention 레이어가 읽는 Prefill 추론 컨텍스트를 contextvars에 주입.
    # is_prefill=True: Prefill 모드 — 프롬프트 전체를 한 번에 처리 (Decode는 토큰 1개씩).
    # max_seqlen_q/k: varlen flash attention이 사용할 최대 시퀀스 길이.
    # cum_seqlens_q/k: [0, seq_len] — 배치 내 1개 시퀀스, 길이 seq_len. varlen 어텐션의 누적 시퀀스 경계.
    # slot_mapping: 토큰 i를 KV 캐시의 i번 슬롯에 저장. 0~seq_len-1 선형 배치 (Prefill 초기화).
    set_context(
        is_prefill=True,  # [한국어] Prefill 모드 활성화 — flash_attn_varlen_func 경로 선택
        max_seqlen_q=seq_len,  # [한국어] query 최대 시퀀스 길이. varlen 어텐션 커널의 블록 크기 결정에 사용
        max_seqlen_k=seq_len,  # [한국어] key 최대 시퀀스 길이. Prefill에서 q와 k 길이가 같음 (자기 주의)
        cum_seqlens_q=torch.tensor([0, seq_len]),  # [한국어] query 누적 시퀀스 경계. [0, seq_len]은 배치 1개, 전체 길이가 seq_len인 시퀀스. shape: (2,), dtype: torch.int32
        cum_seqlens_k=torch.tensor([0, seq_len]),  # [한국어] key 누적 시퀀스 경계. Prefill에서 q와 k 경계 동일
        slot_mapping=torch.arange(seq_len),  # [한국어] 토큰 i → KV 캐시 슬롯 i로 선형 매핑. shape: (seq_len,). Decode에서는 새 토큰만 해당 슬롯에 기록
    )

    with torch.no_grad():  # [한국어] 그래디언트 계산 비활성화 — 추론 전용, 메모리 절약 및 속도 향상
        hidden = mv_model(input_ids.view(-1), torch.arange(seq_len))  # [한국어] mini-vLLM forward. input_ids.view(-1): (1, seq_len) → (seq_len,) 플랫 1D. torch.arange(seq_len): 각 토큰의 위치 인덱스(0~seq_len-1). 반환: hidden state 텐서 shape (seq_len, hidden_dim)
        mv_logits = mv_model.compute_logits(hidden)  # [한국어] hidden state → vocabulary logits 변환 (LM head 선형 투영). shape: (seq_len, vocab_size). dtype: torch.float32

        hf_outputs = hf_model(input_ids)  # [한국어] HF 레퍼런스 모델 forward. input_ids shape: (1, seq_len). 반환: CausalLMOutput 객체 (logits, past_key_values 등 포함)
        hf_logits = hf_outputs.logits  # [한국어] HF logit 추출. shape: (1, seq_len, vocab_size). dtype: torch.float32

    # [한국어] 마지막 토큰 위치의 logit 벡터 간 코사인 유사도 계산.
    # mv_logits[-1]: mini-vLLM의 마지막 토큰 위치. shape: (vocab_size,) → unsqueeze로 (1, vocab_size).
    # hf_logits[0, -1]: HF의 배치 0, 마지막 시퀀스 위치. shape: (vocab_size,) → unsqueeze로 (1, vocab_size).
    # cosine_similarity는 벡터 방향 유사도 (1.0 = 완전 일치, 0.0 = 직교). 크기(scale)에 무관하게 비교.
    cos_sim = F.cosine_similarity(
        mv_logits[-1].unsqueeze(0),  # [한국어] mini-vLLM 마지막 토큰 logit 벡터. (vocab_size,) → (1, vocab_size)로 배치 차원 추가
        hf_logits[0, -1].unsqueeze(0),  # [한국어] HF 마지막 토큰 logit 벡터. [0]=배치0, [-1]=마지막 위치. (vocab_size,) → (1, vocab_size)
    ).item()  # [한국어] 단일 원소 텐서를 Python float으로 변환

    print("=" * 60)  # [한국어] 구분선 출력 (60개 '=' 문자)
    print("Step 1: Final Logits Comparison")  # [한국어] 섹션 제목 출력
    print("=" * 60)  # [한국어] 구분선 출력
    print(f"  Cosine similarity: {cos_sim:.6f}")  # [한국어] 코사인 유사도를 소수점 6자리로 출력. 0.99 이상이면 수치적으로 일치로 판정

    mv_probs = torch.softmax(mv_logits[-1], dim=-1)  # [한국어] mini-vLLM 마지막 토큰 logit에 softmax 적용. shape: (vocab_size,). 각 토큰의 예측 확률 분포
    hf_probs = torch.softmax(hf_logits[0, -1], dim=-1)  # [한국어] HF 마지막 토큰 logit에 softmax 적용. shape: (vocab_size,). 레퍼런스 확률 분포
    mv_top5 = torch.topk(mv_probs, 5)  # [한국어] mini-vLLM 확률 분포에서 상위 5개 (values, indices) 추출
    hf_top5 = torch.topk(hf_probs, 5)  # [한국어] HF 확률 분포에서 상위 5개 (values, indices) 추출

    print("  mini-vllm top-5:")  # [한국어] mini-vLLM top-5 섹션 헤더 출력
    for i in range(5):  # [한국어] 상위 5개 토큰 순회
        tok = tokenizer.decode([mv_top5.indices[i].item()])  # [한국어] 토큰 ID를 문자열로 디코딩. .item()으로 Python int 변환 후 리스트 래핑
        print(f"    {tok!r}: {mv_top5.values[i].item():.4f}")  # [한국어] 토큰 문자열(repr 형식)과 확률을 소수점 4자리로 출력
    print("  HuggingFace top-5:")  # [한국어] HF top-5 섹션 헤더 출력
    for i in range(5):  # [한국어] 상위 5개 토큰 순회
        tok = tokenizer.decode([hf_top5.indices[i].item()])  # [한국어] HF top-5 토큰 ID를 문자열로 디코딩
        print(f"    {tok!r}: {hf_top5.values[i].item():.4f}")  # [한국어] HF 토큰 문자열과 확률 출력

    reset_context()  # [한국어] contextvars에 설정된 Prefill 컨텍스트 초기화. 다음 compare_layer_by_layer() 호출 전 반드시 필요 — 잔류 컨텍스트가 다음 set_context()를 오염시킬 수 있음
    return cos_sim  # [한국어] 최종 logit 코사인 유사도 반환. main()에서 0.99 임계값 판정에 사용


# [한국어]
# compare_layer_by_layer - Step 2: HF 레이어에 forward hook을 달고 mini-vLLM을 수동으로
#   레이어별 스텝하며 각 레이어 출력 hidden state를 비교한다.
#
# @param mv_model : 가중치가 로드된 mini-vLLM 모델 인스턴스.
# @param hf_model : forward hook이 등록될 HuggingFace 레퍼런스 모델 인스턴스.
# @param tokenizer: PROMPT를 토큰 ID 시퀀스로 변환하는 HF 토크나이저.
# @return: None. 결과는 stdout으로 출력.
#
# 이 함수는 mini-vLLM의 어느 레이어에서 수치 발산이 시작되는지 파악하는 것이 목적이다.
# HF 모델의 각 디코더 레이어에 register_forward_hook()을 달아 hidden state를 hf_layer_outputs에 저장한다.
# HF forward를 먼저 실행해 모든 레이어의 출력을 캡처한 뒤, mini-vLLM은 같은 입력으로 레이어를 하나씩 수동 실행한다.
# mini-vLLM은 rms_norm + residual을 분리 관리(fused 최적화)하므로, 실제 레이어 출력은 hidden + residual 합이다.
# 코사인 유사도가 0.99 미만이면 해당 레이어에서 발산으로 판정하고, 레이어 인덱스 ≤ 3이면
# compare_subcomponents()를 호출해 서브컴포넌트 단위로 세부 진단한다.
# 모든 hook은 함수 종료 전 h.remove()로 반드시 제거해 HF 모델을 원래 상태로 복원한다.
# 실행 컨텍스트: 메인 프로세스, CPU, torch.no_grad() 블록 내 단일 스레드.
#
# 호출 체인:
#   main() → [compare_layer_by_layer] → set_context() → hf_model(input_ids) [hook 캡처] →
#             mv_model.model.embed_tokens() → layer(positions, hidden, residual) [루프] →
#             compare_subcomponents() [발산 시] → reset_context()
def compare_layer_by_layer(mv_model, hf_model, tokenizer):
    """Step 2: Hook HF model, step mini-vllm manually, compare each layer."""
    input_ids = tokenizer.encode(PROMPT, return_tensors="pt")  # [한국어] PROMPT 토큰화. shape: (1, seq_len), dtype: torch.long. 양쪽 모델에 동일한 입력을 보장하기 위해 한 번만 토큰화
    seq_len = input_ids.shape[1]  # [한국어] 시퀀스 길이. set_context의 누적 시퀀스 경계 및 arange 계산에 사용

    # [한국어] Prefill 추론 컨텍스트 설정. compare_logits()와 동일한 방식.
    # 두 함수가 독립적으로 set_context/reset_context 쌍을 갖는 이유:
    # compare_logits()에서 reset_context() 후 이 함수에서 다시 set_context()하므로 누적되지 않는다.
    set_context(
        is_prefill=True,  # [한국어] Prefill 모드 — 프롬프트 전체를 한 번에 처리
        max_seqlen_q=seq_len,  # [한국어] query 최대 시퀀스 길이 (varlen flash attention 파라미터)
        max_seqlen_k=seq_len,  # [한국어] key 최대 시퀀스 길이 (Prefill에서 q==k)
        cum_seqlens_q=torch.tensor([0, seq_len]),  # [한국어] query 누적 경계 — 배치 1, 길이 seq_len
        cum_seqlens_k=torch.tensor([0, seq_len]),  # [한국어] key 누적 경계 — Prefill에서 q와 동일
        slot_mapping=torch.arange(seq_len),  # [한국어] 토큰 i → KV 슬롯 i 선형 매핑
    )

    hf_layer_outputs = {}  # [한국어] 레이어 인덱스 → HF 레이어 출력 hidden state 매핑 딕셔너리. hook이 채우고 mini-vLLM 비교 루프가 읽는다

    # [한국어]
    # make_hook - 특정 레이어 인덱스에 대한 forward hook 클로저를 생성한다.
    #
    # @param idx: hook이 부착될 HF 디코더 레이어의 인덱스 (0-based).
    # @return: PyTorch forward hook 함수 (module, args, kwargs, output) → None.
    #
    # 클로저 패턴을 사용해 idx를 각 hook에 고정(capture)한다.
    # 루프에서 make_hook(i)를 직접 호출하지 않고 팩토리 함수로 감싸는 이유:
    # Python 루프 변수(i)는 루프 종료 후 마지막 값으로 수렴하므로 클로저로 고정이 필요하다.
    # register_forward_hook(with_kwargs=True)를 사용하면 hook 시그니처에 kwargs가 포함된다.
    # output이 tuple인 경우(Qwen3 레이어는 (hidden_state, past_kv) 반환) 첫 원소만 저장한다.
    # .detach()로 계산 그래프 참조를 끊어 메모리 누수를 방지한다.
    #
    # 호출 체인:
    #   compare_layer_by_layer() → [make_hook(i)] → hook() [hf_model forward 시 자동 호출]
    def make_hook(idx):
        def hook(module, args, kwargs, output):
            o = output[0] if isinstance(output, tuple) else output  # [한국어] 레이어 출력이 tuple이면 첫 원소(hidden state)만 추출. Qwen3 레이어는 (hidden_state, Optional[kv_cache])를 반환
            hf_layer_outputs[idx] = o.detach()  # [한국어] idx번 레이어의 hidden state를 딕셔너리에 저장. .detach()로 계산 그래프 연결 해제 — 메모리 누수 방지

        return hook  # [한국어] idx가 고정된 hook 함수 반환

    # [한국어] 모든 HF 디코더 레이어에 forward hook 등록.
    # 리스트 컴프리헨션으로 각 레이어(layer)에 make_hook(i) 클로저를 등록하고 handle을 저장.
    # with_kwargs=True: hook 시그니처에 kwargs 포함 (PyTorch ≥2.0 필요).
    # handles 리스트는 함수 종료 시 h.remove()로 모든 hook을 제거하는 데 사용.
    handles = [
        layer.register_forward_hook(make_hook(i), with_kwargs=True)  # [한국어] i번 레이어에 make_hook(i) 클로저 등록. 반환된 handle로 나중에 hook 제거 가능
        for i, layer in enumerate(hf_model.model.layers)  # [한국어] hf_model.model.layers: HF Qwen3의 디코더 레이어 목록. enumerate로 (인덱스, 레이어) 쌍 생성
    ]

    with torch.no_grad():  # [한국어] 그래디언트 계산 비활성화 — 추론 전용
        _ = hf_model(input_ids)  # [한국어] HF 모델 full forward 실행. 이 과정에서 등록된 hook들이 각 레이어 출력을 hf_layer_outputs에 저장. 반환 logit은 여기서 불필요하므로 _로 버림

        positions = torch.arange(seq_len)  # [한국어] 위치 인덱스 텐서 [0, 1, ..., seq_len-1]. shape: (seq_len,). RoPE(회전 위치 인코딩) 계산에 사용
        hidden = mv_model.model.embed_tokens(input_ids.view(-1))  # [한국어] mini-vLLM 임베딩 레이어 수동 실행. input_ids.view(-1): (1, seq_len) → (seq_len,) 플랫화. 반환: shape (seq_len, hidden_dim)
        residual = None  # [한국어] mini-vLLM의 fused RMSNorm은 hidden과 residual을 분리 관리. 첫 레이어 진입 시 residual이 없으므로 None으로 초기화. 레이어 통과 후 residual이 누적됨

        print()  # [한국어] 빈 줄 출력 (Step 1 출력과 시각적 구분)
        print("=" * 60)  # [한국어] Step 2 섹션 구분선
        print("Step 2: Layer-by-Layer Comparison")  # [한국어] 섹션 제목
        print("=" * 60)  # [한국어] 구분선

        # [한국어] mini-vLLM 레이어를 하나씩 수동으로 실행하며 HF 레이어 출력과 비교.
        # range(len(...))를 사용해 인덱스 i로 hf_layer_outputs[i] 조회를 동기화한다.
        for i in range(len(mv_model.model.layers)):  # [한국어] mini-vLLM 디코더 레이어 수만큼 반복. Qwen3-0.6B는 28개 레이어
            layer = mv_model.model.layers[i]  # [한국어] i번 mini-vLLM 디코더 레이어 참조
            hidden, residual = layer(positions, hidden, residual)  # [한국어] mini-vLLM 레이어 forward. 반환: (새 hidden state, 새 residual). mini-vLLM은 fused RMSNorm을 위해 hidden과 residual을 분리 반환

            if i in hf_layer_outputs:  # [한국어] i번 레이어의 HF 출력이 hook에 의해 캡처됐는지 확인. 정상적으로 hook이 등록됐다면 항상 True여야 함
                effective = hidden + residual  # [한국어] mini-vLLM의 실제 레이어 출력 복원. hidden은 정규화된 출력, residual은 skip connection 누적값. HF의 레이어 출력에 대응하는 실제값은 이 둘의 합
                hf_h = hf_layer_outputs[i][0, -1]  # [한국어] HF i번 레이어의 마지막 토큰 hidden state. shape: (seq_len, hidden_dim)에서 [0]=배치0, [-1]=마지막 위치. shape: (hidden_dim,)
                mv_h = effective[-1]  # [한국어] mini-vLLM의 마지막 토큰 위치 hidden state. effective shape: (seq_len, hidden_dim), [-1]은 마지막 행. shape: (hidden_dim,)

                # [한국어] 마지막 토큰 위치의 hidden state 벡터 간 코사인 유사도 계산.
                # 두 벡터의 방향 일치도를 측정 — 크기(norm) 차이는 무시하고 방향만 비교.
                cos_sim = F.cosine_similarity(
                    mv_h.unsqueeze(0),  # [한국어] (hidden_dim,) → (1, hidden_dim) 배치 차원 추가
                    hf_h.unsqueeze(0),  # [한국어] (hidden_dim,) → (1, hidden_dim) 배치 차원 추가
                ).item()  # [한국어] 단일 원소 텐서를 Python float으로 변환
                max_diff = (mv_h - hf_h).abs().max().item()  # [한국어] 원소별 절대 차이의 최대값. 수치 정밀도 측면에서 가장 큰 오차를 측정. 코사인 유사도와 함께 수치 품질 이중 확인
                status = "OK" if cos_sim > 0.99 else "*** DIVERGE ***"  # [한국어] 통과/발산 상태 문자열 결정. 0.99 임계값은 float32 CPU 연산의 정상 오차 범위를 고려한 값
                print(
                    f"  Layer {i:2d}: cos_sim={cos_sim:.6f}, "  # [한국어] 레이어 번호(2자리 정렬)와 코사인 유사도 출력
                    f"max_diff={max_diff:.4f}  {status}",  # [한국어] 최대 원소 차이와 상태 문자열 출력
                )

                # [한국어] 발산 레이어를 초기 레이어(인덱스 ≤ 3)에서 발견하면 세부 진단으로 진입.
                # 초기 레이어로 제한하는 이유: 발산이 일단 발생하면 이후 레이어들은 오염된 입력을 받아
                # 연쇄 발산하므로, 첫 발산 지점(≤ 3)만 진단하면 근본 원인을 파악할 수 있다.
                if cos_sim < 0.99 and i <= 3:  # [한국어] 초기 레이어에서 발산이 감지된 경우에만 서브컴포넌트 분석 실행
                    compare_subcomponents(
                        mv_model,  # [한국어] mini-vLLM 모델 — 서브컴포넌트(임베딩, LayerNorm 등) 접근에 사용
                        hf_model,  # [한국어] HF 레퍼런스 모델 — 동일 서브컴포넌트의 레퍼런스 출력과 비교
                        input_ids,  # [한국어] 원본 입력 토큰 ID — 서브컴포넌트 재실행에 재사용
                        seq_len,  # [한국어] 시퀀스 길이 — 서브컴포넌트 내 set_context에 필요
                        layer_idx=i,  # [한국어] 발산이 감지된 레이어 인덱스 — 해당 레이어의 서브컴포넌트만 분석
                    )
                    break  # [한국어] 첫 번째 발산 레이어에서 분석 종료. 이후 레이어는 오염된 입력을 받으므로 추가 분석 불필요

    for h in handles:  # [한국어] 등록된 모든 forward hook 제거. 제거하지 않으면 HF 모델에 영구적으로 hook이 남아 이후 forward 호출에서 불필요한 저장이 발생
        h.remove()  # [한국어] 개별 hook handle의 제거. h.remove()는 PyTorch가 해당 모듈의 hook 딕셔너리에서 이 항목을 삭제
    reset_context()  # [한국어] Prefill 컨텍스트 초기화. compare_subcomponents()가 내부에서 reset_context()를 호출하지만, break 없이 정상 종료된 경우를 위해 여기서도 반드시 초기화


# [한국어]
# compare_subcomponents - Step 3: 특정 레이어의 서브컴포넌트를 단계별로 검증한다.
#
# @param mv_model  : mini-vLLM 모델 인스턴스. 레이어/어텐션/임베딩 서브컴포넌트 접근에 사용.
# @param hf_model  : HF 레퍼런스 모델 인스턴스. 동일 서브컴포넌트의 레퍼런스 출력 제공.
# @param input_ids : 입력 토큰 ID 텐서. shape: (1, seq_len), dtype: torch.long.
# @param seq_len   : 시퀀스 길이(토큰 수).
# @param layer_idx : 분석 대상 레이어 인덱스 (기본값 0).
# @return: None. 결과는 stdout으로 PASS/FAIL 형태로 출력.
#
# compare_layer_by_layer()에서 발산이 감지된 레이어를 대상으로, 발산 원인이 어느 서브컴포넌트에
# 있는지 단계적으로 좁혀 나간다. 검증 순서: 임베딩 → Input LayerNorm → QKV 투영 →
# Q/K Norm(Qwen3 전용) → RoPE → 전체 어텐션 → RMSNorm mutation 테스트.
# 각 서브컴포넌트의 mini-vLLM 출력과 HF 레퍼런스 출력을 torch.allclose()로 비교한다.
# RoPE는 HF가 사용하는 것과 동일한 수식을 직접 파이썬으로 재현해 mini-vLLM의 rotary_emb와 비교한다.
# RMSNorm mutation 테스트: mini-vLLM의 fused norm이 입력 텐서를 in-place 수정하는지 확인하는
# 독립적인 회귀 테스트 — 수정이 감지되면 "BUG", 보존되면 "OK"를 출력한다.
# 이 함수는 set_context/reset_context 쌍을 자체적으로 관리한다.
# 실행 컨텍스트: 메인 프로세스, CPU, torch.no_grad() 블록 내 단일 스레드.
#
# 호출 체인:
#   compare_layer_by_layer() → [compare_subcomponents] →
#     set_context() / embed_tokens() / input_layernorm() / qkv_proj() / q_norm() / k_norm() /
#     rotary_emb() / self_attn() / RMSNorm() / reset_context()
def compare_subcomponents(mv_model, hf_model, input_ids, seq_len, layer_idx=0):
    """Step 3: Dig into a specific layer's subcomponents."""
    print()  # [한국어] 빈 줄 출력 (Step 2 출력과 시각적 구분)
    print("=" * 60)  # [한국어] Step 3 섹션 구분선
    print(f"Step 3: Subcomponent Breakdown (Layer {layer_idx})")  # [한국어] 분석 대상 레이어 인덱스 포함 섹션 제목 출력
    print("=" * 60)  # [한국어] 구분선

    # [한국어] 서브컴포넌트 분석을 위한 Prefill 컨텍스트 재설정.
    # compare_layer_by_layer()의 컨텍스트는 그 함수 내에서 reset_context()로 해제되므로
    # 이 함수에서 독립적으로 새로 설정한다.
    set_context(
        is_prefill=True,  # [한국어] Prefill 모드 — 프롬프트 전체 처리
        max_seqlen_q=seq_len,  # [한국어] query 최대 시퀀스 길이
        max_seqlen_k=seq_len,  # [한국어] key 최대 시퀀스 길이
        cum_seqlens_q=torch.tensor([0, seq_len]),  # [한국어] 배치 1, 길이 seq_len인 query 누적 경계
        cum_seqlens_k=torch.tensor([0, seq_len]),  # [한국어] 배치 1, 길이 seq_len인 key 누적 경계
        slot_mapping=torch.arange(seq_len),  # [한국어] 토큰 i → KV 슬롯 i 선형 매핑
    )

    layer = mv_model.model.layers[layer_idx]  # [한국어] 분석 대상 mini-vLLM 디코더 레이어 참조
    hf_layer = hf_model.model.layers[layer_idx]  # [한국어] 동일 인덱스의 HF 디코더 레이어 참조 (레퍼런스)
    hf_attn = hf_layer.self_attn  # [한국어] HF 레이어의 self-attention 모듈. q_proj/k_proj/v_proj 가중치 및 q_norm/k_norm 접근에 사용
    positions = torch.arange(seq_len)  # [한국어] 위치 인덱스 [0, 1, ..., seq_len-1]. shape: (seq_len,). RoPE 계산 및 mini-vLLM 레이어 forward 호출에 사용

    with torch.no_grad():  # [한국어] 그래디언트 계산 비활성화 — 추론 전용
        emb = mv_model.model.embed_tokens(input_ids.view(-1))  # [한국어] mini-vLLM 임베딩. input_ids.view(-1): (1, seq_len) → (seq_len,) 플랫화. 반환: shape (seq_len, hidden_dim), dtype: torch.float32
        emb_hf = hf_model.model.embed_tokens(input_ids)  # [한국어] HF 임베딩. input_ids shape: (1, seq_len). 반환: shape (1, seq_len, hidden_dim), dtype: torch.float32. mini-vLLM(2D)과 HF(3D)의 차원 구조가 다름에 주의

        # Embedding
        match = torch.allclose(emb, emb_hf.view_as(emb), atol=1e-5)  # [한국어] 임베딩 수치 일치 검사. emb_hf.view_as(emb): (1, seq_len, hidden_dim) → (seq_len, hidden_dim)으로 재형상화. atol=1e-5: 절대 허용 오차
        status = "PASS" if match else "FAIL"  # [한국어] 일치 여부를 PASS/FAIL 문자열로 변환
        print(f"  Embedding: {status}")  # [한국어] 임베딩 비교 결과 출력. FAIL이면 토큰→벡터 변환 자체가 다른 것

        # Input LayerNorm
        ln_out, _ = layer.input_layernorm(emb, None)  # [한국어] mini-vLLM Input LayerNorm 실행. (emb, None): (입력, residual=None). 반환: (정규화된 출력, 새 residual). _는 residual을 사용하지 않으므로 버림
        ln_hf = hf_layer.input_layernorm(emb_hf.view_as(emb))  # [한국어] HF Input LayerNorm 실행. emb_hf.view_as(emb): 3D → 2D 재형상화. HF의 RMSNorm은 (입력) 단독 인자를 받음
        match = torch.allclose(ln_out, ln_hf, atol=1e-4)  # [한국어] LayerNorm 출력 수치 일치 검사. atol=1e-4로 완화 — float32 RMSNorm의 실제 오차 범위를 고려
        status = "PASS" if match else "FAIL"  # [한국어] LayerNorm 비교 결과 문자열 변환
        print(f"  Input LayerNorm: {status}")  # [한국어] Input LayerNorm 비교 결과 출력. FAIL이면 RMSNorm 스케일/분모 구현이 다른 것

        # QKV Projection
        qkv = layer.self_attn.qkv_proj(ln_out)  # [한국어] mini-vLLM의 융합(fused) QKV 투영. 단일 가중치 행렬 W_qkv로 Q, K, V를 한 번에 계산. 반환: shape (seq_len, q_size + kv_size + kv_size)
        q_mv, k_mv, v_mv = qkv.split(
            [layer.self_attn.q_size, layer.self_attn.kv_size, layer.self_attn.kv_size],  # [한국어] 분할 크기: q_size=num_heads*head_dim, kv_size=num_kv_heads*head_dim. Qwen3-0.6B: q_size=1024, kv_size=256 (GQA)
            dim=-1,  # [한국어] 마지막 차원(hidden 차원)을 따라 분할
        )
        q_hf = F.linear(ln_hf.view_as(ln_out), hf_attn.q_proj.weight)  # [한국어] HF Q 투영 수동 계산. F.linear(x, W): x @ W.T. hf_attn.q_proj.weight shape: (q_size, hidden_dim). 반환: (seq_len, q_size)
        k_hf = F.linear(ln_hf.view_as(ln_out), hf_attn.k_proj.weight)  # [한국어] HF K 투영 수동 계산. hf_attn.k_proj.weight shape: (kv_size, hidden_dim). 반환: (seq_len, kv_size)
        v_hf = F.linear(ln_hf.view_as(ln_out), hf_attn.v_proj.weight)  # [한국어] HF V 투영 수동 계산. hf_attn.v_proj.weight shape: (kv_size, hidden_dim). 반환: (seq_len, kv_size)

        status = "PASS" if torch.allclose(q_mv, q_hf, atol=1e-4) else "FAIL"  # [한국어] Q 투영 일치 검사. FAIL이면 q_proj 가중치 매핑 불일치 또는 fused QKV 분할 오류
        print(f"  Q Projection: {status}")  # [한국어] Q 투영 비교 결과 출력
        status = "PASS" if torch.allclose(k_mv, k_hf, atol=1e-4) else "FAIL"  # [한국어] K 투영 일치 검사. FAIL이면 k_proj 가중치 매핑 불일치
        print(f"  K Projection: {status}")  # [한국어] K 투영 비교 결과 출력
        status = "PASS" if torch.allclose(v_mv, v_hf, atol=1e-4) else "FAIL"  # [한국어] V 투영 일치 검사. FAIL이면 v_proj 가중치 매핑 불일치
        print(f"  V Projection: {status}")  # [한국어] V 투영 비교 결과 출력

        # Q/K Norm
        # [한국어] Qwen3 전용 Q/K RMSNorm — Qwen2에는 없는 Qwen3의 추가 정규화.
        # Q와 K 벡터를 헤드 단위로 분리한 뒤 각 헤드에 독립적으로 RMSNorm 적용.
        # 이는 어텐션 스케일 안정성을 높이기 위한 Qwen3의 설계 선택이다.
        num_heads = layer.self_attn.num_heads  # [한국어] Q 어텐션 헤드 수. Qwen3-0.6B: 16개 (GQA: num_heads > num_kv_heads)
        num_kv_heads = layer.self_attn.num_kv_heads  # [한국어] KV 헤드 수. Qwen3-0.6B: 8개 (GQA에서 여러 Q 헤드가 K/V 헤드 공유)
        head_dim = layer.self_attn.head_dim  # [한국어] 헤드당 차원 수. Qwen3-0.6B: 64 (hidden_dim / num_heads = 1024 / 16)

        q_mv_r = q_mv.view(seq_len, num_heads, head_dim)  # [한국어] Q를 헤드 단위로 재형상화. (seq_len, q_size) → (seq_len, num_heads, head_dim). 각 헤드에 독립적으로 RMSNorm 적용하기 위해 필요
        k_mv_r = k_mv.view(seq_len, num_kv_heads, head_dim)  # [한국어] K를 KV 헤드 단위로 재형상화. (seq_len, kv_size) → (seq_len, num_kv_heads, head_dim)

        q_normed, _ = layer.self_attn.q_norm(q_mv_r)  # [한국어] mini-vLLM Q RMSNorm 실행. 입력: (seq_len, num_heads, head_dim), residual=None(암묵적). 반환: (정규화된 Q, residual). _는 버림
        k_normed, _ = layer.self_attn.k_norm(k_mv_r)  # [한국어] mini-vLLM K RMSNorm 실행. 입력: (seq_len, num_kv_heads, head_dim). 반환: (정규화된 K, residual). _는 버림

        q_hf_r = q_hf.view(seq_len, num_heads, head_dim)  # [한국어] HF Q를 헤드 단위로 재형상화. mini-vLLM과 동일한 형상으로 맞춤
        k_hf_r = k_hf.view(seq_len, num_kv_heads, head_dim)  # [한국어] HF K를 KV 헤드 단위로 재형상화
        q_hf_normed = hf_attn.q_norm(q_hf_r.float()).to(q_hf_r.dtype)  # [한국어] HF Q RMSNorm 실행. .float()로 float32 정밀도 확보 후 정규화, .to(q_hf_r.dtype)로 원본 dtype 복원. HF q_norm은 float32 입력을 권장
        k_hf_normed = hf_attn.k_norm(k_hf_r.float()).to(k_hf_r.dtype)  # [한국어] HF K RMSNorm 실행. q_hf_normed와 동일한 float32 → 원본 dtype 변환 패턴

        status = "PASS" if torch.allclose(q_normed, q_hf_normed, atol=1e-4) else "FAIL"  # [한국어] Q Norm 출력 일치 검사. FAIL이면 q_norm 가중치 불일치 또는 RMSNorm 구현 차이
        print(f"  Q Norm: {status}")  # [한국어] Q Norm 비교 결과 출력
        status = "PASS" if torch.allclose(k_normed, k_hf_normed, atol=1e-4) else "FAIL"  # [한국어] K Norm 출력 일치 검사. FAIL이면 k_norm 가중치 불일치 또는 RMSNorm 구현 차이
        print(f"  K Norm: {status}")  # [한국어] K Norm 비교 결과 출력

        # RoPE
        # [한국어] RoPE(Rotary Position Embedding): 위치 정보를 절대 임베딩이 아닌 회전 행렬로 인코딩.
        # Q/K 벡터에 위치별 회전을 적용해 self-attention이 상대 위치를 자연스럽게 포착하도록 한다.
        # Qwen3는 base=1,000,000의 RoPE를 사용해 매우 긴 컨텍스트(최대 131K)를 지원한다.
        q_rope, k_rope = layer.self_attn.rotary_emb(
            positions,  # [한국어] 위치 인덱스 [0, ..., seq_len-1]. shape: (seq_len,)
            q_normed.clone(),  # [한국어] .clone()으로 복사 — rotary_emb가 in-place 수정 시 원본 보호
            k_normed.clone(),  # [한국어] .clone()으로 복사 — k_normed도 in-place 보호
        )

        # [한국어] HF 레퍼런스 RoPE를 파이썬으로 직접 재현.
        # Qwen3 RoPE: base=1,000,000, 반복 주파수(inv_freq) = 1 / (1e6 ^ (2i/d)).
        # 표준 RoPE 공식: q_rope = q * cos(freqs) + rotate_half(q) * sin(freqs).
        inv_freq = 1.0 / (
            1000000.0 ** (torch.arange(0, head_dim, 2, dtype=torch.float) / head_dim)  # [한국어] head_dim/2개의 주파수. arange(0, head_dim, 2): 짝수 인덱스 [0,2,4,...,head_dim-2]. 주파수가 낮을수록(낮은 인덱스) 느리게 회전 — 장거리 위치 인코딩
        )
        freqs = torch.outer(positions.float(), inv_freq)  # [한국어] 위치별 주파수 행렬. outer product: (seq_len,) x (head_dim/2,) → (seq_len, head_dim/2). freqs[i, j] = i * inv_freq[j]
        emb_cos = torch.cat([freqs.cos(), freqs.cos()], dim=-1).unsqueeze(1)  # [한국어] cos 회전 행렬. freqs.cos() shape: (seq_len, head_dim/2). cat으로 두 번 연결 → (seq_len, head_dim). unsqueeze(1)로 (seq_len, 1, head_dim). 앞 절반과 뒷 절반에 같은 cos 값 적용
        emb_sin = torch.cat([freqs.sin(), freqs.sin()], dim=-1).unsqueeze(1)  # [한국어] sin 회전 행렬. cos와 동일한 방식. (seq_len, 1, head_dim). 브로드캐스팅으로 (seq_len, num_heads, head_dim)에 적용

        # [한국어]
        # rotate_half - 입력 벡터의 뒷 절반을 앞 절반 앞으로 이동하고 부호를 반전한다.
        #
        # @param x: 회전할 텐서. shape: (..., head_dim).
        # @return: RoPE에서 sin 항과 곱해지는 회전된 텐서. shape: (..., head_dim).
        #
        # RoPE의 표준 rotate_half 연산: x = [x1, x2] → [-x2, x1].
        # 이는 2D 복소수 평면에서 90도 회전에 해당하며, sin(θ) * rotate_half(x)와
        # cos(θ) * x를 합산하면 θ만큼 회전한 벡터가 된다.
        # 여기서는 compare_subcomponents 함수 안에 중첩 함수(closure)로 정의 —
        # 이 함수 밖에서 사용되지 않으므로 로컬 스코프에 제한한다.
        #
        # 호출 체인:
        #   compare_subcomponents() → [rotate_half] (q_hf_rope, k_hf_rope 계산 시)
        def rotate_half(x):
            x1 = x[..., : x.shape[-1] // 2]  # [한국어] 앞 절반 슬라이싱. shape: (..., head_dim//2). 복소수 실수부에 해당
            x2 = x[..., x.shape[-1] // 2 :]  # [한국어] 뒷 절반 슬라이싱. shape: (..., head_dim//2). 복소수 허수부에 해당
            return torch.cat((-x2, x1), dim=-1)  # [한국어] [-x2, x1] 연결 반환. shape: (..., head_dim). RoPE 회전: (cos θ)x + (sin θ)rotate_half(x) = 각도 θ만큼 회전

        # [한국어] HF 레퍼런스 RoPE 적용. mini-vLLM의 rotary_emb와 결과를 비교하기 위해 직접 계산.
        # q_hf_normed.float(): float32 정밀도 확보. emb_cos/emb_sin은 이미 float.
        # 브로드캐스팅: q_hf_normed shape (seq_len, num_heads, head_dim), emb_cos shape (seq_len, 1, head_dim) → 자동 확장.
        q_hf_rope = (q_hf_normed.float() * emb_cos) + (
            rotate_half(q_hf_normed.float()) * emb_sin  # [한국어] RoPE 적용: q_rope = q*cos + rotate_half(q)*sin. 이 공식이 회전 행렬 적용과 수학적으로 동치
        )
        k_hf_rope = (k_hf_normed.float() * emb_cos) + (
            rotate_half(k_hf_normed.float()) * emb_sin  # [한국어] K에 동일한 RoPE 적용. K는 num_kv_heads 헤드지만 emb_cos/sin이 (seq_len, 1, head_dim)이므로 브로드캐스팅으로 자동 처리
        )

        status = "PASS" if torch.allclose(q_rope, q_hf_rope, atol=1e-4) else "FAIL"  # [한국어] RoPE 적용 후 Q 일치 검사. FAIL이면 rotary_emb 구현 차이(base, 회전 방식, in-place 문제 등)
        print(f"  RoPE (Q): {status}")  # [한국어] Q RoPE 비교 결과 출력
        status = "PASS" if torch.allclose(k_rope, k_hf_rope, atol=1e-4) else "FAIL"  # [한국어] RoPE 적용 후 K 일치 검사
        print(f"  RoPE (K): {status}")  # [한국어] K RoPE 비교 결과 출력

        # Full Attention
        # [한국어] 전체 어텐션 블록을 실행해 출력 norm을 확인.
        # Q, K, V 투영 → Q/K Norm → RoPE → scaled dot-product attention → output 투영까지 전체 실행.
        # 수치 일치 여부보다는 출력이 정상적으로 계산되는지(norm이 유한한 양수인지) 확인이 목적.
        attn_out = layer.self_attn(positions, ln_out)  # [한국어] mini-vLLM 어텐션 전체 실행. 입력: (위치 인덱스, LayerNorm 출력). 반환: 어텐션 출력 텐서 shape (seq_len, hidden_dim)
        print(f"  Attention output: computed (norm={attn_out.norm():.4f})")  # [한국어] 어텐션 출력의 L2 norm 출력. NaN/Inf 발생 시 즉시 식별 가능. 정상이면 수 십~수 백 범위

        # RMSNorm mutation test
        # [한국어] mini-vLLM RMSNorm 구현이 입력 텐서를 in-place로 수정하는지 검사하는 회귀 테스트.
        # fused RMSNorm 구현에서 입력 버퍼를 재사용(in-place 수정)하면, 같은 텐서를 참조하는
        # 다른 연산(예: residual 덧셈)이 오염된 값을 읽게 되어 수치 발산의 원인이 된다.
        # 이 테스트는 mini-vLLM의 RMSNorm이 입력을 보존하는지를 독립적으로 검증한다.
        from minivllm.models.layers.layernorm import RMSNorm  # [한국어] RMSNorm 클래스 임포트. 여기서 임포트하는 이유: 이 테스트가 compare_subcomponents 내에서만 필요하므로 지역적으로 임포트

        norm = RMSNorm(4)  # [한국어] 차원 4의 최소 RMSNorm 인스턴스 생성. 버그 탐지에는 최소 크기로 충분
        x_orig = torch.tensor([1.0, 2.0, 3.0, 4.0])  # [한국어] 테스트 입력 텐서. 모든 원소가 양수이고 서로 다른 값 — 정규화 후에도 원본과 명확히 달라야 in-place 수정을 감지 가능
        x_before = x_orig.clone()  # [한국어] 정규화 전 원본 값의 복사본 저장. 나중에 x_orig와 비교해 변조 여부 판정
        _, _ = norm(x_orig)  # [한국어] RMSNorm forward 실행. 반환값은 불필요하므로 버림. 이 호출이 x_orig를 in-place 수정하는지가 핵심 관찰 대상
        mutated = not torch.allclose(x_orig, x_before)  # [한국어] 정규화 후 x_orig가 x_before와 다르면 in-place 수정 발생. torch.allclose: 기본 atol=1e-8, rtol=1e-5로 비교
        status = "BUG: input mutated!" if mutated else "OK: input preserved"  # [한국어] in-place 수정 감지 시 "BUG", 입력 보존 시 "OK"
        print(f"  RMSNorm mutation: {status}")  # [한국어] RMSNorm mutation 테스트 결과 출력. "BUG"이면 fused norm의 in-place 연산이 residual 처리에서 수치 오류를 일으키는 원인

    reset_context()  # [한국어] 서브컴포넌트 분석 완료 후 Prefill 컨텍스트 초기화. 이 함수는 독립적으로 set_context/reset_context 쌍을 관리


# [한국어]
# main - 스크립트 진입점. 모델 로드 후 3단계 검증을 순차 실행하고 결과 코드를 반환한다.
#
# @return: 0 (logit cos_sim > 0.99, 성공) 또는 1 (cos_sim ≤ 0.99, 실패).
#
# 토크나이저, mini-vLLM 모델, HF 레퍼런스 모델을 차례로 로드한 뒤,
# compare_logits() → compare_layer_by_layer() 순으로 검증을 실행한다.
# compare_layer_by_layer() 내부에서 발산이 감지되면 자동으로 compare_subcomponents()가 호출된다.
# 최종 판정은 Step 1에서 계산한 cos_sim 값으로만 한다 (0.99 임계값).
# sys.exit(main())으로 호출되어 종료 코드를 셸에 전달한다 — CI/CD 파이프라인의 비교 테스트로 활용 가능.
# 실행 컨텍스트: 메인 프로세스, CPU, __main__ 가드 하에서만 실행.
#
# 호출 체인:
#   __main__ → sys.exit([main]) → load_minivllm_model() + load_hf_model() +
#               compare_logits() + compare_layer_by_layer()
def main():
    tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)  # [한국어] Qwen3 토크나이저 로드. PROMPT를 토큰 ID로 변환하는 데 사용. 모델 로드보다 먼저 수행 — 실패 시 빠른 오류 감지

    print("Loading models...")  # [한국어] 모델 로드 시작 알림 출력. CPU 모드에서 0.6B 모델 로드는 수 초 소요
    mv_model = load_minivllm_model()  # [한국어] mini-vLLM 모델 로드 및 가중치 주입. 검증 대상
    hf_model = load_hf_model()  # [한국어] HuggingFace 레퍼런스 모델 로드. 수치 정확도 비교 기준

    cos_sim = compare_logits(mv_model, hf_model, tokenizer)  # [한국어] Step 1: 최종 logit 비교. 반환된 cos_sim은 최종 판정에 사용
    compare_layer_by_layer(mv_model, hf_model, tokenizer)  # [한국어] Step 2: 레이어별 비교. 발산 감지 시 Step 3(compare_subcomponents)가 내부에서 자동 호출됨. 반환값 없음

    print()  # [한국어] 최종 결과 출력 전 빈 줄 (가독성)
    if cos_sim > 0.99:  # [한국어] 최종 판정: cos_sim > 0.99이면 logit 수치 일치로 판정
        print("RESULT: Logits match (cos_sim > 0.99)")  # [한국어] 성공: mini-vLLM이 HF와 수치적으로 동등
    else:
        print(f"RESULT: Logits DIVERGE (cos_sim={cos_sim:.6f})")  # [한국어] 실패: 발산 정도를 cos_sim 값으로 표시

    return 0 if cos_sim > 0.99 else 1  # [한국어] 종료 코드 반환. 0=성공, 1=실패. sys.exit()에 전달되어 셸의 $? 변수로 확인 가능


if __name__ == "__main__":  # [한국어] 이 파일이 직접 실행될 때만 main()을 호출. `import test_qwen3_logit_match` 시에는 실행되지 않음
    sys.exit(main())  # [한국어] main()의 반환값(0 또는 1)을 종료 코드로 셸에 전달. pytest가 아닌 독립 실행 스크립트로 CI 통합 가능
