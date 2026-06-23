"""Model layers module for mini-vLLM.

This module provides essential building blocks for constructing language models,
including attention mechanisms, linear layers, normalization, and more.

The module is organized into several categories:

1. **Activation Functions**: Non-linear transformations for neural networks
2. **Attention Components**: Self-attention mechanisms with KV-cache support
3. **Embedding Layers**: Token embeddings and language model heads with tensor parallelism
4. **Normalization**: RMSNorm and other normalization techniques
5. **Linear Layers**: Various tensor-parallel linear transformations
6. **Rotary Embeddings**: Positional encoding using rotary embeddings

All components are optimized for tensor-parallel inference and support
both prefill and decode phases of language model execution.
"""

# [한국어] mini-vLLM 모델 레이어 패키지 공개 API (__init__.py)
#
# === 파일의 역할 ===
# 이 파일은 minivllm/models/layers/ 패키지의 진입점으로,
# 각 서브모듈에서 정의된 핵심 레이어 클래스와 함수를 한 곳에서 임포트·재익스포트한다.
# 패키지 외부에서 `from minivllm.models.layers import Attention` 처럼 짧은 경로로 접근 가능하게 한다.
# 이 파일이 없으면 각 사용처에서 모든 상세 경로를 직접 지정해야 해 결합도가 높아진다.
#
# === 전체 아키텍처에서의 위치 ===
# models/layers/ 패키지는 트랜스포머 모델의 모든 신경망 빌딩 블록을 제공한다:
#   models/qwen_base.py, models/opt.py 등 → from minivllm.models.layers import Attention, ...
# 이 파일 자체는 연산을 수행하지 않고 임포트 네임스페이스를 정의하는 역할만 한다.
# 실행 컨텍스트: 모듈 임포트 시(파이썬 인터프리터 시작 단계)에만 실행됨.
#
# === 타 모듈과의 연결 ===
# - 노출하는 모듈: activation, attention, embed_head, layernorm, linear, rotary_embedding
# - 소비자: models/qwen_base.py, models/opt.py, models/gpt2.py, models/manager.py 등 모든 모델 파일
# - 직접 노출하지 않는 모듈: attention_backend, page_attention, attention_gather,
#                            npu_flash_attention (내부 구현 세부사항 — 외부 API 아님)
#
# === 주요 함수/구조체 요약 ===
# - SiluAndMul:              SiLU 게이팅 활성함수 (Qwen/LLaMA 계열 FFN에 사용)
# - Attention:               KV 캐시 지원 멀티헤드 어텐션 (Prefill/Decode 분기 포함)
# - VocabParallelEmbedding:  TP 환경에서 어휘 임베딩을 열 방향으로 분산
# - ParallelLMHead:          TP 환경에서 언어 모델 헤드(logits 계산)를 분산
# - RMSNorm:                 Root Mean Square Layer Normalization (Qwen/LLaMA 계열 사용)
# - ColumnParallelLinear:    TP 열 방향 분산 선형 레이어 (출력 차원 분산)
# - RowParallelLinear:       TP 행 방향 분산 선형 레이어 (입력 차원 분산 + all-reduce)
# - MergedColumnParallelLinear: 여러 ColumnParallel을 하나로 합친 효율적 레이어
# - QKVParallelLinear:       Q/K/V 프로젝션을 하나로 합친 병렬 선형 레이어
# - RotaryEmbedding:         RoPE(Rotary Position Embedding) 클래스
# - apply_rotary_emb:        RoPE를 Q/K 텐서에 적용하는 함수
# - get_rope:                설정에 맞는 RoPE 인스턴스를 생성하는 팩토리 함수

from .activation import SiluAndMul
# [한국어] SiLU(Sigmoid Linear Unit) 활성함수와 게이팅을 결합한 비선형 변환
# Qwen, LLaMA 계열 모델의 FFN(Feed-Forward Network) gate projection에 사용
# 입력 텐서를 절반으로 나눠 앞 절반에 SiLU 적용 후 뒤 절반과 원소별 곱

from .attention import Attention
# [한국어] KV 캐시를 지원하는 멀티헤드 셀프어텐션 레이어
# Prefill: flash_attn_varlen_func 또는 NPU FlashAttention
# Decode: flash_attn_with_kvcache 또는 page_attention_decode (fallback)
# slot_mapping으로 KV를 캐시에 저장하고 block_tables로 조회

from .embed_head import ParallelLMHead, VocabParallelEmbedding
# [한국어] VocabParallelEmbedding: 어휘 테이블을 TP rank 수만큼 열 방향으로 분산한 임베딩 레이어
#          각 rank가 어휘의 일부 범위를 담당하고, 해당 범위 외의 토큰은 0으로 처리 후 all-reduce
# [한국어] ParallelLMHead: 최종 히든 스테이트 → logits 변환 레이어 (TP 분산 지원)
#          언어 모델 헤드는 어휘 크기가 크므로 TP로 분산해 메모리 절감

from .layernorm import RMSNorm
# [한국어] Root Mean Square Layer Normalization — LayerNorm의 경량 대안
# 평균을 빼지 않고 RMS(제곱평균제곱근)만으로 정규화: h / sqrt(mean(h^2) + eps) * weight
# Qwen, LLaMA 등 최신 모델에서 표준 LayerNorm 대신 사용 (더 빠르고 수렴 안정적)

from .linear import (
    ColumnParallelLinear,  # [한국어] 출력 차원을 rank별로 분산하는 열 방향 병렬 선형 레이어
    LinearBase,            # [한국어] 모든 병렬 선형 레이어의 공통 기반 클래스
    MergedColumnParallelLinear,  # [한국어] 여러 ColumnParallel을 하나의 가중치로 합친 효율적 버전
    QKVParallelLinear,     # [한국어] Q/K/V 프로젝션을 하나의 레이어로 합친 어텐션 전용 병렬 선형
    ReplicatedLinear,      # [한국어] 모든 rank에 동일한 가중치를 복제하는 비분산 선형 레이어
    RowParallelLinear,     # [한국어] 입력 차원을 rank별로 분산하고 결과를 all-reduce로 합치는 행 방향 병렬 선형
    divide,                # [한국어] 정확한 나눗셈 검증 유틸 함수 (나머지가 0이 아니면 예외 발생)
)

from .rotary_embedding import RotaryEmbedding, apply_rotary_emb, get_rope
# [한국어] RotaryEmbedding: RoPE(Rotary Position Embedding) 구현 클래스
#          절대 위치 임베딩 대신 Q/K에 회전 변환을 적용해 상대 위치 정보를 인코딩
#          Qwen2/Qwen3, GPT-NeoX, LLaMA 등 최신 모델의 표준 위치 인코딩 방식
# [한국어] apply_rotary_emb: cos/sin 회전 임베딩을 Q/K 텐서에 직접 적용하는 함수
# [한국어] get_rope: 모델 설정(rope_theta, rope_scaling 등)에 맞는 RoPE 인스턴스를 생성하는 팩토리

__all__ = [
    # Activation functions
    # [한국어] 활성함수 — FFN 게이팅 비선형 변환
    "SiluAndMul",
    # Attention components
    # [한국어] 어텐션 컴포넌트 — KV 캐시 지원 셀프어텐션
    "Attention",
    # Embedding layers
    # [한국어] 임베딩 레이어 — 토큰 임베딩 및 언어 모델 헤드 (TP 지원)
    "ParallelLMHead",
    "VocabParallelEmbedding",
    # Normalization
    # [한국어] 정규화 — RMS Layer Normalization
    "RMSNorm",
    # Linear layers
    # [한국어] 선형 레이어 — 텐서 병렬 분산 행렬 연산 (ColumnParallel/RowParallel/Merged/QKV)
    "ColumnParallelLinear",
    "LinearBase",
    "MergedColumnParallelLinear",
    "QKVParallelLinear",
    "ReplicatedLinear",
    "RowParallelLinear",
    "divide",
    # Rotary embeddings
    # [한국어] 회전 위치 임베딩 — RoPE 클래스, 적용 함수, 팩토리
    "RotaryEmbedding",
    "apply_rotary_emb",
    "get_rope",
]
