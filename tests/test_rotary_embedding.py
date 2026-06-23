"""Tests for Rotary Positional Embedding (RoPE).

RoPE encodes position information by rotating the query and key vectors
in the attention mechanism based on their absolute positions.
"""

# [한국어 설명] RoPE(Rotary Position Embedding) 단위 테스트 모음 (test_rotary_embedding.py)
#
# === 파일의 역할 ===
# 이 파일은 mini-vLLM의 `minivllm/models/layers/rotary_embedding.py`에 구현된
# RoPE(Rotary Position Embedding) 레이어의 정확성·수학적 성질·스케일링 변형·
# 팩토리 함수·엣지 케이스를 pytest로 검증하는 테스트 스위트이다.
# RoPE는 LLM 어텐션에서 토큰의 절대 위치 정보를 Q/K 벡터에 회전 변환으로
# 인코딩하여, 내적(어텐션 스코어)이 두 위치의 상대 거리에만 의존하게 만드는
# 핵심 기법이다. Qwen2·Qwen3 등 본 프로젝트가 지원하는 모델 대부분이 RoPE를 사용하므로
# 이 테스트 파일은 모델 레이어의 기반 신뢰성을 보장하는 역할을 한다.
#
# === 전체 아키텍처에서의 위치 ===
# mini-vLLM의 추론 흐름은 LLMEngine → ModelRunner → InferenceExecutor → model.forward()
# 순서로 진행되며, model.forward() 내부에서 각 트랜스포머 레이어의 어텐션 블록이
# `RotaryEmbedding.forward(positions, query, key)` 를 호출해 Q/K에 위치 인코딩을 적용한다.
# 이 테스트 파일은 해당 레이어가 독립적으로 올바르게 동작하는지를 격리 검증하며,
# 전체 추론 파이프라인(prefill/decode 포함)과 통합되기 전 단계의 단위 테스트에 해당한다.
# 실행 컨텍스트: Rank 0 메인 프로세스, CPU 텐서 기반 pytest 환경.
#
# === 타 모듈과의 연결 ===
# 의존(import): `minivllm.models.layers.rotary_embedding` — `RotaryEmbedding` 클래스와
# `get_rope()` 팩토리 함수를 직접 가져온다. pytest와 torch는 테스트 인프라 및 텐서 연산에 사용.
# 피의존: 상위 테스트 러너(`pytest tests/`)가 이 파일을 자동으로 수집·실행한다.
# 데이터 흐름: 테스트 내부에서 랜덤 Q/K 텐서와 위치 인덱스 텐서를 생성하고
# `RotaryEmbedding` 에 입력 → 회전 변환된 Q/K 텐서를 출력 받아 shape·값·수학적 성질을 단언한다.
# 공유 자료구조: `cos_cache`, `sin_cache` — shape (max_position, rotary_dim // 2)의 사전 계산 테이블.
# 실제 추론 시 `InferenceExecutor`가 준비한 `positions` 텐서가 이 캐시를 인덱싱한다.
#
# === 주요 함수/구조체 요약 ===
# TestRotaryEmbeddingBasics   — 초기화, cos/sin 캐시 생성, forward shape 정합성 3가지 기본 검증.
# TestRotaryEmbeddingProperties — RoPE 핵심 수학 성질: 상대 위치 인코딩 및 장거리 감쇠(decay) 검증.
# TestRotaryEmbeddingScaling  — linear 스케일링(위치 보간)과 스케일링 없는 기본 캐시 값 검증.
# TestGetRope                 — get_rope() 팩토리 함수의 인스턴스 캐싱·파라미터 분기 동작 검증.
# TestRotaryEmbeddingEdgeCases — rotary_dim < head_size 에러 및 배치 위치 텐서 처리 엣지 케이스 검증.

import pytest  # [한국어] pytest 테스트 프레임워크 — 테스트 수집, assert 재작성, raises 컨텍스트 제공
import torch   # [한국어] PyTorch — 텐서 생성(randn, randint, tensor), shape 검증, 수치 비교(allclose)에 사용

from minivllm.models.layers.rotary_embedding import RotaryEmbedding, get_rope
# [한국어] 테스트 대상 모듈을 직접 import:
#   RotaryEmbedding — RoPE 레이어 클래스. __init__에서 cos/sin 캐시를 사전 계산하고
#                     forward(positions, query, key) 에서 회전 변환을 적용한다.
#   get_rope        — 동일 파라미터에 대해 RotaryEmbedding 인스턴스를 캐싱하는 팩토리 함수.
#                     모델의 여러 레이어가 동일 head_size/base를 쓸 때 인스턴스를 재사용한다.


class TestRotaryEmbeddingBasics:
    # [한국어] RotaryEmbedding의 기본 동작(초기화, 캐시 생성, forward shape)을 검증하는 테스트 클래스.
    # 수학적 성질이나 스케일링이 아닌 "구현이 올바르게 초기화되고 텐서 형상이 유지되는가"를 확인한다.
    """Basic functionality tests for RotaryEmbedding."""

    def test_initialization(self):
        # [한국어]
        # 테스트 목적: RotaryEmbedding 인스턴스가 올바른 하이퍼파라미터를 저장하는지 확인한다.
        # 시나리오: head_size=64, rotary_dim=64, max_position_embeddings=2048, base=10000.0으로
        #           RotaryEmbedding을 생성한 뒤 속성 값이 입력과 일치하는지 단언한다.
        # 기대 결과: rope.head_size == 64, rope.max_position_embeddings == 2048.
        #            이 속성들은 forward()에서 텐서 분할·슬라이싱의 기준이 되므로 정확해야 한다.
        """Test RotaryEmbedding initialization."""
        rope = RotaryEmbedding(  # [한국어] RotaryEmbedding 인스턴스 생성 — __init__ 내부에서 cos/sin 캐시가 사전 계산된다
            head_size=64,                    # [한국어] 어텐션 헤드 하나의 차원 크기 (Q/K 벡터의 마지막 차원)
            rotary_dim=64,                   # [한국어] 회전을 적용할 차원 수 — head_size와 동일하므로 전체 차원에 RoPE 적용
            max_position_embeddings=2048,    # [한국어] 사전 계산할 최대 시퀀스 길이 — 이 값까지의 cos/sin 캐시를 미리 준비
            base=10000.0,                    # [한국어] RoPE 주파수 계산의 기저값: θ_i = base^(-2i/d). 기본값 10000은 Transformer 논문 원안
        )
        assert rope.head_size == 64                  # [한국어] head_size 속성이 입력값 64로 저장되었는지 확인 — forward()에서 텐서 분할 기준
        assert rope.max_position_embeddings == 2048  # [한국어] max_position_embeddings 속성 저장 확인 — cos/sin 캐시의 0번째 차원 크기와 일치해야 함

    def test_cache_generation(self):
        # [한국어]
        # 테스트 목적: RotaryEmbedding 초기화 시 cos_cache·sin_cache가 올바른 shape으로 생성되는지 확인한다.
        # 시나리오: head_size=16, rotary_dim=16, max_position_embeddings=100으로 인스턴스를 만들고
        #           cos_cache·sin_cache 속성의 존재 및 shape (100, 8)을 검증한다.
        # 기대 결과: cos_cache.shape == (100, 8), sin_cache.shape == (100, 8).
        #            shape의 두 번째 차원이 rotary_dim // 2 == 8인 이유:
        #            RoPE는 벡터를 절반씩 나눠 짝지어 2D 회전을 적용하므로(rotate_half 참고),
        #            실제로 필요한 각도 쌍(θ)의 수는 rotary_dim의 절반이다.
        """Test that cos/sin caches are generated."""
        rope = RotaryEmbedding(  # [한국어] 소규모 설정으로 캐시 shape 테스트에 적합한 인스턴스 생성
            head_size=16,                    # [한국어] 테스트용 소형 헤드 크기
            rotary_dim=16,                   # [한국어] 전체 차원에 RoPE 적용 (head_size와 동일)
            max_position_embeddings=100,     # [한국어] 캐시 0번째 차원 = 100
            base=10000.0,                    # [한국어] 표준 RoPE base
        )
        assert hasattr(rope, "cos_cache")  # [한국어] cos_cache 속성 존재 여부 확인 — __init__에서 등록되지 않으면 forward()에서 AttributeError 발생
        assert hasattr(rope, "sin_cache")  # [한국어] sin_cache 속성 존재 여부 확인 — cos_cache와 쌍으로 존재해야 회전 수식 q*cos + rotate_half(q)*sin 계산 가능
        # Cache shape should be (max_position, rotary_dim // 2)
        expected_shape = (100, 8)                                  # [한국어] (max_position=100, rotary_dim//2=16//2=8) — 8개의 회전 주파수 θ_0..θ_7
        assert rope.cos_cache.shape == expected_shape  # [한국어] cos_cache shape 확인 — 벗어나면 forward()에서 인덱싱 오류 발생
        assert rope.sin_cache.shape == expected_shape  # [한국어] sin_cache shape 확인 — cos_cache와 반드시 동일해야 원소별 곱(element-wise multiply)이 가능

    def test_forward_shape(self):
        # [한국어]
        # 테스트 목적: forward() 호출 후 반환되는 q_rot·k_rot 텐서의 shape이 입력과 동일한지 확인한다.
        # 시나리오: batch=2, seq_len=8, num_heads=4, head_size=16 텐서와 랜덤 positions를 forward()에 넘긴다.
        # 기대 결과: q_rot.shape == query.shape, k_rot.shape == key.shape.
        #            RoPE는 텐서의 값을 회전할 뿐 shape을 바꾸지 않으므로 shape 보존은 기본 전제 조건이다.
        #            이 성질이 깨지면 이후 어텐션 행렬 연산(QK^T)의 차원이 어긋난다.
        """Test that forward pass maintains tensor shapes."""
        batch = 2         # [한국어] 배치 크기 — 동시에 처리할 시퀀스 수 (mini-vLLM의 prefill 배치에 대응)
        seq_len = 8       # [한국어] 시퀀스 길이 — 각 배치 항목의 토큰 수
        num_heads = 4     # [한국어] 어텐션 헤드 수 — Q/K 텐서의 두 번째 차원
        head_size = 16    # [한국어] 헤드 차원 크기 — Q/K 텐서의 마지막 차원, RotaryEmbedding head_size와 일치해야 함
        rotary_dim = 16   # [한국어] 회전 적용 차원 — head_size와 동일하게 설정해 전체 차원에 RoPE 적용
        max_pos = 100     # [한국어] 최대 위치 — positions 텐서의 값 범위 상한, cos/sin 캐시 크기 결정

        rope = RotaryEmbedding(head_size, rotary_dim, max_pos, base=10000.0)  # [한국어] 표준 RoPE 인스턴스 생성

        positions = torch.randint(0, max_pos, (batch, seq_len))  # [한국어] shape (2, 8)의 랜덤 위치 인덱스 텐서 — 실제 추론에서는 InferenceExecutor가 [0,1,2,...] 등 연속 위치를 공급
        query = torch.randn(batch, num_heads, seq_len, head_size)  # [한국어] shape (2, 4, 8, 16)의 랜덤 Q 텐서 — 실제로는 선형 프로젝션 출력값
        key = torch.randn(batch, num_heads, seq_len, head_size)    # [한국어] shape (2, 4, 8, 16)의 랜덤 K 텐서 — Q와 동일 shape, GQA에서는 num_kv_heads 적용

        q_rot, k_rot = rope(positions, query, key)  # [한국어] forward() 호출: positions로 캐시를 인덱싱해 cos/sin을 조회하고 Q·K에 회전 변환 적용 → (q_rot, k_rot) 반환

        assert q_rot.shape == query.shape  # [한국어] 회전 후 Q shape 보존 확인 — (2, 4, 8, 16) 유지돼야 QK^T matmul 가능
        assert k_rot.shape == key.shape    # [한국어] 회전 후 K shape 보존 확인 — (2, 4, 8, 16) 유지돼야 어텐션 스코어 계산 가능


class TestRotaryEmbeddingProperties:
    # [한국어] RoPE의 핵심 수학적 성질(상대 위치 인코딩, 장거리 감쇠)을 수치적으로 검증하는 테스트 클래스.
    # 이 테스트들은 구현 세부사항이 아니라 RoPE가 논문에서 보장하는 이론적 속성을 확인한다.
    # 성질 1: 내적(어텐션 스코어)이 절대 위치가 아닌 상대 거리에만 의존한다.
    # 성질 2: 위치 거리가 멀수록 어텐션 스코어가 감소한다(장거리 의존성 약화).
    """Tests for RoPE mathematical properties."""

    def test_relative_position_encoding(self):
        # [한국어]
        # 테스트 목적: RoPE를 적용한 Q·K의 내적이 절대 위치가 아닌 상대 거리에만 의존함을 확인한다.
        # 시나리오: 동일한 Q·K 벡터를 (pos=10, pos=5)와 (pos=20, pos=15)에 각각 회전 적용하고
        #           내적값을 비교한다. 두 쌍 모두 상대 거리 5를 유지하므로 값이 같아야 한다.
        # 기대 결과: attn_10_5 ≈ attn_20_15 (atol=1e-5 허용).
        #            이 성질이 성립해야 트랜스포머가 절대 위치 없이도 상대적 문맥을 학습할 수 있다.
        # 주의: 이 테스트는 RoPE가 완전한 상대 위치 인코딩임을 수치적으로 검증한다.
        #       단, float32 부동소수점 오차로 인해 atol=1e-5 허용 오차를 사용한다.
        """Test that RoPE encodes relative positions correctly.

        The key property of RoPE is that the dot product of rotated vectors
        depends only on their relative positions, not absolute positions.
        """
        head_size = 16   # [한국어] 소형 헤드 크기 — 테스트 속도와 재현성을 위해 작게 설정
        rotary_dim = 16  # [한국어] 전체 차원에 RoPE 적용
        rope = RotaryEmbedding(  # [한국어] 표준 base=10000.0의 RoPE 인스턴스 — 100개 위치에 대한 캐시 생성
            head_size, rotary_dim, max_position_embeddings=100, base=10000.0
        )

        # Create identical query and key at different positions
        q = torch.randn(1, 1, 1, head_size)  # [한국어] shape (1, 1, 1, 16) 랜덤 Q 벡터 — batch=1, heads=1, seq=1
        k = q.clone()  # [한국어] K를 Q의 복사본으로 설정 — 동일 벡터를 써야 "상대 위치만 다를 때" 내적 비교가 명확해짐

        # Position 10 for query, position 5 for key -> relative distance 5
        pos_q = torch.tensor([[10]])  # [한국어] Q 위치를 10으로 설정 — shape (1, 1), 절대 위치 인덱스
        pos_k = torch.tensor([[5]])   # [한국어] K 위치를 5로 설정 — 상대 거리: 10 - 5 = 5

        q_rot, _ = rope(pos_q, q, k)  # [한국어] pos=10에서 Q만 사용 (k는 버림 '_') — rope.forward()가 반환하는 (q_rot, k_rot) 중 q_rot만 취함
        _, k_rot = rope(pos_k, q, k)  # [한국어] pos=5에서 K만 사용 (q_rot은 버림 '_') — pos_k=5로 회전된 k_rot 취득

        # Dot product should be the same regardless of absolute positions
        # as long as relative distance is the same
        attn_10_5 = torch.sum(q_rot * k_rot)  # [한국어] 원소별 곱 후 합산 = 내적(dot product) — (pos=10)Q · (pos=5)K, 상대 거리 5에서의 어텐션 스코어

        # Now try position 20 and 15 -> same relative distance 5
        pos_q2 = torch.tensor([[20]])  # [한국어] Q 위치를 20으로 이동 — 절대 위치가 달라졌지만 K와의 상대 거리는 여전히 5
        pos_k2 = torch.tensor([[15]])  # [한국어] K 위치를 15로 이동 — 20 - 15 = 5 (상대 거리 동일)

        q_rot2, _ = rope(pos_q2, q, k)   # [한국어] pos=20에서 Q 회전 — 동일한 벡터 q를 위치 20에 해당하는 각도로 회전
        _, k_rot2 = rope(pos_k2, q, k)   # [한국어] pos=15에서 K 회전 — 동일한 벡터 k(=q)를 위치 15에 해당하는 각도로 회전

        attn_20_15 = torch.sum(q_rot2 * k_rot2)  # [한국어] (pos=20)Q · (pos=15)K 내적 — 상대 거리 5에서의 두 번째 어텐션 스코어

        # Attention scores should be similar (allowing for small numerical differences)
        assert torch.allclose(attn_10_5, attn_20_15, atol=1e-5)
        # [한국어] 핵심 단언: 두 내적값이 1e-5 오차 이내로 동일한지 확인.
        #          RoPE의 상대 위치 인코딩 성질에 의해 f(q, pos_q=10) · f(k, pos_k=5)
        #          == f(q, pos_q=20) · f(k, pos_k=15) 가 성립해야 한다.
        #          이 단언이 실패하면 cos/sin 캐시 인덱싱이나 rotate_half 구현에 버그가 있음을 의미한다.

    def test_long_term_decay(self):
        # [한국어]
        # 테스트 목적: 위치 거리가 멀수록 어텐션 스코어가 감소함을(장거리 감쇠) 수치적으로 확인한다.
        # 시나리오: 동일한 Q·K 벡터를 (1) 같은 위치(pos=10)와 (2) 먼 위치(pos=10, pos=100)에 적용하고
        #           내적값을 비교한다. 거리가 멀수록 cos 함수의 고주파 성분으로 인해 상쇄되어 작아진다.
        # 기대 결과: attn_far < attn_same.
        #            이 성질이 모델이 가까운 토큰에 더 강하게 주목하는 귀납 편향을 제공한다.
        # 주의: 이 테스트는 확률론적으로 실패할 가능성이 있다(특수한 랜덤 벡터에서 성립 안 할 수 있음).
        #       그러나 일반적인 랜덤 벡터에서는 RoPE의 감쇠 성질로 인해 대부분 성립한다.
        """Test that attention decays for distant positions.

        RoPE should make attention scores smaller for distant positions.
        """
        head_size = 16   # [한국어] 소형 헤드 크기
        rotary_dim = 16  # [한국어] 전체 차원에 RoPE 적용
        rope = RotaryEmbedding(  # [한국어] max_position=1000으로 먼 위치(pos=100) 테스트가 가능하도록 설정
            head_size, rotary_dim, max_position_embeddings=1000, base=10000.0
        )

        q = torch.randn(1, 1, 1, head_size)  # [한국어] shape (1, 1, 1, 16) 랜덤 Q 벡터
        k = q.clone()  # [한국어] K를 Q와 동일 벡터로 설정 — 같은 위치에서는 내적이 최대화됨

        # Same position -> max attention
        pos_same = torch.tensor([[10]])              # [한국어] Q와 K 모두 위치 10 — 상대 거리 0
        q_rot, k_rot = rope(pos_same, q, k)          # [한국어] 동일 위치로 Q와 K를 모두 회전 — q_rot과 k_rot은 같은 각도로 회전되므로 내적 최대
        attn_same = torch.sum(q_rot * k_rot).item()  # [한국어] 같은 위치에서의 내적값 — Python float로 변환(item())해 이후 부등 비교에 사용

        # Distant positions -> lower attention
        pos_far_q = torch.tensor([[10]])   # [한국어] Q 위치: 10 (고정)
        pos_far_k = torch.tensor([[100]])  # [한국어] K 위치: 100 — Q와 90 거리 떨어진 먼 위치
        q_rot_far, _ = rope(pos_far_q, q, k)    # [한국어] Q를 위치 10으로 회전 — 가까운 기준점
        _, k_rot_far = rope(pos_far_k, q, k)    # [한국어] K를 위치 100으로 회전 — 먼 위치의 회전각 적용
        attn_far = torch.sum(q_rot_far * k_rot_far).item()  # [한국어] 먼 위치에서의 내적값 — 장거리 감쇠로 인해 attn_same보다 작아야 함

        assert attn_far < attn_same
        # [한국어] 핵심 단언: 먼 위치의 어텐션 스코어 < 같은 위치의 어텐션 스코어.
        #          RoPE의 θ_i = base^(-2i/d) 주파수에 의해 대부분의 임의 벡터에서
        #          거리 90의 내적이 거리 0의 내적보다 작다. 이 성질이 모델의 지역성(locality) 편향을 제공한다.


class TestRotaryEmbeddingScaling:
    # [한국어] RoPE 스케일링 변형(linear 보간)과 스케일링 없는 기본 캐시 값을 검증하는 테스트 클래스.
    # 스케일링은 사전학습 max_position을 초과하는 긴 문맥을 처리할 때 적용된다.
    # linear 스케일링: positions를 factor로 나눠 보간 — scaled_cache[pos] == orig_cache[pos/factor].
    # NTK-aware 스케일링은 별도 파라미터(type='ntk')로 base 자체를 조정하나 이 파일에서는 linear만 테스트.
    """Tests for RoPE scaling variants."""

    def test_linear_scaling(self):
        # [한국어]
        # 테스트 목적: linear 스케일링(factor=2.0) 적용 시 cos/sin 캐시가 올바르게 보간되는지 확인한다.
        # 시나리오: factor=2.0의 linear 스케일링을 가진 rope_scaled와 스케일링 없는 rope_orig를 생성하고
        #           rope_scaled.cos_cache[2]가 rope_orig.cos_cache[1]과 일치하는지 검증한다.
        # 기대 결과: rope_scaled.cos_cache[pos] == rope_orig.cos_cache[pos / factor].
        #            즉 scaled_cache[2] == orig_cache[2/2.0] == orig_cache[1].
        #            이 성질은 linear 스케일링이 위치를 "수축"하여 더 긴 시퀀스를 표현 가능하게 함을 의미한다.
        #            factor=2이면 원본의 2배 긴 시퀀스(max_pos*2)까지 처리할 수 있다.
        """Test linear position interpolation scaling.

        With factor=2.0, position 2 in scaled should match position 1 in original.
        """
        head_size = 16   # [한국어] 소형 헤드 크기
        rotary_dim = 16  # [한국어] 전체 차원에 RoPE 적용
        max_pos = 100    # [한국어] 최대 위치 임베딩 수
        base = 10000.0   # [한국어] 표준 RoPE base
        scaling = {"type": "linear", "factor": 2.0}
        # [한국어] linear 스케일링 설정 딕셔너리:
        #   type="linear" — 위치를 factor로 나누는 보간 방식 (NTK-aware와 대비)
        #   factor=2.0    — 모든 위치 인덱스를 2로 나눔: effective_pos = pos / 2.0
        #                   이로 인해 원본 캐시의 인덱스 0.5, 1.0, 1.5, 2.0, ... 에 해당하는 값을 조회

        rope_scaled = RotaryEmbedding(  # [한국어] linear 스케일링이 적용된 RoPE 인스턴스 — 캐시 생성 시 positions를 factor=2로 나눠 계산
            head_size, rotary_dim, max_pos, base, rope_scaling=scaling
        )
        rope_orig = RotaryEmbedding(head_size, rotary_dim, max_pos, base)  # [한국어] 스케일링 없는 기준 RoPE 인스턴스 — 비교 대상

        # Position 2 in scaled should match position 1 in original
        assert torch.allclose(
            rope_scaled.cos_cache[2], rope_orig.cos_cache[1], atol=1e-5
        )
        # [한국어] cos 캐시 보간 검증: scaled[2] == orig[2/2.0] == orig[1].
        #          linear 스케일링은 θ = 2 / factor = 1의 cos를 cached_pos=2에 저장하므로 orig[1]과 동일해야 한다.
        assert torch.allclose(
            rope_scaled.sin_cache[2], rope_orig.sin_cache[1], atol=1e-5
        )
        # [한국어] sin 캐시 보간 검증: scaled[2] == orig[1]. cos와 동일 논리.
        #          두 단언 모두 실패하면 linear 스케일링 구현에서 factor 적용 방향이 잘못된 것이다.

    def test_no_scaling(self):
        # [한국어]
        # 테스트 목적: 스케일링 없는 기본 RoPE에서 위치 0의 cos/sin 캐시 값이 이론값과 일치하는지 확인한다.
        # 시나리오: 스케일링 없이 RotaryEmbedding을 생성하고 cos_cache[0]·sin_cache[0]을 이론값과 비교한다.
        # 기대 결과: cos_cache[0] == ones(rotary_dim//2), sin_cache[0] == zeros(rotary_dim//2).
        #            이유: 위치 0에서 회전각 θ = 0이므로 cos(0)=1, sin(0)=0.
        #            이 테스트는 캐시 계산의 수치적 정확도를 기저 조건에서 검증한다.
        """Test that no scaling produces expected cache."""
        head_size = 16   # [한국어] 소형 헤드 크기
        rotary_dim = 16  # [한국어] 전체 차원에 RoPE 적용 — rotary_dim//2 = 8개의 θ 값
        max_pos = 100    # [한국어] 최대 위치

        rope = RotaryEmbedding(head_size, rotary_dim, max_pos, base=10000.0)  # [한국어] 스케일링 없는 기본 RoPE 인스턴스

        # Position 0 should have cos=1, sin=0
        assert torch.allclose(rope.cos_cache[0], torch.ones(rotary_dim // 2), atol=1e-6)
        # [한국어] 위치 0의 cos 캐시 검증: 모든 차원에서 cos(0*θ_i) = cos(0) = 1.0이어야 함.
        #          rotary_dim//2 = 8개의 값 모두 1.0 — 회전각 0에서 Q 벡터가 변환 없이 보존됨을 의미.
        assert torch.allclose(
            rope.sin_cache[0], torch.zeros(rotary_dim // 2), atol=1e-6
        )
        # [한국어] 위치 0의 sin 캐시 검증: 모든 차원에서 sin(0*θ_i) = sin(0) = 0.0이어야 함.
        #          이 두 단언이 모두 통과하면 RoPE 수식 q_rot = q*1 + rotate_half(q)*0 = q가 성립,
        #          즉 위치 0에서 Q 벡터에 변환이 없음(항등 변환)을 수치적으로 확인한 것이다.


class TestGetRope:
    # [한국어] get_rope() 팩토리 함수의 인스턴스 캐싱 동작을 검증하는 테스트 클래스.
    # get_rope()는 (head_size, rotary_dim, max_pos, base, rope_scaling) 파라미터 조합을 키로
    # 이미 생성된 RotaryEmbedding 인스턴스를 캐싱한다. 이렇게 하면 모델의 여러 레이어가
    # 동일 설정을 공유할 때 중복 cos/sin 계산 및 메모리 낭비를 방지한다.
    """Tests for the get_rope factory function."""

    def test_cache_reuse(self):
        # [한국어]
        # 테스트 목적: 동일 파라미터로 get_rope()를 두 번 호출하면 동일 인스턴스(객체 동일성 is)를 반환하는지 확인한다.
        # 시나리오: head_size=16, rotary_dim=16, max_pos=100, base=10000.0으로 rope1·rope2를 생성.
        # 기대 결과: rope1 is rope2 (Python 객체 동일성 — 같은 메모리 주소).
        #            is로 비교하는 이유: ==는 값 동등성을 보고 모듈에 __eq__가 없으면 동일성을 반환할 수 있으나,
        #            명시적 is 비교가 "캐시 히트 = 같은 인스턴스"를 정확히 검증한다.
        """Test that get_rope returns cached instances for same parameters."""
        head_size = 16   # [한국어] 캐시 키를 구성하는 파라미터 head_size
        rotary_dim = 16  # [한국어] 캐시 키를 구성하는 파라미터 rotary_dim
        max_pos = 100    # [한국어] 캐시 키를 구성하는 파라미터 max_position_embeddings
        base = 10000.0   # [한국어] 캐시 키를 구성하는 파라미터 base

        rope1 = get_rope(head_size, rotary_dim, max_pos, base)  # [한국어] 첫 번째 호출 — 인스턴스 생성 후 내부 캐시(dict)에 저장
        rope2 = get_rope(head_size, rotary_dim, max_pos, base)  # [한국어] 두 번째 호출 — 동일 파라미터이므로 캐시에서 기존 인스턴스 조회·반환

        # Should be the same object (cached)
        assert rope1 is rope2
        # [한국어] 객체 동일성 단언: rope1과 rope2가 Python 메모리상 동일 객체인지 확인.
        #          캐시가 올바르게 동작하면 두 변수가 같은 RotaryEmbedding 인스턴스를 가리킨다.
        #          이 단언 실패 → get_rope()가 매 호출마다 새 인스턴스를 생성하고 있음(캐시 미작동).

    def test_cache_different_params(self):
        # [한국어]
        # 테스트 목적: rope_scaling 파라미터가 다르면 get_rope()가 별도 인스턴스를 생성하는지 확인한다.
        # 시나리오: rope_scaling=None(기본)과 rope_scaling={"type":"linear","factor":2.0}로 각각 호출.
        # 기대 결과: rope1 is not rope2 (서로 다른 객체).
        #            스케일링 방식이 다르면 cos/sin 캐시 값이 달라지므로 별도 인스턴스가 필요하다.
        """Test that different parameters create different instances."""
        head_size = 16   # [한국어] 공통 파라미터
        rotary_dim = 16  # [한국어] 공통 파라미터
        max_pos = 100    # [한국어] 공통 파라미터
        base = 10000.0   # [한국어] 공통 파라미터

        rope1 = get_rope(head_size, rotary_dim, max_pos, base)  # [한국어] 스케일링 없는(기본) RoPE 인스턴스
        rope2 = get_rope(
            head_size,
            rotary_dim,
            max_pos,
            base,
            rope_scaling={"type": "linear", "factor": 2.0},  # [한국어] factor=2.0 linear 스케일링 — 캐시 키에 포함되어야 rope1과 구분
        )

        # Should be different objects
        assert rope1 is not rope2
        # [한국어] 객체 비동일성 단언: rope_scaling 차이로 인해 별도 인스턴스가 반환되어야 함.
        #          이 단언 실패 → get_rope() 캐시 키에 rope_scaling이 포함되지 않아 잘못된 캐시 히트 발생.

    def test_cache_different_max_pos(self):
        # [한국어]
        # 테스트 목적: max_position_embeddings가 다르면 get_rope()가 별도 인스턴스를 생성하는지 확인한다.
        # 시나리오: max_pos=100과 max_pos=200으로 각각 호출.
        # 기대 결과: rope1 is not rope2 (서로 다른 객체).
        #            max_pos가 다르면 cos/sin 캐시의 0번째 차원 크기가 달라지므로 반드시 별도 인스턴스가 필요하다.
        """Test that different max_position creates different instances."""
        head_size = 16   # [한국어] 공통 파라미터
        rotary_dim = 16  # [한국어] 공통 파라미터
        base = 10000.0   # [한국어] 공통 파라미터

        rope1 = get_rope(head_size, rotary_dim, 100, base)  # [한국어] max_pos=100 — cos/sin 캐시 shape (100, 8)
        rope2 = get_rope(head_size, rotary_dim, 200, base)  # [한국어] max_pos=200 — cos/sin 캐시 shape (200, 8), 더 긴 시퀀스를 지원

        assert rope1 is not rope2
        # [한국어] 객체 비동일성 단언: max_pos=100과 200은 다른 캐시 shape을 가지므로 별도 인스턴스여야 함.
        #          이 단언 실패 → get_rope() 캐시 키에 max_pos가 포함되지 않아
        #          더 작은 캐시로 더 큰 위치 인덱스 접근 시 index-out-of-range 에러가 발생할 수 있음.


class TestRotaryEmbeddingEdgeCases:
    # [한국어] RotaryEmbedding의 경계 조건 및 예외 상황을 검증하는 테스트 클래스.
    # 현재 mini-vLLM 구현은 rotary_dim == head_size를 요구한다(부분 적용 미지원).
    # 또한 2D positions 텐서(배치 위치)를 올바르게 처리해야 prefill 배치가 정상 동작한다.
    """Edge case tests for RotaryEmbedding."""

    def test_partial_rotary_dim(self):
        # [한국어]
        # 테스트 목적: rotary_dim < head_size일 때 ValueError가 발생하는지 확인한다.
        # 시나리오: head_size=64, rotary_dim=32 (절반만 회전)로 RotaryEmbedding 생성 시도.
        # 기대 결과: ValueError("rotary_dim must equal head_size") 발생.
        #            일부 RoPE 구현은 처음 rotary_dim개 차원만 회전하고 나머지는 그대로 두지만,
        #            이 구현은 단순화를 위해 전체 차원 회전만 지원한다.
        #            이 제약을 명시적 에러로 알리는 것이 침묵하는 잘못된 동작보다 낫다.
        """Test with rotary_dim < head_size raises error."""
        head_size = 64   # [한국어] 헤드 크기 64 — Llama/GPT2 스타일의 일반적인 크기
        rotary_dim = 32  # Only rotate first half
        # [한국어] rotary_dim=32는 head_size=64의 절반만 회전하는 부분 적용을 의도하지만,
        #          현재 구현은 이를 지원하지 않으므로 에러가 발생해야 한다.

        # Current implementation requires rotary_dim == head_size
        with pytest.raises(ValueError, match="rotary_dim must equal head_size"):
            # [한국어] pytest.raises: ValueError가 발생하는지 확인하는 컨텍스트 매니저.
            #          match= 인자로 에러 메시지가 "rotary_dim must equal head_size"를 포함하는지도 검증.
            RotaryEmbedding(
                head_size, rotary_dim, max_position_embeddings=100, base=10000.0
                # [한국어] 이 생성자 호출이 ValueError를 raise해야 with 블록이 성공으로 간주됨.
                #          에러가 발생하지 않거나 다른 예외가 발생하면 테스트 실패.
            )

    def test_batch_positions(self):
        # [한국어]
        # 테스트 목적: 2D shape의 positions 텐서(batch, seq)를 올바르게 처리하는지 확인한다.
        # 시나리오: positions.shape = (2, 3)으로 2개 배치, 각 3개 시퀀스 위치를 지정하고
        #           forward() 후 q_rot.shape == (2, 4, 3, 16)인지 검증한다.
        # 기대 결과: q_rot.shape == (2, 4, 3, head_size).
        #            실제 prefill에서 InferenceExecutor는 (batch, seq_len) shape의 positions를
        #            forward()에 전달하므로 이 형태를 올바르게 처리해야 한다.
        #            Decode 단계에서는 positions.shape = (batch, 1)이 된다.
        """Test with batched positions of different shapes."""
        head_size = 16   # [한국어] 소형 헤드 크기
        rotary_dim = 16  # [한국어] 전체 차원에 RoPE 적용
        rope = RotaryEmbedding(  # [한국어] 기본 RoPE 인스턴스 — 위치 100까지 캐시 보유
            head_size, rotary_dim, max_position_embeddings=100, base=10000.0
        )

        # 2D positions (batch, seq)
        positions = torch.tensor([[0, 1, 2], [3, 4, 5]])
        # [한국어] shape (2, 3) positions 텐서:
        #   배치 0: [0, 1, 2] — 첫 번째 시퀀스의 3개 토큰 위치 (0, 1, 2번째 위치)
        #   배치 1: [3, 4, 5] — 두 번째 시퀀스의 3개 토큰 위치 (3, 4, 5번째 위치)
        #   실제 prefill에서는 각 배치가 독립적인 요청이며 위치가 다를 수 있다.
        query = torch.randn(2, 4, 3, head_size)  # [한국어] shape (batch=2, num_heads=4, seq=3, head_size=16) Q 텐서
        key = torch.randn(2, 4, 3, head_size)    # [한국어] shape (batch=2, num_heads=4, seq=3, head_size=16) K 텐서

        q_rot, k_rot = rope(positions, query, key)  # [한국어] 2D positions로 forward() 호출 — 각 배치·위치에 대해 캐시를 인덱싱하고 회전 적용
        assert q_rot.shape == (2, 4, 3, head_size)
        # [한국어] 출력 shape 검증: (batch=2, heads=4, seq=3, head_size=16).
        #          2D positions 처리 시에도 입력 query와 동일한 shape이 유지되어야 이후 어텐션 연산이 가능하다.


if __name__ == "__main__":
    pytest.main([__file__, "-v"])  # [한국어] 이 파일을 직접 실행할 때 pytest를 verbose 모드(-v)로 구동 — 각 테스트 이름과 결과를 상세 출력
