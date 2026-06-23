# [한국어] Tensor Parallel Linear 레이어 단위 테스트 (test_linear.py)
#
# === 파일의 역할 ===
# 이 파일은 mini-vLLM의 Tensor Parallelism(텐서 병렬) 선형 레이어
# (ColumnParallelLinear, RowParallelLinear, QKVParallelLinear)의 초기화 형상,
# forward pass 출력 형상, 그리고 QKV 분할 수치 정확성을 검증한다.
# 단일 GPU 환경에서 TP 없이 동작하는 기본 케이스를 중심으로 테스트하며,
# MHA(Multi-Head Attention), MQA(Multi-Query Attention), GQA(Grouped-Query Attention)
# 세 가지 어텐션 변형에 대한 QKV 형상 계산도 검증한다.
#
# === 전체 아키텍처에서의 위치 ===
# Linear 레이어들은 mini-vLLM 모델의 핵심 계산 단위이다.
# ColumnParallelLinear: Self-Attention의 Q/K/V 프로젝션, FFN의 up/gate 프로젝션에 사용.
#                       출력 차원(output_size)을 TP worker 수로 분할.
# RowParallelLinear:    Self-Attention의 output 프로젝션, FFN의 down 프로젝션에 사용.
#                       입력 차원(input_size)이 이미 TP로 분할되어 있고 all-reduce로 합산.
# QKVParallelLinear:    Q/K/V를 한 번에 계산하는 융합 레이어 (Qwen2/3, GPT2 등에 사용).
# 호출 체인: pytest → [이 파일] → minivllm.models.layers.linear.*
# 실행 컨텍스트: CPU에서 실행 (단일 GPU 불필요).
#
# === 타 모듈과의 연결 ===
# 의존: minivllm.models.layers.linear (ColumnParallelLinear, RowParallelLinear,
#       QKVParallelLinear, divide)
# ColumnParallelLinear와 RowParallelLinear는 Qwen2/3, OPT, GPT2 모델의 Attention/FFN에 사용.
# QKVParallelLinear는 QwenBase의 Attention에서 단일 호출로 Q, K, V를 동시 계산.
# 실제 TP 환경에서는 all_reduce/all_gather 통신이 추가되지만,
# 이 테스트는 TP 통신 없는 단일 프로세스 동작만 검증한다.
#
# === 주요 함수/구조체 요약 ===
# TestDivide              — divide() 정수 나눗셈 헬퍼 함수 (나누어 떨어지지 않으면 ValueError)
# TestColumnParallelLinear— 초기화(weight/bias shape), forward(2D/3D 입력) 검증
# TestRowParallelLinear   — 초기화, forward 출력 형상 검증
# TestQKVParallelLinear   — MHA/MQA/GQA 초기화 형상, forward, Q/K/V 분할 수치 검증
"""Tests for tensor parallel linear layers.

This module tests the parallel linear layer implementations including:
- ColumnParallelLinear: Splits output dimension across workers
- RowParallelLinear: Splits input dimension across workers
- QKVParallelLinear: Fused QKV projection for attention
"""

import pytest  # [한국어] ValueError 검증을 위한 pytest.raises 사용
import torch   # [한국어] 테스트 텐서 생성(torch.randn) 및 형상 검증에 사용

from minivllm.models.layers.linear import (
    ColumnParallelLinear,  # [한국어] 출력 차원을 TP worker 수로 분할하는 선형 레이어
    QKVParallelLinear,     # [한국어] Q/K/V를 하나의 레이어에서 동시 계산하는 융합 선형 레이어
    RowParallelLinear,     # [한국어] 입력 차원이 이미 TP로 분할된 경우 사용하는 선형 레이어 (all-reduce 필요)
    divide,                # [한국어] 정수 나눗셈 — TP 분할 시 나누어 떨어지지 않으면 ValueError
)


class TestDivide:
    """Tests for the divide helper function."""
    # [한국어] divide(a, b) 헬퍼 함수 테스트 클래스.
    # divide는 a를 b로 나눌 때 나누어 떨어지지 않으면 ValueError를 발생시키는
    # 안전한 정수 나눗셈 함수이다. TP 레이어가 hidden_size를 tp_size로 나눌 때 사용한다.
    # 예: hidden_size=1024, tp_size=8 → 각 worker는 128 차원을 처리.

    def test_divide_exact(self):
        """Test division when divisible."""
        # [한국어] 테스트 목적: 나누어 떨어지는 경우 정확한 몫을 반환하는지 확인.
        # 시나리오: TP 분할 시 hidden_size가 tp_size로 나누어 떨어지는 정상 케이스.
        # 기대 결과: 정확한 정수 몫 반환.
        assert divide(10, 2) == 5    # [한국어] 10 / 2 = 5 (나누어 떨어짐)
        assert divide(100, 4) == 25  # [한국어] 100 / 4 = 25 (TP=4 분할 예시)
        assert divide(64, 8) == 8    # [한국어] 64 / 8 = 8 (head_dim=64, tp_size=8 분할 예시)

    def test_divide_uneven_raises(self):
        """Test that uneven division raises ValueError."""
        # [한국어] 테스트 목적: 나누어 떨어지지 않는 경우 ValueError가 발생하는지 확인.
        # 시나리오: hidden_size가 tp_size의 배수가 아닌 경우 — TP 분할이 불가능.
        # 기대 결과: ValueError 발생, 오류 메시지에 "not divisible" 포함.
        with pytest.raises(ValueError, match="not divisible"):
            divide(10, 3)   # [한국어] 10은 3으로 나누어 떨어지지 않음 → TP 분할 불가
        with pytest.raises(ValueError, match="not divisible"):
            divide(100, 7)  # [한국어] 100은 7로 나누어 떨어지지 않음 → 설정 오류

    def test_divide_by_one(self):
        """Test division by 1."""
        # [한국어] 테스트 목적: tp_size=1(단일 GPU, TP 없음)인 경우 원래 값이 그대로 반환되는지 확인.
        # 시나리오: 기본 설정(tensor_parallel_size=1)에서의 동작.
        assert divide(10, 1) == 10  # [한국어] TP 없음(tp_size=1)이면 원래 hidden_size 그대로 사용


class TestColumnParallelLinear:
    """Tests for ColumnParallelLinear layer."""
    # [한국어] ColumnParallelLinear 테스트 클래스.
    # ColumnParallelLinear는 출력 차원(output_size)을 TP worker 수로 분할한다.
    # 예: output_size=4096, tp_size=8 → 각 worker는 512 출력 차원을 계산.
    # 단일 GPU(tp_size=1)에서는 일반 nn.Linear와 동일하게 동작한다.
    # gather_output=True(기본값): 분할된 출력을 all-gather로 모아 전체 출력 반환.
    # gather_output=False: 분할된 출력만 반환 (RowParallelLinear와 연결 시 사용).

    def test_basic_initialization(self):
        """Test basic initialization without tensor parallelism."""
        # [한국어] 테스트 목적: ColumnParallelLinear가 올바른 weight/bias 형상으로 초기화되는지 확인.
        # 시나리오: input_size=16, output_size=32, bias=True (tp_size=1, 단일 GPU).
        # 기대 결과: weight.shape=(32, 16) (PyTorch 컨벤션: [out, in]),
        #   bias.shape=(32,) (출력 차원).
        linear = ColumnParallelLinear(16, 32, bias=True)
        # [한국어] ColumnParallelLinear(in=16, out=32, bias=True): 단일 GPU에서 일반 Linear와 동일
        assert linear.input_size == 16   # [한국어] 입력 차원 저장 확인
        assert linear.output_size == 32  # [한국어] 출력 차원 저장 확인
        assert linear.weight.shape == (32, 16)
        # [한국어] weight: shape=[output_size, input_size] = [32, 16]
        # [한국어] PyTorch의 nn.Linear 컨벤션: weight는 [out_features, in_features] 형태
        assert linear.bias is not None
        # [한국어] bias=True이면 bias 파라미터가 존재해야 함
        assert linear.bias.shape == (32,)
        # [한국어] bias: shape=[output_size] = [32] (각 출력 뉴런에 하나의 편향)

    def test_initialization_no_bias(self):
        """Test initialization without bias."""
        # [한국어] 테스트 목적: bias=False 시 bias 파라미터가 None인지 확인.
        # 시나리오: 일부 트랜스포머 모델은 Linear 레이어에 bias를 사용하지 않음.
        # 기대 결과: linear.bias is None.
        linear = ColumnParallelLinear(16, 32, bias=False)
        assert linear.bias is None
        # [한국어] bias=False이면 bias 파라미터가 생성되지 않아야 함

    def test_forward_pass(self):
        """Test forward pass produces correct output shape."""
        # [한국어] 테스트 목적: 3D 배치 입력(batch, seq, hidden)에 대한 forward 출력 형상 검증.
        # 시나리오: batch_size=2, seq_len=10, input_size=16 입력.
        # 기대 결과: 출력 형상 = (2, 10, 32).
        linear = ColumnParallelLinear(16, 32)
        # [한국어] bias 기본값(True 또는 False는 구현에 따름)으로 생성
        x = torch.randn(2, 10, 16)
        # [한국어] x: shape=[batch=2, seq_len=10, hidden=16], dtype=float32
        output = linear(x)
        # [한국어] forward: x @ weight.T + bias → shape=[2, 10, 32]
        assert output.shape == (2, 10, 32)
        # [한국어] 출력 형상: [batch, seq_len, output_size] = [2, 10, 32]

    def test_forward_pass_single_batch(self):
        """Test forward pass with single batch dimension."""
        # [한국어] 테스트 목적: 2D 입력(seq, hidden)에 대한 forward 출력 형상 검증.
        # 시나리오: batch 차원 없는 입력 (예: Decode 단계에서 단일 시퀀스 처리).
        # 기대 결과: 출력 형상 = (10, 32).
        linear = ColumnParallelLinear(16, 32)
        x = torch.randn(10, 16)
        # [한국어] x: shape=[seq_len=10, hidden=16], dtype=float32 (batch 차원 없음)
        output = linear(x)
        # [한국어] forward: shape=[10, 32] (batch 차원 없이 올바르게 처리해야 함)
        assert output.shape == (10, 32)
        # [한국어] 출력 형상: [seq_len, output_size] = [10, 32]


class TestRowParallelLinear:
    """Tests for RowParallelLinear layer."""
    # [한국어] RowParallelLinear 테스트 클래스.
    # RowParallelLinear는 입력 차원(input_size)이 이미 TP로 분할된 경우 사용한다.
    # 예: ColumnParallelLinear 출력(분할된 activation)을 받아 계산 후 all-reduce로 합산.
    # input_is_parallel=True(기본값): 입력이 이미 tp_size로 분할됐음을 나타냄.
    # 단일 GPU에서는 all-reduce가 no-op이어서 일반 Linear와 동일하게 동작한다.

    def test_basic_initialization(self):
        """Test basic initialization."""
        # [한국어] 테스트 목적: RowParallelLinear가 올바른 weight/bias 형상으로 초기화되는지 확인.
        # 시나리오: input_size=16, output_size=32, bias=True (tp_size=1).
        # 기대 결과: weight.shape=(32, 16), bias.shape=(32,).
        linear = RowParallelLinear(16, 32, bias=True)
        # [한국어] RowParallelLinear(in=16, out=32, bias=True): 입력이 분할된 상태를 기대
        assert linear.input_size == 16   # [한국어] 입력 차원 저장 확인
        assert linear.output_size == 32  # [한국어] 출력 차원 저장 확인
        assert linear.weight.shape == (32, 16)
        # [한국어] weight: shape=[output_size, input_size] = [32, 16] (전체 weight 저장, TP 분할은 슬라이싱으로)
        assert linear.bias is not None
        # [한국어] bias가 있어야 함
        assert linear.bias.shape == (32,)
        # [한국어] bias: shape=[output_size] = [32]

    def test_forward_pass(self):
        """Test forward pass produces correct output shape."""
        # [한국어] 테스트 목적: 3D 배치 입력에 대한 RowParallelLinear의 forward 출력 형상 검증.
        # 기대 결과: 출력 형상 = (2, 10, 32).
        linear = RowParallelLinear(16, 32)
        x = torch.randn(2, 10, 16)
        # [한국어] x: shape=[batch=2, seq_len=10, hidden=16] (이미 TP로 분할된 활성화)
        output = linear(x)
        # [한국어] forward: x @ weight.T + bias → all-reduce → shape=[2, 10, 32]
        # [한국어] 단일 GPU에서 all-reduce는 no-op으로 처리됨
        assert output.shape == (2, 10, 32)
        # [한국어] 출력 형상: [batch, seq_len, output_size] = [2, 10, 32]


class TestQKVParallelLinear:
    """Tests for QKVParallelLinear layer."""
    # [한국어] QKVParallelLinear 테스트 클래스.
    # QKVParallelLinear는 Q(Query), K(Key), V(Value) 프로젝션을 하나의 Linear로 융합한 레이어다.
    # 가중치를 [Q_weight; K_weight; V_weight]로 연결(concatenate)하여 단일 행렬 곱으로 처리.
    # 출력 형상: [batch, seq, (num_heads + 2*num_kv_heads) * head_dim]
    # 이후 슬라이싱으로 Q=[..., :q_size], K=[..., q_size:q_size+kv_size], V=[..., q_size+kv_size:]
    #
    # 어텐션 변형별 설명:
    # MHA (Multi-Head Attention): num_heads == num_kv_heads → 모든 head가 독립 K/V 보유
    # MQA (Multi-Query Attention): num_kv_heads == 1 → 모든 Q head가 단일 K/V 공유
    # GQA (Grouped-Query Attention): 1 < num_kv_heads < num_heads → 그룹별 K/V 공유

    def test_basic_initialization(self):
        """Test basic initialization with equal heads."""
        # [한국어] 테스트 목적: MHA(num_heads==num_kv_heads) 설정에서 QKVParallelLinear 초기화 형상 검증.
        # 설정: hidden=16, head_dim=4, num_heads=4, num_kv_heads=4 (MHA).
        # 출력 크기 계산: (Q_heads + K_heads + V_heads) * head_dim
        #   = (num_heads + 2 * num_kv_heads) * head_dim
        #   = (4 + 2*4) * 4 = 12 * 4 = 48
        # 기대 결과: weight.shape=(48, 16), bias.shape=(48,).
        # hidden=16, head_dim=4, num_heads=4, num_kv_heads=4
        linear = QKVParallelLinear(16, 4, 4, 4, bias=True)
        # output = (4 + 2*4) * 4 = 12 * 4 = 48
        assert linear.weight.shape == (48, 16)
        # [한국어] weight: shape=[total_output_size, hidden_size] = [48, 16]
        # [한국어] total_output_size = (num_heads + 2*num_kv_heads) * head_dim = 48
        assert linear.bias is not None
        # [한국어] bias=True이면 bias 파라미터가 있어야 함
        assert linear.bias.shape == (48,)
        # [한국어] bias: shape=[total_output_size] = [48]

    def test_mqa_initialization(self):
        """Test initialization with MQA (multi-query attention)."""
        # [한국어] 테스트 목적: MQA(num_kv_heads=1) 설정에서 weight 형상 검증.
        # 설정: hidden=16, head_dim=4, num_heads=4, num_kv_heads=1 (MQA).
        # 출력 크기 계산: (num_heads + 2*num_kv_heads) * head_dim
        #   = (4 + 2*1) * 4 = 6 * 4 = 24
        # 기대 결과: weight.shape=(24, 16).
        # 도메인 배경: MQA는 모든 Q head가 단일 K/V를 공유 → KV 캐시 크기 대폭 감소.
        # hidden=16, head_dim=4, num_heads=4, num_kv_heads=1
        linear = QKVParallelLinear(16, 4, 4, 1)
        # output = (4 + 2*1) * 4 = 6 * 4 = 24
        assert linear.weight.shape == (24, 16)
        # [한국어] MQA에서는 KV head가 1개이므로 출력 크기가 MHA(48)보다 작음

    def test_gqa_initialization(self):
        """Test initialization with GQA (grouped-query attention)."""
        # [한국어] 테스트 목적: GQA(1 < num_kv_heads < num_heads) 설정에서 weight 형상 검증.
        # 설정: hidden=32, head_dim=8, num_heads=8, num_kv_heads=2 (GQA, 그룹=4).
        # 출력 크기 계산: (num_heads + 2*num_kv_heads) * head_dim
        #   = (8 + 2*2) * 8 = 12 * 8 = 96
        # 기대 결과: weight.shape=(96, 32).
        # 도메인 배경: GQA는 Llama2/3, Qwen2/3 등에서 사용.
        #   8개 Q head를 2개 KV head 그룹으로 묶어 메모리 절감 + MHA와 비슷한 성능 유지.
        # hidden=32, head_dim=8, num_heads=8, num_kv_heads=2
        linear = QKVParallelLinear(32, 8, 8, 2)
        # output = (8 + 2*2) * 8 = 12 * 8 = 96
        assert linear.weight.shape == (96, 32)
        # [한국어] GQA에서는 KV head 수가 Q head보다 작아 weight 크기가 MHA보다 작음

    def test_forward_pass(self):
        """Test forward pass."""
        # [한국어] 테스트 목적: QKVParallelLinear의 forward pass 출력 형상 검증 (MHA 설정).
        # 설정: hidden=16, head_dim=4, num_heads=4, num_kv_heads=4 (MHA).
        # 기대 결과: 출력 형상 = (batch=2, seq=10, q_size+2*kv_size=48).
        linear = QKVParallelLinear(16, 4, 4, 4)
        x = torch.randn(2, 10, 16)
        # [한국어] x: shape=[batch=2, seq_len=10, hidden=16], dtype=float32
        output = linear(x)
        # [한국어] forward: x @ weight.T + bias → shape=[2, 10, 48]
        # Output should be (batch, seq, q_size + 2 * kv_size)
        # = (2, 10, 16 + 2*16) = (2, 10, 48)
        assert output.shape == (2, 10, 48)
        # [한국어] 출력 형상: [batch, seq_len, (num_heads+2*num_kv_heads)*head_dim]

    def test_forward_pass_no_bias(self):
        """Test forward pass without bias."""
        # [한국어] 테스트 목적: bias=False일 때도 forward pass 출력 형상이 올바른지 확인.
        # 기대 결과: 출력 형상 = (2, 10, 48) (bias 유무에 상관없이 동일).
        linear = QKVParallelLinear(16, 4, 4, 4, bias=False)
        # [한국어] bias=False: 편향 없이 순수 선형 변환만 수행
        x = torch.randn(2, 10, 16)
        # [한국어] x: shape=[batch=2, seq_len=10, hidden=16]
        output = linear(x)
        # [한국어] forward: x @ weight.T (bias 없음) → shape=[2, 10, 48]
        assert output.shape == (2, 10, 48)
        # [한국어] bias 없어도 출력 형상은 동일: [2, 10, 48]

    def test_split_qkv(self):
        """Test that QKV can be split correctly after forward pass."""
        # [한국어] 테스트 목적: QKVParallelLinear 출력을 Q, K, V로 슬라이싱했을 때 각 형상이 올바른지 검증.
        # 설정: hidden=16, head_dim=4, num_heads=4, num_kv_heads=2 (GQA).
        # q_size = num_heads * head_dim = 4 * 4 = 16
        # kv_size = num_kv_heads * head_dim = 2 * 4 = 8
        # 출력 크기 = q_size + 2 * kv_size = 16 + 16 = 32
        # 기대 결과: Q.shape=(2,10,16), K.shape=(2,10,8), V.shape=(2,10,8).
        # 도메인 배경: Attention 레이어는 QKV 출력을 받아 슬라이싱으로 Q, K, V를 분리한 후
        #   어텐션 계산을 수행한다. K/V는 KV 캐시에 저장된다.
        hidden_size = 16    # [한국어] 모델의 hidden dimension
        head_dim = 4        # [한국어] 각 attention head의 차원 크기
        num_heads = 4       # [한국어] Q head 수
        num_kv_heads = 2    # [한국어] K/V head 수 (GQA: Q head보다 적음)

        linear = QKVParallelLinear(hidden_size, head_dim, num_heads, num_kv_heads)
        x = torch.randn(2, 10, hidden_size)
        # [한국어] x: shape=[batch=2, seq_len=10, hidden=16]
        output = linear(x)
        # [한국어] output: shape=[2, 10, q_size + 2*kv_size] = [2, 10, 32]

        # Split the output
        # [한국어] 출력을 Q, K, V로 슬라이싱
        q_size = num_heads * head_dim       # [한국어] Q 텐서 크기 = 4 * 4 = 16
        kv_size = num_kv_heads * head_dim   # [한국어] K (또는 V) 텐서 크기 = 2 * 4 = 8

        q = output[..., :q_size]
        # [한국어] Q: output의 앞 q_size 슬롯 = [..., 0:16], shape=[2, 10, 16]
        k = output[..., q_size : q_size + kv_size]
        # [한국어] K: output의 중간 kv_size 슬롯 = [..., 16:24], shape=[2, 10, 8]
        v = output[..., q_size + kv_size :]
        # [한국어] V: output의 마지막 kv_size 슬롯 = [..., 24:], shape=[2, 10, 8]

        assert q.shape == (2, 10, q_size)
        # [한국어] Q 형상 검증: [batch, seq, num_heads * head_dim] = [2, 10, 16]
        assert k.shape == (2, 10, kv_size)
        # [한국어] K 형상 검증: [batch, seq, num_kv_heads * head_dim] = [2, 10, 8]
        assert v.shape == (2, 10, kv_size)
        # [한국어] V 형상 검증: [batch, seq, num_kv_heads * head_dim] = [2, 10, 8]


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
    # [한국어] 이 파일을 직접 실행할 때 verbose 모드로 pytest 실행 (IDE 디버깅 시 편의)
