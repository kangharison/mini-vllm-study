# [한국어] 가중치 로더 단위 테스트 (test_loaders.py)
#
# === 파일의 역할 ===
# 이 파일은 minivllm.utils.loader 모듈의 가중치 로딩 기능을 검증한다.
# safetensors 형식의 체크포인트 파일에서 모델 가중치를 로드하는 load_model()과
# 기본 가중치 로더(get_default_weight_loader())의 동작을 테스트한다.
# 정상 케이스(파라미터 매칭, 형상 검증), 오류 케이스(없는 경로, 빈 디렉토리),
# 커스텀 가중치 로더(PackedModulesMapping, 사용자 정의 loader callable),
# 형상 불일치 시 경고/스킵 동작을 검증한다.
#
# === 전체 아키텍처에서의 위치 ===
# 가중치 로더는 LLMEngine 초기화 시 ModelRunner가 모델 파라미터를 디스크에서 읽어
# GPU/NPU 메모리에 올리는 데 사용된다.
# 호출 체인: LLMEngine.__init__ → ModelRunner.__init__ → load_model(model, weight_dir)
#            → 각 파라미터에 weight_loader(param, tensor) 호출
# 실행 컨텍스트: pytest 수집기 (단일 프로세스, 임시 파일시스템 사용, GPU 불필요).
# 이 테스트는 실제 LLM 가중치 없이 소형 더미 텐서로 로딩 로직을 검증한다.
#
# === 타 모듈과의 연결 ===
# 의존: minivllm.utils.loader (load_model, get_default_weight_loader)
# 의존: safetensors.torch.save_file — 테스트용 safetensors 파일 생성
# 의존: torch.nn (nn.Module, nn.Linear, nn.Embedding, nn.Parameter)
# 실제 사용: ColumnParallelLinear/RowParallelLinear/QKVParallelLinear의 weight 파라미터에는
#   각 레이어가 제공하는 custom weight_loader가 붙어있어 TP 분할 슬라이싱을 담당한다.
#   PackedModulesMapping은 여러 파라미터가 하나의 체크포인트 키에 묶인 경우
#   (예: Q/K/V가 packed_qkv로 저장된 경우) 분리 로딩에 사용된다.
#
# === 주요 함수/구조체 요약 ===
# DemoModel             — 다양한 파라미터 타입(Linear×2, Embedding)과 PackedModulesMapping을 가진 테스트 모델
# CustomWeightLoaderModel — weight에 custom callable을 붙여 스케일링 로딩을 시뮬레이션하는 테스트 모델
# _create_test_weights  — 두 개의 safetensors 파일(shard)에 더미 텐서를 저장하는 헬퍼
# TestBasicLoading      — 정상 로딩 케이스: 파라미터 매칭, 형상 보존 검증
# TestErrorHandling     — 오류 케이스: 없는 경로 FileNotFoundError, 빈 디렉토리 ValueError
# TestCustomWeightLoader— 커스텀 weight_loader callable이 올바르게 호출되는지 검증
# TestShapeValidation   — 형상 일치 시 정상 로드, 불일치 시 경고+스킵 검증
"""Tests for the weight loader functionality.

Tests various scenarios including:
- Basic weight loading from safetensors
- Error handling for missing/empty directories
- Custom weight loaders on parameters
- Shape validation in default weight loader
"""

import tempfile  # [한국어] 임시 디렉토리 생성 (테스트 후 자동 정리)
from pathlib import Path  # [한국어] 파일 경로를 OS 독립적으로 조작

import pytest   # [한국어] raises 데코레이터로 예외 발생 검증
import torch    # [한국어] 테스트 텐서 생성(torch.randn), allclose 검증
import torch.nn as nn  # [한국어] DemoModel 및 CustomWeightLoaderModel 구성에 사용
from safetensors.torch import save_file  # [한국어] 테스트용 safetensors 체크포인트 파일 생성

from minivllm.utils.loader import get_default_weight_loader, load_model
# [한국어] get_default_weight_loader: 기본 파라미터 복사 로더 팩토리 함수
# [한국어] load_model: safetensors 파일에서 모델 파라미터를 로드하는 메인 함수


class DemoModel(nn.Module):
    """Demo model with various parameter types for testing."""
    # [한국어] 가중치 로딩 테스트를 위한 더미 PyTorch 모델.
    # 실제 LLM 모델의 파라미터 구조를 단순화한 형태:
    #   - linear1 (10→20): ColumnParallelLinear 대신 일반 nn.Linear 사용
    #   - linear2 (20→30): RowParallelLinear 대신 일반 nn.Linear 사용
    #   - embedding (vocab=100, dim=50): 토큰 임베딩 레이어 시뮬레이션
    #   - packed_modules_mapping: QKV-packed 가중치 분해 매핑 (실제 TP 레이어의 매핑 시뮬레이션)

    def __init__(self):
        super().__init__()
        # [한국어] nn.Module.__init__ 호출 — 파라미터 등록 준비
        self.linear1 = nn.Linear(10, 20)
        # [한국어] linear1: 입력 10차원 → 출력 20차원 선형 레이어 (weight: [20,10], bias: [20])
        self.linear2 = nn.Linear(20, 30)
        # [한국어] linear2: 입력 20차원 → 출력 30차원 선형 레이어 (weight: [30,20], bias: [30])
        self.embedding = nn.Embedding(100, 50)
        # [한국어] embedding: vocab_size=100개 토큰, embedding_dim=50차원 임베딩 테이블

        self.packed_modules_mapping = {
            "packed_": ("linear1.", 0),
            # [한국어] "packed_" 접두사: linear1의 shard_id=0으로 로드
            "sharded_": ("linear2.", 1),
            # [한국어] "sharded_" 접두사: linear2의 shard_id=1로 로드
        }
        # [한국어] packed_modules_mapping: 체크포인트 키 접두사 → (파라미터 접두사, shard_id) 매핑
        # 실제 사용: QKV-packed 가중치를 Q, K, V 파라미터로 분리할 때 사용

    def get_parameter(self, name: str) -> nn.Parameter:
        # [한국어] get_parameter - 파라미터 이름으로 nn.Parameter를 검색하는 헬퍼 메서드.
        # @param name: 검색할 파라미터의 완전한 이름 (예: "linear1.weight")
        # @return: 해당 이름의 nn.Parameter 객체
        # @raises AttributeError: 해당 이름의 파라미터가 없을 때
        # 호출자: load_model()이 각 체크포인트 텐서에 매칭되는 파라미터를 찾을 때 사용
        for param_name, param in self.named_parameters():
            # [한국어] named_parameters(): 모든 파라미터를 (이름, 텐서) 쌍으로 순회
            if param_name == name:
                # [한국어] 이름이 정확히 일치하는 파라미터를 찾으면 즉시 반환
                return param
        raise AttributeError(f"Parameter '{name}' not found")
        # [한국어] 이름이 일치하는 파라미터가 없으면 AttributeError 발생


class CustomWeightLoaderModel(nn.Module):
    """Model with custom weight loader for testing."""
    # [한국어] 커스텀 weight_loader callable을 테스트하기 위한 더미 모델.
    # 실제 TP 레이어(ColumnParallelLinear 등)는 weight 파라미터에
    # weight_loader 속성을 붙여 load_model()이 기본 복사 대신 custom 로딩을 수행하게 한다.
    # 이 모델은 weight_loader가 호출될 때 텐서를 0.5배로 스케일링하여 저장하는 예시를 보여준다.

    def __init__(self):
        super().__init__()
        # [한국어] nn.Module.__init__ 호출 — 파라미터 등록 준비
        self.linear = nn.Linear(5, 10)
        # [한국어] linear: 입력 5차원 → 출력 10차원 선형 레이어 (weight: [10,5])
        self.linear.weight.weight_loader = self._custom_weight_loader
        # [한국어] weight.weight_loader 속성: load_model()이 이 파라미터를 로드할 때
        #   기본 copy_() 대신 이 callable을 호출하도록 설정

    def _custom_weight_loader(
        self,
        param: nn.Parameter,
        tensor: torch.Tensor,
        shard_id: int = 0,
    ) -> None:
        # [한국어] _custom_weight_loader - 커스텀 가중치 로딩 로직 (텐서를 0.5배로 스케일링).
        # @param param: 로드 대상 파라미터 (self.linear.weight)
        # @param tensor: 체크포인트에서 읽은 원본 텐서
        # @param shard_id: TP 분할 시 어떤 shard를 로드할지 (PackedModulesMapping에서 전달)
        # @return: None (param.data를 in-place 수정)
        # 실제 사용: ColumnParallelLinear의 weight_loader는 tensor를 TP worker 수로 슬라이싱.
        # 호출자: load_model()이 param.weight_loader 속성을 발견하면 기본 로더 대신 이 함수 호출
        param.data.copy_(tensor * 0.5)
        # [한국어] 원본 텐서를 0.5배로 스케일링하여 파라미터에 복사
        # [한국어] in-place copy_()로 파라미터 데이터를 직접 수정 (메모리 효율)


def _create_test_weights(directory: Path) -> None:
    """Create test safetensors files."""
    # [한국어] _create_test_weights - 두 개의 safetensors 샤드 파일을 생성하는 테스트 헬퍼.
    # @param directory: safetensors 파일을 저장할 디렉토리
    # @return: None (directory에 파일 2개 생성)
    # 실제 HF 모델은 가중치를 model-NNNNN-of-MMMMM.safetensors 형식으로 분할 저장한다.
    # 이 함수는 DemoModel의 파라미터와 이름이 일치하는 더미 텐서를 두 샤드에 나눠 저장한다.
    tensors1 = {
        "linear1.weight": torch.randn(20, 10),
        # [한국어] linear1.weight: shape=[20, 10], dtype=float32 (출력 20, 입력 10)
        "linear1.bias": torch.randn(20),
        # [한국어] linear1.bias: shape=[20], dtype=float32
        "embedding.weight": torch.randn(100, 50),
        # [한국어] embedding.weight: shape=[100, 50] (vocab_size=100, embed_dim=50)
    }
    tensors2 = {
        "linear2.weight": torch.randn(30, 20),
        # [한국어] linear2.weight: shape=[30, 20], dtype=float32 (출력 30, 입력 20)
        "linear2.bias": torch.randn(30),
        # [한국어] linear2.bias: shape=[30], dtype=float32
    }
    save_file(tensors1, directory / "model-00001-of-00002.safetensors")
    # [한국어] 첫 번째 샤드 파일 저장 (linear1, embedding 포함)
    # [한국어] HF 명명 컨벤션: model-NNNNN-of-MMMMM.safetensors (NNNNN=현재 샤드, MMMMM=전체 수)
    save_file(tensors2, directory / "model-00002-of-00002.safetensors")
    # [한국어] 두 번째 샤드 파일 저장 (linear2 포함)


class TestBasicLoading:
    """Test basic weight loading from safetensors files."""
    # [한국어] 기본 가중치 로딩 테스트 클래스.
    # safetensors 파일에서 모델 파라미터가 올바르게 로드되는지 검증한다.
    # load_model()은 디렉토리의 모든 safetensors 파일을 순회하며
    # 파라미터 이름이 일치하는 경우 값을 복사한다.

    def test_loads_matching_parameters(self):
        """Test that matching parameters are loaded."""
        # [한국어] 테스트 목적: load_model() 호출 후 파라미터 값이 실제로 변경됐는지 확인.
        # 시나리오: 더미 safetensors를 생성하고 DemoModel에 로드.
        # 기대 결과: linear1.weight가 로드 전과 다른 값을 가짐 (랜덤 초기화값과 달라야 함).
        with tempfile.TemporaryDirectory() as temp_dir:
            # [한국어] TemporaryDirectory: 테스트 종료 후 자동으로 디렉토리와 파일 삭제
            temp_path = Path(temp_dir)
            _create_test_weights(temp_path)
            # [한국어] 테스트용 safetensors 파일 두 개 생성

            model = DemoModel()
            # [한국어] DemoModel 인스턴스 생성 (파라미터는 랜덤 초기화)
            old_weight = model.linear1.weight.data.clone()
            # [한국어] 로드 전 linear1.weight 값을 복사 저장 (비교용)
            # [한국어] .clone(): 텐서 값을 새로운 메모리에 복사 (원본 변경 추적용)

            load_model(model, str(temp_path))
            # [한국어] safetensors 파일에서 파라미터 로드
            # [한국어] 파라미터 이름 매칭: "linear1.weight" → model.linear1.weight에 복사

            assert not torch.equal(model.linear1.weight.data, old_weight)
            # [한국어] 로드 후 linear1.weight 값이 변경됐는지 확인
            # [한국어] torch.equal(): 두 텐서의 모든 원소가 동일하면 True → not으로 변경됨 확인

    def test_all_params_have_expected_shapes(self):
        """Test that all parameters maintain expected shapes after loading."""
        # [한국어] 테스트 목적: 로드 후 모든 파라미터의 형상이 초기화 시와 동일한지 확인.
        # 시나리오: safetensors 파일의 텐서 형상이 모델 파라미터 형상과 일치하는 경우.
        # 기대 결과: linear1.weight=[20,10], linear2.weight=[30,20], embedding.weight=[100,50].
        with tempfile.TemporaryDirectory() as temp_dir:
            temp_path = Path(temp_dir)
            _create_test_weights(temp_path)
            # [한국어] 모델 파라미터와 형상이 일치하는 더미 safetensors 파일 생성

            model = DemoModel()
            load_model(model, str(temp_path))
            # [한국어] 가중치 로드 실행

            assert model.linear1.weight.shape == (20, 10)
            # [한국어] linear1.weight 형상이 초기화와 동일한지 확인: [out=20, in=10]
            assert model.linear2.weight.shape == (30, 20)
            # [한국어] linear2.weight 형상이 초기화와 동일한지 확인: [out=30, in=20]
            assert model.embedding.weight.shape == (100, 50)
            # [한국어] embedding.weight 형상이 초기화와 동일한지 확인: [vocab=100, dim=50]


class TestErrorHandling:
    """Test error handling for invalid inputs."""
    # [한국어] 잘못된 입력에 대한 오류 처리 테스트 클래스.
    # load_model()은 존재하지 않는 경로나 빈 디렉토리에 대해 명확한 예외를 발생시켜야 한다.

    def test_nonexistent_directory_raises(self):
        """Test that nonexistent directory raises FileNotFoundError."""
        # [한국어] 테스트 목적: 존재하지 않는 경로를 전달했을 때 FileNotFoundError가 발생하는지 확인.
        # 시나리오: 파일시스템에 없는 경로("/non/existent/path")로 load_model() 호출.
        # 기대 결과: FileNotFoundError 발생.
        model = DemoModel()
        with pytest.raises(FileNotFoundError):
            # [한국어] FileNotFoundError: 경로가 존재하지 않을 때 발생
            load_model(model, "/non/existent/path")
            # [한국어] 없는 경로 — 파일 탐색 자체가 실패해야 함

    def test_empty_directory_raises(self):
        """Test that empty directory raises ValueError."""
        # [한국어] 테스트 목적: safetensors 파일이 없는 빈 디렉토리를 전달했을 때 ValueError가 발생하는지 확인.
        # 시나리오: 존재하는 디렉토리이지만 *.safetensors 파일이 없는 경우.
        # 기대 결과: ValueError 발생 (로드할 파일이 없음을 명시적으로 알림).
        model = DemoModel()
        with tempfile.TemporaryDirectory() as temp_dir:
            # [한국어] 빈 임시 디렉토리 생성 (safetensors 파일 없음)
            with pytest.raises(ValueError):
                # [한국어] ValueError: 로드 가능한 safetensors/bin 파일이 없을 때 발생
                load_model(model, temp_dir)
                # [한국어] 빈 디렉토리 전달 — ValueError가 발생해야 함


class TestCustomWeightLoader:
    """Test custom weight loader callable on parameter attributes."""
    # [한국어] 파라미터에 붙어있는 커스텀 weight_loader callable 테스트 클래스.
    # 실제 TP 레이어는 weight_loader 속성을 통해 로드 방법을 커스터마이즈한다.
    # 이 테스트는 load_model()이 weight_loader 속성을 발견하고 올바르게 호출하는지 검증한다.

    def test_custom_loader_scales_weights(self):
        """Test that custom weight loader is called and modifies weights."""
        # [한국어] 테스트 목적: weight_loader callable이 있는 파라미터에 대해 커스텀 로직이 적용되는지 확인.
        # 시나리오: 텐서를 0.5배로 스케일링하는 커스텀 로더 — 로드 후 값이 원본*0.5인지 검증.
        # 기대 결과: model.linear.weight.data ≈ original_tensor * 0.5 (atol=1e-6).
        with tempfile.TemporaryDirectory() as temp_dir:
            temp_path = Path(temp_dir)
            test_tensor = torch.randn(10, 5)
            # [한국어] 로드할 텐서: shape=[10, 5], dtype=float32 (CustomWeightLoaderModel.linear.weight와 동일)
            save_file({"linear.weight": test_tensor}, temp_path / "custom.safetensors")
            # [한국어] "linear.weight" 키로 safetensors 파일 생성
            # [한국어] HF 컨벤션과 달리 단일 파일이지만 load_model은 *.safetensors 파일 전체를 순회

            model = CustomWeightLoaderModel()
            # [한국어] CustomWeightLoaderModel 생성 — linear.weight에 _custom_weight_loader 등록됨
            load_model(model, str(temp_path))
            # [한국어] load_model: "linear.weight" 발견 → weight_loader 속성 확인
            #   → _custom_weight_loader(param, test_tensor) 호출 → param.data = test_tensor * 0.5

            expected = test_tensor * 0.5
            # [한국어] 커스텀 로더가 적용된 기댓값: 원본 텐서의 50%
            assert torch.allclose(model.linear.weight.data, expected, atol=1e-6)
            # [한국어] 로드된 가중치와 기댓값이 절대 오차 1e-6 이내로 일치하는지 확인
            # [한국어] torch.allclose: 원소별 |a - b| ≤ atol + rtol * |b| 조건 검사


class TestShapeValidation:
    """Test shape validation in default_weight_loader."""
    # [한국어] 기본 가중치 로더의 형상 검증 테스트 클래스.
    # 체크포인트 텐서의 형상이 파라미터 형상과 다른 경우,
    # 기본 로더는 경고를 출력하고 로딩을 건너뛰어 파라미터를 보호한다.

    def test_correct_shape_loads_successfully(self):
        """Test that matching shapes load correctly."""
        # [한국어] 테스트 목적: 형상이 일치하는 텐서가 정상적으로 파라미터에 복사되는지 확인.
        # 시나리오: param.shape == tensor.shape == (5, 3) — 형상 완전 일치.
        # 기대 결과: 로드 후 param.data == tensor (값이 완전히 동일).
        default_weight_loader = get_default_weight_loader()
        # [한국어] get_default_weight_loader(): 기본 copy_ 로더 팩토리 함수 호출 → callable 반환
        param = nn.Parameter(torch.randn(5, 3))
        # [한국어] param: shape=[5, 3], dtype=float32 (로드 대상 파라미터)
        correct_tensor = torch.randn(5, 3)
        # [한국어] correct_tensor: shape=[5, 3] — param과 형상이 동일 (정상 케이스)
        default_weight_loader(param, correct_tensor)
        # [한국어] default_weight_loader 호출: param.data.copy_(correct_tensor) 수행
        assert torch.allclose(param.data, correct_tensor)
        # [한국어] 로드 후 param 값이 correct_tensor와 완전히 일치하는지 확인

    def test_wrong_shape_warns_and_skips(self):
        """Test that shape mismatch warns and skips loading."""
        # [한국어] 테스트 목적: 형상이 불일치하는 텐서가 로딩될 때 파라미터 값이 변경되지 않는지 확인.
        # 시나리오: param.shape=(5,3), tensor.shape=(4,2) — 형상 불일치.
        # 기대 결과: 경고 메시지 출력 후 param.data는 원본 랜덤 초기화값을 유지.
        # 도메인 배경: 모델 아키텍처와 체크포인트 형상이 맞지 않을 때 (예: TP 설정 변경)
        #   기본 로더는 안전하게 스킵하고 경고를 출력한다.
        default_weight_loader = get_default_weight_loader()
        # [한국어] 기본 가중치 로더 생성
        param = nn.Parameter(torch.randn(5, 3))
        # [한국어] param: shape=[5, 3] (로드 대상 파라미터)
        original = param.data.clone()
        # [한국어] 원본 파라미터 값을 복사 저장 (로딩 후 변경 여부 확인용)
        wrong_tensor = torch.randn(4, 2)
        # [한국어] wrong_tensor: shape=[4, 2] — param shape [5, 3]과 불일치 (오류 케이스)
        default_weight_loader(param, wrong_tensor)
        # [한국어] 형상 불일치 → 경고 로그 출력 + 파라미터 값 변경 없이 스킵
        assert torch.equal(param.data, original)
        # [한국어] 로딩이 스킵되어 param.data가 original과 동일한지 확인
        # [한국어] torch.equal: 형상과 모든 원소가 완전히 동일하면 True
