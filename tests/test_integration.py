# [한국어] mini-vLLM 컴포넌트 통합 테스트 (test_integration.py)
#
# === 파일의 역할 ===
# 이 파일은 Config, Sequence, SamplingParams, 블록 관리 등 여러 컴포넌트가
# 함께 동작할 때의 상호작용을 테스트하는 통합 테스트 모음이다.
# 실제 모델 로드 없이 컴포넌트 간 인터페이스와 데이터 흐름을 검증한다.
# 시퀀스 라이프사이클(WAITING → RUNNING → FINISHED), 블록 기반 메모리 관리,
# SamplingParams 제약 조건이 Sequence에 올바르게 전파되는지를 확인한다.
#
# === 전체 아키텍처에서의 위치 ===
# 통합 테스트는 단위 테스트보다 넓은 범위를 검증한다. 여기서는 실제 모델/GPU 없이
# Config + Sequence + SamplingParams 세 컴포넌트의 협력을 검증한다.
# 호출 체인: pytest → [이 파일] → Config, Sequence, SamplingParams (실제 구현)
# 실행 컨텍스트: pytest 수집기 (단일 프로세스, CPU만 사용, 실제 GPU/모델 불필요).
# 완전한 엔드-투-엔드 통합(LLM.generate → 실제 추론)은 별도의 slow 테스트로 분리됨.
#
# === 타 모듈과의 연결 ===
# 의존: minivllm.config.Config — 엔진 전역 설정 (모델 경로, 시퀀스/블록 파라미터)
# 의존: minivllm.engine.sequence.Sequence — 추론 요청 상태 단위 (토큰, 블록 테이블, 상태)
# 의존: minivllm.engine.sequence.SequenceStatus — WAITING/RUNNING/FINISHED 상태 enum
# 의존: minivllm.sampling_params.SamplingParams — 토큰 샘플링 설정 (temperature, max_tokens 등)
# 이 테스트들은 실제 스케줄러나 블록 매니저를 호출하지 않고,
# Sequence의 공개 API만 사용하여 블록 계산/상태 전이를 검증한다.
#
# === 주요 함수/구조체 요약 ===
# TestConfigAndSequenceIntegration — Config와 SamplingParams/Sequence가 함께 올바르게 동작하는지 검증
# TestSequenceLifecycle          — WAITING → RUNNING → FINISHED 상태 전이와 토큰 추가 동작 검증
# TestBlockManagement            — num_blocks, last_block_num_tokens, block_table 추적 검증
# TestSamplingParameters         — SamplingParams 제약 조건과 Sequence 전파 검증
"""Integration tests for mini-vLLM components.

Tests the interaction between multiple components to ensure
the system works end-to-end.
"""

from pathlib import Path  # [한국어] 임시 모델 디렉토리 경로 조작에 사용

import pytest  # [한국어] raises 데코레이터로 ValueError 예외 검증에 사용

from minivllm.config import Config  # [한국어] 엔진 전역 설정 데이터클래스 — 모델 경로, 시퀀스 파라미터 등
from minivllm.engine.sequence import Sequence, SequenceStatus  # [한국어] 추론 요청 상태 단위 및 상태 enum
from minivllm.sampling_params import SamplingParams  # [한국어] 샘플링 하이퍼파라미터 (temperature, max_tokens 등)


class TestConfigAndSequenceIntegration:
    """Test integration between Config and Sequence."""
    # [한국어] Config와 Sequence/SamplingParams의 협력 동작을 검증하는 통합 테스트 클래스.
    # Config의 설정값(max_num_seqs, max_model_len 등)이 시퀀스 생성 시 올바르게 반영되는지,
    # SamplingParams 값이 Sequence에 올바르게 전달되는지를 확인한다.

    def test_sampling_params_from_config(self, tmp_path: Path) -> None:
        """Test that SamplingParams works with Config."""
        # [한국어] 테스트 목적: Config와 SamplingParams가 각자 독립적으로 올바르게 생성되고
        #   설정값이 보존되는지 확인.
        # 시나리오: Config(max_num_seqs=128)와 SamplingParams(max_tokens=512)를 생성하고
        #   각 필드가 설정값 그대로 저장됐는지 검증.
        # 기대 결과: config.max_num_seqs==128, sampling_params.max_tokens==512.
        model_dir = tmp_path / "test_model"  # [한국어] pytest tmp_path fixture로 제공된 임시 디렉토리 하위에 모델 디렉토리 생성
        model_dir.mkdir()  # [한국어] 물리 디렉토리 생성 (Config가 경로 존재 여부를 검증함)
        (model_dir / "config.json").write_text('{"model_type": "llama"}')
        # [한국어] HF 형식의 최소 config.json 작성 — Config가 모델 타입을 읽기 위해 필요

        config = Config(str(model_dir), max_num_seqs=128)
        # [한국어] max_num_seqs=128: Scheduler가 동시에 처리할 수 있는 최대 시퀀스 수 설정
        sampling_params = SamplingParams(temperature=0.8, max_tokens=512)
        # [한국어] temperature=0.8: 다양성 있는 샘플링 (1.0=원래 분포, 0=그리디)
        # [한국어] max_tokens=512: 한 시퀀스에서 생성할 최대 토큰 수

        assert config.max_num_seqs == 128  # [한국어] Config에 설정한 max_num_seqs가 저장됐는지 확인
        assert sampling_params.max_tokens == 512  # [한국어] SamplingParams의 max_tokens가 저장됐는지 확인

    def test_sequence_with_config_max_tokens(self, tmp_path: Path) -> None:
        """Test sequence creation with parameters matching config."""
        # [한국어] 테스트 목적: SamplingParams의 max_tokens가 Config.max_model_len보다 작아야 하며,
        #   Sequence에 올바르게 전달되는지 확인.
        # 시나리오: max_model_len=2048인 Config와 max_tokens=256인 SamplingParams 조합.
        #   max_tokens(256) < max_model_len(2048)이어야 유효한 설정이다.
        # 기대 결과: sampling_params.max_tokens < config.max_model_len,
        #   Sequence 생성 후 seq.max_tokens == 256.
        model_dir = tmp_path / "test_model"  # [한국어] 임시 모델 디렉토리 경로 구성
        model_dir.mkdir()  # [한국어] 디렉토리 생성
        (model_dir / "config.json").write_text('{"model_type": "llama"}')
        # [한국어] 최소 HF config.json — Config 초기화에 필요

        config = Config(str(model_dir), max_model_len=2048)
        # [한국어] max_model_len=2048: 단일 시퀀스의 최대 길이 (프롬프트+생성 토큰 합산)
        sampling_params = SamplingParams(max_tokens=256)
        # [한국어] max_tokens=256: 생성 단계에서 최대 256개의 새 토큰을 생성

        # Sequence max_tokens should be less than config max_model_len
        # [한국어] max_tokens이 max_model_len보다 작아야 정상 동작 (합산 길이 초과 방지)
        assert sampling_params.max_tokens < config.max_model_len

        token_ids = [1, 2, 3]  # [한국어] 3개의 프롬프트 토큰 ID (최소 시퀀스)
        seq = Sequence(token_ids, sampling_params)
        # [한국어] Sequence(token_ids, params): 프롬프트 토큰과 샘플링 파라미터로 시퀀스 생성
        assert seq.max_tokens == 256
        # [한국어] SamplingParams의 max_tokens가 Sequence에 올바르게 전달됐는지 확인


class TestSequenceLifecycle:
    """Test the lifecycle of a sequence through generation."""
    # [한국어] Sequence 상태 전이(WAITING → RUNNING → FINISHED)와
    # 토큰 추가/완료 판정 동작을 검증하는 라이프사이클 테스트 클래스.
    # Sequence는 LLM 추론에서 하나의 요청을 나타내며,
    # 스케줄러가 상태를 전이하고 완료 시 자원을 회수한다.

    def test_sequence_status_transitions(self) -> None:
        """Test valid status transitions for a sequence."""
        # [한국어] 테스트 목적: Sequence가 WAITING → RUNNING → FINISHED 순서로 상태 전이되고
        #   각 상태에서의 속성(num_tokens, is_finished)이 올바른지 검증.
        # 시나리오: 시퀀스 생성(WAITING) → RUNNING 전환 → 토큰 2개 추가 → FINISHED 전환.
        # 기대 결과: WAITING 시 num_tokens=3, RUNNING 후 토큰 추가로 num_tokens=5,
        #   FINISHED 시 is_finished=True.
        seq = Sequence([1, 2, 3])
        # [한국어] Sequence([1,2,3]): 프롬프트 토큰 3개로 시퀀스 생성, 초기 상태는 WAITING

        # Initial status is WAITING
        # [한국어] 새 시퀀스는 항상 WAITING 상태로 시작 — 스케줄러가 RUNNING으로 전환하기 전 대기
        assert seq.status == SequenceStatus.WAITING

        # Transition to RUNNING
        # [한국어] 스케줄러가 이 시퀀스를 처리 대상으로 선택하면 RUNNING으로 전환
        seq.status = SequenceStatus.RUNNING
        assert seq.status == SequenceStatus.RUNNING

        # Generate some tokens
        # [한국어] Decode 단계에서 ModelRunner가 새 토큰을 생성하면 append_token()으로 추가
        seq.append_token(4)  # [한국어] 첫 번째 생성 토큰 추가 (토큰 ID=4)
        seq.append_token(5)  # [한국어] 두 번째 생성 토큰 추가 (토큰 ID=5)
        assert seq.num_tokens == 5
        # [한국어] 프롬프트 3개 + 생성 2개 = 전체 5개 토큰

        # Transition to FINISHED
        # [한국어] EOS 토큰이나 max_tokens 도달 시 Scheduler가 FINISHED로 전환
        seq.status = SequenceStatus.FINISHED
        assert seq.is_finished is True
        # [한국어] is_finished: status == FINISHED를 확인하는 프로퍼티

    def test_sequence_state_preservation(self) -> None:
        """Test that sequence state is preserved through operations."""
        # [한국어] 테스트 목적: 토큰 추가 후에도 원본 프롬프트 토큰과 SamplingParams 값이
        #   그대로 보존되는지 확인.
        # 시나리오: 원본 프롬프트 [1,2,3]에 생성 토큰 [4,5]를 추가한 후
        #   prompt_token_ids, completion_token_ids, temperature, max_tokens 검증.
        # 기대 결과: prompt_token_ids는 변경 없이 [1,2,3], completion_token_ids는 [4,5].
        original_prompt = [1, 2, 3]  # [한국어] 검증에 사용할 원본 프롬프트 토큰 목록
        params = SamplingParams(temperature=0.9, max_tokens=100)
        # [한국어] temperature=0.9: 분포를 약간 평탄화하여 다양한 토큰 생성
        # [한국어] max_tokens=100: 최대 100개의 토큰을 생성
        seq = Sequence(original_prompt, params)
        # [한국어] Sequence 생성: 프롬프트와 SamplingParams를 함께 전달

        # Verify initial state
        # [한국어] 초기 상태 검증: prompt_token_ids가 원본 그대로이고 num_prompt_tokens가 3임
        assert seq.prompt_token_ids == original_prompt
        # [한국어] prompt_token_ids: 최초 입력 프롬프트 토큰 목록 (불변)
        assert seq.num_prompt_tokens == 3
        # [한국어] num_prompt_tokens: 프롬프트 길이 = Prefill에서 처리할 토큰 수

        # Add tokens
        # [한국어] Decode 단계 시뮬레이션: RUNNING 상태로 전환 후 생성 토큰 추가
        seq.status = SequenceStatus.RUNNING  # [한국어] WAITING → RUNNING 상태 전환
        seq.append_token(4)  # [한국어] 생성 토큰 4 추가
        seq.append_token(5)  # [한국어] 생성 토큰 5 추가

        # Verify state after additions
        # [한국어] 토큰 추가 후 상태 검증
        assert seq.prompt_token_ids == original_prompt  # Unchanged
        # [한국어] 생성 토큰 추가 후에도 원본 프롬프트는 변경되지 않아야 함
        assert seq.completion_token_ids == [4, 5]
        # [한국어] completion_token_ids: 생성 단계에서 추가된 토큰만 반환
        assert seq.temperature == 0.9
        # [한국어] SamplingParams의 temperature가 Sequence에 올바르게 전달됐는지 확인
        assert seq.max_tokens == 100
        # [한국어] SamplingParams의 max_tokens가 Sequence에 올바르게 전달됐는지 확인


class TestBlockManagement:
    """Test block-based memory management for sequences."""
    # [한국어] PagedAttention의 블록 기반 KV 캐시 메모리 관리를 검증하는 테스트 클래스.
    # mini-vLLM은 KV 캐시를 고정 크기 블록(기본 64 토큰)으로 관리하며,
    # Sequence는 자신이 사용하는 블록의 인덱스를 block_table로 추적한다.
    # 이 테스트들은 Sequence의 블록 수 계산과 block_table 속성을 검증한다.

    def test_single_block_sequence(self) -> None:
        """Test sequence that fits in single block."""
        # [한국어] 테스트 목적: 50개 토큰을 가진 시퀀스가 정확히 1개 블록에 들어가는지 확인.
        # 도메인 배경: 기본 kvcache_block_size=64이므로 50토큰은 1블록(64슬롯) 안에 맞음.
        # 기대 결과: num_blocks=1, num_cached_blocks=0 (아직 블록이 캐시에 등록되지 않음).
        token_ids = list(range(50))  # [한국어] 0~49 범위의 50개 토큰 ID 목록 생성
        seq = Sequence(token_ids)
        # [한국어] 50개 토큰은 블록 크기 64 안에 맞으므로 1개 블록 필요

        assert seq.num_blocks == 1
        # [한국어] num_blocks: ceil(num_tokens / block_size) = ceil(50/64) = 1
        assert seq.num_cached_blocks == 0
        # [한국어] num_cached_blocks: 프리픽스 캐시에서 재사용 가능한 블록 수 (초기 0)

    def test_multi_block_sequence(self) -> None:
        """Test sequence spanning multiple blocks."""
        # [한국어] 테스트 목적: 200개 토큰이 4개 블록에 걸쳐 분산되는지, 마지막 블록의 잔여 토큰 수 검증.
        # 도메인 배경: 200토큰 / 64블록크기 = 3.125 → 4블록 필요.
        #   블록 0: 토큰 0~63 (64개), 블록 1: 64~127 (64개),
        #   블록 2: 128~191 (64개), 블록 3: 192~199 (8개, 마지막).
        # 기대 결과: num_blocks=4, last_block_num_tokens=8 (200 - 3*64 = 8).
        # Create a sequence with 200 tokens (> 3 blocks of 64)
        token_ids = list(range(200))  # [한국어] 0~199 범위의 200개 토큰 ID 목록 생성
        seq = Sequence(token_ids)

        assert seq.num_blocks == 4
        # [한국어] ceil(200/64) = 4개 블록 필요
        assert seq.last_block_num_tokens == 8  # 200 - 3*64
        # [한국어] 마지막 블록에 들어있는 토큰 수 = 200 mod 64 = 8 (마지막 블록 점유율)

    def test_block_allocation_tracking(self) -> None:
        """Test tracking of block allocation."""
        # [한국어] 테스트 목적: num_cached_tokens 설정 후 num_cached_blocks가 올바르게 계산되는지 확인.
        # 도메인 배경: 프리픽스 캐시에서 블록이 재사용되면 BlockManager가
        #   seq.num_cached_tokens를 업데이트한다. 64토큰 캐시 = 1블록 캐시.
        # 기대 결과: 초기 num_cached_tokens=0, 설정 후 num_cached_blocks=1.
        seq = Sequence([1] * 64)
        # [한국어] [1]*64: 64개의 동일 토큰(ID=1)으로 구성된 시퀀스 (정확히 1블록)

        # Initially no cached tokens
        # [한국어] 새 시퀀스는 프리픽스 캐시 히트가 없으므로 cached_tokens=0
        assert seq.num_cached_tokens == 0  # [한국어] 캐시된 토큰 없음
        assert seq.num_cached_blocks == 0  # [한국어] 캐시된 블록 없음

        # Simulate caching tokens (would be done by block_manager)
        # [한국어] BlockManager가 프리픽스 캐시 히트 시 설정하는 동작을 시뮬레이션
        seq.num_cached_tokens = 64  # [한국어] 64개 토큰이 프리픽스 캐시에서 재사용 가능
        assert seq.num_cached_blocks == 1
        # [한국어] 64토큰 / 64블록크기 = 1개 블록이 캐시에서 재사용 가능

    def test_block_table_management(self) -> None:
        """Test block table tracking."""
        # [한국어] 테스트 목적: block_table 속성이 BlockManager의 할당 결과를 올바르게 추적하는지 확인.
        # 도메인 배경: block_table은 이 시퀀스가 점유한 물리 KV 캐시 블록의 ID 목록이다.
        #   ModelRunner는 이 block_table을 Context에 넣어 Attention 레이어가
        #   슬롯 매핑(slot = block_id * block_size + offset)을 계산할 때 사용한다.
        # 기대 결과: 초기 block_table=[], 할당 후 len(block_table)==3.
        seq = Sequence([1] * 128)
        # [한국어] 128개 토큰 = 2블록 필요 (128 / 64 = 2)
        # [한국어] 실제 블록 할당은 BlockManager가 수행; 여기서는 block_table 속성 접근만 테스트

        # Block table starts empty
        # [한국어] 새 시퀀스의 block_table은 빈 리스트 — BlockManager.allocate() 전까지는 할당 없음
        assert seq.block_table == []

        # Simulate block allocation
        # [한국어] BlockManager.allocate()가 [0, 1, 2] 블록을 할당했다고 시뮬레이션
        seq.block_table = [0, 1, 2]  # [한국어] 물리 블록 ID 0, 1, 2 할당 (세 번째는 미래 확장용)
        assert len(seq.block_table) == 3
        # [한국어] 할당된 블록 수가 3개인지 확인


class TestSamplingParameters:
    """Test sampling parameter constraints."""
    # [한국어] SamplingParams의 제약 조건 검증과 Sequence에의 전파를 검증하는 테스트 클래스.
    # SamplingParams는 사용자가 LLM.generate()에 전달하는 샘플링 하이퍼파라미터로,
    # temperature, max_tokens, ignore_eos 등이 있다.
    # Sequence는 이 값들을 내부적으로 저장하여 Sampler와 완료 판정에 사용한다.

    def test_sampling_params_constraints(self) -> None:
        """Test that sampling parameters enforce constraints."""
        # [한국어] 테스트 목적: SamplingParams의 유효 입력/무효 입력 경계 조건을 통합 검증.
        # 시나리오 1: 유효한 파라미터 (temperature=0.7, max_tokens=256, ignore_eos=False).
        # 시나리오 2: temperature=0 (그리디 샘플링) — 허용됨.
        # 시나리오 3: temperature=-0.1 — 거부됨.
        # 시나리오 4: max_tokens=0 — 거부됨.
        # 기대 결과: 유효한 파라미터는 저장되고, 무효한 파라미터는 ValueError 발생.

        # Valid params
        # [한국어] 정상 범위의 파라미터로 SamplingParams 생성 테스트
        params = SamplingParams(temperature=0.7, max_tokens=256, ignore_eos=False)
        assert params.temperature == 0.7   # [한국어] temperature 저장 확인
        assert params.max_tokens == 256    # [한국어] max_tokens 저장 확인
        assert params.ignore_eos is False  # [한국어] ignore_eos 저장 확인 (False = EOS 토큰에서 멈춤)

        # Temperature boundary: 0 is allowed (greedy), negative is not
        # [한국어] temperature=0: 그리디 샘플링 — 항상 가장 높은 확률의 토큰 선택 (확정적 출력)
        greedy = SamplingParams(temperature=0)
        assert greedy.temperature == 0  # [한국어] temperature=0은 유효 (그리디 디코딩)

        with pytest.raises(ValueError):
            SamplingParams(temperature=-0.1)
            # [한국어] 음수 temperature는 확률 분포를 뒤집는 의미 없는 값이므로 거부

        # Max tokens boundary
        # [한국어] max_tokens=0이면 아무 토큰도 생성하지 않으므로 의미 없음 → 거부
        with pytest.raises(ValueError):
            SamplingParams(max_tokens=0)
            # [한국어] 최소 1개 이상의 토큰을 생성해야 유효한 요청

    def test_sampling_params_in_sequence(self) -> None:
        """Test sampling parameters applied to sequences."""
        # [한국어] 테스트 목적: SamplingParams 값이 Sequence 생성 시 올바르게 전달되고 저장되는지 확인.
        # 시나리오: ignore_eos=True (EOS 무시, 강제로 max_tokens까지 생성)인 경우 포함.
        # 기대 결과: seq.temperature, seq.max_tokens, seq.ignore_eos가 params와 일치.
        params = SamplingParams(temperature=0.6, max_tokens=512, ignore_eos=True)
        # [한국어] temperature=0.6: 기본(1.0)보다 낮아 더 집중된 샘플링
        # [한국어] max_tokens=512: 최대 512개 생성 토큰
        # [한국어] ignore_eos=True: EOS 토큰이 생성되어도 중단하지 않고 max_tokens까지 계속 생성
        seq = Sequence([1, 2, 3], params)
        # [한국어] 3개 프롬프트 토큰과 SamplingParams로 Sequence 생성

        assert seq.temperature == params.temperature
        # [한국어] Sequence.temperature == SamplingParams.temperature (0.6)
        assert seq.max_tokens == params.max_tokens
        # [한국어] Sequence.max_tokens == SamplingParams.max_tokens (512)
        assert seq.ignore_eos == params.ignore_eos
        # [한국어] Sequence.ignore_eos == SamplingParams.ignore_eos (True)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
    # [한국어] 이 파일을 직접 실행할 때 verbose 모드로 pytest 실행 (IDE 디버깅 시 편의)
