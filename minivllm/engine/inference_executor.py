"""Inference Executor module for handling model inference execution.

This module provides the InferenceExecutor class which handles:
- KV cache management and allocation
- CUDA Graph optimization for efficient decode
- Token sampling and generation
- Batch execution and optimization
- Performance monitoring and metrics collection
- Input preparation for both prefill and decode phases
"""
# [한국어] 추론 실행기(InferenceExecutor) 모듈 (inference_executor.py)
#
# === 파일의 역할 ===
# InferenceExecutor는 mini-vLLM 추론 파이프라인에서 실제 GPU/NPU 연산을
# 책임지는 핵심 실행 엔진이다. 크게 세 가지 역할을 수행한다.
# (1) KV 캐시 할당/레이어 배분: 요청된 설정(block_size, 레이어 수,
#     헤드 수, head_dim)에 따라 연속 텐서를 한 번 할당하고, 각 어텐션
#     레이어의 k_cache/v_cache 속성에 슬라이스를 주입한다.
# (2) Prefill/Decode 입력 준비: slot_mapping·block_tables·cu_seqlens 등
#     어텐션 커널이 필요로 하는 보조 텐서를 매 스텝 구성하고
#     contextvars(Context)를 통해 어텐션 레이어에 전달한다.
# (3) CUDA/NPU Graph 캡처·리플레이: Decode 단계 GPU 연산을 정적 그래프로
#     한 번 캡처해두고 매 스텝 replay()로 재실행해 CPU 스케줄링 오버헤드를 제거한다.
#
# === 전체 아키텍처에서의 위치 ===
# 호출 체인 (Rank 0 기준):
#   LLMEngine.step()
#     → ModelRunner.run()
#         → InferenceExecutor.execute_batch()   ← 이 파일
#             → _prepare_prefill/decode_input() : 입력 텐서 구성
#             → _execute_model()                : 모델 forward + (CUDA Graph replay)
#             → _sample_tokens()                : logits → 다음 토큰
#
# 초기화 체인:
#   ModelRunner.__init__()
#     → InferenceExecutor.__init__()
#     → InferenceExecutor.initialize()
#         → _allocate_kv_cache()
#         → _initialize_sampler()
#         → _optimize_model()
#         → _warmup_model()
#     → InferenceExecutor.capture_device_graphs()
#
# 실행 컨텍스트: Rank 0 메인 프로세스(Python 스레드)에서 호출된다.
# 텐서 연산은 self.device(CUDA/NPU/…)에서 실행된다.
# Rank > 0 worker도 같은 클래스를 사용하지만, Rank 0이 broadcast한
# 입력을 받아 model.forward()를 실행하는 역할만 담당한다.
#
# === 타 모듈과의 연결 ===
# 의존:
#   - Config (minivllm/config.py): 블록 크기, 레이어/헤드 수, 메모리 설정, TP 크기
#   - Sequence (engine/sequence.py): block_table, num_cached_tokens, last_token 등
#     읽기 전용으로 접근; Sequence 상태 변경은 하지 않는다.
#   - Sampler (sampling/sampler.py): logits → 다음 토큰 ID 변환
#   - Context / set_context / get_context (utils/context.py):
#     contextvars로 추론 컨텍스트를 어텐션 레이어에 주입(thread-safe)
#   - device utils (utils/device.py): 디바이스 감지, 메모리 조회,
#     DeviceGraph 클래스, pin_memory 여부, synchronize 등
#
# 공유 자료구조:
#   - kv_cache: (2, num_layers, num_blocks, block_size, num_kv_heads, head_dim) 텐서.
#     0번 인덱스 = K 캐시, 1번 인덱스 = V 캐시.
#     _assign_kv_cache_to_layers()가 각 Attention 레이어의 k_cache/v_cache에
#     레이어별 슬라이스를 주입한다. Attention 레이어는 이 텐서에 직접 쓴다.
#   - graph_vars: CUDA Graph 캡처 시 고정된 입력/출력 버퍼 딕셔너리.
#     replay() 호출 전 in-place 업데이트로 값을 바꿔 넣는다.
#
# === 주요 함수/구조체 요약 ===
#   initialize()            : KV 캐시 할당 + 샘플러 초기화 + 모델 최적화 + warmup
#   execute_batch()         : 배치 추론 진입점 — 입력 준비 → forward → 샘플링
#   _prepare_prefill_input(): Prefill용 텐서 구성 (cu_seqlens, slot_mapping 등)
#   _prepare_decode_input() : Decode용 텐서 구성 — 사전 할당 CPU 버퍼로 H2D 비용 최소화
#   _execute_model()        : CUDA Graph vs Eager 분기 후 model.forward() 실행
#   capture_device_graphs() : Decode 단계 그래프 캡처 (배치 크기별 다중 캡처)
#   _allocate_kv_cache()    : KV 캐시 텐서 할당 + 레이어별 슬라이스 주입

from typing import Any  # [한국어] 타입 힌트용 — 모델/그래프 객체의 구체 타입 없이 Any로 수용

import torch  # [한국어] 텐서 연산, 디바이스 메모리, 자동미분 비활성화에 사용

from minivllm.config import Config  # [한국어] 전역 설정 (block_size, max_num_seqs, dtype 등)
from minivllm.engine.sequence import Sequence  # [한국어] 생성 요청 1개의 상태 (block_table, token_ids 등)
from minivllm.sampling.sampler import Sampler  # [한국어] logits → 다음 토큰 ID 샘플러
from minivllm.utils.context import get_context, reset_context, set_context
# [한국어] contextvars 기반 추론 컨텍스트 API.
#   set_context(): Prefill/Decode 분기에 필요한 텐서(slot_mapping 등)를 전파
#   get_context(): 어텐션 레이어가 호출해 컨텍스트를 읽음
#   reset_context(): 스텝 완료 후 컨텍스트 초기화 (메모리 누수 방지)
from minivllm.utils.device import (
    DeviceGraphContext,        # [한국어] with 블록으로 그래프 캡처 구간을 감싸는 컨텍스트 매니저
    empty_cache,               # [한국어] 디바이스 메모리 캐시 해제 (torch.cuda.empty_cache 추상)
    get_current_device,        # [한국어] 현재 활성 디바이스 반환 (cuda:0, npu:0 등)
    get_device_graph_class,    # [한국어] 디바이스별 Graph 클래스 반환 (torch.cuda.CUDAGraph 등)
    mem_get_info,              # [한국어] (free_bytes, total_bytes) 반환 — KV 블록 수 계산에 사용
    memory_stats,              # [한국어] 피크/현재 할당량 반환 — 가용 메모리 추정에 사용
    move_tensor_to_device,     # [한국어] 텐서를 대상 디바이스로 이동 (non_blocking 지원)
    reset_peak_memory_stats,   # [한국어] 피크 메모리 통계 초기화 — warmup 전 기준점 설정
    should_use_pin_memory,     # [한국어] CUDA 디바이스면 pin_memory=True 권장 (H2D DMA 가속)
    supports_cuda_graph,       # [한국어] 현재 디바이스가 그래프 캡처를 지원하는지 여부
    synchronize,               # [한국어] 디바이스 스트림 동기화 — 그래프 캡처 완료 대기
)
from minivllm.utils.logger_utils import get_logger  # [한국어] rank-aware 컬러 로거

logger = get_logger(__name__)  # [한국어] 분산 추론 시 Rank 0만 INFO 이상 출력하는 로거 인스턴스

__all__ = ["InferenceExecutor"]  # [한국어] 이 모듈의 공개 API — 외부에서 import 가능한 이름


class InferenceExecutor:
    """Handles model inference execution and optimization.

    This class is responsible for the actual execution of model inference,
    including KV cache management, CUDA graph optimization, and efficient
    batch processing.

    Attributes:
        config: Engine configuration.
        model: The loaded language model.
        device: Current device for execution.
        sampler: Token sampler for generation.
        kv_cache: Pre-allocated tensor for KV cache.
        block_size: Number of tokens per cache block.
        enforce_eager: Whether to skip device graph optimization.
        graphs: Dictionary of captured device graphs for different batch sizes.
        graph_vars: Shared tensors for device graphs.
    """
    # [한국어]
    # InferenceExecutor - 모델 추론 실행 및 최적화 담당
    #
    # 이 클래스의 인스턴스는 ModelRunner가 보유하며, 배치 추론 실행의
    # 실질적인 책임을 진다. 주요 필드 역할:
    #
    #   config            : 전역 Config 객체. block_size, max_num_seqs,
    #                       device_memory_utilization 등 모든 설정의 원본.
    #   model             : 로드된 언어 모델 (nn.Module). forward() 호출 대상.
    #                       cleanup() 후 None으로 설정된다.
    #   device            : 현재 실행 디바이스 (torch.device). cuda:0, npu:0 등.
    #   sampler           : Sampler 인스턴스. logits → 토큰 ID 변환.
    #                       initialize() 시 생성, cleanup() 시 None.
    #   kv_cache          : KV 캐시 전체를 담는 단일 연속 텐서.
    #                       shape = (2, num_layers, num_blocks, block_size,
    #                               num_kv_heads, head_dim)
    #                       0번 인덱스 = K 캐시, 1번 인덱스 = V 캐시.
    #                       _assign_kv_cache_to_layers()가 레이어별로 슬라이스를 분배.
    #   block_size        : 블록 하나에 담기는 토큰 수 (config.kvcache_block_size).
    #                       반드시 64의 배수여야 한다(Config 검증).
    #   num_kv_heads      : KV 헤드 수. GQA 모델에서 Q 헤드 수보다 작을 수 있다.
    #   head_dim          : 각 헤드의 차원 크기 (hidden_size // num_attention_heads).
    #   num_layers        : 트랜스포머 레이어 수 (hf_config.num_hidden_layers).
    #   dtype             : 모델 가중치/KV 캐시 dtype (float16, bfloat16, float32).
    #                       모델 첫 파라미터에서 읽거나 config.dtype에서 결정.
    #   enforce_eager     : True이면 CUDA Graph를 사용하지 않고 매 스텝 eager 실행.
    #                       디버깅 시 유용하나 Decode 단계 속도가 느리다.
    #   graphs            : {batch_size: DeviceGraph} 딕셔너리.
    #                       capture_device_graphs()가 배치 크기별로 채운다.
    #   graph_vars        : CUDA Graph 캡처 시 고정된 입력/출력 버퍼.
    #                       replay() 전 in-place 업데이트로 값을 교체한다.
    #   graph_bs          : 캡처된 배치 크기 목록 (오름차순 정렬).
    #                       _execute_model()이 batch_size >= 인 최소값을 선택한다.
    #   graph_pool        : (미사용 예약) 그래프 메모리 풀.
    #
    # Decode 단계 사전 할당 버퍼 (per-step 할당 오버헤드 제거):
    #   _decode_input_ids_cpu    : CPU 스테이징 버퍼, shape=(max_seqs,), long
    #   _decode_positions_cpu    : CPU 스테이징 버퍼, shape=(max_seqs,), long
    #   _decode_slot_mapping_cpu : CPU 스테이징 버퍼, shape=(max_seqs,), int32
    #   _decode_context_lens_cpu : CPU 스테이징 버퍼, shape=(max_seqs,), int32
    #   _decode_input_ids        : 디바이스 버퍼, CPU 버퍼의 복사 대상
    #   _decode_positions        : 디바이스 버퍼
    #   _decode_slot_mapping     : 디바이스 버퍼
    #   _decode_context_lens     : 디바이스 버퍼
    #   _decode_block_tables_cpu : CPU 블록 테이블 버퍼, shape=(max_seqs, max_blocks)
    #   _decode_block_tables     : 디바이스 블록 테이블 버퍼
    #
    # 동기화: 이 클래스의 메서드는 Rank 0 단일 스레드에서 순차 호출된다.
    # Rank > 0 worker는 독립 프로세스에 자체 InferenceExecutor 인스턴스를 가진다.

    def __init__(self, config: Config, model: Any) -> None:
        """Initialize the inference executor.

        Args:
            config: Engine configuration.
            model: Loaded language model.
        """
        # [한국어]
        # __init__ - InferenceExecutor 초기 생성자
        #
        # @config: Config 인스턴스. 블록 크기, 레이어/헤드 수, dtype 등을 여기서 읽는다.
        # @model : 이미 로드된 nn.Module (ModelManager.load()가 반환한 것).
        #          파라미터는 이미 대상 디바이스에 올라가 있어야 한다.
        # @return: 없음. 초기화 후 initialize()를 별도로 호출해야 KV 캐시가 할당된다.
        #
        # __init__은 dtype 결정과 사전 할당 버퍼 생성만 수행한다.
        # KV 캐시·샘플러·그래프는 initialize()에서 처리한다.
        #
        # 호출 체인: ModelRunner.__init__() → [이 함수] → _init_attributes()
        self.config = config  # [한국어] 전역 설정 보관 — block_size, max_num_seqs 등에 자주 접근
        self.model = model    # [한국어] forward() 대상 모델 — cleanup() 전까지 유지
        self.device = get_current_device()  # [한국어] 현재 활성 디바이스 감지 (cuda:0 / npu:0 / cpu 등)
        self.sampler: Sampler | None = None  # [한국어] initialize() 전에는 None; _initialize_sampler()에서 생성
        self.kv_cache: torch.Tensor | None = None  # [한국어] initialize() 전에는 None; _allocate_kv_cache()에서 생성

        self.block_size = config.kvcache_block_size  # [한국어] 블록당 토큰 수 (기본 64, 반드시 64의 배수)

        # [한국어] HuggingFace config에서 모델 아키텍처 파라미터 추출
        hf_config = config.hf_config  # [한국어] transformers AutoConfig 객체 — 레이어/헤드 수, dtype 등 포함
        self.num_kv_heads = getattr(
            hf_config,
            "num_key_value_heads",         # [한국어] GQA 모델은 이 값이 num_attention_heads보다 작다
            getattr(hf_config, "num_attention_heads", 1),  # [한국어] GQA 미지원 모델 fallback
        )
        self.head_dim = getattr(
            hf_config,
            "head_dim",                                    # [한국어] 일부 모델은 명시적으로 head_dim을 노출
            hf_config.hidden_size // hf_config.num_attention_heads,  # [한국어] 미노출 시 hidden_size/num_heads로 계산
        )
        self.num_layers = hf_config.num_hidden_layers  # [한국어] 트랜스포머 레이어(디코더 블록) 수

        # [한국어] dtype 결정: 모델 파라미터에서 직접 읽는 것이 가장 정확하다.
        # config.dtype='auto'이면 hf_config.torch_dtype으로, 없으면 float16으로 fallback.
        try:
            first_param = next(model.parameters())  # [한국어] 첫 파라미터로 실제 모델 dtype 확인
            self.dtype = first_param.dtype          # [한국어] 성공 시 모델이 이미 올라간 dtype 그대로 사용
        except (StopIteration, AttributeError, TypeError):
            # [한국어] 파라미터가 없는 모델(래퍼 등) 또는 .parameters() 미지원 시 config에서 결정
            self.dtype = self._resolve_dtype()

        self._init_attributes()  # [한국어] dtype 결정 후 나머지 속성(그래프·사전할당 버퍼 등) 초기화

    def _list_to_device_tensor(
        self, data: list[int], dtype: torch.dtype, pin_mem: bool | None = None
    ) -> torch.Tensor:
        # [한국어]
        # _list_to_device_tensor - Python 정수 리스트를 디바이스 텐서로 변환
        #
        # @data    : 변환할 정수 리스트 (token_id, slot, position 등)
        # @dtype   : 생성할 텐서의 dtype (torch.long, torch.int32 등)
        # @pin_mem : CUDA 전송 가속을 위한 pinned memory 사용 여부.
        #            None이면 should_use_pin_memory()로 자동 판단 (CUDA면 True).
        # @return  : 대상 디바이스에 올라간 텐서. non_blocking=True로 복사해
        #            CPU 코드가 H2D 완료를 기다리지 않고 계속 실행된다.
        #
        # 사용처: Prefill 입력 준비에서 가변 길이 리스트를 텐서로 만들 때 호출.
        # Decode는 사전 할당 버퍼를 재사용하므로 이 함수를 쓰지 않는다.
        #
        # 호출 체인: _prepare_prefill_input() → [이 함수]
        if pin_mem is None:
            pin_mem = should_use_pin_memory(self.device)  # [한국어] CUDA이면 True — DMA 직접 전송 가속
        t = torch.tensor(data, dtype=dtype, pin_memory=pin_mem)  # [한국어] CPU pinned 메모리에 텐서 생성
        return move_tensor_to_device(t, self.device, non_blocking=True)
        # [한국어] non_blocking=True: H2D 복사를 GPU 스트림에 넣고 CPU는 즉시 반환 (비동기 전송)

    def _resolve_dtype(self) -> torch.dtype:
        """Resolve the correct dtype for model inference.

        Returns:
            The torch dtype to use for the model.
        """
        # [한국어]
        # _resolve_dtype - config.dtype 문자열을 torch.dtype으로 변환
        #
        # @return: 최종 결정된 torch dtype.
        #          결정 우선순위:
        #            1. dtype_map에 있는 표준 문자열 ('float16', 'bfloat16', 'auto' 등)
        #            2. torch.{dtype_str} 속성으로 직접 조회
        #            3. 최후 fallback: torch.float32 (경고 로그 출력)
        #          'auto'이면 hf_config.torch_dtype 값을 사용한다.
        #          hf_config에도 없으면 torch.float16.
        #
        # 호출 체인: __init__() → [이 함수] (모델 파라미터 없을 때 fallback)
        dtype_str = str(self.config.dtype).lower()  # [한국어] 대소문자 정규화 ('Float16' → 'float16')

        # [한국어] 사용자가 입력할 수 있는 모든 dtype 문자열 → torch.dtype 매핑 테이블
        dtype_map = {
            "float32": torch.float32,
            "fp32": torch.float32,
            "float": torch.float32,
            "float16": torch.float16,
            "fp16": torch.float16,
            "half": torch.float16,
            "bfloat16": torch.bfloat16,
            "bf16": torch.bfloat16,
            "auto": getattr(self.config.hf_config, "torch_dtype", torch.float16),
            # [한국어] 'auto': HF config에 torch_dtype이 명시되어 있으면 그것을, 없으면 float16 사용
        }

        if dtype_str in dtype_map:
            return dtype_map[dtype_str]  # [한국어] 표준 문자열이면 바로 반환

        # [한국어] 비표준 문자열(예: 'float64') — torch 속성으로 직접 시도
        try:
            return getattr(torch, dtype_str)  # [한국어] torch.float64, torch.int8 등 동적 조회
        except AttributeError:
            # [한국어] 알 수 없는 dtype이면 경고 후 float32로 안전하게 fallback
            logger.warning("Unknown dtype '%s', defaulting to float32", dtype_str)
            return torch.float32

    def _init_attributes(self) -> None:
        """Initialize remaining attributes after dtype is resolved."""
        # [한국어]
        # _init_attributes - dtype 결정 후 나머지 속성 초기화
        #
        # __init__에서 dtype이 결정된 뒤 호출된다.
        # 이 함수는 두 가지를 처리한다:
        #   (1) 그래프 관련 컨테이너 초기화 (enforce_eager, graphs, graph_vars, graph_bs)
        #   (2) Decode 단계 사전 할당 버퍼 생성:
        #       NPU/GPU에서 매 Decode 스텝마다 torch.tensor()를 호출하면
        #       메모리 할당·초기화·H2D 전송이 각각 발생해 병목이 된다.
        #       CPU 스테이징 버퍼를 한 번 할당해두고 값을 채운 뒤
        #       디바이스 버퍼로 일괄 copy_()하면 H2D 전송 횟수를 N→1로 줄인다.
        #
        # 호출 체인: __init__() → [이 함수]
        self.enforce_eager = self.config.enforce_eager
        # [한국어] True이면 CUDA Graph를 사용하지 않음 — 디버깅/개발용.
        # False이면 capture_device_graphs() 후 Decode 단계에서 Graph replay 사용.

        self.graphs: dict[int, Any] = {}
        # [한국어] {batch_size: DeviceGraph} 매핑.
        # capture_device_graphs()가 배치 크기별로 그래프를 캡처해 여기에 저장.
        # _execute_model()에서 batch_size 이상인 최소 캡처 크기의 그래프를 선택한다.

        self.graph_vars: dict[str, torch.Tensor] = {}
        # [한국어] CUDA Graph가 참조하는 입력/출력 텐서 딕셔너리.
        # 그래프 캡처 시 이 텐서들이 그래프 내부에 고정(바인딩)된다.
        # replay() 전에 텐서 데이터를 in-place 업데이트해야 한다.
        # 키: "input_ids", "positions", "slot_mapping", "context_lens",
        #     "block_tables", "outputs"

        self.graph_bs: list[int] = []
        # [한국어] 캡처된 배치 크기를 오름차순으로 저장.
        # 예: [1, 2, 4, 8, 12, 16, 32, 48, 64, ...]
        # _execute_model()이 실제 batch_size 이상인 최솟값을 선택(패딩 실행).

        self.graph_pool: Any | None = None
        # [한국어] 그래프 메모리 풀 (향후 확장용, 현재 미사용).

        # [한국어] 성능 지표 카운터 — get_metrics() 등에서 활용 가능
        self.total_tokens_generated = 0   # [한국어] 전체 생성 토큰 수 (Prefill + Decode)
        self.total_prefill_tokens = 0     # [한국어] Prefill 단계에서 처리한 토큰 수
        self.total_decode_tokens = 0      # [한국어] Decode 단계에서 처리한 토큰 수 (= 스텝 수)
        self.inference_count = 0          # [한국어] execute_batch() 호출 횟수

        # [한국어] Decode 단계 사전 할당 버퍼
        # 배경: 매 Decode 스텝마다 torch.tensor(list) 호출 → 메모리 할당 + H2D 전송.
        # max_num_seqs 크기로 한 번 할당해두고 스텝마다 슬라이스만 재사용한다.
        # CPU 스테이징 버퍼에 값을 채운 뒤 copy_(non_blocking=True)로 일괄 전송.
        max_seqs = self.config.max_num_seqs  # [한국어] 배치 최대 시퀀스 수 — 버퍼 상한

        # [한국어] CPU 스테이징 버퍼: Python for 루프로 값을 채울 CPU 텐서 (H2D 오버헤드 없음)
        self._decode_input_ids_cpu = torch.zeros(max_seqs, dtype=torch.long)
        # [한국어] Decode 단계 입력 토큰 ID (시퀀스별 마지막 토큰 1개씩)

        self._decode_positions_cpu = torch.zeros(max_seqs, dtype=torch.long)
        # [한국어] 각 토큰의 위치 인덱스 (= len(seq) - 1)

        self._decode_slot_mapping_cpu = torch.zeros(max_seqs, dtype=torch.int32)
        # [한국어] 각 토큰을 기록할 KV 캐시 슬롯 번호.
        # slot = block_table[-1] * block_size + (last_block_token_count - 1)

        self._decode_context_lens_cpu = torch.zeros(max_seqs, dtype=torch.int32)
        # [한국어] 각 시퀀스의 현재 총 토큰 수 (KV 캐시에서 참조할 길이)

        # [한국어] 디바이스 측 버퍼: copy_()의 대상 — 실제 모델 forward에 전달되는 텐서
        self._decode_input_ids = torch.zeros(
            max_seqs, dtype=torch.long, device=self.device
        )
        self._decode_positions = torch.zeros(
            max_seqs, dtype=torch.long, device=self.device
        )
        self._decode_slot_mapping = torch.zeros(
            max_seqs, dtype=torch.int32, device=self.device
        )
        self._decode_context_lens = torch.zeros(
            max_seqs, dtype=torch.int32, device=self.device
        )

        # [한국어] 블록 테이블 사전 할당 버퍼
        # max_blocks: 한 시퀀스가 최대로 점유할 수 있는 블록 수 = ceil(max_model_len / block_size)
        max_blocks = (
            self.config.max_model_len + self.config.kvcache_block_size - 1
        ) // self.config.kvcache_block_size
        # [한국어] -1로 초기화: 미사용 슬롯을 sentinel 값 -1로 구분 (유효 블록 ID는 0 이상)
        self._decode_block_tables_cpu = torch.full(
            (max_seqs, max_blocks), -1, dtype=torch.int32
        )
        # [한국어] CPU 블록 테이블 스테이징 버퍼: (max_seqs, max_blocks), int32, -1로 초기화

        self._decode_block_tables = torch.full(
            (max_seqs, max_blocks), -1, dtype=torch.int32, device=self.device
        )
        # [한국어] 디바이스 블록 테이블 버퍼: copy_()로 CPU 버퍼에서 복사 받음

        self._max_blocks_per_seq = max_blocks
        # [한국어] 버퍼 범위 검사에 사용 — 이 값을 초과하면 동적 할당 fallback

        logger.debug("InferenceExecutor initialized on device %s", self.device)

    def initialize(self, max_num_batched_tokens: int, max_num_seqs: int) -> None:
        """Initialize the executor with cache and sampler.

        Args:
            max_num_batched_tokens: Maximum tokens in a batch.
            max_num_seqs: Maximum sequences in a batch.
        """
        # [한국어]
        # initialize - KV 캐시·샘플러·최적화·warmup 순차 실행
        #
        # @max_num_batched_tokens: 배치 내 최대 토큰 수.
        #                          warmup 더미 시퀀스 수 계산에 사용된다.
        # @max_num_seqs          : 배치 내 최대 시퀀스 수.
        # @return                : 없음.
        #
        # __init__ 직후, capture_device_graphs() 직전에 ModelRunner가 호출한다.
        # 이 함수가 완료된 뒤에야 execute_batch()를 안전하게 호출할 수 있다.
        #
        # 실행 순서:
        #   1. _allocate_kv_cache(): 디바이스에 KV 캐시 텐서 할당 + 레이어 배분
        #   2. _initialize_sampler(): Sampler 인스턴스 생성 후 디바이스로 이동
        #   3. _optimize_model(): eval 모드·gradient 비활성화·NPU 최적화
        #   4. _warmup_model(): 더미 Prefill+Decode 실행으로 CUDA 커널 예열
        #
        # 호출 체인: ModelRunner.initialize() → [이 함수]
        self._allocate_kv_cache()                              # [한국어] 1단계: KV 캐시 텐서 할당
        self._initialize_sampler()                             # [한국어] 2단계: 샘플러 초기화
        self._optimize_model()                                 # [한국어] 3단계: 추론 최적화 적용
        self._warmup_model(max_num_batched_tokens, max_num_seqs)  # [한국어] 4단계: 커널 예열

        logger.info("Inference executor initialized successfully")

    def _allocate_kv_cache(self) -> None:
        """Allocate KV cache memory based on configuration."""
        # [한국어]
        # _allocate_kv_cache - KV 캐시 텐서 할당 및 어텐션 레이어에 슬라이스 배분
        #
        # @return: 없음. self.kv_cache에 할당된 텐서를 저장하고,
        #          각 Attention 레이어의 k_cache/v_cache 속성에 슬라이스를 주입한다.
        #
        # KV 캐시 텐서 구조:
        #   shape = (2, num_layers, num_blocks, block_size, num_kv_heads, head_dim)
        #   - 0번: K 캐시, 1번: V 캐시
        #   - num_blocks: 설정값 또는 _calculate_num_kv_blocks()로 자동 계산
        #   - 나머지 차원은 __init__에서 읽어온 모델 아키텍처 파라미터
        #
        # 예외 처리:
        #   - OOM: device_memory_utilization 낮추기 또는 max_num_seqs 감소 안내
        #   - 기타 예외: RuntimeError로 래핑 후 전파
        #
        # 호출 체인: initialize() → [이 함수] → _calculate_num_kv_blocks()
        #                                       → _assign_kv_cache_to_layers()
        try:
            num_blocks = self.config.num_kvcache_blocks  # [한국어] 설정에 명시된 블록 수; 0 이하면 자동 계산

            # [한국어] 블록 수가 설정되지 않았으면 가용 메모리에서 자동 계산
            if num_blocks <= 0:
                num_blocks = self._calculate_num_kv_blocks()  # [한국어] 메모리 기반 블록 수 산출
                self.config.num_kvcache_blocks = num_blocks    # [한국어] 계산 결과를 config에 반영 (로그/재사용 목적)

            # [한국어] KV 캐시 텐서 형상 결정
            # (2, num_layers, num_blocks, block_size, num_kv_heads, head_dim)
            # - 2: K/V 두 캐시를 하나의 연속 텐서에 묶어 메모리 지역성 향상
            # - 레이어별로 슬라이스를 분리해 어텐션 레이어에 배분
            kv_cache_shape = (
                2,                  # [한국어] K(인덱스 0)와 V(인덱스 1) 캐시
                self.num_layers,    # [한국어] 트랜스포머 레이어 수
                num_blocks,         # [한국어] 전체 블록 풀 크기
                self.block_size,    # [한국어] 블록당 토큰 수 (기본 64)
                self.num_kv_heads,  # [한국어] KV 헤드 수 (GQA 모델에서 Q 헤드 수보다 작을 수 있음)
                self.head_dim,      # [한국어] 각 헤드 차원
            )

            # [한국어] 단일 연속 텐서로 할당: 비어 있는 상태로 시작 (내용은 어텐션 forward가 채움)
            self.kv_cache = torch.empty(
                kv_cache_shape, device=self.device, dtype=self.dtype
            )

            # [한국어] 각 Attention 레이어의 k_cache/v_cache 속성에 레이어별 슬라이스 주입
            self._assign_kv_cache_to_layers()

            # [한국어] 로그용: 할당된 KV 캐시 크기 계산 (GB 단위)
            cache_size_gb = (
                self.kv_cache.numel() * self.kv_cache.element_size() / (1024**3)
            )
            logger.info(
                "Allocated KV cache: %.2f GB (%d blocks x %d tokens)",
                cache_size_gb,
                num_blocks,
                self.block_size,
            )

        except torch.cuda.OutOfMemoryError as e:
            # [한국어] OOM 발생 시: 사용자가 취할 수 있는 조치를 메시지에 포함해 전파
            raise RuntimeError(
                f"OOM during KV cache allocation. "
                f"Try reducing device_memory_utilization (current: {self.config.device_memory_utilization}) "
                f"or max_num_seqs. Error: {e}"
            ) from e
        except Exception as e:
            raise RuntimeError(f"Failed to allocate KV cache: {e}") from e

    def _calculate_num_kv_blocks(self) -> int:
        """Calculate number of KV cache blocks based on available memory.

        Returns:
            Number of KV cache blocks to allocate.
        """
        # [한국어]
        # _calculate_num_kv_blocks - 가용 디바이스 메모리에서 KV 블록 수 자동 계산
        #
        # @return: 할당할 KV 캐시 블록 수 (양의 정수).
        #          계산 공식:
        #            available_memory = total * utilization - used - peak_overhead
        #            num_blocks = available_memory // bytes_per_block
        #          이 값이 max_seqs * max_blocks_per_seq를 초과하면 상한을 적용한다.
        #
        # 디바이스별 가용 메모리 계산 방식:
        #   - CUDA/NPU: total * utilization - (현재 사용량 + 피크 오버헤드)
        #     → 모델 가중치·activations 등 기존 사용분을 제외하고 KV에 할당 가능한 양 추정
        #   - CPU/MPS (unified memory): free * utilization (시스템 RAM 공유)
        #
        # 블록당 바이트:
        #   bytes = 2 (K+V) * num_layers * block_size * num_kv_heads * head_dim * dtype.itemsize
        #
        # 호출 체인: _allocate_kv_cache() → [이 함수]
        config = self.config

        # [한국어] 디바이스 메모리 정보 조회 (실패 시 보수적 기본값으로 대체)
        try:
            free, total = mem_get_info(self.device)  # [한국어] (가용 바이트, 전체 바이트)
        except Exception as e:
            logger.warning("Failed to get memory info: %s, using defaults", e)
            free, total = 4 * 1024**3, 8 * 1024**3  # [한국어] 조회 실패 시: 4GB free / 8GB total 가정

        used = total - free  # [한국어] 현재 사용 중인 메모리 (바이트)
        stats = memory_stats(self.device)  # [한국어] 피크/현재 할당 통계 딕셔너리
        peak = stats.get("allocated_bytes.all.peak", 0)
        # [한국어] 모델 로드 후 피크 메모리 — forward 중 activations이 이 수준까지 쓸 수 있음
        current = stats.get("allocated_bytes.all.current", 0)
        # [한국어] 현재 할당량 — peak와의 차이가 추가 여유 공간

        # [한국어] 블록 1개 당 필요한 바이트 계산
        # 2(K+V) * 레이어 수 * 블록크기(토큰) * KV헤드 수 * 헤드차원 * dtype 바이트
        block_bytes = (
            2
            * self.num_layers
            * self.block_size
            * self.num_kv_heads
            * self.head_dim
            * self.dtype.itemsize
        )

        # [한국어] 디바이스 종류에 따라 가용 메모리 계산 방식 분기
        if self.device.type in ("cpu", "mps"):
            # [한국어] CPU/MPS: unified memory 구조 → 시스템 free RAM의 일정 비율만 사용
            available_memory = int(free * config.device_memory_utilization)
        else:
            # [한국어] CUDA/NPU: GPU 전체 메모리 중 utilization 비율 - 현재 사용량 - 피크 오버헤드
            # + current: peak가 이미 current를 포함하므로 중복 차감 보정
            available_memory = int(
                total * config.device_memory_utilization - used - peak + current
            )

        if available_memory <= 0:
            # [한국어] 음수이면 모델 가중치만으로도 설정 utilization을 초과 → 에러
            raise RuntimeError(
                f"Insufficient memory for KV cache allocation. "
                f"Device: {self.device.type}, Available: {available_memory} bytes, "
                f"Block size: {block_bytes} bytes"
            )

        # [한국어] 시퀀스당 최대 블록 수 = ceil(max_model_len / block_size)
        max_blocks_per_seq = (
            config.max_model_len + self.block_size - 1
        ) // self.block_size
        # [한국어] 전체 최대 블록 수 = max_seqs * max_blocks_per_seq
        max_total_blocks = int(config.max_num_seqs * max_blocks_per_seq)

        # [한국어] 가용 메모리 / 블록당 바이트 = 할당 가능 블록 수
        num_blocks = int(available_memory // block_bytes)

        # [한국어] 필요 이상 할당하지 않도록 상한 적용 (메모리 낭비 방지)
        if num_blocks > max_total_blocks:
            num_blocks = max_total_blocks

        if num_blocks <= 0:
            raise ValueError(
                f"Calculated KV cache blocks ({num_blocks}) must be > 0. "
                f"Available memory: {available_memory} bytes, "
                f"Block size: {block_bytes} bytes"
            )

        logger.debug(
            "Calculated KV cache blocks: %d (%.2f GB available, %d bytes/block)",
            num_blocks,
            available_memory / 1024**3,
            block_bytes,
        )

        return num_blocks

    def _assign_kv_cache_to_layers(self) -> None:
        """Assign KV cache slices to model attention layers."""
        # [한국어]
        # _assign_kv_cache_to_layers - KV 캐시 슬라이스를 어텐션 레이어에 주입
        #
        # self.kv_cache[0, layer_id] → module.k_cache (shape: num_blocks, block_size, num_kv_heads, head_dim)
        # self.kv_cache[1, layer_id] → module.v_cache (shape: 동일)
        #
        # 모델의 모든 서브모듈을 순회하며 k_cache와 v_cache 속성을 가진
        # 모듈(Attention 레이어)을 찾아 해당 레이어의 슬라이스를 주입한다.
        # 슬라이스는 기존 텐서의 뷰(view)이므로 복사 없이 메모리를 공유한다.
        # 즉, 어텐션 레이어가 k_cache에 쓰면 self.kv_cache 원본도 업데이트된다.
        #
        # 호출 체인: _allocate_kv_cache() → [이 함수]
        if self.kv_cache is None:
            return  # [한국어] KV 캐시 미할당 상태이면 주입 불가 (정상 경로에서는 발생하지 않음)

        layer_id = 0  # [한국어] 레이어 인덱스 카운터 (k/v_cache가 있는 모듈만 증가)
        for module in self.model.modules():
            # [한국어] 모든 서브모듈 순회 — Attention 레이어를 k_cache/v_cache 속성으로 식별
            if hasattr(module, "k_cache") and hasattr(module, "v_cache"):
                module.k_cache = self.kv_cache[0, layer_id]
                # [한국어] K 캐시 슬라이스: kv_cache[0, layer_id]
                # shape = (num_blocks, block_size, num_kv_heads, head_dim)
                module.v_cache = self.kv_cache[1, layer_id]
                # [한국어] V 캐시 슬라이스: kv_cache[1, layer_id] — 동일 형상
                layer_id += 1  # [한국어] 다음 Attention 레이어로 이동

        if layer_id == 0:
            # [한국어] 한 레이어도 주입되지 않았으면 모델 구조가 예상과 다른 것 → 경고
            logger.warning(
                "No attention layers found with k_cache/v_cache attributes. "
                "KV cache may not be properly used."
            )
        else:
            logger.debug("Assigned KV cache to %d attention layers", layer_id)

    def _initialize_sampler(self) -> None:
        """Initialize the token sampler."""
        # [한국어]
        # _initialize_sampler - 토큰 샘플러 초기화 및 디바이스 이동
        #
        # Sampler는 logits 텐서에서 다음 토큰 ID를 뽑는 nn.Module이다.
        # 모델과 같은 디바이스에 올려야 텐서 전송 없이 동작한다.
        # initialize()가 _allocate_kv_cache() 다음에 이 함수를 호출하므로
        # 샘플러가 생성될 시점에는 이미 KV 캐시가 할당된 상태다.
        #
        # 호출 체인: initialize() → [이 함수]
        self.sampler = Sampler()                    # [한국어] 샘플러 인스턴스 생성 (파라미터 없음)
        self.sampler = self.sampler.to(self.device) # [한국어] 모델과 동일 디바이스로 이동
        logger.debug("Token sampler initialized")

    def _optimize_model(self) -> None:
        """Apply model optimizations for inference."""
        # [한국어]
        # _optimize_model - 추론 최적화 적용 (eval 모드, gradient 비활성화, NPU 최적화)
        #
        # 추론 전용 최적화를 적용해 메모리와 연산을 줄인다:
        #   1. eval 모드: Dropout, BatchNorm이 추론 동작으로 전환
        #   2. requires_grad=False: gradient 계산 그래프 생성 억제 → 메모리 절감
        #   3. gradient_checkpointing 비활성화: 추론에선 불필요 (체크포인팅은 학습용)
        #   4. NPU 전용: jit_compile=False — NPU에서 JIT 컴파일 오버헤드 제거
        #
        # 호출 체인: initialize() → [이 함수]
        self.model.eval()  # [한국어] 추론 모드 설정 — Dropout 비활성화, BatchNorm 고정

        # [한국어] 모든 파라미터의 gradient 추적 해제 — 역전파 그래프 생성 억제 (메모리 절감)
        for param in self.model.parameters():
            param.requires_grad = False  # [한국어] 추론에서는 backward 불필요

        # [한국어] gradient checkpointing 비활성화 (학습용 기능, 추론에서는 오버헤드만 발생)
        if hasattr(self.model, "gradient_checkpointing_disable"):
            self.model.gradient_checkpointing_disable()

        # [한국어] NPU(화웨이 Ascend) 전용 최적화
        if self.device.type == "npu":
            try:
                import torch_npu  # [한국어] NPU 환경에서만 존재하는 선택적 패키지

                # [한국어] JIT 컴파일 비활성화: 첫 추론에서 그래프 컴파일 대기 시간 제거
                if hasattr(torch_npu, "npu_set_compile_mode"):
                    torch_npu.npu_set_compile_mode(jit_compile=False)
            except (ImportError, AttributeError):
                pass  # [한국어] torch_npu 미설치 또는 API 미지원 시 무시

        logger.debug("Model optimizations applied")

    def _warmup_model(self, max_num_batched_tokens: int, max_num_seqs: int) -> None:
        """Warmup model by running inference on dummy data.

        Args:
            max_num_batched_tokens: Maximum tokens in a batch.
            max_num_seqs: Maximum sequences in a batch.
        """
        # [한국어]
        # _warmup_model - 더미 데이터로 모델 커널 예열 (warmup)
        #
        # @max_num_batched_tokens: 배치 최대 토큰 수 — 더미 시퀀스 수 계산 기준
        # @max_num_seqs          : 배치 최대 시퀀스 수 — 더미 시퀀스 수 상한
        # @return                : 없음.
        #
        # GPU 커널은 처음 실행 시 JIT 컴파일·CUDA 컨텍스트 초기화 등에 시간이 걸린다.
        # 실제 요청 처리 전 더미 데이터로 한 번 실행해 이 비용을 사전에 치른다.
        # Prefill과 Decode 두 경로를 모두 예열해야 양쪽 커널이 모두 초기화된다.
        #
        # 더미 시퀀스 수:
        #   min(max_batched_tokens // (max_model_len // 2), max_num_seqs, 2)
        #   → 너무 많은 더미 시퀀스로 메모리를 낭비하지 않도록 최대 2개로 제한
        #
        # 호출 체인: initialize() → [이 함수] → execute_batch()
        empty_cache()                          # [한국어] 이전 할당 캐시 해제 후 메모리 기준점 확보
        reset_peak_memory_stats(self.device)   # [한국어] 피크 통계 초기화 — warmup 전후 메모리 비교 기준

        # [한국어] warmup용 더미 시퀀스 수 결정 (최소한의 자원 사용)
        max_model_len = self.config.max_model_len
        num_seqs = min(
            max_num_batched_tokens // max(max_model_len // 2, 1),  # [한국어] 배치 토큰 예산 내에서 최대 가능 수
            max_num_seqs,  # [한국어] 전체 시퀀스 상한
            2,             # [한국어] warmup은 2개면 충분 — 이상 많으면 KV 캐시 낭비
        )

        # [한국어] 더미 시퀀스 생성: 길이 16(또는 max_model_len 이하)짜리 zero 토큰 시퀀스
        dummy_sequences = [
            Sequence(
                [0] * min(16, max_model_len),          # [한국어] token_id=0으로 채운 짧은 더미 시퀀스
                block_size=self.config.kvcache_block_size,
            )
            for _ in range(num_seqs)
        ]

        # [한국어] Prefill 예열: 더미 시퀀스 전체를 한 번에 처리
        with torch.inference_mode():  # [한국어] gradient 계산 완전 비활성화 (no_grad보다 빠름)
            self.execute_batch(dummy_sequences, prefill=True)

        # [한국어] Decode 예열: 각 시퀀스에 토큰 1개 추가 후 Decode 경로 실행
        for seq in dummy_sequences:
            seq.append_token(0)  # [한국어] 더미 토큰 추가 → Decode 단계 진입 조건 만족

        with torch.inference_mode():
            self.execute_batch(dummy_sequences, prefill=False)

        empty_cache()  # [한국어] warmup에서 사용한 메모리 해제
        logger.debug("Model warmup completed with %d sequences", num_seqs)

    def execute_batch(
        self, sequences: list[Sequence], prefill: bool = True
    ) -> tuple[torch.Tensor, list[int]]:
        """Execute inference for a batch of sequences.

        Optimized for NPU with reduced overhead in the hot path.
        """
        # [한국어]
        # execute_batch - 배치 추론 진입점 (Prefill 또는 Decode)
        #
        # @sequences: 이번 스텝에서 처리할 시퀀스 목록.
        #             Prefill: waiting → running으로 전환된 시퀀스들
        #             Decode : running 상태의 시퀀스들 (마지막 토큰 1개씩 처리)
        # @prefill  : True이면 Prefill 경로, False이면 Decode 경로.
        # @return   : (logits 텐서, 다음 토큰 ID 리스트)
        #             logits shape: (batch_size, vocab_size)
        #             token ID 리스트 길이: len(sequences)
        #
        # 핫 패스 최적화 (NPU/GPU 공통):
        #   - 입력 준비는 사전 할당 버퍼 재사용 (Decode)
        #   - CUDA Graph replay (Decode + enforce_eager=False)
        #   - finally에서 reset_context() 보장 (예외 시에도 컨텍스트 누수 방지)
        #
        # 호출 체인: ModelRunner.run() → [이 함수]
        #            _warmup_model()   → [이 함수] (더미 데이터)
        if not sequences:
            return torch.empty(0, device=self.device), []  # [한국어] 빈 배치 빠른 반환

        try:
            # [한국어] 1단계: 입력 텐서 준비 (Prefill/Decode 분기)
            input_ids, positions = self._prepare_batch_input(sequences, prefill)

            # [한국어] 2단계: 모델 forward (CUDA Graph 또는 eager)
            logits = self._execute_model(input_ids, positions, prefill)

            # [한국어] 3단계: Prefill 시 마지막 토큰의 logits만 추출
            # Prefill에서 model.forward()는 모든 토큰의 hidden state를 반환하므로
            # 배치 내 각 시퀀스의 마지막 토큰 위치를 cumsum으로 계산해 인덱싱
            if prefill and logits.size(0) > len(sequences):
                seq_lengths = [len(seq) for seq in sequences]  # [한국어] 각 시퀀스 총 토큰 수
                last_indices = (
                    torch.cumsum(torch.tensor(seq_lengths, device=logits.device), dim=0)
                    - 1  # [한국어] cumsum의 마지막 값 - 1 = 각 시퀀스 마지막 토큰의 절대 위치
                )
                logits = logits[last_indices]  # [한국어] (num_seqs, vocab_size) 로 축소

            # [한국어] 4단계: logits에서 다음 토큰 샘플링
            next_tokens = self._sample_tokens(logits, sequences)

            # [한국어] 5단계: 성능 지표 업데이트
            self._update_metrics(sequences, prefill)
            self.inference_count += 1  # [한국어] 총 execute_batch 호출 횟수 증가
            return logits, next_tokens

        except Exception as e:
            logger.error("Batch execution failed: %s", e)
            raise
        finally:
            reset_context()
            # [한국어] 정상/예외 모두 컨텍스트 초기화: slot_mapping 등 텐서 참조를 해제해
            # 다음 스텝에서 이전 컨텍스트가 남아 있지 않도록 보장

    def _prepare_batch_input(
        self, sequences: list[Sequence], prefill: bool
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Prepare input tensors for the batch.

        Args:
            sequences: List of sequences.
            prefill: Whether this is prefill or decode.

        Returns:
            Tuple of (input_ids, positions) tensors.
        """
        # [한국어]
        # _prepare_batch_input - Prefill/Decode 분기 라우터
        #
        # 이 함수 자체는 단순 분기만 담당한다.
        # 실제 준비 로직은 _prepare_prefill_input / _prepare_decode_input에 있다.
        #
        # @return: (input_ids, positions) 디바이스 텐서 튜플
        #          Prefill: shape = (총 미캐시 토큰 수,)
        #          Decode : shape = (batch_size,)  — 시퀀스당 1토큰
        if prefill:
            return self._prepare_prefill_input(sequences)  # [한국어] Prefill 경로
        else:
            return self._prepare_decode_input(sequences)   # [한국어] Decode 경로

    def _prepare_prefill_input(
        self, sequences: list[Sequence]
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Prepare input tensors for prefill phase.

        Args:
            sequences: List of sequences in prefill phase.

        Returns:
            Tuple of (input_ids, positions) tensors.
        """
        # [한국어]
        # _prepare_prefill_input - Prefill 단계 입력 텐서 구성
        #
        # Prefill은 프롬프트 토큰을 한 번에 처리하는 단계다.
        # 프리픽스 캐시가 활성화된 경우, 이미 캐시된 토큰(num_cached_tokens)은
        # 재계산하지 않고 건너뛰며 — 그 KV는 블록 테이블에서 재사용된다.
        #
        # 구성하는 보조 텐서:
        #   input_ids    : 미캐시 토큰 ID 플랫 리스트 (shape: [총 미캐시 토큰 수])
        #   positions    : 각 토큰의 시퀀스 내 절대 위치 (num_cached ~ seqlen-1)
        #   cum_seqlens_q: 쿼리 시퀀스 길이 누적합 (FlashAttention varlen용)
        #   cum_seqlens_k: 키 시퀀스 길이 누적합 (KV 캐시 전체 포함)
        #   slot_mapping : 각 미캐시 토큰이 기록될 KV 캐시 슬롯 번호
        #                  slot = block_id * block_size + offset_within_block
        #   block_tables : 각 시퀀스의 블록 ID 목록 (프리픽스 캐시 재사용용)
        #
        # 이 텐서들을 set_context(is_prefill=True, ...)로 어텐션 레이어에 전달한다.
        # 어텐션 레이어는 get_context()로 읽어 FlashAttention varlen 커널에 전달한다.
        #
        # 호출 체인: _prepare_batch_input() → [이 함수] → set_context()
        input_ids: list[int] = []         # [한국어] 배치 내 모든 미캐시 토큰 ID (플랫)
        positions: list[int] = []         # [한국어] 각 토큰의 절대 위치 인덱스
        cum_seqlens_q: list[int] = [0]   # [한국어] 쿼리 누적 길이: FlashAttention varlen 입력 (int32)
        cum_seqlens_k: list[int] = [0]   # [한국어] 키 누적 길이: 캐시 포함 전체 길이
        max_seqlen_q: int = 0            # [한국어] 쿼리 최대 길이 (FlashAttention 최적화용)
        max_seqlen_k: int = 0            # [한국어] 키 최대 길이
        slot_mapping: list[int] = []     # [한국어] 각 미캐시 토큰의 KV 캐시 저장 위치

        for seq in sequences:
            seqlen = len(seq)            # [한국어] 이 시퀀스의 총 토큰 수
            num_cached = seq.num_cached_tokens  # [한국어] 프리픽스 캐시 히트로 건너뛸 토큰 수

            # [한국어] 미캐시 토큰만 forward에 입력 (캐시된 토큰은 KV 재사용)
            input_ids.extend(seq.token_ids[num_cached:])   # [한국어] [num_cached, seqlen) 토큰 ID
            positions.extend(range(num_cached, seqlen))    # [한국어] 절대 위치 번호

            seqlen_q = seqlen - num_cached  # [한국어] 실제 forward할 쿼리 토큰 수
            seqlen_k = seqlen              # [한국어] 어텐션이 볼 수 있는 키 토큰 수 (캐시 포함)
            cum_seqlens_q.append(cum_seqlens_q[-1] + seqlen_q)  # [한국어] 누적 쿼리 길이 갱신
            cum_seqlens_k.append(cum_seqlens_k[-1] + seqlen_k)  # [한국어] 누적 키 길이 갱신
            max_seqlen_q = max(seqlen_q, max_seqlen_q)          # [한국어] 배치 내 최대 쿼리 길이 갱신
            max_seqlen_k = max(seqlen_k, max_seqlen_k)          # [한국어] 배치 내 최대 키 길이 갱신

            # [한국어] 슬롯 매핑: 미캐시 토큰 각각이 KV 캐시의 어느 슬롯에 저장될지 결정
            # 캐시된 블록(0 ~ num_cached_blocks-1)은 이미 채워져 있으므로 건너뜀
            if seq.block_table:
                for i in range(seq.num_cached_blocks, seq.num_blocks):
                    # [한국어] 이 블록의 첫 슬롯 절대 번호 = block_id * block_size
                    start = seq.block_table[i] * self.block_size
                    if i != seq.num_blocks - 1:
                        # [한국어] 중간 블록: 블록 전체(block_size개 슬롯) 사용
                        end = start + self.block_size
                    else:
                        # [한국어] 마지막 블록: 실제 토큰 수만큼만 (부분 블록)
                        end = start + seq.last_block_num_tokens
                    slot_mapping.extend(range(start, end))
                    # [한국어] 슬롯 번호를 순서대로 추가 → input_ids와 1:1 대응

        # [한국어] Python 리스트 → 디바이스 텐서 변환 (pinned memory 경유 H2D)
        pin_mem = should_use_pin_memory(self.device)  # [한국어] CUDA이면 True (DMA 가속)

        input_ids_tensor = self._list_to_device_tensor(input_ids, torch.long, pin_mem)
        positions_tensor = self._list_to_device_tensor(positions, torch.long, pin_mem)

        # [한국어] FlashAttention varlen 커널용 누적 시퀀스 길이 텐서 (int32, 연속 메모리 필요)
        cum_seqlens_q_tensor = self._list_to_device_tensor(
            cum_seqlens_q, torch.int32, pin_mem
        )
        cum_seqlens_k_tensor = self._list_to_device_tensor(
            cum_seqlens_k, torch.int32, pin_mem
        )

        # [한국어] 슬롯 매핑 텐서: 비어 있으면 None (블록 테이블 없는 경우)
        slot_mapping_tensor = None
        if slot_mapping:
            slot_mapping_tensor = self._list_to_device_tensor(
                slot_mapping, torch.int32, pin_mem
            )

        # [한국어] 블록 테이블: 프리픽스 캐시가 있는 시퀀스만 필요
        block_tables = None
        if any(seq.block_table for seq in sequences):
            block_tables = self._prepare_block_tables(sequences)
            # [한국어] Prefill에서 블록 테이블은 이미 캐시된 블록의 K/V를 어텐션이 참조할 때 사용

        # [한국어] 어텐션 레이어에 컨텍스트 전파 (contextvars — 스레드-로컬)
        set_context(
            is_prefill=True,                    # [한국어] Prefill 경로 플래그
            max_seqlen_q=max_seqlen_q,          # [한국어] FlashAttention 최적화용 최대 쿼리 길이
            max_seqlen_k=max_seqlen_k,          # [한국어] FlashAttention 최적화용 최대 키 길이
            cum_seqlens_q=cum_seqlens_q_tensor, # [한국어] 쿼리 누적 길이 (shape: [num_seqs+1])
            cum_seqlens_k=cum_seqlens_k_tensor, # [한국어] 키 누적 길이 (shape: [num_seqs+1])
            slot_mapping=slot_mapping_tensor,   # [한국어] 토큰→슬롯 매핑 (shape: [총 미캐시 토큰 수])
            context_lens=None,                  # [한국어] Prefill에서는 미사용 (Decode 전용)
            block_tables=block_tables,          # [한국어] 프리픽스 캐시 블록 참조용 (없으면 None)
        )

        return input_ids_tensor, positions_tensor

    def _prepare_decode_input(
        self, sequences: list[Sequence]
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Prepare input tensors for decode phase.

        Uses pre-allocated CPU staging buffers filled each step, then copied
        to device-side buffers in one shot to avoid per-element H2D transfers.
        """
        # [한국어]
        # _prepare_decode_input - Decode 단계 입력 텐서 구성 (사전 할당 버퍼 재사용)
        #
        # Decode는 매 스텝 시퀀스당 토큰 1개를 처리한다.
        # 이 함수의 핵심 최적화: 사전 할당 CPU 스테이징 버퍼를 재사용해
        # 매 스텝 torch.tensor() 호출을 피하고, copy_() 한 번으로 H2D 전송을 완료한다.
        #
        # 구성하는 보조 텐서:
        #   input_ids   : 각 시퀀스의 마지막 토큰 ID (shape: [batch_size])
        #   positions   : 각 토큰의 위치 = len(seq) - 1 (shape: [batch_size])
        #   slot_mapping: 이번 Decode 토큰이 저장될 KV 슬롯
        #                 slot = block_table[-1] * block_size + (마지막 블록 토큰 수 - 1)
        #   context_lens: 각 시퀀스의 현재 총 토큰 수 (어텐션이 볼 KV 범위 결정)
        #   block_tables: 각 시퀀스의 전체 블록 ID 목록 (Decode 어텐션용)
        #
        # 호출 체인: _prepare_batch_input() → [이 함수] → set_context()
        batch_size = len(sequences)  # [한국어] 이번 Decode 스텝의 시퀀스 수

        # [한국어] CPU 스테이징 버퍼에 값을 채운다 (H2D 전송 없음)
        has_empty_block_table = False  # [한국어] warmup 등 블록 테이블 없는 시퀀스 감지 플래그
        for i, seq in enumerate(sequences):
            self._decode_input_ids_cpu[i] = seq.last_token
            # [한국어] 이번 스텝 입력 토큰: 이전 스텝에서 샘플링된 마지막 토큰

            self._decode_positions_cpu[i] = len(seq) - 1
            # [한국어] 위치 인덱스: 0-base이므로 현재 길이 - 1

            self._decode_context_lens_cpu[i] = len(seq)
            # [한국어] Decode 어텐션이 참조할 KV 캐시 길이 = 현재 시퀀스 전체 길이

            if seq.block_table:
                self._decode_slot_mapping_cpu[i] = (
                    seq.block_table[-1] * self.block_size  # [한국어] 마지막 블록의 첫 슬롯 절대 번호
                    + seq.last_block_num_tokens            # [한국어] 마지막 블록 내 토큰 수
                    - 1                                    # [한국어] 0-base: 현재 토큰이 쓸 슬롯
                )
                # [한국어] slot = block_id * block_size + offset
                # 이 슬롯에 이번 Decode 토큰의 K/V가 저장된다
            else:
                self._decode_slot_mapping_cpu[i] = 0      # [한국어] warmup용 sentinel (실제 추론에선 발생 안 함)
                has_empty_block_table = True

        if has_empty_block_table:
            logger.debug(
                "Some sequences have empty block tables during decode. "
                "This is expected during warmup but may indicate an issue "
                "during actual inference."
            )

        # [한국어] CPU 스테이징 버퍼 → 디바이스 버퍼 일괄 copy_ (H2D 전송 1회)
        # non_blocking=True: CUDA 스트림에 비동기 복사 요청 후 CPU 즉시 반환
        self._decode_input_ids[:batch_size].copy_(
            self._decode_input_ids_cpu[:batch_size], non_blocking=True
        )
        self._decode_positions[:batch_size].copy_(
            self._decode_positions_cpu[:batch_size], non_blocking=True
        )
        self._decode_slot_mapping[:batch_size].copy_(
            self._decode_slot_mapping_cpu[:batch_size], non_blocking=True
        )
        self._decode_context_lens[:batch_size].copy_(
            self._decode_context_lens_cpu[:batch_size], non_blocking=True
        )

        # [한국어] 이번 배치 크기에 맞는 슬라이스를 반환 (나머지 패딩은 무시)
        input_ids_buf = self._decode_input_ids[:batch_size]
        positions_buf = self._decode_positions[:batch_size]
        slot_mapping_buf = self._decode_slot_mapping[:batch_size]
        context_lens_buf = self._decode_context_lens[:batch_size]

        block_tables = self._prepare_block_tables_decode(sequences)
        # [한국어] Decode 블록 테이블: 시퀀스당 전체 블록 ID 목록 (shape: [batch_size, max_blocks])

        # [한국어] 어텐션 레이어에 Decode 컨텍스트 전파
        set_context(
            is_prefill=False,                  # [한국어] Decode 경로 플래그
            max_seqlen_q=0,                    # [한국어] Decode에서는 미사용 (항상 1토큰)
            max_seqlen_k=0,                    # [한국어] Decode에서는 미사용
            cum_seqlens_q=None,                # [한국어] varlen FA 미사용 (Decode는 고정 길이 1)
            cum_seqlens_k=None,
            slot_mapping=slot_mapping_buf,     # [한국어] 이번 토큰의 KV 저장 슬롯 번호
            context_lens=context_lens_buf,     # [한국어] 어텐션이 볼 KV 길이 (시퀀스별)
            block_tables=block_tables,         # [한국어] 전체 KV 블록 ID 테이블
        )

        return input_ids_buf, positions_buf

    def _prepare_block_tables(self, sequences: list[Sequence]) -> torch.Tensor:
        """Prepare block tables for sequences.

        Args:
            sequences: List of sequences.

        Returns:
            A 2D integer tensor of shape (num_seqs, max_blocks).
        """
        # [한국어]
        # _prepare_block_tables - Prefill용 블록 테이블 텐서 생성 (동적 할당)
        #
        # Prefill에서는 배치 크기와 블록 수가 매 요청마다 달라지므로
        # 동적으로 텐서를 생성한다 (Decode와 달리 사전 할당 버퍼를 쓰지 않음).
        #
        # @sequences: 블록 테이블을 가진 시퀀스 목록
        # @return   : shape (num_seqs, max_blocks), dtype=int32, -1로 패딩
        #             -1: 해당 위치에 블록 없음 (sentinel 값)
        #
        # 호출 체인: _prepare_prefill_input() → [이 함수]
        if not sequences:
            return torch.empty((0, 0), dtype=torch.int32, device=self.device)

        max_blocks = max(len(seq.block_table) for seq in sequences)
        # [한국어] 배치 내 가장 긴 블록 테이블 길이 — 이 크기로 패딩

        if max_blocks == 0:
            return torch.empty(
                (len(sequences), 0), dtype=torch.int32, device=self.device
            )  # [한국어] 블록 테이블 없는 시퀀스만 있을 때 (warmup 등)

        # [한국어] 짧은 블록 테이블을 -1로 오른쪽 패딩해 동일한 길이로 맞춤
        block_tables = [
            seq.block_table + [-1] * (max_blocks - len(seq.block_table))
            for seq in sequences
        ]

        pin_mem = should_use_pin_memory(self.device)
        block_tables_tensor = torch.tensor(
            block_tables, dtype=torch.int32, pin_memory=pin_mem
        )  # [한국어] CPU pinned 메모리에 생성
        return move_tensor_to_device(
            block_tables_tensor, self.device, non_blocking=True
        )  # [한국어] 비동기 H2D 전송

    def _prepare_block_tables_decode(
        self, sequences: list[Sequence]
    ) -> torch.Tensor:
        """Prepare block tables for decode using pre-allocated buffers.

        Avoids per-step tensor allocation by reusing pre-allocated CPU/device
        buffers and only copying the active region.
        """
        # [한국어]
        # _prepare_block_tables_decode - Decode 전용 블록 테이블 구성 (사전 할당 버퍼 재사용)
        #
        # Decode에서 블록 테이블은 매 스텝 동일한 형식으로 필요하다.
        # _decode_block_tables_cpu / _decode_block_tables를 재사용해
        # 동적 할당 없이 활성 영역([:batch_size, :max_blocks])만 업데이트한다.
        #
        # 배치 크기나 블록 수가 사전 할당 버퍼를 초과하면 _prepare_block_tables()로 fallback.
        #
        # @return: shape (batch_size, max_blocks), dtype=int32
        #          -1은 미사용 슬롯 (sentinel)
        #
        # 호출 체인: _prepare_decode_input() → [이 함수]
        batch_size = len(sequences)
        if batch_size == 0:
            return torch.empty((0, 0), dtype=torch.int32, device=self.device)

        max_blocks = max(
            (len(seq.block_table) for seq in sequences), default=0
        )  # [한국어] 이번 배치 내 최대 블록 수 (빈 배치 대비 default=0)

        if max_blocks == 0:
            return torch.empty(
                (batch_size, 0), dtype=torch.int32, device=self.device
            )

        # [한국어] 사전 할당 버퍼가 충분히 큰 경우: 버퍼의 일부분만 재사용
        if (
            batch_size <= self._decode_block_tables_cpu.size(0)
            and max_blocks <= self._decode_block_tables_cpu.size(1)
        ):
            buf = self._decode_block_tables_cpu[:batch_size, :max_blocks]
            buf.fill_(-1)  # [한국어] 이전 스텝 값 초기화 (-1 sentinel로 채움)
            for i, seq in enumerate(sequences):
                bt = seq.block_table
                if bt:
                    buf[i, : len(bt)] = torch.tensor(bt, dtype=torch.int32)
                    # [한국어] 시퀀스의 블록 ID를 CPU 버퍼에 복사 (H2D 없음)
            self._decode_block_tables[:batch_size, :max_blocks].copy_(
                buf, non_blocking=True
            )  # [한국어] CPU→디바이스 일괄 복사 (비동기)
            return self._decode_block_tables[:batch_size, :max_blocks]
            # [한국어] 디바이스 버퍼의 슬라이스를 반환 (복사 아닌 뷰)

        # [한국어] 버퍼 초과 시 (비정상적으로 큰 배치): 동적 할당 fallback
        return self._prepare_block_tables(sequences)

    def _execute_model(
        self, input_ids: torch.Tensor, positions: torch.Tensor, is_prefill: bool
    ) -> torch.Tensor:
        """Execute model inference.

        Args:
            input_ids: Input token IDs tensor.
            positions: Token positions tensor.
            is_prefill: Whether this is prefill phase.

        Returns:
            Model logits tensor.
        """
        # [한국어]
        # _execute_model - CUDA Graph vs Eager 실행 분기 후 model.forward() 호출
        #
        # @input_ids : 입력 토큰 ID 텐서 (이미 디바이스에 있음)
        # @positions : 위치 인덱스 텐서
        # @is_prefill: True이면 항상 eager 실행 (Graph는 Decode 전용)
        # @return    : hidden states 텐서 (shape: [토큰 수, hidden_size])
        #              실제 logits는 compute_logits()를 통해 최종 변환됨
        #
        # CUDA Graph 사용 조건 (모두 만족해야 함):
        #   1. Decode 단계 (not is_prefill)
        #   2. enforce_eager=False
        #   3. 현재 디바이스가 Graph 지원
        #   4. 캡처된 그래프가 존재 (self.graphs 비어 있지 않음)
        #   5. batch_size에 맞는 캡처 크기가 있음
        #
        # 조건 불만족 시 _execute_eager()로 fallback.
        # Graph 실행 경로: _execute_with_cuda_graph()
        #   → 고정 버퍼에 입력을 in-place 업데이트 후 graph.replay()
        #
        # 호출 체인: execute_batch() → [이 함수] → _execute_eager() 또는
        #                                           _execute_with_cuda_graph()
        batch_size = input_ids.size(0)  # [한국어] 이번 배치 크기 (Decode: 시퀀스 수, Prefill: 총 토큰 수)

        # [한국어] CUDA Graph 사용 가능 여부 판단
        if (
            not is_prefill              # [한국어] Prefill은 가변 길이라 Graph 불가
            and not self.enforce_eager  # [한국어] eager 강제 모드이면 Graph 비사용
            and supports_cuda_graph()   # [한국어] 현재 디바이스가 Graph 지원하는지
            and self.graphs             # [한국어] 캡처된 그래프가 하나라도 있는지
        ):
            # [한국어] batch_size 이상인 가장 작은 캡처 크기 탐색 (next()로 첫 번째 일치)
            graph_bs = next((bs for bs in self.graph_bs if bs >= batch_size), None)
            if graph_bs is not None and graph_bs in self.graphs:
                return self._execute_with_cuda_graph(input_ids, positions)
                # [한국어] 캡처된 그래프로 실행 (배치를 graph_bs로 패딩하여 replay)

        # [한국어] Graph 미사용 경우: eager 모드로 실행
        return self._execute_eager(input_ids, positions)

    def _execute_eager(
        self, input_ids: torch.Tensor, positions: torch.Tensor
    ) -> torch.Tensor:
        """Execute model in eager mode."""
        # [한국어]
        # _execute_eager - Eager 모드 모델 forward 실행
        #
        # @input_ids: 입력 토큰 ID 텐서 (디바이스)
        # @positions: 위치 인덱스 텐서 (디바이스)
        # @return   : 모델 최종 logits (shape: [토큰 수, vocab_size])
        #
        # torch.inference_mode(): torch.no_grad()보다 강력한 최적화.
        # 텐서에 gradient 추적 메타데이터 자체를 붙이지 않아 메모리·속도 모두 개선.
        # model(input_ids, positions): tuple 또는 텐서를 반환하며, tuple이면 [0] 추출.
        # compute_logits(): hidden states → vocab 크기 logits 변환 (LM head + (optional) gather)
        #
        # 호출 체인: _execute_model() → [이 함수]
        with torch.inference_mode():  # [한국어] gradient 추적 완전 비활성화 (추론 전용 최적화)
            output = self.model(input_ids=input_ids, positions=positions)
            # [한국어] 모델 forward: (hidden_states,) 또는 hidden_states 반환
            if isinstance(output, tuple):
                output = output[0]  # [한국어] 튜플이면 첫 번째 요소(hidden_states) 추출
            return self.model.compute_logits(output)
            # [한국어] hidden_states → logits (LM head 선형 변환 + 필요 시 TP gather)

    def _execute_with_cuda_graph(
        self, input_ids: torch.Tensor, positions: torch.Tensor
    ) -> torch.Tensor:
        """Execute using captured CUDA graph.

        Args:
            input_ids: Input token IDs tensor.
            positions: Token positions tensor.

        Returns:
            Model logits tensor.
        """
        # [한국어]
        # _execute_with_cuda_graph - 캡처된 CUDA Graph로 Decode 실행
        #
        # @input_ids: 실제 배치 크기의 입력 토큰 텐서 (shape: [batch_size])
        # @positions: 위치 인덱스 텐서 (shape: [batch_size])
        # @return   : logits 텐서 (shape: [batch_size, vocab_size])
        #
        # 동작 원리:
        #   CUDA Graph는 캡처 시점에 연산 시퀀스와 입력/출력 텐서 주소를 고정한다.
        #   replay() 때 같은 주소를 재사용하므로, 반드시 graph_vars 버퍼에
        #   새 값을 in-place로 업데이트해야 한다.
        #   실제 batch_size < graph_bs이면 나머지는 패딩(0으로 초기화된 상태).
        #   모델 출력도 graph_bs 크기이므로 [:batch_size]로 잘라 반환한다.
        #
        # fallback: graph_bs를 찾지 못하면 _execute_eager()로 전환.
        #
        # 호출 체인: _execute_model() → [이 함수]
        batch_size = input_ids.size(0)  # [한국어] 실제 요청 배치 크기

        # [한국어] 이 배치에 맞는 캡처 크기 선택 (batch_size 이상인 최솟값)
        graph_bs = next((bs for bs in self.graph_bs if bs >= batch_size), None)
        if graph_bs is None or graph_bs not in self.graphs:
            return self._execute_eager(input_ids, positions)  # [한국어] 없으면 eager fallback

        graph = self.graphs[graph_bs]    # [한국어] 캡처된 DeviceGraph 객체
        vars_dict = self.graph_vars      # [한국어] Graph가 바인딩된 입력/출력 텐서 딕셔너리

        # [한국어] Graph 바인딩 버퍼에 실제 입력값을 in-place 복사
        # graph_bs 크기 버퍼의 앞 batch_size 슬롯에만 값을 넣는다 (나머지는 패딩)
        vars_dict["input_ids"][:batch_size] = input_ids   # [한국어] 실제 토큰 ID 복사
        vars_dict["positions"][:batch_size] = positions   # [한국어] 실제 위치 인덱스 복사

        # [한국어] 현재 컨텍스트에서 slot_mapping, context_lens, block_tables를 읽어 버퍼 갱신
        ctx = get_context()  # [한국어] _prepare_decode_input()이 set_context()로 설정한 값

        if ctx.slot_mapping is not None:
            vars_dict["slot_mapping"].fill_(-1)             # [한국어] 이전 값 초기화 (-1 sentinel)
            vars_dict["slot_mapping"][:batch_size] = ctx.slot_mapping
            # [한국어] 이번 스텝 슬롯 매핑 복사

        if ctx.context_lens is not None:
            vars_dict["context_lens"].zero_()               # [한국어] 0으로 초기화
            vars_dict["context_lens"][:batch_size] = ctx.context_lens
            # [한국어] 각 시퀀스 KV 참조 길이 복사

        if ctx.block_tables is not None:
            max_blocks = ctx.block_tables.size(1)
            vars_dict["block_tables"][:batch_size, :max_blocks] = ctx.block_tables
            # [한국어] 블록 테이블 복사 (실제 블록 수 범위만)

        # [한국어] 캡처된 GPU 연산 시퀀스를 재실행 (CPU 커널 제출 오버헤드 없음)
        graph.replay()

        # [한국어] 출력 버퍼는 graph_bs 크기이므로 실제 배치 크기로 잘라 logits 계산
        return self.model.compute_logits(vars_dict["outputs"][:batch_size])

    def _sample_tokens(
        self, logits: torch.Tensor, sequences: list[Sequence]
    ) -> list[int]:
        """Sample next tokens from logits."""
        # [한국어]
        # _sample_tokens - logits에서 다음 토큰 ID 샘플링
        #
        # @logits    : (batch_size, vocab_size) 형상의 미정규화 로그 확률
        # @sequences : 시퀀스 목록 — 각 시퀀스의 샘플링 파라미터(온도, top_p 등) 제공
        # @return    : 다음 토큰 ID 정수 리스트 (길이 = batch_size)
        #
        # 샘플링 파라미터 텐서화:
        #   온도(temperature), top_p, top_k, min_p를 배치 텐서로 변환해 Sampler에 전달.
        #   이렇게 하면 배치 내 각 시퀀스가 독립적인 샘플링 설정을 가질 수 있다.
        #
        # 샘플링 파이프라인 순서 (Sampler.forward() 내부):
        #   penalties → temperature 스케일링 → top_k 필터 → top_p 필터 → min_p 필터 → multinomial
        #
        # 호출 체인: execute_batch() → [이 함수] → Sampler.forward()
        if self.sampler is None:
            return []  # [한국어] initialize() 전 호출이면 빈 리스트 반환 (방어 코드)

        device = logits.device  # [한국어] logits와 같은 디바이스에 파라미터 텐서 생성

        # [한국어] 배치 내 각 시퀀스의 샘플링 파라미터를 텐서로 변환
        temperatures = torch.tensor(
            [seq.temperature for seq in sequences], device=device, dtype=torch.float32
        )  # [한국어] shape: (batch_size,) — 높을수록 분포가 평탄해짐 (창의성↑)
        top_ps = torch.tensor(
            [seq.top_p for seq in sequences], device=device, dtype=torch.float32
        )  # [한국어] Nucleus 샘플링: 누적 확률 top_p 이내 토큰만 유지
        top_ks = torch.tensor(
            [seq.top_k for seq in sequences], device=device, dtype=torch.int64
        )  # [한국어] Top-K 샘플링: 상위 K개 토큰만 유지, -1이면 비활성화
        min_ps = torch.tensor(
            [seq.min_p for seq in sequences], device=device, dtype=torch.float32
        )  # [한국어] Min-P 샘플링: 최대 확률 대비 min_p 미만 토큰 제거

        next_tokens = self.sampler(
            logits,
            temperatures=temperatures,
            top_ps=top_ps,
            top_ks=top_ks,
            min_ps=min_ps,
        )  # [한국어] Sampler.forward() 실행 → (batch_size,) 토큰 ID 텐서 반환

        return next_tokens.tolist()  # [한국어] 디바이스 텐서 → Python 정수 리스트 변환

    def _update_metrics(self, sequences: list[Sequence], prefill: bool) -> None:
        """Update performance metrics.

        Args:
            sequences: Processed sequences.
            prefill: Whether this was prefill or decode.
        """
        # [한국어]
        # _update_metrics - 성능 지표 카운터 갱신
        #
        # @sequences: 처리한 시퀀스 목록
        # @prefill  : True이면 Prefill 지표, False이면 Decode 지표 갱신
        # @return   : 없음.
        #
        # 갱신하는 카운터:
        #   total_prefill_tokens : Prefill에서 실제 계산한 토큰 수 (미캐시 토큰만)
        #   total_decode_tokens  : Decode 스텝 수 (= 시퀀스 수; 스텝당 1토큰씩)
        #   total_tokens_generated: 총 처리 토큰 (항상 시퀀스 수만큼 증가)
        #
        # 호출 체인: execute_batch() → [이 함수]
        if prefill:
            # [한국어] Prefill: 미캐시 토큰 수만 카운트 (프리픽스 캐시 히트분 제외)
            tokens = sum(len(seq) - seq.num_cached_tokens for seq in sequences)
            self.total_prefill_tokens += tokens
        else:
            # [한국어] Decode: 시퀀스 수 = 이번 스텝 처리 토큰 수 (시퀀스당 1토큰)
            self.total_decode_tokens += len(sequences)

        self.total_tokens_generated += len(sequences)
        # [한국어] 전체 생성 토큰 수 (Prefill 시에는 생성이 아니지만 통합 지표로 사용)

    def capture_device_graphs(self, max_batch_size: int) -> None:
        """Capture device graphs for efficient decode phase execution.

        Captures graphs for batch sizes: 1, 2, 4, 8, 16, 32, ...

        Args:
            max_batch_size: Maximum batch size to capture.
        """
        # [한국어]
        # capture_device_graphs - Decode 단계 CUDA/NPU Graph 일괄 캡처
        #
        # @max_batch_size: 캡처할 최대 배치 크기. 보통 config.max_num_seqs.
        # @return        : 없음. self.graphs와 self.graph_vars를 채운다.
        #
        # 캡처 전략:
        #   배치 크기를 [1, 2, 4, 8, 12, 16, 32, 48, ..., max_batch_size]로 늘리며
        #   각 크기마다 graph를 독립적으로 캡처한다.
        #   실행 시 batch_size 이상인 가장 작은 캡처 크기를 선택해 패딩 실행.
        #
        # 메모리 효율:
        #   graph_vars를 가장 큰 배치 크기로 한 번만 할당하고
        #   모든 그래프가 이 버퍼를 공유한다 (슬라이스 뷰로 각 크기에 접근).
        #
        # 역순 캡처 (reversed):
        #   큰 배치부터 캡처해 메모리 풀 재사용 효율을 높인다.
        #
        # 예외 처리:
        #   캡처 실패 시 graphs를 비우고 경고만 출력 — 이후 eager fallback으로 동작.
        #
        # 호출 체인: ModelRunner.initialize() → [이 함수] → _capture_graph_for_batch_size()
        if self.enforce_eager or not supports_cuda_graph():
            logger.debug("Skipping device graph capture")
            return  # [한국어] eager 모드이거나 디바이스가 Graph 미지원이면 캡처 건너뜀

        logger.info("Capturing device graphs for efficient decode...")

        try:
            # [한국어] 캡처할 배치 크기 목록 생성
            # [1, 2, 4, 8]: 소규모 배치 (2의 거듭제곱)
            self.graph_bs = [1, 2, 4, 8]
            self.graph_bs.extend(range(8 + 4, 16, 4))  # [한국어] [12]
            self.graph_bs.extend(range(16, min(max_batch_size, 512) + 1, 16))
            # [한국어] [16, 32, 48, ..., min(max_batch_size, 512)]

            # [한국어] 블록 테이블 최대 길이 계산 (graph_vars 크기 결정용)
            max_blocks = (
                self.config.max_model_len + self.block_size - 1
            ) // self.block_size

            # [한국어] 가장 큰 배치 크기로 graph_vars 공유 버퍼 한 번 할당
            max_bs = self.graph_bs[-1]
            self.graph_vars = {
                "input_ids": torch.zeros(max_bs, dtype=torch.long, device=self.device),
                # [한국어] 입력 토큰 ID 버퍼 (shape: [max_bs])
                "positions": torch.zeros(max_bs, dtype=torch.long, device=self.device),
                # [한국어] 위치 인덱스 버퍼 (shape: [max_bs])
                "slot_mapping": torch.full(
                    (max_bs,), -1, dtype=torch.int32, device=self.device
                ),
                # [한국어] KV 저장 슬롯 번호 버퍼 (-1: 미사용 sentinel)
                "context_lens": torch.zeros(
                    max_bs, dtype=torch.int32, device=self.device
                ),
                # [한국어] 각 시퀀스의 KV 참조 길이 버퍼
                "block_tables": torch.zeros(
                    max_bs, max_blocks, dtype=torch.int32, device=self.device
                ),
                # [한국어] 블록 테이블 버퍼 (shape: [max_bs, max_blocks])
                "outputs": torch.zeros(
                    max_bs, self.config.hf_config.hidden_size, device=self.device
                ),
                # [한국어] 모델 hidden_states 출력 버퍼 (shape: [max_bs, hidden_size])
                # compute_logits()는 이 버퍼의 슬라이스를 받아 vocab logits로 변환
            }

            # [한국어] 큰 배치부터 역순으로 캡처 (메모리 풀 지역성 개선)
            for bs in reversed(self.graph_bs):
                self._capture_graph_for_batch_size(bs)

            logger.info(
                f"Captured {len(self.graphs)} device graphs for batch sizes: "
                f"{self.graph_bs[:4]}...{self.graph_bs[-1]}"
            )

        except Exception as e:
            logger.warning("Failed to capture device graphs: %s", e)
            self.graphs.clear()      # [한국어] 부분 캡처 상태 정리
            self.graph_vars.clear()  # [한국어] 버퍼 참조 해제

    def _capture_graph_for_batch_size(self, batch_size: int) -> None:
        """Capture CUDA graph for a specific batch size.

        Args:
            batch_size: Batch size to capture for.
        """
        # [한국어]
        # _capture_graph_for_batch_size - 특정 배치 크기의 CUDA Graph 캡처
        #
        # @batch_size: 캡처할 배치 크기. graph_vars 버퍼의 앞 batch_size 슬롯 사용.
        # @return    : 없음. 성공 시 self.graphs[batch_size]에 그래프 저장.
        #
        # 캡처 절차:
        #   1. graph_vars 버퍼에서 batch_size 슬라이스 추출
        #   2. set_context(): 캡처 시 어텐션 레이어가 참조할 컨텍스트 설정
        #   3. Warmup forward(): Graph 캡처 전 한 번 실행 (커널 초기화)
        #   4. DeviceGraphContext(graph): 이 블록 안의 GPU 연산을 graph에 기록
        #   5. synchronize(): 캡처 완료 대기
        #   6. reset_context(): 캡처 후 컨텍스트 초기화
        #
        # 중요: 캡처 시 사용한 텐서 주소가 graph에 고정된다.
        #       replay() 시 반드시 같은 버퍼(graph_vars)를 사용해야 한다.
        #
        # 예외 처리: 개별 배치 크기 캡처 실패는 경고만 출력하고 계속 진행.
        #
        # 호출 체인: capture_device_graphs() → [이 함수]
        try:
            # [한국어] 공유 버퍼에서 이 배치 크기에 해당하는 슬라이스 추출 (뷰, 복사 아님)
            input_ids = self.graph_vars["input_ids"][:batch_size]
            positions = self.graph_vars["positions"][:batch_size]
            slot_mapping = self.graph_vars["slot_mapping"][:batch_size]
            context_lens = self.graph_vars["context_lens"][:batch_size]
            block_tables = self.graph_vars["block_tables"][:batch_size]
            outputs = self.graph_vars["outputs"][:batch_size]

            # [한국어] 캡처 시 어텐션 레이어가 읽을 Decode 컨텍스트 설정
            set_context(
                is_prefill=False,
                slot_mapping=slot_mapping,
                context_lens=context_lens,
                block_tables=block_tables,
            )

            # [한국어] Warmup 실행: Graph 캡처 전 CUDA 커널을 한 번 실행해 초기화
            # (첫 실행 시 커널 컴파일 오버헤드를 캡처 전에 처리)
            outputs.copy_(self.model(input_ids=input_ids, positions=positions)[0])

            # [한국어] DeviceGraph 캡처 시작
            DeviceGraph = get_device_graph_class()  # [한국어] 디바이스별 Graph 클래스 (CUDAGraph 등)
            graph = DeviceGraph()                   # [한국어] 새 빈 그래프 객체 생성
            with DeviceGraphContext(graph):
                # [한국어] 이 with 블록 안의 GPU 연산이 graph에 기록된다
                outputs.copy_(self.model(input_ids=input_ids, positions=positions)[0])
                # [한국어] 동일한 forward를 다시 실행 → 연산 시퀀스가 graph에 캡처됨
                # 출력을 outputs 버퍼에 in-place copy 하므로 출력 주소도 고정됨

            self.graphs[batch_size] = graph  # [한국어] 캡처된 그래프를 배치 크기 키로 저장
            synchronize(self.device)         # [한국어] 캡처 완료까지 대기 (GPU 스트림 동기화)
            reset_context()                  # [한국어] 캡처 후 컨텍스트 초기화

        except Exception as e:
            logger.warning(
                "Failed to capture graph for batch size %d: %s", batch_size, e
            )
            reset_context()  # [한국어] 예외 발생 시에도 컨텍스트 초기화 보장

    def cleanup(self) -> None:
        """Clean up resources."""
        # [한국어]
        # cleanup - InferenceExecutor 자원 해제
        #
        # @return: 없음.
        #
        # ModelRunner.cleanup() 또는 프로세스 종료 시 호출된다.
        # CUDA Graph, KV 캐시, 모델·샘플러 참조를 모두 해제하고
        # empty_cache()로 디바이스 메모리를 OS에 반환한다.
        #
        # 주의: cleanup() 후 execute_batch()를 호출하면 AttributeError 발생.
        # 재사용 불가능한 종단 메서드다.
        #
        # 호출 체인: ModelRunner.cleanup() → [이 함수]
        logger.debug("Cleaning up InferenceExecutor...")

        self.graphs.clear()      # [한국어] 캡처된 CUDA Graph 객체 참조 해제
        self.graph_vars.clear()  # [한국어] 그래프 바인딩 텐서 참조 해제 (메모리 반환)
        self.graph_pool = None   # [한국어] 그래프 메모리 풀 참조 해제

        if self.kv_cache is not None:
            del self.kv_cache    # [한국어] KV 캐시 텐서 명시적 삭제 (참조 카운트 즉시 0)
            self.kv_cache = None

        self.model = None        # [한국어] 모델 참조 해제 (가중치 메모리 반환)
        self.sampler = None      # [한국어] 샘플러 참조 해제

        empty_cache()            # [한국어] 해제된 메모리를 디바이스 메모리 풀에 반환
        logger.debug("InferenceExecutor cleanup completed")
