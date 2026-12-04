"""``EPMoELayerBase``, the base of every family's EP layer: construction, the dispatch -> expert compute -> combine
forward and the expert-parameter views; the rest are mixins."""

from __future__ import annotations

import contextlib
import logging
from abc import ABC, abstractmethod
from collections.abc import Callable
from typing import ClassVar

import torch
import torch.nn as nn

from halo.distributed.expert_parallel.config import EPConfig
from halo.distributed.expert_parallel.deepep.dispatcher import DeepEPDispatcher
from halo.distributed.expert_parallel.deepep.settings import EP_TWO_CHUNK, EP_TWO_CHUNK_MIN_TOKENS
from halo.distributed.expert_parallel.moe_layer.balancing_bias import EPBalancingBiasMixin
from halo.distributed.expert_parallel.moe_layer.compute import EPExpertComputeMixin
from halo.distributed.expert_parallel.moe_layer.expert_lora import EPExpertLoraMixin
from halo.distributed.expert_parallel.moe_layer.gather import EPGatherMixin
from halo.distributed.expert_parallel.moe_layer.grad_sync import EPGradSyncMixin
from halo.distributed.expert_parallel.moe_layer.routing import EPRoutingMixin
from halo.distributed.grad_reduce import SumAcrossGroup, SumGradAcrossGroup
from halo.env import env_flag
from halo.hardware import current_device
from halo.models.gradient_checkpointing import active_recompute_scope, in_backward_pass
from halo.models.moe.family_specs import MoEFamilySpec
from halo.runtime.ranks import is_global_main_process

logger = logging.getLogger(__name__)

# Opt-in overlap of the shared-expert FFN with the latency-bound dispatch all-to-all; one stream per device.
_SHARED_OVERLAP_ENABLED = env_flag("HALO_EP_SHARED_OVERLAP")
_shared_overlap_streams: dict[int, torch.cuda.Stream] = {}

# Two-chunk overlap of the dispatch/combine all-to-alls with expert compute (the DeepSeek dual-batch shape):
# each microbatch's tokens run dispatch -> experts -> combine as two halves, the second on a side stream, so
# one half's all-to-all hides under the other's expert GEMMs. The split changes only which a2a carries which
# tokens — every token's routed rows are computed and summed identically — so outputs and grads agree up to
# grouped-GEMM tiling order, not bit-for-bit. On by default; HALO_EP_TWO_CHUNK=0 restores the serial span.
_TWO_CHUNK_ENABLED = EP_TWO_CHUNK
# The split gate's floor on the GROUP-MINIMUM tokens/rank: below it every rank keeps the serial span, which is
# what makes the all-to-all peers always pair. Small batches gain nothing from a second a2a pair.
_TWO_CHUNK_MIN_TOKENS = EP_TWO_CHUNK_MIN_TOKENS
_two_chunk_streams: dict[int, torch.cuda.Stream] = {}


class EPMoELayerBase(
    EPExpertComputeMixin,
    EPRoutingMixin,
    EPGradSyncMixin,
    EPExpertLoraMixin,
    EPGatherMixin,
    EPBalancingBiasMixin,
    nn.Module,
    ABC,
):
    """Base class for EP MoE layers on DeepEP. A family subclasses it, fills in the declarations below, implements
    ``forward`` and overrides the ``_adopt_*`` hooks and compute kernels its expert layout needs."""

    FAMILY: ClassVar[MoEFamilySpec]

    # HF class name(s) of the MoE block this EP layer replaces; ``roster.MOE_LAYER_MAP`` claims them.
    HF_MODULE_NAMES: tuple[str, ...] = ()

    # Whether the layer adopts a container the frozen loader filled per ``FAMILY.frozen_expert_slots`` as frozen
    # quantized banks; ``roster.frozen_bank_families`` unions the families that do.
    SUPPORTS_FROZEN_BANKS: ClassVar[bool] = False

    # The family's checkpoint name, which becomes the export key in ``replicated_named_params``; resolved per instance
    # from ``FAMILY.shared_expert_attrs`` for a family that declares one.
    _shared_expert_attr: str = "shared_experts"

    # A declared shared expert is always built unless a family says otherwise, as adopting nothing after an upstream
    # rename would drop it from every output. False where the block may lack one, as a configuration and no rename.
    _SHARED_EXPERT_REQUIRED: bool = True

    # Attribute the router hangs off, on the wrapped HF block and on this EP layer, declared once per family so the
    # probe, the fp32 upcast and the grad-sync hook cannot point at different modules. ``None``: the router is external
    # (Gemma4's sibling module), so nothing is adopted, no routing knob read, and only expert grad-sync hooks register.
    _ROUTER_ATTR: str | None = "gate"

    def __init__(self, original_layer: nn.Module, ep_config: EPConfig, weights_already_sharded: bool = False):
        """Wrap ``original_layer``'s MoE compute. Every family runs this order and overrides a step's hook, never the
        sequence. ``weights_already_sharded``: the lazy loader already sliced the experts to this rank's range."""
        router = self._declared_router(original_layer)
        experts = self._find_experts_container(original_layer)
        self._init_ep_state(ep_config, self._detect_hidden_dim(router, experts))
        if router is not None:
            setattr(self, self._ROUTER_ATTR, router)
        self._adopt_routing(original_layer)
        self._adopt_shared_experts(original_layer)
        self._adopt_expert_compute(original_layer, experts)
        self._adopt_expert_params(experts, weights_already_sharded=weights_already_sharded)
        self._finalize_expert_init()
        self._log_init_summary(*self._init_summary_extras(original_layer))

    @classmethod
    def detect_num_experts(cls, layer: nn.Module) -> int:
        """The routed-expert count off the expert container: a per-expert ``nn.ModuleList``'s length, else its
        ``num_experts``."""
        experts = cls._find_experts_container(layer)
        return len(experts) if isinstance(experts, nn.ModuleList) else experts.num_experts

    def frozen_bank_weight_count(self) -> int:
        """Weights of this rank's experts held in frozen banks: buffers, so no parameter count includes them."""
        return 0

    def expert_named_params(self) -> list:
        """``(name, param)`` for this rank's expert weights, then its expert LoRA adapters; a family's layout is
        declared in ``FAMILY.expert_weight_roots``, not overridden here."""
        return self._base_expert_named_params() + self.expert_lora_named_params()

    def replicated_named_params(self) -> list:
        """``(name, param)`` for the fully replicated submodules the router hook DP-averages: the shared expert, empty
        when its slot is ``None``. Qwen3.5/3.6 and Nemotron-H extend it for their other replicated modules."""
        return self._submodule_named_params(
            [(self._shared_expert_attr, getattr(self, self._shared_expert_attr, None))]
        )

    @abstractmethod
    def forward(self, hidden_states: torch.Tensor, **kwargs): ...

    @classmethod
    def _find_experts_container(cls, layer: nn.Module) -> nn.Module:
        for attr in cls.FAMILY.experts_container_attrs:
            if hasattr(layer, attr):
                return getattr(layer, attr)
        raise AttributeError(
            f"{cls.__name__} declares FAMILY.experts_container_attrs={cls.FAMILY.experts_container_attrs}, "
            f"but {type(layer).__name__} carries none of them — the family renamed its expert container "
            f"upstream. Update the family spec."
        )

    @classmethod
    def _detect_hidden_dim(cls, router: nn.Module | None, experts: nn.Module) -> int:
        """The router projection's input width, else the fused experts' ``gate_up_proj [E, 2M, H]``."""
        if router is not None and hasattr(router, "weight"):
            return router.weight.shape[1]
        return cls._require_fused_experts(experts).gate_up_proj.shape[2]

    def _init_ep_state(self, ep_config: EPConfig, hidden_dim: int):
        """Build the EP state every EP layer shares; callable without an HF block, as construction probes do."""
        super().__init__()
        self.ep_config = ep_config
        self.num_experts = ep_config.num_experts
        self.experts_per_rank = ep_config.experts_per_rank
        self.ep_rank = ep_config.ep_rank
        self.ep_size = ep_config.ep_size
        self.expert_start = ep_config.expert_start_idx
        self.expert_end = ep_config.expert_end_idx
        self.hidden_dim = hidden_dim

        self.expert_tp_size = ep_config.expert_tp_size
        self.expert_tp_rank = ep_config.expert_tp_rank
        self.expert_tp_group = ep_config.expert_tp_group
        if self.expert_tp_size > 1 and self.expert_tp_group is None:
            raise RuntimeError(
                f"expert_tensor_parallel_size={self.expert_tp_size} requires expert_tp_group to be created in "
                f"EPConfig process group setup. Got expert_tp_group=None."
            )

        self.fp32_router = ep_config.fp32_router
        self.fp32_experts = ep_config.fp32_experts

        self.dispatcher = DeepEPDispatcher(ep_config, self.num_experts, hidden_dim)
        self._grad_sync_hooks = []

        self._use_grouped_mm = ep_config.grouped_gemm_enabled

        # Latched on the first forward: at init the eager loader may still hold this layer on CPU.
        self._expert_kernels_warmed = False

        # Not cacheable once experts are FSDP2-managed: the unsharded param's version counter is pinned,
        # so the per-step quant cache would serve step-0 weights forever.
        self._lowp = None
        self._lowp_weight_cacheable = True

        # Empty = no expert LoRA, so the hot path is one set-membership check.
        self._expert_lora_attrs: frozenset[str] = frozenset()
        self.expert_lora_scaling: float = 1.0
        self.expert_lora_dropout: nn.Module = nn.Identity()
        # Cleared by disable_expert_adapters: the adapters are not peft-managed.
        self._expert_adapters_enabled: bool = True

        # Routing replay (plain attrs, FSDP2-ignored, not exported): ``[T, top_k]`` global ids, -1 = natural.
        self._forced_topk_indices: torch.Tensor | None = None
        # The cursor wraps over a mask spanning chunked forwards; the total tells "never consumed" from
        # k full passes.
        self._forced_cursor: int = 0
        self._forced_consumed_total: int = 0
        self._capture_routing: bool = False
        self._captured_routing_chunks: list[torch.Tensor] = []
        # [flipped, forced] token counts, device-side; the reader syncs once per logging step.
        self._replay_flip_counts: torch.Tensor | None = None

        # Labels the dispatch / expert-compute / combine spans at no device cost; benchmark_sft_ep.py
        # --comm_profile swaps in EPSpanTimer.time_operation, which syncs per span to time it.
        self._perf: Callable[[str], contextlib.AbstractContextManager] = torch.profiler.record_function

    def _adopt_routing(self, original_layer: nn.Module) -> None:
        """Read the routing knobs the forward consumes. An override calls ``super()`` first and may read the router."""
        self.top_k = self._find_top_k(original_layer)

    def _adopt_shared_experts(self, original_layer: nn.Module) -> None:
        """Adopt the shared expert under the first ``FAMILY.shared_expert_attrs`` spelling carried (its export key)."""
        if not self.FAMILY.shared_expert_attrs:
            return
        for attr in self.FAMILY.shared_expert_attrs:
            if not hasattr(original_layer, attr):
                continue
            shared = getattr(original_layer, attr)
            if shared is None and self._SHARED_EXPERT_REQUIRED:
                continue  # a later declared spelling may still carry the module; else the raise below
            self._shared_expert_attr = attr
            setattr(self, attr, shared)
            return
        if self._SHARED_EXPERT_REQUIRED:
            raise AttributeError(
                f"{type(self).__name__} declares FAMILY.shared_expert_attrs={self.FAMILY.shared_expert_attrs} as "
                f"always built, but {type(original_layer).__name__} carries no such module — the "
                f"family renamed it upstream. A tolerant fallback would silently drop the shared "
                f"expert from every output."
            )
        # Declared but absent (LFM-2 ships none): register the slot so the shared leg reads None.
        self._shared_expert_attr = self.FAMILY.shared_expert_attrs[0]
        setattr(self, self._shared_expert_attr, None)

    def _adopt_expert_compute(self, original_layer: nn.Module, experts: nn.Module) -> None:
        """A family reads its extra constants here directly, so an upstream rename raises instead of defaulting."""
        self._resolve_activation(experts, original_layer=original_layer)

    def _adopt_expert_params(self, experts: nn.Module, weights_already_sharded: bool = False) -> None:
        self._init_fused_glu_params(experts, weights_already_sharded=weights_already_sharded)

    def _finalize_expert_init(self) -> None:
        """Device, expert LoRA, fp32 upcasts, grad-sync hooks. The upcast keeps the LoRA freeze's ``requires_grad`` and
        rebinds each tensor, so the hooks register after it."""
        self.to(self._resident_device())
        self._init_expert_lora()
        self._upcast_router_to_fp32()
        self._upcast_experts_to_fp32()
        self._install_gradient_sync_hooks()

    def _resident_device(self) -> torch.device:
        """A layer materialized on CPU stays for the trainer to move; one with no real device goes to this rank's."""
        device = next((p.device for p in self.parameters()), None)
        return current_device() if device is None or device.type == "meta" else device

    def _init_summary_extras(self, original_layer: nn.Module) -> tuple[str, ...]:
        """This family's extra fields for the construction line; an override extends ``super()``."""
        return ()

    def _log_init_summary(self, *extras: str) -> None:
        """Rank-uniform fields at INFO on the main process only (thousands of identical lines at scale otherwise), this
        rank's expert range at DEBUG."""
        logger.debug(
            f"{type(self).__name__}: EP rank {self.ep_rank} owns experts "
            f"{self.expert_start}-{self.expert_end - 1} of {self.num_experts}"
        )
        if not is_global_main_process():
            return
        fields = [f"{self.expert_end - self.expert_start}/{self.num_experts} experts per EP rank"]
        fields.append(f"wire_width={self.hidden_dim}")
        if hasattr(self, "top_k"):
            fields.append(f"top_k={self.top_k}")
        if self.FAMILY.shared_expert_attrs:
            shared = getattr(self, self._shared_expert_attr, None) is not None
            fields.append(f"{self._shared_expert_attr}={'yes' if shared else 'no'}")
        fields += [
            *extras,
            f"grouped_mm={self._use_grouped_mm}",
            f"glu_combine={self._glu_combine_name()}",
            f"fp32_router={self.fp32_router}",
            f"fp32_experts={self.fp32_experts}",
        ]
        logger.info(f"{type(self).__name__}: {', '.join(fields)}")

    def _base_expert_named_params(self) -> list:
        return [(n, getattr(self, n)) for n in self.FAMILY.expert_weight_roots if hasattr(self, n)]

    @staticmethod
    def _submodule_named_params(named_modules) -> list:
        out = []
        for prefix, mod in named_modules:
            if mod is not None:
                out += [(f"{prefix}.{n}", p) for n, p in mod.named_parameters()]
        return out

    def _dispatch_compute_combine_shared(
        self,
        flat: torch.Tensor,
        experts: torch.Tensor,
        weights: torch.Tensor,
        input_dtype: torch.dtype,
        orig_shape: torch.Size,
        shared_fn: Callable[[], torch.Tensor] | None,
    ) -> torch.Tensor:
        """The routed output reshaped to ``orig_shape`` plus ``shared_fn()``, which reads only the layer
        input and so runs beside the dispatch on a side stream under ``HALO_EP_SHARED_OVERLAP``."""
        if shared_fn is None:
            return self._dispatch_compute_combine(flat, experts, weights, input_dtype).view(*orig_shape)

        if _SHARED_OVERLAP_ENABLED and flat.is_cuda:
            idx = flat.device.index if flat.device.index is not None else torch.cuda.current_device()
            if idx not in _shared_overlap_streams:
                _shared_overlap_streams[idx] = torch.cuda.Stream(device=idx)
            side = _shared_overlap_streams[idx]
            current = torch.cuda.current_stream()
            side.wait_stream(current)
            with torch.cuda.stream(side):
                shared = shared_fn()
            routed = self._dispatch_compute_combine(flat, experts, weights, input_dtype).view(*orig_shape)
            current.wait_stream(side)
            shared.record_stream(current)  # keep the side-stream tensor alive for the add
            return routed + shared

        routed = self._dispatch_compute_combine(flat, experts, weights, input_dtype).view(*orig_shape)
        return routed + shared_fn()

    def _dispatch_compute_combine(
        self, flat: torch.Tensor, experts: torch.Tensor, weights: torch.Tensor, input_dtype: torch.dtype
    ) -> torch.Tensor:
        """Dispatch -> expert compute -> combine, with the expert-TP sum in token space outside that span:
        inside it, the strided ETP all-reduce couples DeepEP dispatch groups and times out their barrier."""
        # Before the dispatch, not inside the span: a first-call trace between dispatch and combine
        # stalls every peer in DeepEP's barrier.
        self._warm_expert_kernels(flat.device, input_dtype, flat.shape[-1], experts.shape[1])

        self._record_expert_load(experts)

        if self._capture_routing:
            # Capture the global expert ids before dispatch localizes them; int16 (num_experts < 32768).
            self._captured_routing_chunks.append(experts.detach().to(torch.int16))

        if self.expert_tp_size > 1:
            # Both operands need the ETP backward sum; without either, the router and everything
            # upstream of it trains on a 1/expert_tp_size gradient.
            flat = SumGradAcrossGroup.apply(flat, self.expert_tp_group)
            weights = SumGradAcrossGroup.apply(weights, self.expert_tp_group)

        flat = self._rank_uniform_dispatch_input(flat, weights)

        self._prefetch_frozen_bank_weights(flat.device)

        two_chunk, capacity_ensured = self._use_two_chunk(flat, experts.shape[1])
        if two_chunk:
            combined = self._dispatch_compute_combine_two_chunk(flat, experts, weights, input_dtype)
        else:
            with self._perf("ep.dispatch"):
                recv_x, recv_topk_idx, recv_topk_weights, handle, recv_counts = self.dispatcher.dispatch(
                    flat, experts, weights, owner=self, ensured=capacity_ensured
                )

            with self._perf("ep.expert_compute"):
                output = self._compute_experts(
                    recv_x, recv_topk_idx, recv_topk_weights, input_dtype, recv_counts=recv_counts
                )

            with self._perf("ep.combine"):
                combined = self.dispatcher.combine(output, recv_topk_weights, handle, owner=self)

        if self.expert_tp_size > 1:
            # The partners' partial outputs summed in token space: exact because the combine is linear, and the
            # identity backward is right because SumGradAcrossGroup reduces the input grad before the dispatch.
            combined = SumAcrossGroup.apply(combined.clone(), self.expert_tp_group)

        # Every bank the compute consumed popped its prefetched weight; leftovers from an unused projection die here
        # rather than hold a dequantized bank until the next step's prefetch.
        self._prefetched_bank_weights = None
        self._prefetched_bank_stream = None
        return combined

    def _prefetch_frozen_bank_weights(self, device: torch.device) -> None:
        """Kick every frozen bank's dequantize on the shared side stream so it overlaps the dispatch all-to-all: the
        weights read no token. The recompute pass skips it — its dispatcher replays with no all-to-all to hide
        behind, and its grouped-mm ctx already hands the dequantized bank to its own backward."""
        self._prefetched_bank_weights = None
        self._prefetched_bank_stream = None
        if not getattr(self, "has_frozen_banks", False) or device.type != "cuda" or in_backward_pass():
            return
        idx = device.index if device.index is not None else torch.cuda.current_device()
        if idx not in _shared_overlap_streams:
            _shared_overlap_streams[idx] = torch.cuda.Stream(device=idx)
        side = _shared_overlap_streams[idx]
        side.wait_stream(torch.cuda.current_stream(device))
        with torch.cuda.stream(side), torch.no_grad():
            # Only gate_up: the compute consumes it first and it is the biggest dequantize the dispatch hides. A
            # second bank dequantized here would sit resident in the side stream's pool until its own compute read.
            weights = {
                name: self.build_frozen_bank(name).dequantize_linear()
                for name in self._frozen_formats
                if name == "gate_up_proj"
            }
        self._prefetched_bank_weights = weights
        self._prefetched_bank_stream = side
        self._prefetched_bank_synced = set()

    def _use_two_chunk(self, flat: torch.Tensor, num_topk: int) -> tuple[bool, bool]:
        """Whether this forward runs the EP span as two token chunks on parallel streams, and whether the
        gate already ensured the buffer's capacity (so whichever dispatch runs can skip its own ensure —
        under HALO_EP_CAPACITY_DEDUP=0 that second ensure is another all-reduce plus a .tolist() sync).

        The split decision is uniform across the dispatch group — a rank that splits while a peer stays
        serial leaves the peer's second all-to-all unmatched, so the gate reads the group-minimum
        tokens/rank that the capacity ensure's all-reduce just computed, not the local count.

        Inside a checkpoint the first pass writes its decision into the recompute scope's ``two_chunk`` slot
        and the recompute replays it — deciding again would re-run ``_ensure_buffer``, a collective the
        recompute must not enter (the dispatcher's own ensure already skips on replay). A non-reentrant
        checkpoint's grad-enabled first pass keeps the serial span instead: its real dispatch/combine
        autograd nodes would sit in the graph the checkpoint discards at recompute, holding DeepEP handles
        and side-stream tensors across the whole forward — the recompute replays the same ``False`` slot."""
        # ep2 keeps the serial span: a 2-rank dispatch group sits inside one NVLink domain, so the split doubles
        # fixed-latency dispatches with no inter-node transfer to hide behind (gemma4-ep2 4k measured 0.324x
        # two-chunk vs 1.000x serial, HF jobs 6b12380b / 6b124c88).
        if not (_TWO_CHUNK_ENABLED and flat.is_cuda) or self.dispatcher.ep_size <= 2:
            return False, False
        # The lowp kernels keep quantized-weight operands in shared module-level caches; chunk B's side-stream
        # GEMM could read a cache line chunk A's stream is still filling, so lowp layers stay serial.
        if self._lowp is not None:
            return False, False
        scope = active_recompute_scope()
        slot = scope.slot(self, "two_chunk") if scope is not None else None
        if scope is not None and scope.is_recompute:
            # The dispatch this pass feeds replays its own slot before any ensure, so the flag is unused.
            return slot["enabled"], False
        ensured = False
        if scope is not None and torch.is_grad_enabled():
            enabled = False  # non-reentrant first pass, per the docstring
        else:
            self.dispatcher._ensure_buffer(flat.shape[0], num_topk)
            ensured = True
            min_tokens = self.dispatcher.group_min_tokens
            enabled = min_tokens is not None and min_tokens >= _TWO_CHUNK_MIN_TOKENS
        if slot is not None:
            slot["enabled"] = enabled
        return enabled, ensured

    def _dispatch_compute_combine_two_chunk(
        self, flat: torch.Tensor, experts: torch.Tensor, weights: torch.Tensor, input_dtype: torch.dtype
    ) -> torch.Tensor:
        """The dispatch -> experts -> combine span as two token chunks, the second on a side stream: chunk B's
        dispatch all-to-all runs under chunk A's expert GEMMs and chunk A's combine under chunk B's. DeepEP
        serializes the comm ops on its internal comm stream, so buffer staging stays consistent, and the
        autograd engine replays each chunk's backward on its own stream, so the same overlap covers backward.
        Each chunk's dispatch owns its handle and recompute slot (``chunk=i``). Capacity was ensured on the
        full token count before the split, so each chunk's dispatch is under the arena's bound by construction."""
        half = flat.shape[0] // 2
        flat_a, flat_b = flat[:half], flat[half:]
        experts_a, experts_b = experts[:half], experts[half:]
        weights_a, weights_b = weights[:half], weights[half:]

        if flat.is_cuda:
            idx = flat.device.index if flat.device.index is not None else torch.cuda.current_device()
            if idx not in _two_chunk_streams:
                _two_chunk_streams[idx] = torch.cuda.Stream(device=idx)
            side = _two_chunk_streams[idx]
            current = torch.cuda.current_stream()
            side.wait_stream(current)
            # The side stream reads inputs the caching allocator ties to the main stream.
            for tensor in (flat, experts, weights):
                tensor.record_stream(side)
            ctx_b_dispatch = ctx_b_compute = torch.cuda.stream(side)
        else:
            # CPU/test path: the split and join still run, just serialized on the one stream.
            side = current = None
            ctx_b_dispatch = ctx_b_compute = contextlib.nullcontext()

        with self._perf("ep.dispatch"):
            recv_x_a, recv_idx_a, recv_w_a, handle_a, recv_counts_a = self.dispatcher.dispatch(
                flat_a, experts_a, weights_a, owner=self, chunk=0, ensured=True
            )
        with ctx_b_dispatch, self._perf("ep.dispatch"):
            recv_x_b, recv_idx_b, recv_w_b, handle_b, recv_counts_b = self.dispatcher.dispatch(
                flat_b, experts_b, weights_b, owner=self, chunk=1, ensured=True
            )
        with self._perf("ep.expert_compute"):
            output_a = self._compute_experts(recv_x_a, recv_idx_a, recv_w_a, input_dtype, recv_counts=recv_counts_a)
        with self._perf("ep.combine"):
            combined_a = self.dispatcher.combine(output_a, recv_w_a, handle_a, owner=self, chunk=0)
        with ctx_b_compute, self._perf("ep.expert_compute"):
            output_b = self._compute_experts(recv_x_b, recv_idx_b, recv_w_b, input_dtype, recv_counts=recv_counts_b)
            with self._perf("ep.combine"):
                combined_b = self.dispatcher.combine(output_b, recv_w_b, handle_b, owner=self, chunk=1)
        if side is not None:
            current.wait_stream(side)
            combined_b.record_stream(current)  # keep the side-stream tensor alive for the cat
        return torch.cat([combined_a, combined_b])

    def _rank_uniform_dispatch_input(self, flat: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
        """``flat`` as a grad-requiring leaf when the experts train but no dispatch operand needs grad, so every rank
        builds the same dispatch/combine backward nodes."""
        # Without the leaf a rank whose experts got no token joins the graph only through a constant,
        # skips DeepEP collectives its peers enter, and hangs or mispairs them; its grad is discarded.
        if flat.requires_grad or weights.requires_grad:
            return flat
        if not (self.training and torch.is_grad_enabled()) or self.ep_size <= 1:
            return flat
        if not any(param.requires_grad for _, param in self.expert_named_params()):
            return flat
        return flat.detach().requires_grad_()


def named_ep_layers(model: nn.Module) -> list[tuple[str, EPMoELayerBase]]:
    """This model's EP layers as ``(module path, layer)``. By ``isinstance``, since a PEFT ``modules_to_save`` wrapper
    forwards ``__getattr__`` to the layer it holds and a probe would match it too."""
    return [(name, module) for name, module in model.named_modules() if isinstance(module, EPMoELayerBase)]
