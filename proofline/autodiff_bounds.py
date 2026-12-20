"""
autodiff_bounds -- Exact Forward + Reverse-Mode AD DAG lower-bound analyzer.

Models reverse-mode autodiff accurately without floating heuristics:
  - Splits per-op backward into dX (on serial activation-gradient chain) vs dW
    (parallel parameter-gradient branch off the dX critical path).
  - Applies exact adjoint compute ratios (e.g., Linear first-layer skips dX
    when input_requires_grad=False; FlashAttention backward is 2.5x forward, not 2x).
  - Evaluates activation storage (2*A bytes save+reload) vs optimal rematerialization
    min(2*A/BW, W_remat/F) per node.
  - Enforces Hong-Kung / Loomis-Whitney SRAM I/O traffic lower bounds on tiled
    GEMM and SDPA when problem working set exceeds device sm_sram_bytes.
"""

from __future__ import annotations

import copy
import math
from dataclasses import dataclass, field
from typing import Any, Sequence

import torch
from torch._subclasses.fake_tensor import FakeTensorMode
from torch.utils._python_dispatch import TorchDispatchMode

from .custom_ops import (
    CustomModuleSpec,
    CustomOpCost,
    CustomOpSpec,
    bind_active_tracer,
    cast_module_for_meta,
    intercept_custom_ops,
    is_tracer_paused,
    materialize_meta_inputs,
    meta_trace_guards,
)
from .devices import GPU, GPU_PRESETS, _coarse_grid_size, dtype_bytes
from . import meter as torch_meter


@dataclass
class OpNode:
    id: int
    name: str
    kind: str
    W_fwd: float
    W_bwd_dx: float
    W_bwd_dw: float
    Q_fwd: float
    Q_bwd_store: float
    Q_bwd_remat: float
    Q_hk_fwd: float = 0.0
    Q_hk_bwd: float = 0.0
    act_save_bytes: float = 0.0
    remat_flops: float = 0.0
    tau_fwd: float = 1.0
    tau_bwd: float = 1.0
    parents: tuple[int, ...] = ()
    requires_grad_in: bool = True
    requires_grad_param: bool = True
    attrs: dict[str, Any] = field(default_factory=dict)


@dataclass
class ComputeDAG:
    name: str
    nodes: list[OpNode]
    dtype: str = "fp32"
    param_bytes: float = 0.0
    input_bytes: float = 0.0
    output_bytes: float = 0.0
    notes: dict[str, Any] = field(default_factory=dict)


def _hong_kung_gemm_io(
    m: int,
    n: int,
    k: int,
    batch: int,
    b_elem: int,
    compulsory_q: float,
    sm_sram_bytes: float,
) -> float:
    """Loomis-Whitney / Hong-Kung classical GEMM I/O lower bound: Q >= sqrt(2)*B*M*N*K*b / sqrt(M_fast/b)."""
    if m <= 0 or n <= 0 or k <= 0 or batch <= 0:
        return float(compulsory_q)
    work_elems = float(batch) * float(m) * float(n) * float(k)
    tile_elems = max(float(sm_sram_bytes) / max(float(b_elem), 1.0), 1.0)
    # Exact cold-start Loomis-Whitney segment bound (a+b+c <= 2S+L -> Q_words >= sqrt(2)*B*M*N*K / sqrt(S))
    q_hk = math.sqrt(2.0) * work_elems * float(b_elem) / math.sqrt(tile_elems)
    return max(float(compulsory_q), q_hk)


def _hong_kung_sdpa_io(
    b_heads: int,
    n_q: int,
    n_kv: int,
    d: int,
    b_elem: int,
    compulsory_q: float,
    sm_sram_bytes: float,
    is_causal: bool = False,
) -> float:
    """FlashAttention exact fast-memory I/O lower bound (Dao et al. Thm 2)."""
    working = float(n_kv) * float(d) * float(b_elem)
    if sm_sram_bytes <= 0 or working <= sm_sram_bytes:
        return float(compulsory_q)
    scale = 0.5 if is_causal else 1.0
    # Need O(N_q * N_kv * d^2 * b^2 / M_sram) slow-memory transfers
    q_fa = scale * 4.0 * float(b_heads) * float(n_q) * float(n_kv) * float(d * d) * float(b_elem * b_elem) / sm_sram_bytes
    return max(float(compulsory_q), q_fa)


def _extract_layout_attrs(
    in_tensors: Sequence[torch.Tensor],
    out_tensors: Sequence[torch.Tensor],
) -> dict[str, Any]:
    """Extract stride, storage-offset, alignment, and memory-format metadata.

    Missing or unreadable attributes are encoded strictly as `None` (never defaulted to `0` or `True`),
    and coverage counts (`layout_inputs_total`, `layout_outputs_total`, `layout_truncated`) are recorded.
    """
    max_cap = 8
    in_strides: list[tuple[int, ...] | None] = []
    in_offsets: list[int | None] = []
    in_elem_sizes: list[int | None] = []
    in_contig: list[bool | None] = []
    in_cl: list[bool | None] = []
    for t in in_tensors[:max_cap]:
        try:
            in_strides.append(tuple(int(s) for s in t.stride()))
        except Exception:
            in_strides.append(None)
        try:
            in_offsets.append(int(t.storage_offset()))
        except Exception:
            in_offsets.append(None)
        try:
            in_elem_sizes.append(int(t.element_size()))
        except Exception:
            in_elem_sizes.append(None)
        try:
            in_contig.append(bool(t.is_contiguous()))
        except Exception:
            in_contig.append(None)
        try:
            in_cl.append(bool(t.dim() == 4 and t.is_contiguous(memory_format=torch.channels_last)))
        except Exception:
            in_cl.append(None)

    out: dict[str, Any] = {
        "in_strides": tuple(in_strides),
        "in_storage_offsets": tuple(in_offsets),
        "in_elem_sizes": tuple(in_elem_sizes),
        "in_contiguous": tuple(in_contig),
        "in_channels_last": tuple(in_cl),
        "layout_inputs_total": len(in_tensors),
        "layout_inputs_captured": len(in_strides),
        "layout_outputs_total": len(out_tensors),
        "layout_outputs_captured": 1 if out_tensors else 0,
        "layout_truncated": bool(len(in_tensors) > max_cap or len(out_tensors) > 1),
    }
    if out_tensors:
        ot0 = out_tensors[0]
        try:
            out["out_strides"] = tuple(int(s) for s in ot0.stride())
        except Exception:
            out["out_strides"] = None
        try:
            out["out_storage_offset"] = int(ot0.storage_offset())
        except Exception:
            out["out_storage_offset"] = None
        try:
            out["out_elem_size"] = int(ot0.element_size())
        except Exception:
            out["out_elem_size"] = None
        try:
            out["out_contiguous"] = bool(ot0.is_contiguous())
        except Exception:
            out["out_contiguous"] = None
        try:
            out["out_channels_last"] = bool(ot0.dim() == 4 and ot0.is_contiguous(memory_format=torch.channels_last))
        except Exception:
            out["out_channels_last"] = None
    return out


class _DAGTraceMeter(TorchDispatchMode):
    """Unified FakeTensor/Meta tracer capturing exact OpNode DAG edges, fused stage traffic,
    per-op counters (`rec`), and byte-range parameter L2 reuse in a single pass."""

    def __init__(
        self,
        sm_sram_bytes: float = 128.0 * 1024.0,
        b_elem: int = 2,
        input_requires_grad: bool | Sequence[bool] = False,
        respect_grad_mode: bool = False,
    ) -> None:
        super().__init__()
        self.sm_sram_bytes = float(sm_sram_bytes)
        self.b_elem = int(b_elem)
        if isinstance(input_requires_grad, (tuple, list)):
            if not all(isinstance(v, bool) for v in input_requires_grad):
                raise ValueError(f"input_requires_grad sequence elements must be bool, got {input_requires_grad!r}")
            self._input_requires_grad_flags: list[bool] | None = [bool(v) for v in input_requires_grad]
            self.input_requires_grad = False
            self.input_grad_policy: str = "per_tensor_requires_grad"
        elif isinstance(input_requires_grad, bool):
            self._input_requires_grad_flags = None
            self.input_requires_grad = bool(input_requires_grad)
            self.input_grad_policy = "all_float_inputs" if self.input_requires_grad else "params_only"
        else:
            raise ValueError(f"input_requires_grad must be a bool or sequence of bool, got {input_requires_grad!r}")
        self.respect_grad_mode = bool(respect_grad_mode)

        self._live_tensors: list[torch.Tensor] = []
        # id(tensor) -> (root_id, node_id | None, stage_id | None, nbytes, is_param, is_model_input)
        self._tinfo: dict[int, tuple[int, int | None, int | None, int, bool, bool]] = {}
        self._root_bytes: dict[int, int] = {}
        self._tensor_range: dict[int, tuple[int, int] | None] = {}
        self._tensor_view_sig: dict[int, tuple[Any, ...]] = {}

        # DAG outputs
        self.nodes: list[OpNode] = []
        self.ext_inputs_bytes: dict[int, int] = {}
        self.param_roots: dict[int, int] = {}
        self.param_root_ids: set[int] = set()
        self._buffer_root_ids: set[int] = set()
        self._param_requires_grad: set[int] = set()
        self._tensor_carries_grad: dict[int, bool] = {}
        self._tensor_trainable_param: dict[int, bool] = {}
        self._root_latest_writer: dict[int, tuple[int, int]] = {}
        self._root_readers_since_write: dict[int, list[int]] = {}
        self._mutated_external_roots: set[int] = set()
        self._causal_mask_roots: set[int] = set()
        self._causal_mask_nodes: set[int] = set()
        self._mask_provenance: dict[int, dict[str, Any] | None] = {}
        self._mask_node_provenance: dict[int, dict[str, Any]] = {}
        self._const_fill_val: dict[int, Any] = {}
        self._arange_roots: set[int] = set()
        self._tensor_view_mutated: dict[int, bool] = {}
        self._gqa_expand_pending: dict[int, tuple[int, int, int]] = {}
        self._gqa_source: dict[int, tuple[int, int, int | None]] = {}
        self.model_input_roots: set[int] = set()
        self.final_outputs_bytes: int = 0
        self.final_stage_out_bytes: int = 0
        self.output_node_ids: list[int] = []
        self.diff_output_node_ids: list[int] = []
        self.mutated_external_node_ids: list[int] = []
        self.model_outputs: list[dict[str, Any]] = []

        # Unified stage-fused & per-op summary (eliminates separate CostMeter pass)
        self.rec: dict[str, dict[str, int]] = {}
        self.n_ops: int = 0
        self.n_kernels: int = 0
        self.n_views: int = 0
        self.stage_flops: list[float] = []
        self.stage_ext_read_bytes: list[int] = []
        self.stage_kinds: list[str] = []
        self.stage_serial_steps: list[float] = []
        self.stage_bwd_ratios: list[float] = []
        self._stage_read_roots: list[dict[int, int]] = []
        self._stage_param_intervals: list[dict[int, list[tuple[int, int]]]] = []
        self._stage_param_sigs: list[dict[int, dict[tuple[Any, ...], int]]] = []
        self._stage_escaped: list[dict[int, int]] = []
        self.external_inputs_seen: dict[int, int] = {}
        self.param_stage_reads: dict[int, int] = {}
        self.linalg_panel_steps: int = 0
        self.host_sync_ops: dict[str, int] = {}
        self.custom_ops_used: dict[str, int] = {}
        self.dynamic_ops_used: dict[str, int] = {}
        self.auto_inferred_ops: dict[str, str] = {}

    @property
    def n_view_ops(self) -> int:
        return self.n_views

    def _init_view_meta(self, t: torch.Tensor, tid: int, nb: int) -> None:
        self._root_bytes[tid] = nb
        self._tensor_range[tid] = (0, nb)
        try:
            self._tensor_view_sig[tid] = (
                0,
                tuple(int(s) for s in t.shape),
                tuple(int(s) for s in t.stride()),
                int(t.element_size()),
            )
        except Exception:
            self._tensor_view_sig[tid] = (0, tuple(int(s) for s in t.shape), (), int(t.element_size()))

    def register_model_inputs(
        self,
        x: Any,
        *,
        explicit_grad_flags: Sequence[bool] | None = None,
        apply_tensor_grad: bool = False,
    ) -> None:
        flags = explicit_grad_flags if explicit_grad_flags is not None else self._input_requires_grad_flags
        for idx_t, t in enumerate(torch_meter._iter_tensors(x)):
            tid = id(t)
            self._live_tensors.append(t)
            nb = torch_meter._tensor_nbytes(t)
            self._tinfo[tid] = (tid, None, None, nb, False, True)
            self._init_view_meta(t, tid, nb)
            is_diff = bool(t.is_floating_point() or t.is_complex())
            if flags is not None:
                cg = bool((flags[idx_t] if idx_t < len(flags) else False) and is_diff)
            else:
                cg = bool(self.input_requires_grad and is_diff)
            if apply_tensor_grad and is_diff:
                try:
                    t.requires_grad_(cg)
                except Exception:
                    pass
            self._tensor_carries_grad[tid] = cg
            self._tensor_trainable_param[tid] = False
            self.model_input_roots.add(tid)
            self.ext_inputs_bytes[tid] = nb

    def register_params(self, model: torch.nn.Module) -> float:
        tot = 0
        for p in list(model.parameters()) + list(model.buffers()):
            if p is None:
                continue
            tid = id(p)
            self._live_tensors.append(p)
            nb = torch_meter._tensor_nbytes(p)
            is_p = isinstance(p, torch.nn.Parameter)
            p_req_grad = bool(is_p and getattr(p, "requires_grad", False))
            self._tinfo[tid] = (tid, None, None, nb, is_p, False)
            self._init_view_meta(p, tid, nb)
            self._tensor_trainable_param[tid] = p_req_grad
            self._tensor_carries_grad[tid] = p_req_grad
            if is_p:
                self.param_roots[tid] = nb
                self.param_root_ids.add(tid)
                if p_req_grad:
                    self._param_requires_grad.add(tid)
                tot += nb
            else:
                self._buffer_root_ids.add(tid)
        return float(tot)

    def register_parameters(self, model: torch.nn.Module) -> None:
        self.register_params(model)

    def _get_info(self, t: torch.Tensor) -> tuple[int, int | None, int | None, int, bool, bool]:
        tid = id(t)
        info = self._tinfo.get(tid)
        if info is not None:
            w = self._root_latest_writer.get(info[0])
            if w is not None and (info[1] != w[0] or info[2] != w[1]):
                return (info[0], w[0], w[1], info[3], info[4], info[5])
            return info
        self._live_tensors.append(t)
        nb = torch_meter._tensor_nbytes(t)
        info = (tid, None, None, nb, False, False)
        self._tinfo[tid] = info
        self._init_view_meta(t, tid, nb)
        self._tensor_carries_grad[tid] = False
        self._tensor_trainable_param[tid] = False
        return info

    def _collect_operand_attrs(
        self,
        in_tensors: Sequence[torch.Tensor],
        in_infos: Sequence[tuple[int, int | None, int | None, int, bool, bool]],
    ) -> dict[str, Any]:
        ext_inputs: list[dict[str, Any]] = []
        seen_ext: set[tuple[Any, ...]] = set()
        input_parents: list[int | None] = []
        act_shapes: list[tuple[int, ...]] = []
        param_roots_list: list[int] = []
        param_root_bytes: dict[int, int] = {}
        trainable_param_roots: list[int] = []
        trainable_param_root_bytes: dict[int, int] = {}
        first_act_root: int | None = None
        first_act_sig: tuple[Any, ...] | None = None
        has_trainable_param = False
        any_act_carries_grad = False
        gqa_hits: list[tuple[int, int, int, int | None]] = []
        operand_view_mutated: list[bool] = []
        operand_is_param: list[bool] = []
        operand_is_buffer: list[bool] = []
        operand_carries_grad: list[bool] = []
        operand_trainable_param: list[bool] = []
        operand_is_diff_dtype: list[bool] = []
        operand_dtypes: list[str] = []
        operand_bytes: list[int] = []
        operand_root_ids: list[int] = []

        for idx_i, (root_id, p_nid, _, nb, is_p, is_min) in enumerate(in_infos):
            t_in = in_tensors[idx_i] if idx_i < len(in_tensors) else None
            tid = id(t_in) if t_in is not None else -1
            operand_view_mutated.append(bool(tid != -1 and self._tensor_view_mutated.get(tid, False)))
            b_rng = self._tensor_range.get(tid) if t_in is not None else None
            v_sig = self._tensor_view_sig.get(tid) if t_in is not None else None
            is_buf = bool((not is_p) and (root_id in self._buffer_root_ids))
            is_diff_dt = bool(t_in is not None and (t_in.is_floating_point() or t_in.is_complex()))
            dt_name = str(t_in.dtype).replace("torch.", "") if t_in is not None else ""
            operand_is_param.append(bool(is_p))
            operand_is_buffer.append(is_buf)
            operand_is_diff_dtype.append(is_diff_dt)
            operand_dtypes.append(dt_name)
            operand_bytes.append(int(nb))
            operand_root_ids.append(int(root_id))
            input_parents.append(p_nid)
            if is_p:
                param_roots_list.append(root_id)
                param_root_bytes[root_id] = max(param_root_bytes.get(root_id, 0), int(nb))
                is_tp = bool(
                    is_diff_dt
                    and tid != -1
                    and self._tensor_trainable_param.get(tid, root_id in self._param_requires_grad)
                )
                operand_trainable_param.append(is_tp)
                operand_carries_grad.append(is_tp)
                if is_tp:
                    has_trainable_param = True
                    trainable_param_roots.append(root_id)
                    trainable_param_root_bytes[root_id] = max(trainable_param_root_bytes.get(root_id, 0), int(nb))
            else:
                operand_trainable_param.append(False)
                if t_in is not None:
                    act_shapes.append(tuple(int(s) for s in t_in.shape))
                if first_act_root is None:
                    first_act_root = root_id
                    first_act_sig = (root_id, b_rng, v_sig)
                act_cg = bool(is_diff_dt and (not is_buf) and tid != -1 and self._tensor_carries_grad.get(tid, False))
                operand_carries_grad.append(act_cg)
                if act_cg:
                    any_act_carries_grad = True
                if p_nid is None:
                    ek = (root_id, b_rng, v_sig)
                    if ek not in seen_ext:
                        seen_ext.add(ek)
                        ext_inputs.append(
                            {
                                "root_id": root_id,
                                "bytes": int(nb),
                                "shape": tuple(int(s) for s in t_in.shape) if t_in is not None else (),
                                "is_model_input": bool(is_min),
                                "is_buffer": is_buf,
                                "carries_grad": act_cg,
                                "is_diff_dtype": is_diff_dt,
                                "dtype": dt_name,
                                "byte_range": b_rng,
                                "view_sig": v_sig,
                            }
                        )
            if tid != -1:
                gs = self._gqa_source.get(tid)
                if gs is not None:
                    gqa_hits.append((idx_i, gs[0], gs[1], gs[2]))
                elif tid in self._gqa_expand_pending:
                    gp = self._gqa_expand_pending[tid]
                    gqa_hits.append((idx_i, gp[0], gp[1], None))

        return {
            "input_parents": tuple(input_parents),
            "external_inputs": ext_inputs,
            "input_act_shapes": tuple(act_shapes),
            "input_root_id": first_act_root,
            "input_root_sig": first_act_sig,
            "param_root_ids": tuple(param_roots_list),
            "param_root_bytes": param_root_bytes,
            "trainable_param_root_ids": tuple(trainable_param_roots),
            "trainable_param_root_bytes": trainable_param_root_bytes,
            "has_trainable_param": has_trainable_param,
            "any_act_carries_grad": any_act_carries_grad,
            "gqa_hits": gqa_hits,
            "operand_view_mutated": tuple(operand_view_mutated),
            "operand_is_param": tuple(operand_is_param),
            "operand_is_buffer": tuple(operand_is_buffer),
            "operand_carries_grad": tuple(operand_carries_grad),
            "operand_trainable_param": tuple(operand_trainable_param),
            "operand_is_diff_dtype": tuple(operand_is_diff_dtype),
            "operand_dtypes": tuple(operand_dtypes),
            "operand_bytes": tuple(operand_bytes),
            "operand_root_ids": tuple(operand_root_ids),
        }

    def _record_stage_read(
        self,
        sid: int,
        root_id: int,
        p_sid: int | None,
        nb: int,
        byte_range: tuple[int, int] | None = None,
        view_sig: tuple[Any, ...] | None = None,
    ) -> None:
        if nb <= 0 or p_sid == sid:
            return
        max_nb = self._root_bytes.get(root_id, nb)
        if root_id in self.param_root_ids and byte_range is not None:
            prev_ivs = self._stage_param_intervals[sid].get(root_id, [])
            new_ivs = torch_meter._merge_byte_intervals(
                [*prev_ivs, (max(0, byte_range[0]), min(max_nb, byte_range[1]))]
            )
            new_cov = min(max_nb, sum(e - s for s, e in new_ivs))
            self._stage_param_intervals[sid][root_id] = new_ivs
            already = self._stage_read_roots[sid].get(root_id, 0)
            new_total = min(max_nb, max(already, new_cov))
        else:
            already = self._stage_read_roots[sid].get(root_id, 0)
            new_total = min(max_nb, already + nb)
            if root_id in self.param_root_ids and view_sig is not None:
                sig_map = self._stage_param_sigs[sid].setdefault(root_id, {})
                sig_map[view_sig] = max(sig_map.get(view_sig, 0), min(max_nb, nb))
        delta = new_total - already
        if delta > 0:
            self._stage_read_roots[sid][root_id] = new_total
            self.stage_ext_read_bytes[sid] += delta
        if p_sid is None:
            prev_ext = self.external_inputs_seen.get(root_id, 0)
            self.external_inputs_seen[root_id] = max(prev_ext, new_total)
        else:
            prev_w = self._stage_escaped[p_sid].get(root_id, 0)
            self._stage_escaped[p_sid][root_id] = max(prev_w, min(max_nb, nb))

    def _new_stage(self, kind: str, serial_steps: float = 1.0, bwd_ratio: float = 2.0) -> int:
        sid = len(self.stage_flops)
        self.stage_flops.append(0.0)
        self.stage_ext_read_bytes.append(0)
        self.stage_kinds.append(kind)
        self.stage_serial_steps.append(max(1.0, float(serial_steps)))
        self.stage_bwd_ratios.append(max(1.0, float(bwd_ratio)))
        self._stage_read_roots.append({})
        self._stage_param_intervals.append({})
        self._stage_param_sigs.append({})
        self._stage_escaped.append({})
        return sid

    def finalize_outputs(self, out: Any) -> float:
        seen_dag_intervals: dict[int, list[tuple[int, int]]] = {}
        seen_dag_fallback: dict[int, int] = {}
        seen_stage: dict[int, int] = {}
        out_nids: list[int] = []
        seen_out_nids: set[int] = set()
        diff_out_nids: list[int] = []
        seen_diff_out_nids: set[int] = set()
        model_outs: list[dict[str, Any]] = []
        tot_untracked_dag = 0
        tot_stage = 0
        for t in torch_meter._iter_tensors(out):
            tid = id(t)
            nb_t = torch_meter._tensor_nbytes(t)
            is_diff_ot = bool(t.is_floating_point() or t.is_complex())
            if tid not in self._tinfo:
                tot_untracked_dag += nb_t
                if self.stage_flops:
                    tot_stage += nb_t
                model_outs.append(
                    {
                        "node_id": None,
                        "root_id": tid,
                        "bytes": nb_t,
                        "shape": tuple(int(s) for s in t.shape),
                        "is_model_input": False,
                        "carries_grad": False,
                    }
                )
                continue
            root_id, p_nid, p_sid, nb, _, is_min = self._get_info(t)
            cg_out = bool(is_diff_ot and self._tensor_carries_grad.get(tid, False))
            max_nb = self._root_bytes.get(root_id, max(nb, nb_t))
            b_rng = self._tensor_range.get(tid)
            if b_rng is not None:
                prev_ivs = seen_dag_intervals.get(root_id, [])
                seen_dag_intervals[root_id] = torch_meter._merge_byte_intervals(
                    [*prev_ivs, (max(0, b_rng[0]), min(max_nb, b_rng[1]))]
                )
            else:
                seen_dag_fallback[root_id] = min(max_nb, max(seen_dag_fallback.get(root_id, 0), nb))
            if p_nid is not None and p_nid not in seen_out_nids:
                seen_out_nids.add(p_nid)
                out_nids.append(p_nid)
            if p_nid is not None and cg_out and p_nid not in seen_diff_out_nids:
                seen_diff_out_nids.add(p_nid)
                diff_out_nids.append(p_nid)
            model_outs.append(
                {
                    "node_id": p_nid,
                    "root_id": root_id,
                    "bytes": int(nb),
                    "shape": tuple(int(s) for s in t.shape),
                    "is_model_input": bool(is_min),
                    "carries_grad": cg_out,
                }
            )
            if p_sid is None:
                continue
            prev_f = seen_stage.get(root_id, 0)
            if b_rng is not None:
                cov = min(max_nb, sum(e - s for s, e in seen_dag_intervals.get(root_id, [])))
                new_f = max(prev_f, cov)
            else:
                new_f = min(max_nb, max(prev_f, nb))
            tot_stage += max(0, new_f - prev_f)
            seen_stage[root_id] = new_f
            prev_w = self._stage_escaped[p_sid].get(root_id, 0)
            self._stage_escaped[p_sid][root_id] = max(prev_w, new_f)

        tot_dag = tot_untracked_dag
        all_rids = set(seen_dag_intervals.keys()) | set(seen_dag_fallback.keys())
        for rid in all_rids:
            max_nb = self._root_bytes.get(rid, 0)
            iv_cov = sum(e - s for s, e in seen_dag_intervals.get(rid, []))
            fb_cov = seen_dag_fallback.get(rid, 0)
            cov = max(iv_cov, fb_cov)
            tot_dag += min(max_nb, cov) if max_nb > 0 else cov

        self.final_outputs_bytes = tot_dag
        self.final_stage_out_bytes = tot_stage
        self.output_node_ids = out_nids
        self.diff_output_node_ids = diff_out_nids
        mut_nids: list[int] = []
        seen_mut: set[int] = set()
        for mroot in self._mutated_external_roots:
            w = self._root_latest_writer.get(mroot)
            if w is not None and w[0] not in seen_mut:
                seen_mut.add(w[0])
                mut_nids.append(w[0])
        self.mutated_external_node_ids = mut_nids
        self.model_outputs = model_outs
        return float(tot_dag)

    def stages(self) -> list[tuple[float, int]]:
        out: list[tuple[float, int]] = []
        for sid in range(len(self.stage_flops)):
            w = self.stage_flops[sid]
            q_read = self.stage_ext_read_bytes[sid]
            q_write = sum(self._stage_escaped[sid].values())
            out.append((w, q_read + q_write))
        return out

    def compute_param_l2_reuse(self) -> tuple[list[int], int, int]:
        """Return `(per_stage_l2_hit_bytes, unique_param_bytes_read, max_overlapping_reuse_stages)`."""
        n_st = len(self.stage_flops)
        stage_hits = [0] * n_st
        cum_ivs: dict[int, list[tuple[int, int]]] = {}
        cum_sigs: dict[int, dict[tuple[Any, ...], int]] = {}
        overlap_stage_counts: dict[int, int] = {}

        for sid in range(n_st):
            hit_sid = 0
            st_roots = self._stage_read_roots[sid]
            st_ivs_map = self._stage_param_intervals[sid]
            st_sig_map = self._stage_param_sigs[sid]
            for rid, st_b in st_roots.items():
                if rid not in self.param_root_ids or st_b <= 0:
                    continue
                ivs = st_ivs_map.get(rid)
                if ivs:
                    prev = cum_ivs.get(rid, [])
                    ov = min(st_b, torch_meter._interval_overlap_bytes(ivs, prev))
                    if ov > 0:
                        hit_sid += ov
                        overlap_stage_counts[rid] = overlap_stage_counts.get(rid, 1) + 1
                    elif rid not in overlap_stage_counts:
                        overlap_stage_counts[rid] = 1
                    cum_ivs[rid] = torch_meter._merge_byte_intervals([*prev, *ivs])
                else:
                    sigs = st_sig_map.get(rid, {})
                    prev_s = cum_sigs.setdefault(rid, {})
                    ov_s = 0
                    for sg, sb in sigs.items():
                        if sg in prev_s:
                            ov_s += min(sb, prev_s[sg])
                        prev_s[sg] = max(prev_s.get(sg, 0), sb)
                    ov_s = min(st_b, ov_s)
                    if ov_s > 0:
                        hit_sid += ov_s
                        overlap_stage_counts[rid] = overlap_stage_counts.get(rid, 1) + 1
                    elif rid not in overlap_stage_counts:
                        overlap_stage_counts[rid] = 1
            stage_hits[sid] = hit_sid

        unique_param_bytes = 0
        for rid in self.param_root_ids:
            if rid in cum_ivs:
                u_b = min(self._root_bytes.get(rid, 0), sum(e - s for s, e in cum_ivs[rid]))
                self.external_inputs_seen[rid] = max(self.external_inputs_seen.get(rid, 0), u_b)
                unique_param_bytes += u_b
            elif rid in self.external_inputs_seen:
                unique_param_bytes += self.external_inputs_seen[rid]

        self.param_stage_reads = dict(overlap_stage_counts)
        max_reuse = max(overlap_stage_counts.values(), default=1) if overlap_stage_counts else 0
        return stage_hits, unique_param_bytes, max_reuse

    def build_stage_summary(self) -> dict[str, Any]:
        stage_l2_hits, unique_param_bytes, max_param_reuse = self.compute_param_l2_reuse()
        st_list = self.stages()
        max_stage_act_bytes = max(
            (
                max(0, q - sum(self._stage_read_roots[sid].get(rid, 0) for rid in self.param_root_ids))
                for sid, (_, q) in enumerate(st_list)
            ),
            default=0,
        )
        return {
            "n_ops": self.n_ops,
            "n_kernels": self.n_kernels,
            "n_view_ops": self.n_views,
            "rec": {k: dict(v) for k, v in self.rec.items()},
            "stages": st_list,
            "stage_serial_steps": list(self.stage_serial_steps),
            "stage_bwd_ratios": list(self.stage_bwd_ratios),
            "stage_l2_hits": stage_l2_hits,
            "unique_param_bytes": unique_param_bytes,
            "max_param_reuse": max_param_reuse,
            "max_stage_act_bytes": max_stage_act_bytes,
            "Q_min_io_bytes": float(sum(self.external_inputs_seen.values()) + self.final_stage_out_bytes) if st_list else 0.0,
            "host_sync_ops": dict(self.host_sync_ops),
        }

    def record_custom_op(self, cost: CustomOpCost, in_tensors: list[torch.Tensor], out: Any) -> None:
        self.n_ops += 1
        self.n_kernels += int(cost.kernels)
        if not cost.is_builtin_aten:
            self.custom_ops_used[cost.name] = self.custom_ops_used.get(cost.name, 0) + 1
        out_tensors = list(torch_meter._iter_tensors(out))
        in_infos = [self._get_info(t) for t in in_tensors]

        if cost.kernels == 0:
            self.n_views += 1
            if in_infos:
                root_id, p_nid, p_sid, _, is_p, is_min = in_infos[0]
                in0_id = id(in_tensors[0]) if in_tensors else -1
                grad_active_v = (not self.respect_grad_mode) or bool(torch.is_grad_enabled())
                cg0 = self._tensor_carries_grad.get(in0_id, False) if grad_active_v else False
                tp0 = self._tensor_trainable_param.get(in0_id, False) if grad_active_v else False
                for ot in out_tensors:
                    oid = id(ot)
                    self._live_tensors.append(ot)
                    self._tinfo[oid] = (root_id, p_nid, p_sid, torch_meter._tensor_nbytes(ot), is_p, is_min)
                    self._tensor_carries_grad[oid] = bool(cg0 and (ot.is_floating_point() or ot.is_complex()))
                    self._tensor_trainable_param[oid] = tp0
            return

        q_read_raw = int(cost.bytes_read) if cost.bytes_read is not None else sum(torch_meter._tensor_nbytes(t) for t in in_tensors)
        q_write_raw = int(cost.bytes_write) if cost.bytes_write is not None else sum(torch_meter._tensor_nbytes(t) for t in out_tensors)
        op_key = f"aten.{cost.name}" if cost.is_builtin_aten else f"custom.{cost.name}"
        r = self.rec.setdefault(op_key, {"count": 0, "flops": 0, "bytes": 0})
        r["count"] += 1
        r["flops"] += int(cost.flops_fwd)
        r["bytes"] += int(q_read_raw + q_write_raw)

        sid = self._new_stage(cost.kind, serial_steps=cost.serial_steps, bwd_ratio=float(cost.bwd_dx_ratio + cost.bwd_dw_ratio))
        self.stage_flops[sid] = float(cost.flops_fwd)

        op_meta = self._collect_operand_attrs(in_tensors, in_infos)
        in_bytes_dedup: dict[int, int] = {}
        parent_ids: list[int] = []
        has_param = False
        any_act_input = False

        for idx_in, (root_id, p_nid, p_sid, nb, is_p, is_min) in enumerate(in_infos):
            in_bytes_dedup[root_id] = max(in_bytes_dedup.get(root_id, 0), nb)
            if p_nid is not None and p_nid not in parent_ids:
                parent_ids.append(p_nid)
            if is_p:
                has_param = True
            else:
                any_act_input = True
            t_in = in_tensors[idx_in] if idx_in < len(in_tensors) else None
            b_rng = self._tensor_range.get(id(t_in)) if t_in is not None else None
            v_sig = self._tensor_view_sig.get(id(t_in)) if t_in is not None else None
            self._record_stage_read(sid, root_id, p_sid, nb, byte_range=b_rng, view_sig=v_sig)

        if cost.bytes_read is not None and self.stage_ext_read_bytes[sid] < int(cost.bytes_read):
            self.stage_ext_read_bytes[sid] = int(cost.bytes_read)

        w_fwd = float(cost.flops_fwd)
        q_in = float(cost.bytes_read) if cost.bytes_read is not None else float(sum(in_bytes_dedup.values()))
        out_bytes = float(cost.bytes_write) if cost.bytes_write is not None else float(sum(torch_meter._tensor_nbytes(ot) for ot in out_tensors))
        q_fwd = q_in + out_bytes
        if cost.sram_hk_bytes_fwd is not None:
            q_hk_fwd = float(cost.sram_hk_bytes_fwd)
        elif cost.kind == "sdpa" and cost.extra_attrs:
            ea = cost.extra_attrs
            q_hk_fwd = _hong_kung_sdpa_io(
                int(ea.get("b_heads", 1)),
                int(ea.get("m", 1)),
                int(ea.get("n", 1)),
                int(ea.get("d", 64)),
                self.b_elem,
                q_fwd,
                self.sm_sram_bytes,
                bool(ea.get("is_causal", False)),
            )
        else:
            q_hk_fwd = q_fwd

        grad_active = (not self.respect_grad_mode) or bool(torch.is_grad_enabled())
        req_grad_in = bool(grad_active and op_meta["any_act_carries_grad"])
        req_grad_param = bool(grad_active and op_meta["has_trainable_param"])
        w_bwd_dx = float(cost.bwd_dx_ratio) * w_fwd if req_grad_in else 0.0
        w_bwd_dw = float(cost.bwd_dw_ratio) * w_fwd if req_grad_param else 0.0
        q_hk_bwd = (q_hk_fwd if req_grad_in else 0.0) + (q_hk_fwd if req_grad_param else 0.0)
        if q_hk_bwd <= 0.0:
            q_hk_bwd = q_fwd

        act_save = float(sum(nb for _, _, _, nb, is_p, _ in in_infos if not is_p))
        param_b = float(sum(nb for _, _, _, nb, is_p, _ in in_infos if is_p))
        q_bwd_store = out_bytes * (2.0 if req_grad_in else 1.0) + act_save + (param_b if req_grad_param else 0.0)
        q_bwd_remat = out_bytes * (2.0 if req_grad_in else 1.0) + (param_b if req_grad_param else 0.0)

        op_cg_eff = op_meta["operand_carries_grad"] if grad_active else tuple(False for _ in op_meta["operand_carries_grad"])
        op_tp_eff = op_meta["operand_trainable_param"] if grad_active else tuple(False for _ in op_meta["operand_trainable_param"])
        node_attrs: dict[str, Any] = {
            "is_custom_op": not cost.is_builtin_aten,
            "act_in_bytes": act_save,
            "param_bytes": param_b,
            "out_bytes": out_bytes,
            "grad_enabled": bool(grad_active),
        }
        if cost.extra_attrs:
            node_attrs.update(cost.extra_attrs)
        if op_meta["input_root_id"] is not None:
            node_attrs["input_root_id"] = op_meta["input_root_id"]
            node_attrs["input_root_sig"] = op_meta["input_root_sig"]
        node_attrs["input_parents"] = op_meta["input_parents"]
        node_attrs["operand_view_mutated"] = op_meta["operand_view_mutated"]
        node_attrs["operand_is_param"] = op_meta["operand_is_param"]
        node_attrs["operand_is_buffer"] = op_meta["operand_is_buffer"]
        node_attrs["operand_carries_grad"] = op_cg_eff
        node_attrs["operand_trainable_param"] = op_tp_eff
        node_attrs["operand_is_diff_dtype"] = op_meta["operand_is_diff_dtype"]
        node_attrs["operand_dtypes"] = op_meta["operand_dtypes"]
        node_attrs["operand_bytes"] = op_meta["operand_bytes"]
        node_attrs["operand_root_ids"] = op_meta["operand_root_ids"]
        node_attrs["external_inputs"] = op_meta["external_inputs"]
        node_attrs["input_act_shapes"] = op_meta["input_act_shapes"]
        node_attrs["param_root_ids"] = op_meta["param_root_ids"]
        node_attrs["param_root_bytes"] = op_meta["param_root_bytes"]
        node_attrs["trainable_param_root_ids"] = op_meta["trainable_param_root_ids"] if grad_active else ()
        node_attrs["trainable_param_root_bytes"] = op_meta["trainable_param_root_bytes"] if grad_active else {}
        node_attrs["act_in_bytes"] = float(sum(nb for _, _, _, nb, is_p, _ in in_infos if not is_p))
        node_attrs["param_bytes"] = float(sum(nb for _, _, _, nb, is_p, _ in in_infos if is_p))
        node_attrs["out_bytes"] = float(sum(torch_meter._tensor_nbytes(ot) for ot in out_tensors))
        node_attrs["primary_out_bytes"] = (
            float(torch_meter._tensor_nbytes(out_tensors[0])) if out_tensors else node_attrs["out_bytes"]
        )
        node_attrs["eval_param_only"] = bool(has_param and not any_act_input)
        node_attrs["has_external_input"] = bool(op_meta["external_inputs"])
        node_attrs["in_shapes"] = tuple(tuple(int(s) for s in t.shape) for t in in_tensors[:4])
        if out_tensors:
            node_attrs["out_shape"] = tuple(int(s) for s in out_tensors[0].shape)
        node_attrs.update(_extract_layout_attrs(in_tensors, out_tensors))
        if cost.kind == "sdpa":
            node_attrs["q_carries_grad"] = bool(op_cg_eff[0]) if len(op_cg_eff) >= 1 else False
            node_attrs["k_carries_grad"] = bool(op_cg_eff[1]) if len(op_cg_eff) >= 2 else False
            node_attrs["v_carries_grad"] = bool(op_cg_eff[2]) if len(op_cg_eff) >= 3 else False
            if node_attrs.get("has_attn_mask"):
                mask_idx = 3 if len(in_tensors) >= 4 else -1
                if mask_idx >= 0:
                    mt = in_tensors[mask_idx]
                    m_is_float = bool(mt.is_floating_point())
                    node_attrs.setdefault("attn_mask_is_float", m_is_float)
                    node_attrs.setdefault("attn_mask_is_bool", bool(mt.dtype == torch.bool))
                    node_attrs["attn_mask_carries_grad"] = bool(m_is_float and op_cg_eff[mask_idx])
                else:
                    node_attrs.setdefault("attn_mask_carries_grad", False)
            else:
                node_attrs.setdefault("attn_mask_carries_grad", False)
        if cost.kind == "sdpa" and len(in_tensors) >= 2:
            qt, kt = in_tensors[0], in_tensors[1]
            vt = in_tensors[2] if len(in_tensors) >= 3 else kt
            if qt.dim() >= 2 and kt.dim() >= 2:
                b_h_c = torch_meter._prod(qt.shape[:-2])
                kv_tot_c = torch_meter._prod(kt.shape[:-2])
                h_q_c = int(qt.shape[-3]) if qt.dim() >= 4 else int(b_h_c)
                h_kv_c = int(kt.shape[-3]) if kt.dim() >= 4 else (int(kv_tot_c) if kt.dim() >= 3 else int(h_q_c))
                batch_c = torch_meter._prod(qt.shape[:-3]) if qt.dim() >= 4 else 1
                sdpa_defaults = {
                    "batch": int(batch_c),
                    "b_heads": int(b_h_c),
                    "kv_heads_total": int(kv_tot_c),
                    "h_q": h_q_c,
                    "h_kv": h_kv_c,
                    "n_q": int(qt.shape[-2]),
                    "n_kv": int(kt.shape[-2]),
                    "d_head": int(qt.shape[-1]),
                    "d_qk": int(qt.shape[-1]),
                    "d_v": int(vt.shape[-1]) if vt.dim() >= 1 else int(qt.shape[-1]),
                    "has_attn_mask": False,
                    "attn_mask_bytes": 0,
                    "is_causal": False,
                    "dropout_p": 0.0,
                    "scale": None,
                }
                for sk, sv in sdpa_defaults.items():
                    node_attrs.setdefault(sk, sv)
            if op_meta["gqa_hits"]:
                k_hits = [h for h in op_meta["gqa_hits"] if h[0] == 1]
                v_hits = [h for h in op_meta["gqa_hits"] if h[0] == 2]
                if k_hits and v_hits and k_hits[0][1] == v_hits[0][1] and k_hits[0][2] == v_hits[0][2]:
                    node_attrs["inferred_h_kv"] = k_hits[0][1]
                    node_attrs["gqa_group_inferred"] = k_hits[0][2]
                    node_attrs["gqa_expand_node_ids"] = sorted(
                        {h[3] for h in (*k_hits, *v_hits) if h[3] is not None}
                    )
        if cost.unit_flops is not None:
            node_attrs["unit_flops"] = dict(cost.unit_flops)

        nid = len(self.nodes)
        for root_id, _, _, _, _, _ in in_infos:
            self._root_readers_since_write.setdefault(root_id, []).append(nid)
        self.nodes.append(
            OpNode(
                id=nid,
                name=cost.name,
                kind=cost.kind,
                W_fwd=w_fwd,
                W_bwd_dx=w_bwd_dx,
                W_bwd_dw=w_bwd_dw,
                Q_fwd=q_fwd,
                Q_bwd_store=q_bwd_store,
                Q_bwd_remat=q_bwd_remat,
                Q_hk_fwd=q_hk_fwd,
                Q_hk_bwd=q_hk_bwd,
                act_save_bytes=act_save,
                remat_flops=w_fwd,
                tau_fwd=float(cost.serial_steps),
                tau_bwd=float(cost.serial_steps) if (req_grad_in or req_grad_param) else 0.0,
                parents=tuple(sorted(parent_ids)),
                requires_grad_in=req_grad_in,
                requires_grad_param=req_grad_param,
                attrs=node_attrs,
            )
        )
        out_carries_grad = bool(req_grad_in or req_grad_param)
        for idx_o, ot in enumerate(out_tensors):
            oid = id(ot)
            self._live_tensors.append(ot)
            nb_o = int(cost.bytes_write) if (cost.bytes_write is not None and idx_o == 0 and len(out_tensors) == 1) else torch_meter._tensor_nbytes(ot)
            self._tinfo[oid] = (oid, nid, sid, nb_o, False, False)
            self._tensor_range[oid] = (0, nb_o)
            self._root_bytes[oid] = nb_o
            self._root_latest_writer[oid] = (nid, sid)
            self._root_readers_since_write[oid] = []
            self._tensor_carries_grad[oid] = bool(out_carries_grad and (ot.is_floating_point() or ot.is_complex()))
            self._tensor_trainable_param[oid] = False
            try:
                self._tensor_view_sig[oid] = (
                    0,
                    tuple(int(s) for s in ot.shape),
                    tuple(int(s) for s in ot.stride()),
                    int(ot.element_size()),
                )
            except Exception:
                self._tensor_view_sig[oid] = (0, tuple(int(s) for s in ot.shape), (), int(ot.element_size()))

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        if is_tracer_paused():
            return func(*args, **kwargs)
        fname = str(func)
        short = torch_meter._short_op_name(fname)
        if short in ("_linalg_check_errors", "_local_scalar_dense"):
            self.host_sync_ops[short] = self.host_sync_ops.get(short, 0) + 1
        out, handled_custom = torch_meter._dispatch_or_auto_synthesize(self, func, fname, short, args, kwargs)
        if handled_custom:
            return out
        kind = torch_meter._classify_op(fname)
        if kind == "prim":
            return out

        self.n_ops += 1
        in_tensors = list(torch_meter._iter_tensors((args, kwargs)))
        out_tensors = list(torch_meter._iter_tensors(out))
        in_infos = [self._get_info(t) for t in in_tensors]

        if kind == "view":
            self.n_views += 1
            r = self.rec.setdefault(fname, {"count": 0, "flops": 0, "bytes": 0})
            r["count"] += 1
            if in_infos:
                root_id, p_nid, p_sid, _, is_p, is_min = in_infos[0]
                base_max = self._root_bytes.get(root_id, 0)
                in0 = in_tensors[0] if in_tensors else None
                in0_id = id(in0) if in0 is not None else -1
                grad_active_v = (not self.respect_grad_mode) or bool(torch.is_grad_enabled())
                cg0 = False if (short == "detach" or not grad_active_v) else self._tensor_carries_grad.get(in0_id, False)
                tp0 = False if (short == "detach" or not grad_active_v) else self._tensor_trainable_param.get(in0_id, False)
                in0_is_causal = root_id in self._causal_mask_roots or (p_nid is not None and p_nid in self._causal_mask_nodes)
                if in0_id in self._mask_provenance:
                    in0_mprov = self._mask_provenance[in0_id]
                else:
                    in0_mprov = (
                        self._mask_provenance.get(root_id)
                        or (self._mask_node_provenance.get(p_nid) if p_nid is not None else None)
                    )
                in0_cfill = self._const_fill_val.get(in0_id, self._const_fill_val.get(root_id))
                in0_is_arange = in0_id in self._arange_roots or root_id in self._arange_roots
                in0_view_mut = bool(self._tensor_view_mutated.get(in0_id, False))
                in0_gqa_pend = self._gqa_expand_pending.get(in0_id)
                in0_gqa_src = self._gqa_source.get(in0_id)
                for ot in out_tensors:
                    oid = id(ot)
                    self._live_tensors.append(ot)
                    nb = torch_meter._tensor_nbytes(ot)
                    capped_nb = min(nb, base_max) if base_max else nb
                    self._tinfo[oid] = (root_id, p_nid, p_sid, capped_nb, is_p, is_min)
                    self._tensor_carries_grad[oid] = bool(cg0 and (ot.is_floating_point() or ot.is_complex()))
                    self._tensor_trainable_param[oid] = tp0

                    # Classify whether this view preserves the exact last-2 (row, col) axis mapping
                    preserves_last2 = False
                    if in0 is not None:
                        if short in ("alias", "detach", "contiguous"):
                            preserves_last2 = True
                        elif short == "unsqueeze" and in0.dim() >= 2 and ot.dim() == in0.dim() + 1:
                            udim = int(args[1]) if len(args) > 1 and isinstance(args[1], int) else 0
                            norm_u = udim % ot.dim()
                            preserves_last2 = norm_u <= ot.dim() - 3
                        elif short == "squeeze" and in0.dim() >= 2 and ot.dim() >= 2:
                            preserves_last2 = (
                                tuple(in0.shape[-2:]) == tuple(ot.shape[-2:])
                                and torch_meter._prod(in0.shape[:-2]) == torch_meter._prod(ot.shape[:-2])
                            )
                        elif short in ("expand", "broadcast_to") and in0.dim() >= 2 and ot.dim() >= 2:
                            preserves_last2 = tuple(in0.shape[-2:]) == tuple(ot.shape[-2:])
                        elif short in ("view", "reshape", "_unsafe_view") and in0.dim() >= 2 and ot.dim() >= 2:
                            preserves_last2 = (
                                tuple(in0.shape[-2:]) == tuple(ot.shape[-2:])
                                and torch_meter._prod(in0.shape[:-2]) == torch_meter._prod(ot.shape[:-2])
                            )

                    # Mask provenance is ALSO preserved by zero-start unit-step slices (e.g., mask[:T, :T])
                    preserves_mask_orient = preserves_last2
                    if not preserves_mask_orient and short == "slice" and in0 is not None and in0.dim() >= 2:
                        s_start = args[2] if len(args) > 2 else 0
                        s_step = args[4] if len(args) > 4 else 1
                        if s_start in (None, 0) and s_step in (None, 1):
                            preserves_mask_orient = True

                    self._tensor_view_mutated[oid] = in0_view_mut or (not preserves_last2)
                    if in0_is_causal and preserves_mask_orient:
                        self._causal_mask_roots.add(oid)
                    if in0_mprov is not None:
                        self._mask_provenance[oid] = dict(in0_mprov) if preserves_mask_orient else None
                    elif in0_id in self._mask_provenance:
                        self._mask_provenance[oid] = None
                    if in0_cfill is not None:
                        self._const_fill_val[oid] = in0_cfill
                    if in0_is_arange and short in ("unsqueeze", "squeeze", "view", "reshape", "_unsafe_view", "alias", "detach", "contiguous"):
                        self._arange_roots.add(oid)
                    # Track GQA head expansion through expand + reshape/view/transpose
                    if short == "expand" and in0 is not None and in0.dim() == ot.dim() and ot.dim() >= 4:
                        in_sh = tuple(int(s) for s in in0.shape)
                        out_sh = tuple(int(s) for s in ot.shape)
                        # Pattern A: (B, H_kv, 1, N, D) -> (B, H_kv, G, N, D)
                        if ot.dim() >= 5 and in_sh[-3] == 1 and out_sh[-3] > 1 and in_sh[-4] >= 1:
                            self._gqa_expand_pending[oid] = (in_sh[-4], out_sh[-3], ot.dim() - 3)
                        # Pattern B: MQA (B, 1, N, D) -> (B, G, N, D)
                        elif ot.dim() == 4 and in_sh[-3] == 1 and out_sh[-3] > 1:
                            self._gqa_expand_pending[oid] = (1, out_sh[-3], 1)
                    elif in0_gqa_pend is not None:
                        orig_h_kv, g_fac, exp_ax = in0_gqa_pend
                        if ot.dim() == 4 and int(ot.shape[-3]) == orig_h_kv * g_fac:
                            self._gqa_source[oid] = (orig_h_kv, g_fac, None)
                        else:
                            self._gqa_expand_pending[oid] = (orig_h_kv, g_fac, exp_ax)
                    if in0_gqa_src is not None:
                        self._gqa_source[oid] = in0_gqa_src
                    try:
                        if in_tensors and self._tensor_range.get(id(in_tensors[0])) is not None and ot.is_contiguous():
                            off_b = int(ot.storage_offset()) * int(ot.element_size())
                            end_b = min(base_max, off_b + nb) if base_max else (off_b + nb)
                            self._tensor_range[oid] = (off_b, end_b) if end_b >= off_b else None
                        else:
                            self._tensor_range[oid] = None
                        self._tensor_view_sig[oid] = (
                            int(ot.storage_offset()),
                            tuple(int(s) for s in ot.shape),
                            tuple(int(s) for s in ot.stride()),
                            int(ot.element_size()),
                        )
                    except Exception:
                        self._tensor_range[oid] = None
            return out

        self.n_kernels += 1
        flops_int = torch_meter._op_flops(fname, kind, args, kwargs, out)
        w_fwd = float(flops_int)
        if kind == "embedding" and len(in_tensors) >= 2:
            w_t, idx_t = in_tensors[0], in_tensors[1]
            emb_dim = int(w_t.shape[-1]) if w_t.dim() >= 2 else 1
            gathered_b = min(torch_meter._tensor_nbytes(w_t), int(idx_t.numel()) * emb_dim * int(w_t.element_size()))
            unfused_bytes = gathered_b + torch_meter._tensor_nbytes(idx_t) + sum(torch_meter._tensor_nbytes(t) for t in out_tensors)
            r0 = in_infos[0]
            in_infos = [(r0[0], r0[1], r0[2], gathered_b, r0[4], r0[5]), *in_infos[1:]]
        elif kind == "scatter_atomic" and in_tensors:
            out_primary = out_tensors[0] if out_tensors else None
            _, unfused_bytes, _, _ = torch_meter._scatter_domain_info(short, args, kwargs, in_tensors, out_primary)
        else:
            unfused_bytes = sum(torch_meter._tensor_nbytes(t) for t in in_tensors) + sum(torch_meter._tensor_nbytes(t) for t in out_tensors)

        r = self.rec.setdefault(fname, {"count": 0, "flops": 0, "bytes": 0})
        r["count"] += 1
        r["flops"] += int(flops_int)
        r["bytes"] += int(unfused_bytes)

        op_meta = self._collect_operand_attrs(in_tensors, in_infos)
        in_bytes_dedup: dict[int, int] = {}
        parent_ids: list[int] = []
        producer_sids: list[int] = []
        has_param = False
        any_act_input = False

        for root_id, p_nid, p_sid, nb, is_p, is_min in in_infos:
            in_bytes_dedup[root_id] = max(in_bytes_dedup.get(root_id, 0), nb)
            if p_nid is not None and p_nid not in parent_ids:
                parent_ids.append(p_nid)
            if p_sid is not None:
                producer_sids.append(p_sid)
            if is_p:
                has_param = True
            else:
                any_act_input = True

        # In-place mutation detection (including through views!)
        in_id_set = {id(t) for t in in_tensors}
        is_inplace = bool(
            (short.endswith("_") and not short.endswith("__"))
            or any(id(ot) in in_id_set for ot in out_tensors)
        )
        mut_root: int | None = None
        if is_inplace and in_infos:
            mut_root = in_infos[0][0]
            if (
                mut_root in self.model_input_roots
                or mut_root in self.param_root_ids
                or mut_root in self._buffer_root_ids
            ):
                self._mutated_external_roots.add(mut_root)
            for reader_nid in self._root_readers_since_write.get(mut_root, ()):
                if reader_nid not in parent_ids:
                    parent_ids.append(reader_nid)

        if kind == "pointwise" and producer_sids:
            sid = max(producer_sids)
        else:
            sid = self._new_stage(kind, serial_steps=1.0, bwd_ratio=2.0)

        self.stage_flops[sid] += w_fwd
        for idx_in, (root_id, _, p_sid, nb, _, _) in enumerate(in_infos):
            t_in = in_tensors[idx_in] if idx_in < len(in_tensors) else None
            b_rng = self._tensor_range.get(id(t_in)) if t_in is not None else None
            if kind == "embedding" and idx_in == 0:
                b_rng = None
            v_sig = self._tensor_view_sig.get(id(t_in)) if t_in is not None else None
            self._record_stage_read(sid, root_id, p_sid, nb, byte_range=b_rng, view_sig=v_sig)

        out_bytes = sum(torch_meter._tensor_nbytes(ot) for ot in out_tensors)
        q_in = sum(in_bytes_dedup.values())
        q_fwd = float(q_in + out_bytes)

        grad_active = (not self.respect_grad_mode) or bool(torch.is_grad_enabled())
        is_non_diff_creation = short in (
            "zeros_like", "ones_like", "full_like", "empty_like",
            "new_zeros", "new_ones", "new_empty", "new_full",
            "rand_like", "randn_like", "randint_like",
            "zeros", "ones", "full", "empty", "arange", "linspace", "eye",
        )
        eff_grad_active = bool(grad_active and not is_non_diff_creation)
        req_grad_in = bool(eff_grad_active and op_meta["any_act_carries_grad"])
        req_grad_param = bool(eff_grad_active and op_meta["has_trainable_param"])

        q_hk_fwd = q_fwd
        q_hk_bwd = q_fwd
        w_bwd_dx = w_fwd if req_grad_in else 0.0
        w_bwd_dw = w_fwd if req_grad_param else 0.0
        tau_fwd = 1.0
        tau_bwd = 1.0
        op_cg_eff = op_meta["operand_carries_grad"] if eff_grad_active else tuple(False for _ in op_meta["operand_carries_grad"])
        op_tp_eff = op_meta["operand_trainable_param"] if eff_grad_active else tuple(False for _ in op_meta["operand_trainable_param"])
        node_attrs: dict[str, Any] = {"grad_enabled": bool(grad_active)}
        if op_meta["input_root_id"] is not None:
            node_attrs["input_root_id"] = op_meta["input_root_id"]
            node_attrs["input_root_sig"] = op_meta["input_root_sig"]
        node_attrs["input_parents"] = op_meta["input_parents"]
        node_attrs["operand_view_mutated"] = op_meta["operand_view_mutated"]
        node_attrs["operand_is_param"] = op_meta["operand_is_param"]
        node_attrs["operand_is_buffer"] = op_meta["operand_is_buffer"]
        node_attrs["operand_carries_grad"] = op_cg_eff
        node_attrs["operand_trainable_param"] = op_tp_eff
        node_attrs["operand_is_diff_dtype"] = op_meta["operand_is_diff_dtype"]
        node_attrs["operand_dtypes"] = op_meta["operand_dtypes"]
        node_attrs["operand_bytes"] = op_meta["operand_bytes"]
        node_attrs["operand_root_ids"] = op_meta["operand_root_ids"]
        node_attrs["external_inputs"] = op_meta["external_inputs"]
        node_attrs["input_act_shapes"] = op_meta["input_act_shapes"]
        node_attrs["param_root_ids"] = op_meta["param_root_ids"]
        node_attrs["param_root_bytes"] = op_meta["param_root_bytes"]
        node_attrs["trainable_param_root_ids"] = op_meta["trainable_param_root_ids"] if eff_grad_active else ()
        node_attrs["trainable_param_root_bytes"] = op_meta["trainable_param_root_bytes"] if eff_grad_active else {}
        node_attrs["act_in_bytes"] = float(sum(nb for _, _, _, nb, is_p, _ in in_infos if not is_p))
        node_attrs["param_bytes"] = float(sum(nb for _, _, _, nb, is_p, _ in in_infos if is_p))
        node_attrs["out_bytes"] = float(out_bytes)
        node_attrs["primary_out_bytes"] = (
            float(torch_meter._tensor_nbytes(out_tensors[0])) if out_tensors else float(out_bytes)
        )
        node_attrs["eval_param_only"] = bool(has_param and not any_act_input)
        node_attrs["has_external_input"] = bool(op_meta["external_inputs"])
        node_attrs["in_shapes"] = tuple(tuple(int(s) for s in t.shape) for t in in_tensors[:4])
        if is_inplace:
            node_attrs["is_inplace"] = True
        if short == "_local_scalar_dense":
            node_attrs["is_host_sync"] = True
        if out_tensors:
            node_attrs["out_shape"] = tuple(int(s) for s in out_tensors[0].shape)
        node_attrs.update(_extract_layout_attrs(in_tensors, out_tensors))
        if any(t.is_complex() for t in in_tensors) or any(t.is_complex() for t in out_tensors):
            node_attrs["is_complex"] = True

        # Softmax axis metadata
        if "softmax" in short and in_tensors:
            sm_ndim = int(in_tensors[0].dim())
            sm_dim = kwargs.get("dim", args[1] if len(args) > 1 and isinstance(args[1], int) else -1)
            sm_axis = (int(sm_dim) % sm_ndim) if sm_ndim > 0 else 0
            node_attrs["softmax_dim"] = int(sm_dim)
            node_attrs["softmax_axis"] = int(sm_axis)
            node_attrs["softmax_ndim"] = sm_ndim
            node_attrs["is_last_dim"] = bool(sm_ndim > 0 and sm_axis == sm_ndim - 1)

        # Reduction / Norm axis metadata
        if short in (
            "sum", "mean", "amax", "amin", "prod", "var", "std", "var_mean", "std_mean",
            "norm", "linalg_vector_norm", "argmax", "argmin", "cumsum", "cumprod",
        ) and in_tensors:
            r_ndim = int(in_tensors[0].dim())
            dim_arg = kwargs.get("dim", args[1] if len(args) > 1 and isinstance(args[1], (int, tuple, list)) else None)
            if dim_arg is None or (isinstance(dim_arg, (tuple, list)) and len(dim_arg) == 0):
                r_dims = tuple(range(r_ndim))
            elif isinstance(dim_arg, int):
                r_dims = (int(dim_arg) % max(1, r_ndim),) if r_ndim > 0 else ()
            else:
                r_dims = tuple(sorted({int(d) % max(1, r_ndim) for d in dim_arg})) if r_ndim > 0 else ()
            node_attrs["reduce_dims"] = r_dims
            node_attrs["reduce_ndim"] = r_ndim
        elif short == "native_group_norm":
            if len(args) > 6 and isinstance(args[6], int):
                node_attrs["num_groups"] = int(args[6])
            elif "group" in kwargs:
                node_attrs["num_groups"] = int(kwargs["group"])
        elif short in ("native_layer_norm", "rms_norm"):
            nsh = kwargs.get("normalized_shape", args[1] if len(args) > 1 else ())
            if isinstance(nsh, (tuple, list)):
                node_attrs["normalized_shape_len"] = len(nsh)
                node_attrs["normalized_shape"] = tuple(int(d) for d in nsh)
            elif isinstance(nsh, int):
                node_attrs["normalized_shape_len"] = 1
                node_attrs["normalized_shape"] = (int(nsh),)
        elif short == "native_batch_norm":
            bn_tr = bool(args[5]) if len(args) > 5 else bool(kwargs.get("training", False))
            node_attrs["bn_training"] = bn_tr
            bn_w_t = args[1] if len(args) > 1 and torch.is_tensor(args[1]) else None
            bn_b_t = args[2] if len(args) > 2 and torch.is_tensor(args[2]) else None
            bn_rm_t = args[3] if len(args) > 3 and torch.is_tensor(args[3]) else None
            bn_rv_t = args[4] if len(args) > 4 and torch.is_tensor(args[4]) else None
            node_attrs["bn_has_weight"] = bool(bn_w_t is not None)
            node_attrs["bn_has_bias"] = bool(bn_b_t is not None)
            node_attrs["bn_weight_requires_grad"] = bool(
                eff_grad_active and bn_w_t is not None and self._tensor_trainable_param.get(id(bn_w_t), False)
            )
            node_attrs["bn_bias_requires_grad"] = bool(
                eff_grad_active and bn_b_t is not None and self._tensor_trainable_param.get(id(bn_b_t), False)
            )
            node_attrs["bn_running_mean_bytes"] = int(torch_meter._tensor_nbytes(bn_rm_t)) if bn_rm_t is not None else 0
            node_attrs["bn_running_var_bytes"] = int(torch_meter._tensor_nbytes(bn_rv_t)) if bn_rv_t is not None else 0
            if bn_rv_t is not None:
                node_attrs["bn_running_shape"] = tuple(int(s) for s in bn_rv_t.shape)
            elif bn_rm_t is not None:
                node_attrs["bn_running_shape"] = tuple(int(s) for s in bn_rm_t.shape)
            if len(out_tensors) >= 3:
                node_attrs["bn_stats_shape"] = tuple(int(s) for s in out_tensors[1].shape)
                node_attrs["bn_save_stats_bytes"] = int(
                    torch_meter._tensor_nbytes(out_tensors[1]) + torch_meter._tensor_nbytes(out_tensors[2])
                )
            elif in_tensors and in_tensors[0].dim() >= 2:
                c_bn = int(in_tensors[0].shape[1])
                node_attrs["bn_stats_shape"] = (c_bn,)
                node_attrs["bn_save_stats_bytes"] = int(2 * c_bn * 4)
        elif short in ("native_dropout", "_fused_dropout"):
            dp_val = kwargs.get("p", args[1] if len(args) > 1 and isinstance(args[1], (int, float)) else 0.0)
            dp_tr = bool(kwargs.get("train", args[2] if len(args) > 2 and isinstance(args[2], bool) else True))
            node_attrs["dropout_p"] = float(dp_val)
            node_attrs["dropout_train"] = dp_tr
            if len(out_tensors) >= 2:
                node_attrs["dropout_mask_shape"] = tuple(int(s) for s in out_tensors[1].shape)
                node_attrs["dropout_mask_bytes"] = int(torch_meter._tensor_nbytes(out_tensors[1]))
            elif in_tensors:
                node_attrs["dropout_mask_shape"] = tuple(int(s) for s in in_tensors[0].shape)
                node_attrs["dropout_mask_bytes"] = int(in_tensors[0].numel())

        # FFT metadata (`_fft_r2c`, `_fft_c2r`, `_fft_c2c`)
        if short in ("_fft_r2c", "_fft_c2r", "_fft_c2c") and in_tensors:
            dim_raw = kwargs.get("dim", args[1] if len(args) > 1 else (-1,))
            if isinstance(dim_raw, int):
                f_dims = (int(dim_raw),)
            elif isinstance(dim_raw, (tuple, list)):
                f_dims = tuple(int(d) for d in dim_raw)
            else:
                f_dims = (-1,)
            norm_raw = kwargs.get("normalization", args[2] if len(args) > 2 else 0)
            norm_map = {0: "backward", 1: "ortho", 2: "forward"}
            if isinstance(norm_raw, int):
                f_norm = norm_map.get(norm_raw, "backward")
            else:
                f_norm = str(norm_raw or "backward")
            in0_f = in_tensors[0]
            sig_sz = [int(in0_f.shape[d % max(1, in0_f.dim())]) for d in f_dims] if in0_f.dim() > 0 else []
            if short == "_fft_r2c":
                f_onesided = bool(args[3]) if len(args) > 3 and isinstance(args[3], bool) else True
            elif short == "_fft_c2r":
                f_onesided = True
                c2r_last = kwargs.get("last_dim_size", args[3] if len(args) > 3 else None)
                if isinstance(c2r_last, int) and sig_sz:
                    sig_sz[-1] = int(c2r_last)
            else:
                f_onesided = False
            node_attrs["fft_direction"] = "r2c" if short == "_fft_r2c" else ("c2r" if short == "_fft_c2r" else "c2c")
            if short == "_fft_c2c":
                node_attrs["fft_forward"] = bool(args[3]) if len(args) > 3 and isinstance(args[3], bool) else bool(kwargs.get("forward", True))
            node_attrs["fft_dims"] = f_dims
            node_attrs["fft_ndim"] = len(f_dims)
            node_attrs["fft_norm"] = f_norm
            node_attrs["fft_onesided"] = f_onesided
            node_attrs["fft_signal_sizes"] = tuple(sig_sz)
            node_attrs["fft_last_dim_even"] = bool(sig_sz[-1] % 2 == 0) if sig_sz else True

        # Upsample / resample metadata
        if "upsample" in short:
            if "nearest_exact" in short:
                u_mode = "nearest-exact"
            elif "nearest" in short:
                u_mode = "nearest"
            elif "bicubic" in short:
                u_mode = "bicubic"
            elif "trilinear" in short:
                u_mode = "trilinear"
            elif "bilinear" in short:
                u_mode = "bilinear"
            elif "linear" in short:
                u_mode = "linear"
            else:
                u_mode = "nearest"
            u_ndim = 3 if "3d" in short else (1 if "1d" in short else 2)
            node_attrs["upsample_mode"] = u_mode
            node_attrs["upsample_ndim"] = u_ndim
            if in_tensors and in_tensors[0].dim() >= 3:
                node_attrs["upsample_in_spatial"] = tuple(int(s) for s in in_tensors[0].shape[2:])
            if out_tensors and out_tensors[0].dim() >= 3:
                node_attrs["upsample_out_spatial"] = tuple(int(s) for s in out_tensors[0].shape[2:])
            if "align_corners" in kwargs:
                node_attrs["align_corners"] = bool(kwargs["align_corners"])
            elif len(args) > 2 and isinstance(args[2], bool):
                node_attrs["align_corners"] = bool(args[2])

        # Record captured Python scalar arguments, operand positions, alpha, and rounding_mode (#72 #5!)
        node_attrs["n_tensor_inputs"] = len(in_tensors)
        pos_scalars: list[tuple[int, float | int]] = []
        scalar_args: list[float | int] = []
        for pos_i, a_item in enumerate(args):
            if isinstance(a_item, (int, float)) and not isinstance(a_item, bool):
                scalar_args.append(a_item)
                pos_scalars.append((pos_i, a_item))
        for k_item, v_item in kwargs.items():
            if k_item in ("alpha", "beta", "value", "other", "min", "max", "diagonal") and isinstance(v_item, (int, float)) and not isinstance(v_item, bool):
                scalar_args.append(v_item)
                if k_item == "alpha":
                    node_attrs["kw_alpha"] = float(v_item)
                elif k_item == "beta":
                    node_attrs["kw_beta"] = float(v_item)
        rm_val = kwargs.get("rounding_mode")
        if rm_val is None and short in ("div", "divide"):
            for a_item in args[2:]:
                if isinstance(a_item, str):
                    rm_val = a_item
                    break
        if rm_val is not None:
            node_attrs["rounding_mode"] = str(rm_val)
        if pos_scalars:
            node_attrs["pos_scalar_idx"] = int(pos_scalars[0][0])
            node_attrs["pos_scalar_val"] = float(pos_scalars[0][1])
            if short in ("addmm", "baddbmm"):
                # Positional `(input, mat1, mat2, beta, alpha)` fallback if passed positionally
                for pos_i, p_val in pos_scalars:
                    if pos_i == 3 and "kw_beta" not in node_attrs:
                        node_attrs["kw_beta"] = float(p_val)
                    elif pos_i == 4 and "kw_alpha" not in node_attrs:
                        node_attrs["kw_alpha"] = float(p_val)
        if scalar_args:
            node_attrs["scalar_args"] = tuple(scalar_args)
            if short in ("mul", "div", "true_divide", "add", "sub", "rsub") and len(in_tensors) == 1 and pos_scalars:
                node_attrs["scalar_val"] = float(pos_scalars[0][1])
        elif short in ("mul", "div", "true_divide", "add", "sub", "rsub") and len(in_tensors) == 2:
            for t_pos, t_s in enumerate(in_tensors):
                if t_s.ndim == 0 and id(t_s) in self._const_fill_val:
                    sv_c = float(self._const_fill_val[id(t_s)])
                    node_attrs["scalar_val"] = sv_c
                    node_attrs["scalar_args"] = (sv_c,)
                    node_attrs["const_tensor_pos"] = int(t_pos)
                    node_attrs["const_tensor_val"] = sv_c
                    break

        # Track constant-fill tensors and structured triangular mask provenance (orientation, diagonal, polarity, fill)
        def _is_neginf_val(v: Any) -> bool:
            if isinstance(v, bool) or not isinstance(v, (int, float)):
                return False
            return float(v) == float("-inf")

        def _get_mprov(t_obj: Any, info_t: tuple[Any, ...] | None = None) -> dict[str, Any] | None:
            if not torch.is_tensor(t_obj):
                return None
            tid_m = id(t_obj)
            if tid_m in self._mask_provenance:
                return self._mask_provenance[tid_m]
            if info_t is not None:
                if info_t[0] in self._mask_provenance:
                    return self._mask_provenance[info_t[0]]
                if info_t[1] is not None:
                    return self._mask_node_provenance.get(info_t[1])
            return None

        out_cfill: Any = None
        if short in ("ones", "ones_like"):
            out_cfill = 1.0
        elif short in ("zeros", "zeros_like"):
            out_cfill = 0.0
        elif short in ("full", "full_like"):
            fv = kwargs.get("fill_value", args[1] if len(args) > 1 else None)
            if isinstance(fv, (int, float, bool)):
                out_cfill = float(fv) if not isinstance(fv, bool) else (1.0 if fv else 0.0)
        elif short == "scalar_tensor":
            fv = args[0] if args else None
            if isinstance(fv, (int, float, bool)):
                out_cfill = float(fv) if not isinstance(fv, bool) else (1.0 if fv else 0.0)
        elif short in ("to", "_to_copy", "type_as", "clone") and in_tensors:
            in0_fv = self._const_fill_val.get(id(in_tensors[0]))
            if in0_fv is not None:
                out_cfill = in0_fv

        out_mprov: dict[str, Any] | None = None
        is_tri_mask_op = short in ("triu", "tril", "triu_", "tril_")
        if is_tri_mask_op:
            diag = int(kwargs.get("diagonal", args[1] if len(args) > 1 and isinstance(args[1], int) else 0))
            base_v = self._const_fill_val.get(id(in_tensors[0])) if in_tensors else None
            if short in ("triu", "triu_"):
                if diag == 1 and _is_neginf_val(base_v):
                    out_mprov = {"kind": "upper_strict_neginf", "diag": 1, "base_fill": float(base_v)}
                elif diag == 1 and base_v is not None and base_v != 0:
                    out_mprov = {"kind": "upper_strict", "diag": 1, "base_fill": base_v}
                else:
                    out_mprov = {"kind": "triu", "diag": diag, "base_fill": base_v}
            else:
                if diag == 0 and base_v is not None and base_v != 0:
                    out_mprov = {"kind": "lower_incl", "diag": 0, "base_fill": base_v}
                else:
                    out_mprov = {"kind": "tril", "diag": diag, "base_fill": base_v}
        elif short in ("lt", "le", "gt", "ge") and len(in_tensors) >= 2:
            a0_ar = id(in_tensors[0]) in self._arange_roots or in_infos[0][0] in self._arange_roots
            a1_ar = id(in_tensors[1]) in self._arange_roots or in_infos[1][0] in self._arange_roots
            if a0_ar and a1_ar and in_tensors[0].dim() >= 2 and in_tensors[1].dim() >= 2:
                sh0, sh1 = in_tensors[0].shape, in_tensors[1].shape
                row_vs_col = int(sh0[-1]) == 1 and int(sh1[-2]) == 1
                col_vs_row = int(sh0[-2]) == 1 and int(sh1[-1]) == 1
                if row_vs_col:
                    kmap = {"lt": ("upper_strict", 1), "ge": ("lower_incl", 0), "gt": ("lower_strict", -1), "le": ("upper_incl", 0)}
                    mk, md = kmap[short]
                    out_mprov = {"kind": mk, "diag": md, "base_fill": 1.0}
                    is_tri_mask_op = True
                elif col_vs_row:
                    kmap = {"gt": ("upper_strict", 1), "le": ("lower_incl", 0), "lt": ("lower_strict", -1), "ge": ("upper_incl", 0)}
                    mk, md = kmap[short]
                    out_mprov = {"kind": mk, "diag": md, "base_fill": 1.0}
                    is_tri_mask_op = True
        elif short in ("logical_not", "bitwise_not") and in_tensors:
            mp0 = _get_mprov(in_tensors[0], in_infos[0])
            if mp0 is not None:
                flip_map = {
                    "upper_strict": ("lower_incl", 0),
                    "lower_incl": ("upper_strict", 1),
                    "upper_incl": ("lower_strict", -1),
                    "lower_strict": ("upper_incl", 0),
                }
                if mp0.get("kind") in flip_map:
                    fk, fd = flip_map[mp0["kind"]]
                    out_mprov = {"kind": fk, "diag": fd, "base_fill": 1.0}
        elif short in ("eq", "ne") and len(in_tensors) == 1:
            mp0 = _get_mprov(in_tensors[0], in_infos[0])
            cmp_val = args[1] if len(args) > 1 else None
            if (
                mp0 is not None
                and mp0.get("base_fill") in (1, 1.0, True)
                and isinstance(cmp_val, (bool, int, float))
                and cmp_val in (False, True, 0, 1, 0.0, 1.0)
            ):
                is_zero = (cmp_val is False) or (cmp_val == 0)
                is_one = (cmp_val is True) or (cmp_val == 1)
                want_flip = (short == "eq" and is_zero) or (short == "ne" and is_one)
                want_keep = (short == "eq" and is_one) or (short == "ne" and is_zero)
                if want_flip:
                    flip_map = {"upper_strict": ("lower_incl", 0), "lower_incl": ("upper_strict", 1)}
                    if mp0.get("kind") in flip_map:
                        fk, fd = flip_map[mp0["kind"]]
                        out_mprov = {"kind": fk, "diag": fd, "base_fill": 1.0}
                elif want_keep:
                    out_mprov = dict(mp0)
        elif short in ("to", "_to_copy", "type_as", "clone") and in_tensors:
            mp0 = _get_mprov(in_tensors[0], in_infos[0])
            if mp0 is not None:
                out_mprov = dict(mp0)

        if out_mprov is not None:
            node_attrs["mask_provenance"] = dict(out_mprov)
            if out_mprov.get("kind") in ("upper_strict", "upper_strict_neginf"):
                node_attrs["is_triangular_mask"] = True

        # Verify exact causal mask polarity, exact spatial shape match (no [1,N]->[N,N] broadcast!), & exact -inf fill
        is_verified_causal_op = False
        if short in ("masked_fill", "masked_fill_") and len(args) >= 3 and torch.is_tensor(args[0]) and torch.is_tensor(args[1]):
            scores_t, mask_t = args[0], args[1]
            mp_m = _get_mprov(mask_t, in_infos[1] if len(in_infos) > 1 else None)
            fv = args[2]
            if torch.is_tensor(fv):
                fv = self._const_fill_val.get(id(fv))
            if isinstance(fv, (int, float, bool)):
                node_attrs["mask_fill_val"] = fv
            shape_ok = (
                scores_t.dim() >= 2
                and mask_t.dim() >= 2
                and tuple(int(s) for s in mask_t.shape[-2:]) == tuple(int(s) for s in scores_t.shape[-2:])
            )
            if shape_ok and mp_m is not None and mp_m.get("kind") == "upper_strict" and _is_neginf_val(fv):
                is_verified_causal_op = True
        elif short == "where" and len(args) >= 3 and torch.is_tensor(args[0]):
            cond_t = args[0]
            mp_c = _get_mprov(cond_t, in_infos[0] if in_infos else None)
            x_v = self._const_fill_val.get(id(args[1])) if torch.is_tensor(args[1]) else args[1]
            y_v = self._const_fill_val.get(id(args[2])) if torch.is_tensor(args[2]) else args[2]
            if isinstance(y_v, (int, float, bool)):
                node_attrs["mask_fill_val"] = y_v
                node_attrs["mask_fill_branch"] = "false"
            elif isinstance(x_v, (int, float, bool)):
                node_attrs["mask_fill_val"] = x_v
                node_attrs["mask_fill_branch"] = "true"
            if mp_c is not None and cond_t.dim() >= 2:
                cond_rc = tuple(int(s) for s in cond_t.shape[-2:])
                if (
                    mp_c.get("kind") == "lower_incl"
                    and _is_neginf_val(y_v)
                    and torch.is_tensor(args[1])
                    and args[1].dim() >= 2
                    and tuple(int(s) for s in args[1].shape[-2:]) == cond_rc
                ) or (
                    mp_c.get("kind") == "upper_strict"
                    and _is_neginf_val(x_v)
                    and torch.is_tensor(args[2])
                    and args[2].dim() >= 2
                    and tuple(int(s) for s in args[2].shape[-2:]) == cond_rc
                ):
                    is_verified_causal_op = True
        elif short == "add" and len(in_tensors) >= 2:
            t_a, t_b = in_tensors[0], in_tensors[1]
            add_shape_ok = (
                t_a.dim() >= 2
                and t_b.dim() >= 2
                and tuple(int(s) for s in t_a.shape[-2:]) == tuple(int(s) for s in t_b.shape[-2:])
            )
            if add_shape_ok:
                for idx_i, t_in in enumerate(in_tensors[:2]):
                    mp_a = _get_mprov(t_in, in_infos[idx_i])
                    if mp_a is not None and mp_a.get("kind") == "upper_strict_neginf":
                        is_verified_causal_op = True
                        break
        if is_verified_causal_op:
            node_attrs["is_verified_causal_mask_op"] = True
            node_attrs["has_triangular_mask_input"] = True

        # Strict GQA expansion tracking: ONLY contiguous block-repeat (never arbitrary index_select or non-MQA repeat!)
        gqa_emitted_src: tuple[int, int] | None = None
        if short in ("clone", "contiguous", "_to_copy", "copy_") and in_tensors:
            pend = self._gqa_expand_pending.get(id(in_tensors[0]))
            if pend is not None:
                gqa_emitted_src = (pend[0], pend[1])
                node_attrs["gqa_expand_clone"] = {"h_kv": pend[0], "gqa_group": pend[1]}
        elif short == "repeat_interleave" and in_tensors and out_tensors:
            t_in0, t_out0 = in_tensors[0], out_tensors[0]
            if t_in0.dim() >= 4 and t_out0.dim() >= 4:
                in_h = int(t_in0.shape[-3])
                out_h = int(t_out0.shape[-3])
                if in_h > 0 and out_h > in_h and out_h % in_h == 0:
                    gqa_emitted_src = (in_h, out_h // in_h)
                    node_attrs["gqa_expand_clone"] = {"h_kv": in_h, "gqa_group": out_h // in_h}
        elif short == "repeat" and in_tensors and out_tensors:
            # repeat() is contiguous block-repeat ONLY for MQA (`in_h == 1`), not interleaved `in_h > 1`
            t_in0, t_out0 = in_tensors[0], out_tensors[0]
            if t_in0.dim() >= 4 and t_out0.dim() >= 4 and int(t_in0.shape[-3]) == 1 and int(t_out0.shape[-3]) > 1:
                out_h = int(t_out0.shape[-3])
                gqa_emitted_src = (1, out_h)
                node_attrs["gqa_expand_clone"] = {"h_kv": 1, "gqa_group": out_h}
        elif short == "index_select" and len(in_tensors) >= 2 and out_tensors:
            t_in0, idx_t, t_out0 = in_tensors[0], in_tensors[1], out_tensors[0]
            sel_dim = int(args[1]) if len(args) > 1 and isinstance(args[1], int) else -999
            norm_sel_dim = (sel_dim % t_in0.dim()) if t_in0.dim() > 0 else -1
            if (
                t_in0.dim() >= 4
                and t_out0.dim() >= 4
                and norm_sel_dim == t_in0.dim() - 3
                and idx_t.device.type != "meta"
                and not getattr(idx_t, "_is_fake_tensor", False)
            ):
                in_h = int(t_in0.shape[-3])
                out_h = int(t_out0.shape[-3])
                if in_h > 0 and out_h > in_h and out_h % in_h == 0:
                    g_fac = out_h // in_h
                    try:
                        expected_idx = [h for h in range(in_h) for _ in range(g_fac)]
                        if idx_t.dim() == 1 and idx_t.tolist() == expected_idx:
                            gqa_emitted_src = (in_h, g_fac)
                            node_attrs["gqa_expand_clone"] = {"h_kv": in_h, "gqa_group": g_fac}
                    except Exception:
                        pass

        if kind == "sdpa" and len(in_tensors) >= 2:
            qt, kt = in_tensors[0], in_tensors[1]
            vt = in_tensors[2] if len(in_tensors) >= 3 else kt
            b_h = torch_meter._prod(qt.shape[:-2]) if qt.dim() >= 2 else 1
            kv_tot = torch_meter._prod(kt.shape[:-2]) if kt.dim() >= 2 else b_h
            n_q, d_qk = int(qt.shape[-2]), int(qt.shape[-1])
            n_kv = int(kt.shape[-2])
            d_v = int(vt.shape[-1]) if vt.dim() >= 1 else d_qk
            h_q = int(qt.shape[-3]) if qt.dim() >= 4 else int(b_h)
            h_kv = int(kt.shape[-3]) if kt.dim() >= 4 else (int(kv_tot) if kt.dim() >= 3 else int(h_q))
            bsz_sdpa = torch_meter._prod(qt.shape[:-3]) if qt.dim() >= 4 else 1
            attn_mask_t = kwargs.get("attn_mask", kwargs.get("attn_bias"))
            if attn_mask_t is None and len(args) > 3 and torch.is_tensor(args[3]):
                attn_mask_t = args[3]
            has_attn_mask = attn_mask_t is not None
            attn_mask_bytes = torch_meter._tensor_nbytes(attn_mask_t) if torch.is_tensor(attn_mask_t) else 0
            is_causal = bool(kwargs.get("is_causal", False))
            if not is_causal:
                for a_pos in (5, 4, 6):
                    if len(args) > a_pos and isinstance(args[a_pos], bool):
                        is_causal = args[a_pos]
                        break
            dropout_p = float(kwargs.get("dropout_p", 0.0))
            if dropout_p == 0.0:
                for a_pos in (4, 3):
                    if len(args) > a_pos and isinstance(args[a_pos], float):
                        dropout_p = float(args[a_pos])
                        break
            scale_val = kwargs.get("scale", None)
            attn_mask_is_float = bool(torch.is_tensor(attn_mask_t) and attn_mask_t.is_floating_point())
            attn_mask_is_bool = bool(torch.is_tensor(attn_mask_t) and attn_mask_t.dtype == torch.bool)
            attn_mask_cg = bool(
                eff_grad_active
                and attn_mask_is_float
                and torch.is_tensor(attn_mask_t)
                and self._tensor_carries_grad.get(id(attn_mask_t), False)
            )
            node_attrs.update(
                {
                    "batch": int(bsz_sdpa),
                    "b_heads": int(b_h),
                    "kv_heads_total": int(kv_tot),
                    "h_q": h_q,
                    "h_kv": h_kv,
                    "n_q": n_q,
                    "n_kv": n_kv,
                    "d_head": d_qk,
                    "d_qk": d_qk,
                    "d_v": d_v,
                    "has_attn_mask": has_attn_mask,
                    "attn_mask_bytes": int(attn_mask_bytes),
                    "attn_mask_is_float": attn_mask_is_float,
                    "attn_mask_is_bool": attn_mask_is_bool,
                    "attn_mask_carries_grad": attn_mask_cg,
                    "attn_mask_shape": tuple(int(s) for s in attn_mask_t.shape) if torch.is_tensor(attn_mask_t) else (),
                    "q_carries_grad": bool(op_cg_eff[0]) if len(op_cg_eff) >= 1 else False,
                    "k_carries_grad": bool(op_cg_eff[1]) if len(op_cg_eff) >= 2 else False,
                    "v_carries_grad": bool(op_cg_eff[2]) if len(op_cg_eff) >= 3 else False,
                    "is_causal": is_causal,
                    "dropout_p": dropout_p,
                    "scale": float(scale_val) if scale_val is not None else None,
                }
            )
            if op_meta["gqa_hits"]:
                k_hits = [h for h in op_meta["gqa_hits"] if h[0] == 1]
                v_hits = [h for h in op_meta["gqa_hits"] if h[0] == 2]
                if k_hits and v_hits and k_hits[0][1] == v_hits[0][1] and k_hits[0][2] == v_hits[0][2]:
                    node_attrs["inferred_h_kv"] = k_hits[0][1]
                    node_attrs["gqa_group_inferred"] = k_hits[0][2]
                    node_attrs["gqa_expand_node_ids"] = sorted(
                        {h[3] for h in (*k_hits, *v_hits) if h[3] is not None}
                    )
            w_bwd_dx = 2.5 * w_fwd if req_grad_in else 0.0
            w_bwd_dw = 0.0
            q_hk_fwd = _hong_kung_sdpa_io(b_h, n_q, n_kv, d_qk, self.b_elem, q_fwd, self.sm_sram_bytes, is_causal)
            q_hk_bwd = 2.5 * q_hk_fwd if req_grad_in else q_fwd
        elif kind == "gemm" and len(in_tensors) >= 2:
            t0, t1 = in_tensors[-2], in_tensors[-1]
            if short == "linear":
                x, w = in_tensors[0], in_tensors[1]
                m = x.numel() // max(1, x.shape[-1])
                k = int(x.shape[-1])
                n = int(w.shape[0])
                batch = 1
                node_attrs["has_bias"] = len(in_tensors) >= 3
                node_attrs["is_linear"] = True
            elif short in ("bmm", "baddbmm") and t0.dim() >= 3 and t1.dim() >= 3:
                batch, m, k = int(t0.shape[0]), int(t0.shape[1]), int(t0.shape[2])
                n = int(t1.shape[2])
            elif t0.dim() >= 2 and t1.dim() >= 2:
                batch = 1
                m, k = int(t0.numel() // max(1, t0.shape[-1])), int(t0.shape[-1])
                n = int(t1.shape[-1])
            else:
                batch, m, k, n = 1, 1, 1, 1
            node_attrs.update({"batch": batch, "m": m, "k": k, "n": n})
            if short == "linear":
                node_attrs["is_linear"] = True
            elif short in ("addmm", "baddbmm"):
                node_attrs["is_linear"] = bool(in_infos[-2][4] or in_infos[-1][4])
                node_attrs["has_bias"] = len(in_tensors) >= 3
            elif has_param:
                node_attrs["is_linear"] = True
            if op_meta["gqa_hits"]:
                kv_hits = [h for h in op_meta["gqa_hits"] if h[0] >= 1]
                if kv_hits:
                    node_attrs["inferred_h_kv"] = min(h[1] for h in kv_hits)
                    node_attrs["gqa_group_inferred"] = max(h[2] for h in kv_hits)
                    node_attrs["gqa_expand_node_ids"] = sorted({h[3] for h in kv_hits if h[3] is not None})
            q_hk_fwd = _hong_kung_gemm_io(m, n, k, batch, self.b_elem, q_fwd, self.sm_sram_bytes)
            q_hk_bwd = (q_hk_fwd if req_grad_in else 0.0) + (q_hk_fwd if req_grad_param else 0.0)
            w_gemm_only = float(2 * batch * m * n * k)
            if short == "linear":
                act_grad = eff_grad_active and self._tensor_carries_grad.get(id(in_tensors[0]), False)
                w_grad = eff_grad_active and self._tensor_trainable_param.get(id(in_tensors[1]), in_infos[1][0] in self._param_requires_grad)
                b_grad = eff_grad_active and len(in_tensors) >= 3 and self._tensor_trainable_param.get(
                    id(in_tensors[2]), in_infos[2][0] in self._param_requires_grad
                )
                node_attrs["weight_requires_grad"] = bool(w_grad)
                node_attrs["bias_requires_grad"] = bool(b_grad)
                node_attrs["weight_bytes"] = int(in_infos[1][3]) if in_infos[1][4] else 0
                node_attrs["bias_bytes"] = int(in_infos[2][3]) if (len(in_infos) >= 3 and in_infos[2][4]) else 0
                node_attrs["bias_shape"] = tuple(int(s) for s in in_tensors[2].shape) if (len(in_infos) >= 3 and in_infos[2][4]) else ()
                node_attrs["weight_root_id"] = int(in_infos[1][0]) if in_infos[1][4] else None
                node_attrs["bias_root_id"] = int(in_infos[2][0]) if (len(in_infos) >= 3 and in_infos[2][4]) else None
                w_bwd_dx = w_gemm_only if act_grad else 0.0
                w_bwd_dw = (w_gemm_only if w_grad else 0.0) + (float(batch * m * n) if b_grad else 0.0)
            elif short in ("addmm", "baddbmm"):
                bias_t = in_tensors[0] if len(in_tensors) >= 3 else None
                t0_is_p = bool(in_infos[-2][4])
                t1_is_p = bool(in_infos[-1][4])
                t0_p_grad = eff_grad_active and t0_is_p and self._tensor_trainable_param.get(id(t0), in_infos[-2][0] in self._param_requires_grad)
                t1_p_grad = eff_grad_active and t1_is_p and self._tensor_trainable_param.get(id(t1), in_infos[-1][0] in self._param_requires_grad)
                t0_a_grad = eff_grad_active and (not t0_is_p) and self._tensor_carries_grad.get(id(t0), False)
                t1_a_grad = eff_grad_active and (not t1_is_p) and self._tensor_carries_grad.get(id(t1), False)
                b_p_grad = bool(
                    eff_grad_active
                    and bias_t is not None
                    and in_infos[0][4]
                    and self._tensor_trainable_param.get(id(bias_t), in_infos[0][0] in self._param_requires_grad)
                )
                b_a_grad = bool(
                    eff_grad_active
                    and bias_t is not None
                    and (not in_infos[0][4])
                    and self._tensor_carries_grad.get(id(bias_t), False)
                )
                node_attrs["weight_requires_grad"] = bool(t0_p_grad or t1_p_grad)
                node_attrs["bias_requires_grad"] = bool(b_p_grad)
                node_attrs["bias_carries_grad"] = bool(b_a_grad)
                node_attrs["weight_bytes"] = int((in_infos[-2][3] if t0_is_p else 0) + (in_infos[-1][3] if t1_is_p else 0))
                node_attrs["bias_bytes"] = int(in_infos[0][3]) if bias_t is not None else 0
                node_attrs["bias_shape"] = tuple(int(s) for s in bias_t.shape) if bias_t is not None else ()
                node_attrs["bias_root_id"] = int(in_infos[0][0]) if (bias_t is not None and in_infos[0][4]) else None
                node_attrs["act_gemm_operands"] = (not t0_is_p, not t1_is_p)
                node_attrs["act_gemm_carries_grad"] = (bool(t0_a_grad), bool(t1_a_grad))
                n_act_g = int(t0_a_grad) + int(t1_a_grad)
                n_prm_g = int(t0_p_grad) + int(t1_p_grad)
                w_bwd_dx = float(n_act_g) * w_gemm_only
                w_bwd_dw = float(n_prm_g) * w_gemm_only + (float(batch * m * n) if b_p_grad else 0.0)
                q_hk_bwd = float(n_act_g + n_prm_g) * q_hk_fwd if (n_act_g + n_prm_g) > 0 else q_fwd
            elif short in ("bmm", "mm", "matmul"):
                t0_is_p = bool(in_infos[-2][4])
                t1_is_p = bool(in_infos[-1][4])
                t0_p_grad = eff_grad_active and t0_is_p and self._tensor_trainable_param.get(id(t0), in_infos[-2][0] in self._param_requires_grad)
                t1_p_grad = eff_grad_active and t1_is_p and self._tensor_trainable_param.get(id(t1), in_infos[-1][0] in self._param_requires_grad)
                t0_a_grad = eff_grad_active and (not t0_is_p) and self._tensor_carries_grad.get(id(t0), False)
                t1_a_grad = eff_grad_active and (not t1_is_p) and self._tensor_carries_grad.get(id(t1), False)
                node_attrs["weight_requires_grad"] = bool(t0_p_grad or t1_p_grad)
                node_attrs["bias_requires_grad"] = False
                node_attrs["weight_bytes"] = int((in_infos[-2][3] if t0_is_p else 0) + (in_infos[-1][3] if t1_is_p else 0))
                node_attrs["act_gemm_operands"] = (not t0_is_p, not t1_is_p)
                node_attrs["act_gemm_carries_grad"] = (bool(t0_a_grad), bool(t1_a_grad))
                if not req_grad_param:
                    n_grad_ops = int(t0_a_grad) + int(t1_a_grad)
                    grad_mult = float(n_grad_ops) if n_grad_ops > 0 else (1.0 if req_grad_in else 0.0)
                    w_bwd_dx = grad_mult * w_gemm_only if req_grad_in else 0.0
                    w_bwd_dw = 0.0
                    q_hk_bwd = grad_mult * q_hk_fwd if req_grad_in else q_fwd
                else:
                    n_act_g = int(t0_a_grad) + int(t1_a_grad)
                    n_prm_g = int(t0_p_grad) + int(t1_p_grad)
                    w_bwd_dx = float(n_act_g) * w_gemm_only
                    w_bwd_dw = float(n_prm_g) * w_gemm_only
                    q_hk_bwd = float(n_act_g + n_prm_g) * q_hk_fwd if (n_act_g + n_prm_g) > 0 else q_fwd
        elif kind == "conv" and len(in_tensors) >= 2:
            q_hk_bwd = (q_fwd if req_grad_in else 0.0) + (q_fwd if req_grad_param else 0.0)
            x, w = in_tensors[0], in_tensors[1]
            ot = out_tensors[0] if out_tensors else None
            if x.dim() >= 3 and w.dim() == x.dim() and ot is not None and ot.dim() == x.dim():
                sp_ndim = x.dim() - 2

                def _norm_sp(val: Any, default_v: int) -> tuple[int, ...]:
                    if isinstance(val, int):
                        return (int(val),) * sp_ndim
                    if isinstance(val, (tuple, list)):
                        if len(val) >= sp_ndim:
                            return tuple(int(val[i]) for i in range(sp_ndim))
                        if len(val) == 1:
                            return (int(val[0]),) * sp_ndim
                    return (default_v,) * sp_ndim

                transposed = bool(
                    kwargs.get("transposed", args[6] if len(args) > 6 and isinstance(args[6], bool) else ("transpose" in short))
                )
                stride_t = _norm_sp(kwargs.get("stride", args[3] if len(args) > 3 else 1), 1)
                pad_t = _norm_sp(kwargs.get("padding", args[4] if len(args) > 4 else 0), 0)
                dil_t = _norm_sp(kwargs.get("dilation", args[5] if len(args) > 5 else 1), 1)
                c_in_v = int(x.shape[1])
                c_out_v = int(ot.shape[1])
                if "groups" in kwargs:
                    groups_int = max(1, int(kwargs["groups"]))
                elif len(args) > 8 and isinstance(args[8], int):
                    groups_int = max(1, int(args[8]))
                elif transposed:
                    groups_int = max(1, c_out_v // max(1, int(w.shape[1])))
                else:
                    groups_int = max(1, c_in_v // max(1, int(w.shape[1])))
                k_sizes = tuple(int(k_d) for k_d in w.shape[2:])
                is_dw = bool(
                    (not transposed)
                    and groups_int > 1
                    and groups_int == c_in_v
                    and (c_out_v % max(1, c_in_v) == 0)
                    and int(w.shape[1]) == 1
                )
                is_pw_1x1 = bool(
                    (not transposed)
                    and groups_int == 1
                    and all(k_d == 1 for k_d in k_sizes)
                    and all(s_d == 1 for s_d in stride_t)
                    and all(p_d == 0 for p_d in pad_t)
                )
                conv_attrs: dict[str, Any] = {
                    "batch": int(x.shape[0]),
                    "c_in": c_in_v,
                    "c_out": c_out_v,
                    "spatial_ndim": sp_ndim,
                    "kernel_size": k_sizes,
                    "stride": stride_t,
                    "padding": pad_t,
                    "dilation": dil_t,
                    "transposed": transposed,
                    "groups": groups_int,
                    "is_depthwise": is_dw,
                    "is_pointwise_1x1": is_pw_1x1,
                }
                if sp_ndim == 2:
                    conv_attrs.update(
                        {
                            "kh": k_sizes[0],
                            "kw": k_sizes[1],
                            "h_out": int(ot.shape[2]),
                            "w_out": int(ot.shape[3]),
                            "stride_h": stride_t[0],
                            "stride_w": stride_t[1],
                            "padding_h": pad_t[0],
                            "padding_w": pad_t[1],
                            "dilation_h": dil_t[0],
                            "dilation_w": dil_t[1],
                        }
                    )
                elif sp_ndim == 1:
                    conv_attrs.update(
                        {
                            "kh": 1,
                            "kw": k_sizes[0],
                            "h_out": 1,
                            "w_out": int(ot.shape[2]),
                            "stride_h": 1,
                            "stride_w": stride_t[0],
                            "padding_h": 0,
                            "padding_w": pad_t[0],
                            "dilation_h": 1,
                            "dilation_w": dil_t[0],
                        }
                    )
                elif sp_ndim == 3:
                    conv_attrs.update(
                        {
                            "kd": k_sizes[0],
                            "kh": k_sizes[1],
                            "kw": k_sizes[2],
                            "d_out": int(ot.shape[2]),
                            "h_out": int(ot.shape[3]),
                            "w_out": int(ot.shape[4]),
                            "stride_h": stride_t[1],
                            "stride_w": stride_t[2],
                            "dilation_h": dil_t[1],
                            "dilation_w": dil_t[2],
                        }
                    )
                node_attrs.update(conv_attrs)
            w_grad_c = bool(
                eff_grad_active
                and in_infos[1][4]
                and self._tensor_trainable_param.get(id(in_tensors[1]), in_infos[1][0] in self._param_requires_grad)
            )
            b_grad_c = bool(
                eff_grad_active
                and len(in_tensors) >= 3
                and in_infos[2][4]
                and self._tensor_trainable_param.get(id(in_tensors[2]), in_infos[2][0] in self._param_requires_grad)
            )
            node_attrs["weight_requires_grad"] = w_grad_c
            node_attrs["bias_requires_grad"] = b_grad_c
            node_attrs["weight_bytes"] = int(in_infos[1][3]) if in_infos[1][4] else 0
            node_attrs["bias_bytes"] = int(in_infos[2][3]) if (len(in_infos) >= 3 and in_infos[2][4]) else 0
            node_attrs["bias_shape"] = tuple(int(s) for s in in_tensors[2].shape) if (len(in_tensors) >= 3 and in_infos[2][4]) else ()
            if (not w_grad_c) and b_grad_c:
                w_bwd_dw = float(out_tensors[0].numel()) if out_tensors else 0.0
        elif kind == "reduce":
            w_bwd_dx = 1.5 * w_fwd if req_grad_in else 0.0
            w_bwd_dw = (0.5 * w_fwd) if req_grad_param else 0.0
        elif kind == "linalg_decomp" and in_tensors and in_tensors[0].dim() >= 2:
            p_dim = min(int(in_tensors[0].shape[-2]), int(in_tensors[0].shape[-1]))
            self.linalg_panel_steps += p_dim
            tau_fwd = 1.0
            tau_bwd = 1.0
            node_attrs["matrix_rank_min"] = p_dim
            node_attrs["panel_serial_steps"] = p_dim
            node_attrs["matrix_shape"] = (int(in_tensors[0].shape[-2]), int(in_tensors[0].shape[-1]))
        elif kind == "scatter_atomic" and in_tensors:
            out_primary = out_tensors[0] if out_tensors else None
            n_upd, unf_b, is_accum, (src_rows, dst_rows) = torch_meter._scatter_domain_info(
                short, args, kwargs, in_tensors, out_primary
            )
            q_fwd = float(unf_b)
            q_hk_fwd = q_fwd
            q_hk_bwd = q_fwd
            w_bwd_dx = float(n_upd) if (req_grad_in and is_accum) else 0.0
            w_bwd_dw = 0.0
            node_attrs["atomic_fan_in"] = float(src_rows) / float(max(1, dst_rows))
            node_attrs["src_rows"] = int(src_rows)
            node_attrs["dst_rows"] = int(dst_rows)
            node_attrs["is_accumulating_rmw"] = bool(is_accum)
        elif kind == "pointwise":
            w_bwd_dx = w_fwd if req_grad_in else 0.0
            w_bwd_dw = 0.0

        act_save = float(sum(nb for _, _, _, nb, is_p, _ in in_infos if not is_p))
        param_in_b = float(sum(nb for _, _, _, nb, is_p, _ in in_infos if is_p))
        q_bwd_store = float(out_bytes) * (2.0 if req_grad_in else 1.0) + act_save + (param_in_b if req_grad_param else 0.0)
        q_bwd_remat = float(out_bytes) * (2.0 if req_grad_in else 1.0) + (param_in_b if req_grad_param else 0.0)

        nid = len(self.nodes)
        for idx_in, (root_id, _, _, _, _, _) in enumerate(in_infos):
            if not (is_inplace and idx_in == 0):
                self._root_readers_since_write.setdefault(root_id, []).append(nid)
        if out_mprov is not None:
            self._mask_node_provenance[nid] = dict(out_mprov)
            if out_mprov.get("kind") in ("upper_strict", "upper_strict_neginf"):
                self._causal_mask_nodes.add(nid)

        self.nodes.append(
            OpNode(
                id=nid,
                name=short,
                kind=kind,
                W_fwd=w_fwd,
                W_bwd_dx=w_bwd_dx,
                W_bwd_dw=w_bwd_dw,
                Q_fwd=q_fwd,
                Q_bwd_store=q_bwd_store,
                Q_bwd_remat=q_bwd_remat,
                Q_hk_fwd=q_hk_fwd,
                Q_hk_bwd=q_hk_bwd,
                act_save_bytes=act_save,
                remat_flops=w_fwd,
                tau_fwd=tau_fwd,
                tau_bwd=tau_bwd if (req_grad_in or req_grad_param) else 0.0,
                parents=tuple(sorted(parent_ids)),
                requires_grad_in=req_grad_in,
                requires_grad_param=req_grad_param,
                attrs=node_attrs,
            )
        )

        out_carries_grad = bool(eff_grad_active and (req_grad_in or req_grad_param))
        if is_inplace and mut_root is not None:
            self._root_latest_writer[mut_root] = (nid, sid)
            self._root_readers_since_write[mut_root] = []
        for ot in out_tensors:
            oid = id(ot)
            self._live_tensors.append(ot)
            nb_o = torch_meter._tensor_nbytes(ot)
            ot_cg = bool(out_carries_grad and (ot.is_floating_point() or ot.is_complex()))
            if is_inplace and mut_root is not None and (oid in in_id_set or len(out_tensors) == 1):
                prev_info = self._tinfo.get(oid)
                is_p_prev = prev_info[4] if prev_info is not None else False
                is_min_prev = prev_info[5] if prev_info is not None else False
                self._tinfo[oid] = (mut_root, nid, sid, nb_o, is_p_prev, is_min_prev)
                self._tensor_carries_grad[oid] = ot_cg
            else:
                self._tinfo[oid] = (oid, nid, sid, nb_o, False, False)
                self._tensor_range[oid] = (0, nb_o)
                self._root_bytes[oid] = nb_o
                self._root_latest_writer[oid] = (nid, sid)
                self._root_readers_since_write[oid] = []
                self._tensor_carries_grad[oid] = ot_cg
                self._tensor_trainable_param[oid] = False
                try:
                    self._tensor_view_sig[oid] = (
                        0,
                        tuple(int(s) for s in ot.shape),
                        tuple(int(s) for s in ot.stride()),
                        int(ot.element_size()),
                    )
                except Exception:
                    self._tensor_view_sig[oid] = (0, tuple(int(s) for s in ot.shape), (), int(ot.element_size()))
            if out_mprov is not None:
                self._mask_provenance[oid] = dict(out_mprov)
                if out_mprov.get("kind") in ("upper_strict", "upper_strict_neginf"):
                    self._causal_mask_roots.add(oid)
            if out_cfill is not None:
                self._const_fill_val[oid] = out_cfill
            if short == "arange":
                if len(args) == 1:
                    ar_start, ar_step = kwargs.get("start", 0), kwargs.get("step", 1)
                elif len(args) == 2:
                    ar_start, ar_step = args[0], kwargs.get("step", 1)
                elif len(args) >= 3:
                    ar_start, ar_step = args[0], args[2]
                else:
                    ar_start, ar_step = kwargs.get("start", 0), kwargs.get("step", 1)
                if (
                    isinstance(ar_start, (int, float))
                    and not isinstance(ar_start, bool)
                    and ar_start == 0
                    and isinstance(ar_step, (int, float))
                    and not isinstance(ar_step, bool)
                    and ar_step == 1
                ):
                    self._arange_roots.add(oid)
            if gqa_emitted_src is not None:
                self._gqa_source[oid] = (gqa_emitted_src[0], gqa_emitted_src[1], nid)
        return out


def dag_from_torch_module(
    model: torch.nn.Module,
    example_input: Any,
    dtype: Any = torch.float32,
    gpu: GPU | None = None,
    input_requires_grad: bool | Sequence[bool] = False,
    custom_ops: Any = None,
    custom_modules: Any = None,
    enable_custom_ops: bool = True,
    eval_mode: bool = True,
    enable_grad: bool | None = None,
) -> ComputeDAG:
    """Build exact forward + reverse-mode AD DAG from a traceable PyTorch nn.Module on meta/FakeTensor."""
    if isinstance(input_requires_grad, (tuple, list)):
        if not all(isinstance(v, bool) for v in input_requires_grad):
            raise ValueError(f"input_requires_grad sequence elements must be bool, got {input_requires_grad!r}")
        explicit_tuple_flags: list[bool] | None = [bool(v) for v in input_requires_grad]
    elif isinstance(input_requires_grad, bool):
        explicit_tuple_flags = None
    else:
        raise ValueError(f"input_requires_grad must be a bool or sequence of bool, got {input_requires_grad!r}")

    g = gpu or GPU_PRESETS["rtx5090_measured"]
    target_dtype = torch_meter._parse_dtype(dtype)
    b_elem = dtype_bytes(target_dtype)

    # Whole-module integer traces are semantically invalid: every realistic module mixes
    # GEMMs with float-only ops (LayerNorm/mean, softmax, silu, SDPA), which raise inside
    # the dispatch tracer and historically produced empty zero-op DAG reports. Fail fast
    # with an actionable message instead of a silently-wrong zero report.
    if not (bool(target_dtype.is_floating_point) or bool(target_dtype.is_complex)):
        raise ValueError(
            f"dtype {dtype!r} cannot trace whole modules: reductions/softmax/norm ops require floating-point "
            f"inputs and the trace would abort mid-module. Model quantized GEMM compute with --dtype fp8 "
            f"(FP8/INT8 tensor-core rate, 1 B operands), --dtype w4a16/w8a16 (weight-only quant, FP16 trace), "
            f"or the LLM flow (--llm ... --quant w4a16|fp8|int8) for exact per-layer quant accounting."
        )

    m_trace = cast_module_for_meta(model, target_dtype, training=(not eval_mode))

    hbm_fast_bytes = max(float(g.sram_bytes), float(g.sm_sram_bytes))
    respect_gm = bool(enable_grad is True)
    orig_tensors = list(torch_meter._iter_tensors(example_input))
    any_explicit_rg = any(bool(t.requires_grad) for t in orig_tensors)
    if explicit_tuple_flags is not None:
        explicit_grad_flags: list[bool] | None = explicit_tuple_flags
        grad_policy = "per_tensor_requires_grad"
        use_enable_grad = bool(
            enable_grad is True or (enable_grad is None and (not eval_mode or any(explicit_tuple_flags)))
        )
    elif respect_gm and any_explicit_rg:
        explicit_grad_flags = [bool(t.requires_grad) for t in orig_tensors]
        grad_policy = "per_tensor_requires_grad"
        use_enable_grad = bool(enable_grad is True or (enable_grad is None and not eval_mode))
    else:
        explicit_grad_flags = None
        grad_policy = "all_float_inputs" if input_requires_grad else "params_only"
        use_enable_grad = bool(enable_grad is True or (enable_grad is None and not eval_mode))
    apply_in_grad = bool(use_enable_grad or explicit_grad_flags is not None)

    meter = _DAGTraceMeter(
        sm_sram_bytes=hbm_fast_bytes,
        b_elem=b_elem,
        input_requires_grad=input_requires_grad,
        respect_grad_mode=respect_gm,
    )
    meter.input_grad_policy = grad_policy
    p_bytes = meter.register_params(m_trace)

    err = None
    out_val = None
    with meta_trace_guards(target_dtype), intercept_custom_ops(
        m_trace, custom_ops=custom_ops, custom_modules=custom_modules, enabled=enable_custom_ops
    ):
        with FakeTensorMode(allow_non_fake_inputs=True):
            pos_in, kw_in = materialize_meta_inputs(example_input, target_dtype)
            meter.register_model_inputs(
                (pos_in, kw_in),
                explicit_grad_flags=explicit_grad_flags,
                apply_tensor_grad=apply_in_grad,
            )
            grad_ctx = torch.enable_grad() if use_enable_grad else torch.no_grad()
            with bind_active_tracer(meter), meter, grad_ctx:
                try:
                    out_val = m_trace(*pos_in, **kw_in)
                except Exception as exc:
                    err = repr(exc)[:240]

        if out_val is None and err is not None:
            meter = _DAGTraceMeter(
                sm_sram_bytes=hbm_fast_bytes,
                b_elem=b_elem,
                input_requires_grad=input_requires_grad,
                respect_grad_mode=respect_gm,
            )
            meter.input_grad_policy = grad_policy
            p_bytes = meter.register_params(m_trace)
            retry_apply_grad = bool(
                apply_in_grad and not (explicit_grad_flags is None and "leaf Variable" in str(err))
            )
            err = None
            pos_m, kw_m = materialize_meta_inputs(example_input, target_dtype)
            meter.register_model_inputs(
                (pos_m, kw_m),
                explicit_grad_flags=explicit_grad_flags,
                apply_tensor_grad=retry_apply_grad,
            )
            grad_ctx = torch.enable_grad() if use_enable_grad else torch.no_grad()
            with bind_active_tracer(meter), meter, grad_ctx:
                try:
                    out_val = m_trace(*pos_m, **kw_m)
                except Exception as exc:
                    err = repr(exc)[:240]

    out_bytes = meter.finalize_outputs(out_val)
    in_bytes = float(sum(meter.ext_inputs_bytes.values())) if meter.nodes else 0.0
    dt_str = str(target_dtype).replace("torch.", "")
    trace_warnings: list[str] = []
    if "_local_scalar_dense" in meter.host_sync_ops or "item_scalar" in meter.dynamic_ops_used:
        trace_warnings.append(
            "Host-sync scalar extraction (_local_scalar_dense / .item()) encountered during trace; "
            "data-dependent control flow was specialized to the single taken branch."
        )
    if any(k in meter.dynamic_ops_used for k in ("nonzero", "nonzero_numpy", "bool_mask_index")):
        trace_warnings.append(
            "Data-dependent dynamic shape op (nonzero/bool mask indexing) encountered during trace; "
            "output sizes depend on DynamicTracePolicy."
        )
    return ComputeDAG(
        name=model.__class__.__name__,
        nodes=meter.nodes,
        dtype=dt_str,
        param_bytes=p_bytes if meter.nodes else 0.0,
        input_bytes=in_bytes,
        output_bytes=out_bytes if meter.nodes else 0.0,
        notes={
            "n_view_ops": meter.n_views,
            "trace_error": err,
            "eval_mode": bool(eval_mode),
            "enable_grad": bool(use_enable_grad),
            "input_grad_policy": meter.input_grad_policy,
            "output_node_ids": list(meter.output_node_ids),
            "diff_output_node_ids": list(meter.diff_output_node_ids),
            "mutated_external_node_ids": list(meter.mutated_external_node_ids),
            "model_outputs": list(meter.model_outputs),
            "host_sync_ops": dict(meter.host_sync_ops),
            "warnings": trace_warnings,
            "custom_ops_used": dict(meter.custom_ops_used),
            "auto_inferred_ops": dict(meter.auto_inferred_ops),
            "dynamic_ops_used": dict(meter.dynamic_ops_used),
            "stage_summary": meter.build_stage_summary(),
        },
    )


def dag_from_op(op_name: str, gpu: GPU | None = None, **kw: Any) -> ComputeDAG:
    """Build exact symbolic AD DAG for canonical analytical operators."""
    g = gpu or GPU_PRESETS["rtx5090_measured"]
    hbm_fast_bytes = max(float(g.sram_bytes), float(g.sm_sram_bytes))
    key = op_name.lower().strip()
    dt = kw.get("dtype", "bf16")
    b_elem = dtype_bytes(dt)

    if key == "gemm":
        B = int(kw.get("B", 1))
        M = int(kw.get("M", 1024))
        N = int(kw.get("N", 1024))
        K = int(kw.get("K", 1024))
        req_in = bool(kw.get("input_requires_grad", True))
        req_p = bool(kw.get("requires_grad_param", True))
        w = float(2 * B * M * N * K)
        q_comp = float((B * M * K + K * N + B * M * N) * b_elem)
        q_hk = _hong_kung_gemm_io(M, N, K, B, b_elem, q_comp, hbm_fast_bytes)
        act_b = float(B * M * K * b_elem)
        node = OpNode(
            0, "gemm", "gemm",
            W_fwd=w,
            W_bwd_dx=w if req_in else 0.0,
            W_bwd_dw=w if req_p else 0.0,
            Q_fwd=q_comp,
            Q_bwd_store=q_comp + float(B * M * N * b_elem),
            Q_bwd_remat=q_comp + float(B * M * N * b_elem),
            Q_hk_fwd=q_hk,
            Q_hk_bwd=(q_hk if req_in else 0.0) + (q_hk if req_p else 0.0),
            act_save_bytes=act_b,
            remat_flops=w,
            tau_fwd=1.0,
            tau_bwd=1.0 if (req_in or req_p) else 0.0,
            parents=(),
            requires_grad_in=req_in,
            requires_grad_param=req_p,
        )
        return ComputeDAG(f"gemm_{B}x{M}x{N}x{K}", [node], dtype=str(dt), param_bytes=K * N * b_elem,
                          input_bytes=B * M * K * b_elem, output_bytes=B * M * N * b_elem)

    if key == "sdpa":
        B = int(kw.get("B", 1))
        H = int(kw.get("H", 8))
        N = int(kw.get("N", 1024))
        D = int(kw.get("D", 64))
        causal = bool(kw.get("causal", False))
        w = float((2 if causal else 4) * B * H * N * N * D)
        q_comp = float(4 * B * H * N * D * b_elem)
        q_hk = _hong_kung_sdpa_io(H * B, N, N, D, b_elem, q_comp, hbm_fast_bytes, causal)
        node = OpNode(
            0, "sdpa", "sdpa",
            W_fwd=w,
            W_bwd_dx=2.5 * w,
            W_bwd_dw=0.0,
            Q_fwd=q_comp,
            Q_bwd_store=2.5 * q_comp,
            Q_bwd_remat=2.5 * q_comp,
            Q_hk_fwd=q_hk,
            Q_hk_bwd=2.5 * q_hk,
            act_save_bytes=float(3 * B * H * N * D * b_elem),
            remat_flops=w,
            tau_fwd=1.0,
            tau_bwd=1.0,
            parents=(),
            requires_grad_in=True,
            requires_grad_param=False,
        )
        return ComputeDAG(f"sdpa_B{B}_H{H}_N{N}_D{D}", [node], dtype=str(dt), param_bytes=0.0,
                          input_bytes=3 * B * H * N * D * b_elem, output_bytes=B * H * N * D * b_elem)

    if key == "recurrent_wm":
        d_model = int(kw.get("d_model", 160))
        d_ff = int(kw.get("d_ff", 320))
        k_m = int(kw.get("k_m", 16))
        k_e = int(kw.get("k_e", 8))
        ctx_len = int(kw.get("ctx_len", 6))
        T = int(kw.get("T", 8))
        k_grad = int(kw.get("k_grad", min(T, 2)))
        k_warm = max(0, T - k_grad)
        horizon = int(kw.get("horizon", 4))
        B = int(kw.get("B", 1))
        dt = kw.get("dtype", "fp32")
        b_elem = dtype_bytes(dt)

        n_seq = k_m + k_e + ctx_len
        step_dyn_per_tok = float(2 * (2 * (4 * d_model * d_model + 2 * d_model * d_ff) + 4 * k_m * d_model))
        core_per_tok = float(2 * (8 * d_model * d_model + 4 * d_model * d_ff) + 2 * 4 * n_seq * d_model)
        w_step = float(B * (ctx_len * step_dyn_per_tok + n_seq * core_per_tok))
        w_roll = float(B * step_dyn_per_tok)
        param_bytes = float(1_038_251 * b_elem)
        act_bytes = float(B * n_seq * d_model * b_elem)
        q_step = act_bytes * 2.0 + (param_bytes if T == 1 else 0.0)

        nodes: list[OpNode] = []
        prev: tuple[int, ...] = ()
        for t in range(T):
            is_grad_step = t >= k_warm
            nid = len(nodes)
            nodes.append(
                OpNode(
                    nid, f"infer_step_{t}", "recurrent_step",
                    W_fwd=w_step,
                    W_bwd_dx=w_step if is_grad_step else 0.0,
                    W_bwd_dw=w_step if is_grad_step else 0.0,
                    Q_fwd=q_step + (param_bytes if nid == 0 else 0.0),
                    Q_bwd_store=(act_bytes * 2.0 + param_bytes * 0.25) if is_grad_step else 0.0,
                    Q_bwd_remat=(act_bytes * 1.0 + param_bytes * 0.25) if is_grad_step else 0.0,
                    act_save_bytes=act_bytes if is_grad_step else 0.0,
                    remat_flops=w_step if is_grad_step else 0.0,
                    tau_fwd=6.0,
                    tau_bwd=6.0 if is_grad_step else 0.0,
                    parents=prev,
                    requires_grad_in=is_grad_step,
                    requires_grad_param=is_grad_step,
                )
            )
            prev = (nid,)
        for h in range(horizon):
            nid = len(nodes)
            nodes.append(
                OpNode(
                    nid, f"rollout_{h}", "recurrent_rollout",
                    W_fwd=w_roll,
                    W_bwd_dx=w_roll,
                    W_bwd_dw=w_roll,
                    Q_fwd=float(B * 2 * 16 * b_elem),
                    Q_bwd_store=float(B * 4 * 16 * b_elem + param_bytes * 0.1),
                    Q_bwd_remat=float(B * 4 * 16 * b_elem + param_bytes * 0.1),
                    act_save_bytes=float(B * 16 * b_elem),
                    remat_flops=w_roll,
                    tau_fwd=4.0,
                    tau_bwd=4.0,
                    parents=prev,
                    requires_grad_in=True,
                    requires_grad_param=True,
                )
            )
            prev = (nid,)
        return ComputeDAG(
            f"RecurrentWM_T{T}_kgrad{k_grad}_H{horizon}",
            nodes,
            dtype=str(dt),
            param_bytes=param_bytes,
            input_bytes=float(B * ctx_len * 16 * b_elem),
            output_bytes=float(B * horizon * 16 * b_elem),
            notes={"k_warm": k_warm, "k_grad": k_grad, "T": T, "horizon": horizon},
        )

    if key in ("nsi", "nsi_complex", "mg_nsi"):
        C = int(kw.get("C", 32))
        H = int(kw.get("H", 256))
        W_dim = int(kw.get("W", 256))
        K = int(kw.get("K", 5))
        fused = int(kw.get("fused_steps", 1))
        B = int(kw.get("B", 1))
        N = H * W_dim
        passes = math.ceil(K / max(1, fused))
        w_pass = float(B * 40 * C * N * min(fused, K))
        q_pass = float(B * (2 * C * N + 9 * C * N) * b_elem)
        if key == "mg_nsi":
            hc, wc = _coarse_grid_size(H, W_dim)
            if hc * wc > 0:
                w_pass += float(B * 13 * C * N * min(fused, K))
        nodes = []
        prev = ()
        for p in range(passes):
            nid = len(nodes)
            nodes.append(
                OpNode(
                    nid, f"{key}_pass_{p}", "local_prop",
                    W_fwd=w_pass,
                    W_bwd_dx=w_pass,
                    W_bwd_dw=w_pass,
                    Q_fwd=q_pass,
                    Q_bwd_store=1.8 * q_pass,
                    Q_bwd_remat=1.2 * q_pass,
                    act_save_bytes=float(B * 2 * C * N * b_elem),
                    remat_flops=w_pass,
                    tau_fwd=1.0,
                    tau_bwd=1.0,
                    parents=prev,
                )
            )
            prev = (nid,)
        return ComputeDAG(
            f"{key}_C{C}_{H}x{W_dim}_K{K}_fuse{fused}",
            nodes,
            dtype=str(dt),
            param_bytes=float(9 * C * b_elem),
            input_bytes=float(B * C * N * b_elem),
            output_bytes=float(B * C * N * b_elem),
        )

    raise ValueError(f"Unsupported op_name={op_name!r}")


def _longest_chain(nodes: list[OpNode], weights: list[float]) -> float:
    if not nodes:
        return 0.0
    dp = [0.0] * len(nodes)
    for i, node in enumerate(nodes):
        best_p = max((dp[p] for p in node.parents if 0 <= p < i), default=0.0)
        dp[i] = best_p + weights[i]
    return max(dp) if dp else 0.0


def evaluate_dag_bounds(dag: ComputeDAG, device: GPU, phase: str = "train_store") -> dict[str, Any]:
    """Compute exact DAG critical-path and hardware lower bounds for forward / backward / train."""
    f_eff = float(device.peak_flops(dag.dtype))
    bw = float(device.BW)
    tau_g = float(device.tau_graph)
    tau_e = float(device.eager_tau)
    nodes = dag.nodes

    # Forward totals & critical path
    w_fwd_tot = sum(n.W_fwd for n in nodes)
    q_fwd_stage_tot = sum(n.Q_fwd for n in nodes)
    q_fwd_compulsory = dag.input_bytes + dag.output_bytes + min(dag.param_bytes, q_fwd_stage_tot)
    q_fwd_hk_excess = sum(max(0.0, n.Q_hk_fwd - n.Q_fwd) for n in nodes)
    q_fwd_hk_max_op = max((n.Q_hk_fwd for n in nodes if n.Q_hk_fwd > n.Q_fwd), default=0.0)
    q_fwd_hk_tot = max(q_fwd_compulsory + q_fwd_hk_excess, q_fwd_hk_max_op)
    q_fwd_min_io = max(q_fwd_compulsory, q_fwd_hk_tot)
    s_fwd_crit = _longest_chain(nodes, [n.tau_fwd for n in nodes])
    t_fwd_abs = max(w_fwd_tot / f_eff, q_fwd_min_io / bw, s_fwd_crit * tau_g)
    t_fwd_stage = sum(max(n.W_fwd / f_eff, max(n.Q_fwd, n.Q_hk_fwd) / bw, n.tau_fwd * tau_g) for n in nodes) if nodes else 0.0
    t_fwd_eager = t_fwd_stage + len(nodes) * tau_e

    # Backward: split dX (on serial chain) vs dW (branches in parallel off dX chain, only trailing step adds at most 1*tau if on critical tail)
    # Build reverse DAG dependency order for dX
    children_map: dict[int, list[int]] = {i: [] for i in range(len(nodes))}
    for n in nodes:
        for p in n.parents:
            if 0 <= p < len(nodes):
                children_map[p].append(n.id)

    dp_bwd_dx = [0.0] * len(nodes)
    for i in range(len(nodes) - 1, -1, -1):
        n = nodes[i]
        dx_step = n.tau_bwd if n.requires_grad_in else 0.0
        best_child = max((dp_bwd_dx[c] for c in children_map[i]), default=0.0)
        dp_bwd_dx[i] = best_child + dx_step
    s_bwd_crit_dx = max(dp_bwd_dx) if dp_bwd_dx else 0.0
    # Wait at most 1 tail kernel if last parameter op uses dW off the earliest activation
    any_dw = any(n.W_bwd_dw > 0 for n in nodes)
    s_bwd_crit = max(s_bwd_crit_dx, (s_fwd_crit * 0.0 + (1.0 if any_dw else 0.0)))

    w_bwd_tot = sum(n.W_bwd_dx + n.W_bwd_dw for n in nodes)
    q_bwd_store_tot = sum(n.Q_bwd_store for n in nodes)
    q_bwd_hk_excess_store = sum(max(0.0, n.Q_hk_bwd - n.Q_bwd_store) for n in nodes)
    q_bwd_hk_excess_remat = sum(max(0.0, n.Q_hk_bwd - n.Q_bwd_remat) for n in nodes)
    q_bwd_hk_max_op = max((n.Q_hk_bwd for n in nodes if n.Q_hk_bwd > n.Q_bwd_store), default=0.0)

    # Optimal rematerialization: per node pay min(2 * act_save / BW, remat_flops / F_eff)
    t_ckpt_extra = 0.0
    w_bwd_remat_tot = w_bwd_tot
    q_bwd_remat_tot = sum(n.Q_bwd_remat for n in nodes)
    remat_nodes = 0
    for n in nodes:
        cost_store = (2.0 * n.act_save_bytes) / bw
        cost_remat = n.remat_flops / f_eff
        if n.act_save_bytes > 0 and n.remat_flops > 0 and (n.requires_grad_in or n.requires_grad_param):
            if cost_remat < cost_store:
                t_ckpt_extra += cost_remat
                w_bwd_remat_tot += n.remat_flops
                remat_nodes += 1
            else:
                t_ckpt_extra += cost_store

    if phase == "forward":
        w_sel, q_sel, q_min_sel, s_sel = w_fwd_tot, q_fwd_stage_tot, q_fwd_min_io, s_fwd_crit
        q_comp_only = q_fwd_compulsory
        t_stage_sel = t_fwd_stage
    elif phase == "train_remat":
        w_sel = w_fwd_tot + w_bwd_remat_tot
        q_sel = q_fwd_stage_tot + q_bwd_remat_tot
        q_train_comp_remat = (
            q_fwd_compulsory
            + dag.output_bytes
            + dag.param_bytes
            + (dag.input_bytes if any(n.requires_grad_in for n in nodes) else 0.0)
        )
        q_min_sel = max(q_train_comp_remat, q_fwd_min_io + dag.param_bytes + q_bwd_hk_excess_remat, q_bwd_hk_max_op)
        q_comp_only = q_train_comp_remat
        s_sel = s_fwd_crit + s_bwd_crit
        t_stage_sel = t_fwd_stage + t_ckpt_extra + sum(
            max((n.W_bwd_dx + n.W_bwd_dw) / f_eff, n.Q_bwd_remat / bw, (n.tau_bwd if (n.requires_grad_in or n.requires_grad_param) else 0.0) * tau_g)
            for n in nodes
        )
    else:  # train_store (default)
        w_sel = w_fwd_tot + w_bwd_tot
        q_sel = q_fwd_stage_tot + q_bwd_store_tot
        q_train_comp_store = 2.0 * dag.input_bytes + 2.0 * dag.param_bytes + 2.0 * dag.output_bytes
        q_min_sel = max(q_train_comp_store, q_fwd_min_io + dag.param_bytes + q_bwd_hk_excess_store, q_bwd_hk_max_op)
        q_comp_only = q_train_comp_store
        s_sel = s_fwd_crit + s_bwd_crit
        t_stage_sel = t_fwd_stage + sum(
            max((n.W_bwd_dx + n.W_bwd_dw) / f_eff, max(n.Q_bwd_store, n.Q_hk_bwd) / bw, (n.tau_bwd if (n.requires_grad_in or n.requires_grad_param) else 0.0) * tau_g)
            for n in nodes
        )

    # Check Hong-Kung dominant term vs compulsory I/O
    q_hk_phase = q_fwd_hk_tot if phase == "forward" else q_min_sel
    t_comp_abs = w_sel / f_eff
    t_mem_abs = q_comp_only / bw
    t_hk_abs = q_hk_phase / bw
    t_ser_abs = s_sel * tau_g
    t_abs_floor = max(t_comp_abs, t_mem_abs, t_hk_abs, t_ser_abs)
    t_stage_floor = max(t_stage_sel, t_abs_floor)

    reg_parts = {
        "compute": t_comp_abs,
        "memory": t_mem_abs,
        "serial": t_ser_abs,
    }
    if t_hk_abs > t_mem_abs * 1.01:
        reg_parts["sram_io"] = t_hk_abs
    binding = max(reg_parts.items(), key=lambda kv: kv[1])[0]

    return {
        "name": dag.name,
        "device": device.name,
        "dtype": dag.dtype,
        "phase": phase,
        "n_nodes": len(nodes),
        "n_views": int(dag.notes.get("n_view_ops", 0)),
        "W_fwd_GFLOP": w_fwd_tot / 1e9,
        "W_bwd_GFLOP": w_bwd_tot / 1e9,
        "W_tot_GFLOP": w_sel / 1e9,
        "Q_min_io_MB": q_min_sel / 1e6,
        "Q_stage_MB": q_sel / 1e6,
        "Q_hk_MB": q_hk_phase / 1e6,
        "S_crit_fwd": s_fwd_crit,
        "S_crit_bwd": s_bwd_crit,
        "S_crit_tot": s_sel,
        "T_abs_floor_us": t_abs_floor * 1e6,
        "T_stage_floor_us": t_stage_floor * 1e6,
        "T_fwd_abs_us": t_fwd_abs * 1e6,
        "T_fwd_stage_us": t_fwd_stage * 1e6,
        "T_eager_us": t_fwd_eager * 1e6,
        "bwd_to_fwd_flops_ratio": (w_bwd_tot / w_fwd_tot) if w_fwd_tot > 0 else 0.0,
        "remat_preferred_nodes": remat_nodes,
        "max_throughput_hz": (1.0 / t_abs_floor) if t_abs_floor > 0 else float("inf"),
        "stage_throughput_hz": (1.0 / t_stage_floor) if t_stage_floor > 0 else float("inf"),
        "binding": binding,
    }
