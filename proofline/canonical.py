"""
canonical -- Implementation-Invariant Optimal ComputeDAG Builder & FX Graph Optimizer.

Maps differently implemented but mathematically equivalent PyTorch models
(e.g. naive unfused Python loops with zero-initialized accumulators, redundant
in-loop subexpressions, split Q/K/V projections, or suboptimal `(X @ W1) @ W2`
parenthesization vs. hand-fused persistent kernels, hoisted invariants, merged
GEMMs, and optimal `X @ (W1 @ W2)` association) onto a single canonical
minimum-bound ComputeDAG `G*`:

  1. Symbolic Zero / One / Algebraic Identity Elimination (`0 + x -> x`, `0 * x -> 0`,
     `1 * x -> x`, `x - x -> 0`, `Linear/Conv(0, W) -> 0` or bias broadcast).
  2. View-Chain Canonicalization & Structural Hash-Consing CSE / LICM
     (collapses duplicate expressions across loop iterations even through fresh tensor views).
  3. Dead-Code Elimination (prunes ops unreachable from model outputs).
  4. Associative MatMul Tree Flattening + Optimal Matrix-Chain DP (`(AB)C <-> A(BC)`).
  5. Horizontal Shared-Input Linear / 1x1-Conv Sibling Fusion (`[X@W1, X@W2] -> X@[W1|W2]`).
  6. Pointwise/Residual Stage Fusion + Persistent-Kernel Invariant Model Lower Bound.

Also provides `optimize_fx_module(model, example_input)` to emit an executable,
numerically equivalent `torch.fx.GraphModule` realizing these graph optimizations.
"""

from __future__ import annotations

import copy
import math
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import torch
import torch.nn as nn
from torch._subclasses.fake_tensor import FakeTensorMode
from torch.utils._python_dispatch import TorchDispatchMode

from . import meter as torch_meter
from .autodiff_bounds import ComputeDAG, OpNode, _hong_kung_gemm_io, _hong_kung_sdpa_io
from .custom_ops import (
    CustomModuleSpec,
    CustomOpCost,
    CustomOpSpec,
    bind_active_tracer,
    cast_module_for_meta,
    decompose_custom_refs_context,
    intercept_custom_ops,
    is_tracer_paused,
    materialize_meta_inputs,
    meta_trace_guards,
)
from .devices import GPU, GPU_PRESETS, dtype_bytes
from .graph_rewrites import _matrix_chain_dp
from .microarch import fuse_stage_dag

_PURE_RESHAPE_OPS = {
    "view",
    "_unsafe_view",
    "reshape",
    "_reshape_alias",
    "flatten",
    "unflatten",
    "squeeze",
    "unsqueeze",
    "detach",
    "alias",
    "contiguous",
    "lift_fresh",
}

_ZERO_PRESERVING_UNARY = {
    "neg",
    "abs",
    "relu",
    "leaky_relu",
    "hardtanh",
    "gelu",
    "silu",
    "tanh",
    "sin",
    "tan",
    "erf",
    "square",
    "sqrt",
    "sgn",
    "conj_physical",
    "clone",
}

_COMMUTATIVE_BINARY = {"add", "mul", "maximum", "minimum"}

_IMPURE_RANDOM_OPS = {
    "rand",
    "randn",
    "randint",
    "rand_like",
    "randn_like",
    "randint_like",
    "randperm",
    "bernoulli",
    "multinomial",
    "normal",
    "poisson",
    "uniform_",
    "normal_",
    "exponential_",
    "cauchy_",
    "log_normal_",
    "geometric_",
    "dropout",
    "native_dropout",
    "feature_dropout",
    "alpha_dropout",
    "rrelu",
    "rrelu_",
    "empty",
    "empty_like",
    "empty_strided",
    "new_empty",
}


def _freeze_arg(val: Any, vmap: dict[int, int]) -> Any:
    if torch.is_tensor(val):
        return ("T", vmap.get(id(val), id(val)))
    if isinstance(val, (int, float, bool, str, type(None), torch.dtype, torch.device, torch.memory_format)):
        return val
    if isinstance(val, (list, tuple)):
        return tuple(_freeze_arg(x, vmap) for x in val)
    if isinstance(val, slice):
        return ("slice", val.start, val.stop, val.step)
    if isinstance(val, dict):
        return tuple((str(k), _freeze_arg(v, vmap)) for k, v in sorted(val.items(), key=lambda kv: str(kv[0])))
    return repr(val)


@dataclass
class _ValInfo:
    vn: int
    base_vn: int
    base_shape: tuple[int, ...]
    base_dtype: torch.dtype
    is_pure_reshape: bool
    const_kind: str | None  # "zero" | "one" | None
    producer_nid: int | None
    nbytes: int
    is_param: bool
    is_model_input: bool


class _CanonicalTraceMeter(TorchDispatchMode):
    """Traces PyTorch ops while eliminating zero/identity ops and hash-consing CSE duplicates."""

    def __init__(self, sm_sram_bytes: float, b_elem: int, input_requires_grad: bool) -> None:
        super().__init__()
        self.sm_sram_bytes = float(sm_sram_bytes)
        self.b_elem = int(b_elem)
        self.input_requires_grad = bool(input_requires_grad)

        self._live_tensors: list[torch.Tensor] = []
        self._vinfo: dict[int, _ValInfo] = {}
        self._vn_lookup: dict[int, int] = {}
        self._intern_table: dict[Any, int] = {}
        self._cse_table: dict[Any, tuple[tuple[int, ...], int]] = {}
        self._next_vn: int = 1

        self.nodes: list[OpNode] = []
        self.ext_inputs_bytes: dict[int, int] = {}
        self.param_bytes_by_vn: dict[int, int] = {}
        self.used_param_vns: set[int] = set()
        self.sparse_param_bytes_used: dict[int, int] = {}
        self.custom_ops_used: dict[str, int] = {}

        # Diagnostics of eliminated inefficiencies
        self.zero_identity_eliminated_flops: float = 0.0
        self.zero_identity_eliminated_ops: int = 0
        self.cse_eliminated_flops: float = 0.0
        self.cse_eliminated_ops: int = 0
        self.n_views: int = 0
        self.dynamic_ops_used: dict[str, int] = {}
        self.auto_inferred_ops: dict[str, str] = {}

    def _alloc_vn(self, key: Any | None = None) -> int:
        if key is not None:
            existing = self._intern_table.get(key)
            if existing is not None:
                return existing
        vn = self._next_vn
        self._next_vn += 1
        if key is not None:
            self._intern_table[key] = vn
        return vn

    def _bind_tensor(self, t: torch.Tensor, info: _ValInfo) -> _ValInfo:
        tid = id(t)
        self._live_tensors.append(t)
        self._vinfo[tid] = info
        self._vn_lookup[tid] = info.vn
        return info

    def register_model_inputs(self, x: Any) -> None:
        for idx, t in enumerate(torch_meter._iter_tensors(x)):
            nb = torch_meter._tensor_nbytes(t)
            vn = self._alloc_vn(("model_input", idx, tuple(t.shape), str(t.dtype)))
            self._bind_tensor(
                t,
                _ValInfo(
                    vn=vn,
                    base_vn=vn,
                    base_shape=tuple(int(s) for s in t.shape),
                    base_dtype=t.dtype,
                    is_pure_reshape=True,
                    const_kind=None,
                    producer_nid=None,
                    nbytes=nb,
                    is_param=False,
                    is_model_input=True,
                ),
            )
            self.ext_inputs_bytes[vn] = nb

    def register_params(self, model: nn.Module) -> float:
        tot = 0
        for idx, p in enumerate(list(model.parameters()) + list(model.buffers())):
            nb = torch_meter._tensor_nbytes(p)
            is_p = isinstance(p, nn.Parameter)
            vn = self._alloc_vn(("param" if is_p else "buffer", idx, id(p)))
            self._bind_tensor(
                p,
                _ValInfo(
                    vn=vn,
                    base_vn=vn,
                    base_shape=tuple(int(s) for s in p.shape),
                    base_dtype=p.dtype,
                    is_pure_reshape=True,
                    const_kind=None,
                    producer_nid=None,
                    nbytes=nb,
                    is_param=is_p,
                    is_model_input=False,
                ),
            )
            if is_p:
                self.param_bytes_by_vn[vn] = nb
                tot += nb
        return float(tot)

    def _get_info(self, t: torch.Tensor) -> _ValInfo:
        info = self._vinfo.get(id(t))
        if info is not None:
            return info
        nb = torch_meter._tensor_nbytes(t)
        vn = self._alloc_vn()
        return self._bind_tensor(
            t,
            _ValInfo(
                vn=vn,
                base_vn=vn,
                base_shape=tuple(int(s) for s in t.shape),
                base_dtype=t.dtype,
                is_pure_reshape=True,
                const_kind=None,
                producer_nid=None,
                nbytes=nb,
                is_param=False,
                is_model_input=False,
            ),
        )

    def _bind_const(self, t: torch.Tensor, kind: str) -> _ValInfo:
        shp = tuple(int(s) for s in t.shape)
        vn = self._alloc_vn(("const", kind, shp, str(t.dtype)))
        return self._bind_tensor(
            t,
            _ValInfo(
                vn=vn,
                base_vn=vn,
                base_shape=shp,
                base_dtype=t.dtype,
                is_pure_reshape=True,
                const_kind=kind,
                producer_nid=None,
                nbytes=0,
                is_param=False,
                is_model_input=False,
            ),
        )

    def _alias_from(self, out_t: torch.Tensor, src: _ValInfo) -> _ValInfo:
        shp = tuple(int(s) for s in out_t.shape)
        if src.const_kind is not None:
            return self._bind_const(out_t, src.const_kind)
        if shp == src.base_shape and out_t.dtype == src.base_dtype and src.is_pure_reshape:
            vn = src.base_vn
        elif shp == tuple(int(s) for s in out_t.shape):
            vn = src.vn
        else:
            vn = self._alloc_vn(("alias", src.base_vn, shp, str(out_t.dtype)))
        return self._bind_tensor(
            out_t,
            _ValInfo(
                vn=vn,
                base_vn=src.base_vn,
                base_shape=src.base_shape,
                base_dtype=src.base_dtype,
                is_pure_reshape=src.is_pure_reshape,
                const_kind=src.const_kind,
                producer_nid=src.producer_nid,
                nbytes=torch_meter._tensor_nbytes(out_t),
                is_param=src.is_param,
                is_model_input=src.is_model_input,
            ),
        )

    def record_custom_op(self, cost: CustomOpCost, in_tensors: list[torch.Tensor], out: Any) -> None:
        if not cost.is_builtin_aten:
            self.custom_ops_used[cost.name] = self.custom_ops_used.get(cost.name, 0) + 1
        out_tensors = list(torch_meter._iter_tensors(out))
        in_infos = [self._get_info(t) for t in in_tensors]

        if cost.kernels == 0:
            self.n_views += 1
            if in_infos:
                for ot in out_tensors:
                    self._alias_from(ot, in_infos[0])
            return

        # CSE check on deterministic custom ops
        cse_key = (
            "custom_op",
            cost.name,
            tuple(inf.vn for inf in in_infos),
            tuple((tuple(int(s) for s in ot.shape), str(ot.dtype)) for ot in out_tensors),
            round(float(cost.flops_fwd), 2),
        )
        cached = self._cse_table.get(cse_key)
        if cached is not None and len(cached[0]) == len(out_tensors):
            out_vns, cached_nid = cached
            self.cse_eliminated_flops += float(cost.flops_fwd)
            self.cse_eliminated_ops += 1
            for ot, ovn in zip(out_tensors, out_vns):
                shp = tuple(int(s) for s in ot.shape)
                self._bind_tensor(
                    ot,
                    _ValInfo(
                        vn=ovn,
                        base_vn=ovn,
                        base_shape=shp,
                        base_dtype=ot.dtype,
                        is_pure_reshape=True,
                        const_kind=None,
                        producer_nid=cached_nid,
                        nbytes=torch_meter._tensor_nbytes(ot),
                        is_param=False,
                        is_model_input=False,
                    ),
                )
            return

        in_bytes_dedup: dict[int, int] = {}
        parent_ids: list[int] = []
        has_param = False
        depends_only_on_raw_input = True
        any_act_input = False

        for inf in in_infos:
            if inf.const_kind is None:
                in_bytes_dedup[inf.base_vn] = max(in_bytes_dedup.get(inf.base_vn, 0), inf.nbytes)
            if inf.producer_nid is not None and inf.producer_nid not in parent_ids:
                parent_ids.append(inf.producer_nid)
            if inf.is_param:
                has_param = True
                self.used_param_vns.add(inf.base_vn)
            elif inf.const_kind is None:
                any_act_input = True
                if not inf.is_model_input:
                    depends_only_on_raw_input = False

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

        req_grad_in = self.input_requires_grad or (any_act_input and not depends_only_on_raw_input)
        req_grad_param = has_param
        w_bwd_dx = float(cost.bwd_dx_ratio) * w_fwd if req_grad_in else 0.0
        w_bwd_dw = float(cost.bwd_dw_ratio) * w_fwd if req_grad_param else 0.0
        q_hk_bwd = (q_hk_fwd if req_grad_in else 0.0) + (q_hk_fwd if req_grad_param else 0.0) or q_fwd

        act_save = float(sum(inf.nbytes for inf in in_infos if not inf.is_param and inf.const_kind is None))
        param_b = float(sum(inf.nbytes for inf in in_infos if inf.is_param))
        q_bwd_store = out_bytes * (2.0 if req_grad_in else 1.0) + act_save + (param_b if req_grad_param else 0.0)
        q_bwd_remat = out_bytes * (2.0 if req_grad_in else 1.0) + (param_b if req_grad_param else 0.0)

        node_attrs: dict[str, Any] = {
            "is_custom_op": not cost.is_builtin_aten,
            "act_in_bytes": act_save,
            "param_bytes": param_b,
            "out_bytes": out_bytes,
            "in_vns": tuple(inf.vn for inf in in_infos),
            "in_base_vns": tuple(inf.base_vn for inf in in_infos),
        }
        if cost.extra_attrs:
            node_attrs.update(cost.extra_attrs)
        act_roots = [inf.base_vn for inf in in_infos if not inf.is_param and inf.const_kind is None]
        if act_roots:
            node_attrs["input_root_id"] = act_roots[0]
        if cost.unit_flops is not None:
            node_attrs["unit_flops"] = dict(cost.unit_flops)

        nid = len(self.nodes)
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
        out_vns: list[int] = []
        for idx, ot in enumerate(out_tensors):
            ovn = self._alloc_vn(("node_out", nid, idx))
            out_vns.append(ovn)
            shp = tuple(int(s) for s in ot.shape)
            self._bind_tensor(
                ot,
                _ValInfo(
                    vn=ovn,
                    base_vn=ovn,
                    base_shape=shp,
                    base_dtype=ot.dtype,
                    is_pure_reshape=True,
                    const_kind=None,
                    producer_nid=nid,
                    nbytes=torch_meter._tensor_nbytes(ot),
                    is_param=False,
                    is_model_input=False,
                ),
            )
        self._cse_table[cse_key] = (tuple(out_vns), nid)

    def __torch_dispatch__(self, func: Any, types: Any, args: tuple[Any, ...] = (), kwargs: dict[str, Any] | None = None) -> Any:
        kwargs = kwargs or {}
        if is_tracer_paused():
            return func(*args, **kwargs)
        fname = str(func)
        short = torch_meter._short_op_name(fname)
        out, handled_custom = torch_meter._dispatch_or_auto_synthesize(self, func, fname, short, args, kwargs)
        if handled_custom:
            return out
        kind = torch_meter._classify_op(fname)
        if kind == "prim":
            return out

        in_tensors = list(torch_meter._iter_tensors((args, kwargs)))
        out_tensors = list(torch_meter._iter_tensors(out))
        in_infos = [self._get_info(t) for t in in_tensors]

        # 1. Constant tensor factories (zeros / ones / full(0|1))
        if short in ("zeros", "zeros_like", "new_zeros"):
            for ot in out_tensors:
                self._bind_const(ot, "zero")
            return out
        if short in ("ones", "ones_like", "new_ones"):
            for ot in out_tensors:
                self._bind_const(ot, "one")
            return out
        if short in ("full", "full_like", "new_full") and len(args) >= 2 and isinstance(args[1], (int, float)):
            fv = float(args[1])
            if fv == 0.0:
                for ot in out_tensors:
                    self._bind_const(ot, "zero")
                return out
            if fv == 1.0:
                for ot in out_tensors:
                    self._bind_const(ot, "one")
                return out

        # 2. Metadata views & zero-cost type/layout aliases (structural view value-numbering!)
        if kind == "view" or (short in ("_to_copy", "to", "type_as") and len(in_infos) == 1 and len(out_tensors) == 1):
            self.n_views += 1
            if in_infos:
                src = in_infos[0]
                if src.const_kind is not None:
                    for ot in out_tensors:
                        self._bind_const(ot, src.const_kind)
                    return out

                is_pure_rs = src.is_pure_reshape and (short in _PURE_RESHAPE_OPS or short in ("_to_copy", "to", "type_as"))
                for idx, ot in enumerate(out_tensors):
                    shp = tuple(int(s) for s in ot.shape)
                    if is_pure_rs:
                        if shp == src.base_shape and ot.dtype == src.base_dtype and len(out_tensors) == 1:
                            ovn = src.base_vn
                        else:
                            ovn = self._alloc_vn(("pure_reshape", src.base_vn, shp, str(ot.dtype), idx))
                    else:
                        frozen_args = _freeze_arg(args[1:], self._vn_lookup)
                        frozen_kw = _freeze_arg(kwargs, self._vn_lookup)
                        ovn = self._alloc_vn(("view_op", short, src.vn, frozen_args, frozen_kw, idx, shp, str(ot.dtype)))
                    self._bind_tensor(
                        ot,
                        _ValInfo(
                            vn=ovn,
                            base_vn=src.base_vn,
                            base_shape=src.base_shape,
                            base_dtype=src.base_dtype,
                            is_pure_reshape=is_pure_rs and len(out_tensors) == 1,
                            const_kind=None,
                            producer_nid=src.producer_nid,
                            nbytes=torch_meter._tensor_nbytes(ot),
                            is_param=src.is_param,
                            is_model_input=src.is_model_input,
                        ),
                    )
            return out

        raw_flops = float(torch_meter._op_flops(fname, kind, args, kwargs, out))

        # 3. Propagate constants across pad / cat / stack / flip / roll / repeat
        if len(out_tensors) == 1 and in_infos:
            ot = out_tensors[0]
            if short in (
                "cat",
                "stack",
                "flip",
                "roll",
                "repeat",
                "replication_pad1d",
                "replication_pad2d",
                "replication_pad3d",
                "reflection_pad1d",
                "reflection_pad2d",
                "reflection_pad3d",
            ):
                if all(inf.const_kind == "zero" for inf in in_infos):
                    self._bind_const(ot, "zero")
                    return out
                if all(inf.const_kind == "one" for inf in in_infos) and short not in ("cat", "stack"):
                    self._bind_const(ot, "one")
                    return out
            if short == "constant_pad_nd" and in_infos[0].const_kind == "zero":
                pad_val = args[2] if len(args) > 2 else kwargs.get("value", 0.0)
                if isinstance(pad_val, (int, float)) and float(pad_val) == 0.0:
                    self._bind_const(ot, "zero")
                    return out

        # 4. Algebraic Zero / One / Identity Short-Circuits
        if len(out_tensors) == 1:
            ot = out_tensors[0]
            out_shp = tuple(int(s) for s in ot.shape)

            # Unary zero-preserving ops
            if len(in_infos) == 1 and in_infos[0].const_kind == "zero":
                if short in _ZERO_PRESERVING_UNARY or kind in ("fft", "pool_interp") or short in ("sum", "mean", "cumsum"):
                    self.zero_identity_eliminated_flops += raw_flops
                    self.zero_identity_eliminated_ops += 1
                    self._bind_const(ot, "zero")
                    return out

            # Binary algebraic identities (`add`, `sub`, `mul`, `div`)
            if short in ("add", "sub", "rsub", "mul", "div", "true_divide"):
                # Tensor op Scalar
                if len(in_infos) == 1 and len(args) >= 2 and isinstance(args[1], (int, float)):
                    sc = float(args[1])
                    x_inf = in_infos[0]
                    alpha = float(kwargs.get("alpha", 1.0))
                    eff_sc = sc * alpha
                    if short in ("add", "sub") and eff_sc == 0.0 and tuple(int(s) for s in in_tensors[0].shape) == out_shp:
                        self.zero_identity_eliminated_flops += raw_flops
                        self.zero_identity_eliminated_ops += 1
                        self._alias_from(ot, x_inf)
                        return out
                    if short == "mul" and sc == 0.0:
                        self.zero_identity_eliminated_flops += raw_flops
                        self.zero_identity_eliminated_ops += 1
                        self._bind_const(ot, "zero")
                        return out
                    if short in ("mul", "div", "true_divide") and sc == 1.0 and tuple(int(s) for s in in_tensors[0].shape) == out_shp:
                        self.zero_identity_eliminated_flops += raw_flops
                        self.zero_identity_eliminated_ops += 1
                        self._alias_from(ot, x_inf)
                        return out

                # Tensor op Tensor
                if len(in_infos) >= 2:
                    a_inf, b_inf = in_infos[0], in_infos[1]
                    a_shp = tuple(int(s) for s in in_tensors[0].shape)
                    b_shp = tuple(int(s) for s in in_tensors[1].shape)
                    alpha = float(kwargs.get("alpha", 1.0)) if isinstance(kwargs.get("alpha", 1.0), (int, float)) else 1.0

                    if short == "add":
                        if a_inf.const_kind == "zero" and b_inf.const_kind == "zero":
                            self.zero_identity_eliminated_flops += raw_flops
                            self.zero_identity_eliminated_ops += 1
                            self._bind_const(ot, "zero")
                            return out
                        if a_inf.const_kind == "zero" and alpha == 1.0 and b_shp == out_shp:
                            self.zero_identity_eliminated_flops += raw_flops
                            self.zero_identity_eliminated_ops += 1
                            self._alias_from(ot, b_inf)
                            return out
                        if b_inf.const_kind == "zero" and a_shp == out_shp:
                            self.zero_identity_eliminated_flops += raw_flops
                            self.zero_identity_eliminated_ops += 1
                            self._alias_from(ot, a_inf)
                            return out

                    elif short == "sub":
                        if a_inf.vn == b_inf.vn and alpha == 1.0:
                            self.zero_identity_eliminated_flops += raw_flops
                            self.zero_identity_eliminated_ops += 1
                            self._bind_const(ot, "zero")
                            return out
                        if b_inf.const_kind == "zero" and a_shp == out_shp:
                            self.zero_identity_eliminated_flops += raw_flops
                            self.zero_identity_eliminated_ops += 1
                            self._alias_from(ot, a_inf)
                            return out

                    elif short == "mul":
                        if a_inf.const_kind == "zero" or b_inf.const_kind == "zero":
                            self.zero_identity_eliminated_flops += raw_flops
                            self.zero_identity_eliminated_ops += 1
                            self._bind_const(ot, "zero")
                            return out
                        if a_inf.const_kind == "one" and b_shp == out_shp:
                            self.zero_identity_eliminated_flops += raw_flops
                            self.zero_identity_eliminated_ops += 1
                            self._alias_from(ot, b_inf)
                            return out
                        if b_inf.const_kind == "one" and a_shp == out_shp:
                            self.zero_identity_eliminated_flops += raw_flops
                            self.zero_identity_eliminated_ops += 1
                            self._alias_from(ot, a_inf)
                            return out

                    elif short in ("div", "true_divide"):
                        if a_inf.const_kind == "zero":
                            self.zero_identity_eliminated_flops += raw_flops
                            self.zero_identity_eliminated_ops += 1
                            self._bind_const(ot, "zero")
                            return out
                        if b_inf.const_kind == "one" and a_shp == out_shp:
                            self.zero_identity_eliminated_flops += raw_flops
                            self.zero_identity_eliminated_ops += 1
                            self._alias_from(ot, a_inf)
                            return out

            # Linear / Conv / MatMul on zero input activation (`L(0) = 0`, or `L(0) + bias = bias`)
            if kind in ("gemm", "conv") and len(in_infos) >= 2:
                if short in ("mm", "matmul", "bmm", "mv"):
                    if in_infos[0].const_kind == "zero" or in_infos[1].const_kind == "zero":
                        self.zero_identity_eliminated_flops += raw_flops
                        self.zero_identity_eliminated_ops += 1
                        self._bind_const(ot, "zero")
                        return out
                elif short in ("linear", "convolution", "_convolution"):
                    has_bias_tensor = len(in_infos) >= 3 and args[2] is not None
                    if in_infos[0].const_kind == "zero":
                        self.zero_identity_eliminated_flops += raw_flops
                        self.zero_identity_eliminated_ops += 1
                        if not has_bias_tensor or in_infos[2].const_kind == "zero":
                            self._bind_const(ot, "zero")
                            return out
                        # Bias-only broadcast: 0 MACs, alias to bias parameter root
                        self.used_param_vns.add(in_infos[2].base_vn)
                        self._alias_from(ot, in_infos[2])
                        return out

        # 5. Structural Hash-Consing CSE / LICM for pure deterministic ops
        is_pure_op = (
            short not in _IMPURE_RANDOM_OPS
            and not short.endswith("_")
            and short not in ("copy_", "scatter_add_", "index_put_")
        )
        cse_key: Any = None
        if is_pure_op and out_tensors:
            if short in _COMMUTATIVE_BINARY and len(args) >= 2 and torch.is_tensor(args[0]) and torch.is_tensor(args[1]) and not kwargs:
                pair = tuple(sorted((self._vinfo[id(args[0])].vn, self._vinfo[id(args[1])].vn)))
                frozen_args: Any = (pair, *_freeze_arg(args[2:], self._vn_lookup))
            else:
                frozen_args = _freeze_arg(args, self._vn_lookup)
            frozen_kw = _freeze_arg(kwargs, self._vn_lookup)
            out_sig = tuple((tuple(int(s) for s in t.shape), str(t.dtype)) for t in out_tensors)
            cse_key = ("aten_op", short, frozen_args, frozen_kw, out_sig)
            cached = self._cse_table.get(cse_key)
            if cached is not None and len(cached[0]) == len(out_tensors):
                out_vns, cached_nid = cached
                self.cse_eliminated_flops += raw_flops
                self.cse_eliminated_ops += 1
                for ot, ovn in zip(out_tensors, out_vns):
                    shp = tuple(int(s) for s in ot.shape)
                    self._bind_tensor(
                        ot,
                        _ValInfo(
                            vn=ovn,
                            base_vn=ovn,
                            base_shape=shp,
                            base_dtype=ot.dtype,
                            is_pure_reshape=True,
                            const_kind=None,
                            producer_nid=cached_nid,
                            nbytes=torch_meter._tensor_nbytes(ot),
                            is_param=False,
                            is_model_input=False,
                        ),
                    )
                return out

        # 6. Emit canonical raw OpNode
        in_bytes_dedup: dict[int, int] = {}
        parent_ids: list[int] = []
        has_param = False
        depends_only_on_raw_input = True
        any_act_input = False

        sparse_vn_bytes: tuple[int, int] | None = None
        if kind == "embedding" and len(in_infos) >= 2 and len(in_tensors) >= 2:
            w_inf, idx_inf = in_infos[0], in_infos[1]
            w_t, idx_t = in_tensors[0], in_tensors[1]
            emb_dim = int(w_t.shape[-1]) if w_t.dim() >= 2 else 1
            gathered_b = min(w_inf.nbytes, int(idx_t.numel()) * emb_dim * int(w_t.element_size()))
            in_bytes_dedup[w_inf.base_vn] = gathered_b
            if idx_inf.const_kind is None:
                in_bytes_dedup[idx_inf.base_vn] = idx_inf.nbytes
            for inf in in_infos:
                if inf.producer_nid is not None and inf.producer_nid not in parent_ids:
                    parent_ids.append(inf.producer_nid)
            if w_inf.is_param:
                has_param = True
                prev_sp = self.sparse_param_bytes_used.get(w_inf.base_vn, 0)
                self.sparse_param_bytes_used[w_inf.base_vn] = min(w_inf.nbytes, prev_sp + gathered_b)
                sparse_vn_bytes = (w_inf.base_vn, gathered_b)
            any_act_input = idx_inf.const_kind is None
            depends_only_on_raw_input = idx_inf.is_model_input
        else:
            for inf in in_infos:
                if inf.const_kind is None:
                    in_bytes_dedup[inf.base_vn] = max(in_bytes_dedup.get(inf.base_vn, 0), inf.nbytes)
                if inf.producer_nid is not None and inf.producer_nid not in parent_ids:
                    parent_ids.append(inf.producer_nid)
                if inf.is_param:
                    has_param = True
                    self.used_param_vns.add(inf.base_vn)
                elif inf.const_kind is None:
                    any_act_input = True
                    if not inf.is_model_input:
                        depends_only_on_raw_input = False

        out_bytes = sum(torch_meter._tensor_nbytes(ot) for ot in out_tensors)
        q_in = sum(in_bytes_dedup.values())
        q_fwd = float(q_in + out_bytes)

        req_grad_in = self.input_requires_grad or (any_act_input and not depends_only_on_raw_input)
        req_grad_param = has_param
        q_hk_fwd = q_fwd
        q_hk_bwd = q_fwd
        w_fwd = raw_flops
        w_bwd_dx = w_fwd if req_grad_in else 0.0
        w_bwd_dw = w_fwd if req_grad_param else 0.0

        node_attrs: dict[str, Any] = {
            "act_in_bytes": float(sum(inf.nbytes for inf in in_infos if not inf.is_param and inf.const_kind is None)),
            "param_bytes": float(sum(inf.nbytes for inf in in_infos if inf.is_param)),
            "out_bytes": float(out_bytes),
            "in_vns": tuple(inf.vn for inf in in_infos),
            "in_base_vns": tuple(inf.base_vn for inf in in_infos),
            "in_shapes": tuple(tuple(int(s) for s in t.shape) for t in in_tensors),
        }
        if sparse_vn_bytes is not None:
            node_attrs["sparse_param_vn_bytes"] = sparse_vn_bytes
        act_roots = [inf.base_vn for inf in in_infos if not inf.is_param and inf.const_kind is None]
        if act_roots:
            node_attrs["input_root_id"] = act_roots[0]
        if any(t.is_complex() for t in in_tensors) or any(t.is_complex() for t in out_tensors):
            node_attrs["is_complex"] = True

        if kind == "sdpa" and len(in_tensors) >= 2:
            qt, kt = in_tensors[0], in_tensors[1]
            b_h = torch_meter._prod(qt.shape[:-2]) if qt.dim() >= 2 else 1
            n_q, d = int(qt.shape[-2]), int(qt.shape[-1])
            n_kv = int(kt.shape[-2])
            is_causal = bool(kwargs.get("is_causal", False)) or (len(args) > 5 and isinstance(args[5], bool) and args[5])
            w_bwd_dx = 2.5 * w_fwd if req_grad_in else 0.0
            w_bwd_dw = 0.0
            q_hk_fwd = _hong_kung_sdpa_io(b_h, n_q, n_kv, d, self.b_elem, q_fwd, self.sm_sram_bytes, is_causal)
            q_hk_bwd = 2.5 * q_hk_fwd if req_grad_in else q_fwd
        elif kind == "gemm" and len(in_tensors) >= 2:
            t0, t1 = in_tensors[0], in_tensors[1]
            if short in ("addmm", "baddbmm") and len(in_tensors) >= 3:
                t0, t1 = in_tensors[1], in_tensors[2]
            if short == "linear":
                m = int(t0.numel() // max(1, t0.shape[-1]))
                k = int(t0.shape[-1])
                n = int(t1.shape[0])
                batch = 1
                node_attrs["has_bias"] = len(in_tensors) >= 3 and args[2] is not None
                node_attrs["is_linear"] = True
            elif short in ("bmm", "baddbmm") and t0.dim() >= 3 and t1.dim() >= 3:
                batch, m, k = int(t0.shape[0]), int(t0.shape[1]), int(t0.shape[2])
                n = int(t1.shape[2])
            elif t0.dim() >= 2 and t1.dim() >= 2:
                batch = int(torch_meter._prod(t0.shape[:-2])) if t0.dim() > 2 else 1
                m = int(t0.shape[-2]) if batch > 1 else int(t0.numel() // max(1, t0.shape[-1]))
                k = int(t0.shape[-1])
                n = int(t1.shape[-1])
            else:
                batch, m, k, n = 1, 1, 1, 1
            node_attrs.update({"batch": batch, "m": m, "k": k, "n": n})
            if has_param and short in ("mm", "matmul", "addmm"):
                node_attrs["is_linear"] = True
                if short == "addmm":
                    node_attrs["has_bias"] = True
            q_hk_fwd = _hong_kung_gemm_io(m, n, k, batch, self.b_elem, q_fwd, self.sm_sram_bytes)
            q_hk_bwd = (q_hk_fwd if req_grad_in else 0.0) + (q_hk_fwd if req_grad_param else 0.0)
            if not req_grad_param and short in ("bmm", "mm", "matmul", "baddbmm"):
                w_bwd_dx = 2.0 * w_fwd if req_grad_in else 0.0
                w_bwd_dw = 0.0
                q_hk_bwd = 2.0 * q_hk_fwd if req_grad_in else q_fwd
        elif kind == "conv" and len(in_tensors) >= 2:
            q_hk_bwd = (q_fwd if req_grad_in else 0.0) + (q_fwd if req_grad_param else 0.0)
            x, w = in_tensors[0], in_tensors[1]
            ot = out_tensors[0] if out_tensors else None
            groups = int(kwargs.get("groups", args[6] if len(args) > 6 and isinstance(args[6], int) else 1))
            if x.dim() == 4 and w.dim() == 4 and ot is not None and ot.dim() == 4:
                stride = kwargs.get("stride", args[3] if len(args) > 3 else (1, 1))
                sh, sw = (stride, stride) if isinstance(stride, int) else (int(stride[0]), int(stride[1]))
                node_attrs.update(
                    {
                        "batch": int(x.shape[0]),
                        "c_in": int(x.shape[1]),
                        "c_out": int(w.shape[0]),
                        "kh": int(w.shape[2]),
                        "kw": int(w.shape[3]),
                        "h_out": int(ot.shape[2]),
                        "w_out": int(ot.shape[3]),
                        "stride_h": sh,
                        "stride_w": sw,
                        "groups": groups,
                        "has_bias": len(in_tensors) >= 3 and args[2] is not None,
                    }
                )
        elif kind == "reduce":
            w_bwd_dx = 1.5 * w_fwd if req_grad_in else 0.0
            w_bwd_dw = 0.5 * w_fwd if req_grad_param else 0.0

        act_save = float(node_attrs["act_in_bytes"])
        param_b = float(node_attrs["param_bytes"])
        q_bwd_store = float(out_bytes) * (2.0 if req_grad_in else 1.0) + act_save + (param_b if req_grad_param else 0.0)
        q_bwd_remat = float(out_bytes) * (2.0 if req_grad_in else 1.0) + (param_b if req_grad_param else 0.0)

        nid = len(self.nodes)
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
                tau_fwd=1.0,
                tau_bwd=1.0 if (req_grad_in or req_grad_param) else 0.0,
                parents=tuple(sorted(parent_ids)),
                requires_grad_in=req_grad_in,
                requires_grad_param=req_grad_param,
                attrs=node_attrs,
            )
        )

        out_vns_emit: list[int] = []
        for idx, ot in enumerate(out_tensors):
            ovn = self._alloc_vn(("node_out", nid, idx))
            out_vns_emit.append(ovn)
            shp = tuple(int(s) for s in ot.shape)
            self._bind_tensor(
                ot,
                _ValInfo(
                    vn=ovn,
                    base_vn=ovn,
                    base_shape=shp,
                    base_dtype=ot.dtype,
                    is_pure_reshape=True,
                    const_kind=None,
                    producer_nid=nid,
                    nbytes=torch_meter._tensor_nbytes(ot),
                    is_param=False,
                    is_model_input=False,
                ),
            )
        if cse_key is not None:
            self._cse_table[cse_key] = (tuple(out_vns_emit), nid)
        return out


def _prune_dead_nodes(nodes: list[OpNode], live_leaf_nids: set[int]) -> tuple[list[OpNode], int]:
    """Keep only nodes backwards-reachable from final output tensors and re-index topologically."""
    if not nodes:
        return [], 0
    reachable: set[int] = set()
    stack = [nid for nid in live_leaf_nids if 0 <= nid < len(nodes)]
    while stack:
        cur = stack.pop()
        if cur in reachable:
            continue
        reachable.add(cur)
        for p in nodes[cur].parents:
            if 0 <= p < len(nodes) and p not in reachable:
                stack.append(p)

    pruned_count = len(nodes) - len(reachable)
    if pruned_count == 0:
        return nodes, 0

    remap: dict[int, int] = {}
    kept: list[OpNode] = []
    for old in nodes:
        if old.id not in reachable:
            continue
        new_id = len(kept)
        remap[old.id] = new_id
        new_parents = tuple(sorted(remap[p] for p in old.parents if p in remap))
        cp = copy.copy(old)
        cp.id = new_id
        cp.parents = new_parents
        kept.append(cp)
    return kept, pruned_count


def _reindex_nodes(nodes: list[OpNode], id_remap: dict[int, int] | None = None) -> list[OpNode]:
    out: list[OpNode] = []
    local_map: dict[int, int] = {}
    for n in nodes:
        nid = len(out)
        local_map[n.id] = nid
        mapped_parents: set[int] = set()
        for p in n.parents:
            target_old = id_remap.get(p, p) if id_remap else p
            if target_old in local_map and local_map[target_old] < nid:
                mapped_parents.add(local_map[target_old])
        cp = copy.copy(n)
        cp.id = nid
        cp.parents = tuple(sorted(mapped_parents))
        out.append(cp)
    return out


def _canonicalize_assoc_matmul_trees(
    nodes: list[OpNode],
    device: GPU,
    b_elem: int,
) -> tuple[list[OpNode], int, float]:
    """Flatten arbitrary parenthesizations of associative MatMul trees and emit unique DP-optimal node(s).

    Both `(A @ B) @ C` and `A @ (B @ C)` flatten to the exact same leaf sequence `[A, B, C]`
    and dimensions `[d0, d1, d2, d3]`, producing an identical canonical node representation.
    """
    if len(nodes) < 2:
        return nodes, 0, 0.0

    use_count: dict[int, int] = {n.id: 0 for n in nodes}
    for n in nodes:
        for p in n.parents:
            if p in use_count:
                use_count[p] += 1

    def _is_pure_assoc_gemm(n: OpNode) -> bool:
        if n.kind != "gemm":
            return False
        if n.attrs.get("has_bias", False) or n.attrs.get("has_fused_nonlinearity", False):
            return False
        if n.name not in ("mm", "matmul", "bmm", "linear"):
            return False
        return all(k in n.attrs for k in ("batch", "m", "k", "n"))

    node_by_id = {n.id: n for n in nodes}
    consumed_internals: set[int] = set()

    # Extract leaf chain `[dims_0, ..., dims_L]` and external parent set for an associative binary tree rooted at `root`
    def _extract_leaves(nid: int, batch_ref: int) -> tuple[list[int], set[int], float, float, bool, bool, set[int]]:
        n = node_by_id[nid]
        m, k, ncol = int(n.attrs["m"]), int(n.attrs["k"]), int(n.attrs["n"])
        in_vns = n.attrs.get("in_vns", ())
        in_shapes = n.attrs.get("in_shapes", ())
        # Determine if left/right operand is another single-use pure assoc gemm with matching batch
        # For `linear(x, w)`, PyTorch computes `x @ w.T` (so `x` is left (M, K) and `w` is right (K, N)).
        left_pid: int | None = None
        right_pid: int | None = None
        if n.name in ("mm", "matmul", "bmm") and len(n.parents) >= 1:
            # Match parent output shape / producer order via in_vns if possible
            p_list = list(n.parents)
            if len(p_list) == 1:
                cand = node_by_id[p_list[0]]
                if (
                    _is_pure_assoc_gemm(cand)
                    and use_count[cand.id] == 1
                    and int(cand.attrs["batch"]) == batch_ref
                ):
                    if int(cand.attrs["m"]) == m and int(cand.attrs["n"]) == k and not cand.requires_grad_param and n.requires_grad_param:
                        left_pid = cand.id
                    elif int(cand.attrs["m"]) == m and int(cand.attrs["n"]) == k and len(in_shapes) >= 2 and int(in_shapes[0][-1]) == k:
                        # Disambiguate `(A @ B) @ C` vs `A @ (B @ C)` by checking whether cand produced left `(m, k)` or right `(k, ncol)`!
                        left_pid = cand.id
                    elif int(cand.attrs["m"]) == k and int(cand.attrs["n"]) == ncol:
                        right_pid = cand.id
                    elif int(cand.attrs["m"]) == m and int(cand.attrs["n"]) == k:
                        left_pid = cand.id
            elif len(p_list) == 2:
                c0, c1 = node_by_id[p_list[0]], node_by_id[p_list[1]]
                for c in (c0, c1):
                    if _is_pure_assoc_gemm(c) and use_count[c.id] == 1 and int(c.attrs["batch"]) == batch_ref:
                        if left_pid is None and int(c.attrs["m"]) == m and int(c.attrs["n"]) == k:
                            left_pid = c.id
                        elif right_pid is None and int(c.attrs["m"]) == k and int(c.attrs["n"]) == ncol:
                            right_pid = c.id
        elif n.name == "linear" and len(n.parents) == 1:
            cand = node_by_id[n.parents[0]]
            if (
                _is_pure_assoc_gemm(cand)
                and use_count[cand.id] == 1
                and int(cand.attrs["batch"]) == batch_ref
                and int(cand.attrs["m"]) == m
                and int(cand.attrs["n"]) == k
            ):
                left_pid = cand.id

        ext_parents: set[int] = {p for p in n.parents if p not in (left_pid, right_pid)}
        tree_nids: set[int] = {nid}
        w_sum = float(n.W_fwd)
        param_sum = float(n.attrs.get("param_bytes", 0.0))
        req_in = bool(n.requires_grad_in)
        req_p = bool(n.requires_grad_param)

        if left_pid is not None:
            l_dims, l_par, lw, lp, lri, lrp, l_tree = _extract_leaves(left_pid, batch_ref)
            ext_parents |= l_par
            tree_nids |= l_tree
            w_sum += lw
            param_sum += lp
            req_in = req_in or lri
            req_p = req_p or lrp
        else:
            l_dims = [m, k]

        if right_pid is not None:
            r_dims, r_par, rw, rp, rri, rrp, r_tree = _extract_leaves(right_pid, batch_ref)
            ext_parents |= r_par
            tree_nids |= r_tree
            w_sum += rw
            param_sum += rp
            req_in = req_in or rri
            req_p = req_p or rrp
        else:
            r_dims = [k, ncol]

        merged_dims = l_dims + r_dims[1:]
        return merged_dims, ext_parents, w_sum, param_sum, req_in, req_p, tree_nids

    # Walk in reverse topological order to find maximal associative GEMM tree roots
    root_replacements: dict[int, OpNode] = {}
    old_to_root: dict[int, int] = {}
    n_reassoc = 0
    flops_saved = 0.0

    for n in reversed(nodes):
        if n.id in consumed_internals or not _is_pure_assoc_gemm(n):
            continue
        batch = int(n.attrs["batch"])
        dims, ext_parents, w_orig, param_sum, req_in, req_p, tree_nids = _extract_leaves(n.id, batch)
        if len(tree_nids) < 2:
            continue

        for tid in tree_nids:
            if tid != n.id:
                consumed_internals.add(tid)
                old_to_root[tid] = n.id

        w_dp_single, _ = _matrix_chain_dp(dims)
        w_opt = float(batch) * float(w_dp_single)
        m_first, k_first, n_last = dims[0], dims[1], dims[-1]
        x_bytes = float(batch * m_first * k_first * b_elem)
        y_bytes = float(batch * m_first * n_last * b_elem)
        # Sum of leaf matrix bytes across chain `dims[0..L]`: if parameters exist use param_sum + x_bytes, else all leaf activations
        if param_sum > 0:
            in_total_bytes = x_bytes + param_sum
        else:
            in_total_bytes = float(sum(batch * dims[i] * dims[i + 1] * b_elem for i in range(len(dims) - 1)))
        q_comp = in_total_bytes + y_bytes
        hbm_fast = max(float(device.sram_bytes), float(device.sm_sram_bytes))
        q_hk = _hong_kung_gemm_io(m_first, n_last, min(dims[1:-1]), batch, b_elem, q_comp, hbm_fast)
        n_steps = float(len(dims) - 2)

        if w_orig - w_opt > 1.0:
            flops_saved += w_orig - w_opt
        n_reassoc += 1

        root_replacements[n.id] = OpNode(
            id=n.id,
            name=f"matmul_chain_{len(dims)-1}",
            kind="gemm",
            W_fwd=w_opt,
            W_bwd_dx=(2.0 if not req_p else 1.0) * w_opt if req_in else 0.0,
            W_bwd_dw=w_opt if req_p else 0.0,
            Q_fwd=q_comp,
            Q_bwd_store=q_comp + y_bytes,
            Q_bwd_remat=q_comp,
            Q_hk_fwd=q_hk,
            Q_hk_bwd=(q_hk if req_in else 0.0) + (q_hk if req_p else 0.0) or q_comp,
            act_save_bytes=x_bytes,
            remat_flops=w_opt,
            tau_fwd=n_steps,
            tau_bwd=n_steps if (req_in or req_p) else 0.0,
            parents=tuple(sorted(ext_parents)),
            requires_grad_in=req_in,
            requires_grad_param=req_p,
            attrs={
                "batch": batch,
                "m": m_first,
                "k": k_first,
                "n": n_last,
                "chain_dims": tuple(dims),
                "act_in_bytes": x_bytes if param_sum > 0 else in_total_bytes,
                "param_bytes": param_sum,
                "out_bytes": y_bytes,
                "is_canonical_chain": True,
            },
        )

    if not root_replacements:
        return nodes, 0, 0.0

    new_nodes: list[OpNode] = []
    for n in nodes:
        if n.id in consumed_internals:
            continue
        new_nodes.append(root_replacements.get(n.id, n))
    return _reindex_nodes(new_nodes, old_to_root), n_reassoc, flops_saved


def _canonicalize_shared_input_projections(
    nodes: list[OpNode],
    device: GPU,
    b_elem: int,
) -> tuple[list[OpNode], int, float]:
    """Merge sibling Linear / 1x1-Conv projections sharing the exact same canonical input root.

    Guarantees `[Linear(d, d_1)(x), Linear(d, d_2)(x)]` and `Linear(d, d_1 + d_2)(x).split(...)`
    collapse to the exact same canonical `OpNode` `(M, K, d_1 + d_2)`.
    """
    groups_map: dict[tuple[Any, ...], list[OpNode]] = {}
    for n in nodes:
        in_root = n.attrs.get("input_root_id")
        if in_root is None:
            continue
        if (
            n.kind == "gemm"
            and n.attrs.get("is_linear", False)
            and not n.attrs.get("is_canonical_chain", False)
            and all(k in n.attrs for k in ("batch", "m", "k", "n"))
        ):
            gkey = ("linear", int(in_root), int(n.attrs["batch"]), int(n.attrs["m"]), int(n.attrs["k"]), n.parents)
            groups_map.setdefault(gkey, []).append(n)
        elif (
            n.kind == "conv"
            and int(n.attrs.get("kh", 0)) == 1
            and int(n.attrs.get("kw", 0)) == 1
            and int(n.attrs.get("stride_h", 0)) == 1
            and int(n.attrs.get("stride_w", 0)) == 1
            and int(n.attrs.get("groups", 1)) == 1
        ):
            gkey = (
                "conv1x1",
                int(in_root),
                int(n.attrs["batch"]),
                int(n.attrs["c_in"]),
                int(n.attrs["h_out"]),
                int(n.attrs["w_out"]),
                n.parents,
            )
            groups_map.setdefault(gkey, []).append(n)

    merged_first: dict[int, OpNode] = {}
    old_to_merged: dict[int, int] = {}
    dropped_siblings: set[int] = set()
    n_groups = 0
    bytes_saved = 0.0

    for gkey, sibs in groups_map.items():
        if len(sibs) < 2:
            continue
        n_groups += 1
        anchor = sibs[0]
        for s in sibs[1:]:
            dropped_siblings.add(s.id)
            old_to_merged[s.id] = anchor.id

        w_sum = sum(float(s.W_fwd) for s in sibs)
        x_bytes = float(anchor.attrs.get("act_in_bytes", 0.0))
        p_sum = sum(float(s.attrs.get("param_bytes", 0.0)) for s in sibs)
        y_sum = sum(float(s.attrs.get("out_bytes", 0.0)) for s in sibs)
        q_unfused = sum(float(s.Q_fwd) for s in sibs)
        q_comp = x_bytes + p_sum + y_sum
        bytes_saved += max(0.0, q_unfused - q_comp)

        req_in = any(s.requires_grad_in for s in sibs)
        req_p = any(s.requires_grad_param for s in sibs)
        has_bias = any(bool(s.attrs.get("has_bias", False)) for s in sibs)

        if gkey[0] == "linear":
            batch, m, k = int(anchor.attrs["batch"]), int(anchor.attrs["m"]), int(anchor.attrs["k"])
            n_tot = sum(int(s.attrs["n"]) for s in sibs)
            hbm_fast = max(float(device.sram_bytes), float(device.sm_sram_bytes))
            q_hk = _hong_kung_gemm_io(m, n_tot, k, batch, b_elem, q_comp, hbm_fast)
            new_attrs = {
                **anchor.attrs,
                "n": n_tot,
                "has_bias": has_bias,
                "is_linear": True,
                "act_in_bytes": x_bytes,
                "param_bytes": p_sum,
                "out_bytes": y_sum,
            }
            kind = "gemm"
            name = "linear"
        else:
            cout_tot = sum(int(s.attrs["c_out"]) for s in sibs)
            q_hk = q_comp
            new_attrs = {
                **anchor.attrs,
                "c_out": cout_tot,
                "has_bias": has_bias,
                "act_in_bytes": x_bytes,
                "param_bytes": p_sum,
                "out_bytes": y_sum,
            }
            kind = "conv"
            name = "convolution"

        merged_first[anchor.id] = OpNode(
            id=anchor.id,
            name=name,
            kind=kind,
            W_fwd=w_sum,
            W_bwd_dx=w_sum if req_in else 0.0,
            W_bwd_dw=w_sum if req_p else 0.0,
            Q_fwd=q_comp,
            Q_bwd_store=y_sum * (2.0 if req_in else 1.0) + x_bytes + (p_sum if req_p else 0.0),
            Q_bwd_remat=y_sum * (2.0 if req_in else 1.0) + (p_sum if req_p else 0.0),
            Q_hk_fwd=q_hk,
            Q_hk_bwd=(q_hk if req_in else 0.0) + (q_hk if req_p else 0.0) or q_comp,
            act_save_bytes=x_bytes,
            remat_flops=w_sum,
            tau_fwd=1.0,
            tau_bwd=1.0 if (req_in or req_p) else 0.0,
            parents=anchor.parents,
            requires_grad_in=req_in,
            requires_grad_param=req_p,
            attrs=new_attrs,
        )

    if not merged_first:
        return nodes, 0, 0.0

    new_nodes = [merged_first.get(n.id, n) for n in nodes if n.id not in dropped_siblings]
    return _reindex_nodes(new_nodes, old_to_merged), n_groups, bytes_saved


def _canonicalize_manual_sdpa_patterns(
    nodes: list[OpNode],
    device: GPU,
    b_elem: int,
) -> tuple[list[OpNode], int, float]:
    """Collapse manual `(Q @ K^T [* scale]) -> softmax -> @ V` subgraphs into canonical fused `sdpa`.

    Unifies manual eager attention, `F.scaled_dot_product_attention`, and `flash_attn_func`
    onto the exact same `OpNode` FLOPs, compulsory QKVO bytes, and Hong-Kung SRAM spill.
    """
    if len(nodes) < 3:
        return nodes, 0, 0.0

    use_count: dict[int, int] = {n.id: 0 for n in nodes}
    for n in nodes:
        for p in n.parents:
            if p in use_count:
                use_count[p] += 1
    by_id = {n.id: n for n in nodes}

    consumed: set[int] = set()
    replacements: dict[int, OpNode] = {}
    old_to_new: dict[int, int] = {}
    n_collapsed = 0
    bytes_saved = 0.0
    hbm_fast = max(float(device.sram_bytes), float(device.sm_sram_bytes))

    for av in reversed(nodes):
        if av.id in consumed or av.kind != "gemm" or av.name not in ("bmm", "matmul") or av.requires_grad_param:
            continue
        av_shapes = av.attrs.get("in_shapes", ())
        if len(av_shapes) < 2 or len(av_shapes[0]) < 2 or len(av_shapes[1]) < 2:
            continue

        # Find softmax parent of `av`
        sm_node: OpNode | None = None
        for pid in av.parents:
            cand = by_id.get(pid)
            if cand is not None and "softmax" in cand.name and use_count.get(cand.id, 0) == 1:
                sm_node = cand
                break
        if sm_node is None or len(sm_node.parents) != 1:
            continue

        # Walk through optional scalar scale (`mul`/`div`/`true_divide`) or causal `masked_fill`
        mid_nodes: list[OpNode] = []
        is_causal = False
        cur_p = by_id.get(sm_node.parents[0])
        while (
            cur_p is not None
            and cur_p.id not in consumed
            and use_count.get(cur_p.id, 0) == 1
            and cur_p.name in ("mul", "div", "true_divide", "masked_fill")
            and not cur_p.requires_grad_param
            and len(cur_p.parents) == 1
        ):
            if cur_p.name == "masked_fill":
                is_causal = True
            mid_nodes.append(cur_p)
            cur_p = by_id.get(cur_p.parents[0])

        if cur_p is None or cur_p.kind != "gemm" or cur_p.name not in ("bmm", "matmul") or cur_p.requires_grad_param:
            continue
        if use_count.get(cur_p.id, 0) != 1:
            continue
        qk_node = cur_p
        qk_shapes = qk_node.attrs.get("in_shapes", ())
        if len(qk_shapes) < 2 or len(qk_shapes[0]) < 2 or len(qk_shapes[1]) < 2:
            continue

        # Optional pre-scaled Q (`(Q * scale) @ K^T`)
        pre_scale_nodes: list[OpNode] = []
        for q_pid in qk_node.parents:
            qc = by_id.get(q_pid)
            if (
                qc is not None
                and qc.id not in consumed
                and use_count.get(qc.id, 0) == 1
                and qc.name in ("mul", "div", "true_divide")
                and not qc.requires_grad_param
                and len(qc.attrs.get("in_shapes", ())) == 1
            ):
                pre_scale_nodes.append(qc)

        q_shp, kt_shp = qk_shapes[0], qk_shapes[1]
        v_shp = av_shapes[1]
        n_q = int(q_shp[-2])
        d_qk = int(q_shp[-1])
        n_kv = int(kt_shp[-1])
        d_v = int(v_shp[-1])
        if int(kt_shp[-2]) != d_qk or int(v_shp[-2]) != n_kv or int(av_shapes[0][-2]) != n_q:
            continue

        b_heads = 1
        for s in q_shp[:-2]:
            b_heads *= int(s)

        pattern_ids = {qk_node.id, sm_node.id, *(m.id for m in mid_nodes), *(p.id for p in pre_scale_nodes)}
        ext_parents: set[int] = set()
        for pid in (*qk_node.parents, *av.parents, *(p for ps in pre_scale_nodes for p in ps.parents)):
            if pid not in pattern_ids and pid != av.id:
                ext_parents.add(pid)

        factor = 1.0 if is_causal else 2.0
        w_tc = factor * float(b_heads * n_q * n_kv * (d_qk + d_v))
        w_sm = (0.5 if is_causal else 1.0) * float(6 * b_heads * n_q * n_kv)
        w_sdpa = w_tc + w_sm

        # Deduplicate Q/K/V base roots if they come from a single packed QKV tensor vs separate tensors
        qkv_base_vns = list(qk_node.attrs.get("in_base_vns", ())) + list(av.attrs.get("in_base_vns", ())[1:])
        q_bytes = float(b_heads * n_q * d_qk * b_elem)
        k_bytes = float(torch_meter._prod(kt_shp) * b_elem)
        v_bytes = float(torch_meter._prod(v_shp) * b_elem)
        out_b = float(b_heads * n_q * d_v * b_elem)
        q_in = q_bytes + k_bytes + v_bytes
        q_fwd = q_in + out_b
        q_hk = _hong_kung_sdpa_io(b_heads, n_q, n_kv, d_qk, b_elem, q_fwd, hbm_fast, is_causal)

        q_unfused = sum(by_id[i].Q_fwd for i in (*pattern_ids, av.id))
        bytes_saved += max(0.0, q_unfused - q_fwd)
        n_collapsed += 1

        req_in = any(by_id[i].requires_grad_in for i in (*pattern_ids, av.id))
        for pid in pattern_ids:
            consumed.add(pid)
            old_to_new[pid] = av.id

        replacements[av.id] = OpNode(
            id=av.id,
            name="scaled_dot_product_attention",
            kind="sdpa",
            W_fwd=w_sdpa,
            W_bwd_dx=2.5 * w_sdpa if req_in else 0.0,
            W_bwd_dw=0.0,
            Q_fwd=q_fwd,
            Q_bwd_store=out_b * (2.0 if req_in else 1.0) + q_in,
            Q_bwd_remat=out_b * (2.0 if req_in else 1.0),
            Q_hk_fwd=q_hk,
            Q_hk_bwd=2.5 * q_hk if req_in else q_fwd,
            act_save_bytes=q_in,
            remat_flops=w_sdpa,
            tau_fwd=1.0,
            tau_bwd=1.0 if req_in else 0.0,
            parents=tuple(sorted(ext_parents)),
            requires_grad_in=req_in,
            requires_grad_param=False,
            attrs={
                "b_heads": b_heads,
                "m": n_q,
                "n": n_kv,
                "d": d_qk,
                "is_causal": is_causal,
                "act_in_bytes": q_in,
                "param_bytes": 0.0,
                "out_bytes": out_b,
                "unit_flops": {"tensor": w_tc, "alu": 0.4 * w_sm, "sfu": 0.6 * w_sm},
                "qkv_roots": tuple(qkv_base_vns),
            },
        )

    if not replacements:
        return nodes, 0, 0.0

    new_nodes = [replacements.get(n.id, n) for n in nodes if n.id not in consumed]
    return _reindex_nodes(new_nodes, old_to_new), n_collapsed, bytes_saved


def _canonicalize_eval_bn_folding(
    nodes: list[OpNode],
    live_param_bytes: float,
) -> tuple[list[OpNode], float, int, float]:
    """Fold inference-mode (`eval`) BatchNorm into its single-consumer preceding Conv or Linear node."""
    if len(nodes) < 2:
        return nodes, live_param_bytes, 0, 0.0

    use_count: dict[int, int] = {n.id: 0 for n in nodes}
    for n in nodes:
        for p in n.parents:
            if p in use_count:
                use_count[p] += 1
    by_id = {n.id: n for n in nodes}

    dropped_bn: set[int] = set()
    updated_conv: dict[int, OpNode] = {}
    old_to_conv: dict[int, int] = {}
    n_folded = 0
    flops_saved = 0.0

    for n in nodes:
        if "batch_norm" not in n.name or len(n.parents) != 1:
            continue
        p_id = n.parents[0]
        p_node = updated_conv.get(p_id, by_id.get(p_id))
        if p_node is None or use_count.get(p_id, 0) != 1:
            continue
        if not (p_node.kind == "conv" or (p_node.kind == "gemm" and p_node.attrs.get("is_linear", False))):
            continue

        bn_param_b = float(n.attrs.get("param_bytes", 0.0))
        had_bias = bool(p_node.attrs.get("has_bias", False))
        added_bias_b = 0.0 if had_bias else 0.5 * bn_param_b
        live_param_bytes = max(0.0, live_param_bytes - bn_param_b + added_bias_b)

        cp = copy.copy(p_node)
        cp.Q_fwd = float(p_node.Q_fwd) + added_bias_b
        cp.Q_hk_fwd = max(float(p_node.Q_hk_fwd), cp.Q_fwd)
        cp.attrs = {
            **p_node.attrs,
            "has_bias": True,
            "param_bytes": float(p_node.attrs.get("param_bytes", 0.0)) + added_bias_b,
        }
        updated_conv[p_id] = cp
        dropped_bn.add(n.id)
        old_to_conv[n.id] = p_id
        n_folded += 1
        flops_saved += float(n.W_fwd)

    if not dropped_bn:
        return nodes, live_param_bytes, 0, 0.0

    new_nodes = [updated_conv.get(n.id, n) for n in nodes if n.id not in dropped_bn]
    return _reindex_nodes(new_nodes, old_to_conv), live_param_bytes, n_folded, flops_saved


def trace_canonical_dag(
    model: nn.Module,
    example_input: Any,
    dtype: Any = torch.float32,
    gpu: GPU | None = None,
    input_requires_grad: bool = False,
    custom_ops: Mapping[Any, CustomOpSpec] | Sequence[CustomOpSpec] | None = None,
    custom_modules: Mapping[Any, CustomModuleSpec] | Sequence[CustomModuleSpec] | None = None,
    decompose_refs: bool = True,
    eval_mode: bool = True,
) -> tuple[ComputeDAG, dict[str, Any]]:
    """Trace an `nn.Module` and canonicalize it into its implementation-invariant optimal ComputeDAG `G*`."""
    g = gpu or GPU_PRESETS["rtx5090_measured"]
    target_dtype = torch_meter._parse_dtype(dtype)
    b_elem = int(max(1, math.ceil(dtype_bytes(target_dtype))))

    m_trace = cast_module_for_meta(model, target_dtype, training=(not eval_mode))
    hbm_fast_bytes = max(float(g.sram_bytes), float(g.sm_sram_bytes))
    meter = _CanonicalTraceMeter(sm_sram_bytes=hbm_fast_bytes, b_elem=b_elem, input_requires_grad=input_requires_grad)
    meter.register_params(m_trace)

    err = None
    out_val = None
    with meta_trace_guards(target_dtype), decompose_custom_refs_context(decompose_refs), intercept_custom_ops(
        m_trace, custom_ops=custom_ops, custom_modules=custom_modules, enabled=True
    ):
        with FakeTensorMode(allow_non_fake_inputs=True):
            pos_in, kw_in = materialize_meta_inputs(example_input, target_dtype)
            meter.register_model_inputs((pos_in, kw_in))
            with bind_active_tracer(meter), meter, torch.no_grad():
                try:
                    out_val = m_trace(*pos_in, **kw_in)
                except Exception as exc:
                    err = repr(exc)[:240]

    # Collect live output roots & deduplicated materialized output bytes.
    # Identity / pure metadata views of model inputs or parameters (`producer_nid is None` and `const_kind is None`)
    # require zero HBM write transfers.
    out_seen_vns: set[int] = set()
    out_bytes = 0.0
    live_leaf_nids: set[int] = set()
    for ot in torch_meter._iter_tensors(out_val):
        inf = meter._get_info(ot)
        if inf.producer_nid is not None:
            live_leaf_nids.add(inf.producer_nid)
            if inf.base_vn not in out_seen_vns and inf.const_kind is None:
                out_seen_vns.add(inf.base_vn)
                out_bytes += float(inf.nbytes)
        elif inf.const_kind is not None:
            # Synthesized constant output (e.g. `x - x -> 0`) materializes output tensor without reading inputs.
            out_bytes += float(torch_meter._tensor_nbytes(ot))

    live_nodes, dce_pruned = _prune_dead_nodes(meter.nodes, live_leaf_nids)

    # Recompute compulsory input & parameter bytes strictly across surviving live_nodes after DCE!
    surviving_dense_param_vns: set[int] = set()
    surviving_sparse_param_bytes: dict[int, int] = {}
    surviving_input_vns: set[int] = set()
    for ln in live_nodes:
        sp_pair = ln.attrs.get("sparse_param_vn_bytes")
        sp_vn = sp_pair[0] if sp_pair is not None else None
        if sp_pair is not None:
            p_cap = meter.param_bytes_by_vn.get(sp_vn, sp_pair[1])
            surviving_sparse_param_bytes[sp_vn] = min(p_cap, surviving_sparse_param_bytes.get(sp_vn, 0) + int(sp_pair[1]))
        for bvn in ln.attrs.get("in_base_vns", ()):
            if bvn in meter.ext_inputs_bytes:
                surviving_input_vns.add(bvn)
            elif bvn in meter.param_bytes_by_vn and bvn != sp_vn:
                surviving_dense_param_vns.add(bvn)

    in_bytes = float(sum(meter.ext_inputs_bytes[vn] for vn in surviving_input_vns))
    live_param_bytes = float(
        sum(meter.param_bytes_by_vn[vn] for vn in surviving_dense_param_vns)
        + sum(nb for vn, nb in surviving_sparse_param_bytes.items() if vn not in surviving_dense_param_vns)
    )

    # Pass 0a: Collapse manual `(Q @ K^T) * scale -> softmax -> @ V` into canonical fused `sdpa`
    nodes_sdpa, n_sdpa_collapsed, sdpa_saved_bytes = _canonicalize_manual_sdpa_patterns(live_nodes, g, b_elem)

    # Pass 0b: Fold inference-mode `Conv/Linear + BatchNorm` into preceding `Conv/Linear`
    nodes_bn, live_param_bytes, n_bn_folded, bn_saved_flops = _canonicalize_eval_bn_folding(
        nodes_sdpa, live_param_bytes
    )

    # Pass A: Flatten associative MatMul chains & apply optimal Matrix-Chain DP
    nodes_assoc, n_reassoc, assoc_saved_flops = _canonicalize_assoc_matmul_trees(nodes_bn, g, b_elem)

    # Pass B: Merge sibling shared-input Linear / 1x1-Conv projections
    nodes_merged, n_merged_groups, merged_saved_bytes = _canonicalize_shared_input_projections(nodes_assoc, g, b_elem)

    dt_str = str(target_dtype).replace("torch.", "")
    raw_canon_dag = ComputeDAG(
        name=model.__class__.__name__,
        nodes=nodes_merged,
        dtype=dt_str,
        param_bytes=live_param_bytes,
        input_bytes=in_bytes,
        output_bytes=out_bytes,
        notes={
            "is_canonical": True,
            "trace_error": err,
            "n_view_ops": meter.n_views,
            "custom_ops_used": dict(meter.custom_ops_used),
            "auto_inferred_ops": dict(meter.auto_inferred_ops),
            "dynamic_ops_used": dict(meter.dynamic_ops_used),
        },
    )

    # Pass C: Fuse pointwise/residual chains into canonical optimal stage DAG `G*`
    g_star = fuse_stage_dag(raw_canon_dag)
    g_star.notes["is_canonical"] = True

    stats = {
        "zero_identity_eliminated_ops": meter.zero_identity_eliminated_ops,
        "zero_identity_eliminated_GFLOP": meter.zero_identity_eliminated_flops / 1e9,
        "cse_eliminated_ops": meter.cse_eliminated_ops,
        "cse_eliminated_GFLOP": meter.cse_eliminated_flops / 1e9,
        "dce_pruned_ops": dce_pruned,
        "manual_sdpa_collapsed": n_sdpa_collapsed,
        "manual_sdpa_saved_MB": sdpa_saved_bytes / 1e6,
        "eval_bn_folded": n_bn_folded,
        "eval_bn_saved_GFLOP": bn_saved_flops / 1e9,
        "assoc_chains_canonicalized": n_reassoc,
        "assoc_saved_GFLOP": assoc_saved_flops / 1e9,
        "shared_input_groups_fused": n_merged_groups,
        "shared_input_saved_MB": merged_saved_bytes / 1e6,
        "canonical_stages": len(g_star.nodes),
    }
    g_star.notes["canonical_stats"] = stats
    return g_star, stats


def canonicalize_dag(dag: ComputeDAG, device: GPU | None = None) -> ComputeDAG:
    """Canonicalize an already-built ComputeDAG (associative chains + sibling projections + stage fusion)."""
    if dag.notes.get("is_canonical"):
        return dag
    g = device or GPU_PRESETS["rtx5090_measured"]
    b_elem = int(max(1, math.ceil(dtype_bytes(dag.dtype))))
    n1, n_reassoc, assoc_saved = _canonicalize_assoc_matmul_trees(list(dag.nodes), g, b_elem)
    n2, n_merged, merged_saved = _canonicalize_shared_input_projections(n1, g, b_elem)
    mid = ComputeDAG(
        name=dag.name,
        nodes=n2,
        dtype=dag.dtype,
        param_bytes=dag.param_bytes,
        input_bytes=dag.input_bytes,
        output_bytes=dag.output_bytes,
        notes={**dag.notes, "is_canonical": True},
    )
    g_star = fuse_stage_dag(mid)
    g_star.notes["is_canonical"] = True
    g_star.notes["canonical_stats"] = {
        "assoc_chains_canonicalized": n_reassoc,
        "assoc_saved_GFLOP": assoc_saved / 1e9,
        "shared_input_groups_fused": n_merged,
        "shared_input_saved_MB": merged_saved / 1e6,
        "canonical_stages": len(g_star.nodes),
    }
    return g_star


def evaluate_canonical_bounds(
    g_star: ComputeDAG,
    device: GPU,
    phase: str = "forward",
) -> dict[str, Any]:
    """Evaluate implementation-invariant persistent-kernel floor and optimal stage floor on `G*`.

    Key invariance guarantee:
      - `W_opt_flops`: total canonical FLOPs after zero/identity elimination, CSE/LICM, DCE, and associative DP.
      - `Q_opt_min_bytes`: boundary compulsory I/O (`input + output + live_params`) bounded below by
        any single fused stage's Hong-Kung SRAM spill (`max_i Q_hk(i)`), completely independent of
        how many intermediate stages an unfused implementation wrote to HBM.
      - `S_persistent`: 1 persistent kernel launch for forward (2 for train), completely independent of
        how many unfused eager kernels an implementation launched.
    """
    canon = canonicalize_dag(g_star, device=device)
    f_eff = float(device.peak_flops(canon.dtype))
    bw = float(device.BW)
    tau_g = float(device.tau_graph)
    nodes = canon.nodes
    is_fwd = phase in ("fwd", "forward")

    w_fwd = sum(float(n.W_fwd) for n in nodes)
    q_compulsory_fwd = float(canon.input_bytes + canon.output_bytes + canon.param_bytes)
    q_max_op_hk_fwd = max((float(n.Q_hk_fwd) for n in nodes if n.Q_hk_fwd > n.Q_fwd), default=0.0)
    q_min_fwd = max(q_compulsory_fwd, q_max_op_hk_fwd)
    s_persist_fwd = 1.0 if nodes else 0.0

    t_abs_fwd = max(w_fwd / f_eff, q_min_fwd / bw, s_persist_fwd * tau_g)
    t_stage_fwd = sum(max(n.W_fwd / f_eff, max(n.Q_fwd, n.Q_hk_fwd) / bw, n.tau_fwd * tau_g) for n in nodes) if nodes else 0.0

    if is_fwd:
        w_tot = w_fwd
        q_min = q_min_fwd
        s_persist = s_persist_fwd
        t_abs = t_abs_fwd
        t_stage = t_stage_fwd
    else:
        w_bwd = sum((float(n.W_bwd_dx) if n.requires_grad_in else 0.0) + float(n.W_bwd_dw) for n in nodes)
        w_tot = w_fwd + w_bwd
        # Compulsory train boundary I/O: forward read (in+params) + fwd write (out) + bwd read (dout) + bwd write (dparams + din)
        has_din = any(n.requires_grad_in for n in nodes[:1])
        q_bwd_boundary = float(canon.output_bytes + canon.param_bytes + (canon.input_bytes if has_din else 0.0))
        q_max_op_hk_bwd = max((float(n.Q_hk_bwd) for n in nodes if n.Q_hk_bwd > n.Q_fwd), default=0.0)
        q_min = max(q_compulsory_fwd + q_bwd_boundary, q_max_op_hk_fwd + q_max_op_hk_bwd)
        s_persist = 2.0 if nodes else 0.0
        t_abs = max(w_tot / f_eff, q_min / bw, s_persist * tau_g)
        t_stage_bwd = (
            sum(
                max(
                    ((n.W_bwd_dx if n.requires_grad_in else 0.0) + n.W_bwd_dw) / f_eff,
                    n.Q_bwd_remat / bw,
                    n.tau_bwd * tau_g,
                )
                for n in nodes
            )
            if nodes
            else 0.0
        )
        t_stage = t_stage_fwd + t_stage_bwd

    binding = max(
        {"compute": w_tot / f_eff, "memory": q_min / bw, "serial": s_persist * tau_g}.items(),
        key=lambda kv: kv[1],
    )[0]

    return {
        "model": canon.name,
        "device": device.name,
        "dtype": canon.dtype,
        "phase": "forward" if is_fwd else "train",
        "W_canonical_GFLOP": w_tot / 1e9,
        "Q_canonical_min_MB": q_min / 1e6,
        "S_persistent_steps": s_persist,
        "n_canonical_stages": len(nodes),
        "T_canonical_abs_us": t_abs * 1e6,
        "T_canonical_stage_us": t_stage * 1e6,
        "binding": binding,
        "canonical_dag": canon,
        "canonical_stats": canon.notes.get("canonical_stats", {}),
    }


def canonical_report(
    model: nn.Module,
    input_shape: Any,
    gpu: GPU | None = None,
    dtype: Any = "fp32",
    phase: str = "forward",
    custom_ops: Mapping[Any, CustomOpSpec] | Sequence[CustomOpSpec] | None = None,
    custom_modules: Mapping[Any, CustomModuleSpec] | Sequence[CustomModuleSpec] | None = None,
) -> dict[str, Any]:
    """Compare a model's raw traced bounds against its optimal canonical ComputeDAG `G*`."""
    g = gpu or GPU_PRESETS["rtx5090_measured"]
    raw = torch_meter.analyze(
        model, input_shape, g, quiet=True, dtype=dtype, custom_ops=custom_ops, custom_modules=custom_modules
    )
    g_star, stats = trace_canonical_dag(
        model,
        input_shape,
        dtype=dtype,
        gpu=g,
        input_requires_grad=(phase not in ("fwd", "forward")),
        custom_ops=custom_ops,
        custom_modules=custom_modules,
    )
    canon_ev = evaluate_canonical_bounds(g_star, g, phase=phase)
    trace_err = g_star.notes.get("trace_error")
    is_fwd = phase in ("fwd", "forward")
    if is_fwd:
        w_raw_cmp = float(raw["W_GFLOP"])
        t_raw_stage_cmp = float(raw["T_stage_fwd_us"])
        t_raw_eager_cmp = float(raw["T_eager_us"])
    else:
        raw_dag = dag_from_torch_module(
            model,
            input_shape,
            dtype=dtype,
            gpu=g,
            input_requires_grad=True,
            custom_ops=custom_ops,
            custom_modules=custom_modules,
        )
        raw_dag_ev = evaluate_dag_bounds(raw_dag, g, phase="train_store" if phase == "train" else phase)
        w_raw_cmp = float(raw_dag_ev["W_tot_GFLOP"])
        t_raw_stage_cmp = float(raw_dag_ev["T_stage_us"])
        t_raw_eager_cmp = float(raw_dag_ev["T_eager_us"])

    return {
        **canon_ev,
        "ok": bool(raw.get("ok", True)) and (trace_err is None),
        "trace_error": trace_err or raw.get("error"),
        "W_raw_GFLOP": w_raw_cmp,
        "W_raw_fwd_GFLOP": raw["W_GFLOP"],
        "W_eliminated_GFLOP": max(0.0, w_raw_cmp - canon_ev["W_canonical_GFLOP"]),
        "Q_raw_fused_MB": raw["Q_fused_MB"],
        "T_raw_stage_fwd_us": raw["T_stage_fwd_us"],
        "T_raw_stage_phase_us": t_raw_stage_cmp,
        "T_raw_eager_us": t_raw_eager_cmp,
        "raw_stages": raw["n_stages"],
        "raw_kernels": raw["n_kernels"],
        "stage_speedup_to_optimal_x": t_raw_stage_cmp / max(canon_ev["T_canonical_stage_us"], 1e-12),
        "eager_speedup_to_abs_x": t_raw_eager_cmp / max(canon_ev["T_canonical_abs_us"], 1e-12),
        "canonical_stats": stats,
    }


def optimize_fx_module(
    model: nn.Module,
    example_input: Any,
) -> tuple[torch.fx.GraphModule, dict[str, Any]]:
    """Transform an FX-traceable `nn.Module` into an executable optimal `torch.fx.GraphModule`.

    Applies semantics-preserving rewrites directly on the PyTorch FX graph:
      1. Zero / One algebraic identity elimination (`0 + x -> x`, `0 * x -> 0`, `1 * x -> x`, `x - x -> 0`).
      2. Common Subexpression Elimination (CSE) across pure functional/method/module calls.
      3. Horizontal fusion of sibling `nn.Linear` modules sharing the same input tensor into one wider `nn.Linear` + `split`.
      4. Matrix-chain reassociation `(X @ W1) @ W2 -> X @ (W1 @ W2)` when `W_opt < W_direct`.
      5. Dead-Code Elimination (DCE).
    """
    import operator
    import torch.fx as fx
    from torch.fx.passes.shape_prop import ShapeProp

    gm = fx.symbolic_trace(copy.deepcopy(model).eval())
    ex_shape = tuple(example_input.shape) if torch.is_tensor(example_input) else tuple(example_input)
    ex_dtype = example_input.dtype if torch.is_tensor(example_input) else torch.float32
    ex_cpu = example_input.detach().cpu() if torch.is_tensor(example_input) else torch.zeros(*ex_shape, dtype=ex_dtype)
    ShapeProp(gm).propagate(ex_cpu)

    modules = dict(gm.named_modules())
    zero_nodes: set[fx.Node] = set()
    one_nodes: set[fx.Node] = set()
    zero_elim = 0
    cse_elim = 0
    bn_folded = 0
    fused_linears = 0
    reassoc_chains = 0

    # Pass 0: Fold inference Conv+BatchNorm and Linear+BatchNorm modules
    from torch.nn.utils.fusion import fuse_conv_bn_eval, fuse_linear_bn_eval

    for node in list(gm.graph.nodes):
        if node.op == "call_module" and len(node.args) == 1 and isinstance(node.args[0], fx.Node):
            bn_mod = modules.get(str(node.target))
            prev_node = node.args[0]
            if (
                isinstance(bn_mod, nn.modules.batchnorm._BatchNorm)
                and not bn_mod.training
                and prev_node.op == "call_module"
                and len(prev_node.users) == 1
            ):
                p_mod = modules.get(str(prev_node.target))
                if isinstance(p_mod, nn.modules.conv._ConvNd) and not getattr(p_mod, "transposed", False):
                    fused_c = fuse_conv_bn_eval(p_mod, bn_mod)
                    f_name = f"_proofline_folded_conv_bn_{bn_folded}"
                    bn_folded += 1
                    gm.add_submodule(f_name, fused_c)
                    with gm.graph.inserting_before(node):
                        f_call = gm.graph.call_module(f_name, prev_node.args, prev_node.kwargs)
                    node.replace_all_uses_with(f_call)
                elif isinstance(p_mod, nn.Linear):
                    fused_l = fuse_linear_bn_eval(p_mod, bn_mod)
                    f_name = f"_proofline_folded_linear_bn_{bn_folded}"
                    bn_folded += 1
                    gm.add_submodule(f_name, fused_l)
                    with gm.graph.inserting_before(node):
                        f_call = gm.graph.call_module(f_name, prev_node.args, prev_node.kwargs)
                    node.replace_all_uses_with(f_call)

    gm.graph.eliminate_dead_code()
    modules = dict(gm.named_modules())

    def _same_meta(n_out: fx.Node, n_rep: fx.Node) -> bool:
        tm_o = n_out.meta.get("tensor_meta")
        tm_r = n_rep.meta.get("tensor_meta")
        if tm_o is None or tm_r is None:
            return False
        return tuple(tm_o.shape) == tuple(tm_r.shape) and tm_o.dtype == tm_r.dtype

    # Pass 1: Zero / One algebraic identities (preserving broadcast shapes, dtype promotion, and alpha!=1)
    for node in list(gm.graph.nodes):
        if node.op == "call_function":
            if node.target in (torch.zeros, torch.zeros_like):
                zero_nodes.add(node)
            elif node.target in (torch.ones, torch.ones_like):
                one_nodes.add(node)
            elif node.target in (operator.add, torch.add) and len(node.args) >= 2:
                a, b = node.args[0], node.args[1]
                alpha = node.kwargs.get("alpha", 1)
                alpha_is_one = isinstance(alpha, (int, float)) and float(alpha) == 1.0
                if a in zero_nodes and alpha_is_one and isinstance(b, fx.Node) and _same_meta(node, b):
                    node.replace_all_uses_with(b)
                    zero_elim += 1
                elif b in zero_nodes and isinstance(a, fx.Node) and _same_meta(node, a):
                    node.replace_all_uses_with(a)
                    zero_elim += 1
                elif isinstance(b, (int, float)) and float(b) == 0.0 and isinstance(a, fx.Node) and _same_meta(node, a):
                    node.replace_all_uses_with(a)
                    zero_elim += 1
            elif node.target in (operator.sub, torch.sub) and len(node.args) >= 2:
                a, b = node.args[0], node.args[1]
                alpha = node.kwargs.get("alpha", 1)
                alpha_is_one = isinstance(alpha, (int, float)) and float(alpha) == 1.0
                if a is b and alpha_is_one and isinstance(a, fx.Node):
                    with gm.graph.inserting_before(node):
                        z = gm.graph.call_function(torch.zeros_like, (a,))
                    z.meta["tensor_meta"] = node.meta.get("tensor_meta")
                    zero_nodes.add(z)
                    node.replace_all_uses_with(z)
                    zero_elim += 1
                elif b in zero_nodes and isinstance(a, fx.Node) and _same_meta(node, a):
                    node.replace_all_uses_with(a)
                    zero_elim += 1
            elif node.target in (operator.mul, torch.mul) and len(node.args) >= 2:
                a, b = node.args[0], node.args[1]
                if a in zero_nodes and isinstance(a, fx.Node) and _same_meta(node, a):
                    node.replace_all_uses_with(a)
                    zero_elim += 1
                elif b in zero_nodes and isinstance(b, fx.Node) and _same_meta(node, b):
                    node.replace_all_uses_with(b)
                    zero_elim += 1
                elif (a in zero_nodes or b in zero_nodes) and node.meta.get("tensor_meta") is not None:
                    tm_m = node.meta["tensor_meta"]
                    ref_in = a if isinstance(a, fx.Node) else b
                    if isinstance(ref_in, fx.Node):
                        with gm.graph.inserting_before(node):
                            zm = gm.graph.call_method("new_zeros", (ref_in, tuple(tm_m.shape)), {"dtype": tm_m.dtype})
                        zm.meta["tensor_meta"] = tm_m
                        zero_nodes.add(zm)
                        node.replace_all_uses_with(zm)
                        zero_elim += 1
                elif a in one_nodes and isinstance(b, fx.Node) and _same_meta(node, b):
                    node.replace_all_uses_with(b)
                    zero_elim += 1
                elif b in one_nodes and isinstance(a, fx.Node) and _same_meta(node, a):
                    node.replace_all_uses_with(a)
                    zero_elim += 1
                elif isinstance(b, (int, float)) and float(b) == 1.0 and isinstance(a, fx.Node) and _same_meta(node, a):
                    node.replace_all_uses_with(a)
                    zero_elim += 1
        elif node.op == "call_module":
            mod = modules.get(str(node.target))
            if isinstance(mod, nn.Linear) and mod.bias is None and node.args and node.args[0] in zero_nodes:
                tm = node.meta.get("tensor_meta")
                if tm is not None:
                    with gm.graph.inserting_before(node):
                        z2 = gm.graph.call_method("new_zeros", (node.args[0], tuple(tm.shape)), {"dtype": tm.dtype})
                    z2.meta["tensor_meta"] = tm
                    zero_nodes.add(z2)
                    node.replace_all_uses_with(z2)
                    zero_elim += 1

    gm.graph.eliminate_dead_code()

    # Pass 2: Hash-consing CSE over strictly pure deterministic FX nodes
    cse_env: dict[Any, fx.Node] = {}
    for node in list(gm.graph.nodes):
        if node.op in ("call_function", "call_method"):
            tname = str(getattr(node.target, "__name__", node.target))
            if tname in _IMPURE_RANDOM_OPS or tname.endswith("_") or "rand" in tname or "dropout" in tname:
                continue
            key = (
                node.op,
                node.target,
                tuple(a if not isinstance(a, list) else tuple(a) for a in node.args),
                tuple(sorted(node.kwargs.items())),
            )
            existing = cse_env.get(key)
            if existing is not None:
                node.replace_all_uses_with(existing)
                cse_elim += 1
            else:
                cse_env[key] = node
        elif node.op == "call_module":
            mod = modules.get(str(node.target))
            if isinstance(mod, (nn.Linear, nn.Conv2d, nn.LayerNorm, nn.ReLU, nn.GELU, nn.SiLU)):
                key = ("call_module", node.target, node.args, tuple(sorted(node.kwargs.items())))
                existing = cse_env.get(key)
                if existing is not None:
                    node.replace_all_uses_with(existing)
                    cse_elim += 1
                else:
                    cse_env[key] = node

    gm.graph.eliminate_dead_code()

    # Pass 3: Reassociate `(X @ W1) @ W2 -> X @ (W1 @ W2)` on `matmul`/`mm` chains when FLOP-beneficial
    ShapeProp(gm).propagate(ex_cpu)
    for node in list(gm.graph.nodes):
        if node.op == "call_function" and node.target in (operator.matmul, torch.matmul, torch.mm) and len(node.args) == 2:
            lhs, rhs = node.args
            if (
                isinstance(lhs, fx.Node)
                and isinstance(rhs, fx.Node)
                and lhs.op == "call_function"
                and lhs.target in (operator.matmul, torch.matmul, torch.mm)
                and len(lhs.users) == 1
                and len(lhs.args) == 2
            ):
                a_node, b_node = lhs.args
                tm_a = a_node.meta.get("tensor_meta") if isinstance(a_node, fx.Node) else None
                tm_b = b_node.meta.get("tensor_meta") if isinstance(b_node, fx.Node) else None
                tm_c = rhs.meta.get("tensor_meta")
                if tm_a is not None and tm_b is not None and tm_c is not None and len(tm_a.shape) == 2 and len(tm_b.shape) == 2 and len(tm_c.shape) == 2:
                    m, k = int(tm_a.shape[0]), int(tm_a.shape[1])
                    p, ncol = int(tm_b.shape[1]), int(tm_c.shape[1])
                    w_lr = 2 * m * k * p + 2 * m * p * ncol
                    w_rl = 2 * k * p * ncol + 2 * m * k * ncol
                    if w_rl < w_lr:
                        with gm.graph.inserting_before(node):
                            bc = gm.graph.call_function(torch.matmul, (b_node, rhs))
                            abc = gm.graph.call_function(torch.matmul, (a_node, bc))
                        node.replace_all_uses_with(abc)
                        reassoc_chains += 1

    gm.graph.eliminate_dead_code()

    # Pass 4: Horizontally fuse sibling `nn.Linear` calls sharing the exact same input `fx.Node`
    by_in_node: dict[fx.Node, list[tuple[fx.Node, nn.Linear]]] = {}
    for node in list(gm.graph.nodes):
        if node.op == "call_module" and len(node.args) == 1 and not node.kwargs and isinstance(node.args[0], fx.Node):
            mod = modules.get(str(node.target))
            if isinstance(mod, nn.Linear):
                by_in_node.setdefault(node.args[0], []).append((node, mod))

    fuse_idx = 0
    for x_node, items in by_in_node.items():
        if len(items) < 2:
            continue
        in_f = items[0][1].in_features
        dt = items[0][1].weight.dtype
        dev = items[0][1].weight.device
        if any(m.in_features != in_f or m.weight.dtype != dt for _, m in items):
            continue
        any_bias = any(m.bias is not None for _, m in items)
        sizes = [m.out_features for _, m in items]
        fused_mod = nn.Linear(in_f, sum(sizes), bias=any_bias, device=dev, dtype=dt)
        with torch.no_grad():
            fused_mod.weight.copy_(torch.cat([m.weight.detach() for _, m in items], dim=0))
            if any_bias:
                biases = [
                    m.bias.detach() if m.bias is not None else torch.zeros(m.out_features, device=dev, dtype=dt)
                    for _, m in items
                ]
                fused_mod.bias.copy_(torch.cat(biases, dim=0))

        mod_attr = f"_proofline_fused_linear_{fuse_idx}"
        fuse_idx += 1
        gm.add_submodule(mod_attr, fused_mod)

        # Insert right after the latest input/preceding dependency before the first sibling consumer
        first_sib = items[0][0]
        with gm.graph.inserting_before(first_sib):
            fused_call = gm.graph.call_module(mod_attr, (x_node,))
            splits = gm.graph.call_function(torch.split, (fused_call, sizes), {"dim": -1})
            for idx, (sib_node, _) in enumerate(items):
                part = gm.graph.call_function(operator.getitem, (splits, idx))
                sib_node.replace_all_uses_with(part)
        fused_linears += 1

    gm.graph.eliminate_dead_code()
    gm.recompile()
    return gm, {
        "eval_bn_folded": bn_folded,
        "zero_identity_eliminated": zero_elim,
        "cse_eliminated": cse_elim,
        "reassociated_matmul_chains": reassoc_chains,
        "fused_shared_input_linear_groups": fused_linears,
    }
