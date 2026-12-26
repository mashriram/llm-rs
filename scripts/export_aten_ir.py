#!/usr/bin/env python3
"""Export a Hugging Face model component to llm-rs Graph IR via torch.export.

The architecture comes from the ORIGINAL transformers implementation: the
module is traced with `torch.export`, decomposed to PyTorch's core ATen
opset, and written as a list of generic `Aten` ops that llm-rs executes on
CUDA / Metal / CPU. No per-model code here or in Rust.

Currently exports the vision path of any HF vision-language model that
implements the standard `get_image_features` API:

    python scripts/export_aten_ir.py vision --model models/gemma4-2b-hf

writes `<model>/vision.ir.json` + `<model>/vision.ir.safetensors`.

The exported graph takes one input, `image`: `[1, 3, S, S]` RGB in [0, 1],
already resized to the square size S recorded in the IR. Everything the HF
image processor does after resizing (rescale/normalize, patchify, padding,
position ids, ...) is folded into the graph, and the whole pipeline is
checked against `get_image_features(**processor(image))` before writing -
export fails loudly if they disagree.
"""

from __future__ import annotations

import argparse
import contextlib
import inspect
import json
import math
import operator
import sys
from pathlib import Path

GRAPH_IR_VERSION = 1


_WHY: list = []  # what an error should also say


def _fail(msg: str) -> "NoReturn":  # type: ignore[name-defined]
    print("; ".join([f"error: {msg}", *_WHY]), file=sys.stderr)
    raise SystemExit(1)


# --------------------------------------------------------------------------
# FX (core ATen) -> llm-rs IR
# --------------------------------------------------------------------------

def lower_exported_program(
    ep,
    input_names,
    prefix,
    *,
    strip_prefix: str = "",
    reuse_weights: set[str] | None = None,
    sym_seq_name: str | None = None,
    attention: dict | None = None,
    positions: dict | None = None,
    folded: dict | None = None,
    products: dict | None = None,
    token_masks: dict | None = None,
):
    """Lower a decomposed `torch.export.ExportedProgram` to IR ops.

    Returns (ops, outputs, weights) where `weights` maps IR weight names to
    tensors that must be saved alongside the graph. When `reuse_weights` is
    provided, parameters whose checkpoint name (after `strip_prefix`) already
    exists in the model's `.safetensors` files are referenced directly with
    zero weight duplication. `attention` ([`classify_attention`]) and
    `positions` ([`absolute_positions`]) describe nodes by name; only what the
    outputs need is written. What a [`_TokenMask`] computes goes into
    `token_masks`, by the name of its attention.
    """
    import torch

    attention, positions, folded = attention or {}, positions or {}, folded or {}
    products = products or {}
    token_masks = {} if token_masks is None else token_masks

    sig = ep.graph_signature
    state = dict(ep.state_dict)
    consts = dict(getattr(ep, "constants", {}) or {})
    param_map = dict(sig.inputs_to_parameters)
    param_map.update(sig.inputs_to_buffers)
    const_map = dict(getattr(sig, "inputs_to_lifted_tensor_constants", {}) or {})

    refs = {}        # fx node name -> ("act"|"weight"|"const"|"sym_seq", ir name)
    weights = {}
    ops = []
    user_inputs = list(sig.user_inputs)
    if len(user_inputs) != len(input_names):
        _fail(f"graph has user inputs {user_inputs}, expected {len(input_names)}")
    for fx_name, ir_name in zip(user_inputs, input_names):
        refs[fx_name] = ("act", ir_name)

    def _strip(n):
        return n[len(strip_prefix):] if (strip_prefix and n.startswith(strip_prefix)) else n

    # Tied parameters share storage: map each storage to a checkpoint name so
    # any alias (e.g. `lm_head.weight` tied to a nested embedding table) is
    # referenced instead of copied - whatever the architecture names it.
    storage_to_ckpt = {}
    if reuse_weights is not None:
        for n, t in list(state.items()) + list(consts.items()):
            if isinstance(t, torch.Tensor) and _strip(n) in reuse_weights:
                try:
                    storage_to_ckpt.setdefault((t.untyped_storage().data_ptr(), t.storage_offset(), tuple(t.shape)), _strip(n))
                except RuntimeError:
                    pass

    def weight_ref(src_name, tensor):
        stripped = _strip(src_name)
        if reuse_weights is not None:
            if stripped in reuse_weights:
                return ("weight", stripped)
            try:
                key = (tensor.untyped_storage().data_ptr(), tensor.storage_offset(), tuple(tensor.shape))
            except RuntimeError:
                key = None
            if key is not None and key in storage_to_ckpt:
                return ("weight", storage_to_ckpt[key])
            # Tied embeddings: PyTorch's state_dict often names the shared tensor
            # `lm_head.weight` while the safetensors file stores `model.embed_tokens.weight`.
            if stripped == "lm_head.weight" and "model.embed_tokens.weight" in reuse_weights:
                return ("weight", "model.embed_tokens.weight")
        name = f"{prefix}.{stripped}"
        weights[name] = tensor.detach().contiguous().clone()
        return ("weight", name)

    def int_arg(x, target):
        """`(a, b)` for the integer `a * seq_len + b`, or None."""
        if isinstance(x, torch.fx.Node):
            kind, v = refs.get(x.name, (None, None))
            if kind == "sym":
                return v
            return (0, int(v)) if kind == "const" and isinstance(v, int) else None
        if isinstance(x, torch.SymInt):
            return _linear_in_seq(x, sym_seq_name, target)
        return (0, int(x)) if isinstance(x, int) and not isinstance(x, bool) else None

    def int_json(ab):
        a, b = ab
        if a == 0:
            return {"kind": "Int", "v": b}
        # Resolved at runtime from input_ids.dim(1).
        return {"kind": "Int", "v": SYM_SEQ_LEN} if ab == (1, 0) else {"kind": "SymInt", "v": [a, b]}

    def conv(a, *, target: str = ""):
        if isinstance(a, torch.fx.Node):
            kind, name = refs[a.name]
            if kind == "const":
                return conv(name, target=target)
            if kind == "sym":
                return int_json(name)
            return {"kind": "Weight" if kind == "weight" else "Act", "v": name}
        if isinstance(a, torch.SymInt):
            return int_json(_linear_in_seq(a, sym_seq_name, target))
        if isinstance(a, (list, tuple)):
            ints = [int_arg(x, target) for x in a]
            if a and all(x is not None for x in ints):
                if all(x[0] == 0 or x == (1, 0) for x in ints):
                    return {"kind": "Ints", "v": [b if a == 0 else SYM_SEQ_LEN for a, b in ints]}
                return {"kind": "SymInts", "v": [list(x) for x in ints]}
            if all(isinstance(x, torch.fx.Node) for x in a) and a:
                return {"kind": "Acts", "v": [conv(x, target=target) for x in a]}
            if all(isinstance(x, bool) for x in a) and a:
                return {"kind": "Bools", "v": list(a)}
            if not a:
                return {"kind": "Ints", "v": []}
            if all(isinstance(x, (int, float)) and not isinstance(x, bool) for x in a):
                return {"kind": "Floats", "v": [float(x) for x in a]}
            if all(x is None or isinstance(x, torch.fx.Node) for x in a):
                return {"kind": "OptActs", "v": [None if x is None else conv(x, target=target) for x in a]}
            _fail(f"unsupported list argument {a!r} of {target}")
        if a is None:
            return {"kind": "None"}
        if isinstance(a, bool):
            return {"kind": "Bool", "v": a}
        if isinstance(a, int):
            return {"kind": "Int", "v": a}
        if isinstance(a, float):
            if math.isnan(a):
                return {"kind": "Float", "v": "nan"}
            if math.isinf(a):
                return {"kind": "Float", "v": "-inf" if a < 0 else "inf"}
            return {"kind": "Float", "v": a}
        if isinstance(a, torch.dtype):
            return {"kind": "Dtype", "v": str(a).replace("torch.", "")}
        if isinstance(a, (torch.device, torch.memory_format, torch.layout)):
            return {"kind": "None"}
        if isinstance(a, str):
            return {"kind": "Str", "v": a}
        _fail(f"unsupported argument {a!r} ({type(a).__name__})")

    val_shape = lambda node: node.meta["val"].shape
    emit = lambda t, args, out, **kw: ops.append({"op": "Aten", "target": t, "args": args, "kwargs": kw, "outputs": [out]})

    def lower_token_mask(mask):
        """Its steps as ops, where SYM_KEY_LEN is the number of keys."""
        steps, local = [], {}

        def arg(a, target):
            if isinstance(a, torch.fx.Node) and a.name in local:
                return {"kind": "Act", "v": local[a.name]}
            if isinstance(a, torch.fx.Node) and refs[a.name][0] == "act" and a.name not in own:
                _fail(f"{OTHER_MASK} ({a.name} is outside of it)")
            return conv(a, target=target)

        own = {n.name for n, _ in (*mask.queries, *mask.keys)}
        for n, args in mask.steps:
            if n.target is operator.getitem:
                local[n.name] = f"{local[args[0].name]}.{args[1]}"
                continue
            size = [SYM_SEQ_LEN if d == "q" else SYM_KEY_LEN if d == "k" else s for d, s in zip(mask.where.get(n.name, []), val_shape(n) if hasattr(n.meta["val"], "shape") else ())]
            if args is None:
                c = mask.causal[n.name]
                kwargs = {"on": conv(c.on), "off": conv(c.off), **({c.kind[0]: conv(c.kind[1])} if c.kind[0] else {})}
                steps.append({"op": "Aten", "target": "llm.causal_mask.default", "args": [conv(size)], "kwargs": kwargs, "outputs": [n.name]})
            else:
                target, val = str(n.target), n.meta["val"]
                outs = [f"{n.name}.{i}" for i in range(len(val))] if isinstance(val, (tuple, list)) else [n.name]
                steps.append({"op": "Aten", "target": target, "args": [arg(a, target) for a in args],
                              "kwargs": {k: arg(v, target) for k, v in n.kwargs.items()}, "outputs": outs})
            local[n.name] = n.name
        axes = lambda side: [axis for _, axis in side]
        return {"ops": steps, "output": local[mask.mask.name], "bool": mask.is_bool, "query_axes": axes(mask.queries), "key_axes": axes(mask.keys)}

    def emit_attention(qkv, info, key_heads, value_dim, out):
        """The runtime's heads have one size. Zeros after the smaller of q/k
        and v change neither the scores nor what is read of the output."""
        dim, info = info["head_dim"], dict(info)
        if (mask := info.pop("tokens", None)) is not None:
            info["token_mask"] = out
            token_masks[out] = lower_token_mask(mask)
            sides = {"mask_queries": mask.queries, "mask_keys": mask.keys}
            keep = {k: {"kind": "Acts", "v": [conv(n) for n, _ in side]} for k, side in sides.items()}
        else:
            keep = {}
        sdpa, act = "aten.scaled_dot_product_attention.default", lambda n: {"kind": "Act", "v": n}
        if value_dim == dim:
            emit(sdpa, qkv, out, **{k: conv(x) for k, x in info.items()}, **keep)
            return
        size = max(dim, value_dim)
        wide = []
        for arg, d, name in zip(qkv, (dim, dim, value_dim), ("wide_q", "wide_k", "wide_v")):
            if d < size:
                emit("aten.constant_pad_nd.default", [arg, conv([0, size - d]), conv(0.0)], f"{out}.{name}")
                arg = act(f"{out}.{name}")
            wide.append(arg)
        info = {"scale": dim**-0.5, **info, "head_dim": size, "kv_heads": int(key_heads)}
        emit(sdpa, wide, out + ".wide", **{k: conv(x) for k, x in info.items()}, **keep)
        emit("aten.slice.Tensor", [act(out + ".wide"), conv(3), conv(0), conv(int(value_dim))], out)

    live = _live_nodes(ep.graph, attention, positions, folded, products)
    outputs = []
    for node in ep.graph.nodes:
        if node.op != "output" and node.name not in live:
            continue
        if node.op == "placeholder":
            if node.name in refs or not node.users:
                continue
            if node.name in param_map:
                src = param_map[node.name]
                tensor = state[src] if src in state else consts[src]
                refs[node.name] = weight_ref(src, tensor)
            elif node.name in const_map:
                src = const_map[node.name]
                refs[node.name] = weight_ref("const." + src, consts[src])
            else:
                _fail(f"unknown placeholder {node.name}")
        elif node.op == "call_function":
            if node.target is operator.getitem:
                src, idx = node.args
                kind, name = refs[src.name]
                refs[node.name] = ("act", f"{name}.{idx}")
                continue
            target = str(node.target)
            if node.name in folded:
                name = f"{prefix}.folded.{node.name}"
                weights[name] = folded[node.name].contiguous().clone()
                refs[node.name] = ("weight", name)
                continue
            if node.name not in positions and _noop_slice(node):
                refs[node.name] = refs[node.args[0].name]
                continue
            if node.name in positions:
                shape, offset = positions[node.name]
                view = {"op": "Aten", "target": "aten.view.default", "kwargs": {}, "outputs": [node.name],
                        "args": [{"kind": "Act", "v": "position_ids"}, {"kind": "Ints", "v": shape}]}
                if offset:
                    view["outputs"] = [node.name + ".at"]
                    ops.append(view)
                    view = {"op": "Aten", "target": "aten.add.Scalar", "kwargs": {}, "outputs": [node.name],
                            "args": [{"kind": "Act", "v": node.name + ".at"}, {"kind": "Int", "v": offset}]}
                ops.append(view)
                refs[node.name] = ("act", node.name)
                continue
            if node.name in products:
                # q, k^T and v are `[..., tokens, dim]`; attention is `[1, heads, tokens, dim]`.
                info, heads = attention[node.name], attention[node.name]["kv_heads"]
                q, kt, v = products[node.name]
                view = "aten.view.default"
                emit(view, [conv(q), conv([1, heads, q.meta["val"].shape[-2], info["head_dim"]])], node.name + ".q")
                emit(view, [conv(kt), conv([1, heads, info["head_dim"], kt.meta["val"].shape[-1]])], node.name + ".kt")
                emit("aten.permute.default", [{"kind": "Act", "v": node.name + ".kt"}, conv([0, 1, 3, 2])], node.name + ".k")
                emit(view, [conv(v), conv([1, heads, *v.meta["val"].shape[-2:]])], node.name + ".v")
                emit_attention([{"kind": "Act", "v": f"{node.name}.{x}"} for x in ("q", "k", "v")], info, heads, v.meta["val"].shape[-1], node.name + ".y")
                emit(view, [{"kind": "Act", "v": node.name + ".y"}, conv(list(val_shape(node)))], node.name)
                refs[node.name] = ("act", node.name)
                continue
            if node.name in attention:
                _, k, v = node.args[:3]
                emit_attention([conv(a) for a in node.args[:3]], attention[node.name], k.meta["val"].shape[1], v.meta["val"].shape[-1], node.name)
                refs[node.name] = ("act", node.name)
                continue
            # Assertion / guard ops with no tensor users (e.g. torch._assert_scalar,
            # aten._assert_tensor_metadata) are compile-time shape checks.
            if not node.users and any(k in target for k in ("_assert", "_check", "constrain")):
                continue
            # Shape arithmetic becomes a number or a multiple of the length;
            # anything else about the length would be frozen at the example's.
            val = node.meta.get("val")
            if target == "aten.sym_size.int" or not target.startswith(("aten.", "llm.")):
                if isinstance(val, (bool, int, float)):
                    refs[node.name] = ("const", val)
                elif isinstance(val, torch.SymInt):
                    ab = _linear_in_seq(val, sym_seq_name, target)
                    refs[node.name] = ("const", ab[1]) if ab[0] == 0 else ("sym", ab)
                else:
                    _fail(f"the model computes with {target} (val={val!r}), which a graph for every length cannot hold")
                continue
            # Complex numbers are pairs in one more dimension.
            is_complex = lambda n: isinstance(n, torch.fx.Node) and isinstance(n.meta.get("val"), torch.Tensor) and n.meta["val"].is_complex()
            if target in ("aten.view_as_complex.default", "aten.view_as_real.default"):
                refs[node.name] = refs[node.args[0].name]
                continue
            if target == "aten.polar.default":
                target = "llm.polar.default"
            elif target == "aten.mul.Tensor" and all(is_complex(a) for a in node.args):
                target = "llm.complex_mul.default"
            elif is_complex(node) or any(is_complex(a) for a in node.all_input_nodes):
                by_number = target.startswith("aten.mul.") and isinstance(node.args[1], (int, float))
                if not by_number and not (target == "aten.unsqueeze.default" and node.args[1] >= 0):
                    _fail(f"{target} of complex numbers is not supported")
            args = [conv(a, target=target) for a in node.args]
            kwargs = {k: conv(v, target=target) for k, v in node.kwargs.items()}
            multi = isinstance(val, (tuple, list))
            outs = [f"{node.name}.{i}" for i in range(len(val))] if multi else [node.name]
            ops.append({"op": "Aten", "target": target, "args": args, "kwargs": kwargs, "outputs": outs})
            refs[node.name] = ("act", node.name)
        elif node.op == "output":
            for o in node.args[0]:
                if isinstance(o, torch.fx.Node):
                    outputs.append(refs[o.name][1])
        else:
            _fail(f"unsupported fx node kind {node.op}")
    return ops, outputs, weights


# --------------------------------------------------------------------------
# What a traced decoder does with other tokens
# --------------------------------------------------------------------------

SYM_SEQ_LEN = -1000001


def _linear_in_seq(x, sym_seq_name, what):
    """`(a, b)` with `x == a * seq_len + b`; fails for any other dependence."""
    import torch

    if not isinstance(x, torch.SymInt):
        return (0, int(x))
    expr = x.node.expr
    if not expr.free_symbols:
        return (0, int(expr))
    names = {str(f): f for f in expr.free_symbols}
    if set(names) == {sym_seq_name}:
        s = names[sym_seq_name]
        b = expr.subs(s, 0)
        a = expr.subs(s, 1) - b
        if a.is_Integer and b.is_Integer and (expr - a * s - b).expand() == 0:
            return (int(a), int(b))
    _fail(f"the model uses the size {expr} in {what}, which is not a multiple of the text's length")


def _live_nodes(graph, attention, positions, folded=(), products=None) -> set:
    """Names of the nodes the outputs need, without what `attention`,
    `positions` and `folded` stand for."""
    import torch

    live = set()
    todo = [n for n in graph.nodes if n.op == "output"]
    todo += [n for n in graph.nodes if n.op == "placeholder" and n.name in ("input_ids", "position_ids")]
    while todo:
        n = todo.pop()
        if n.name in live:
            continue
        live.add(n.name)
        if n.name in positions or n.name in folded:
            continue
        if n.name in (products or {}):
            todo += products[n.name]
        elif n.name in attention:
            todo += [a for a in n.args[:3] if isinstance(a, torch.fx.Node)]
            if "tokens" in attention[n.name]:
                todo += attention[n.name]["tokens"].outside()
        else:
            todo += n.all_input_nodes
    return live


def _other_tokens(ep, length):
    """A text of tokens that mostly differ, all of which the model knows."""
    import torch

    tables = [n.args[0].meta["val"].shape[0] for n in ep.graph.nodes if str(n.target) == "aten.embedding.default"]
    return torch.arange(length)[None] * 7 % (min([92, *tables]) - 3) + 3


class _Evaluate:
    """Values of single nodes of an exported program for a text of `length`."""

    def __init__(self, ep, length, literals=None, mixed=False):
        """`mixed` gives a text of different tokens instead of one repeated."""
        import torch

        self.literals = literals or {}
        sig = ep.graph_signature
        # An id that no literal of the graph (a padding id, say) equals.
        token = next(i for i in range(3, 1000) if i not in self.literals)
        users = list(sig.user_inputs)
        tokens = torch.full((1, length), token) if not mixed else _other_tokens(ep, length)
        self.env = {users[0]: tokens, users[1]: torch.arange(length)[None]}
        names = {**sig.inputs_to_parameters, **sig.inputs_to_buffers, **(sig.inputs_to_lifted_tensor_constants or {})}
        self.stored = {k: ep.state_dict[v] if v in ep.state_dict else ep.constants[v] for k, v in names.items()}

    def __call__(self, node):
        import torch

        todo = [node]
        while todo:
            n = todo[-1]
            missing = [i for i in n.all_input_nodes if i.name not in self.env]
            if n.name in self.env or missing:
                todo.pop() if n.name in self.env else todo.extend(missing)
                continue
            if n.op == "placeholder":
                v = self.stored[n.name]
                if v.numel() == 1 and not v.is_floating_point() and v.dtype != torch.bool:
                    v = torch.full_like(v, self.literals.get(int(v), int(v)))
                self.env[n.name] = v
            else:
                small = lambda x: self.literals.get(x, x) if type(x) is int else x
                resolve = lambda x: self.env[x.name] if isinstance(x, torch.fx.Node) else small(x)
                args = torch.fx.map_arg(n.args, lambda x: x)
                args = torch.utils._pytree.tree_map(resolve, args, is_leaf=lambda x: isinstance(x, torch.fx.Node))
                kwargs = torch.utils._pytree.tree_map(resolve, dict(n.kwargs), is_leaf=lambda x: isinstance(x, torch.fx.Node))
                with torch.no_grad():
                    v = n.target(*args, **kwargs)
                # Memory with nothing in it yet would differ between runs.
                self.env[n.name] = torch.zeros_like(v) if "empty" in str(n.target) else v
            todo.pop()
        return self.env[node.name]


def constant_nodes(ep) -> dict:
    """Values, by node name, of what depends on neither the text, its length
    nor a parameter: numbers that the runtime need not compute every time."""
    import torch

    varying = {*ep.graph_signature.user_inputs, *ep.graph_signature.inputs_to_parameters}
    evaluate, out = _Evaluate(ep, 4), {}
    for n in ep.graph.nodes:
        v = n.meta.get("val")
        if n.op == "placeholder":
            continue
        fixed = isinstance(v, torch.Tensor) and all(isinstance(d, int) for d in v.shape)
        if n.op != "call_function" or not fixed or any(i.name in varying for i in n.all_input_nodes):
            varying.add(n.name)
        elif v.numel() <= 1 << 16 and (v.is_floating_point() or v.dtype in (torch.int32, torch.int64)):
            out[n.name] = evaluate(n)
    return out


def _ancestors(node, stop=lambda n: False):
    seen, todo = {}, [node]
    while todo:
        n = todo.pop()
        if n.name not in seen:
            seen[n.name] = n
            if not stop(n):
                todo += n.all_input_nodes
    return seen.values()


def _allowed(mask):
    """A mask as a boolean matrix (query, key), or None when it is more than that."""
    import torch

    if mask.dtype != torch.bool:
        if not bool(((mask == 0) | (mask < -1e9)).all()):
            return None
        mask = mask == 0
    m = mask.reshape(-1, *mask.shape[-2:])
    return m[0] if bool((m == m[0]).all()) else None


def _window(allowed):
    """What of the tokens up to its own one each query sees: `(None, 0)` for
    all, `("window", w)` for the last w, `("chunk", c)` for those since the
    last multiple of c, None when the mask is of no such kind."""
    import torch

    n = allowed.shape[-1]
    full = torch.ones(n, n, dtype=torch.bool).tril()
    if allowed.shape != full.shape:
        return None
    if torch.equal(allowed, full):
        return None, 0
    w = int(allowed[-1].sum())
    if torch.equal(allowed, full.triu(1 - w)):
        return "window", w
    c = int((~allowed[:, 0]).int().argmax())
    at = torch.arange(n) // max(c, 1)
    return ("chunk", c) if c and torch.equal(allowed, full & (at[None] == at[:, None])) else None


def _noop_slice(node) -> bool:
    """A slice that takes everything; the graph is written without it."""
    if node.op != "call_function" or str(node.target) != "aten.slice.Tensor":
        return False
    start, end, step = [*node.args[2:], *(None, None, None)][:3]
    return start in (None, 0) and step in (None, 1) and (end is None or (isinstance(end, int) and end >= 2**62))


def _kv_heads(key) -> int:
    """Heads of the keys before they were repeated for the queries (the chain
    `unsqueeze(2), expand, [clone], view`, which the runtime leaves out)."""
    n = key
    for want in ("view", "clone", "expand", "unsqueeze"):
        while _noop_slice(n):
            n = n.args[0]
        if n.op != "call_function" or f"aten.{want}." not in str(n.target).replace("_unsafe_view", "view"):
            if want == "clone":
                continue
            return int(key.meta["val"].shape[1])
        if want == "unsqueeze" and n.args[1] != 2:
            return int(key.meta["val"].shape[1])
        n = n.args[0]
    return int(n.meta["val"].shape[1])


def _kind_mask(kind, n):
    """The mask that [`_window`] names so."""
    import torch

    seen, at = torch.ones(n, n, dtype=torch.bool).tril(), torch.arange(n)
    if kind[0] == "window":
        return seen.triu(1 - kind[1])
    return seen & (at[None] // kind[1] == at[:, None] // kind[1]) if kind[0] == "chunk" else seen


def _window_of(ep, node, longest, allowed, stop=lambda n: False):
    """[`_literal_window`], unless the mask turns out to depend on the tokens."""
    import torch

    kind = _literal_window(ep, node, longest, allowed, stop)
    for n in {57, min(longest, 1024)} if kind else ():
        m = allowed(_Evaluate(ep, n, mixed=True), n)
        if m is None or not torch.equal(m, _kind_mask(kind, n)):
            return None
    return kind


def _literal_window(ep, node, longest, allowed, stop=lambda n: False):
    """The kind of the mask that `node` holds, as [`_window`] has it.
    `allowed(evaluate, length)` gives the mask as a boolean matrix; what is
    before the nodes to `stop` at has no part in it."""
    import torch

    evaluate = _Evaluate(ep, 1)
    literals, stored = set(), []
    for n in _ancestors(node, stop):
        if stop(n):
            continue
        for a in torch.utils._pytree.tree_leaves((n.args, dict(n.kwargs))):
            if type(a) is int:
                literals.add(a)
        t = evaluate.stored.get(n.name)
        if t is not None and t.numel() == 1 and not t.is_floating_point():
            literals.add(int(t))
        elif t is not None and t.dim() >= 2 and min(t.shape[-2:]) > 40 and n.name not in ep.graph_signature.inputs_to_parameters:
            stored.append(t)

    def at_full_length():
        if longest > min([4096, *(d for t in stored for d in t.shape[-2:])]):
            return None
        kinds = {None if m is None else _window(m) for mixed in (False, True) for m in [allowed(_Evaluate(ep, longest, mixed=mixed), longest)]}
        return kinds.pop() if len(kinds) == 1 else None

    if stored:  # a window inside a stored mask shows at full length only
        return at_full_length()
    # Windows are literals of the mask's own computation. Small numbers in
    # place of large ones show their effect in a small mask; two choices tell
    # which literal it is.
    large = sorted(x for x in literals if 40 < x < 2**40)
    found = []
    for first in (24, 27):
        small = {x: first + 7 * i for i, x in enumerate(large)}
        length = max([48, *small.values()]) + 9
        try:
            m = allowed(_Evaluate(ep, length, small), length)
        except RuntimeError:  # sizes of the model take part
            return at_full_length()
        found.append((None if m is None else _window(m), small))
    (one, small), (two, small2) = found
    if one is None or two is None or one[0] != two[0]:
        return None
    (kind, w), (_, w2) = one, two
    if w == w2:
        return one
    for x in large:
        if w - small[x] == w2 - small2[x] and abs(w - small[x]) <= 1:
            return kind, x + w - small[x]
    return None


SYM_KEY_LEN = -1000002


class _Causal:
    """Stands in a token mask for a plain one: `on` where a token is seen."""

    def __init__(self, kind, on, off):
        self.kind, self.on, self.off = kind, on, off

    def matrix(self, queries, keys, shape, dtype):
        import torch

        m = torch.where(_kind_mask(self.kind, keys)[keys - queries:], self.on, self.off).to(dtype)
        return m.expand(shape)


class _TokenMask:
    """A mask (or bias) that the model computes from the tokens, as sparse
    attention does that picks its keys by their content.

    The trace computes it for all queries and keys of one text. The runtime
    has few queries and many keys, whose part it keeps from step to step. So
    each dimension as long as the text is named after what it counts,
    backwards from the mask, whose last two are the queries and the keys.
    `queries` and `keys` are the values with one such dimension that the
    computation starts from, with its place; `steps` the rest."""

    SAME = """abs neg relu relu_ sigmoid tanh exp log sqrt rsqrt pow silu gelu softplus clamp clamp_min clamp_max add sub mul div
        maximum minimum where masked_fill eq ne lt le gt ge logical_and logical_or logical_not bitwise_and bitwise_or bitwise_not
        _to_copy to clone alias detach expand contiguous slice softmax _softmax cumsum isfinite nan_to_num""".split()

    def __init__(self, ep, mask, sym, longest):
        import torch

        self.sym, self.mask = sym, mask
        user = set(ep.graph_signature.user_inputs)
        square, after, tokens = set(), set(), {ep.graph_signature.user_inputs[0]}
        # Earlier attentions give a value per token, whatever they did.
        earlier = lambda n: "scaled_dot_product" in str(n.target)
        inside = {n.name for n in _ancestors(mask, stop=earlier)}
        nodes = [n for n in ep.graph.nodes if n.name in inside]
        for n in nodes:
            if n.name in user:
                continue
            if earlier(n):
                tokens.add(n.name)
                continue
            of_size = any(k in str(n.target) for k in ("sym_size", "_like", "new_"))
            if not of_size and any(i.name in tokens for i in n.all_input_nodes):
                tokens.add(n.name)
            if sum(self.long(d) for d in self.shape(n)) > 1:
                square.add(n.name)
            if n.name in square or any(i.name in after for i in n.all_input_nodes):
                after.add(n.name)
        region = [n for n in nodes if n.name in after and n.name in tokens]
        # From sizes and constants alone, inside the region.
        fresh = [n for n in nodes if n.name in after and n.name not in tokens]
        self.names = {n.name for n in region}
        self.causal, self.steps, self.queries, self.keys, self.where = {}, [], [], [], {}
        size = len(self.shape(mask))
        if mask.name not in self.names or size < 2 or not all(self.long(d) for d in self.shape(mask)[-2:]):
            raise ValueError("not a matrix of queries and keys")
        self.name(mask, [*[None] * (size - 2), "q", "k"])
        made = []
        for n in reversed(region):
            made.append((n, self.step(n)))
        used = {i.name for n in region for i in n.all_input_nodes}
        for n in fresh:
            if n.name not in used:
                continue
            if str(n.target).split(".")[1] in ("full", "new_ones", "new_zeros", "zeros", "ones", "scalar_tensor"):
                made.append((n, self.step(n)))
                continue
            v = _Evaluate(ep, 9)(n)
            v = v.reshape(-1, *v.shape[-2:])[0]
            on, off = v[0, 0].item(), v[0, -1].item()
            if bool((v == on).all()):
                self.causal[n.name] = _Causal((None, 0), on, on)
                made.append((n, None))
                continue
            seen = lambda e, _, n=n, on=on: _allowed(e(n) == on)
            kind = _window_of(ep, n, longest, seen) if on != off and self.where.get(n.name, [])[-2:] == ["q", "k"] else None
            if kind is None:
                raise ValueError(f"{n.name} is no causal mask")
            self.causal[n.name] = _Causal(kind, on, off)
            made.append((n, None))
        order = {n.name: i for i, n in enumerate(nodes)}
        self.steps = sorted(made, key=lambda x: order[x[0].name])
        self.is_bool = mask.meta["val"].dtype == torch.bool
        inputs = {n.name for n, _ in (*self.queries, *self.keys)}
        if of_text := [n.name for n in self.outside() if n.name in tokens and n.name not in inputs and self.shape(n)]:
            raise ValueError(f"{of_text[0]} is of the whole text")

    def long(self, d):
        return str(d) == self.sym

    def shape(self, n):
        v = n.meta.get("val")
        return tuple(v.shape) if hasattr(v, "shape") else ()

    def name(self, n, dims):
        """Notes what the dimensions `dims` of `n` count."""
        dims = [d if self.long(s) else None for d, s in zip(dims, self.shape(n))]
        missing = [i for i, s in enumerate(self.shape(n)) if self.long(s) and dims[i] is None]
        if missing and len(missing) == 1 and len({d for d in dims if d}) == 1:
            dims[missing[0]] = "k" if "q" in dims else "q"
        elif missing:
            raise ValueError(f"what {n.name} counts is not clear")
        if n.name in self.names or n.name in self.where or dims.count(None) < len(dims) - 1:
            if self.where.setdefault(n.name, dims) != dims:
                raise ValueError(f"{n.name} is used for queries and for keys")
        elif any(dims):
            side = self.queries if "q" in dims else self.keys
            entry = (n, dims.index("q" if "q" in dims else "k"))
            if entry not in side:
                side.append(entry)

    def step(self, n):
        """The arguments of `n` with its sizes named; names its inputs."""
        import torch

        target = str(n.target)
        op = target.split(".")[1] if "." in target else target
        out = self.where.get(n.name) or [None] * len(self.shape(n))
        tensors = [a for a in n.args if isinstance(a, torch.fx.Node) and (self.shape(a) or isinstance(a.meta.get("val"), (tuple, list)))]
        first = self.shape(tensors[0]) if tensors else ()
        right = lambda a: ([None] * len(self.shape(a)) + out)[len(out):] if len(self.shape(a)) <= len(out) else None
        dim = lambda i, rank: n.args[i] % rank
        if n.target is operator.getitem:
            src = n.args[0]
            self.where[src.name] = out
            return n.args
        if op in ("full", "new_ones", "new_zeros", "zeros", "ones", "scalar_tensor"):
            pass
        elif op in self.SAME:
            for a in tensors:
                self.name(a, right(a))
        elif op == "unsqueeze":
            d = dim(1, len(out))
            self.name(tensors[0], out[:d] + out[d + 1:])
        elif op in ("squeeze", "select"):
            ds = n.args[1] if isinstance(n.args[1], (list, tuple)) else [n.args[1]]
            gone, rest = {d % len(first) for d in ds}, iter(out)
            self.name(tensors[0], [None if i in gone else next(rest) for i in range(len(first))])
        elif op == "permute":
            back = [None] * len(out)
            for i, d in enumerate(n.args[1]):
                back[d] = out[i]
            self.name(tensors[0], back)
        elif op == "transpose":
            a, b = dim(1, len(out)), dim(2, len(out))
            back = list(out)
            back[a], back[b] = out[b], out[a]
            self.name(tensors[0], back)
        elif op in ("view", "_unsafe_view", "reshape"):
            names = iter([d for d in out if d])
            if sum(map(self.long, first)) != sum(d is not None for d in out):
                raise ValueError(f"{target} of {n.name}")
            self.name(tensors[0], [next(names) if self.long(s) else None for s in first])
        elif op in ("bmm", "matmul"):
            a, b = tensors
            if self.long(self.shape(a)[-1]):
                raise ValueError(f"{target} sums over the text")
            many = lambda t: right(t)[:-2]
            self.name(a, [*many(a), out[-2], None])
            self.name(b, [*many(b), None, out[-1]])
        elif op in ("topk", "sort"):
            d = (n.args[2] if op == "topk" and len(n.args) > 2 else n.args[1] if op == "sort" and len(n.args) > 1 else -1) % len(first)
            self.name(tensors[0], [None if i == d else x for i, x in enumerate(out)])
        elif op == "scatter":
            d = dim(1, len(out))
            self.name(n.args[0], out)
            for a in tensors[1:]:
                self.name(a, [None if i == d else x for i, x in enumerate(out)])
        else:
            raise ValueError(f"{target} in a mask")

        def sized(a, place=None):
            v = a.meta.get("val") if isinstance(a, torch.fx.Node) else a
            if isinstance(a, (list, tuple)):
                return [sized(x, i) for i, x in enumerate(a)]
            if not isinstance(v, torch.SymInt):
                return a
            if self.long(v) and place is not None and out[place]:
                return SYM_SEQ_LEN if out[place] == "q" else SYM_KEY_LEN
            most = [int(x) for x in v.node.expr.args if x.is_Integer]
            if op == "topk" and v.node.expr.func.__name__ == "Min" and len(v.node.expr.args) == 2 and most:
                return most[0]
            raise ValueError(f"the size {v} in {target}")

        return [sized(a) for a in n.args]

    def outside(self):
        """Nodes that the main graph has to compute for it."""
        import torch

        own = {n.name for n, _ in self.steps}
        nodes = [i for n, args in self.steps if args is not None for i in torch.utils._pytree.tree_leaves((args, dict(n.kwargs)))]
        return [i for i in nodes if isinstance(i, torch.fx.Node) and i.name not in own]

    def check(self, ep, length=40, queries=5):
        """Fails unless the last queries alone, with all keys, give the
        same as in the whole text, and no query sees a later key."""
        import torch

        whole = _Evaluate(ep, length, mixed=True)
        want = whole(self.mask)
        lead = want.shape[:-2]
        later = torch.ones(length, length, dtype=torch.bool).triu(1)
        hidden = ~want if self.is_bool else want < -1e9
        if not bool(hidden[..., later].all()):
            raise ValueError("tokens see later ones")
        env = {}
        for n in self.outside():
            env[n.name] = whole(n)
        for n, axis in self.queries:
            env[n.name] = env[n.name].narrow(axis, length - queries, queries)
        both = {n.name for n, _ in self.queries} & {n.name for n, _ in self.keys}
        if both:
            raise ValueError(f"{both} is used for queries and for keys")
        for n, args in self.steps:
            shape = [queries if d == "q" else length if d == "k" else s for d, s in zip(self.where.get(n.name, []), self.shape(n))]
            if args is None:
                env[n.name] = self.causal[n.name].matrix(queries, length, shape, n.meta["val"].dtype)
                continue
            real = lambda x: env[x.name] if isinstance(x, torch.fx.Node) else {SYM_SEQ_LEN: queries, SYM_KEY_LEN: length}.get(x, x) if type(x) is int else x
            leaf = lambda x: isinstance(x, torch.fx.Node)
            args = torch.utils._pytree.tree_map(real, list(args), is_leaf=leaf)
            if ".topk." in str(n.target):
                args[1] = min(args[1], args[0].shape[args[2] if len(args) > 2 else -1])
            env[n.name] = n.target(*args, **torch.utils._pytree.tree_map(real, dict(n.kwargs), is_leaf=leaf))
        got, want = env[self.mask.name], want[..., length - queries:, :]
        same = torch.equal(got, want) if self.is_bool else torch.allclose(got.expand(*lead, queries, length), want, atol=1e-5)
        if not same:
            raise ValueError("it is not a function of each query and key")


OTHER_MASK = "the model's attention uses a mask or bias other than causal or sliding-window attention, which is not supported"


def written_out_attention(ep, sym_seq_name, longest) -> dict:
    """Attention that a model computes in its own code, as
    `softmax(c * (q @ k^T) + bias) @ v`: by the name of the last product, what
    [`classify_attention`] says, `slopes` (a bias per head that is linear in
    the distance of two tokens), and the nodes of q, k^T and v. Found by
    running the code between the products on chosen numbers; code that
    computes anything else is left alone, and refused later."""
    import torch

    def square(n):
        v = n.meta.get("val")
        return isinstance(v, torch.Tensor) and sum(str(d) == sym_seq_name for d in v.shape[-2:]) == 2

    is_product = lambda n: n.op == "call_function" and str(n.target) in ("aten.bmm.default", "aten.matmul.default")
    same_values = ("view", "_unsafe_view", "reshape", "clone", "alias", "expand", "_to_copy", "to", "type_as", "detach")
    out = {}
    for soft in ep.graph.nodes:
        if soft.op != "call_function" or str(soft.target).split(".")[1:2] not in (["softmax"], ["_softmax"]) or not square(soft):
            continue
        rank = len(soft.meta["val"].shape)
        if soft.args[1] not in (-1, rank - 1):
            continue
        before = [n for n in _ancestors(soft.args[0], stop=is_product) if is_product(n) and square(n)]
        after, todo = [], [soft]
        while todo:
            for u in todo.pop().users:
                if is_product(u):
                    after.append(u)
                elif u.op == "call_function" and str(u.target).split(".")[1] in same_values:
                    todo.append(u)
                elif u.users or u.op == "output":
                    after.append(None)
        if len(before) != 1 or len(after) != 1 or after[0] is None or not square(after[0].args[0]):
            continue
        product, last = before[0], after[0]
        q, kt, v = product.args[0], product.args[1], last.args[1]
        (*many, _, dim) = q.meta["val"].shape
        if any(isinstance(d, torch.SymInt) for d in (*many, dim, *v.meta["val"].shape[:-2], v.meta["val"].shape[-1])):
            continue
        heads = math.prod(many)
        if math.prod(kt.meta["val"].shape[:-2]) != heads or math.prod(v.meta["val"].shape[:-2]) != heads:
            continue

        def scores(evaluate, length, x):
            """The softmax's input when `x` `[heads, T, T]` is the first product."""
            evaluate.env = dict(evaluate.env)
            evaluate.env[product.name] = x.reshape(*many, length, length)
            return evaluate(soft.args[0]).float().reshape(heads, length, length)

        def allowed(evaluate, length):
            bias = scores(evaluate, length, torch.zeros(heads, length, length))
            m = bias > bias.amax(-1, keepdim=True) - 5e3
            return m[0] if bool((m == m[0]).all()) else None

        kind = _window_of(ep, soft.args[0], longest, allowed, is_product)
        if kind is None:
            _fail(OTHER_MASK)
        length = min(longest, 512)
        x = torch.randn(heads, length, length, generator=torch.Generator().manual_seed(0)) * 5
        bias = scores(_Evaluate(ep, length), length, torch.zeros_like(x))
        change = scores(_Evaluate(ep, length), length, x) - bias
        seen = _kind_mask(kind, length)
        scale = float((change * x)[:, seen].double().sum() / (x * x)[:, seen].double().sum())
        distance = torch.arange(length)[None] - torch.arange(length)[:, None]
        # Softmax ignores what a whole row has in common.
        bias = bias - bias.diagonal(dim1=1, dim2=2)[..., None]
        slopes = -bias[:, 1, 0]
        fits = lambda got, want: float((got - want)[:, seen].abs().max()) < 1e-3
        if scale <= 0 or not fits(change, scale * x) or not fits(bias, slopes[:, None, None] * distance):
            _fail(OTHER_MASK)
        info = {"is_causal": True, "head_dim": int(dim), "kv_heads": heads, "scale": scale}
        if kind[0]:
            info[kind[0]] = kind[1]
        if bool((slopes != 0).any()):
            info["slopes"] = slopes.tolist()
        out[last.name] = (info, (q, kt, v))
    return out


def classify_attention(ep, longest, sym_seq_name) -> dict:
    """For each attention of the graph, by node name, what the runtime needs
    instead of a mask of one fixed text: `is_causal`, `head_dim`, `scale` and
    the `window` of a sliding one. Fails for every other kind of mask."""
    masks, out = {}, {}

    for n in ep.graph.nodes:
        if n.op != "call_function" or "scaled_dot_product" not in str(n.target):
            continue
        names = ["query", "key", "value", "attn_mask", "dropout_p", "is_causal"]
        a = {**dict(zip(names, n.args)), **n.kwargs}
        q, k = a["query"].meta["val"].shape, a["key"].meta["val"].shape
        if len(q) != 4 or str(q[2]) != str(k[2]) or isinstance(q[2], int):
            _fail(f"attention between texts of different lengths ({tuple(q)}, {tuple(k)}) is not supported")
        mask = a.get("attn_mask")
        if mask is None:
            if not a.get("is_causal"):
                _fail("the model's tokens attend to later ones: only causal decoders are supported")
            kind = (None, 0)
        else:
            if mask.name not in masks:
                kind = _window_of(ep, mask, longest, lambda evaluate, _: _allowed(evaluate(mask)))
                if kind is None:
                    try:
                        kind = "tokens", _TokenMask(ep, mask, sym_seq_name, longest)
                        kind[1].check(ep)
                    except Exception as e:  # an op that it does not know, too
                        _fail(f"{OTHER_MASK} ({type(e).__name__ + ': ' if not isinstance(e, ValueError) else ''}{e})")
                masks[mask.name] = kind
            kind = masks[mask.name]
        info = {"is_causal": True, "head_dim": int(q[3]), "kv_heads": _kv_heads(a["key"])}
        if a.get("scale") is not None:
            info["scale"] = float(a["scale"])
        if kind[0]:
            info[kind[0]] = kind[1]
        out[n.name] = info
    return out


def _insert(ep, before, target, *args, **kwargs):
    """A new call in front of the node `before`, with the value that the trace
    would have noted for it."""
    import torch

    mode = next(n.meta["val"].fake_mode for n in ep.graph.nodes if hasattr(n.meta.get("val"), "fake_mode"))
    with ep.graph.inserting_before(before):
        node = ep.graph.call_function(target, args, kwargs)
    given = torch.fx.map_arg((args, kwargs), lambda n: n.meta["val"])
    with mode:
        node.meta["val"] = target(*given[0], **given[1])
    return node


def drop_block_ends(ep, longest) -> None:
    """`min(length, n)` is the length for the texts the trace is for, of up to
    `longest <= n` tokens."""
    import torch

    ends = [n for n in ep.graph.nodes if n.op == "call_function" and getattr(n.target, "__name__", "") in ("sym_min", "min") and len(n.args) == 2]
    for n in ends:
        for size, bound in (n.args, n.args[::-1]):
            if isinstance(size, torch.fx.Node) and isinstance(bound, int) and bound >= longest:
                n.replace_all_uses_with(size)
                break
    if not ends:
        return
    mode = next(n.meta["val"].fake_mode for n in ep.graph.nodes if hasattr(n.meta.get("val"), "fake_mode"))
    for n in ep.graph.nodes:
        if n.op == "call_function":
            args, kwargs = torch.fx.map_arg((n.args, dict(n.kwargs)), lambda i: i.meta["val"])
            with mode:
                n.meta["val"] = n.target(*args, **kwargs)


def drop_zeros(ep) -> None:
    """Removes sums with something that is always zero (the state that a model
    starts from), and with them what is computed for that zero alone."""
    keeps = ("view", "_unsafe_view", "reshape", "clone", "alias", "expand", "_to_copy", "permute", "transpose", "unsqueeze", "squeeze", "slice", "detach", "contiguous")
    zero = {name for name, v in constant_nodes(ep).items() if v.numel() and not bool(v.any())}
    for n in list(ep.graph.nodes):
        if n.op != "call_function" or not str(n.target).startswith("aten."):
            continue
        op = str(n.target).split(".")[1]
        if op in ("mul", "bmm", "matmul", "mm") and any(i.name in zero for i in n.args[:2] if hasattr(i, "name")):
            zero.add(n.name)
        elif op in keeps and n.args[0].name in zero:
            zero.add(n.name)
        elif op == "add" and not n.kwargs and all(hasattr(i, "name") for i in n.args[:2]):
            for x, y in (n.args[:2], n.args[1::-1]):
                same = str(tuple(x.meta["val"].shape)) == str(tuple(n.meta["val"].shape)) and x.meta["val"].dtype == n.meta["val"].dtype
                if y.name in zero and x.name not in zero and same:
                    n.replace_all_uses_with(x)
                    break


def decayed_sums(ep, sym_seq_name, length) -> int:
    """Attention without a softmax, `(q @ k^T * r^(i - j)) @ v` over the tokens
    `j <= i` with an `r` per head, is a linear recurrence: written as
    `llm::linear_recurrence`, it holds for texts of every length. Found by
    running the code between the two products on chosen numbers for a text of
    `length` tokens. Returns how many there were."""
    import torch

    def square(n):
        v = n.meta.get("val")
        return isinstance(v, torch.Tensor) and sum(str(d) == sym_seq_name for d in v.shape[-2:]) == 2

    aten = torch.ops.aten
    is_product = lambda n: n.op == "call_function" and str(n.target) in ("aten.bmm.default", "aten.matmul.default")
    found = 0
    for last in [n for n in ep.graph.nodes if is_product(n)]:
        weights, v = last.args[:2]
        if not square(weights) or square(v):
            continue
        before = [n for n in _ancestors(weights, stop=is_product) if is_product(n) and square(n)]
        if len(before) != 1:
            continue
        product = before[0]
        q, kt = product.args[:2]
        shapes = [n.meta["val"].shape for n in (q, kt, v)]
        many = [math.prod(x[:-2]) if all(isinstance(d, int) for d in x[:-2]) else None for x in shapes]
        if many[0] is None or many != many[:1] * 3 or len(shapes[0]) not in (3, 4) or (len(shapes[0]) == 4 and shapes[0][0] != 1):
            continue
        if any(len(x) != len(shapes[0]) for x in shapes):
            continue
        heads = many[0]

        def weigh(x):
            evaluate = _Evaluate(ep, length)
            evaluate.env[product.name] = x.reshape(*shapes[0][:-2], length, length)
            return evaluate(weights).double().reshape(heads, length, length)

        rate = weigh(torch.ones(heads, length, length))[:, 1, 0]
        back = (torch.arange(length)[:, None] - torch.arange(length)[None]).double()
        want = torch.where(back >= 0, rate[:, None, None] ** back.clamp(min=0), 0.0)
        x = torch.randn(heads, length, length, generator=torch.Generator().manual_seed(0))
        if not bool(((rate > 0) & (rate <= 1)).all()) or float((weigh(x) - want * x).abs().max()) > 1e-4:
            continue

        new = lambda target, *args, **kwargs: _insert(ep, last, target, *args, **kwargs)
        by_token = lambda n: new(aten.permute.default, n, [0, 2, 1, 3]) if len(shapes[0]) == 4 else new(aten.unsqueeze.default, new(aten.permute.default, n, [1, 0, 2]), 0)
        k = new(aten.permute.default, kt, [*range(len(shapes[0]) - 2), len(shapes[0]) - 1, len(shapes[0]) - 2])
        a, b, c = by_token(v), by_token(k), by_token(q)
        rates = new(aten.cat.default, [new(aten.full.default, [1], float(x), dtype=torch.float32) for x in rate])
        ones = new(aten.ones_like.default, new(aten.select.int, a, 3, 0))
        y = new(torch.ops.llm.linear_recurrence.default, a, b, new(aten.mul.Tensor, ones, rates), c)
        y = new(aten.permute.default, y, [0, 2, 1, 3])
        last.replace_all_uses_with(y if len(shapes[0]) == 4 else new(aten.squeeze.dims, y, [0]))
        found += 1
    if found:
        ep.graph.eliminate_dead_code()
        ep.graph_module.recompile()
    return found


def absolute_positions(ep, sym_seq_name) -> dict:
    """Nodes that count the text's tokens themselves (`arange(seq_len) + c`),
    by name with their shape and `c`. Texts are run in pieces and several at
    once, so `position_ids` has to stand in for them."""
    import torch

    inputs = set(ep.graph_signature.user_inputs)
    only_shape = lambda n: any(k in str(n.target) for k in ("sym_size", "_like", "new_"))
    of_length, out = set(), {}
    for n in ep.graph.nodes:
        if n.op != "call_function":
            continue
        clean = only_shape(n) or all(i.name in of_length or (i.op == "placeholder" and i.name not in inputs) for i in n.all_input_nodes)
        if not clean:
            continue
        of_length.add(n.name)
        v = n.meta.get("val")
        if not isinstance(v, torch.Tensor) or v.is_floating_point() or v.dtype == torch.bool:
            continue
        if [str(d) for d in v.shape if str(d) != "1"] != [sym_seq_name]:
            continue
        starts = []
        for length in (9, 14):
            got = _Evaluate(ep, length)(n).reshape(-1)
            starts.append(int(got[0]) if torch.equal(got - got[0], torch.arange(length)) else None)
        if starts[0] is not None and starts[0] == starts[1]:
            out[n.name] = ([1 if isinstance(d, int) else SYM_SEQ_LEN for d in v.shape], starts[0])
    return out


def check_tokens_stay_apart(ep, attention, positions, sym_seq_name, products) -> None:
    """Fails when an op other than the known ones relates tokens to each other."""
    import torch

    live = _live_nodes(ep.graph, attention, positions, products=products)
    for n in ep.graph.nodes:
        v = n.meta.get("val")
        if n.op == "call_function" and n.name in live and isinstance(v, torch.Tensor):
            if sum(sym_seq_name in str(d) for d in v.shape) > 1:
                _fail(f"the model relates tokens to each other in its own code ({n.target}), not through a supported attention or recurrence")

    # Shifts, sums, scans and convolutions show when one token is replaced:
    # with the outputs of the known ops held, a value may change at that
    # token's place only. Tokens and reach (24) are few to keep this quick.
    length = 24
    known = lambda n: n.name in attention or str(n.target).startswith(("llm.causal_conv1d", "llm.gated_delta_rule", "llm.linear_recurrence"))
    ids, _ = ep.graph_signature.user_inputs
    size = next(n for n in ep.graph.nodes if n.name == ids).meta["val"]
    tokens = _other_tokens(ep, length).to(size.dtype)
    nodes = [n for n in ep.graph.nodes if n.op == "call_function" and n.name in live]

    def run(tokens, held):
        evaluate = _Evaluate(ep, length)
        evaluate.env.update({ids: tokens, **held})
        for n in nodes:
            evaluate(n)
        return evaluate.env

    before = run(tokens, {})
    held = {n.name: before[n.name] for n in nodes if known(n) or n.name in positions}
    for at in (0, 7, 16, length - 1):
        changed = tokens.clone()
        changed[0, at] -= 1
        after = run(changed, held)
        for n in nodes:
            v = n.meta.get("val")
            dims = [i for i, d in enumerate(v.shape) if str(d) == sym_seq_name] if isinstance(v, torch.Tensor) else []
            if len(dims) != 1 or n.name in held:
                continue
            x, y = before[n.name], after[n.name]
            if not x.is_floating_point() and not x.is_complex():
                x, y = x.double(), y.double()
            others = [i for i in range(length) if i != at]
            change = (x - y).abs().movedim(dims[0], 0)[others]
            if change.numel() and float(change.max()) > 1e-4 * max(float(x.abs().max()), 1e-12):
                _fail(f"the model relates tokens to each other in its own code ({n.target}), not through a supported attention or recurrence")


# --------------------------------------------------------------------------
# Vision export
# --------------------------------------------------------------------------

def _features_tensor(out):
    import torch
    if isinstance(out, torch.Tensor):
        return out
    for attr in ("pooler_output", "image_embeds", "last_hidden_state"):
        t = getattr(out, attr, None)
        if isinstance(t, torch.Tensor):
            return t
        if isinstance(t, (list, tuple)) and t and isinstance(t[0], torch.Tensor):
            return torch.cat(list(t), dim=0)
    if isinstance(out, (list, tuple)) and out and isinstance(out[0], torch.Tensor):
        return torch.cat(list(out), dim=0)
    _fail(f"cannot find a feature tensor in get_image_features output {type(out).__name__}")


def _find_square_size(proc, candidates):
    """Largest square size the processor leaves unchanged (resize = identity)."""
    import torch
    for s in sorted(candidates, reverse=True):
        img = torch.rand(3, s, s)
        try:
            a = proc(images=[img], return_tensors="pt", do_rescale=False)
            b = proc(images=[img], return_tensors="pt", do_rescale=False, do_resize=False)
        except Exception:
            continue
        if a["pixel_values"].shape == b["pixel_values"].shape and torch.allclose(
            a["pixel_values"].float(), b["pixel_values"].float(), atol=1e-5
        ):
            return s
    _fail("could not find an image size the processor leaves unchanged")


def export_vision(model_dir: Path, out_dir: Path) -> None:
    import torch
    import transformers

    torch.manual_seed(0)
    try:
        proc = transformers.AutoImageProcessor.from_pretrained(model_dir)
    except OSError:
        from transformers.models.auto.image_processing_auto import IMAGE_PROCESSOR_MAPPING
        cfg = transformers.AutoConfig.from_pretrained(model_dir)
        entry = IMAGE_PROCESSOR_MAPPING.get(type(cfg), None)
        if isinstance(entry, dict):
            cls = entry.get("pil") or next((v for v in entry.values() if v is not None), None)
        elif isinstance(entry, tuple):
            cls = entry[0] or entry[1]
        else:
            cls = entry
        if cls is None:
            _fail(f"no preprocessor_config.json in {model_dir} and no default image processor for {type(cfg).__name__}")
        proc = cls()
    model = None
    for auto in ("AutoModelForImageTextToText", "AutoModelForVision2Seq", "AutoModel"):
        cls = getattr(transformers, auto, None)
        if cls is None:
            continue
        try:
            model = cls.from_pretrained(model_dir, dtype=torch.float32)
            break
        except Exception as e:  # try the next auto class
            last = e
    if model is None:
        _fail(f"could not load {model_dir} with transformers: {last}")
    model.eval()
    feat_fn = getattr(model, "get_image_features", None) or getattr(getattr(model, "model", None), "get_image_features", None)
    if feat_fn is None:
        _fail("model has no get_image_features(); not a supported vision-language model")
    accepted = set(inspect.signature(feat_fn).parameters)

    side = _find_square_size(proc, list(range(224, 1537, 16)) + list(range(224, 1537, 14)))
    probe = torch.rand(1, 3, side, side)
    ref_inputs = proc(images=[probe[0]], return_tensors="pt", do_rescale=False)
    pv = ref_inputs["pixel_values"]

    mean = torch.tensor(getattr(proc, "image_mean", None) or [0.0, 0.0, 0.0]).view(1, 3, 1, 1)
    std = torch.tensor(getattr(proc, "image_std", None) or [1.0, 1.0, 1.0]).view(1, 3, 1, 1)
    do_norm = bool(getattr(proc, "do_normalize", True))

    def normalize(x):
        return (x - mean) / std if do_norm else x

    # Detect the pixel layout the model expects from the processor's output.
    layouts = {}
    layouts["image"] = lambda x: x
    if pv.dim() == 3:
        n, k = pv.shape[1], pv.shape[2]
        p = int(round((k / 3) ** 0.5))
        g = side // p

        def patchify(x, order):
            t = x[0].reshape(3, g, p, g, p)
            t = t.permute(1, 3, 2, 4, 0) if order == "hwc" else t.permute(1, 3, 0, 2, 4)
            t = t.reshape(g * g, k)
            if n > g * g:
                t = torch.cat([t, torch.zeros(n - g * g, k, dtype=t.dtype)], 0)
            return t.unsqueeze(0)

        layouts["patch_hwc"] = lambda x: patchify(x, "hwc")
        layouts["patch_chw"] = lambda x: patchify(x, "chw")
    chosen = None
    for name, fn in layouts.items():
        try:
            cand = fn(normalize(probe))
        except Exception:
            continue
        if cand.shape == pv.shape and torch.allclose(cand, pv.float(), atol=1e-4):
            chosen = name
            break
    if chosen is None:
        _fail(f"could not reproduce the processor's pixel layout {tuple(pv.shape)} from a resized image")

    extra = {k: v for k, v in ref_inputs.items() if k != "pixel_values" and k in accepted and isinstance(v, torch.Tensor)}
    layout_fn = layouts[chosen]

    class VisionPath(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.model = model
            for k, v in extra.items():
                self.register_buffer(f"extra_{k}", v.clone(), persistent=True)
            self.register_buffer("px_mean", mean.clone(), persistent=True)
            self.register_buffer("px_std", std.clone(), persistent=True)

        def forward(self, image):
            x = (image - self.px_mean) / self.px_std if do_norm else image
            x = layout_fn(x)
            kw = {k: getattr(self, f"extra_{k}") for k in extra}
            return _features_tensor(feat_fn(pixel_values=x, **kw))

    wrapper = VisionPath().eval()
    with torch.no_grad():
        ref = _features_tensor(feat_fn(pixel_values=pv.float(), **extra))
        got = wrapper(probe)
    if ref.shape != got.shape or not torch.allclose(ref, got, atol=1e-4, rtol=1e-4):
        _fail("wrapped vision path does not match get_image_features(**processor(image))")

    print(f"exporting vision path: image {side}x{side}, layout {chosen}, extra inputs {sorted(extra)}, "
          f"features {tuple(ref.shape)}")
    ep = torch.export.export(wrapper, (probe,), strict=False)
    ep = ep.run_decompositions()
    ops, outputs, weights = lower_exported_program(ep, ["image"], "vision")

    # Verify the exported program itself reproduces the reference.
    with torch.no_grad():
        exp_out = ep.module()(probe)
    exp_out = exp_out[0] if isinstance(exp_out, (tuple, list)) else exp_out
    if not torch.allclose(exp_out, ref, atol=1e-4, rtol=1e-4):
        _fail("exported program diverges from eager model")

    from safetensors.torch import save_file
    out_dir.mkdir(parents=True, exist_ok=True)
    ir = {
        "version": GRAPH_IR_VERSION,
        "model_type": getattr(model.config, "model_type", "unknown"),
        "task": "vision_encoder",
        "inputs": ["image"],
        "outputs": outputs,
        "meta": {"image_size": side, "num_tokens": int(ref.shape[-2]), "hidden": int(ref.shape[-1])},
        "graph": {"ops": ops},
    }
    (out_dir / "vision.ir.json").write_text(json.dumps(ir, allow_nan=False))
    save_file(weights, str(out_dir / "vision.ir.safetensors"))
    # Reference pair for the Rust-side numerical check.
    save_file({"image": probe.contiguous(), "features": ref.contiguous()}, str(out_dir / "vision.ir.check.safetensors"))
    targets = sorted({o["target"] for o in ops})
    print(f"wrote {out_dir / 'vision.ir.json'}: {len(ops)} ops, {len(weights)} weights, "
          f"{len(targets)} distinct ATen ops")
    print("ATen ops:", " ".join(targets))


# --------------------------------------------------------------------------
# Universal CausalLM text export (any Hugging Face architecture)
# --------------------------------------------------------------------------

def _safetensor_keys(model_dir: Path) -> set[str]:
    from safetensors import safe_open
    keys: set[str] = set()
    for p in sorted(model_dir.glob("*.safetensors")):
        if p.name.endswith(".ir.safetensors") or p.name.endswith(".constants.safetensors") or ".check." in p.name:
            continue
        with safe_open(str(p), framework="pt", device="cpu") as f:
            keys.update(f.keys())
    return keys


def _main_dtype(model_dir: Path):
    """The floating-point type of most of the checkpoint's tensors."""
    import torch
    from collections import Counter
    from safetensors import safe_open

    count = Counter()
    for p in sorted(model_dir.glob("*.safetensors")):
        if ".ir." not in p.name:
            with safe_open(str(p), framework="pt", device="cpu") as f:
                count.update(f.get_slice(k).get_dtype() for k in f.keys())
    known = {"F16": torch.float16, "BF16": torch.bfloat16, "F32": torch.float32}
    return next((known[t] for t, _ in count.most_common() if t in known), None)


# --------------------------------------------------------------------------
# Opaque stateful SSM primitives
# --------------------------------------------------------------------------
#
# A traced graph is one stateless forward pass, so recurrent state (an SSM's
# conv window and recurrent matrix) cannot be expressed in plain ATen - the
# same reason SDPA is kept whole and fused into PagedAttention + KV cache.
# transformers routes every SSM family through the same named kernel hooks
# (`causal_conv1d_fn`, `chunk_gated_delta_rule`, ...: Mamba 1/2, Gated
# DeltaNet, Nemotron-H, Falcon-H1, Jamba, Bamba, LFM2, Kimi-Linear, ...).
# Swapping those hooks for opaque `llm::*` ops keeps each primitive as ONE node
# that llm-rs's `aten_fuse.rs` maps to a stateful runtime op. Per primitive,
# never per model. Eager behaviour is unchanged (each op calls the original
# reference implementation), and export still checks logits against eager HF.

# name of the function in the modeling modules -> which primitive replaces it
PRIMITIVE_HOOKS = {
    "causal_conv1d_fn": "causal_conv1d",
    "torch_chunk_gated_delta_rule": "gated_delta_rule",
    "torch_recurrent_gated_delta_rule": "gated_delta_rule",
    "chunk_kimi_delta_attention": "channel_delta_rule",
    "recurrent_kimi_delta_attention": "channel_delta_rule",
    "mamba2_chunk_scan": "mamba2_scan",
    "mamba_selective_scan": "selective_scan",
    "rwkv_linear_attention": "exponential_average",
}

_REFERENCE: dict = {}  # primitive -> transformers' own function


def _define_primitives() -> None:
    import torch

    if hasattr(torch.ops.llm, "expert_linear"):
        return

    @torch.library.custom_op("llm::causal_conv1d", mutates_args=(), schema="(Tensor x, Tensor weight, Tensor? bias, str activation) -> Tensor")
    def causal_conv1d(x, weight, bias, activation):
        """x [B, C, T], weight [C, K]: causal depthwise conv (+ activation)."""
        if "causal_conv1d" not in _REFERENCE:  # used by a rewrite alone
            y = torch.nn.functional.conv1d(torch.nn.functional.pad(x, (weight.shape[1] - 1, 0)), weight[:, None], bias, groups=x.shape[1])
            return torch.nn.functional.silu(y) if activation else y
        return _REFERENCE["causal_conv1d"](x, weight, bias, activation=activation or None).clone()

    @causal_conv1d.register_fake
    def _(x, weight, bias, activation):
        return torch.empty_like(x)

    @torch.library.custom_op("llm::gated_delta_rule", mutates_args=(), schema="(Tensor q, Tensor k, Tensor v, Tensor g, Tensor beta, bool use_qk_l2norm) -> Tensor")
    def gated_delta_rule(q, k, v, g, beta, use_qk_l2norm):
        """q/k [B, T, Hk, Dk], v [B, T, Hv, Dv], g/beta [B, T, Hv] -> [B, T, Hv, Dv].
        g [B, T, Hv, Dk] is a decay per key channel."""
        out, _ = _REFERENCE["gated_delta_rule" if g.dim() == 3 else "channel_delta_rule"](q, k, v, g=g, beta=beta, initial_state=None, output_final_state=False, use_qk_l2norm_in_kernel=use_qk_l2norm)
        return out.contiguous().clone()

    @gated_delta_rule.register_fake
    def _(q, k, v, g, beta, use_qk_l2norm):
        return torch.empty(v.shape, dtype=q.dtype, device=v.device)

    @torch.library.custom_op("llm::linear_recurrence", mutates_args=(), schema="(Tensor a, Tensor b, Tensor decay, Tensor c) -> Tensor")
    def linear_recurrence(a, b, decay, c):
        """a [B, T, H, R], b/c [B, T, H, N], decay [B, T, H] or [B, T, H, N].
        Per token: S = decay * S + a b^T; out = S c -> [B, T, H, R]."""
        decay = decay[..., None, None] if decay.dim() == 3 else decay[..., None, :]
        state = torch.zeros(a.shape[0], a.shape[2], a.shape[3], b.shape[3], dtype=a.dtype)
        out = []
        for t in range(a.shape[1]):
            state = decay[:, t] * state + a[:, t, :, :, None] * b[:, t, :, None, :]
            out.append((state * c[:, t, :, None, :]).sum(-1))
        return torch.stack(out, 1)

    @linear_recurrence.register_fake
    def _(a, b, decay, c):
        return torch.empty_like(a)

    @torch.library.custom_op("llm::expert_linear", mutates_args=(), schema="(Tensor x, Tensor weight, Tensor experts, bool transposed) -> Tensor")
    def expert_linear(x, weight, experts, transposed):
        """x [S, in], experts [S]: each row through its own matrix of weight
        [E, out, in], or [E, in, out] when `transposed`."""
        out = x.new_zeros(x.shape[0], weight.shape[2 if transposed else 1])
        for e in experts.unique().tolist():
            rows = experts == e
            out[rows] = x[rows] @ (weight[e] if transposed else weight[e].T)
        return out

    @expert_linear.register_fake
    def _(x, weight, experts, transposed):
        return x.new_empty(x.shape[0], weight.shape[2 if transposed else 1])


def _install_opaque_primitives(model) -> list[str]:
    """Patch every loaded transformers modeling module's recurrent hooks, and
    the mixture-of-experts one, with opaque `llm::*` ops. Returns their names."""
    import torch
    import torch.nn.functional as F

    _define_primitives()

    def conv_hook(hidden_states, weight, bias=None, activation=None, **kwargs):
        # The runtime's convolution knows SiLU; others are ops of their own.
        inside = activation if activation in ("silu", "swish") else None
        y = torch.ops.llm.causal_conv1d(hidden_states, weight, bias, inside or "")
        if activation is not None and inside is None:
            from transformers.activations import ACT2FN
            y = ACT2FN[activation](y)
        return y

    def gdr_hook(query, key, value, g, beta, chunk_size=64, initial_state=None, output_final_state=False,
                 use_qk_l2norm_in_kernel=False, **kwargs):
        if initial_state is not None or output_final_state:
            _fail("gated_delta_rule export expects a stateless forward (use_cache=False)")
        return torch.ops.llm.gated_delta_rule(query, key, value, g, beta, bool(use_qk_l2norm_in_kernel)), None

    def mamba2_hook(hidden_states, dt, A, B, C, chunk_size=None, D=None, dt_bias=None, initial_states=None,
                    dt_softplus=False, dt_limit=(0.0, float("inf")), return_final_states=False, **kwargs):
        if initial_states is not None or return_final_states:
            _fail("mamba2_chunk_scan export expects a stateless forward (use_cache=False)")
        heads = hidden_states.shape[2]
        dt = dt if dt_bias is None else dt + dt_bias.to(dt.dtype)
        dt = F.softplus(dt) if dt_softplus else dt
        if tuple(dt_limit) != (0.0, float("inf")) or not dt_softplus:
            dt = torch.clamp(dt, min=dt_limit[0], max=dt_limit[1])
        x, dt = hidden_states.float(), dt.float()
        per_head = lambda t: t.float().unsqueeze(3).expand(-1, -1, -1, heads // t.shape[2], -1).flatten(2, 3)
        y = torch.ops.llm.linear_recurrence(x * dt[..., None], per_head(B), torch.exp(A.float() * dt), per_head(C))
        return y if D is None else y + D[..., None] * x

    def selective_hook(hidden_states, dt, A, B, C, D=None, z=None, delta_bias=None, delta_softplus=False,
                       return_last_state=False, **kwargs):
        if return_last_state:
            _fail("mamba_selective_scan export expects a stateless forward (use_cache=False)")
        dt = dt if delta_bias is None else dt + delta_bias.to(dt.dtype)[..., None]
        dt = F.softplus(dt) if delta_softplus else dt
        # Channels are heads of width one: [B, C, T] -> [B, T, C, 1].
        x, step = hidden_states.float().transpose(1, 2)[..., None], dt.float().transpose(1, 2)[..., None]
        b, c = B.float().transpose(1, 2).unsqueeze(2), C.float().transpose(1, 2).unsqueeze(2)
        c = c.expand(-1, -1, x.shape[2], -1)
        y = torch.ops.llm.linear_recurrence(x * step, b.expand(-1, -1, x.shape[2], -1), torch.exp(A.float() * step), c)
        y = y.squeeze(-1).transpose(1, 2)
        y = y if D is None else y + hidden_states * D[None, :, None]
        return (y if z is None else y * F.silu(z)).to(hidden_states.dtype)

    def previous(x):
        """x [B, T, C] of the token before, zero for the first."""
        weight = torch.tensor([1.0, 0.0], dtype=x.dtype).expand(x.shape[-1], 2)
        return torch.ops.llm.causal_conv1d(x.transpose(1, 2), weight, None, "").transpose(1, 2)

    def average_hook(time_decay, time_first, key, value, state=None, return_state=False):
        """Mean of the values with weights exp(key), those of earlier tokens
        fading by exp(-exp(time_decay)) each step after the first."""
        if state is not None or return_state:
            _fail("a weighted average over the text expects a stateless forward (use_cache=False)")
        weight, value = torch.exp(key.float()), value.float()
        sums = torch.stack([weight * value, weight], -1)  # [B, T, C, 2]
        sums = previous(sums.flatten(2)).reshape(sums.shape)
        one = torch.ones_like(sums[..., :1])
        decay = torch.exp(-torch.exp(time_decay.float())) * torch.ones_like(weight)
        past = torch.ops.llm.linear_recurrence(sums, one, decay, one)
        own = weight * torch.exp(time_first.float())
        return ((past[..., 0] + own * value) / (past[..., 1] + own)).to(key.dtype), None

    # Padding by one row in front and minus one behind is a shift by a token.
    if not hasattr(torch.nn.ZeroPad2d, "_llm_pad"):
        torch.nn.ZeroPad2d._llm_pad = torch.nn.ZeroPad2d.forward
        torch.nn.ZeroPad2d.forward = lambda self, x: previous(x) if tuple(self.padding) == (0, 0, 1, -1) and x.dim() == 3 else self._llm_pad(x)

    hooks = {"exponential_average": average_hook, "causal_conv1d": conv_hook, "gated_delta_rule": gdr_hook, "channel_delta_rule": gdr_hook, "mamba2_scan": mamba2_hook, "selective_scan": selective_hook}
    patched: list[str] = []
    for mod in [m for n, m in list(sys.modules.items()) if n.startswith("transformers.models.") and m is not None]:
        for name, key in PRIMITIVE_HOOKS.items():
            fn = mod.__dict__.get(name)
            if callable(fn) and getattr(fn, "__module__", "").startswith("transformers."):
                _REFERENCE.setdefault(key, fn)
                setattr(mod, name, hooks[key])
            if callable(fn):
                patched.append(name)

    # Every experts class that transformers can run in batches (their weights
    # are 3D tensors) goes through one registry.
    try:
        from transformers.integrations.moe import ALL_EXPERTS_FUNCTIONS
    except ImportError:
        return sorted(set(patched))

    def experts(self, hidden_states, top_k_index, top_k_weights):
        n, k, dim = hidden_states.shape[0], top_k_index.shape[-1], hidden_states.shape[-1]
        x = hidden_states.unsqueeze(1).expand(-1, k, -1).reshape(-1, dim)
        ids = top_k_index.reshape(-1)

        def linear(x, name):
            y = torch.ops.llm.expert_linear(x, getattr(self, name), ids, bool(self.is_transposed))
            return y + getattr(self, name + "_bias")[ids] if self.has_bias else y

        y = self._apply_gate(linear(x, "gate_up_proj")) if self.has_gate else self.act_fn(linear(x, "up_proj"))
        y = linear(y, "down_proj")
        if self.has_post_expert_norm:
            y = self.post_expert_norm(y)
        y = y * top_k_weights.reshape(-1).unsqueeze(-1)
        return y.view(n, k, dim).sum(dim=1).to(hidden_states.dtype)

    for name in ("deepgemm", "batched_mm", "grouped_mm", "sonicmoe"):
        ALL_EXPERTS_FUNCTIONS[name] = experts
    for m in model.modules():
        if hasattr(m, "_apply_gate") and hasattr(m, "is_transposed"):
            m.config._experts_implementation = "batched_mm"
            patched.append("experts")
    return sorted(set(patched))


def resolved_config(config) -> dict:
    """The sizes of a decoder under the names of `config.json` that most models
    use, whatever the names in this one's (`n_embd`, `d_model`, ...)."""
    c = config.get_text_config()

    def value(n):
        try:
            return getattr(c, n, None)
        except Exception:  # differs between layers: the largest
            return [v for v in (getattr(layer, n, None) for layer in c.per_layer_config) if v is not None]

    def number(*names):
        for n in names:
            v = value(n)
            if isinstance(v, (list, tuple)) and v and all(isinstance(x, (int, float)) for x in v):
                v = max(v)
            if isinstance(v, (int, float)) and not isinstance(v, bool) and v > 0:
                return int(v)
        return None

    hidden = number("hidden_size", "n_embd", "d_model") or _fail("the model's config has no hidden size")
    heads = number("num_attention_heads", "n_head", "num_heads", "n_heads") or 1
    out = {
        "vocab_size": number("vocab_size"),
        "hidden_size": hidden,
        "num_hidden_layers": number("num_hidden_layers", "n_layer", "n_layers", "num_layers") or 1,
        "num_attention_heads": heads,
        "num_key_value_heads": number("num_key_value_heads", "num_kv_heads") or heads,
        "head_dim": number("head_dim") or max(hidden // heads, 1),
        "intermediate_size": number("intermediate_size", "n_inner", "ffn_dim", "ffn_hidden_size", "d_ff") or 4 * hidden,
        "max_position_embeddings": number("max_position_embeddings", "n_positions", "max_seq_len", "seq_length", "n_ctx"),
    }
    if isinstance(getattr(c, "bos_token_id", None), int):
        out["bos_token_id"] = c.bos_token_id
    return {k: v for k, v in out.items() if v is not None}


@contextlib.contextmanager
def _or_fail(what):
    """Turns an exception of the model's own code into one line."""
    try:
        yield
    except Exception as e:
        lines = [line.strip() for line in str(e).splitlines() if line.strip()] or [""]
        _fail(f"{what}: {type(e).__name__}: {lines[0][:300]}")


def _eager_logits(model, wrapper, ids, positions):
    """The logits with every attention written out, or None for a model that
    has only one formulation of it."""
    import torch

    configs = {id(c): c for m in model.modules() for c in [getattr(m, "config", None)] if hasattr(c, "_attn_implementation")}
    before = {i: c._attn_implementation for i, c in configs.items()}
    try:
        for c in configs.values():
            c._attn_implementation = "eager"
        with torch.no_grad():
            return wrapper(ids, positions)
    except Exception as e:  # not every model can switch
        print(f"  note: no second formulation of the attention to compare with ({type(e).__name__})")
        return None
    finally:
        for i, c in configs.items():
            c._attn_implementation = before[i]


# How far two formulations of one model may be apart, in ranges of its logits.
SAME_LOGITS = 1e-4


def _attention(q, k, v, mask, scale, softcap=None, sinks=None):
    """Attention as the runtime computes it: scores go through
    `softcap * tanh(x / softcap)`, and each head's sink is one more score,
    whose value is zero. All F32, output `[1, T, H, D]`."""
    import torch

    repeat = q.shape[1] // k.shape[1]
    k, v = k.repeat_interleave(repeat, dim=1).float(), v.repeat_interleave(repeat, dim=1).float()
    scores = torch.matmul(q.float(), k.transpose(2, 3)) * scale
    if softcap:
        scores = torch.tanh(scores / softcap) * softcap
    if mask is not None:
        low = torch.finfo(scores.dtype).min
        scores = scores.masked_fill(~mask, low) if mask.dtype == torch.bool else scores + mask
    if sinks is not None:
        scores = torch.cat([scores, sinks.float().view(1, -1, 1, 1).expand(1, -1, scores.shape[2], 1)], dim=-1)
    return torch.matmul(scores.softmax(-1)[..., : k.shape[2]], v).transpose(1, 2).to(q.dtype)


def _attention_form(fn, module, q, k, v, scaling, options) -> dict | None:
    """The `softcap` and `sinks` with which [`_attention`] computes what the
    model's own attention function does, found by trying the numbers that the
    function is given: `{}` when it needs neither, None when nothing fits."""
    import torch

    heads, tokens = q.shape[1], q.shape[2]
    mask = torch.full((1, 1, tokens, tokens), torch.finfo(torch.float32).min).triu(1)
    random = torch.Generator().manual_seed(0)
    numbers = {float(x) for x in [*options.values(), *vars(module).values()] if type(x) in (int, float) and x > 0}
    weights = [w for _, w in [*module.named_parameters(recurse=False), *module.named_buffers(recurse=False)] if w is not None and w.numel() == heads]
    # Weak scores show a sink, strong ones a cap.
    probes = []
    for strength in (1.0, 25.0):
        a, b, c = (torch.randn(t.shape, generator=random) for t in (q, k, v))
        a = a * strength / (scaling * q.shape[3] ** 0.5)
        probes.append((a, b, c, fn(module, a, b, c, mask, scaling=scaling, **options)[0]))
    for sinks in [None, *(w.detach() for w in weights)]:
        for cap in [None, *sorted(numbers)]:
            if all(float((_attention(a, b, c, mask, scaling, cap, sinks) - want).abs().max()) < 1e-4 for a, b, c, want in probes):
                return {**({"softcap": cap} if cap else {}), **({} if sinks is None else {"sinks": sinks.float().reshape(-1).tolist()})}
    return None


class _AttentionForms:
    """Watches the model's attention functions: `of` has the form of each
    attention module that needs more than scaled_dot_product_attention, and
    `calls` those of the last run of the SDPA formulation in its order."""

    def __init__(self):
        self.of, self.calls, self.exact = {}, [], False
        self.unknown = set()  # attention classes that compute something else

    def watch_eager(self):
        """Patches every modeling module's plain attention function."""
        import torch

        def watched(fn):
            def eager_attention_forward(module, query, key, value, attention_mask, scaling=None, dropout=0.0, **kwargs):
                scaling = query.shape[-1] ** -0.5 if scaling is None else scaling
                if id(module) not in self.of and isinstance(scaling, (int, float)):
                    options = {k: x for k, x in kwargs.items() if type(x) in (int, float)}
                    try:
                        form = _attention_form(fn, module, query, key, value, float(scaling), options)
                    except Exception as e:
                        print(f"  note: {type(module).__name__} cannot be probed ({type(e).__name__}: {e})")
                        form = None
                    if form is None:
                        self.unknown.add(type(module).__name__)
                    self.of[id(module)] = form or {}
                return fn(module, query, key, value, attention_mask, scaling=scaling, dropout=dropout, **kwargs)
            return eager_attention_forward

        for name, mod in list(sys.modules.items()):
            fn = getattr(mod, "__dict__", {}).get("eager_attention_forward")
            if name.startswith("transformers.models.") and callable(fn):
                mod.eager_attention_forward = watched(fn)

    def install_sdpa(self):
        """Has the SDPA formulation leave the caps out, which go beside it."""
        from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

        sdpa = ALL_ATTENTION_FUNCTIONS["sdpa"]

        def forward(module, query, key, value, attention_mask, dropout=0.0, scaling=None, is_causal=None, **kwargs):
            form = self.of.get(id(module), {})
            self.calls.append(form)
            if form and self.exact:
                scale = query.shape[-1] ** -0.5 if scaling is None else scaling
                if attention_mask is None:
                    n = query.shape[2]
                    attention_mask = query.new_ones((n, n), dtype=bool).tril()
                sinks = query.new_tensor(form["sinks"]) if "sinks" in form else None
                return _attention(query, key, value, attention_mask, scale, form.get("softcap"), sinks), None
            kwargs = {k: x for k, x in kwargs.items() if "softcap" not in form or type(x) is not float or x != form["softcap"]}
            return sdpa(module, query, key, value, attention_mask, dropout=dropout, scaling=scaling, is_causal=is_causal, **kwargs)

        ALL_ATTENTION_FUNCTIONS["sdpa"] = forward


def _half_drift(model, wrapper, ids, positions, exact, picked):
    """How far the logits move when the model runs in BF16, as devices do: that
    is rounding, which the engine's check must allow. One token may be lucky, so
    it is the most of the last eight. None where the model does not run in BF16.
    Turns its weights into BF16."""
    import torch

    keep = [n for names in (getattr(model, "_keep_in_fp32_modules", None), getattr(model, "_keep_in_fp32_modules_strict", None)) for n in names or ()]
    for name, p in model.named_parameters():
        if p.dtype == torch.float32 and not any(k in name for k in keep):
            p.data = p.data.to(torch.bfloat16)
    try:
        with torch.no_grad():
            half = wrapper(ids, positions)[0, -8:].float()
    except RuntimeError as e:
        print(f"  note: the model does not run in BF16 ({str(e).splitlines()[0][:120]})")
        return None
    exact = exact[0, -8:].float()
    spread = (exact.amax(-1) - exact.amin(-1)).clamp_min(1e-6)
    drift = float(((half - exact)[:, picked].abs().amax(-1) / spread).max())
    return drift if math.isfinite(drift) else None


def export_text(model_dir: Path, out_dir: Path) -> None:
    """Export ANY Hugging Face CausalLM to universal ATen Graph IR (`graph.ir.json`).

    - Dynamic `seq_len` (`-1000001` sentinel) so one graph serves arbitrary prefill
      lengths and decode batch sizes.
    - Preserves `aten.scaled_dot_product_attention.default` so llm-rs's generic
      Rust fusion pass (`aten_fuse.rs`) rewrites every attention block into fused
      `PagedAttention` + paged KV cache + CUDA graphs with zero per-model code.
    - Zero weight duplication: references the model's existing `.safetensors` keys
      directly; only lifted non-checkpoint buffers (e.g. `inv_freq`) are written to
      `graph.ir.constants.safetensors`.
    """
    import torch
    import transformers
    from safetensors.torch import save_file
    from torch._decomp import core_aten_decompositions

    torch.manual_seed(0)
    _WHY.clear()
    reuse_keys = _safetensor_keys(model_dir)
    if not reuse_keys:
        _fail(f"no .safetensors weight files found in {model_dir}")

    print(f"loading HF CausalLM from {model_dir} ({len(reuse_keys)} checkpoint tensors)...")
    try:
        model = transformers.AutoModelForCausalLM.from_pretrained(
            model_dir,
            dtype=torch.float32,
            attn_implementation="sdpa",
            low_cpu_mem_usage=True,
        ).eval()
    except ValueError as e:
        if "scaled_dot_product_attention" not in str(e):
            raise
        # Some models say so because of one of their options or a part other
        # than the decoder. Whether it holds here is checked below.
        print("  note: the model declines SDPA; trying it on the decoder...")
        model = transformers.AutoModelForCausalLM.from_pretrained(
            model_dir,
            dtype=torch.float32,
            attn_implementation="eager",
            low_cpu_mem_usage=True,
        ).eval()
        text = model.config.get_text_config()
        for m in model.modules():
            c = getattr(m, "config", None)
            if type(c) is type(text) and hasattr(c, "_attn_implementation"):
                c._attn_implementation = "sdpa"

    loaded = {name: p._version for name, p in model.named_parameters()}

    class CausalLmWrapper(torch.nn.Module):
        def __init__(self, inner):
            super().__init__()
            self.model = inner

        def forward(self, input_ids, position_ids):
            return self.model(
                input_ids=input_ids,
                position_ids=position_ids,
                use_cache=False,
                return_dict=True,
            ).logits

    wrapper = CausalLmWrapper(model).eval()
    vocab = int(model.get_output_embeddings().weight.shape[0]) if model.get_output_embeddings() is not None else int(model.config.get_text_config().vocab_size)
    check_ids = torch.tensor([[(i * 7919 + 11) % vocab for i in range(32)]], dtype=torch.long)
    check_pos = torch.arange(32)[None]
    # What the model itself computes: the plain formulation of its attention.
    forms = _AttentionForms()
    forms.watch_eager()
    reference = _eager_logits(model, wrapper, check_ids, check_pos)
    forms.install_sdpa()

    patched = _install_opaque_primitives(model)
    if patched:
        print(f"  opaque primitives: {', '.join(patched)}")
    why = check_logits = None
    try:
        forms.exact = True
        with torch.no_grad():
            check_logits = wrapper(check_ids, check_pos)
    except Exception as e:
        if reference is None:
            raise
        why = f"{type(e).__name__}: {e}"
    forms.exact, calls = False, list(forms.calls)
    if reference is not None and check_logits is not None:
        off = float((check_logits - reference).abs().max()) / max(float(reference.max() - reference.min()), 1e-6)
        print(f"  SDPA and the plain formulation differ by {off:.1e} of the logits' range")
        if not off < SAME_LOGITS:
            why = f"its logits differ by {off:.1e} of their range"
    if forms.unknown:
        why = f"{', '.join(sorted(forms.unknown))} computes something else"
    if why is not None:
        print(f"  note: not scaled_dot_product_attention ({why}); tracing the attention that the model writes out")
        for m in model.modules():
            if hasattr(getattr(m, "config", None), "_attn_implementation"):
                m.config._attn_implementation = "eager"
        with torch.no_grad():
            check_logits, calls = wrapper(check_ids, check_pos), []
        off = float((check_logits - reference).abs().max()) / max(float(reference.max() - reference.min()), 1e-6)
        if not off < SAME_LOGITS:
            _fail(f"the traced formulation of the model is not its own: the logits differ by {off:.1e} of their range")
        _WHY.append(f"it is not scaled_dot_product_attention: {why}")

    probe_ids = torch.tensor([[1, 2, 3, 4]], dtype=torch.long)
    probe_pos = torch.tensor([[0, 1, 2, 3]], dtype=torch.long)

    config = resolved_config(model.config)
    longest = config.get("max_position_embeddings", 8192)
    dynamic_shapes = {"input_ids": {1: torch.export.Dim.DYNAMIC}, "position_ids": {1: torch.export.Dim.DYNAMIC}}

    print("tracing with torch.export (dynamic seq_len)...")
    with _or_fail("torch.export cannot trace this model for texts of every length"):
        ep = torch.export.export(wrapper, (probe_ids, probe_pos), dynamic_shapes=dynamic_shapes, strict=False)

    # Preserve scaled_dot_product_attention so llm-rs fuses it into PagedAttention + KV cache.
    decomps = dict(core_aten_decompositions())
    for k in list(decomps.keys()):
        if "scaled_dot_product" in str(k):
            del decomps[k]
    ep = ep.run_decompositions(decomps)

    # Detect the symbolic name assigned to seq_len (typically "s0" or "s1").
    sym_seq_name = None
    for node in ep.graph.nodes:
        if node.op == "placeholder" and node.name == ep.graph_signature.user_inputs[0]:
            val = node.meta.get("val")
            if val is not None and len(val.shape) >= 2 and isinstance(val.shape[1], torch.SymInt):
                sym_seq_name = str(val.shape[1])
                break

    # Branches the trace took hold for the lengths of this range only.
    for sym, r in ep.range_constraints.items():
        if str(sym) != sym_seq_name or (r.lower <= 2 and r.upper >= longest):
            continue
        # A model that works in blocks was traced for its first one. What it
        # computes may still be the same for all, once written without them.
        lengths = [int(r.upper) + 1, 3 * int(r.upper) + 7] if r.lower <= 2 and 2 <= r.upper <= 1024 else []
        same = False
        if lengths:
            drop_block_ends(ep, int(r.upper))
            drop_zeros(ep)
            same = decayed_sums(ep, sym_seq_name, int(r.upper)) > 0
        for length in lengths if same else []:
            ids = _other_tokens(ep, length)
            with torch.no_grad(), contextlib.suppress(RuntimeError):
                want, got = wrapper(ids, torch.arange(length)[None]), None
                got = _Evaluate(ep, length, mixed=True)(next(n for n in ep.graph.nodes if n.op == "output").args[0][0])
            off = float("inf") if got is None else float((got - want).abs().max()) / max(float(want.max() - want.min()), 1e-6)
            print(f"  traced for up to {r.upper} tokens; with {length} its logits differ by {off:.1e} of their range")
            # Rounding adds up over a long text: in F32 a model is 1e-4 from
            # its own logits in F64, where a mistake shows as 1e-1.
            same = same and off < 10 * SAME_LOGITS
        if not same:
            _fail(f"the model computes differently for texts outside {r.lower}..{r.upper} tokens")

    attention = classify_attention(ep, longest, sym_seq_name)
    if any(calls):
        if len(calls) != len(attention):
            _fail(f"the trace has {len(attention)} attentions but the model ran {len(calls)}")
        for info, form in zip(attention.values(), calls):
            info.update(form)
    written_out = written_out_attention(ep, sym_seq_name, longest)
    if attention and written_out:
        _fail("the model has attention of two kinds, which is not supported")
    attention.update({name: info for name, (info, _) in written_out.items()})
    products = {name: nodes for name, (_, nodes) in written_out.items()}
    positions = absolute_positions(ep, sym_seq_name)
    check_tokens_stay_apart(ep, attention, positions, sym_seq_name, products)

    # Weights that the model changed itself are not those of the checkpoint.
    changed = {name for name, p in model.named_parameters() if p._version != loaded.get(name)}
    if changed:
        print(f"  {len(changed)} weights are kept as the model changes them after loading")
        reuse_keys = reuse_keys - changed - {name.removeprefix("model.") for name in changed}

    token_masks = {}
    ops, outputs, extra_consts = lower_exported_program(
        ep,
        ["input_ids", "position_ids"],
        "ir_const",
        strip_prefix="model.",
        reuse_weights=reuse_keys,
        sym_seq_name=sym_seq_name,
        attention=attention,
        positions=positions,
        folded=constant_nodes(ep),
        products=products,
        token_masks=token_masks,
    )
    if len(outputs) != 1:
        _fail(f"expected 1 logits output, got {outputs}")

    # Rename final output activation to canonical "logits" expected by CandleBackend.
    orig_out = outputs[0]
    for op in reversed(ops):
        if orig_out in op["outputs"]:
            op["outputs"] = ["logits" if o == orig_out else o for o in op["outputs"]]
            break

    # Verify exported program matches eager HF model on probe input.
    with torch.no_grad():
        ref_logits = wrapper(probe_ids, probe_pos)
        exp_logits = ep.module()(probe_ids, probe_pos)
        if isinstance(exp_logits, (tuple, list)):
            exp_logits = exp_logits[0]
    if not torch.allclose(exp_logits.float(), ref_logits.float(), atol=1e-3, rtol=1e-3):
        max_diff = (exp_logits.float() - ref_logits.float()).abs().max().item()
        _fail(f"exported CausalLM diverges from eager HF model (max_diff={max_diff:.6f})")

    # The engine runs these tokens after loading and refuses the graph when it
    # computes something else (a mask, scale or position it does not carry over).
    check_last = check_logits[0, -1].float()
    k = min(16, check_last.shape[0])
    picked = sorted({*check_last.topk(k).indices.tolist(), *(-check_last).topk(k).indices.tolist()})

    out_dir.mkdir(parents=True, exist_ok=True)
    sdpa_count = sum(1 for o in ops if "scaled_dot_product" in o.get("target", ""))
    ir = {
        "version": GRAPH_IR_VERSION,
        "model_type": getattr(model.config, "model_type", "unknown"),
        "task": "causal_lm",
        "inputs": ["input_ids", "position_ids"],
        "outputs": ["logits"],
        "meta": {
            "sym_seq_len": -1000001,
            "sdpa_layers": sdpa_count,
            "vocab_size": config.get("vocab_size", 0),
            "config": config,
            "checkpoint": checkpoint_fingerprint(model_dir),
            **({"token_masks": token_masks} if token_masks else {}),
            "check": {
                "tokens": check_ids[0].tolist(),
                "ids": picked,
                "logits": [float(check_last[i]) for i in picked],
            },
        },
        "graph": {"ops": ops},
    }
    if extra_consts:
        # Parameters that the checkpoint has under other names or in pieces:
        # in its own precision, which is all they hold.
        stored = _main_dtype(model_dir)
        for name in {f"ir_const.{n.removeprefix('model.')}" for n, _ in wrapper.named_parameters()} & set(extra_consts):
            if stored is not None and extra_consts[name].is_floating_point():
                extra_consts[name] = extra_consts[name].to(stored)
        save_file(extra_consts, str(out_dir / "graph.ir.constants.safetensors"))
    # Last, as it changes the model.
    drift = _half_drift(model, wrapper, check_ids, check_pos, check_logits, picked)
    if drift is not None:
        ir["meta"]["check"]["half_drift"] = drift
        print(f"  in BF16 the model is {drift:.2%} of the logits' range off its own F32")
    (out_dir / "graph.ir.json").write_text(json.dumps(ir, allow_nan=False))

    targets = sorted({o["target"] for o in ops})
    print(
        f"wrote {out_dir / 'graph.ir.json'}: {len(ops)} ops ({sdpa_count} SDPA layers), "
        f"{len(extra_consts)} lifted consts, {len(targets)} distinct ATen ops (sym_seq={sym_seq_name})"
    )
    print("ATen ops:", " ".join(targets))


def export_audio(model_dir: Path, out_dir: Path) -> None:
    """Export ANY HF audio-language model's audio encoder (`get_audio_features`) to `audio.ir.json`."""
    import torch
    import transformers
    from safetensors.torch import save_file

    torch.manual_seed(0)
    model = transformers.AutoModelForImageTextToText.from_pretrained(
        model_dir, dtype=torch.float32, low_cpu_mem_usage=True
    ).eval()
    feat_fn = getattr(model, "get_audio_features", None)
    if feat_fn is None and hasattr(model, "model"):
        feat_fn = getattr(model.model, "get_audio_features", None)
    if feat_fn is None:
        _fail(f"{type(model).__name__} has no get_audio_features method")

    cfg = getattr(model.config, "audio_config", model.config)
    mel_bins = int(getattr(cfg, "num_mel_bins", getattr(cfg, "input_feat_size", 128)) or 128)
    probe_frames = int(getattr(cfg, "max_source_positions", 300) or 300)
    probe = torch.randn(1, mel_bins, min(probe_frames, 300), dtype=torch.float32)

    class AudioPath(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.model = model

        def forward(self, audio):
            sig = inspect.signature(feat_fn)
            if "input_features" in sig.parameters:
                return _features_tensor(feat_fn(input_features=audio))
            return _features_tensor(feat_fn(audio))

    wrapper = AudioPath().eval()
    with torch.no_grad():
        ref = wrapper(probe)
    ep = torch.export.export(wrapper, (probe,), strict=False)
    ep = ep.run_decompositions()
    ops, outputs, weights = lower_exported_program(ep, ["audio"], "audio")

    out_dir.mkdir(parents=True, exist_ok=True)
    ir = {
        "version": GRAPH_IR_VERSION,
        "model_type": getattr(model.config, "model_type", "unknown"),
        "task": "audio_encoder",
        "inputs": ["audio"],
        "outputs": outputs,
        "meta": {"num_mel_bins": mel_bins, "hidden": int(ref.shape[-1])},
        "graph": {"ops": ops},
    }
    (out_dir / "audio.ir.json").write_text(json.dumps(ir, allow_nan=False))
    save_file(weights, str(out_dir / "audio.ir.safetensors"))
    print(f"wrote {out_dir / 'audio.ir.json'}: {len(ops)} ops, {len(weights)} weights")


def checkpoint_fingerprint(model_dir: Path) -> str:
    """64-bit FNV-1a of config.json and of every checkpoint tensor's name, shape,
    size and ends. The engine computes the same (`graph/ir.rs`) and does not run
    a graph on another checkpoint than the one it was traced from."""
    h = 0xCBF29CE484222325

    def add(data: bytes) -> None:
        nonlocal h
        for b in data:
            h = (h ^ b) * 0x100000001B3 & 0xFFFFFFFFFFFFFFFF

    add((model_dir / "config.json").read_bytes())
    skip = ("adapter_", "consolidated")
    for path in sorted(p for p in model_dir.glob("*.safetensors") if ".ir." not in p.name and not p.name.startswith(skip)):
        with open(path, "rb") as f:
            size = int.from_bytes(f.read(8), "little")
            tensors = json.loads(f.read(size))
            tensors.pop("__metadata__", None)
            for name in sorted(tensors, key=str.encode):
                begin, end = tensors[name]["data_offsets"]
                add(f"{name} {','.join(map(str, tensors[name]['shape']))} {end - begin} ".encode())
                f.seek(8 + size + begin)
                add(f.read(min(64, end - begin)))
                f.seek(8 + size + max(begin, end - 64))
                add(f.read(min(64, end - begin)))
    return f"{h:016x}"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    v = sub.add_parser("vision", help="export the image-feature path of a vision-language model")
    v.add_argument("--model", required=True, type=Path, help="local HF model directory")
    v.add_argument("--out", type=Path, help="output directory (default: the model directory)")
    a = sub.add_parser("audio", help="export the audio-feature path of an audio-language model")
    a.add_argument("--model", required=True, type=Path, help="local HF model directory")
    a.add_argument("--out", type=Path, help="output directory (default: the model directory)")
    t = sub.add_parser("text", help="export any HF CausalLM text model to universal ATen Graph IR")
    t.add_argument("--model", required=True, type=Path, help="local HF model directory")
    t.add_argument("--out", type=Path, help="output directory (default: the model directory)")
    args = ap.parse_args()
    if args.cmd == "vision":
        export_vision(args.model, args.out or args.model)
    elif args.cmd == "audio":
        export_audio(args.model, args.out or args.model)
    elif args.cmd == "text":
        export_text(args.model, args.out or args.model)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
