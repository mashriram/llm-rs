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
import inspect
import json
import math
import operator
import sys
from pathlib import Path

GRAPH_IR_VERSION = 1


def _fail(msg: str) -> "NoReturn":  # type: ignore[name-defined]
    print(f"error: {msg}", file=sys.stderr)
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
):
    """Lower a decomposed `torch.export.ExportedProgram` to IR ops.

    Returns (ops, outputs, weights) where `weights` maps IR weight names to
    tensors that must be saved alongside the graph. When `reuse_weights` is
    provided, parameters whose checkpoint name (after `strip_prefix`) already
    exists in the model's `.safetensors` files are referenced directly with
    zero weight duplication.
    """
    import torch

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

    def is_sym_seq(x) -> bool:
        if sym_seq_name is None:
            return False
        if isinstance(x, torch.fx.Node):
            return refs.get(x.name, (None, None))[0] == "sym_seq"
        return isinstance(x, torch.SymInt) and str(x) == sym_seq_name

    def conv(a, *, target: str = ""):
        if isinstance(a, torch.fx.Node):
            kind, name = refs[a.name]
            if kind == "const":
                return conv(name, target=target)
            if kind == "sym_seq":
                # Dynamic sequence length sentinel (-1000001) resolved at runtime from input_ids.dim(1).
                return {"kind": "Int", "v": -1000001}
            return {"kind": "Weight" if kind == "weight" else "Act", "v": name}
        if isinstance(a, torch.SymInt):
            if sym_seq_name is not None and str(a) == sym_seq_name:
                return {"kind": "Int", "v": -1000001}
            if hasattr(a, "node") and hasattr(a.node, "hint"):
                return {"kind": "Int", "v": int(a.node.hint)}
            _fail(f"unsupported SymInt {a!r} in {target}")
        if isinstance(a, (list, tuple)):
            if any(is_sym_seq(x) for x in a):
                out_ints = []
                for x in a:
                    if is_sym_seq(x):
                        out_ints.append(-1000001)
                    elif isinstance(x, torch.fx.Node) and refs.get(x.name, (None,))[0] == "const":
                        out_ints.append(int(refs[x.name][1]))
                    elif isinstance(x, int):
                        out_ints.append(int(x))
                    elif isinstance(x, torch.SymInt) and hasattr(x, "node") and hasattr(x.node, "hint"):
                        out_ints.append(int(x.node.hint))
                    else:
                        _fail(f"unsupported mixed sym list element {x!r} in {target}")
                return {"kind": "Ints", "v": out_ints}
            if all(isinstance(x, torch.fx.Node) for x in a) and a:
                return {"kind": "Acts", "v": [conv(x, target=target) for x in a]}
            if all(isinstance(x, bool) for x in a) and a:
                return {"kind": "Bools", "v": list(a)}
            if all(isinstance(x, int) and not isinstance(x, bool) for x in a):
                return {"kind": "Ints", "v": [int(x) for x in a]}
            if all(isinstance(x, (int, float)) and not isinstance(x, bool) for x in a):
                return {"kind": "Floats", "v": [float(x) for x in a]}
            if all(x is None or isinstance(x, torch.fx.Node) for x in a):
                return {"kind": "OptActs", "v": [None if x is None else conv(x, target=target) for x in a]}
            _fail(f"unsupported list argument {a!r}")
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

    outputs = []
    for node in ep.graph.nodes:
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
            # Assertion / guard ops with no tensor users (e.g. torch._assert_scalar,
            # aten._assert_tensor_metadata) are compile-time shape checks.
            if not node.users and any(k in target for k in ("_assert", "_check", "constrain")):
                continue
            # Track dynamic seq_len SymInt (e.g. aten.sym_size.int(input_ids, 1)).
            val = node.meta.get("val")
            if target == "aten.sym_size.int":
                if sym_seq_name is not None and isinstance(val, torch.SymInt) and str(val) == sym_seq_name:
                    refs[node.name] = ("sym_seq", sym_seq_name)
                elif isinstance(val, int):
                    refs[node.name] = ("const", int(val))
                elif hasattr(val, "node") and hasattr(val.node, "hint"):
                    refs[node.name] = ("const", int(val.node.hint))
                else:
                    _fail(f"unsupported sym_size.int val={val!r}")
                continue
            # Scalar Python/SymInt ops (e.g. operator.ge/add/mul on shape ints)
            # that evaluate to a concrete Python scalar during export.
            if not target.startswith(("aten.", "llm.")):
                if sym_seq_name is not None and isinstance(val, torch.SymInt) and str(val) == sym_seq_name:
                    refs[node.name] = ("sym_seq", sym_seq_name)
                    continue
                if isinstance(val, (bool, int, float)):
                    refs[node.name] = ("const", val)
                    continue
                if hasattr(val, "node") and hasattr(val.node, "hint"):
                    refs[node.name] = ("const", val.node.hint)
                    continue
                if not node.users:
                    continue
                _fail(f"non-ATen op after decomposition: {target} (val={val!r})")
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

# hook global name -> (installer key)
SSM_PRIMITIVE_HOOKS = {
    "causal_conv1d_fn": "causal_conv1d",
    "torch_chunk_gated_delta_rule": "gated_delta_rule",
    "torch_recurrent_gated_delta_rule": "gated_delta_rule",
}


def _install_opaque_ssm_primitives() -> list[str]:
    """Patch every loaded transformers modeling module's SSM hooks with opaque
    `llm::*` custom ops. Returns the list of patched `module.hook` names."""
    import torch

    originals: dict[str, object] = {}
    patched: list[str] = []
    modules = [m for n, m in list(sys.modules.items()) if n.startswith("transformers.models.") and m is not None]
    for mod in modules:
        for hook in SSM_PRIMITIVE_HOOKS:
            fn = getattr(mod, hook, None)
            if callable(fn) and hook not in originals:
                originals[hook] = fn
    if not originals:
        return patched

    ns = "llm"
    if not hasattr(torch.ops, ns) or not hasattr(getattr(torch.ops, ns), "causal_conv1d"):
        conv_ref = originals.get("causal_conv1d_fn")
        gdr_ref = originals.get("torch_chunk_gated_delta_rule") or originals.get("torch_recurrent_gated_delta_rule")

        @torch.library.custom_op("llm::causal_conv1d", mutates_args=(), schema="(Tensor x, Tensor weight, Tensor? bias, str activation) -> Tensor")
        def causal_conv1d(x, weight, bias, activation):
            """x [B, C, T], weight [C, K]: causal depthwise conv (+ activation)."""
            return conv_ref(x, weight, bias, activation=activation or None).clone()

        @causal_conv1d.register_fake
        def _(x, weight, bias, activation):
            return torch.empty_like(x)

        @torch.library.custom_op("llm::gated_delta_rule", mutates_args=(), schema="(Tensor q, Tensor k, Tensor v, Tensor g, Tensor beta, bool use_qk_l2norm) -> Tensor")
        def gated_delta_rule(q, k, v, g, beta, use_qk_l2norm):
            """q/k [B, T, Hk, Dk], v [B, T, Hv, Dv], g/beta [B, T, Hv] -> [B, T, Hv, Dv]."""
            out, _ = gdr_ref(q, k, v, g=g, beta=beta, initial_state=None, output_final_state=False, use_qk_l2norm_in_kernel=use_qk_l2norm)
            return out.contiguous().clone()

        @gated_delta_rule.register_fake
        def _(q, k, v, g, beta, use_qk_l2norm):
            return torch.empty(v.shape, dtype=q.dtype, device=v.device)

    def conv_hook(hidden_states, weight, bias=None, activation=None, **kwargs):
        return torch.ops.llm.causal_conv1d(hidden_states, weight, bias, activation or "")

    def gdr_hook(query, key, value, g, beta, chunk_size=64, initial_state=None, output_final_state=False,
                 use_qk_l2norm_in_kernel=False, **kwargs):
        if initial_state is not None or output_final_state:
            _fail("gated_delta_rule export expects a stateless forward (use_cache=False)")
        return torch.ops.llm.gated_delta_rule(query, key, value, g, beta, bool(use_qk_l2norm_in_kernel)), None

    hooks = {"causal_conv1d": conv_hook, "gated_delta_rule": gdr_hook}
    for mod in modules:
        for hook, key in SSM_PRIMITIVE_HOOKS.items():
            if callable(getattr(mod, hook, None)):
                setattr(mod, hook, hooks[key])
                patched.append(f"{mod.__name__.rsplit('.', 1)[-1]}.{hook}")
    return patched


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
        print("  note: a multimodal sub-tower rejected SDPA; loading eager and enabling SDPA on text_config...")
        model = transformers.AutoModelForCausalLM.from_pretrained(
            model_dir,
            dtype=torch.float32,
            attn_implementation="eager",
            low_cpu_mem_usage=True,
        ).eval()
        for sub in (
            getattr(model.config, "text_config", None),
            getattr(getattr(getattr(model, "model", None), "language_model", None), "config", None),
        ):
            if sub is not None and hasattr(sub, "_attn_implementation"):
                sub._attn_implementation = "sdpa"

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

    patched = _install_opaque_ssm_primitives()
    if patched:
        print(f"  opaque stateful SSM primitives: {', '.join(sorted(set(p.split('.')[-1] for p in patched)))}")

    wrapper = CausalLmWrapper(model).eval()
    probe_ids = torch.tensor([[1, 2, 3, 4]], dtype=torch.long)
    probe_pos = torch.tensor([[0, 1, 2, 3]], dtype=torch.long)

    max_pos = int(getattr(model.config, "max_position_embeddings", 8192) or 8192)
    seq_dim = torch.export.Dim("seq_len", min=1, max=max(max_pos, 16))
    dynamic_shapes = {"input_ids": {1: seq_dim}, "position_ids": {1: seq_dim}}

    print("tracing with torch.export (dynamic seq_len)...")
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

    ops, outputs, extra_consts = lower_exported_program(
        ep,
        ["input_ids", "position_ids"],
        "ir_const",
        strip_prefix="model.",
        reuse_weights=reuse_keys,
        sym_seq_name=sym_seq_name,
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
    vocab = ref_logits.shape[-1]
    check_ids = torch.tensor([[(i * 7919 + 11) % vocab for i in range(32)]], dtype=torch.long)
    with torch.no_grad():
        check_logits = wrapper(check_ids, torch.arange(32)[None])[0, -1].float()
    k = min(16, vocab)
    picked = sorted({*check_logits.topk(k).indices.tolist(), *(-check_logits).topk(k).indices.tolist()})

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
            "vocab_size": int(getattr(model.config, "vocab_size", 0) or 0),
            "checkpoint": checkpoint_fingerprint(model_dir),
            "check": {
                "tokens": check_ids[0].tolist(),
                "ids": picked,
                "logits": [float(check_logits[i]) for i in picked],
            },
        },
        "graph": {"ops": ops},
    }
    (out_dir / "graph.ir.json").write_text(json.dumps(ir, allow_nan=False))
    if extra_consts:
        save_file(extra_consts, str(out_dir / "graph.ir.constants.safetensors"))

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
