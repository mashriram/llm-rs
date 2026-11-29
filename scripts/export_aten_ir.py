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

def lower_exported_program(ep, input_names, prefix):
    """Lower a decomposed `torch.export.ExportedProgram` to IR ops.

    Returns (ops, outputs, weights) where `weights` maps IR weight names to
    tensors that must be saved alongside the graph.
    """
    import torch

    sig = ep.graph_signature
    state = dict(ep.state_dict)
    consts = dict(getattr(ep, "constants", {}) or {})
    param_map = dict(sig.inputs_to_parameters)
    param_map.update(sig.inputs_to_buffers)
    const_map = dict(getattr(sig, "inputs_to_lifted_tensor_constants", {}) or {})

    refs = {}        # fx node name -> ("act"|"weight", ir name)
    weights = {}
    ops = []
    user_inputs = list(sig.user_inputs)
    if len(user_inputs) != len(input_names):
        _fail(f"graph has user inputs {user_inputs}, expected {len(input_names)}")
    for fx_name, ir_name in zip(user_inputs, input_names):
        refs[fx_name] = ("act", ir_name)

    def weight_ref(src_name, tensor):
        name = f"{prefix}.{src_name}"
        weights[name] = tensor.detach().contiguous().clone()
        return ("weight", name)

    def conv(a):
        if isinstance(a, torch.fx.Node):
            kind, name = refs[a.name]
            if kind == "const":
                return conv(name)
            return {"kind": "Weight" if kind == "weight" else "Act", "v": name}
        if isinstance(a, (list, tuple)):
            if all(isinstance(x, torch.fx.Node) for x in a) and a:
                return {"kind": "Acts", "v": [conv(x) for x in a]}
            if all(isinstance(x, bool) for x in a) and a:
                return {"kind": "Bools", "v": list(a)}
            if all(isinstance(x, int) and not isinstance(x, bool) for x in a):
                return {"kind": "Ints", "v": [int(x) for x in a]}
            if all(isinstance(x, (int, float)) and not isinstance(x, bool) for x in a):
                return {"kind": "Floats", "v": [float(x) for x in a]}
            if all(x is None or isinstance(x, torch.fx.Node) for x in a):
                return {"kind": "OptActs", "v": [None if x is None else conv(x) for x in a]}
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
            # Scalar Python/SymInt ops (e.g. operator.ge/add/mul on shape ints)
            # that evaluate to a concrete Python scalar during export.
            val = node.meta.get("val")
            if not target.startswith("aten."):
                if isinstance(val, (bool, int, float)):
                    refs[node.name] = ("const", val)
                    continue
                if hasattr(val, "node") and hasattr(val.node, "hint"):
                    refs[node.name] = ("const", val.node.hint)
                    continue
                if not node.users:
                    continue
                _fail(f"non-ATen op after decomposition: {target} (val={val!r})")
            args = [conv(a) for a in node.args]
            kwargs = {k: conv(v) for k, v in node.kwargs.items()}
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


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    v = sub.add_parser("vision", help="export the image-feature path of a vision-language model")
    v.add_argument("--model", required=True, type=Path, help="local HF model directory")
    v.add_argument("--out", type=Path, help="output directory (default: the model directory)")
    args = ap.parse_args()
    if args.cmd == "vision":
        export_vision(args.model, args.out or args.model)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
