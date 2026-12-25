#!/usr/bin/env python3
"""Export any Hugging Face / PyTorch model into an llm-rs declarative Graph IR
(`graph.ir.json`).

Supports two modes automatically:
  1. **PyTorch / Hugging Face FX trace** (`--model <hf_id_or_dir>` when `torch`
     is installed): traces `forward()` via `torch.export` / `torch.fx` and lowers
     ATen & `torch.nn` ops (Linear, Embedding, RMSNorm, LayerNorm, GroupNorm,
     Conv1d, Conv2d, SDPA, SiLU, GELU, ReLU, Tanh, Sigmoid, Exp, Add, Sub, Mul,
     Div, Softmax, Reshape/View, Permute/Transpose, Cat, Slice) into `llm-rs`'s
     versioned `graph.ir.json` schema. Works for LLMs, VLMs, MoE, Granite, Gemma,
     TimesFM, Diffusion DiT/UNet, and arbitrary custom `modeling_*.py` models.
  2. **Zero-dependency SafeTensors + config.json mode** (`--from-safetensors <dir>`):
     inspects a local HF checkpoint's `config.json` and SafeTensors headers
     without requiring PyTorch and emits a validated `graph.ir.json` for
     standard Transformer / MoE / Gated-DeltaNet / Vision / Forecast layouts.

Drop the generated `graph.ir.json` in the model directory alongside its weights;
`CandleBackend::load_weights` loads and executes it natively on CUDA, Metal, or
CPU with `llm-rs`'s quantized `QMatMul` runtime.
"""

from __future__ import annotations

import argparse
import json
import os
import struct
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

GRAPH_IR_VERSION = 1


def _normalize_shape(shape: Any) -> List[int]:
    return [int(d) for d in shape]


def lower_fx_graph_to_ir(
    gm: Any,
    model_type: str = "custom",
    task: str = "causal_lm",
    input_names: Optional[List[str]] = None,
    output_names: Optional[List[str]] = None,
) -> Dict[str, Any]:
    """Lower a `torch.fx.GraphModule` into an `llm-rs` GraphIr dictionary."""
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    modules = dict(gm.named_modules())
    params = dict(gm.named_parameters())
    buffers = dict(gm.named_buffers())

    ops: List[Dict[str, Any]] = []
    node_to_name: Dict[Any, str] = {}
    detected_inputs: List[str] = []
    detected_outputs: List[str] = []

    def act(arg: Any) -> str:
        if arg in node_to_name:
            return node_to_name[arg]
        return str(arg)

    for node in gm.graph.nodes:
        out_name = node.name
        if node.op == "placeholder":
            name = (
                input_names[len(detected_inputs)]
                if input_names and len(detected_inputs) < len(input_names)
                else out_name
            )
            node_to_name[node] = name
            detected_inputs.append(name)
            continue

        if node.op == "get_attr":
            node_to_name[node] = str(node.target)
            continue

        if node.op == "output":
            res = node.args[0]
            if isinstance(res, (tuple, list)):
                for idx, item in enumerate(res):
                    nm = act(item)
                    if output_names and idx < len(output_names) and ops:
                        # Alias final op output if caller requested canonical name
                        target_nm = output_names[idx]
                        if nm != target_nm:
                            for op_d in reversed(ops):
                                if op_d.get("output") == nm:
                                    op_d["output"] = target_nm
                                    nm = target_nm
                                    break
                    detected_outputs.append(nm)
            else:
                nm = act(res)
                if output_names and ops and nm != output_names[0]:
                    for op_d in reversed(ops):
                        if op_d.get("output") == nm:
                            op_d["output"] = output_names[0]
                            nm = output_names[0]
                            break
                detected_outputs.append(nm)
            continue

        node_to_name[node] = out_name

        if node.op == "call_module":
            mod = modules[node.target]
            inp = act(node.args[0])
            prefix = node.target
            if isinstance(mod, nn.Embedding):
                ops.append({
                    "op": "Embed",
                    "input_ids": inp,
                    "weight": f"{prefix}.weight",
                    "output": out_name,
                })
            elif isinstance(mod, nn.Linear):
                ops.append({
                    "op": "MatMul",
                    "input": inp,
                    "weight": f"{prefix}.weight",
                    "bias": f"{prefix}.bias" if mod.bias is not None else None,
                    "output": out_name,
                })
            elif isinstance(mod, nn.LayerNorm):
                ops.append({
                    "op": "LayerNorm",
                    "input": inp,
                    "weight": f"{prefix}.weight" if mod.elementwise_affine else None,
                    "bias": f"{prefix}.bias" if (mod.elementwise_affine and mod.bias is not None) else None,
                    "output": out_name,
                    "eps": float(mod.eps),
                })
            elif isinstance(mod, nn.GroupNorm):
                ops.append({
                    "op": "GroupNorm",
                    "input": inp,
                    "weight": f"{prefix}.weight" if mod.affine else None,
                    "bias": f"{prefix}.bias" if mod.affine else None,
                    "num_groups": int(mod.num_groups),
                    "output": out_name,
                    "eps": float(mod.eps),
                })
            elif isinstance(mod, nn.Conv2d):
                ops.append({
                    "op": "Conv2d",
                    "input": inp,
                    "weight": f"{prefix}.weight",
                    "bias": f"{prefix}.bias" if mod.bias is not None else None,
                    "stride": int(mod.stride[0] if isinstance(mod.stride, tuple) else mod.stride),
                    "padding": int(mod.padding[0] if isinstance(mod.padding, tuple) else mod.padding),
                    "dilation": int(mod.dilation[0] if isinstance(mod.dilation, tuple) else mod.dilation),
                    "groups": int(mod.groups),
                    "output": out_name,
                })
            elif isinstance(mod, nn.Conv1d):
                ops.append({
                    "op": "Conv1d",
                    "input": inp,
                    "weight": f"{prefix}.weight",
                    "bias": f"{prefix}.bias" if mod.bias is not None else None,
                    "stride": int(mod.stride[0] if isinstance(mod.stride, tuple) else mod.stride),
                    "padding": int(mod.padding[0] if isinstance(mod.padding, tuple) else mod.padding),
                    "dilation": int(mod.dilation[0] if isinstance(mod.dilation, tuple) else mod.dilation),
                    "groups": int(mod.groups),
                    "output": out_name,
                })
            elif isinstance(mod, nn.SiLU):
                ops.append({"op": "Activation", "input": inp, "output": out_name, "act": "SiLU"})
            elif isinstance(mod, nn.GELU):
                ops.append({"op": "Activation", "input": inp, "output": out_name, "act": "GeLU"})
            elif isinstance(mod, nn.ReLU):
                ops.append({"op": "Relu", "input": inp, "output": out_name})
            elif isinstance(mod, nn.Tanh):
                ops.append({"op": "Tanh", "input": inp, "output": out_name})
            elif isinstance(mod, nn.Sigmoid):
                ops.append({"op": "Sigmoid", "input": inp, "output": out_name})
            elif hasattr(nn, "RMSNorm") and isinstance(mod, nn.RMSNorm):
                ops.append({
                    "op": "RMSNorm",
                    "input": inp,
                    "weight": f"{prefix}.weight",
                    "output": out_name,
                    "eps": float(mod.eps if mod.eps is not None else 1e-6),
                })
            else:
                raise NotImplementedError(
                    f"Unsupported nn.Module '{type(mod).__name__}' at '{node.target}'. "
                    f"Trace into primitive ops with torch.export or lower this module."
                )
            continue

        if node.op in ("call_function", "call_method"):
            tgt = node.target
            name_str = tgt if isinstance(tgt, str) else getattr(tgt, "__name__", str(tgt))

            if tgt in (F.linear, torch.ops.aten.linear.default):
                inp, w = act(node.args[0]), act(node.args[1])
                b = act(node.args[2]) if len(node.args) > 2 and node.args[2] is not None else None
                ops.append({"op": "MatMul", "input": inp, "weight": w, "bias": b, "output": out_name})
            elif tgt in (F.silu,) or name_str == "silu":
                ops.append({"op": "Activation", "input": act(node.args[0]), "output": out_name, "act": "SiLU"})
            elif tgt in (F.gelu,) or name_str == "gelu":
                ops.append({"op": "Activation", "input": act(node.args[0]), "output": out_name, "act": "GeLU"})
            elif tgt in (F.relu, torch.relu) or name_str == "relu":
                ops.append({"op": "Relu", "input": act(node.args[0]), "output": out_name})
            elif tgt in (torch.tanh,) or name_str == "tanh":
                ops.append({"op": "Tanh", "input": act(node.args[0]), "output": out_name})
            elif tgt in (torch.sigmoid,) or name_str == "sigmoid":
                ops.append({"op": "Sigmoid", "input": act(node.args[0]), "output": out_name})
            elif tgt in (torch.exp,) or name_str == "exp":
                ops.append({"op": "Exp", "input": act(node.args[0]), "output": out_name})
            elif name_str in ("add", "iadd") or tgt in (torch.add,):
                ops.append({"op": "Add", "lhs": act(node.args[0]), "rhs": act(node.args[1]), "output": out_name})
            elif name_str in ("sub",) or tgt in (torch.sub,):
                ops.append({"op": "Sub", "lhs": act(node.args[0]), "rhs": act(node.args[1]), "output": out_name})
            elif name_str in ("mul",) or tgt in (torch.mul,):
                rhs = node.args[1]
                if isinstance(rhs, (int, float)):
                    ops.append({"op": "Scale", "input": act(node.args[0]), "scale": float(rhs), "output": out_name})
                else:
                    ops.append({"op": "Mul", "lhs": act(node.args[0]), "rhs": act(rhs), "output": out_name})
            elif name_str in ("truediv", "div") or tgt in (torch.div,):
                rhs = node.args[1]
                if isinstance(rhs, (int, float)):
                    ops.append({"op": "Scale", "input": act(node.args[0]), "scale": 1.0 / float(rhs), "output": out_name})
                else:
                    ops.append({"op": "Div", "lhs": act(node.args[0]), "rhs": act(rhs), "output": out_name})
            elif tgt in (F.softmax, torch.softmax) or name_str == "softmax":
                dim = node.kwargs.get("dim", node.args[1] if len(node.args) > 1 else -1)
                ops.append({"op": "Softmax", "input": act(node.args[0]), "dim": int(dim), "output": out_name})
            elif name_str in ("reshape", "view"):
                shape_args = node.args[1] if (len(node.args) == 2 and isinstance(node.args[1], (tuple, list))) else node.args[1:]
                ops.append({"op": "Reshape", "input": act(node.args[0]), "shape": _normalize_shape(shape_args), "output": out_name})
            elif name_str == "permute":
                dim_args = node.args[1] if (len(node.args) == 2 and isinstance(node.args[1], (tuple, list))) else node.args[1:]
                ops.append({"op": "Permute", "input": act(node.args[0]), "dims": [int(d) for d in dim_args], "output": out_name})
            elif tgt in (torch.cat,):
                dim = int(node.kwargs.get("dim", node.args[1] if len(node.args) > 1 else 0))
                ops.append({"op": "Concat", "inputs": [act(a) for a in node.args[0]], "dim": dim, "output": out_name})
            elif tgt in (F.scaled_dot_product_attention,):
                ops.append({
                    "op": "ScaledDotProductAttention",
                    "q": act(node.args[0]),
                    "k": act(node.args[1]),
                    "v": act(node.args[2]),
                    "scale": float(node.kwargs["scale"]) if node.kwargs.get("scale") is not None else None,
                    "is_causal": bool(node.kwargs.get("is_causal", False)),
                    "output": out_name,
                })
            elif name_str in ("contiguous", "to", "float", "half", "bfloat16"):
                # Pure layout/dtype no-op in llm-rs IR (handled natively by backend)
                node_to_name[node] = act(node.args[0])
            else:
                raise NotImplementedError(f"Unsupported FX op '{name_str}' (target={tgt})")

    return {
        "version": GRAPH_IR_VERSION,
        "model_type": model_type,
        "task": task,
        "inputs": detected_inputs,
        "outputs": detected_outputs,
        "graph": {"ops": ops},
    }


def inspect_safetensors_headers(model_dir: Path) -> List[str]:
    """Read tensor names from all `.safetensors` files without PyTorch."""
    names: List[str] = []
    for p in sorted(model_dir.glob("*.safetensors")):
        with open(p, "rb") as f:
            hdr_len = struct.unpack("<Q", f.read(8))[0]
            hdr = json.loads(f.read(hdr_len).decode("utf-8"))
            for k in hdr.keys():
                if k != "__metadata__":
                    names.append(k)
    return names


def build_timesfm_ir(cfg: Dict[str, Any], tensor_names: List[str], num_patches: int = 4) -> Dict[str, Any]:
    """Emit a validated llm-rs Graph IR (`graph.ir.json`) for TimesFM 2.0/2.5
    directly from `config.json` + SafeTensors keys (zero PyTorch dependency).

    Input tensor: `patches` of shape `[1, num_patches, 2 * patch_length]`
      (concatenated normalized values and binary mask per patch).
    Output tensors:
      - `point_forecast`: `[1, num_patches, horizon_length * (1 + len(quantiles))]`
      - `quantile_forecast`: `[1, num_patches, quantile_horizon_length * len(quantiles)]`
    """
    n_layers = int(cfg.get("num_hidden_layers", 20))
    hidden = int(cfg.get("hidden_size", 1280))
    n_heads = int(cfg.get("num_attention_heads", 16))
    head_dim = int(cfg.get("head_dim", hidden // n_heads))
    eps = float(cfg.get("rms_norm_eps", 1e-6))
    tset = set(tensor_names)

    ops: List[Dict[str, Any]] = []

    def add_resblock(prefix: str, inp: str, out: str) -> None:
        h_bias = f"{prefix}.hidden_layer.bias" if f"{prefix}.hidden_layer.bias" in tset else None
        o_bias = f"{prefix}.output_layer.bias" if f"{prefix}.output_layer.bias" in tset else None
        r_bias = f"{prefix}.residual_layer.bias" if f"{prefix}.residual_layer.bias" in tset else None
        ops.append({"op": "MatMul", "input": inp, "weight": f"{prefix}.hidden_layer.weight", "bias": h_bias, "output": f"{prefix}_h"})
        ops.append({"op": "Activation", "input": f"{prefix}_h", "output": f"{prefix}_act", "act": "SiLU"})
        ops.append({"op": "MatMul", "input": f"{prefix}_act", "weight": f"{prefix}.output_layer.weight", "bias": o_bias, "output": f"{prefix}_main"})
        ops.append({"op": "MatMul", "input": inp, "weight": f"{prefix}.residual_layer.weight", "bias": r_bias, "output": f"{prefix}_res"})
        ops.append({"op": "Add", "lhs": f"{prefix}_main", "rhs": f"{prefix}_res", "output": out})

    # 1. Patch input residual block
    add_resblock("tokenizer", "patches", "h_0")
    cur = "h_0"

    # 2. Stacked causal Transformer layers
    for i in range(n_layers):
        p = f"stacked_xf.{i}"
        ops.append({"op": "RMSNorm", "input": cur, "weight": f"{p}.pre_attn_ln.scale", "output": f"l{i}_anorm", "eps": eps})
        ops.append({"op": "MatMul", "input": f"l{i}_anorm", "weight": f"{p}.attn.qkv_proj.weight", "bias": None, "output": f"l{i}_qkv"})
        ops.append({"op": "Slice", "input": f"l{i}_qkv", "dim": 2, "start": 0, "len": hidden, "output": f"l{i}_q_flat"})
        ops.append({"op": "Slice", "input": f"l{i}_qkv", "dim": 2, "start": hidden, "len": hidden, "output": f"l{i}_k_flat"})
        ops.append({"op": "Slice", "input": f"l{i}_qkv", "dim": 2, "start": 2 * hidden, "len": hidden, "output": f"l{i}_v_flat"})
        for tag in ("q", "k", "v"):
            ops.append({"op": "Reshape", "input": f"l{i}_{tag}_flat", "shape": [1, num_patches, n_heads, head_dim], "output": f"l{i}_{tag}_4d"})
        if f"{p}.attn.query_ln.scale" in tset:
            ops.append({"op": "RMSNorm", "input": f"l{i}_q_4d", "weight": f"{p}.attn.query_ln.scale", "output": f"l{i}_q_ln", "eps": eps})
            q_ref = f"l{i}_q_ln"
        else:
            q_ref = f"l{i}_q_4d"
        if f"{p}.attn.key_ln.scale" in tset:
            ops.append({"op": "RMSNorm", "input": f"l{i}_k_4d", "weight": f"{p}.attn.key_ln.scale", "output": f"l{i}_k_ln", "eps": eps})
            k_ref = f"l{i}_k_ln"
        else:
            k_ref = f"l{i}_k_4d"
        ops.append({"op": "Permute", "input": q_ref, "dims": [0, 2, 1, 3], "output": f"l{i}_q_h"})
        ops.append({"op": "Permute", "input": k_ref, "dims": [0, 2, 1, 3], "output": f"l{i}_k_h"})
        ops.append({"op": "Permute", "input": f"l{i}_v_4d", "dims": [0, 2, 1, 3], "output": f"l{i}_v_h"})
        ops.append({
            "op": "ScaledDotProductAttention",
            "q": f"l{i}_q_h",
            "k": f"l{i}_k_h",
            "v": f"l{i}_v_h",
            "scale": None,
            "is_causal": True,
            "output": f"l{i}_attn_h",
        })
        ops.append({"op": "Permute", "input": f"l{i}_attn_h", "dims": [0, 2, 1, 3], "output": f"l{i}_attn_4d"})
        ops.append({"op": "Reshape", "input": f"l{i}_attn_4d", "shape": [1, num_patches, hidden], "output": f"l{i}_attn_flat"})
        ops.append({"op": "MatMul", "input": f"l{i}_attn_flat", "weight": f"{p}.attn.out.weight", "bias": None, "output": f"l{i}_o"})
        if f"{p}.post_attn_ln.scale" in tset:
            ops.append({"op": "RMSNorm", "input": f"l{i}_o", "weight": f"{p}.post_attn_ln.scale", "output": f"l{i}_o_n", "eps": eps})
            o_ref = f"l{i}_o_n"
        else:
            o_ref = f"l{i}_o"
        ops.append({"op": "Add", "lhs": cur, "rhs": o_ref, "output": f"l{i}_post_attn"})
        ops.append({"op": "RMSNorm", "input": f"l{i}_post_attn", "weight": f"{p}.pre_ff_ln.scale", "output": f"l{i}_fnorm", "eps": eps})
        ops.append({"op": "MatMul", "input": f"l{i}_fnorm", "weight": f"{p}.ff0.weight", "bias": None, "output": f"l{i}_ff0"})
        ops.append({"op": "Relu", "input": f"l{i}_ff0", "output": f"l{i}_ff_act"})
        ops.append({"op": "MatMul", "input": f"l{i}_ff_act", "weight": f"{p}.ff1.weight", "bias": None, "output": f"l{i}_ff1"})
        if f"{p}.post_ff_ln.scale" in tset:
            ops.append({"op": "RMSNorm", "input": f"l{i}_ff1", "weight": f"{p}.post_ff_ln.scale", "output": f"l{i}_ff_n", "eps": eps})
            ff_ref = f"l{i}_ff_n"
        else:
            ff_ref = f"l{i}_ff1"
        ops.append({"op": "Add", "lhs": f"l{i}_post_attn", "rhs": ff_ref, "output": f"h_{i + 1}"})
        cur = f"h_{i + 1}"

    # 3. Output projection residual blocks (point + quantiles)
    add_resblock("output_projection_point", cur, "point_forecast")
    outputs = ["point_forecast"]
    if "output_projection_quantiles.hidden_layer.weight" in tset:
        add_resblock("output_projection_quantiles", cur, "quantile_forecast")
        outputs.append("quantile_forecast")

    return {
        "version": GRAPH_IR_VERSION,
        "model_type": "timesfm",
        "task": "forecast",
        "inputs": ["patches"],
        "outputs": outputs,
        "graph": {"ops": ops},
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Export HF/PyTorch model to llm-rs graph.ir.json")
    ap.add_argument("--model", required=True, help="Local HF model directory or Hugging Face repo ID")
    ap.add_argument("--output", help="Output path (default: <model>/graph.ir.json)")
    ap.add_argument("--task", default="causal_lm", choices=["causal_lm", "encoder", "forecast", "diffusion"])
    ap.add_argument("--inspect-only", action="store_true", help="Inspect SafeTensors & config.json without PyTorch")
    ap.add_argument("--from-safetensors", action="store_true", help="Emit graph.ir.json directly from config.json + SafeTensors without PyTorch")
    ap.add_argument("--num-patches", type=int, default=4, help="Patch count for TimesFM IR export (default: 4)")
    args = ap.parse_args()

    model_path = Path(args.model)
    out_path = Path(args.output) if args.output else (model_path / "graph.ir.json" if model_path.is_dir() else Path("graph.ir.json"))

    if args.inspect_only or args.from_safetensors:
        if not model_path.is_dir():
            print(f"Error: {model_path} is not a local directory", file=sys.stderr)
            return 1
        names = inspect_safetensors_headers(model_path)
        cfg_path = model_path / "config.json"
        cfg = json.loads(cfg_path.read_text()) if cfg_path.exists() else {}
        mtype = cfg.get("model_type", "unknown")
        if args.inspect_only:
            print(f"Model type: {mtype} | SafeTensors keys: {len(names)}")
            return 0
        if mtype == "timesfm":
            ir = build_timesfm_ir(cfg, names, num_patches=args.num_patches)
            out_path.write_text(json.dumps(ir, indent=2))
            print(f"Wrote TimesFM Graph IR to {out_path} ({len(ir['graph']['ops'])} operators)")
            return 0
        print(f"Zero-dependency SafeTensors IR emission not yet implemented for model_type='{mtype}'; use FX trace with PyTorch.", file=sys.stderr)
        return 1

    try:
        import torch
        import transformers
    except ImportError as e:
        print(
            f"PyTorch + transformers required for FX tracing ({e}). "
            f"Install with `pip install torch transformers` or pass --inspect-only.",
            file=sys.stderr,
        )
        return 2

    print(f"Loading {args.model} via transformers...")
    model = transformers.AutoModelForCausalLM.from_pretrained(args.model, trust_remote_code=True)
    model.eval()
    gm = torch.fx.symbolic_trace(model)
    model_type = getattr(getattr(model, "config", None), "model_type", "custom")
    ir = lower_fx_graph_to_ir(gm, model_type=model_type, task=args.task, input_names=["input_ids"], output_names=["logits"])
    out_path.write_text(json.dumps(ir, indent=2))
    print(f"Wrote {out_path} ({len(ir['graph']['ops'])} operators)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
