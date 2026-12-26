#!/usr/bin/env python3
"""Which Hugging Face decoders run, and do they compute what transformers does?
Run it before a release.

For every decoder family transformers knows: build a tiny model with random
weights, run it with `llm run` as a user would (the native graph where there
is one, else a graph traced with `export_aten_ir.py`), and compare logits and
the greedy continuation with transformers' own plain ("eager") formulation.

    python scripts/aten_coverage.py --llm target/release/llm --tokenizer tokenizer.json --out /tmp/coverage

ends with a table (also in results.json) of: ok, wrong, refused (by the exporter
or the engine, with the reason), untested (transformers itself cannot build or
run the tiny one). `wrong` must be empty. `--device cuda` and `metal` run in F32, so that
rounding is not taken for wrong math; `--device vulkan` computes in F16, has a
wider limit, and notes whether the whole step ran on the device, single
operations did, or weights stayed on the CPU. `--traced` skips native graphs.
On disk there is one tiny model per worker at a time.
Needs torch, transformers and safetensors.
"""
import argparse
import contextlib
import copy
import io
import json
import math
import os
import re
import shutil
import signal
import subprocess
import sys
import time
import warnings
from pathlib import Path

HERE = Path(__file__).resolve().parent
DEVICES = {
    "cpu": {"LLM_FORCE_CPU": "1"},
    "cuda": {"LLM_FORCE_CUDA": "1", "LLM_ACT_DTYPE": "f32", "LLM_MATMUL_DTYPE": "f32"},
    "metal": {"LLM_ACT_DTYPE": "f32", "LLM_MATMUL_DTYPE": "f32"},
    "vulkan": {"LLM_FORCE_VULKAN": "1"},
}
# What the engine says of how it uses a Vulkan device, the slowest first.
VULKAN_PATHS = {"stay on the CPU": "partly CPU", "per-op execution": "per op", "whole-step device execution": "whole step"}
LAYERS = 4
# Encoders and encoder-decoders that transformers also lists as decoders.
NOT_DECODERS = set("""bart bert bert-generation big_bird bigbird_pegasus blenderbot blenderbot-small camembert data2vec-text
electra ernie git marian mbart megatron-bert mvp musicgen musicgen_melody pegasus plbart prophetnet rembert roberta
roberta-prelayernorm roc_bert roformer trocr whisper xlm xlm-roberta xlm-roberta-xl xlnet xmod reformer moshi mllama
gemma4_assistant gemma4_unified_assistant""".split())
# Rows of weights are a multiple of 32 wide: others stay on the CPU with Vulkan.
SIZES = dict(
    vocab_size=49152, unpadded_vocab_size=49152, hidden_size=64, n_embd=64, d_model=64, word_embed_proj_dim=64, embedding_size=64, attention_hidden_size=64, lru_width=64,
    num_hidden_layers=LAYERS, n_layer=LAYERS, n_layers=LAYERS, num_layers=LAYERS,
    num_attention_heads=4, n_head=4, n_heads=4, num_heads=4, num_key_value_heads=2, num_kv_heads=2, head_dim=16, rotary_dim=8,
    intermediate_size=128, n_inner=128, ffn_dim=128, ffn_hidden_size=128, d_ff=128,
    moe_intermediate_size=64, shared_expert_intermediate_size=64, num_experts=4, num_local_experts=4, n_routed_experts=4, moe_num_experts=4,
    num_experts_per_tok=2, n_shared_experts=1, first_k_dense_replace=1, n_group=1, topk_group=1,
    q_lora_rank=32, kv_lora_rank=32, qk_rope_head_dim=8, qk_nope_head_dim=8, v_head_dim=24,
    index_topk=8, index_head_dim=16, index_n_heads=4,
    linear_num_key_value_heads=2, linear_num_attention_heads=4,
    mamba_n_heads=4, mamba_d_head=32, mamba_d_state=16, mamba_d_ssm=128, mamba_expand=2, state_size=16, time_step_rank=32,
    hidden_size_per_layer_input=32, vocab_size_per_layer_input=49152,
    max_position_embeddings=512, n_positions=512, n_ctx=512, max_seq_len=512, sliding_window=8, attention_chunk_size=8,
    pad_token_id=2, bos_token_id=1, eos_token_id=2,
)
# Tried in turn until a model comes out: families derive sizes differently.
VARIANTS = [
    {}, {"head_dim": None}, {"head_dim": 32}, {"head_dim": None, "num_key_value_heads": None}, {"head_dim": 8},
    {"num_heads": 8}, {"num_key_value_heads": 4, "head_dim": None},
]
# What a family's own checks or derived sizes ask for on top of SIZES.
HYBRID = ["conv", "full_attention"] * (LAYERS // 2)
FAMILY = {
    "cohere_compass_text": dict(layer_types=["sliding_attention", "full_attention"] * 2, rope_parameters={
        k: {"rope_type": "default", "rope_theta": 10000.0, "mrope_section": [4, 2, 2]} for k in ("sliding_attention", "full_attention")}),
    "dbrx": dict(attn_config=dict(kv_n_heads=2, clip_qkv=8, rope_theta=10000.0), ffn_config=dict(hidden_size=64, ffn_hidden_size=128, moe_num_experts=4, moe_top_k=2),
                 rope_parameters={"rope_type": "default", "rope_theta": 10000.0}),
    "deepseek_v2": dict(num_key_value_heads=4, head_dim=8, num_experts_per_tok=2, n_group=1, topk_group=1),
    "dots1": dict(n_routed_experts=4, n_shared_experts=1, num_experts_per_tok=2),
    "dots3_note_text": dict(num_attention_heads=4, num_key_value_heads=4),
    "gemma3n_text": dict(num_kv_shared_layers=0),
    "lfm2_moe": dict(layer_types=HYBRID),
    "longcat_flash": dict(num_key_value_heads=4, head_dim=8, moe_topk=2, zero_expert_num=2, expert_ffn_hidden_size=64),
    "qwen4_exp_text": dict(ngram_vocab_size_base=1000, split_ngram_parts=4, linear_key_head_dim=16, linear_value_head_dim=16,
                      linear_num_key_heads=4, linear_num_value_heads=4, hc_lowrank=32,
                      indexer_n_heads=4, indexer_kv_heads=1, indexer_head_dim=16, indexer_budget=8, indexer_compress_ratio=4),
    "zamba": dict(attention_hidden_size=128, attention_head_dim=32, num_key_value_heads=4),
    "zamba2": dict(attention_hidden_size=128, attention_head_dim=32, num_key_value_heads=4),
    "zaya": dict(num_experts_per_tok=1, router_hidden_size=32),
}
PROMPT = "The quick brown fox jumps over the lazy dog and runs far away today"
NEW_TOKENS = 12


class Slow(Exception):
    pass


@contextlib.contextmanager
def at_most(seconds):
    def stop(*_):
        raise Slow(f"took over {seconds} s")

    signal.signal(signal.SIGALRM, stop)
    signal.alarm(seconds)
    try:
        yield
    finally:
        signal.alarm(0)


def attribute(config, name):
    try:
        return getattr(config, name, None)
    except Exception:  # it differs between layers
        return None


def small_config(kind, variant):
    """The family's own default config with small sizes: made anew from them,
    so that everything it derives from them fits."""
    from transformers import AutoConfig

    default = AutoConfig.for_model(kind)
    text = default.get_text_config()
    layers = next((attribute(text, k) for k in ("num_hidden_layers", "n_layer", "n_layers", "num_layers") if isinstance(attribute(text, k), int)), None)
    sizes = {}
    for k, v in {**SIZES, **variant}.items():
        old = attribute(text, k)
        number = isinstance(old, (int, float)) and not isinstance(old, bool)
        if isinstance(p := getattr(type(text), k, None), property) and p.fset is None:
            continue  # derived
        optional = k in ("pad_token_id", "bos_token_id", "eos_token_id", "head_dim", "num_key_value_heads") and k in text.to_dict()
        if v is not None and (number or optional):
            sizes[k] = v
    # Lists with one entry per layer: every kind of layer once.
    for k, v in text.to_dict().items():
        if isinstance(v, list) and layers and len(v) == layers:
            kinds = list(dict.fromkeys(v)) if all(isinstance(x, (str, int, bool)) for x in v) else v
            sizes[k] = [kinds[i % len(kinds)] for i in range(LAYERS)]
    sizes.update(FAMILY.get(text.model_type, {}))
    if text is default:
        return AutoConfig.for_model(kind, **sizes)
    # Towers for other media: they are built, but not run.
    towers = {}
    for name, c in vars(default).items():
        if hasattr(c, "model_type"):
            depth = {k: 1 for k in ("depth", "num_hidden_layers", "num_layers", "encoder_layers", "num_blocks") if type(attribute(c, k)) is int and not attribute(c, "is_heterogeneous")}
            width = {k: SIZES["hidden_size"] for k in ("adapter_out_dim", "out_hidden_size", "text_hidden_size") if attribute(c, k) == attribute(text, "hidden_size")}
            towers[name] = {"model_type": c.model_type, **(sizes if c is text else {**depth, **width})}
    return AutoConfig.for_model(kind, **towers)


def small_model(kind):
    import torch
    from transformers import AutoModelForCausalLM

    why = None
    for variant in VARIANTS:
        try:
            torch.manual_seed(0)
            model = AutoModelForCausalLM.from_config(small_config(kind, variant), dtype=torch.float32, attn_implementation="eager").eval()
            if sum(p.numel() for p in model.parameters()) > 3e8:
                raise RuntimeError("too large to test")
            with torch.no_grad():
                for name, p in model.named_parameters():
                    # Layers outweigh the word table: a tied head would
                    # otherwise only repeat the last token.
                    if p.dim() >= 2 and p.shape[-1] > 1:
                        p.normal_(0, (0.3 if p.shape[0] == SIZES["vocab_size"] else 3.0) * p.shape[-1] ** -0.5)
                ids = torch.tensor([[(i * 7919 + 13) % 40000 + 20 for i in range(20)]])
                # A comparison needs a model whose own rounding does not show:
                # deep recurrent ones amplify it with large weights.
                for _ in range(6):
                    single = model(input_ids=ids, use_cache=False).logits
                    if not single.isfinite().all():
                        raise RuntimeError("its own logits are not finite")
                    try:
                        double = copy.deepcopy(model).double()(input_ids=ids, use_cache=False).logits
                    except RuntimeError:  # some mix the two types
                        break
                    if float((single - double).abs().max()) < 1e-4 * float(double.max() - double.min()):
                        break
                    for p in model.parameters():
                        if p.dim() >= 2:
                            p.mul_(0.5)
            return model
        except Slow:
            raise
        except Exception as e:
            why = why or e
    raise why


def generate(d, args, **env):
    """Runs the model of folder `d`: (token ids of the prompt, new ids, logits
    of the first pass or None, path on the device), or a str that says why it
    does not run."""
    from safetensors.torch import load_file

    dump = d / "acts.safetensors"
    dump.unlink(missing_ok=True)
    env = {**os.environ, "RAYON_NUM_THREADS": "2", "LLM_DUMP_ACTS": str(dump), "LLM_DUMP_MATCH": "logits", **DEVICES[args.device], **env}
    cmd = [args.llm, "run", str(d), "--prompt", PROMPT, "--max-new-tokens", str(NEW_TOKENS), "--temperature", "0"]
    try:
        p = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=args.seconds)
    except subprocess.TimeoutExpired:
        return "timeout"
    text = re.sub(r"\x1b\[[0-9;]*m", "", p.stdout + p.stderr)
    (args.out / "logs" / f"{d.name}.log").write_text(text[-8000:])
    prompt, new = (re.search(name + r" token IDs: (\[.*?\])", text) for name in ("Prompt", "Generated"))
    if not (prompt and new) or p.returncode != 0:
        lines = [line for line in text.splitlines() if "rror" in line or "panick" in line]
        return " ".join(lines[-1:]).replace(str(d), d.name)[-400:] or text[-200:]
    if args.device in ("cuda", "metal") and "GiB on device" not in text:
        return f"did not run on {args.device}"
    logits = load_file(dump).get("logits") if dump.exists() else None
    path = next((name for said, name in VULKAN_PATHS.items() if said in text), "unknown") if args.device == "vulkan" else args.device
    return json.loads(prompt.group(1)), json.loads(new.group(1)), logits, path


def first_of_equals():
    """Within it, `topk` takes the first of several equal values. PyTorch's
    takes any, by the size of the tensor, and scores that a ReLU cut to zero
    are equal: transformers' result would depend on how the text is fed."""
    import torch
    from torch._subclasses import FakeTensor

    class First(torch.overrides.TorchFunctionMode):
        def __torch_function__(self, func, types, args=(), kwargs=None):
            kwargs = kwargs or {}
            real = args and isinstance(args[0], torch.Tensor) and not isinstance(args[0], FakeTensor)
            if func not in (torch.topk, torch.Tensor.topk) or not real or torch.compiler.is_exporting():
                return func(*args, **kwargs)
            x, k, dim, largest = {**dict(zip("0123", (None, None, -1, True))), **dict(zip("0123", args)),
                                  **{str(i): kwargs[n] for i, n in enumerate(("input", "k", "dim", "largest")) if n in kwargs}}.values()
            values, at = torch.sort(x, dim=dim, descending=largest, stable=True)
            return torch.return_types.topk((values.narrow(dim, 0, int(k)), at.narrow(dim, 0, int(k))))

    return First()


def test(kind, args, d):
    import torch

    import export_aten_ir

    said = lambda e: f"{type(e).__name__}: {str(e).strip()[:300]}"
    try:
        with at_most(args.seconds):
            model = small_model(kind)
            model.save_pretrained(d)
    except Exception as e:
        return dict(result="untested", why=said(e))
    shutil.copy(args.tokenizer, d / "tokenizer.json")

    ran, by, facts, first_text = "", "native", {}, None
    if not args.traced:
        ran = generate(d, args, LLM_USE_ATEN_IR="0")
    # The engine says so of a family that its own graph does not cover, and
    # traces it; done here, to keep the exporter's words.
    if isinstance(ran, str):
        why, by = ran, "traced"
        if why and not any(said in why for said in ("allows only a native graph", "is not supported", "is not implemented", "Failed to parse config.json")):
            return dict(result="refused", by="native", clear="panick" not in why and why != "timeout", why=why)
        log = io.StringIO()
        try:
            with at_most(args.seconds), contextlib.redirect_stdout(log), contextlib.redirect_stderr(log), first_of_equals():
                export_aten_ir.export_text(d, d)
        except (Exception, SystemExit) as e:
            reason = [line[7:] for line in log.getvalue().splitlines() if line.startswith("error: ")]
            return dict(result="refused", by="exporter", clear=bool(reason), why=reason[-1][:300] if reason else said(e))
        apart = re.search(r"plain formulation differ by (\S+)", log.getvalue())
        graph = json.loads((d / "graph.ir.json").read_text())
        attention = [o["kwargs"] for o in graph["graph"]["ops"] if "scaled_dot_product" in o.get("target", "")]
        facts = dict(formulations_off=float(apart.group(1)) if apart else None,
                     attention=sorted({k for a in attention for k in a} & {"window", "softcap", "sinks", "slopes", "chunk"}))
        # The first pass is the check that the engine runs at load.
        first_text = graph["meta"]["check"]["tokens"][:-1]
        facts["half_drift"] = graph["meta"]["check"].get("half_drift")
        ran = generate(d, args)
        at_load = re.search(r"logits within (\S+)% of", (args.out / "logs" / f"{d.name}.log").read_text())
        facts["off_at_load"] = float(at_load.group(1)) / 100 if at_load else None
        if isinstance(ran, str):
            return dict(result="refused", by="engine", clear="panick" not in ran and ran != "timeout", why=ran)
    ids, new, got, path = ran

    # Each step from the whole text, without a cache.
    want, margins = [], []
    with torch.no_grad(), first_of_equals():
        first = model(input_ids=torch.tensor([first_text or ids]), use_cache=False).logits[0, -1].float()
        for _ in range(max(len(new), 1)):
            logits = model(input_ids=torch.tensor([ids]), use_cache=False).logits[0, -1].float()
            top = logits.topk(2)
            want.append(int(top.indices[0]))
            margins.append(float(top.values[0] - top.values[1]))
            ids.append(want[-1])
    spread = float(first.max() - first.min())
    off = float((got.reshape(-1, first.shape[0])[-1].float() - first).abs().max()) if got is not None else float("nan")
    # Weights and the KV cache are F16 with Vulkan.
    limit = 4e-3 * float(first.abs().max()) if args.device == "vulkan" else 1e-3 * spread
    same = next((i for i, (a, b) in enumerate(zip(new, want)) if a != b), len(new))
    may_flip = 0.01 * spread
    if args.device == "vulkan" and (off >= limit or same < len(new)):
        # Some models round more than others: allow twice what transformers
        # itself is off in F16, or in BF16 where F16 overflows, for the first
        # pass and for the token that differs. Last, as it changes the model.
        start = len(ids) - len(want)
        texts = [first_text or ids[:start], ids[: start + min(same, len(want) - 1)]]
        with torch.no_grad(), first_of_equals():
            last = lambda text: model(input_ids=torch.tensor([text]), use_cache=False).logits[0, -1].float()
            exact = [last(text) for text in texts]
            for dtype in (torch.float16, torch.bfloat16):
                model.to(dtype)
                moved = [float((last(text) - e).abs().max()) for text, e in zip(texts, exact)]
                if all(map(math.isfinite, moved)):
                    break
        facts["off_in_half"] = [round(m / spread, 7) for m in moved]
        limit = max(limit, 2 * moved[0])
        may_flip = max(may_flip, 2 * moved[1])
    tie = same < len(new) and margins[same] < may_flip
    ok = off < limit and len(new) > 0 and (same == len(new) or tie)
    return dict(result="ok" if ok else "wrong", by=by, device=path, tokens=f"{same}/{len(new)}", distinct=len(set(want)), logits_off=round(off / spread, 7), **facts,
                **({} if ok else {"why": f"{same} of {len(new)} tokens as in transformers, logits off by {off / spread:.2%} of their range"}))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--llm", required=True, help="the llm program")
    ap.add_argument("--tokenizer", required=True, type=Path, help="any tokenizer.json with at most 49152 tokens")
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--seconds", type=int, default=100, help="limit for each step of one family")
    ap.add_argument("--device", choices=list(DEVICES), default="cpu", help="a GPU gets one worker")
    ap.add_argument("--all-ok", action="store_true", help="fail unless every family is ok (for a list of families known to be)")
    ap.add_argument("--traced", action="store_true", help="trace also the families that have a native graph")
    ap.add_argument("--worker", type=int, help=argparse.SUPPRESS)
    ap.add_argument("kinds", nargs="*", help="model types (default: all)")
    args = ap.parse_args()
    (args.out / "logs").mkdir(parents=True, exist_ok=True)
    if args.device != "cpu":
        args.workers = 1

    if args.worker is None:
        me = [sys.executable, str(Path(__file__).resolve()), *sys.argv[1:]]
        workers = [subprocess.Popen([*me[:2], "--worker", str(i), *me[2:]]) for i in range(args.workers)]
        for w in workers:
            w.wait()
        rows = [json.loads(line) for i in range(args.workers) for line in (args.out / f"worker{i}.jsonl").read_text().splitlines()]
        (args.out / "results.json").write_text(json.dumps(sorted(rows, key=lambda r: r["kind"]), indent=1))
        for result in ("ok", "wrong", "refused", "untested"):
            of = sorted((r for r in rows if r["result"] == result), key=lambda r: r["kind"])
            native = sum(r.get("by") == "native" for r in of)
            print(f"\n{result}: {len(of)}" + (f" ({native} native, {len(of) - native} traced)" if result == "ok" else ""))
            if result == "ok" and args.device == "vulkan":
                print("  not wholly on the device: " + (", ".join(f"{r['kind']} ({r['device']})" for r in of if r["device"] != "whole step") or "none"))
            print("  " + " ".join(r["kind"] for r in of) if result == "ok" else "\n".join(f"  {r['kind']}: {r['why'][:160]}" for r in of))
        print(f"\nat most {sum(max([r['mb'] for r in rows if r['worker'] == i] or [0]) for i in range(args.workers))} MB on disk at a time")
        bad = [r for r in rows if r["result"] == "wrong" or (args.all_ok and r["result"] != "ok")]
        return 1 if bad or any(w.returncode for w in workers) else 0

    warnings.filterwarnings("ignore")
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(HERE))
    import torch
    import transformers
    from transformers.models.auto.modeling_auto import MODEL_FOR_CAUSAL_LM_MAPPING_NAMES

    torch.set_num_threads(2)
    transformers.logging.set_verbosity_error()
    kinds = args.kinds or [k for k in MODEL_FOR_CAUSAL_LM_MAPPING_NAMES if k not in NOT_DECODERS]
    with open(args.out / f"worker{args.worker}.jsonl", "w") as rows:
        for kind in kinds[args.worker :: args.workers]:
            start = time.time()
            d = args.out / f"worker{args.worker}" / kind
            shutil.rmtree(d.parent, ignore_errors=True)
            d.mkdir(parents=True)
            try:
                row = {"kind": kind, **test(kind, args, d), "seconds": round(time.time() - start, 1)}
                row.update(worker=args.worker, mb=round(sum(f.stat().st_size for f in d.rglob("*") if f.is_file()) / 1e6))
            finally:
                shutil.rmtree(d.parent, ignore_errors=True)
            rows.write(json.dumps(row) + "\n")
            rows.flush()
            print(json.dumps(row)[:360], flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
