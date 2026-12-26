#!/usr/bin/env python3
"""Which Hugging Face decoders run through a traced graph, and do they compute
what transformers does? Run it before a release.

For every decoder family transformers knows: build a tiny model with random
weights, trace it (`export_aten_ir.py`), run it with `llm run` on the CPU, and
compare logits and the greedy continuation with
transformers' own plain ("eager") formulation.

    python scripts/aten_coverage.py --llm target/release/llm --tokenizer tokenizer.json --out /tmp/coverage

ends with a table of: ok, wrong, refused (by the exporter or the engine, with
the reason), untested (transformers itself cannot build or run the tiny one).
`wrong` must be empty. Needs torch, transformers and safetensors.
"""
import argparse
import contextlib
import copy
import io
import json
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
LAYERS = 4
# Encoders and encoder-decoders that transformers also lists as decoders.
NOT_DECODERS = set("""bart bert bert-generation big_bird bigbird_pegasus blenderbot blenderbot-small camembert data2vec-text
electra ernie git marian mbart megatron-bert mvp musicgen musicgen_melody pegasus plbart prophetnet rembert roberta
roberta-prelayernorm roc_bert roformer trocr whisper xlm xlm-roberta xlm-roberta-xl xlnet xmod reformer moshi mllama
gemma4_assistant gemma4_unified_assistant""".split())
SIZES = dict(
    vocab_size=49152, hidden_size=64, n_embd=64, d_model=64, word_embed_proj_dim=64, embedding_size=64, attention_hidden_size=64, lru_width=64,
    num_hidden_layers=LAYERS, n_layer=LAYERS, n_layers=LAYERS, num_layers=LAYERS,
    num_attention_heads=4, n_head=4, n_heads=4, num_heads=4, num_key_value_heads=2, num_kv_heads=2, head_dim=16, rotary_dim=8,
    intermediate_size=128, n_inner=128, ffn_dim=128, ffn_hidden_size=128, d_ff=128,
    moe_intermediate_size=64, shared_expert_intermediate_size=64, num_experts=4, num_local_experts=4, n_routed_experts=4, moe_num_experts=4,
    num_experts_per_tok=2, n_shared_experts=1, first_k_dense_replace=1, n_group=1, topk_group=1,
    q_lora_rank=16, kv_lora_rank=16, qk_rope_head_dim=8, qk_nope_head_dim=8, v_head_dim=16,
    linear_num_key_value_heads=2, linear_num_attention_heads=4,
    mamba_n_heads=4, mamba_d_head=32, mamba_d_state=16, mamba_d_ssm=128, mamba_expand=2, state_size=16, time_step_rank=8,
    hidden_size_per_layer_input=16, vocab_size_per_layer_input=49152,
    max_position_embeddings=512, n_positions=512, n_ctx=512, max_seq_len=512, sliding_window=8,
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
    "gemma3n_text": dict(num_kv_shared_layers=0),
    "lfm2_moe": dict(layer_types=HYBRID),
    "longcat_flash": dict(num_key_value_heads=4, head_dim=8, moe_topk=2, zero_expert_num=2, expert_ffn_hidden_size=64),
    "qwen4_exp_text": dict(ngram_vocab_size_base=1000, split_ngram_parts=4, linear_key_head_dim=16, linear_value_head_dim=16,
                      linear_num_key_heads=4, linear_num_value_heads=4, hc_lowrank=16,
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
    name = next(k for k, v in vars(default).items() if v is text)
    return AutoConfig.for_model(kind, **{name: {"model_type": text.model_type, **sizes}})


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


def test(kind, args):
    import torch
    from safetensors.torch import load_file

    import export_aten_ir

    d = args.out / kind
    shutil.rmtree(d, ignore_errors=True)
    d.mkdir(parents=True)
    said = lambda e: f"{type(e).__name__}: {str(e).strip()[:300]}"
    try:
        with at_most(args.seconds):
            model = small_model(kind)
            model.save_pretrained(d)
    except Exception as e:
        return dict(result="untested", why=said(e))
    shutil.copy(args.tokenizer, d / "tokenizer.json")

    log = io.StringIO()
    try:
        with at_most(args.seconds), contextlib.redirect_stdout(log), contextlib.redirect_stderr(log):
            export_aten_ir.export_text(d, d)
    except (Exception, SystemExit) as e:
        reason = [line[7:] for line in log.getvalue().splitlines() if line.startswith("error: ")]
        return dict(result="refused", by="exporter", clear=bool(reason), why=reason[-1][:300] if reason else said(e))

    apart = re.search(r"plain formulation differ by (\S+)", log.getvalue())
    graph = json.loads((d / "graph.ir.json").read_text())
    attention = [o["kwargs"] for o in graph["graph"]["ops"] if "scaled_dot_product" in o.get("target", "")]
    facts = dict(formulations_off=float(apart.group(1)) if apart else None,
                 attention=sorted({k for a in attention for k in a} & {"window", "softcap", "sinks", "slopes"}))

    env = dict(os.environ, LLM_FORCE_CPU="1", LLM_USE_ATEN_IR="1", RAYON_NUM_THREADS="2", LLM_DUMP_ACTS=str(d / "acts.safetensors"), LLM_DUMP_MATCH="logits")
    cmd = [args.llm, "run", str(d), "--prompt", PROMPT, "--max-new-tokens", str(NEW_TOKENS), "--temperature", "0"]
    try:
        p = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=args.seconds)
    except subprocess.TimeoutExpired:
        return dict(result="refused", by="engine", clear=False, why="timeout")
    text = re.sub(r"\x1b\[[0-9;]*m", "", p.stdout + p.stderr)
    (d / "run.log").write_text(text)
    prompt, new = (re.search(name + r" token IDs: (\[.*?\])", text) for name in ("Prompt", "Generated"))
    if not (prompt and new) or p.returncode != 0:
        lines = [line for line in text.splitlines() if "rror" in line or "panick" in line]
        return dict(result="refused", by="engine", clear="panick" not in text, why=" ".join(lines[-1:])[-400:] or text[-200:])
    ids, new = json.loads(prompt.group(1)), json.loads(new.group(1))

    # Each step from the whole text, without a cache. The dump is of the first
    # pass: the check that the engine runs at load, all but its last token.
    want, margins = [], []
    check = graph["meta"]["check"]["tokens"]
    with torch.no_grad():
        first = model(input_ids=torch.tensor([check[:-1]]), use_cache=False).logits[0, -1].float()
        for _ in range(max(len(new), 1)):
            logits = model(input_ids=torch.tensor([ids]), use_cache=False).logits[0, -1].float()
            top = logits.topk(2)
            want.append(int(top.indices[0]))
            margins.append(float(top.values[0] - top.values[1]))
            ids.append(want[-1])
    spread = float(first.max() - first.min())
    got = load_file(d / "acts.safetensors").get("logits") if (d / "acts.safetensors").exists() else None
    off = float((got.reshape(-1, first.shape[0])[-1] - first).abs().max()) / spread if got is not None else float("nan")
    same = next((i for i, (a, b) in enumerate(zip(new, want)) if a != b), len(new))
    tie = same < len(new) and margins[same] < 0.01 * spread
    ok = off < 0.02 and len(new) > 0 and (same == len(new) or tie)
    return dict(result="ok" if ok else "wrong", tokens=f"{same}/{len(new)}", distinct=len(set(want)), logits_off=round(off, 7), **facts,
                **({} if ok else {"why": f"{same} of {len(new)} tokens as in transformers, logits off by {off:.1%} of their range"}))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--llm", required=True, help="the llm program")
    ap.add_argument("--tokenizer", required=True, type=Path, help="any tokenizer.json with at most 49152 tokens")
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--seconds", type=int, default=100, help="limit for each step of one family")
    ap.add_argument("--worker", type=int, help=argparse.SUPPRESS)
    ap.add_argument("kinds", nargs="*", help="model types (default: all)")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    if args.worker is None:
        me = [sys.executable, str(Path(__file__).resolve()), *sys.argv[1:]]
        workers = [subprocess.Popen([*me[:2], "--worker", str(i), *me[2:]]) for i in range(args.workers)]
        for w in workers:
            w.wait()
        rows = [json.loads(line) for i in range(args.workers) for line in (args.out / f"worker{i}.jsonl").read_text().splitlines()]
        (args.out / "results.json").write_text(json.dumps(sorted(rows, key=lambda r: r["kind"]), indent=1))
        for result in ("ok", "wrong", "refused", "untested"):
            of = sorted((r for r in rows if r["result"] == result), key=lambda r: r["kind"])
            print(f"\n{result}: {len(of)}")
            print("  " + " ".join(r["kind"] for r in of) if result == "ok" else "\n".join(f"  {r['kind']}: {r['why'][:160]}" for r in of))
        return 1 if any(r["result"] == "wrong" for r in rows) else 0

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
            row = {"kind": kind, **test(kind, args), "seconds": round(time.time() - start, 1)}
            rows.write(json.dumps(row) + "\n")
            rows.flush()
            print(json.dumps(row)[:360], flush=True)
            for f in (args.out / kind).glob("*.safetensors"):
                f.unlink()
    return 0


if __name__ == "__main__":
    sys.exit(main())
