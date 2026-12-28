"""Tiny random-weight models with the reference implementations' own logits,
for llm-core/tests/reference_tests.rs.

    python scripts/gen_reference_models.py llm-core/tests/reference --llama-cpp ~/llama.cpp

needs torch, transformers, peft and a llama.cpp checkout (its converters write
the .gguf files). Matrices are stored as F16 and the logits computed from the
stored values. `--all` makes one model of every causal LM transformers knows
instead, to see which ones the engine runs, refuses, or gets wrong:

    python scripts/gen_reference_models.py /tmp/models --all
    LLM_USE_ATEN_IR=0 LLM_REFERENCE_DIR=/tmp/models cargo test --release \
        -p llm-core --test reference_tests -- --nocapture
"""
import argparse
import importlib.util
import json
import shutil
import sys
import warnings
from pathlib import Path

import torch
import transformers
from transformers.models.auto.modeling_auto import MODEL_FOR_CAUSAL_LM_MAPPING_NAMES as CAUSAL

warnings.filterwarnings("ignore")
transformers.logging.set_verbosity_error()
transformers.utils.logging.disable_progress_bar()

VOCAB = 40
TOKENS = [(i * 7 + 3) % (VOCAB - 3) + 1 for i in range(24)]
FIRST = 20  # logits from here on: the prompt's end, then one token at a time

# name -> (model_type, config, edits of the written config.json)
LONG = dict(max_position_embeddings=4096)
WIDE = dict(hidden_size=32, intermediate_size=64, num_attention_heads=4, num_key_value_heads=2, head_dim=8)
LONGROPE = dict(short_factor=[1.0, 1.1, 1.3, 1.7], long_factor=[1.5, 2.5, 7.0, 20.0])
MODELS = {
    "llama_linear": ("llama", dict(LONG, rope_parameters=dict(rope_type="linear", factor=4.0, rope_theta=10000.0)), {}),
    "llama_llama3": (
        "llama",
        dict(max_position_embeddings=131072, tie_word_embeddings=True, rope_parameters=dict(
            rope_type="llama3", factor=8.0, low_freq_factor=1.0, high_freq_factor=4.0,
            original_max_position_embeddings=8192, rope_theta=500000.0)),
        {},
    ),
    "qwen3_yarn": (
        "qwen3",
        dict(LONG, rope_parameters=dict(rope_type="yarn", factor=4.0, original_max_position_embeddings=1024, rope_theta=1000000.0)),
        {},
    ),
    "phi3_longrope": (
        "phi3",
        dict(LONG, original_max_position_embeddings=16, sliding_window=None, rope_parameters=dict(
            LONGROPE, rope_type="longrope", rope_theta=10000.0, original_max_position_embeddings=16)),
        dict(rope_parameters=None, rope_theta=10000.0, rope_scaling=dict(LONGROPE, type="longrope")),
    ),
    "smollm3": ("smollm3", dict(num_hidden_layers=4), {}),
    # As published: no layer_types, flat rope keys.
    "gemma3": (
        "gemma3_text",
        dict(LONG, num_hidden_layers=6, sliding_window=8, query_pre_attn_scalar=8, rope_parameters=dict(
            full_attention=dict(rope_type="linear", factor=8.0, rope_theta=1000000.0),
            sliding_attention=dict(rope_type="default", rope_theta=10000.0))),
        dict(layer_types=None, rope_parameters=None, rope_theta=1000000.0, rope_local_base_freq=10000.0,
             rope_scaling=dict(rope_type="linear", factor=8.0), sliding_window_pattern=6),
    ),
    "gemma2_softcap": ("gemma2", dict(sliding_window=8, query_pre_attn_scalar=8, attn_logit_softcapping=2.0), dict(layer_types=None)),
    "olmo2": ("olmo2", {}, {}),
    "olmo3": (
        "olmo3",
        dict(LONG, num_hidden_layers=4, sliding_window=8, rope_parameters=dict(
            rope_type="yarn", factor=4.0, original_max_position_embeddings=1024, rope_theta=500000.0,
            beta_fast=32.0, beta_slow=1.0)),
        {},
    ),
    "exaone4": ("exaone4", dict(num_hidden_layers=4, sliding_window=8, sliding_window_pattern=4), dict(layer_types=None, sliding_window_pattern="LLLG")),
    "mistral_window": ("mistral", dict(sliding_window=8), dict(layer_types=None)),
    "mixtral": ("mixtral", dict(sliding_window=None), dict(rope_parameters=None)),
    "qwen2_moe": ("qwen2_moe", {}, {}),
    "nemotron": ("nemotron", {}, dict(partial_rotary_factor=0.5)),
    "glm": ("glm", {}, {}),
    "starcoder2": ("starcoder2", dict(sliding_window=None), {}),
    # Rows of whole blocks of 32, which the Vulkan kernels need: the others
    # are too narrow and run on the CPU there.
    "llama_wide": ("llama", WIDE, {}),
    "gemma2_softcap_wide": ("gemma2", dict(WIDE, sliding_window=8, query_pre_attn_scalar=8, attn_logit_softcapping=2.0), dict(layer_types=None)),
}
# Families without a native graph: `graph.ir.json` is kept beside them.
TRACED = {
    # Sees the 8 tokens its indexer scores highest, of the last ones.
    "deepseek_v32_traced": ("deepseek_v32", dict(
        num_attention_heads=2, num_key_value_heads=2, first_k_dense_replace=2, q_lora_rank=8, kv_lora_rank=8, qk_rope_head_dim=4,
        qk_nope_head_dim=4, v_head_dim=8, index_topk=8, index_head_dim=8, index_n_heads=2), {}),
    # Layers with states: per key channel, per head in blocks, per channel.
    "kimi_linear_traced": ("kimi_linear", dict(
        num_attention_heads=2, num_key_value_heads=2, first_k_dense_replace=2, q_lora_rank=8, kv_lora_rank=8, qk_rope_head_dim=4,
        qk_nope_head_dim=4, v_head_dim=8, linear_num_heads=2, linear_head_dim=8), {}),
    "minimax_traced": ("minimax", dict(num_attention_heads=2, num_key_value_heads=1, head_dim=8, block_size=8), {}),
    "rwkv_traced": ("rwkv", dict(attention_hidden_size=16), {}),
}
# Of these a .gguf file too.
GGUF = ["llama_llama3", "phi3_longrope", "smollm3", "gemma3", "gemma2_softcap", "olmo2", "nemotron", "starcoder2"]
# Of these only that.
ONLY_GGUF = ["olmo2", "nemotron", "starcoder2"]


def config(model_type, **given):
    cls = transformers.CONFIG_MAPPING[model_type]
    known = cls().to_dict()
    base = dict(
        vocab_size=VOCAB, hidden_size=16, intermediate_size=24, num_hidden_layers=2, num_attention_heads=2,
        max_position_embeddings=512, bos_token_id=1, eos_token_id=2, pad_token_id=0, attention_dropout=0.0,
    )
    small = dict(
        num_key_value_heads=1, head_dim=8, num_experts=4, num_local_experts=4, n_routed_experts=4, num_experts_per_tok=2,
        moe_intermediate_size=12, shared_expert_intermediate_size=12,
    )
    base.update({k: v for k, v in small.items() if k in known})
    base.update(given)
    cfg = cls(**base)
    cfg._attn_implementation = "eager"
    return cfg


def randomize(model, seed):
    """Weights of a size that makes every part of the model matter."""
    g = torch.Generator().manual_seed(seed)
    for name, p in model.named_parameters():
        r = torch.randn(p.shape, generator=g)
        if p.ndim >= 2:
            table = "embed" in name or "wte" in name
            p.data = r * (1.0 if table else p.shape[-1] ** -0.5)
        else:
            p.data = p.data.float() + 0.1 * r
        p.data = p.data.half().float()
    model.tie_weights()


def build(model_type, seed=0, **given):
    cfg = config(model_type, **given)
    cls = getattr(transformers, CAUSAL[model_type])
    with torch.device("meta"):
        n = sum(p.numel() for p in cls(cfg).parameters())
    if n > 3_000_000:
        raise ValueError(f"{n} parameters")
    model = cls(cfg).float().eval()
    randomize(model, seed)
    return model


def expected(model, path):
    from aten_coverage import first_of_equals

    with torch.no_grad(), first_of_equals():
        logits = model(input_ids=torch.tensor([TOKENS]), use_cache=False).logits[0].float()
    if not torch.isfinite(logits).all():
        raise ValueError("logits are not finite")
    rows = [[round(x, 5) for x in r] for r in logits[FIRST:].tolist()]
    path.write_text(json.dumps(dict(tokens=TOKENS, first=FIRST, logits=rows)))


def save(model, d, edits=None):
    shutil.rmtree(d, ignore_errors=True)
    d.mkdir(parents=True)
    expected(model, d / "expected.json")
    for p in model.parameters():
        # Vectors stay F32: the GGUF converter adds one to some norms.
        p.data = p.data.half() if p.ndim >= 2 else p.data
    model.save_pretrained(d)
    model.float()
    (d / "generation_config.json").unlink(missing_ok=True)
    if edits:
        path = d / "config.json"
        cfg = json.loads(path.read_text())
        for k, v in edits.items():
            if v is None:
                cfg.pop(k, None)
            else:
                cfg[k] = v
        path.write_text(json.dumps(cfg, indent=1))


def script(path):
    spec = importlib.util.spec_from_file_location(path.stem, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[path.stem] = module
    spec.loader.exec_module(module)
    return module


def converter(llama_cpp):
    """llama.cpp's converter, for models without a tokenizer."""
    sys.path.insert(1, str(llama_cpp / "gguf-py"))
    convert = script(llama_cpp / "convert_hf_to_gguf.py")

    def set_vocab(self):
        self.gguf_writer.add_tokenizer_model("gpt2")
        self.gguf_writer.add_tokenizer_pre("default")
        self.gguf_writer.add_token_list([f"t{i}" for i in range(VOCAB)])
        self.gguf_writer.add_token_types([1] * VOCAB)
        self.gguf_writer.add_add_bos_token(False)

    def patch(cls):
        if "set_vocab" in vars(cls):
            cls.set_vocab = set_vocab
        for c in cls.__subclasses__():
            patch(c)

    patch(convert.ModelBase)
    convert.TextModel.set_vocab = set_vocab
    convert.TextModel.get_vocab_base = lambda self: ([f"t{i}" for i in range(VOCAB)], [1] * VOCAB, "default")
    return convert


def to_gguf(convert, src, out):
    import gguf

    hparams = json.loads((src / "config.json").read_text())
    cls = convert.ModelBase.from_model_architecture(hparams["architectures"][0])
    out.parent.mkdir(parents=True, exist_ok=True)
    with torch.inference_mode():
        cls(src, gguf.LlamaFileType.MOSTLY_F16, out, hparams=hparams).write()


def adapters(convert, llama_cpp, out):
    """One LLaMA with every kind of PEFT adapter, as HF model and as GGUF
    (whose Q and K rows are reordered), and a LoRA as llama.cpp file."""
    import peft
    import subprocess

    shutil.rmtree(out, ignore_errors=True)
    shape = dict(num_attention_heads=4, head_dim=4, num_key_value_heads=2, num_hidden_layers=1)
    build_base = lambda: build("llama", seed=7, **shape)
    save(build_base(), out / "hf")
    to_gguf(convert, out / "hf", out / "gguf" / "model.gguf")
    targets = ["q_proj", "k_proj", "v_proj", "o_proj"]
    kinds = dict(
        lora=peft.LoraConfig(r=2, lora_alpha=6, target_modules=targets),
        dora=peft.LoraConfig(r=2, lora_alpha=6, target_modules=targets, use_dora=True),
        vera=peft.VeraConfig(r=2, target_modules=["q_proj", "o_proj"], save_projection=True),
        loha=peft.LoHaConfig(r=2, alpha=3, target_modules=targets),
        lokr=peft.LoKrConfig(r=2, alpha=3, target_modules=targets),
        ia3=peft.IA3Config(target_modules=["q_proj", "k_proj", "down_proj"], feedforward_modules=["down_proj"]),
        saved=peft.LoraConfig(r=2, lora_alpha=6, target_modules=["v_proj"], modules_to_save=["q_proj"]),
    )
    for name, cfg in kinds.items():
        cfg.task_type = "CAUSAL_LM"
        model = peft.get_peft_model(build_base(), cfg).float().eval()
        g = torch.Generator().manual_seed(11)
        for n, p in model.named_parameters():
            if p.requires_grad:
                r = torch.randn(p.shape, generator=g)
                about_one = "magnitude" in n or "ia3" in n
                p.data = p.data + 0.3 * r * p.data.abs() if about_one else (p.data + 0.4 * r)
        d = out / name
        expected(model, d.with_suffix(".json"))
        model.save_pretrained(d)
        (d / "README.md").unlink(missing_ok=True)
    subprocess.run(
        [sys.executable, llama_cpp / "convert_lora_to_gguf.py", "--outtype", "f32",
         "--base", out / "hf", "--outfile", out / "lora.gguf", out / "lora"],
        check=True,
    )


def traced(out):
    from aten_coverage import first_of_equals
    from export_aten_ir import export_text

    for name, (kind, given, edits) in TRACED.items():
        save(build(kind, **given), out / name, edits)
        with first_of_equals():
            export_text(out / name, out / name)


# transformers' names in a Gemma 4 audio layer, and those of its GGUF export.
AUDIO = {
    "feed_forward1.pre_layer_norm": "ffn_norm", "feed_forward1.ffw_layer_1": "ffn_up",
    "feed_forward1.ffw_layer_2": "ffn_down", "feed_forward1.post_layer_norm": "ffn_post_norm",
    "feed_forward2.pre_layer_norm": "ffn_norm_1", "feed_forward2.ffw_layer_1": "ffn_up_1",
    "feed_forward2.ffw_layer_2": "ffn_down_1", "feed_forward2.post_layer_norm": "ffn_post_norm_1",
    "norm_pre_attn": "attn_pre_norm", "self_attn.q_proj": "attn_q", "self_attn.k_proj": "attn_k",
    "self_attn.v_proj": "attn_v", "self_attn.relative_k_proj": "attn_k_rel", "self_attn.post": "attn_out",
    "norm_post_attn": "attn_post_norm", "lconv1d.pre_layer_norm": "conv_norm", "lconv1d.linear_start": "conv_pw1",
    "lconv1d.depthwise_conv1d": "conv_dw", "lconv1d.conv_norm": "norm_conv", "lconv1d.linear_end": "conv_pw2",
    "norm_out": "ln2",
}


def fill(module):
    """Random weights, and limits of the clipped layers that some values reach."""
    params = dict(module.named_parameters())
    with torch.no_grad():
        for n, t in [*params.items(), *module.named_buffers()]:
            if n.endswith(("input_min", "output_min")):
                t.fill_(-2.5)
            elif n.endswith(("input_max", "output_max")):
                t.fill_(2.5)
            elif n in params:
                t.copy_(torch.rand_like(t) + 0.5 if t.dim() == 1 else torch.randn_like(t) / t[0].numel() ** 0.5)


def project(x, table):
    """The step from a tower's features to the text model's embeddings."""
    return (x / (x.pow(2).mean(-1, keepdim=True) + 1e-6).sqrt()) @ table.T


def media(out):
    """Tiny Gemma 4 image and audio towers under transformers' names, the audio
    tower once more under its GGUF names, and transformers' embeddings for a
    picture wider than high and for a spectrogram that ends in padding."""
    from safetensors.torch import save_file
    from transformers.models.gemma4 import modeling_gemma4 as g
    from transformers.models.gemma4.configuration_gemma4 import Gemma4AudioConfig, Gemma4VisionConfig

    torch.manual_seed(0)
    heard = Gemma4AudioConfig(hidden_size=16, num_attention_heads=2, num_hidden_layers=2, output_proj_dims=12, subsampling_conv_channels=[128, 4])
    seen = Gemma4VisionConfig(
        hidden_size=16, intermediate_size=24, num_attention_heads=2, num_key_value_heads=2, head_dim=8, global_head_dim=8,
        num_hidden_layers=2, patch_size=4, position_embedding_size=16, use_clipped_linears=True)
    heard._attn_implementation = seen._attn_implementation = "eager"
    ears, eyes = g.Gemma4AudioModel(heard).float().eval(), g.Gemma4VisionModel(seen).float().eval()
    fill(ears)
    fill(eyes)
    audio_table, image_table = torch.randn(8, 12), torch.randn(8, 16)

    ours = {"mm.a.input_projection.weight": audio_table}
    for n, t in ears.state_dict().items():
        n = n.replace(".linear.", ".")
        if n.startswith("layers."):
            _, i, rest = n.split(".", 2)
            part, _, kind = rest.rpartition(".")
            if rest == "self_attn.per_dim_scale":
                name, t = f"a.blk.{i}.per_dim_scale.weight", torch.nn.functional.softplus(t)
            else:
                name = f"a.blk.{i}.{AUDIO[part]}.{kind}"
        else:
            name = (n.replace("subsample_conv_projection.layer", "a.conv1d.").replace(".conv.weight", ".weight")
                    .replace("subsample_conv_projection.input_proj_linear", "a.input_projection").replace("output_proj", "a.pre_encode.out"))
        ours[name] = t.contiguous().clone()
    theirs = {f"model.audio_tower.{n}": t.contiguous().clone() for n, t in ears.state_dict().items()}
    theirs |= {f"model.vision_tower.{n}": t.contiguous().clone() for n, t in eyes.state_dict().items()}
    theirs |= {"model.embed_audio.embedding_projection.weight": audio_table, "model.embed_vision.embedding_projection.weight": image_table}

    mel, valid = torch.randn(1, 130, 128), 117
    mel[:, valid:] = 0
    rows, cols, side = 6, 9, seen.patch_size
    image = torch.rand(1, 3, rows * side, cols * side)
    patches = image[0].unfold(1, side, side).unfold(2, side, side).permute(1, 2, 3, 4, 0).reshape(1, rows * cols, -1)
    at = torch.stack(torch.meshgrid(torch.arange(cols), torch.arange(rows), indexing="xy"), -1).reshape(1, -1, 2)
    with torch.no_grad():
        o = ears(mel, torch.arange(130)[None] < valid, return_dict=True)
        sound = project(o.last_hidden_state[:, : int(o.attention_mask.sum())], audio_table)
        picture = project(eyes(patches, at).last_hidden_state[None], image_table)

    config = {
        "model_type": "gemma4",
        "text_config": {"model_type": "gemma4_text", "vocab_size": 32, "hidden_size": 8, "intermediate_size": 16,
                        "num_hidden_layers": 1, "num_attention_heads": 1, "num_key_value_heads": 1, "head_dim": 8,
                        "hidden_activation": "gelu_pytorch_tanh"},
        "audio_config": {k: getattr(heard, k) for k in ("hidden_size", "num_hidden_layers", "num_attention_heads", "output_proj_dims")},
        "vision_config": {k: getattr(seen, k) for k in (
            "hidden_size", "intermediate_size", "num_hidden_layers", "num_attention_heads", "patch_size", "pooling_kernel_size", "hidden_activation")},
    }
    for name, tensors in (("gemma4_media", theirs), ("gemma4_media_gguf_names", ours)):
        d = out / name
        d.mkdir(parents=True, exist_ok=True)
        save_file(tensors, d / "model.safetensors")
        (d / "config.json").write_text(json.dumps(config, indent=1))
    save_file({"mel": mel.transpose(1, 2).contiguous(), "valid": torch.tensor([valid]), "sound": sound.contiguous(),
               "image": image, "picture": picture.contiguous()}, out / "gemma4_media" / "expected.safetensors")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("out", type=Path)
    ap.add_argument("--llama-cpp", type=Path)
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--media", action="store_true", help="only the image and audio towers; needs no llama.cpp")
    ap.add_argument("--traced", action="store_true", help="only the models with a traced graph; needs no llama.cpp")
    args = ap.parse_args()
    if args.traced:
        return traced(args.out)
    if args.media:
        return media(args.out)
    if args.all:
        for kind in CAUSAL:
            try:
                save(build(kind, num_hidden_layers=4), args.out / kind)
                print("ok  ", kind, flush=True)
            except Exception as e:
                shutil.rmtree(args.out / kind, ignore_errors=True)
                print("skip", kind, type(e).__name__, str(e)[:120].replace("\n", " "), flush=True)
        return
    if not args.llama_cpp:
        ap.error("--llama-cpp is required for the .gguf models")
    convert = converter(args.llama_cpp)
    for name, (kind, given, edits) in MODELS.items():
        d = args.out / name
        save(build(kind, **given), d, edits)
        if name in GGUF:
            g = args.out / f"{name}_gguf"
            shutil.rmtree(g, ignore_errors=True)
            to_gguf(convert, d, g / "model.gguf")
            shutil.copy(d / "expected.json", g)
        if name in ONLY_GGUF:
            shutil.rmtree(d)
    adapters(convert, args.llama_cpp, args.out / "adapters")
    traced(args.out)
    media(args.out)


if __name__ == "__main__":
    main()
