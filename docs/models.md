# Models

## Any model, one engine

Most language models are built from the same parts: attention, rotary positions,
norms, gated MLPs, mixtures of experts, a few kinds of recurrent layers. They
differ in how the parts are put together. `llm-rs` implements the parts once, for
each kind of hardware, and works out the arrangement from the model itself:

```
 GGUF or Hugging Face files
        |
        |-- 1. described family: weights and settings say what each layer has
        |-- 2. any other Hugging Face model: its own code is traced (ATen IR)
        v
 one graph of common operations
        v
 the same kernels, KV cache, batching, adapters and server for every model
        v
 CUDA, Metal or CPU, chosen when the program starts
```

1. **From the files.** The tensors show what each layer has: grouped or fused
   Q, K and V, norms before or after a block, bias, experts, shared embeddings.
   The settings give sizes, windows and position scaling. What files leave out,
   such as the order of the rotary embedding, is one line of data per family in
   [`arch.rs`](../llm-core/src/model/arch.rs). A new family made of known parts needs
   such a line, not a new implementation.
2. **From the model's own code.** For any other Hugging Face model, `torch.export`
   records the operations its code performs. The engine finds attention, products
   and norms among them and replaces them with its fast kernels; the rest runs as
   recorded. Before serving, the result is compared with the model's own output.
   This needs Python once, see [below](#models-the-engine-does-not-recognize).

**Where the limits are.** An operation that no earlier model used has to be written
once; after that every model can use it. And a GGUF file holds weights and settings
but no description of the math, so a GGUF of a family without a description is
refused. Its Hugging Face version may still run through tracing.

## Tested models

This is what has been tested, not the full list of what can run.

| How it was tested | Models |
|---|---|
| Released models, run and their answers checked | Qwen 2, 2.5, 3, 3.5 and Qwen 1.5 MoE; Gemma 3 and 4; SmolLM 2 and 3; OLMo 2; ERNIE 4.5; EXAONE 4; Granite Vision; Nemotron-3 Nano |
| Logits compared with transformers or llama.cpp in every test run, on tiny models | Llama, Mistral, Mixtral, Qwen 2 MoE, Qwen 3, Gemma 2 and 3, Phi 3, OLMo 2 and 3, GLM 4, SmolLM 3, EXAONE 4, Nemotron, StarCoder 2 |
| The same comparison, made once for this release | InternLM 3, CWM, Granite, Helium, Seed-OSS, StableLM, Arcee, OLMoE, Gemma 1, VaultGemma, and the text part of Qwen 2-VL, 2.5-VL and 3-VL |
| Traced from Hugging Face code, on tiny models | Phi 1 and 2, OLMo 1, Ministral 3, EXAONE 3, StarCoder 2, BitNet, Persimmon, NanoChat, BioGPT, ModernBERT Decoder |

Images were tested on Gemma 4, Qwen 3.5 and Granite Vision, and sound on Gemma 4.

**Known not to work yet:** DeepSeek V2 and V3, GPT-OSS, Llama 4, Gemma 3n,
GLM 4 MoE, MiniMax, Jamba, Falcon-H1, LFM 2, RWKV, plain Mamba, and text diffusion
and embedding models. GPT-2, Falcon, Command R, Phi 2 and GPT-NeoX do not run from
GGUF. All of these stop with a message that says what is missing.

## Models the engine does not recognize

A Hugging Face model (safetensors) whose weight names are not recognized is
exported once: `llm` runs its exporter with the `python3` on your `PATH`
(`python` on Windows), which needs the packages `torch`, `transformers` and
`safetensors`. The result, `graph.ir.json`, is kept next to the model, and from
then on Python is not used. Without Python the model fails to load, with an
error that says what is missing. `LLM_USE_ATEN_IR=1` forces the export, `LLM_USE_ATEN_IR=0` always takes
the native graph, even beside a `graph.ir.json`, and fails where there is none;
`python scripts/export_aten_ir.py text|vision|audio --model DIR` does it by hand.
Models in GGUF cannot be exported.

## File formats

- **GGUF** — F32, F16, BF16, Q4_0 to Q8_0 and the K-quants run as stored. The
  IQ formats (IQ1 to IQ4), ternary (TQ), one- and two-bit, MXFP4, NVFP4 and FP8
  blocks are read too, but converted at load to `Q5_K`, `Q6_K`, `Q8_0` or F16:
  they take more memory than the file's size suggests. A model split over several
  files (`...-00001-of-00003.gguf`) works like one file: name any of its parts.
  Without a `tokenizer.json` next to the file, the tokenizer inside it is used.
- **HF safetensors** — plain FP16/BF16/F32 checkpoints, plus ATen IR
  (`graph.ir.json`) for architectures the engine does not recognize.
- **AWQ, GPTQ, MLX, BitsAndBytes NF4, FP8 / compressed-tensors** — on CUDA, layers
  in 4-bit groups (AWQ, GPTQ) run on their codes as stored. Everything else is
  converted at load to a compact GGML format such as `Q4_0` or `Q8_0`, or kept
  dense where memory allows.
