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
| Every decoder family that transformers 5.24 knows, as a tiny model with random weights | See below |

Images were tested on Gemma 4, Qwen 3.5 and Granite Vision, and sound on Gemma 4.

### Every family transformers knows

`scripts/aten_coverage.py` builds a tiny model with random weights for each of the
158 decoder families in transformers 5.24, runs it as a user would, and compares
the logits and twelve greedy tokens with transformers. 142 match on the CPU and on
CUDA (F32), and none that runs computes something else. They pass on Vulkan too,
where weights are F16, within the rounding transformers itself has in F16.
Fifteen of them run on Linux ARM and on Metal for every change.

- **Described families (39):** Arcee, CWM, ERNIE 4.5, EXAONE 4, Gemma 1 to 4,
  GLM, GOT-OCR 2, Granite, Helium, InternLM 3, IQuest Coder, Llama, Mellum,
  Ministral, Mistral, Mixtral, MOSS Transcribe, Nemotron, OLMo 2 and 3, OLMoE, Phi 3,
  Qwen 2, 3 and 3.5 with their MoE versions, Seed-OSS, SmolLM 3, StableLM, VaultGemma.
- **Traced (103), among them:** DeepSeek V2, V3 and V3.2, GPT-OSS, Llama 4,
  Qwen 3.5 MoE and Qwen3-Next, GLM 4 and GLM 4 MoE, Kimi Linear, MiniMax and M2,
  Hunyuan, ERNIE 4.5 MoE, Granite MoE and hybrid, Command R, Falcon, Falcon-H1,
  Jamba, Bamba, Zamba, Nemotron-H, Mamba 1 and 2, RWKV (4), LFM 2 and 3, GPT-2,
  GPT-J, GPT-NeoX, OPT, BLOOM, MPT, Phi 1, 2 and MoE, OLMo 1, StarCoder 2, BitNet.

This checks the math, not a released model's answers: a tiny model with random
weights is nothing like its big relative in size or numbers.

**Known not to work yet:** DeepSeek V4, Qwen 4 (experimental), Zaya, RecurrentGemma,
xLSTM, DBRX, LongCat Flash, CPM-Ant, Inkling, Emu 3, RWKV-7, and text diffusion and
embedding models. Families that are only traced do not run from GGUF. These stop
with a message that says what is missing.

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
