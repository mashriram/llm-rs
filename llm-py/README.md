# llm-rs (Python bindings)

Hardware-agnostic, model-agnostic LLM inference — from Python, in the style of vLLM's
`LLM`/`SamplingParams` API.

```python
from llm_rs import LLM, SamplingParams

llm = LLM(model="./models/model.gguf")
outputs = llm.generate(
    ["Hello, how are you?", "What is the capital of France?"],
    SamplingParams(temperature=0.7, max_tokens=64),
)
for out in outputs:
    print(out.error or out.text)
```

The hardware backend (CUDA / Metal / CPU) is auto-detected at load time by the same
`HardwareProfile` runtime dispatch `llm-cli` uses — there is no device argument, and
none is needed. It can only use a GPU it was built for (see Install), and warns if
this machine has another. Multimodal models (vision/audio encoders) are detected the same way;
`llm.has_vision_encoder`/`llm.has_audio_encoder` report what was found.

## Install (from source)

```bash
pip install maturin
cd llm-py
# Builds and installs into the active venv. Choose the line for your hardware:
maturin develop --release --features cuda    # NVIDIA GPU (needs the CUDA toolkit)
maturin develop --release --features metal   # Apple Silicon
maturin develop --release                    # CPU only
```

For Python 3.14 or later, set `PYO3_USE_ABI3_FORWARD_COMPATIBILITY=1` for the build.

## API

- `LLM(model, tokenizer_path=None, explicit_dequantize=False, use_vram_embeddings=False, block_pool_size=1024)`
  — loads a GGUF file or an HF-style safetensors directory. Raises a clear `FileNotFoundError`/
  `RuntimeError` on a bad path or load failure — never silently substitutes a placeholder model.
- `llm.generate(prompts: list[str], sampling_params: SamplingParams | None = None, apply_chat_template: bool = True) -> list[RequestOutput]`
  — batches all prompts, however many, through the same continuous-batching scheduler
  `llm serve` uses. Each prompt is one user message in the model's chat template;
  `apply_chat_template=False` gives the text to the model as it is (after the
  beginning-of-text token, for models that want one). Ctrl-C stops it.
- `SamplingParams(temperature=None, top_p=None, top_k=None, repetition_penalty=None, max_tokens=256)`
  — `None` is what the model's makers recommend in `generation_config.json`, else 0.7, 0.9,
  40 and 1.0, as for `llm serve`. Bad values raise `ValueError`, they are not silently
  clamped.
- `RequestOutput.text`, `.token_ids`, `.finish_reason` (`"stop"`, `"length"` or `"error: ..."`),
  `.error`, `.prefill_tokens_per_sec`, `.decode_tokens_per_sec`.

### Errors

A prompt that fails, for example because it is too long, does not stop the others: its
output has `.error` set (`None` otherwise) and `generate()` issues a `RuntimeWarning`. Check
`.error` before you use `.text`. If the engine itself stops, `generate()` raises
`RuntimeError`; create a new `LLM` then.

## Notes

- This binds directly to the `llm-core`/`llm-scheduler` Rust crates (not through the C
  `llm-ffi` layer) — each `LLM` instance owns its own Tokio runtime, so nothing here requires
  an `asyncio` event loop on the Python side.
- `LLM(...)` and `llm.generate()` release the GIL while they run, so other Python threads
  aren't blocked for the duration of a (potentially long) call.
- **Tokenization is handled entirely in Rust** (via `llm-core`'s `LlmTokenizer`, itself backed
  by HuggingFace's `tokenizers` crate) — you do **not** need the Python `tokenizers` package
  installed, and `LLM.generate()` never calls back into Python for encode/decode.
- Current tokenizer support is HF "fast tokenizer" `tokenizer.json` files only (this matches
  what `llm-cli`/`llm serve` support today). SentencePiece `tokenizer.model`-only repos
  (no `tokenizer.json` present) aren't supported yet — `LLM(...)` raises a clear
  `FileNotFoundError` telling you to pass `tokenizer_path=` explicitly rather than failing
  silently or guessing.
