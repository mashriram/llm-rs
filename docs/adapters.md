# Fine-tuning adapters

An adapter is a small file that changes how a model answers. One loaded model can
serve many adapters, and each request chooses its own.

Supported: LoRA, QLoRA, rsLoRA, DoRA, AdaLoRA, VeRA, LoHa, LoKr and IA3 as PEFT saves
them, and llama.cpp LoRA files (`.gguf`). They work on Hugging Face and on GGUF models.
OFT, BOFT, prompt, prefix and P-tuning are refused with the reason.

## In a terminal

```bash
llm chat MODEL --adapter legal
llm chat MODEL --adapter legal=0.7 --adapter french=0.3
```

The number is the adapter's weight. 1 is full strength.

## On a server

```bash
llm serve MODEL --lora legal=/path/legal --lora french=/path/french \
  --blend legal-fr=legal:0.7,french:0.3
```

A request picks an adapter or a blend by its name in `model`:

```json
{"model": "legal-fr", "messages": [{"role": "user", "content": "..."}]}
```

Or it sets weights of its own, with the base model in `model`:

```json
{"model": "MODEL", "adapters": {"legal": 0.5, "french": 0.5}, "messages": []}
```

Requests with different adapters run together in one batch.

## While the server runs

Start it with `--lora-dir FOLDER`. Only adapters inside that folder can be loaded.

```bash
curl http://127.0.0.1:8080/v1/load_lora_adapter -H "Content-Type: application/json" \
  -d '{"lora_name": "legal", "lora_path": "legal"}'
curl http://127.0.0.1:8080/v1/adapters/blends -H "Content-Type: application/json" \
  -d '{"name": "legal-fr", "parts": {"legal": 0.7, "french": 0.3}}'
```

A blend adds up the weighted *changes* each adapter makes to the base model.
Requests with an adapter run slower than those without.
