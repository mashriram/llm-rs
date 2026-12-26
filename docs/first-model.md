# Your first model

## In the browser

```bash
llm ui
```

Open the address it prints. It contains the key to your page, so nobody else on
your network can use it. On the Models page, search for a model, download it, press
**Load** and start to chat. Files of 1 to 4 GB are a good start.

## In a terminal

```bash
llm pull Qwen/Qwen2.5-0.5B-Instruct-GGUF
llm list
llm chat qwen2.5-0.5b-instruct-q4_k_m.gguf
```

`llm pull` looks at your memory and picks the largest version that fits.
`--list` shows all versions first, and `--quant FILE` takes the one you name.
Names from `llm list` work in every command; paths work too.

For a single answer:

```bash
llm run qwen2.5-0.5b-instruct-q4_k_m.gguf "Explain tides in two sentences."
```

## Which file to choose

| Memory for the model | Good choice |
|---|---|
| 4 GB | 1 to 3 billion parameters, `Q4_K_M` |
| 6 to 8 GB | 4 to 7 billion parameters, `Q4_K_M` |
| 12 to 24 GB | 7 to 32 billion parameters, `Q4_K_M` or `Q8_0` |

A model needs about as much free memory as its file size, plus room for the
conversation. If it does not fit on the GPU, part of it runs on the processor,
which is slower.
