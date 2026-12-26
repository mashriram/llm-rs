# Several GPUs or machines

`llm serve` can split a model over several GPUs or machines (tensor
parallelism). Start one process per rank; rank 0 answers the requests:

```bash
# rank 0, and the same with --tp-rank 1 for the second
llm serve MODEL --tp-size 2 --tp-rank 0 --tp-peers 127.0.0.1:29500,127.0.0.1:29501
```

- `--tp-peers` lists the address of every rank in order and is the same for all.
  Each rank uses the GPU with its own number unless `--gpu-id` says otherwise.
- Give every rank the same model file and the same options. Ranks that loaded
  another model, context or KV cache format are refused; two quantizations of
  one model are not told apart.
- Between machines, set the same secret `LLM_TP_KEY` on every rank and use a
  network you trust. The key keeps others from joining; the traffic itself is
  not encrypted.
- Adapters are loaded by every rank from the same path.
- If a rank fails a request, that request fails and the group goes on. If a rank
  is gone, all of them have to be started again.
- Models with Mamba-2 or GatedDeltaNet layers, and those that run from a
  `graph.ir.json`, cannot be split.


This has been tested between processes on one computer, not yet on several GPUs or
machines.
