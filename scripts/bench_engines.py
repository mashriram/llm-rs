#!/usr/bin/env python3
"""Same-workload HTTP benchmark for llm-rs, llama.cpp and vLLM.

Every engine is driven by this one client through its OpenAI-compatible
/v1/chat/completions endpoint, with the same prompts, greedy sampling, no
penalties, and a fixed output length (`ignore_eos`). Each request has a unique
prefix, so no engine profits from prefix caching. Per level: one unmeasured
warm-up at that level, then --repeat measured runs. Reported: aggregate
output tok/s (median, min, max), and time to first token from streamed runs.

  bench_engines.py --url http://127.0.0.1:8000 --name llm-rs --out r.json
"""
import argparse, asyncio, json, statistics, time
from urllib.parse import urlparse

FILLER = ("The harbour log records ship arrivals, cargo weights, crew sizes and weather "
          "notes for every day of the season. ")
_uid = 0


def body(model, prompt_words, max_tokens, stream):
    global _uid
    _uid += 1
    text = f"Request {_uid * 7919 % 100003}. " + " ".join((FILLER * (prompt_words // 20 + 1)).split()[:prompt_words])
    return json.dumps({
        "model": model, "messages": [{"role": "system", "content": f"Session {_uid}."},
                                     {"role": "user", "content": text + " Write a long story about it."}],
        "max_tokens": max_tokens, "temperature": 0, "top_p": 1, "top_k": 0 if model != "vllm" else -1,
        "repetition_penalty": 1.0, "repeat_penalty": 1.0, "ignore_eos": True, "stream": stream,
    }).encode()


async def request(host, port, data, stream):
    t0 = time.perf_counter()
    r, w = await asyncio.open_connection(host, port, limit=1 << 22)
    w.write(b"POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\nContent-Type: application/json\r\n"
            b"Connection: close\r\nContent-Length: " + str(len(data)).encode() + b"\r\n\r\n" + data)
    await w.drain()
    status = (await r.readline()).decode()
    if stream:
        while True:
            line = await r.readline()
            if not line:
                raise RuntimeError("stream ended without a token: " + status)
            if line.startswith(b"data: {"):
                d = json.loads(line[6:])
                if not d.get("choices"):
                    raise RuntimeError(f"stream error: {d}")
                delta = d["choices"][0].get("delta", {})
                # Reasoning models: llama.cpp streams the thinking separately.
                if delta.get("content") or delta.get("reasoning_content"):
                    ttft = time.perf_counter() - t0
                    break
        await r.read()
        w.close()
        return ttft
    raw = await r.read()
    w.close()
    head, _, payload = raw.partition(b"\r\n\r\n")
    if b"chunked" in head.lower():
        out = b""
        while payload:
            n, _, payload = payload.partition(b"\r\n")
            n = int(n, 16)
            if n == 0:
                break
            out, payload = out + payload[:n], payload[n + 2:]
        payload = out
    if " 200 " not in status:
        raise RuntimeError(status + payload.decode(errors="replace")[:300])
    return json.loads(payload)["usage"]


async def level(a, u, n, stream):
    reqs = [request(u.hostname, u.port, body(a.model, a.prompt_words, a.max_tokens, stream), stream) for _ in range(n)]
    t0 = time.perf_counter()
    res = await asyncio.gather(*reqs)
    return time.perf_counter() - t0, res


async def main():
    p = argparse.ArgumentParser()
    p.add_argument("--url", required=True)
    p.add_argument("--name", required=True)
    p.add_argument("--model", default="m")
    p.add_argument("--concurrency", default="1,8,32,64")
    p.add_argument("--max-tokens", type=int, default=128)
    p.add_argument("--prompt-words", type=int, default=20)
    p.add_argument("--repeat", type=int, default=3)
    p.add_argument("--out")
    a = p.parse_args()
    u = urlparse(a.url)
    rows = []
    for n in map(int, a.concurrency.split(",")):
        await level(a, u, n, False)
        tps, prompt = [], set()
        for _ in range(a.repeat):
            dt, usage = await level(a, u, n, False)
            got = [x["completion_tokens"] for x in usage]
            if any(g != a.max_tokens for g in got):
                raise RuntimeError(f"{a.name}: expected {a.max_tokens} tokens per request, got {sorted(set(got))}")
            prompt |= {x["prompt_tokens"] for x in usage}
            tps.append(sum(got) / dt)
        _, ttft = await level(a, u, n, True)
        ttft = sorted(ttft)
        row = {"engine": a.name, "concurrency": n, "tok_s": statistics.median(tps), "min": min(tps), "max": max(tps),
               "ttft_p50_ms": ttft[len(ttft) // 2] * 1e3, "prompt_tokens": [min(prompt), max(prompt)]}
        rows.append(row)
        print(f"{a.name:<22} c={n:<3} {row['tok_s']:8.0f} tok/s  [{row['min']:.0f}-{row['max']:.0f}]  "
              f"ttft p50 {row['ttft_p50_ms']:6.1f} ms  prompt {min(prompt)}-{max(prompt)} tok", flush=True)
    if a.out:
        json.dump(rows, open(a.out, "w"), indent=1)

asyncio.run(main())
