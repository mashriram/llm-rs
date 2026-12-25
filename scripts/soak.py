#!/usr/bin/env python3
"""Mixed-load stability test of a running llm server.

  llm serve MODEL --port 8080 &
  scripts/soak.py --url http://127.0.0.1:8080 --pid PID --seconds 300 [--images]

Many clients at once send short and long prompts, shared prefixes, streams they
abandon, malformed requests and (optionally) images. Fails when a valid request
fails, a bad one is accepted or breaks the server, greedy output changes, work
is left behind, or memory keeps growing.
"""
import argparse, base64, http.client, json, random, struct, subprocess, threading, time, urllib.parse, zlib

ap = argparse.ArgumentParser()
ap.add_argument("--url", default="http://127.0.0.1:8080")
ap.add_argument("--pid", type=int, required=True)
ap.add_argument("--seconds", type=int, default=300)
ap.add_argument("--clients", type=int, default=12)
ap.add_argument("--images", action="store_true")
a = ap.parse_args()
host = urllib.parse.urlparse(a.url).netloc
counts, problems, lock = {}, [], threading.Lock()


def note(kind, problem=None):
    with lock:
        counts[kind] = counts.get(kind, 0) + 1
        if problem:
            problems.append(f"{kind}: {problem}"[:300])


def post(body, stop_after=None):
    c = http.client.HTTPConnection(host, timeout=180)
    try:
        c.request("POST", "/v1/chat/completions", body if isinstance(body, bytes) else json.dumps(body), {"Content-Type": "application/json"})
        r = c.getresponse()
        if stop_after is not None:
            for _ in range(stop_after):
                r.readline()
            return r.status, None
        return r.status, r.read()
    finally:
        c.close()


def chat(content, n, **kw):
    return dict(model="m", max_tokens=n, temperature=0, messages=[dict(role="user", content=content)], **kw)


def png(w, h, rgb):
    raw = b"".join(b"\0" + bytes(rgb) * w for _ in range(h))
    part = lambda t, d: struct.pack(">I", len(d)) + t + d + struct.pack(">I", zlib.crc32(t + d))
    return b"\x89PNG\r\n\x1a\n" + part(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)) + part(b"IDAT", zlib.compress(raw)) + part(b"IEND", b"")


def image(data):
    return [dict(type="image_url", image_url=dict(url="data:image/png;base64," + base64.b64encode(data).decode())), dict(type="text", text="What colour is this?")]


def client(seed, end):
    rng = random.Random(seed)
    words = "river stone market engine cloud signal garden paper copper winter".split()
    kinds = ["short"] * 4 + ["long"] * 2 + ["prefix"] * 2 + ["abandon"] * 3 + ["bad"] * 2 + (["image", "bad image"] if a.images else [])
    while time.time() < end:
        kind = rng.choice(kinds)
        try:
            if kind == "abandon":
                post(chat(f"Write a long story about a {rng.choice(words)}.", 400, stream=True), rng.randint(1, 40))
                note(kind)
                continue
            if kind == "bad":
                body = rng.choice([b"{not json", b"{}", json.dumps(chat("x", 10**9)).encode(), json.dumps(dict(chat("x", 5), messages=[])).encode()])
                status, _ = post(body)
                note(kind, None if 400 <= status < 500 else f"status {status} for {body[:60]}")
                continue
            if kind == "bad image":
                status, _ = post(chat(image(b"\x89PNG broken"), 8))
                note(kind, None if 400 <= status < 500 else f"status {status}")
                continue
            text = {
                "short": lambda: f"Name one use of {rng.choice(words)}.",
                "long": lambda: "Summarize: " + " ".join(rng.choice(words) for _ in range(rng.randint(300, 1500))),
                "prefix": lambda: "You keep an inventory. " * 60 + f"Item: {rng.choice(words)}. Reply briefly.",
                "image": lambda: image(png(rng.choice([64, 320, 500]), rng.choice([64, 200, 400]), rng.choice([(255, 0, 0), (0, 0, 255)]))),
            }[kind]()
            status, body = post(chat(text, rng.randint(4, 80)))
            ok = status == 200 and json.loads(body)["usage"]["completion_tokens"] > 0
            note(kind, None if ok else f"status {status} {body[:160]!r}")
        except Exception as e:  # noqa: BLE001 - every failure is a finding
            note(kind, repr(e))


def memory():
    private = next(int(l.split()[1]) // 1024 for l in open(f"/proc/{a.pid}/status") if l.startswith("RssAnon"))
    try:
        out = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"], capture_output=True, text=True).stdout
        device = sum(int(l.split(",")[1]) for l in out.splitlines() if l.split(",")[0].strip() == str(a.pid))
    except (OSError, ValueError):
        device = 0
    return private, device


def metrics():
    c = http.client.HTTPConnection(host, timeout=10)
    c.request("GET", "/metrics")
    return {l.split()[0]: float(l.split()[1]) for l in c.getresponse().read().decode().splitlines() if l and l[0] != "#"}


canary = lambda: json.loads(post(chat("Explain in two sentences why the sky is blue.", 48))[1])["choices"][0]["message"]["content"]
before = canary()
end = time.time() + a.seconds
threads = [threading.Thread(target=client, args=(i, end)) for i in range(a.clients)]
[t.start() for t in threads]
samples = []
while time.time() < end:
    time.sleep(min(5, max(0.1, end - time.time())))
    samples.append(memory())
    if len(samples) % 6 == 0:
        print(f"{len(samples) * 5:4d}s  private {samples[-1][0]} MB  device {samples[-1][1]} MB  {dict(sorted(counts.items()))}  problems {len(problems)}", flush=True)
[t.join() for t in threads]
time.sleep(1)
m = metrics()
if canary() != before:
    problems.append("greedy output changed after the load")
if m["llm_requests_running"] or m["llm_requests_waiting"]:
    problems.append(f"requests left behind: {m['llm_requests_running']} running, {m['llm_requests_waiting']} waiting")
if m["llm_kv_blocks_used"] > m["llm_prefix_cache_blocks"]:
    problems.append(f"KV blocks left behind: {m['llm_kv_blocks_used']} used, {m['llm_prefix_cache_blocks']} of them cached prefixes")
third = max(1, len(samples) // 3)
for name, i in (("private", 0), ("device", 1)):
    mid, late = max(s[i] for s in samples[third:2 * third] or samples), max(s[i] for s in samples[2 * third:] or samples)
    print(f"{name} memory peak: middle third {mid} MB, last third {late} MB")
    if late > mid * 1.05 + 32:
        problems.append(f"{name} memory grows: {mid} -> {late} MB")
print("requests:", dict(sorted(counts.items())), " tokens:", int(m["llm_tokens_generated_total"]), " engine errors:", int(m["llm_errors_total"]))
print("\n".join(sorted(set(problems))[:20]) if problems else "PASS")
raise SystemExit(bool(problems))
