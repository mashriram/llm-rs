# Server and API

```bash
LLM_API_KEY=your-secret llm serve MODEL --port 8080
```

Any app that speaks the OpenAI API can use it: set the base URL to
`http://127.0.0.1:8080/v1` and the key to your secret. To let other computers
connect, add `--host 0.0.0.0` and always set a key. The connection itself is not
encrypted; put a proxy with HTTPS in front of it on a network you do not trust.

## Ask it something

```bash
curl http://127.0.0.1:8080/v1/chat/completions \
  -H "Authorization: Bearer your-secret" \
  -H "Content-Type: application/json" \
  -d '{"model": "MODEL", "messages": [{"role": "user", "content": "Hello"}], "stream": true}'
```

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8080/v1", api_key="your-secret")
answer = client.chat.completions.create(
    model=client.models.list().data[0].id,
    messages=[{"role": "user", "content": "Hello"}],
)
print(answer.choices[0].message.content)
```

## Addresses

| Address | What it does |
|---|---|
| `POST /v1/chat/completions` | Chat, with or without streaming |
| `GET /v1/models` | The model and its adapters |
| `POST /v1/load_lora_adapter`, `/v1/unload_lora_adapter` | [Adapters](adapters.md) while running |
| `GET`, `POST /v1/adapters/blends` | Named blends of adapters |
| `GET /health`, `/ready` | 200 when it works, 503 with the reason when it does not |
| `GET /metrics` | Numbers for Prometheus |
| `GET /dashboard` | The same numbers live in a browser |

## Fields of a chat request

`messages`, `stream`, `temperature`, `top_p`, `top_k`, `repetition_penalty`,
`max_tokens` or `max_completion_tokens`, `stop`, `ignore_eos`, `tools`,
`tool_choice` (`auto` or `none`) and `adapters`. Message content can hold `text`,
`image_url` and `input_audio` parts. What a model thought comes back as
`reasoning_content`; `"chat_template_kwargs": {"enable_thinking": false}` switches
thinking off for models that allow it.

Not supported yet: structured output (`response_format`, `guided_json` and the
like), `logprobs`, `logit_bias`, `n` above 1, and frequency or presence penalties. A
request that asks for one of these gets status 400. It is not ignored.

## Limits

| Option | Default | Meaning |
|---|---|---|
| `--context` | from the block pool | Tokens of context for all running requests together |
| `--max-tokens-limit` | 4096 | Longest answer a request may ask for |
| `--max-waiting` | 1024 | Requests that may wait; more get status 429 |
| `--request-timeout-secs` | 300 | Longest time for one request |
| `--max-body-bytes` | 8 MB | Largest request, pictures included |

Running requests share the context. When it is full, the request that started last is
paused and goes on by itself when there is room: its answer takes longer but is
complete. `/metrics` counts this as `llm_request_pauses_total`; if it grows steadily,
raise `--context`. An answer ends early only when it alone fills the whole context.

## Watch it

Open `/dashboard` in a browser, or run `llm dashboard --url http://HOST:PORT`.
Prometheus reads `/metrics`:

```yaml
scrape_configs:
  - job_name: llm-rs
    authorization: { credentials: your-secret }
    static_configs: [{ targets: ["127.0.0.1:8080"] }]
```

Useful numbers: `llm_tokens_generated_total`, `llm_requests_running`,
`llm_requests_waiting`, `llm_time_to_first_token_seconds`, `llm_kv_blocks_used`,
`llm_device_memory_used_bytes` and `llm_errors_total`.
