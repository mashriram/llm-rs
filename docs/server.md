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

Not supported yet: `logprobs`, `logit_bias`, `n` above 1, and frequency or presence penalties. A
request that asks for one of these gets status 400. It is not ignored.

## Answers in a fixed form

A request can say what the answer has to look like. Text that breaks the rule is
ruled out while the model writes, so this works with every model on every kind of
hardware. Send one of these:

| Field | The answer is |
|---|---|
| `response_format: {"type": "json_schema", "json_schema": {"schema": …}}` | JSON that fits the schema |
| `response_format: {"type": "json_object"}` | Any JSON object |
| `guided_json`, `guided_regex`, `guided_choice`, `guided_grammar` | JSON for a schema, text a regular expression matches as a whole, one of a list, or text of a grammar (as in vLLM) |
| `structured_outputs: {"json": …}`, also `regex`, `choice`, `grammar` | The same, as newer vLLM versions name it |
| `json_schema`, `grammar` | A schema or a grammar (as in llama.cpp) |

```bash
curl http://127.0.0.1:8080/v1/chat/completions \
  -H "Authorization: Bearer your-secret" -H "Content-Type: application/json" -d '{
  "model": "local", "messages": [{"role": "user", "content": "Invent a person. Answer in JSON with name and age."}],
  "response_format": {"type": "json_schema", "json_schema": {"name": "person", "schema": {
    "type": "object", "required": ["name", "age"], "additionalProperties": false,
    "properties": {"name": {"type": "string"}, "age": {"type": "integer"}}}}}}'
```

- Say in the prompt what you want, too. The model does not see the rule.
- An answer that reaches `max_tokens` is cut off there and does not fit. Its
  `finish_reason` is `length`.
- A model that thinks does so freely first. The rule holds for the answer.
- Grammars are GBNF, with the first rule named `root`. In grammars whose rules
  contain themselves, the longest match wins where two parts meet.
- A rule can have 256 KB, a single expression in it 64 KB.
- A schema with a keyword that cannot be enforced gets status 400, as does a rule
  together with `tools`.
- On the command line: `llm run MODEL PROMPT --json-schema person.json`, or
  `--grammar-file list.gbnf`.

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

## Faster answers that repeat text

Answers often repeat their prompt or themselves: edited code, quotes, tables,
tool calls. The engine guesses the next tokens from such repeats and lets the
model check several in one step (speculative decoding by prompt lookup). A
guess counts only if the model says the same token.

- Printing a changed file again was 1.7 to 2.3 times as fast in our tests;
  text without repeats stays about as fast as before. The engine measures both
  kinds of step on your device and guesses only while that is faster.
- Several tokens at once are rounded a little differently from one, as they are
  in any batch. Where two words are about equally likely, the other one can win.
- Off for models with recurrent state (Mamba, RWKV, Qwen3.5), which cannot take
  a wrong guess back, and for answers in a fixed form.
- `--guess-tokens 0` turns it off. `/metrics` has `llm_guessed_tokens_total` and
  `llm_guessed_tokens_right_total`.

### With a small model that writes ahead

`--draft auto` also lets a much smaller model write the next tokens, which the large
one then checks in one step. This can help where nothing repeats. Off by default.

- `auto` looks among the models on this computer for one at most a third of the size
  with nearly the same tokens, and says in the log which it took. It downloads nothing:
  `llm pull` a small model of the same family first. `--draft MODEL` names one.
- For each step the engine uses what it measured to be fastest at that moment: no
  guesses, repeated text, or the small model. `/metrics` counts them as
  `llm_steps_total{guesses="none|repeats|draft"}`.
- It helps most where the large model is slow compared with the small one. On our
  GPU an unquantized 1.5B model with a 0.5B one wrote ordinary text 1.2 to 1.4 times
  as fast; a 4-bit 4B model with a 0.6B one gained nothing on such text.
- The small model takes memory of its own, and both reserve their whole context when
  they load. `auto` goes without one that does not fit; use `--context` to need less.
- Also with `llm run`, and in the page under *More load settings*.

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
