# Fine-tuned adapters as a flagship feature: plan

Status: step 1 (blends) done 2026-12-26, except the 4-bit cache check; the rest is
planned. The goal is one base model in memory
with many fine-tuned behaviours on top, loaded, combined, routed and replaced
while the server runs, on any model and any supported device.

## What works today

- Load and unload while serving: `--lora NAME=PATH`, `--lora-dir DIR`,
  `POST /v1/load_lora_adapter`, `POST /v1/unload_lora_adapter`.
- LoRA, rsLoRA, DoRA, AdaLoRA, VeRA, LoHa, LoKr, IA3, embedding LoRA, saved
  modules, and llama.cpp GGUF LoRA. Checked against PEFT 0.22.
- The web page lists the adapters in its model folders, loads one and uses it.
- Blends: weights per request (`"adapters": {"legal": 0.7, "french": 0.3}`),
  named blends (`/v1/adapters/blends`, `--blend`), `--adapter NAME=WEIGHT` for
  `llm run` and `llm chat`, and weights in the page. All methods blend with each
  other.
- One batch mixes requests that use different adapters or none. The prefix
  cache keeps them apart, and tensor-parallel ranks each hold their share.

## What is missing

| Gap | Effect today |
|---|---|
| Captured CUDA graphs, merged matmuls and the Vulkan program carry base weights only | Every step with an adapter takes the slower path |
| Each adapter in a batch runs its own kernels, layer by layer | Cost grows with the number of different adapters in the batch |
| Every loaded adapter stays in device memory, in F32 | No way to keep hundreds ready |
| A name cannot be replaced, only unloaded and loaded again | A gap in service on every new fine-tune |
| An adapter must be loaded by a call before a request can name it | SLMAAS has to call `/v1/load_lora_adapter` first |
| OFT, BOFT and other orthogonal methods, and prompt, prefix and P-tuning are not supported | Refused with the reason |
| Adapters are not counted in the memory budget or reported | They can exhaust memory; no visibility |

## The idea: one gated bank per layer

Each layer keeps a *bank*: the `A` rows and `B` columns of all resident
adapters stacked together, scales included. A *gate* gives each adapter's
weight for each row of the batch:

    y = W x + B_bank · ( gate ⊙ (A_bank · x) )

Every case is this one formula with a different gate:

| Use | Gate row |
|---|---|
| Base model | all zeros |
| One adapter per request (today) | a single 1 |
| Fixed blend, e.g. 0.7 legal + 0.3 French | those weights |
| Routed per request | weights chosen from the prompt |
| Mixture of adapters | weights computed per token and per layer |

The gate is ordinary input data and the bank has a fixed shape, so a captured
graph can include both. Loading an adapter then writes into a bank slot instead
of rebuilding graphs, and a batch with many adapters costs one pair of
multiplies.

**Methods that are not low rank.** A blend is defined as the base output plus
the weighted sum of each adapter's *change* to that output, always measured from
the unadapted output. (PEFT chains several active DoRA or IA3 adapters instead, so
its result depends on their order; for LoRA the two are the same.) LoRA, rsLoRA,
AdaLoRA and VeRA fit the bank exactly. DoRA, LoHa, LoKr, IA3 and replaced layers
keep today's path, with the same definition of a blend. Where a method cannot
follow that definition, the request is refused with the reason. It is never
approximated silently.

## Steps, in order

Each step is useful on its own and ends with a commit.

### 1. Blends

- `BatchInput.adapters` carries a list of `(adapter, weight)` per sequence
  instead of one id.
- Named blends: `POST /v1/adapters/blends` with
  `{"name": "legal-fr", "parts": {"legal": 0.7, "french": 0.3}}`. The blend then
  appears in `/v1/models` and is chosen through `model` like any adapter.
- A single request can also pass its own weights in an `adapters` field.
- The prefix cache keys on the full list with its weights.
- *Done when:* a one-part blend with weight 1 equals the adapter alone; a LoRA
  blend equals a checkpoint merged with the same weights; and it matches PEFT's
  own result for several active LoRAs.

### 1b. The remaining PEFT methods, and loading on demand

- OFT, BOFT and other orthogonal methods as changes to the output; prompt,
  prefix and P-tuning as learned rows in the prompt or KV cache. Each is
  checked against PEFT before it is accepted.
- A request that names an adapter in a `--lora-dir` which is not loaded yet
  loads it, when the server was started with that allowed.

### 2. The bank, at full speed

- Bank and gate for low-rank adapters, on CPU, CUDA, Metal and under tensor
  parallelism. The Vulkan program follows, or refuses adapters clearly.
- Captured decode graphs include bank and gate. Merged q/k/v layers take
  merged banks.
- Bank slots are sized by total rank and grow in steps. Growing re-captures
  graphs once.
- *Done when:* results equal step 1, and decode with one rank-16 adapter runs at
  90% or more of base speed at 1, 8 and 32 requests. This target is a goal, not
  a measurement; today's cost gets measured first.

### 3. Hundreds of adapters

- Three levels: device bank, host RAM, disk. The least recently used unpinned
  adapter leaves the bank first.
- The scheduler groups waiting requests by adapter so slots are not swapped
  back and forth, with a waiting limit so rare adapters are not starved.
- Banks use the compute dtype where a check at load shows it is accurate enough.
- Adapter memory is part of the same budget as weights and KV cache, with a
  clear error when it does not fit.
- *Done when:* 200 adapters are served on the 8 GB GPU with fixed device
  memory, and a soak test with random loads, unloads and cancelled requests
  shows no leak and no wrong adapter.

### 4. Replace without downtime

- Names point to versions: `support@3`. A new version loads beside the old one,
  gets a trial request, then takes over the name in one step.
- Running requests finish on the version they started with; the old one is freed
  after the last. Rollback is the same switch in reverse.
- Traffic splits, e.g. 90% `support@3` and 10% `support@4`, with the version
  recorded in each response. SLMAAS A/B tests use this.
- Optional signature or checksum check. Loading stays limited to `--lora-dir`,
  and admin endpoints get their own key.

### 5. Routing: a real mixture of adapters

Weights per request come first; mixing per token is the last part of this plan.

1. **By rule:** the request, API key or system prompt picks a blend.
2. **By prompt:** a small classifier over the base model's own hidden state picks
   weights once per request. It is trained from each adapter's example prompts.
3. **By token:** a small gate per layer computes weights from the hidden state,
   as in the X-LoRA and LoRA-mixture family. The gate ships as a file next to
   the adapters and is trained in SLMAAS.

- Every router can choose the base model. When unsure, it does.
- The chosen weights are returned on request and exported as metrics.
- The published methods must be read before 5.3 is built, to settle the gate
  format; that has not been done yet.
- *Done when:* on held-out tasks the mixture scores at least as well as the best
  single adapter overall. If not, we ship 5.1 and 5.2 only.

### 6. Fold into the base

- `llm merge`: write a blend into a new safetensors or GGUF model for fixed
  deployments, with a before/after comparison of predictions.

## Adapters and the 4-bit cache

The 4-bit cache stores keys relative to the base model's mean key. An adapter
that moves the keys far from it is stored less exactly: on tiny random test
models with strong random adapters, 4-bit results differed from the merged model
by 2.8% on average and 28% at worst, against 0.8% and 2% with the exact cache.
int8 was as good as exact. So loading an adapter must run the same check as
loading a model, and report or refuse 4-bit when the change is too large. This
is part of step 1.

## Two rules to keep

- **A conversation cannot change adapter for free.** Its KV cache was computed
  with the old one. Changing adapter or fixed weights recomputes the prompt; it
  never reuses the wrong cache.
- **A blend is not automatically good.** Separately trained adapters can
  interfere. SLMAAS must score a blend against its parts before promoting it.

## Link to SLMAAS

One base model per GPU, one adapter per customer or task:

    feedback -> training data -> new adapter version -> automatic scoring
    -> approval by a bigger model -> 10% traffic -> full traffic or rollback

The engine provides steps 1-5 as API calls. SLMAAS owns the training, scoring and
approval. This also makes "improve on each response" affordable: a new version is
a small file, not a new model.

## Metrics

Per adapter: requests, tokens, first-token time, active version, and where it is
held (device, host, disk). Overall: bank memory, swaps, load time, router
choices. All on the Prometheus endpoint and in the dashboard.

## Position in the queue

After the current work (long context, the open speed and stability items, push),
steps 1 and 2 come next to the metrics endpoint. Steps 3 and 4 come before the
SLMAAS engine, which depends on them. Step 5.3 comes with SLMAAS, because the
gate has to be trained there.
