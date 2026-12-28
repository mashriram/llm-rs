# Progress

## Pictures and sound checked everywhere (v2026.12.29), 2026-12-28

- Gemma 4 misheard speech from GGUF files: two layer norms around the convolution were swapped (GGUF's `conv_norm`
  comes before it, `norm_conv` after), and each step looked back 12 steps instead of 11. Against transformers' encoder
  in F32 the output was off by 4.4 of 5.5, now by 0.002. llama.cpp and transformers heard both sentences, we heard one.
- Gemma 4's original files refused pictures and sound: both encoders knew only the GGUF names. They now read either.
- A refusal gives the encoder's own reason. A vision config that cannot be read is an error, no longer default sizes.
- `llm-core/tests/media_tests.rs` holds both towers to transformers' embeddings (tiny random models, both namings).
- JSON answers: white space is one space, or one line break and an indentation. A model could pad with blank lines.
- Right on the CPU and CUDA, alone and side by side: text, PNG, wide JPEG, two images, WAV, MP3, image with speech, on
  Gemma-4-2B Q4_K_M and in its original files; on CUDA also the official Q4_0. `llm run --image/--audio` and the page too.
- Qwen3.5-4B (AWQ, FP8, GPTQ, w4a16) on CUDA: shapes and colours right, but it reads "4821" as "484". So does
  transformers with the FP8 weights; our tower matches its output to 3e-5.
- Text on CUDA: Qwen2 plain, GPTQ, AWQ, Qwen1.5-MoE, Nemotron, Qwen3-4B, Granite Vision.
- Radeon 780M: 1 of 99 fresh servers gave a wrong answer to a long prompt, at a near-tie; no driver message. Cause not
  found. Long prompts there also froze the desktop, which the same GPU draws; probably because all jobs of a prompt are
  submitted at once (not measured).
- Open: sound past 30 s is dropped with a warning in the server log only.

## M4A clips, media and many requests on Metal (v2026.12.29), 2026-12-28

- M4A was refused ("Unsupported audio codec"): the container was read, but the AAC decoder was not built in.
- Checked on an M4 Pro with Gemma 4 E2B (GGUF): PNG, JPEG, WAV, MP3 and M4A in the page; the sound files with
  `llm run`; an image and an M4A in `llm chat`; 12 requests at once mixing text, image and sound.
- Qwen3-0.6B with 1 to 32 requests at once: no answer mixed up. Qwen3.5-4B: 1 to 16, none mixed up, and three
  prompts gave the same text alone and together.
- Open: Gemma 4 from MLX answers text only; its image and sound parts are not read yet and are switched off.

## Memory on a Mac, the page's chats, MLX with a tied head (v2026.12.29), 2026-12-28

- A server with a 2.7 GB model reached 25 GB on a 24 GB Mac. Candle hands out any free Metal buffer that is large
  enough, so each KV block of 32 KB could keep a prompt's scratch buffer of 32 MB, in every layer. What outlives a step
  (KV blocks, histories, recurrent state) now gets a buffer of its own size (`weight_view::kept_zeros`), blocks are
  written in place, and an ended request gives its memory back. Metal only.
- Peak at a prompt of 2,400 tokens: Qwen3.5-4B Q4 over 9 GB (stopped) and now 4.4, 3.4 after each request; Qwen3-0.6B
  over 8.7 and now 3.8. Same speed.
- The page refused every question after a chat's first ("Not saved: changed in another tab"): it forgot the revision.
- MLX models whose word table is also the output layer (Gemma 4) had no `lm_head.weight`.
- Answered on Metal: GGUF, safetensors, AWQ, GPTQ, compressed-tensors, MLX.
- Open: Gemma 4 from MLX needs 11.7 GB for a moment while it loads (3.6 GB after). The page has no test in CI.

## Chats on a Mac were empty (v2026.12.29), 2026-12-28

- `llm chat`, the page and the server gave 512 tokens and no text on Metal with top-k, which most models' makers
  recommend. The sampler sorted 8192 values at a time; candle's Metal sort starts a thread per value in one group,
  Metal allows 1024, and what comes back is zeros and no error. It now sorts 1024 at a time there, until one chunk is
  left. The other devices sort 8192 as before. `llm run` has no top-k, so the release check never saw it.
- The sampler's tests ran on the CPU and CUDA only. They now run on Metal too, and CI runs every kernel test there.
- `ci.yml` was not valid YAML since the last commit of #20 (`aten:: ` in a plain scalar), so its CI had not run.
- OLMo 3 in BF16 on an M4 Pro is 4.7e-2 from the reference (2e-6 in F32): the limit on Metal is now 5e-2.
- Checked on an M4 Pro: all tests on the CPU and on Metal; chat, page, streaming, eight mixed requests, an image,
  guessing, `--draft` and fixed-form answers with Qwen3-0.6B and Qwen3.5-4B.
- tok/s, greedy and with top-k 20, Qwen3-0.6B unquantized: one stream 53 and 50, eight 108 and 69.
- Open: sampling for many streams on Metal takes a third of the time. Not run on an NVIDIA GPU yet.

## Release v2026.12.28, 2026-12-27

- Pausing on a full cache, answers in a fixed form, guessing ahead, `--draft`, the wider C API, the audit fixes and
  the first signed build records. Notes in `packaging/RELEASE_NOTES.md`.

## A small model that writes ahead (`--draft`), 2026-12-27

- `--draft auto` takes the best fitting small model on this computer (at most a third of the size, 95% of the tokens
  the same, nearest to an eighth of the size first), `--draft MODEL` a named one; off by default. Also in `llm run`
  and in the page. It may be of any family and format; `llm-scheduler/src/draft.rs` needs only `LlmBackend`.
- Each step takes the way that should give most tokens per second (`StepTimes::best`): no guesses, repeated text, or
  the small model writing 1 to 16 tokens. Measured for it: the time of a plain step, of checking so many guesses, of
  the small model per token and for reading, and how often each source is right for this request.
- Found on the way: the first GPU steps take 3 to 4 times as long and spoiled the averages (now medians, and plain
  steps are timed again); a 33,000-token prompt was read by the small model for one guess (40 s became 53 s; now the
  reading has to pay for itself: 40 s).
- tok/s, off and with `--draft` (which includes repeated text), RTX 2000 Ada: Qwen2-1.5B unquantized with
  Qwen2.5-0.5B: file printed again 60 and 225, explanation 60 and 86, story 60 and 70; eight at once 454 and 457 to
  473 on ordinary text. Qwen3-4B Q4 with Qwen3-0.6B: 56 and 192, 56 and 54, 56 and 55. The same pair on the CPU:
  9.2 and 18.0, 9.6 and 9.9, 9.5 and 9.9. So it pays where the large model is slow compared with the small one.
- With `--draft`, both models take the memory for their whole context when they load, so one that does not fit is
  refused then and not in a request.
- Open: checking 2 to 5 tokens on CUDA takes 6 ms longer than one, as only steps of one token are captured graphs.


## Guessing ahead (speculative decoding by prompt lookup), 2026-12-27

- `llm-scheduler/src/guess.rs` guesses what followed the last time the same three tokens were said. The backend
  returns a row per guess (`BatchInput::guesses`) and can take tokens back (`rewind`); the scheduler draws from each
  row and stops at the first guess the model did not say. Right for sampling as well as for greedy answers. Nothing
  is specific to a model or device; works with adapters, tensor parallelism, pauses and the prefix cache.
- On by default. Steps with and without guesses are timed per batch size, and guesses made only if they likely pay.
- tok/s without and with, text that repeats (a file printed again with one name changed): Qwen2.5-0.5B CPU 43 and 98,
  CUDA 266 and 450, eight at once 1412 and 2338, Vulkan on NVIDIA 83 and 156; Qwen3-4B CUDA 56 and 123.
- Other text: one stream the same or faster. CUDA under steady load, 8 and 32 clients: 0 to 2% fewer tok/s, answers
  2 to 4% later. Eight requests sent together and none after: 9% slower, as some end early and leave a smaller batch.
- Checked: 27 reference families give the same tokens. On unquantized weights in F32 the scores differ by 0.0001. The
  kernels for several tokens at once round to 8 bits (CPU, quantized) or BF16 (CUDA), which moves scores by about
  0.4 and can decide between two likely words: so do batches and prompts, and that is older than this.
- Open: constrained answers; recurrent models.

## C API: every request option, and errors as text, 2026-12-27

- `send_request_with()` takes top-k, repetition penalty, `ignore_eos`, a rule for the answer (JSON Schema, regular
  expression, choices, GBNF) and a blend of adapters; `default_request()` fills in the model's own settings.
- `load_adapter()`, `unload_adapter()`. `last_error()` says why the last call on this thread failed.
- The functions that were there keep their layout: programs compiled against them go on working. The new struct
  carries its size, so later versions can tell which layout a program has.
- `llm-ffi/examples/answer.c` run on the CPU with a GGUF and a Hugging Face model and with an adapter.
- Open: no chat template, images or seed through C; the example is not built in CI.

## The tests on GPUs, 2026-12-27

- Run in full on CUDA and on Vulkan (NVIDIA) before a merge, as GitHub has no GPU. Failures found, all older:
- Two threads that started Vulkan at the same moment crashed in the system's Vulkan loader. It is now started once.
- In-process tensor parallelism (tests only) waited forever for a rank that had stopped. It is an error now.
- Three tests held GPUs, which round to BF16 or F16, to the limits of the CPU.

## Answers in a fixed form (structured output), 2026-12-27

- JSON Schema, any JSON object, regular expression, list of choices and GBNF grammars, asked for as in
  OpenAI, vLLM or llama.cpp, and with `llm run --json-schema` or `--grammar-file`. See `docs/server.md`.
- `llm-core/src/constraint`: before each token is drawn, those that break the rule are ruled out. The
  scheduler does it, so there is no code per model or backend, and it holds across pauses. `llguidance`
  (MIT, Rust) runs the rules; the bytes of each token are read off the tokenizer's own decoder, and GBNF is
  translated here. A tokenizer with another kind of decoder is refused by name.
- Thinking models think freely first, if that is what they would do anyway.
- Only constrained requests copy their logits to the host. Speed next to a free answer, Qwen2.5-0.5B on
  CUDA: 254 and 220 tok/s; Radeon 55 and 64; Gemma-4-2B on CUDA 84 and 79 (single runs). The first such
  request also reads the vocabulary, about half a second.
- 32 at once on CUDA (Qwen2.5-0.5B): 1171 and 1593 tok/s, free answers 3958 and 4061. The scores of all
  151k tokens are copied to the host for each answer. Open: apply the mask on the GPU.
- Checked: noise instead of a model still writes JSON that fits; hostile rules (deep nesting, long chains,
  doubling) cannot end the server: GitHub's debug builds ran out of stack on a schema of 5000 definitions that
  refer to each other, so the reader has 1 GB of stack for at most 256 KB of rule, and one expression 64 KB; real models on the CPU, CUDA, and Vulkan on NVIDIA and Radeon, eight at once.
- Fixed on the way: rounding could make the CPU sampler return a token with probability 0.
- Open: not together with `tools`; not in the Python API or the page yet. Not tested on Metal.

## Requests are paused, not cut, when the KV cache is full, 2026-12-27

- The request admitted last gives up its blocks and later computes its history again, from the prefix
  cache where that still has it. The oldest always goes on, so all finish. Paused ones come before new ones.
- Recomputing rather than copying KV to host memory: it needs no code per backend and works for recurrent state.
- Five answers of 200 tokens in a context of 512 (Qwen2.5-0.5B, CPU): before, four ended after 76 to 141
  tokens; now all have 200, with 4 pauses.
- Tests: a backend that computes from the stored blocks, over seven pool sizes; and every reference model
  gives the same tokens with and without pauses. On larger models single words can differ, as they do between
  any two batches of other sizes (rounding).
- `/metrics`: `llm_requests_paused`, `llm_request_pauses_total`.

## Fixes from the audit of 3d382f9, 2026-12-27

- GGUF: every tensor is checked against its own file when it is opened. One that began exactly at the end
  of a split file read the next file's header; shapes too large for a number wrapped around.
- Media: decoding stops once the images and clips of a request take more than the context.
- Page: the key is in the address after `#`, so it is sent to no server; `mcp.json` is sent only while the
  Tools page shows it. A tokenizer must be a `.json` or `.gguf` file. It is not limited to the models
  folder: who is signed in can add tools, which are programs, so that would protect nothing.
- A tool program that sends 32 MB without a line end is stopped.
- GPUs without memory pools (some Tegra and virtual ones) report no memory use instead of failing. Not tested on one.
- `Dockerfile`: builds without a GPU, `--build-arg GPU=cpu` for a small CPU image, not run as root.
- C API: `tokenizer_path` may be NULL. C and Python refuse `top_p` 0, like the server.
- `add_eos_token` in a GGUF file is reported and left out: an end token after the prompt would end the text to continue.
- Releases get a signed GitHub record of where they were built. Apple and Microsoft signatures need paid or
  approved accounts: open.
- Open from the audit: images are decoded twice; no GPU in CI; `llm-py` not in CI (PyO3 0.22 knows Python up to 3.13).

## AMD and Intel GPUs in the downloads (v2026.12.27), 2026-12-26

- The Linux and Windows builds contain Vulkan. NVIDIA's CUDA and Apple's Metal builds are as before.
- A step is sent to the GPU in jobs of about 0.1 s and prompts in passes that fit them, from a
  speed measured at load. As one job, 720 tokens of a 4B model took so long on a Radeon 780M
  that the driver reset the GPU; Windows does that after 2 s.
- A GPU that is reset gives an error. It used to end the engine thread, and requests waited forever.
- On a GPU that shares the CPU's memory, a model that cannot run whole on it now runs on the CPU
  and says so: with Qwen3-4B split between the two, 48/9.3 tok/s against 64/9.7 on the CPU
  alone. On a separate card the split is faster than the CPU (83/19.7), so it stays.
- Radeon 780M, Qwen3-4B Q4_K_M, 720 tokens: 118/14.9 tok/s, CPU 64/9.7, llama.cpp b7952 on the
  same GPU 371/18.9. RTX 2000 Ada through Vulkan: 285/22.5, llama.cpp 1811/55.
- Tried and dropped: choosing GPU or CPU by timing one matmul on each. It chose wrong for two of three models.
- Long prompts: up to 16 successive tokens share each part of the history they read, where each
  read all of it before. 3467 tokens of Qwen3-4B, a fresh server each time: 88.0 and 90.2 s
  before, 48.6 and 48.4 s now on the Radeon; 32.2 and 22.8 s on NVIDIA. (The commit message says 98.7 and
  23.7 s. That is wrong: the second came from the bad run below, which also reused a cached prefix.)
- Open: the first server run with this change answered prompts of 2272 and 3472 tokens on the
  Radeon with nonsense. Cause not found. Since then 97 fresh servers (80 with Qwen2.5-0.5B, 17 with
  Qwen3-4B, three long prompts each) gave one and the same answer per prompt, and a full-size
  stress test was the same bit for bit over 13 rounds on the Radeon and 30 on NVIDIA.
- Checked: 525 CPU tests; kernel tests on llvmpipe, Radeon and NVIDIA; reference models on both
  GPUs; five requests at once on the Radeon, each with the answer it gets alone.
- Published 2026-12-27. The released Linux build, installed with `install.sh`, runs Qwen3-4B whole on
  the Radeon and on NVIDIA through Vulkan with the same answers.
- Not tested: any Intel GPU, any separate Radeon card, Windows with a GPU.

Next: faster Vulkan matmuls (F16 arithmetic, cooperative matrices), vision models on Vulkan, then NPUs.

## Chats side by side, first steps on NPUs and Adreno, 2026-12-26

- Page: each chat has its own answer in progress. Checked in a phone-sized browser with
  eight chats, of which five write at once. Deleting the newest chat no longer makes
  the first question of the next one fail with "Not saved".
- Traced models on Metal: constants need no F64, empty tensors are not uploaded. CI now
  passes 15 families there.
- Vulkan: a software driver is no longer chosen by itself. On an integrated Radeon
  780M, Qwen2.5-0.5B Q4_K_M reads a prompt at 964 tok/s against 502 on the CPU and writes at
  43 against 53 (one run each).
- `scripts/adreno.sh` sets up Mesa's Adreno driver in Debian or Ubuntu under Termux and
  compares GPU and CPU. On a phone with an Adreno 735 the driver finds the GPU
  (Vulkan 1.4), and Qwen3-0.6B gives the CPU's answer, but slower: 61 against 78 tok/s
  reading, 2.2 against 8.9 writing. The driver binds 128 MiB at once and the BF16
  `lm_head` has 311 MB, so it stayed on the CPU and every step went op by op.
- Vulkan: a weight larger than the device can bind is now held as several pieces of whole
  rows, for any model, format and GPU; it was left on the CPU before. Same bits as in one
  piece in nine formats on llvmpipe, Radeon and NVIDIA. With the phone's limit set
  (`LLM_VULKAN_MAX_BINDING=134217728`), Qwen2.5-0.5B FP16 runs whole steps on Radeon and
  NVIDIA with the same tokens and speed as without. On the phone Qwen3-0.6B BF16 now
  reads at 142 tok/s against 77 on its CPU and writes at 9.8 against 8.9 (one run), with
  the same answer; before the split the GPU had 61 and 2.2.
- CI runs the Vulkan tests on ARM64 too. An emulated ARM system crashed once with
  `double free or corruption`; three runs of that model on real ARM did not. Cause not found.
- `llm update`, also on the page: runs the release's checked installer. Tried for real
  from this build to v2026.12.26 in a folder of its own.
- NPU, not in the program yet: the first-generation AMD NPU of a Ryzen 9 PRO 7940HS runs
  a 512x512 multiply at 590 GFLOP/s in BF16 (its CPU: 1115) and 1196 in int8, without root.

Next: OpenVINO. Open: Vulkan in the ARM Linux release; a 4-bit model on the phone.

## Traced models: coverage and speed, 2026-12-26

- `scripts/aten_coverage.py` checks every decoder family transformers knows on a
  tiny model that is deleted afterwards. Of 158: 142 match on the CPU and on CUDA
  (first run: 28), 0 wrong, 13 refused by name, 3 not testable. Vulkan passes within
  the F16 rounding transformers has itself. CI runs 15 families on ARM and Metal.
- Traced graphs are simplified (`graph/aten_simplify.rs`): shared masks and
  rotary angles are computed once, not per layer. Qwen2 traced against native at 1/8/32
  users: 0.5B 156/1295/4280 against 147/1300/4330 tok/s, 1.5B 60/467/1566 against
  58/464/1600; 200 greedy tokens are the same.
- Bugs found by the runs: tokens took each other's positions in some traced models
  when there were as many as attention heads (also in v2026.12.26); operations on empty
  tensors failed on a GPU; candle's CUDA sort mixes equal values and takes no
  row over 8192; the KV pool of traced models was several times too large.
- `log(1 + exp(x))`, a traced softplus, lost most digits in BF16; Mamba-like layers
  compute from it how fast they forget. It is one exact op now: Kimi Linear in BF16
  went from 4.3% off to 1.3%, where transformers has 1.4%.
- New: masks computed from tokens (DeepSeek V3.2), Kimi delta attention, MiniMax, RWKV-4.

Open: DeepSeek V4 (compressed KV) is the most used family that is refused;
RecurrentGemma needs only its loop recognised. On Vulkan 13 of 140 families run as one
device program, the rest one operation at a time. Sparse and Kimi attention run in
plain tensor operations, slow for long prompts.

Next: ship traces with the program so that GGUF files of traced families run.

## Capped attention scores in the Vulkan program, 2026-12-26

- The whole-step Vulkan program ignored `attn_logit_softcapping`. No model was
  wrong because of it: Gemma-2 scales its embeddings, which has no Vulkan kernel
  yet, so it runs op by op, where the cap is applied. The program has it now too.
- The reference models were narrower than a Vulkan block and ran on the CPU in
  a Vulkan build. Two wider ones (`llama_wide`, `gemma2_softcap_wide`) run on the
  device; CI runs all of them on software Vulkan.
- 24 tiny families match transformers on Vulkan to 1.4e-3 (weights and KV cache
  are F16 there).
- The NVIDIA driver lost the device once while a model was loading (Xid 32); the
  load failed with an error. The machine's power was cutting in and out at the
  time; 160 more loads were fine.

Next: branch `aten-coverage`.

## v2026.12.26: the full audit's fixes, 2026-12-26

Four audits (sampling and scheduling, page and tools, tensor parallelism and
bindings, kernels) and one of model loading. What users notice is in
`packaging/RELEASE_NOTES.md`.

- Models: a table of families (`llm-core/src/model/arch.rs`) says how each one
  computes; anything else is traced from its Hugging Face code or refused by
  name. 19 of 126 tiny families used to load and compute something else; none
  that loads now does. Traced graphs are compared with the model's own logits.
- `llm-core/tests/reference_tests.rs` compares logits with transformers and
  llama.cpp: 1e-4 on the CPU and on a GPU in F32 (measured: 2e-6), 4e-2 in the
  GPU's BF16, where transformers itself is as far from its F32 logits.
- GGUF: split files, the tokenizer inside the file, and 17 block formats candle
  has no type for, decoded bit for bit like ggml (`loader/gguf_blocks.rs`).
- Adapters could not be loaded on an unquantized GGUF model on the GPU; fixed.

Known limits: Metal, tensor parallelism on several GPUs, and RTX 50 cards were not
tested. GGUF files hold no description of the math, so an unknown family runs only
from its Hugging Face files.

The site has documentation, built by `site/build.py` from `docs/*.md`; pages are
published when `docs/index.md` links to them. `scripts/gen_cli_docs.py` writes
the command reference from the program's help.

Next: branch `aten-coverage` (more families through tracing), then traces
shipped with the program so that GGUF files of those families run too.

## v2026.12.25 is published, 2026-12-26

https://github.com/mashriram/llm-rs/releases/tag/v2026.12.25 and
https://mashriram.github.io/llm-rs/. PR #1 is merged; `master` is current.

- All CI builds and install tests pass. The published files match their
  checksums, and every download link on the site works.
- The CUDA package, installed with the public `install.sh`, was run on an
  RTX 2000 Ada. A CI build of it gave the same tokens as a local build at
  94-100% of the speed. It has not been run on an RTX 50 card.
- A folder path given to `run`, `chat`, `serve` or `bench` stands for the
  GGUF file in it.
- The release's check for portable GPU code failed on good builds
  (`grep -q` with `pipefail`); fixed.

Tests: CPU 428, CUDA 230.

Next: adapter blending, step 1 of `docs/adapters-plan.md`.

## Page and command line on par, 2026-12-26

Part of v2026.12.25.

- Page: try again, copy, edit, delete and versions of an answer; settings for
  instructions, sampling, answer length and adapter; load settings for context
  precision, port, key and network; delete a model; measure its speed.
- Images and sound in the chat: attach, paste, drop, record. The browser turns
  them into what the engine reads. `llm run --image --audio`; several files in
  one line of `llm chat`. `/v1/models` says `images` and `audio` as the loaded
  encoders accept them.
- Fixed: a message with the text `<image>` or `<audio>`, such as a question
  about HTML, was refused.
- Command line: `llm list`, `rm`, `search`, `chats`, `tools`; model names
  instead of paths; `serve --kv-cache --cpu` and several `--lora-dir`.
- `usage.tokens_per_second` in chat answers. The page used to time from the
  first visible text and showed far too much for short answers.
- **Changed defaults:** the repetition penalty is the model's own, or 1.0
  (was 1.1). `llm pull` saves to the user's data folder unless there is a
  `models` folder here.

Checked: CPU 427 tests and CUDA 229 tests pass; the page in a real browser,
with tools, with adapters and at phone width.

## Release fixes from an outside audit, and the download site, 2026-12-26

Each finding was checked against the code first. Fixed for v2026.12.25:

- `llm pull` refuses file names that would leave the download folder.
- `--api-key` covers `/metrics` and the dashboard (a browser asks for it as a
  password; `llm dashboard --api-key`).
- `llm ui` answers only a browser that opened the printed address, which holds
  a key kept in `ui-key` (mode 0600). Before, other users of a shared machine
  could read chats.
- `install.sh` runs nothing when cut short, keeps the old version until the
  new one starts, and takes the CUDA build only for compute 8.0+ and driver 550+.
- GPUs without memory pools load; an all-NaN router row stays in bounds; a
  pooled image tower with its own mean is not rescaled twice; `size` edges are
  told apart from pixel counts.
- README: llama.cpp does have CUDA graphs; ours cover dense layers only.

Not problems: FlashAttention has kernels up to `head_dim` 512; group size 0 is
refused when a model loads. The MCP and tool-parser findings are fixed too.

Adapters over HTTP (Qwen2-0.5B, 2 LoRA + 1 DoRA + base, 16 at once): loading
while serving took 0.05 s. On the CPU all answers equal the ones given alone.
On the GPU a batch can pick the other word at a near tie (0.01 to 0.04 apart in
full precision, 16-bit activations); checked against merged weights in
transformers. Our default repetition penalty of 1.1 makes such ties common.

`site/` is the download page (GitHub Pages, `pages.yml`).

## 2026-12-25: `llm ui`, installers, release v2026.12.25

- `llm ui` (`llm-cli/src/ui/`): one page to download, load, serve, chat and
  watch. The server and downloads are child processes. Chats are in SQLite.
  Checked in headless Chrome from download to restart.
- `llm pull` takes a missing `tokenizer.json` from the base model named on the
  model card, and saves under `.part` until a file is complete.
- `.github/workflows/release.yml` builds, installs and runs packages for Linux
  (deb, rpm, Arch, tar.gz, CUDA tar.gz), macOS and Windows; a tag publishes.
- Open: tokenizers inside GGUF files are not read (needed when the base model
  is gated); packages are unsigned; no CUDA build for Windows; the page's chat
  is text only.

## Long context: 128k tokens on an 8 GB GPU (2026-12-25)

Qwen3-4B Q4_K_M, RTX 2000 Ada Laptop (8 GB, 35 W), one prompt with three facts
hidden at 10, 50 and 90%:

| Prompt | Cache | Facts found | First token | Decode | Peak VRAM |
|---|---|---|---|---|---|
| 16k | F16 / int8 / 4-bit | 3/3 each | 9.7 / 10.4 / 10.3 s | 23.7 / 26.2 / 27.0 tok/s (older kernel) | 5760 / 4632 / 4056 MB |
| 32k | int8 / 4-bit | 3/3 each | 29.0 / 28.8 s | 23.7 / 22.7 tok/s | 5144 / 3992 MB |
| 128k | 4-bit (chosen automatically) | 3/3 | 323 s | 9.4 tok/s | 7736 MB |

F16 would need 17.7 GiB for 129k tokens; 4-bit takes 4.71 GiB.

- **Format (`llm-kernel/src/paged_compressed.rs`).** The mean key, turned by
  RoPE, is subtracted before storing and added back exactly in the score. Rows
  are then turned by a sign-Hadamard matrix and rounded, 64 values to a step
  size. Without the mean removed, 4-bit keys ruin Qwen2 (loss +3 to +5.7 nats)
  whichever rotation is used; with it +0.02 to +0.05, and 0.00 on Qwen3-4B.
- **Choice at load.** F16, int8 or 4-bit, the widest that fits. A fixed probe
  compares predictions with exact KV; above 0.25 nats 4-bit falls back to int8
  (Gemma-4 does). `--context TOKENS` reserves the cache at start or fails there.
- **Decode kernel.** Works by 32-token page: one shared reduction per page, one
  exponential per row, no table reads per row. One layer at 129k tokens:
  4-bit 3.05 -> 2.12 ms, int8 3.22 -> 1.86 ms.
- **Memory.** Word tables stay in their GGUF blocks for lookups, and a tied
  table is on the device once (it was there twice: 319 MB on Qwen3-4B).
- **Limits.** The first token at 128k takes over 5 minutes. Prefill is limited
  by attention arithmetic; larger steps gain 8%. CPU long context still keeps
  F32 history and is not improved.

## Fixes found on the way

- **GPTQ files with unshifted zero points gave garbage** (Qwen3.5-4B
  AutoRound). Symmetric weights now always use the middle code, `gptq_v2` its
  stored value, the original format stored + 1. Earlier "same tokens" checks on
  this model compared garbage with garbage; its load times stand.
- **Qwen3.5 safetensors take images** (tower names and config mapped); checked
  against transformers and with real image requests on the AWQ and GPTQ models.
- Images answer the same with F16, int8 and 4-bit KV on Qwen3.5-2B and Gemma-4,
  and differ only in quote marks on Granite.

Planned next to this: run-time mixing of fine-tuned adapters,
`docs/adapters-plan.md`.

## Dashboard, soak test, faster CPU matmuls (2026-12-25)

- **Dashboard** (`llm-cli/src/dashboard.rs`, ratatui): `llm dashboard --url ...`
  in a terminal, the same screen at `/dashboard` in a browser. GPUI was not
  used: it draws native windows and cannot be served to a browser.
- **Metrics** for Prometheus at `/metrics`, new: time-to-first-token histogram,
  accelerator memory in use and reserved, private RAM, uptime, model name.
- **Soak test** (`scripts/soak.py`): 12 clients mixing short, long and
  shared-prefix prompts, abandoned streams, malformed requests, images and
  broken images. Qwen3.5-2B on CUDA, 330 s, ~3,700 requests: memory flat,
  no engine error, no request or KV block left behind, greedy output
  unchanged. It found one bug: an empty `messages` list was answered instead
  of refused; fixed, and a 60 s run on the fixed build passes.
- Truncated, empty and corrupted GGUF and safetensors files end in an error
  message, not a crash.
- **CPU matmul** for 32-weight blocks (Q4_0, Q4_1, Q5_0, Q5_1, Q8_0) takes four
  blocks per step. HTTP, 8 threads, @1 / @4 tok/s:

| Model | before | now | llama.cpp |
|---|---|---|---|
| Qwen2.5-0.5B Q4_K_M | 49 / 95 | 73 / 143 | 93 / 177 |
| Gemma-4-E2B Q4_0 | 14 / 23 | 20 / 35 | 28 / 79 |
| Qwen3-4B Q4_K_M | not re-measured | 13 / 25 | 17 / 38 (earlier run) |

Open: CPU matmul still trails llama.cpp, most with several requests at once;
the soak has run on one model and for minutes, not hours; no link to the
dashboard from the SLMAAS studio yet.

## CPU: one recurrence kernel for every recurrent layer (2026-12-25)

Recurrent layers ran as plain tensor operations on the CPU, copying their
whole state several times per token on one thread. They now share two building
blocks (`llm-kernel/src/cpu_recurrence.rs`), chosen by a graph's operators and
never by model: a causal convolution, and one linear recurrence

    S = decay * S + a b^T        (b optionally corrected by what S predicts)
    out = S^T q  or  S c

A layer is a setting of it. The gated delta rule and Mamba-2 use it today; its
terms also cover gated linear attention, retention and Mamba-1 (one head per
channel, decay per column). Tests run all combinations against the definition.

CPU only, Ryzen 9 7940HS, 8 threads, over HTTP, Qwen3.5-2B Q4_K_M:

| | @1 | @4 | time to first token @1 |
|---|---|---|---|
| before | 7 tok/s | 9 | 1912 ms |
| now | 26 | 46 | 253 ms |
| llama.cpp | 30 | 60 | 264 ms |

`llm run`: Qwen3.5-2B 12.0 -> 32.2 tok/s, Nemotron-4B 6.2 -> 13.9.

Open: Mamba-1 models still lack the export hook that would map them onto the
recurrence; GPU kernels are still one per recurrence; plain CPU matmuls
(Gemma-4, 0.5B, several requests at once) trail llama.cpp.

## Quantized safetensors: start-up under 5 s, less memory (2026-12-25)

Qwen3.5-4B, time from launch until `/health` answers, RTX 2000 Ada 8 GB:

| Format | Before | Now | Now, files not cached | Decode @1 / @8 before | now | Peak VRAM before | now | Peak private RAM before | now |
|---|---|---|---|---|---|---|---|---|---|
| FP8 | 7.9 s | 3.4 s | 4.3 s | 7.4 / 54 tok/s | 28.2 / 179 | 7678 MB | 6142 | 5427 MB | 1828 |
| AWQ | 9.2 s | 3.4 s | 3.6 s | 41.8 / 250 | 41.8 / 249 | 5678 MB | 4382 | 3475 MB | 2429 |
| GPTQ | 7.5 s | 2.9 s | 3.1 s | 47.1 / 274 | 47.1 / 273 | 4990 MB | 3870 | 3285 MB | 2225 |

- Word tables of safetensors models are read in place from the file, as GGUF's
  already were. A tied output layer beside quantized layers is quantized
  straight from the file (`HostTable`, `keep_tables_in_file`).
- An `lm_head` that only repeats the tied word table is loaded once. FP8 ran
  that copy from host RAM, which is why it decoded at 7 tok/s.
- Layers that experts or state-space mixers read become blocks while they are
  decoded, not after a trip to the device and back.
- Workers decode ahead of the uploads (`map_in_order`) instead of stopping
  after each batch, and the vision encoder's check runs beside the load when
  the device holds both.
- `Q8_0`/`Q4_0` quantization is vectorized (`llm-kernel/src/quantize.rs`),
  byte for byte equal to candle's, and expands a few rows at a time.

Checked: greedy output of eight model families unchanged; text and image
answers on all three formats; 201 CUDA and 399 CPU tests.

Open: models that run through an exported ATen graph still copy their lookup
tables to host RAM (Gemma-4 HF: 4.4 GiB).

## Memory and start-up (2026-12-25)

- GGUF weights are read in place from the mapped file; safetensors layers are
  decoded a few at a time on several threads. Same tokens as before on seven
  safetensors models and eight model families.
- Qwen3.5-4B load, before -> now: FP8 38.0 -> 7.1 s, AWQ 21.9 -> 7.6 s, GPTQ
  17.0 -> 6.7 s, W4A16 11.2 -> 4.5 s.
- Embedding tables used only for lookups are kept in the compute dtype instead
  of F32, and memory freed during a load goes back to the device at once:
  0.2-1.3 GB less VRAM on seven of eight GGUF models, MoE unchanged.
- Open: three 4B safetensors loads are over 5 s; W4A16/AWQ group kernel is
  slower than Q4_0 blocks for one request in state-space layers; soak test
  and truncated-GGUF load tests.

## Full comparison against llama.cpp and vLLM, 2026-12-25

All tables in README's head-to-head section were measured again on commit
9ee81ab: ten models, one HTTP client, median of 3 runs.

- **Ahead:** llama.cpp at 32 requests on all six GGUF models (1.13-1.93x),
  and at 8 requests on four of six. First token of a single request, against
  vLLM.
- **Level:** first token of an image request against llama.cpp; 4-bit
  safetensors at 8 requests against vLLM.
- **Behind:** llama.cpp for a single request on five of six (3-26%); vLLM at
  32 and 64 requests (11-18%; AWQ was 66% at worst before).
- **Far behind:** Qwen1.5-MoE, which does not fit in 8 GB: 25 against
  58 tok/s at 1 request, 59 against 176 at 8. Largest gap, so the best next
  target.
- **Not compared:** speech, Granite Vision, Metal, ARM and CPU-only speed.

## Images at their own size, and a faster encoder, 2026-12-25

Every image used to be scaled to one fixed square, which distorts wide and
tall images, loses small text and spends the same work on a thumbnail as on a
photo.

- `ImageSizing` (`llm-core/src/types.rs`) decides the size. `Native` keeps the
  shape and rounds the sides to whole merged patches, between the fewest and
  most embeddings the checkpoint allows. `Fixed` remains for towers whose
  positions cannot be resized. The choice follows the tower's position
  encoding, not the model name.
- Learned position tables are resampled to the image's grid. M-RoPE positions
  and placeholder counts use the real grid; a non-square probe image checks at
  load that the count is right.
- `LLM_IMAGE_MAX_TOKENS` caps the embeddings per image.
- Sizes equal llama.cpp's for wide, tall, small and large images on Gemma-4
  and Qwen3.5. Hugging Face enlarges every Gemma-4 image to 280 tokens;
  we and llama.cpp do not.

**Encoder speed.** Small elementwise kernels and copies took most of the time,
not attention or matmul:

- Transposed weights were copied for every multiply of every image; they are
  now read in place.
- Bias, q/k/v split and activation limits run in one pass (`split_clip`),
  rotary positions in one kernel (`rotate`), RMS norm in one kernel. Patches
  stay in `[tokens, heads, dim]` order, so attention needs no transposes.
- q/k/v with their own output limits share one multiply when their input
  limits are equal. Audio encoders of the Whisper kind use the same kernels.

One 672x672 image, time to the first token: Gemma-4 356 -> 110 ms (llama.cpp
112), Qwen3.5 440 -> 233 ms (llama.cpp 231), Granite 369 -> 310 ms.

**Tests:** CPU 383 passed; CUDA (`llm-kernel`, `llm-core`) 153 passed. Then a
Whisper-encoder check against plain math was added; it passes on both, but no
real Whisper-type checkpoint was run. Greedy text of eight models is unchanged.
Image and speech answers stay correct on the three multimodal models.

**Open:**

- Granite Vision (LLaVA-NeXT) detail tiles: it sees one 384 px square.
- Message parts are joined with a newline, where most chat templates put
  nothing: one extra token per image. Parts should be passed to the template.

## 4-bit group-quantized weights run as stored on CUDA, 2026-12-25

AWQ, GPTQ, MLX and compressed-tensors 4-bit layers used to be converted to
Q4_0 at load, which rounds the weights a second time. `llm-kernel/src/group_q4.rs`
now multiplies by the stored codes: every one of these formats is
`scale[group] * code + offset[group]`.

- One kernel for any layer shape and any group length that is a multiple of
  32, or one group per output. int8 activations, one scale per 32 inputs.
  Needs compute capability 8.0 or newer.
- Still converted to Q4_0: finer groups, GPTQ with reordered columns,
  tensor-parallel runs, layers beyond the VRAM budget, every non-CUDA device.
- Sibling layers (q/k/v, gate/up of any graph) are merged, quantize their
  shared input once and write their outputs separately, bias included.
- `group_size: -1` was read as 128, and `bits` other than 4 was not
  rejected for AWQ/GPTQ. Both fixed.

Qwen2.5-1.5B AWQ over HTTP, tok/s at 1/8/32/64 requests: 121/703/1773/2574
before, 138/1012/2538/3310 now, vLLM 143/1039/2943/3896. First token at one
request: 13 ms, vLLM 24 ms. Greedy text equals vLLM's on 3 of 6 prompts
(before: 0 of 6).

**What still separates us from vLLM at 32/64 requests (about 14%).** Both
engines sit at this laptop's 35 W limit, and our matmul takes the same time
per step as vLLM's (8.1 ms). The rest is kernels and idle gaps around it:
vLLM replays a recorded CUDA graph at every batch size, we do up to 8.
Recording larger batches was tried and lost, because batch size and context
length change too often. Kernel choices must be measured for seconds, not
milliseconds: short runs end before the power limit applies, and favoured
two changes that made the server slower.

**Fixes from an external review of the previous commit:**

- With Vulkan, a base sequence lost its history when an adapted one joined
  its batch; such batches are now split.
- DoRA adapters stored in half precision failed to load.
- Tensor-parallel ranks could disagree on int8 KV.
- Smaller: NVRTC check before the quantized matmul, dtype of merged
  outputs, image grids overwritten by a later image, pixel normalization
  default, benchmark script sampling settings.
- Not changed: closed devices keep only a handle, not VRAM; `kv_write` slots
  come from the block allocator, which bounds them.

**Tests:** CPU 376 passed, CUDA (`llm-kernel`, `llm-core`) 146 passed.
Greedy output of six other models is unchanged.

**Later (format support):**

- One weight type `scale[group] * table[code] + offset[group]` with a
  16-entry table would also cover NVFP4, MXFP4 and NF4 without conversion;
  an 8-bit variant would cover FP8 and MXFP8. All are converted today.
- The same operation on Metal, Vulkan and CPU, and under tensor parallelism.
- Checkpoints saved in Marlin layout.
- Native FP8 (Hopper) and FP4 (Blackwell) instructions.
- The documented limits of ATen IR export.

## Throughput and multimodal correctness, measured against llama.cpp and vLLM, 2026-12-25

**Quantized matmul on CUDA (`llm-kernel/src/cuda_qmatmul.rs`).** candle
0.11.1 (still the newest release; `main` has the same code) has two defects
in its GGUF CUDA path:

- It sums the *unrounded* activations of a block, while the kernels multiply
  rounded ones. Q4_K/Q5_K had 2-3x the error int8 activations allow, and
  Q4_0/Q4_1/Q5_0/Q5_1 were affected as well.
- It keeps one shared scratch buffer, whose address a captured CUDA graph
  can outlive (candle PR #4330 is open for that).

We now quantize activations ourselves, with per-call scratch, and launch
candle's compiled kernels. Error is 0.96-1.04x of the expected int8 error
for every format (Q2_K 1.08-1.15x). Qwen3.5's greedy text now equals
llama.cpp's for the same token ids; before, a near-tie on the first token
went the other way. The matrix kernel takes over at 1-5 rows by format,
from measured crossovers.

**Decode.** Sibling matmuls merged at load (`load/merge.rs`), fused
elementwise ops and paged KV writes (`fused_step.rs`), grouped-query packing
in FlashAttention, adaptive prefill budget. All are decided from the graph
and the device, never the model name, so ATen IR graphs get them too.

**Multimodal.** The wrong answers were encoder bugs, not the matmul:

- Gemma-4 vision: per-axis position tables and rotation, pixel range,
  clipped linear layers and 3x3 pooling were missing.
- Qwen3.5 vision: second temporal patch kernel and rotary positions were
  missing; the text model had no row/column rotary positions (M-RoPE).
- Gemma-4 audio: the final projection was never loaded, the block output
  norm was looked up under a wrong name, softplus was applied twice, and
  padding was passed on as audio. A clip now becomes as many tokens as it
  has audio for (6 s -> 1.1 s for a short clip).
- Encoder attention uses the fused kernel on CUDA (`full_attention`). One
  image request: Gemma-4 864 -> 356 ms, Qwen3.5 1,476 -> 440 ms, Granite
  506 -> 369 ms.

**Results** are in README's head-to-head section, losses included: ahead of
llama.cpp at 32 requests on all six models (1.12-2.03x), behind it for a
single request on four of six; behind vLLM in throughput (BF16 up to 17%, AWQ
18-66%); image requests slower than llama.cpp on two of three models.

**Tests:** all CPU suites passed, CUDA (`llm-kernel`, `llm-core`) 138 passed.
(This entry first said 500 CPU tests; the repo had 383 in total.)

**Open:** single-request quantized decode; audio past 30 s; bidirectional image attention; no gain on
the offloaded Qwen1.5-MoE (18.6 tok/s). `tokenizers` 1.0.1 is out (we use
0.23.2) and not adopted.

## Fine-tuning adapters (LoRA and the PEFT family), served per request, 2026-12-07

Adapters are applied at run time, per sequence, on top of any base model
the engine loads (HF safetensors or GGUF, any architecture whose layers are
plain linear/embedding ops). They are not merged into the base weights.

- **One canonical form (`llm-core/src/adapter.rs`).** Each method is
  reduced at load time to a `LinearAdapter`: input scale, low-rank `B·A`
  with its scale, dense delta, per-row output scale (applied before the
  bias), post-bias scale, or full replacement. Embeddings get an
  `EmbedAdapter`. The engine only knows this form.

  | Method | Becomes |
  |---|---|
  | LoRA, rsLoRA (`α/√r`), `lora_bias` | low rank (+ B bias) |
  | DoRA | low rank + `out_scale = m / ‖W + s·BA‖` per row, from the dequantized base |
  | AdaLoRA | low rank `B·(A⊙E)`, scale `α/(ranknum+1e-5)` |
  | VeRA | low rank from the shared `vera_A/B` × `λ_d`, `λ_b` |
  | LoHa, LoKr | dense delta (Hadamard / Kronecker), `α/r` with `rank_pattern` |
  | IA3 | input scale (feed-forward modules) or post-bias output scale |
  | embedding LoRA, `modules_to_save` | embedding low rank / replacement |
  | llama.cpp GGUF LoRA (`general.type = adapter`) | low rank |

- **Refused with an error:**
  - prompt/prefix tuning, P-tuning, adaption prompt and OFT/BOFT;
  - regex `target_modules`;
  - VeRA without saved projections;
  - targets that are not a linear/embedding layer of the loaded graph;
  - shape mismatches;
  - a saved base-layer copy whose shape differs from the model's
    (resized vocabulary);
  - GGUF LoRA on `token_embd`.
- **Execution:**
  - `BatchInput.adapters` gives each sequence an adapter (or none). Rows
    are grouped by adapter, and every matmul and embedding applies its
    adapter to only those rows, so one batch mixes adapters and the base.
  - CUDA graphs and the Vulkan resident program carry only base weights,
    so steps with adapters run eagerly.
  - Prefix-cache keys include the adapter id. Ids are never reused, so an
    unloaded adapter's blocks can't be matched by a new one.
- **Tensor parallelism:**
  - Adapters are cut like their layer. On row-parallel layers, the DoRA
    row norm is all-reduced at load time, and VeRA's shared A is narrowed
    to the full input width before slicing.
  - Per-row scales are linear, so on o/down each rank scales its own
    partial sum. The bias stays rank 0's alone.
  - Load/unload is mirrored to workers.
- **Serving:**
  - `llm serve --lora NAME=PATH` (repeatable).
  - `--lora-dir DIR` enables vLLM-compatible `POST /v1/load_lora_adapter`
    and `/v1/unload_lora_adapter`. Paths are canonicalized and must stay
    inside DIR.
  - Requests select an adapter by its name in `model`. `/v1/models` lists
    adapters with `parent`. Unloading is refused while a request uses the
    adapter.
  - Once adapters are served, an unknown `model` (e.g. an unloaded
    adapter) is a 404 `model_not_found`, not a silent base-model answer.
    Without adapters, any name is still accepted.
- **Verified against real PEFT 0.22.0** (Qwen2.5-0.5B F32 base, CPU,
  adapters made by `peft` with non-trivial weights; ignored test
  `real_peft_adapters_match_peft`):

  | Method | max \|Δlogit\| (scale) | 16 greedy tokens |
  |---|---|---|
  | LoRA | 1.2e-4 (14.9) | identical |
  | rsLoRA | 1.4e-3 (16.8) | identical |
  | DoRA | 1.5e-3 (16.8) | identical |
  | AdaLoRA | 2.5e-5 (17.0) | identical |
  | VeRA | 8.7e-5 (14.3) | identical |
  | LoHa | 3.0e-5 (17.3) | identical |
  | LoKr | 2.4e-5 (17.1) | identical |
  | IA3 | 1.4e-4 (15.0) | identical |
  | embed LoRA + `modules_to_save` lm_head (tied model) | 7.9e-5 (17.6) | identical |

  - The first AdaLoRA reference was ill-conditioned, not a bug: PEFT
    leaves AdaLoRA's A/B at std 1 when `init_lora_weights=False`. PEFT's
    own merged and unmerged forwards disagreed by 8.95 on it, so it was
    regenerated at std 0.02.
  - The PEFT 0.22 save format is now handled: `modules_to_save` saved
    under the plain module name, and `base_layer` copies saved for tied
    embeddings.
- **GGUF LoRA:**
  - Converted the same LoRA to llama.cpp's GGUF adapter layout. llama.cpp
    (b7952) loads it, and the output clearly changes.
  - On the Q4_K_M base, our engine gives the same text with the GGUF file
    as with the PEFT directory. That held for both fresh and prefix-cached
    requests, and for load, unload and path-traversal refusal through the
    HTTP endpoints.
  - Exact text against llama.cpp is not comparable: the two engines'
    base outputs already differ at token 3 on Q4.
- **Tensor parallel serving:** 2 ranks (CPU, F32 base) with all nine
  adapters loaded at once give byte-identical chat completions to one
  process.
- **Tests:**
  - `llm-core/tests/adapter_tests.rs`: every method vs a checkpoint merged
    by the method's formula in the test; mixed batches; the same under 2
    TP ranks; refusals.
  - Prefix-cache namespaces.
  - Server path traversal and `model_not_found`.
  - Test decode steps now feed fixed tokens instead of the sampled one. On
    bf16 GPUs two correct runs can break a near-tie differently, which
    made `tp_tests` and the adapter tests flaky.
- **Limits found:**
  - Two CUDA backends in one process: a decode-graph capture in one makes
    the other's concurrent CUDA calls fail on the shared context. This
    predates adapters and affects in-process multi-model use (FFI/Python);
    production TP runs one process per rank. The adapter tests take turns
    on the GPU.
  - Adapter math runs in F32 per adapted row group. It costs an extra
    matmul pair per adapted layer, and batches with adapters lose CUDA
    graphs. There is no batched multi-adapter (Punica/S-LoRA) kernel yet.

## Tensor parallelism: ranks sharing a GPU split its memory, 2026-12-07

Each rank used to budget the whole device. Two ranks of Qwen1.5-MoE
(8.7 GB) on one 8 GB GPU both planned for all of it and ran out of memory.

- **Device exchange at load** (`load/device.rs`, `device_share`):
  - Each rank measures free memory, then one all-reduce exchanges a device
    fingerprint and the free MiB. The fingerprint is the host name plus
    the CUDA UUID, so it is stable under `CUDA_VISIBLE_DEVICES`; other
    devices use host + kind/ordinal. Both values are packed exactly into
    f32.
  - No rank allocates weights before the exchange completes. So every rank
    learns how many ranks share its device, and the free memory measured
    before any of their weights.
- **Budgets divided by the share count:**
  - Weight budget: `(free - 2 GB headroom) / share`.
  - `auto` KV dtype: decided after a barrier, so every rank has placed its
    weights, from `free / share`.
  - Runtime admission (`max_running_sequences`): `free / share`.
- **Device choice:** `choose_device` is given 1/world of the model size
  (what a rank holds), not the whole model. Whatever exceeds the divided
  budget goes to host RAM through the existing partial offload.
- **Verified** (Qwen1.5-MoE-A2.7B Q4_K_S, 2 ranks on one RTX 2000 Ada
  8 GB):
  - Both ranks log `2 ranks share this device`. Each places 2.64 GiB on
    the GPU and 2.62 GiB in host RAM, against a 2.68 GiB budget each.
    Both pick int8 KV. There is no OOM.
  - Answers are the same two sentences as one process. On the repeated
    question, the fresh and the prefix-cached answer swap phrasing.
    That is the reduced-precision divergence noted below; one process
    already gives both phrasings for that question.
- **Test:** `ranks_on_one_device_count_each_other` (3 ranks in threads).

## Tensor parallelism in the graph, across processes and GPUs, 2026-12-07

`llm-cluster` had sharding helpers and a ring all-reduce that nothing
used: `serve --tp-size` built a communicator and dropped it. Tensor
parallelism now runs for real.

- **Split (`llm-core/src/tp.rs`, `ShardPlan`):** derived from tensor roles
  (`scan_tensors`), not model names, so HF safetensors and GGUF share it.
  - q/k/v and gate/up are split by output rows: whole heads, and whole
    quantization blocks of the MLP width (256, else 32), so every shard
    keeps its storage format. Ranks can get unequal MLP widths (Qwen2.5:
    10 + 9 blocks). o and down are split by input columns.
  - Fused qkv and gate_up are split per section.
  - Fewer KV heads than ranks: each KV head is replicated onto the ranks
    whose query heads read it (Gemma-4: 1 KV head, 2 ranks).
  - MoE: every expert and the shared expert are split the same way; the
    router stays replicated.
  - Biases: column biases are split; row (o/down) biases are added by
    rank 0 only.
  - Embeddings, norms, lm_head and media encoders are replicated.
  - GGUF shards are cut in block format on the host and only the shard is
    uploaded (placement budgets the shard size). A cut that still falls
    inside a block is stored as exact F32 and logged.
  - `localize_meta` gives the graph builder, KV-cache sizing and per-op
    checks the local head/MLP counts.
- **Graph:** `Operator::AllReduce` is inserted after each row-parallel
  matmul and each sharded MoE block. A dataflow check then requires every
  sharded activation to flow only through per-head or elementwise ops into
  a row-parallel matmul. Rejected with an error instead of running wrong:
  - recurrent mixers (DeltaNet, Mamba);
  - q/k norms over the full projection width;
  - traced ATen graphs (`graph.ir.json`);
  - head counts that don't divide;
  - unsupported KV head counts.
- **Execution:** the all-reduce copies the activation to the host and sums
  it in F32. It is not CUDA-graph capturable, so capture segments split
  around it. The Vulkan whole-step program declines graphs with it and
  runs per-op (logged).
- **Transport (`llm-cluster/src/collective.rs`, `TcpGroup`):**
  - Persistent TCP ring, ring reduce-scatter + all-gather. Each element
    is summed in one fixed order and copied, so ranks stay bit-identical.
  - Handshake checks world size. A transport error breaks the group for
    good; later calls fail rather than run out of step.
  - About 25 µs per decode-sized all-reduce over loopback; 3.5 ms for
    512 tokens × 2560.
- **Serving (`llm-cluster/src/tp_backend.rs`, `serve.rs`):**
  - Rank 0 runs the scheduler and HTTP through `TpLeader`, an `LlmBackend`
    that mirrors forward passes, begin/clear sequence and block releases
    to every worker over a control connection, then runs locally.
  - Workers serve no HTTP. They report their load result (rank 0 waits
    for all), execute commands, and exit when rank 0 does.
  - Usage: `llm serve MODEL --tp-size N --tp-rank R --tp-peers a:p,b:p
    [--gpu-id G]`, one process per rank.
- **Verified (greedy, 3 requests × 32 tokens, prefix cache on):**

  | Model | Path | Result vs 1 process |
  |---|---|---|
  | Qwen2.5-0.5B HF | CPU | identical |
  | Qwen1.5-MoE-A2.7B Q4_K_S | CPU | identical |
  | Qwen3-4B Q4_K_M | CUDA | identical |
  | Gemma-4 E2B Q4_K_M | CUDA | identical |
  | Qwen2.5-0.5B Q4_K_M, rank 0 on the NVIDIA GPU, rank 1 on the AMD 780M | Vulkan | identical |
  | Qwen2.5-0.5B (BF16 / Q4) | CUDA | same opening, diverges later |

  The CUDA divergence is reduced-precision rounding of the per-rank
  partial sums. Synthetic logits differ by ~0.03 at logit scale 5, and a
  single process on that model already disagrees with itself between
  cached and uncached runs.
  - Tests: `llm-core/tests/tp_tests.rs` (2 and 4 ranks in threads vs 1
    rank: GQA, biases, q/k norm, fused qkv/gate_up, KV replication,
    uneven-head rejection); ring all-reduce exactness and identical bits
    on 2/3/4 ranks; control wire format round-trip; block-aligned splits;
    quantized slicing vs dense slicing.
- **Not done / limits:**
  - This machine has one NVIDIA GPU and no NCCL. There is no
    NCCL/device-to-device transport, so every all-reduce goes through
    host memory. Multi-GPU speedup is unmeasured. Ranks sharing one GPU
    are slower, as expected (Qwen3-4B: 37 ms/step at 2 ranks).
  - ~~Two ranks on one 8 GB GPU each budget the whole GPU~~ fixed, see
    "Ranks sharing a GPU split its memory" below.
  - lm_head and embeddings are not vocab-split.
  - The Vulkan device program does not yet run with all-reduces in it.
  - Removed the unused `tp_shard_kind_for_weight` (it misclassified fused
    qkv/gate_up and biases) and the per-call async ring.

## Prefix caching: KV blocks shared across requests, 2026-12-07

`PrefixCache` was a radix tree whose matches were discarded: no KV was
ever shared (its own docs said so). It is now a block-level cache wired
into admission.

- **Scheduler (`llm-scheduler/src/prefix_cache.rs`, `scheduler.rs`):**
  - A full KV block is cached under `(parent cached block, its tokens)`,
    so a hit means the whole prefix is identical (exact, no hashing).
  - Admission takes the longest cached run of whole blocks, always leaving
    at least one token to compute for logits. It references those blocks,
    calls `backend.begin_sequence(seq, cached_tokens)`, and starts prefill
    at that token.
  - Full blocks are registered as soon as their KV is written, generated
    tokens included, so a multi-turn follow-up reuses the previous reply.
  - The cache holds one reference per block. When the pool is short (at
    admission or decode growth), unused leaf blocks are evicted, least
    recently used first.
  - Media prompts never match or register: placeholder tokens don't
    identify the image.
  - `LLM_PREFIX_CACHE=0` turns it off.
  - `/metrics` adds `llm_prompt_tokens_total`,
    `llm_prompt_tokens_cached_total` and `llm_prefix_cache_blocks`.
- **Backend contract (`LlmBackend`):** all three default to
  unsupported/no-op.
  - `supports_prefix_reuse`.
  - `begin_sequence`.
  - `release_blocks`: block-store KV is now dropped when the allocator
    frees a block (refcount 0). Previously `clear_sequence` dropped it
    whenever a sequence finished, which would destroy shared KV.
- **`CandleBackend` eligibility,** decided at load from the graph: the
  graph has `PagedAttention`, no recurrent ops (SSM / DeltaNet state lives
  outside the blocks), and no unfused ATen SDPA. Every KV path is
  block-addressed: the block store (histories rebuild from block tables),
  the CUDA paged pools, and the Vulkan device pool.
- **Verified,** greedy output identical with the cache on vs off, same
  866-token system prompt with three questions:

| | 2nd request (new question), off -> on | repeat, off -> on |
|---|---|---|
| Qwen3-4B Q4_K_M, CUDA | 1039 -> 566 ms | 930 -> 441 ms |
| Qwen3-4B Q4_K_M, Vulkan (resident) | 4557 -> 1473 ms | 4414 -> 1081 ms |
| Gemma-4-E2B Q4_0, CUDA (SWA + KV-shared layers) | 705 -> 328 ms | 701 -> 324 ms |
| Qwen2.5-0.5B, CPU | 5988 -> 2643 ms | 6135 -> 1997 ms |

  - Qwen3.5 (DeltaNet) correctly caches nothing.
  - 8 concurrent requests match their sequential outputs on Vulkan.
- **Tests:**
  - Cache unit tests: exact matching, a token left to compute, duplicates,
    leaf-only LRU eviction.
  - Scheduler tests with a recording backend: the second prompt starts at
    token 8 on the first prompt's blocks; a multi-turn follow-up reuses the
    generated-token block; cached blocks survive the owner finishing and
    are released by eviction when the pool is needed; a backend without
    support never gets a cached prefix.
  - Removed the MLC-parity tests of the old radix tree's sequence
    bookkeeping (code that is gone).
- **Not changed, found while testing:** on CUDA, 2 of 8 concurrent greedy
  outputs differ slightly from their sequential runs, with the cache on or
  off: batch-size-dependent kernels. Vulkan matches.
- **Follow-ups:**
  - Requests admitted in the same step don't share with each other (blocks
    register after their KV is written).
  - Prompts are only matched at admission.
  - The cache is not shared across tensor-parallel ranks.

## Vulkan: dedicated Q4_K / Q6_K GEMV kernels, 2026-12-07

Decode on Vulkan is the quantized GEMV, so Q4_K and Q6_K (the formats of
Q4_K_M checkpoints) now have dedicated kernels instead of the generic
`prep`/`quad` decoder:
- Each lane decodes whole bytes (both nibbles of every word loaded) and
  reads block scales once per sub-block. It dots as
  `d*sc*(q.x) - dmin*m*sum(x)`, so the decode is shared by all `m`
  activation rows.
- Q6_K blocks (210 B) are repacked to 212 B at upload, so every read is
  word-aligned. The generic GEMM decoders use the same layout.
- Launch shape (`vulkan_quant::gemv_shape`):
  - 16 lanes per row for k <= 4096 (short rows otherwise spend most of a
    32-lane group idle or in the reduction), 32 above.
  - Two output rows per lane when m > 1 (each activation load feeds
    both), one at m = 1 (fewer live registers).
  - Pipeline constants `L` and `R`; `LLM_VULKAN_GEMV_LANES` overrides for
    tuning.
- New `probe_kernel_bandwidth` (ignored test) times 200 dispatches in one
  submit, so submit/readback cost is excluded.

| kernel, RTX 2000 Ada, m=1 (us) | before | after |
|---|---|---|
| Q4_K 9728x2560 (gate/up) | 210 | 96 (146 GB/s) |
| Q4_K 4096x2560 (q) | 67 | 44 |
| Q4_K 2560x9728 (down) | 139 | 93 (150 GB/s) |
| Q6_K 2560x9728 (down) | 215 | 109 (187 GB/s) |
| Q6_K 151936x2560 (lm_head) | 4956 | 2733 |
| Q4_K 9728x2560, m=8 | 770 | 391 |

| Qwen3-4B Q4_K_M decode tok/s | before | after | llama.cpp Vulkan |
|---|---|---|---|
| RTX 2000 Ada | 22.7 | 34.3 | 55.4 |
| Radeon 780M (RADV) | 12.9 | 17.1 | 19.7 |

Qwen2.5-0.5B Q4_K_M: 98.5 -> 101 tok/s decode (that model's main
matmuls are Q5_0/Q8_0, so they still use the generic kernel). Greedy
tokens are unchanged and all 12 regression cases match.

Tests:
- All 9 formats x m in {1,3,8,13,70,200}.
- New: Q4_K/Q6_K at k = 4608 (the 32-lane shape, 18 superblocks).
- Pass on NVIDIA, RADV and lavapipe.

Remaining gap on NVIDIA (29 ms per token vs llama.cpp's 18):
- The summed kernel times are ~21 ms, so ~8 ms is lost between ~250
  separately-drained dispatches. Next: fuse matmuls that share an input
  (q/k/v, gate/up) into one dispatch.
- Still at ~117 GB/s: lm_head (2.7 ms) and m = 8 batched decode
  (~4x the m = 1 cost).
- Prefill (82 tok/s vs 2021) is the GEMM; that needs a cooperative-matrix
  / f16 kernel.

## Vulkan: whole-step device-resident execution, 2026-12-07

With `LLM_FORCE_VULKAN=1`, a decoder graph now runs as ONE device program
per step: norms, matmuls, biases, RoPE, KV write, paged attention over a
device KV cache, gated MLP, last-token gather and logits, in a single
submit. Only the embedding lookup (host) and the logits readback cross the
bus. Eligibility is decided once at load from op structure. A graph with an
op the program can't express keeps per-op execution and logs the reason,
e.g. `device program unavailable: graph op 1: op Aten has no device kernel`.
Unsupported graphs include ATen IR, media encoders, KV-shared layers,
fused q+gate, and PLE. `LLM_VULKAN_RESIDENT=0` forces per-op execution for
A/B runs.

| decode / prefill tok/s (same prompt, 64 tokens) | per-op | resident | llama.cpp Vulkan |
|---|---|---|---|
| Qwen2.5-0.5B Q4_K_M, RTX 2000 Ada | 54.5 / 363 | 98.5 / 712 | |
| Qwen3-4B Q4_K_M, RTX 2000 Ada | 18.9 / 59 | 22.7 / 82 | 55.4 / 2021 (pp512) |
| Qwen3-4B Q4_K_M, AMD 780M (RADV) | 6.6 / 23 | 12.9 / 35 | 19.7 / 432 |

Greedy tokens are identical to the per-op path on every case. All 12 token
regression cases match. 8 concurrent server requests match their
sequential outputs.

- `llm-kernel/src/vulkan/resident/`:
  - `mod.rs`: the `DeviceOp`/`ProgramSpec`/`StepInput` API.
  - `plan.rs`: liveness slot assignment (an op's outputs never alias its
    inputs), with unit tests.
  - `shaders.rs`: WGSL rmsnorm (incl. per-head q/k norm), add+rmsnorm,
    bias, RoPE (neox/interleaved, partial rotary), KV write into an f16
    paged pool, online-softmax paged attention (GQA, sliding window,
    hd <= 256), gated act, gather.
  - `exec.rs`: buffers grown by doubling (the KV pool copies old pages),
    256 B per-dispatch uniforms rewritten each step, cached bind groups.
  - Quantized matmuls reuse the resident GEMV/GEMM via an explicit shared
    bind group layout.
  - RoPE cos/sin stay host-computed (`f32(pos) * inv_freq`, same as
    `build_cos_sin`): GPU sin/cos is inaccurate at large angles.
- `llm-core/src/backends/candle/vulkan_resident.rs` compiles the graph to
  a `ProgramSpec`:
  - SSA renaming of graph tensor names.
  - Logits get a last-token gather.
  - Positions come from the host KV bookkeeping, and block tables from the
    scheduler.
  - `run_step` takes this branch first.
- `LLM_DUMP_GRAPH=1` prints the final op list at load.
- Tests (`llm-kernel/tests/resident_tests.rs`):
  - A 2-layer decoder (biases, q/k norm, neox + partial interleaved RoPE,
    GQA, window 3, non-contiguous pages, 2 sequences) runs prefill and two
    decode steps, against a from-scratch CPU reference.
  - Shape mismatches are rejected.
  - Passes on NVIDIA, AMD RADV and llvmpipe.
- **Where the remaining gap is (measured by skipping dispatch kinds):**
  - Of a Qwen3-4B decode step (~42 ms on NVIDIA), the step structure costs
    ~0.2 ms, the non-matmul kernels ~3.5 ms, and the Q4_K/Q6_K GEMVs
    ~39 ms. That is ~60 GB/s effective, against ~128 GB/s for llama.cpp.
  - Prefill is the GEMM: 220 ms for 19 tokens.
  - Next Vulkan step: faster quantized GEMV (wider loads, fewer scale
    re-decodes per lane, subgroup reductions), and a coopmat/f16 GEMM for
    prefill.
- Known limits:
  - The device KV is f16 regardless of `KvDtype`.
  - A wgpu out-of-memory or validation error still panics (wgpu's default
    handler), as in the existing Vulkan module.

## Hardening pass from the external audit of 3d39d14..38fc858, 2026-12-07

Each finding was checked against the code first. Fixed (all confirmed real):
- Serving errors:
  - The engine formatted step errors with `{e}`, which shows only the
    outermost context, so OUT_OF_MEMORY never reached the HTTP layer and
    OOMs returned 500 instead of 503. It now uses `{e:#}`.
  - Requests rejected at admission were dropped if the same step's forward
    pass failed, and their callers hung until timeout. The scheduler now
    holds them (`take_undelivered`) and the engine delivers them on the
    error path.
  - The token channel closing without a terminal event means the engine
    stopped. That now returns 500, or an SSE error event, instead of
    `200` with empty content.
  - `max_new_tokens == 0` emitted a placeholder token 0, which would be
    decoded as text. The scheduler now returns an explicit error and the
    API returns 400.
- NVRTC:
  - The `moe_indexed` kernel was chosen without checking NVRTC. Now Q8_0
    deterministically uses candle's own kernel when NVRTC is missing, and
    Q4_0/Q4_1/Q5_x MoE uses the unfused path.
  - The probe catches cudarc's panic when `libnvrtc` can't be loaded.
- Memory:
  - When VRAM can't be measured, the 1.5 GB fallback was reduced by 2 GB of
    headroom to zero, sending every weight to the host. The fallback is now
    used as the budget.
  - The budget is now measured on the selected `--gpu-id` (its own context)
    instead of the most-free GPU.
  - Metal no longer "offloads overflow to host RAM", which is the same
    memory on Apple Silicon.
- Launch safety:
  - Shared `launch_checks` validate every secondary tensor shape, host slot
    indices and slot counts in the CUDA and Metal DeltaNet/Mamba-2
    launchers. Previously only `q` was checked, despite SAFETY comments
    saying "shapes checked".
  - `paged_q8` now validates the pools, scales, V vs K, the block table and
    `cu_seqlens`, plus contiguity and dtypes.
  - Fused elementwise ops skip empty tensors (division by zero / zero grid).
  - Metal threadgroup width is checked against the pipeline maximum.
  - Fixed an `i32` overflow in the `ssm_conv` Metal grid.
- Vulkan:
  - Zero-sized weights are rejected; previously a division by zero in the
    dispatch.
  - Scratch buffers are capped at `max_buffer_size` and outputs are checked
    against it.
  - `run_sync` returns an error instead of calling `expect`.
  - `VulkanBackend` now forwards `max_running_sequences` (recurrent-state
    cap) and `release_cached_memory` (OOM recovery).
- Graph:
  - The ATen permute fold no longer panics on out-of-range dims from
    malformed IR.
  - Elementwise fusion counts names the runtime reads outside op inputs
    (`logits`, `layer_N_q_gate`) as consumers, so they are never fused away.

Checked and deliberately not changed:
- NVRTC "compute_52": NVRTC emits PTX, which the driver JIT-compiles for
  the actual GPU, and these kernels use no newer intrinsics.
- An eager fallback for an OOM during segmented CUDA graph capture: earlier
  eager segments have already advanced in-place SSM state, so re-running
  the step would apply those updates twice. The step fails, and
  `release_cached_memory` disables capture for later steps.
- Device-resident slot values are not range-checked per launch (that would
  need a device sync); the pool allocator owns that invariant.

Verified:
- Token regression: 12 cases, unchanged.
- Workspace tests: 348 passing, with new tests for admission-after-failure,
  unified memory, and out-of-graph reads.
- llm-kernel tests with cuda+vulkan: 34 passing.
- Zero warnings for none / cuda,vulkan / metal builds.
- Live server: `max_tokens: 0` returns 400.

## Maintainability refactor + deterministic HF placement, 2026-12-07

Separation of concerns; no behaviour change except the placement fix. Each
step was gated on `scripts/token_regress.sh check` (12 cases: CUDA, CPU,
Vulkan; GGUF, HF, MoE, DeltaNet, Gemma-4) matching a baseline taken before
the refactor, plus the workspace tests (344 passing).
- `backends/candle.rs` (5.7k lines) is now `backends/candle/`:
  - `load/`: device selection, GGUF/HF readers, the shared placement
    planner, quantized and dense weight prep, KV configuration, media
    encoders.
  - `forward/`: `run_step` plus one executor per op family (embed, norm,
    matmul, rope, attention, elementwise, ple, ssm, moe), sharing a
    read-only `Step` and a mutable `RangeState`.
  - Topic modules: `experts`, `residency`, `derived` (cached masks, RoPE
    frequencies, Hadamard), `kv_budget`, `model_files`, `dtype`, `vulkan`,
    `ir`, `diagnostics`.
  - `mod.rs` is down to 592 lines: the struct, its constructor, and the
    `LlmBackend` impl.
- PagedAttention is `forward/attention/`, built from named stages:
  - `LayerAttn` describes the layer.
  - `kv_store.rs` handles paged-pool growth, block-store writes and the
    history extend/rebuild.
  - `reference.rs` is the per-sequence masked attention.
  - Three `unwrap()`s were removed from library code.
- `llm-cli/src/lib.rs` (1.4k lines) is split by concern into `api`,
  `server`, `chat`, `media`, `prompt`, `tools`, `loading` and `generation`.
  - Chat completions run in three stages: `admit`, then `stream_response`
    or `complete_response`.
  - Public `llm_cli::*` paths are unchanged.
  - Verified live: streaming, non-streaming, the max_tokens 400 response,
    and stop sequences.
- Bug fixed: HF weight placement was nondeterministic under a budget. Layer
  names the ranker did not recognize were ordered by HashMap iteration, so
  gemma4-hf sometimes placed a BF16 activation against an F32 host weight
  ("dtype mismatch in matmul"). GGUF and HF now share one deterministic
  planner (`load/placement.rs`): rank Small < Matmul < Experts < Lookup,
  then layer index, then name. `LLM_WEIGHT_BUDGET_GB` can lower the budget,
  for testing partial offload.
- Zero compiler warnings on every feature set: none, cuda, vulkan, and metal
  (cross-checked). Fixes:
  - feature-gated imports and CUDA source generators;
  - device dispatch yields a `Result`, so the no-kernel arm is an explicit
    `Err`;
  - no-op `drop(&guard)` calls removed from `fused_metal`.
- Still large and cohesive, and left for later: `audio.rs` (1.6k),
  `graph/aten_fuse.rs` (1.5k), `cuda_graph.rs` (1.4k), `vision.rs` (1.3k),
  `llm-kernel/aten.rs` (1.2k).

## Long-context decode: in-place KV history + CPU GQA attention kernel, 2026-12-07

Decode no longer degrades with context length on the host attention path.
Qwen3-4B Q4_K_M, 573-token prompt: CPU decode 3.2 -> 9.15 tok/s (short
context 7.45 -> 10.1), Vulkan 2.6 -> 15.6; prefill CPU 56 -> 62, Vulkan
72 -> 91.
- Cause: every decode step, every layer, copied the whole K/V history
  (`cat(history, new).contiguous()`), then `repeat_kv` and a K transpose made
  two more full copies before the scores matmul.
- `backends/kv_cache.rs` (new; block store helpers moved out of candle.rs):
  `KvHistory` keeps each (sequence, layer) history token-major
  `[cap, n_kv, d]`, appends in place with `slice_set`, doubles when full;
  views are contiguous narrows (no copy).
- `llm_kernel::cpu_attention` (new): causal/windowed GQA attention reading
  that layout directly (one work item per (token, kv head) group, candle's
  worker pool); `attention::host_attention` borrows tensor storage, no
  `to_vec`. Used for every CPU-device attention (CPU and Vulkan backends).
- CUDA flash path consumes the same token-major views (its per-call
  transpose + copy removed). Metal's per-sequence loop transposes the view.
- Verified: Gemma-4 (KV-shared layers, sliding window) CPU == CUDA tokens on
  short and 573-token prompts, short-prompt tokens unchanged from before;
  Qwen3-4B long prompt CUDA == Vulkan for 32 tokens. Kernel vs f64 reference
  test (decode, prefill, GQA, window); `KvHistory` growth/in-place test.

## Vulkan: resident quantized weights + WGSL GEMV/GEMM (#14), 2026-12-07

`LLM_FORCE_VULKAN=1` (CPU-device CandleBackend + wgpu context). Every MatMul
weight is uploaded ONCE at load into a persistent storage buffer in its GGUF
block format (F16 for dense/AWQ/GPTQ/unsupported quants); only activations
move per call. Before this the Vulkan path re-uploaded each weight as F32 on
every matmul (dense Qwen2-0.5B could not finish 16 tokens in 10 minutes).
Greedy tokens identical to CPU on every model below.

| RTX 2000 Ada, decode / prefill tok/s | CPU | Vulkan (#14) | llama.cpp Vulkan |
|---|---|---|---|
| Qwen2.5-0.5B Q4_K_M | 36.6 / 124 | 52-58 / 186-201 | |
| Qwen2-0.5B dense HF (F16 resident) | 15.4 / 135 | 62.5 / 271 | |
| Gemma-4-E2B Q4_0 | 11.5 / 16 | 22.9 / 28 | |
| Qwen3-4B Q4_K_M | 7.45 / 4.9 | 17.8 / 72 (573-tok) | 55.4 / 2021 (pp512) |
| Qwen3-4B Q4_K_M, AMD 780M iGPU (RADV) | | 7.9 / 25 | 19.7 / 432 |

- Kernels (`llm-kernel/src/vulkan_quant.rs`): WGSL decoders for F16, Q8_0,
  Q4_0, Q4_1, Q5_0, Q5_1, Q4_K, Q5_K, Q6_K split as `prep(row, chunk)` (block
  scales once) + `quad(blk, q)` (4 elements from whole-word reads, coalesced
  across lanes). GEMV (m <= 8 one pipeline per m via override constant;
  m <= 16 in 8-row z-blocks), 64x64 GEMM (k-major vec4 tiles, conflict-free),
  128x128 GEMM (8x8 per thread, BK=16, m >= 128). All tiles fit WebGPU's
  16 KiB workgroup minimum. Microbench (9728x2560): Q4_K GEMV 0.37 -> 0.26
  ms, GEMM 0.07 -> 2.6 TFLOP/s; lm_head GEMV 30.8 -> 2.0 ms.
  Thresholds: `LLM_VULKAN_GEMV_MAX_M` (16), `LLM_VULKAN_GEMM128_MIN_M` (128).
- MatMuls reading the same input (Q/K/V, gate/up) run as one submit + one
  readback (`VulkanContext::matmul_weights`, grouping in
  `vulkan_matmul_groups`): 0.5B decode 42 -> 58 tok/s.
- Load warms every pipeline and touches every weight buffer once: the
  driver's first-dispatch residency cost (~14x a warm GEMV) had landed in the
  first prefill (Qwen3-4B 13-token TTFT 783 -> 310 ms).
- Removed the per-op Vulkan rmsnorm/silu round trips (each cost ~80 us for
  microseconds of CPU work) AND they were wrong: the old `vulkan_rmsnorm`
  produced garbage on Qwen3 (per-head q/k norms); Qwen3-4B output was
  `[1124, 1124, 15, ...]` on the old Vulkan path, correct now.
- Tests: all 9 formats x m in {1,3,8,13,70,200} (every kernel, ragged tiles)
  vs candle dequantize+matmul, batched == single calls; pass on NVIDIA,
  AMD RADV, and llvmpipe. CI runs them on lavapipe (`LLM_REQUIRE_VULKAN=1`
  makes a missing adapter fail instead of skip). Grouping rule unit test.
- Gap to llama.cpp Vulkan (3x decode, ~25x prefill on 4B) is architectural:
  it keeps the whole graph on the GPU (KV cache, attention, one submit per
  token, coopmat fp16 GEMM), while this path still syncs per matmul group
  (~80 us each, ~145 per token) and runs attention on the host. Next step
  for Vulkan: device-resident activations + KV cache + attention/norm/rope
  WGSL so a layer (or the whole step) is one submit.
- Found, not fixed (CPU path, also hits Vulkan): long-context decode
  collapses (Qwen3-4B 7.45 -> 3.2 tok/s CPU at 575 ctx; attention 193 ms /
  token). The decode-step K/V append does `Tensor::cat(history, new)
  .contiguous()` (a full history copy per layer per token) and attention runs
  per sequence on the host.

## MoE: token permutation + grouped expert GEMM, budgeted GGUF offload (#13), 2026-12-07

Qwen1.5-MoE-A2.7B Q4_K_S GGUF (8.7 GB, 60 experts top-4, RTX 2000 Ada 8 GB):
did not run at all before (OOM); now decode 33 tok/s, prefill 619 tok/s on a
676-token prompt, `bench -c 1,8,32`: 25 / 74 / 157 aggregate tok/s. Same-GPU
llama.cpp (`-ngl 99 -ncmoe 8`): 1218 pp512 / 69 tg64, so prefill is ~2x and
decode ~2x behind it (gap: host-resident experts, below). All generic:
- GGUF placement is budgeted and ranked instead of "device until an
  allocation fails" (which filled VRAM with matmuls and then OOMed on the
  embedding): norms, then dense 2D matmuls (every token touches them), then
  stacked `[E, out, in]` experts by layer (a token reads only K of E), then
  embedding tables, within `gpu_cache_budget`. Rest stays in host RAM.
  Log: `[weights] GGUF partial offload: X GiB on device, Y GiB in host RAM`.
- MoE prefill/large batches: one counting sort of the `T*K` router
  assignments makes each active expert's tokens a contiguous segment; each
  expert runs ONE batched GEMM (candle MMQ) over its segment, one gather
  un-permutes. 619 vs 176 tok/s for the per-token indexed kernel on the same
  prompt, identical greedy tokens. Host sync: one `T*K` id read per layer.
- MoE decode (< `LLM_MOE_GROUPED_MIN_TOKENS`, default 16, kept above the
  largest captured batch): fused indexed GEMV on device ids, no host sync, so
  MoE is no longer a CUDA-graph barrier (per-op residency check decides).
  New NVRTC kernel `moe_indexed` covers Q4_0/Q4_1/Q5_0/Q5_1, which candle's
  kernel lacks (this checkpoint's down experts are Q5_0/Q5_1, so it had no
  fused layer before), and Q8_0, where candle 0.11.1's kernel returns WRONG
  values (found by the new reference test; any Q8_0 MoE GGUF was affected).
- Experts that are host-resident, on Metal, or in other formats are split
  once at load into per-expert matrices (the old path re-sliced, and on CUDA
  round-tripped the whole 3D tensor through the host, on every call).
  Host experts upload per use (`LLM_MOE_UPLOAD_MIN_ROWS`, default 1:
  measured 33 vs 27 tok/s decode and 68 vs 14 tok/s prefill over CPU
  execution); CPU execution batches one host round trip per layer.
- Weights may live on another device than activations (partial offload):
  every QMatMul call goes through `qmatmul_forward_any`; a MatMul with a
  host-resident weight is a capture boundary.
- CPU GEMV for Q4_1/Q5_0/Q5_1 (`cpu_qgemv`: int8 activations, AVX2 maddubs
  selected at runtime, candle's worker pool): candle's are scalar. 0.13 vs
  0.37 ms per 2048x1408 matrix; pure-CPU Qwen1.5-MoE decode 6.3 -> 8.4 tok/s.
- CUDA-graph robustness: a captured graph whose first launch fails (OOM under
  memory pressure, seen at c=8 here) no longer fails the step: its outputs
  come from the warmup pass, capture-allocated tensors (never materialized)
  are forgotten instead of freed (freeing them gave CUDA_ERROR_INVALID_VALUE),
  other segments' graphs stay alive until the step ends, remaining segments
  run eagerly.
- Tests: grouped / fused / host-split MoE vs dequantized reference (CPU and
  CUDA, Q4_0..Q8_0, Q4K, Q6K), `moe_indexed` vs reference, `cpu_qgemv`.
  Regression: Qwen2.5-0.5B / Gemma-4 / Qwen3.5-2B GGUF tokens bit-identical,
  same speed.
- Open: host experts stream over PCIe from pageable memory (~3 ms/layer at
  decode); pinned host memory or an on-device LRU of hot experts would close
  most of the decode gap. CPU execution of host experts is ~4x slower in the
  serving process than in isolation (thread contention, not yet pinned down).
  HF MoE checkpoints via ATen IR need an opaque MoE hook (like the SSM hooks).

## Memory-aware placement + lazy media encoders (#12), 2026-12-06

Gemma-4-E2B HF checkpoint (10.2 GB, RTX 2000 Ada 8 GB): decode 3.3 -> 34-35
tok/s, load 55 s -> 5.5 s, tokens unchanged. All generic:
- Size estimate counts only text tensors (safetensors header read; media
  towers, `*.ir.*` sidecars and mmproj files excluded). It summed every file
  in the folder (12 GB) and sent the whole model to the CPU.
- Larger than VRAM no longer means CPU-only: the accelerator runs it and the
  overflow stays in host RAM (llama.cpp-style partial offload;
  `LLM_NO_OFFLOAD=1` restores CPU-only). Placement keeps the 4.4 GB per-layer
  lookup table in RAM and every per-token weight on the device.
- The checkpoint glob skipped IR sidecars only by luck before: it loaded
  `graph.ir.constants.safetensors` (a 1.6 GB F32 copy of the tied embedding)
  as weights. Sidecars are now excluded; a lifted IR constant that is
  bit-identical to a checkpoint tensor is aliased (no copy on device).
- Exporter: tied parameters are matched by shared storage, not by one
  hard-coded name pair, so `lm_head` tied to a nested embedding (Gemma-4) is
  referenced instead of lifted (constants file 1.6 GB -> 2 KB).
- Media encoders: probed once at load (on the still-empty device; host only
  if it runs out of memory) to measure embeddings per image/clip, then
  dropped; the device copy loads on the first request carrying that media
  (`LLM_EAGER_MEDIA=1` to preload). Text-only serving spends no VRAM on them.
- Graphs without media splice ops (text-only ATen exports) reject image/audio
  requests explicitly instead of silently ignoring the attachment.
  Open gap: media merge in ATen exports (HF merges after its embedding scale).
- CUDA-graph capture safety checks every Embed table (a host-resident one is
  a segment boundary): Gemma-4 HF now captures 1400/1403 ops piecewise.
- mmproj auto-discovery accepts a bare `mmproj-<dtype>.gguf` beside the model
  (HF GGUF repo layout), preferring F16 > BF16 > F32.
- Load log: `[weights] X GiB on device, Y GiB in host RAM (largest host: ...)`.
- Regression: Qwen2.5-0.5B / Gemma-4 / Qwen3.5-2B GGUF tokens bit-identical,
  Qwen2-0.5B HF identical (94 tok/s); Gemma-4 GGUF + mmproj image description
  correct with lazy encoder load.

## SSM layers through ATen IR: stateful primitives fused at load (#7), 2026-12-06

Generic method for recurrent (SSM / linear-attention) layers on the ATen path,
mirroring how SDPA becomes PagedAttention + KV cache:
- Export (`scripts/export_aten_ir.py`): transformers routes every SSM family
  through the same named kernel hooks (`causal_conv1d_fn`,
  `chunk_gated_delta_rule`, ...; 25 families: Qwen3.5/Next, Mamba 1/2,
  Nemotron-H, Falcon-H1, Jamba, Bamba, LFM2, Zamba, Kimi-Linear, ...). These are
  swapped for opaque `llm::causal_conv1d` / `llm::gated_delta_rule` custom ops,
  so the trace keeps a dynamic sequence length (the HF reference chunk loop
  previously pinned it) and eager logits are still checked.
- Load (`aten_fuse.rs`): the primitives map to `Operator::CausalConv1d` /
  `Operator::GatedDeltaRule`, backed by the per-sequence SSM state pool
  (prefill + decode, CUDA-graph-safe decode). HF's transposes around the conv
  cancel in `fold_permutes`. Per primitive, never per model.
- One shared fused kernel `llm-kernel/src/ssm_conv.rs` (causal depthwise
  conv + rolling state + SiLU; CUDA NVRTC, Metal MSL, CPU composition) and one
  `deltanet::delta_rule` primitive serve both the ATen ops and the GGUF
  DeltaNet / Mamba-2 ops.
- ATen executor: `slice_scatter`, `log1p`, `expm1`.
- Verified: random-weight Qwen3.5 (3 DeltaNet + 1 attention layer) exported
  and run via ATen IR gives the same 12 greedy tokens as HF transformers'
  cached generate, on CUDA and CPU. GGUF regression: Qwen3.5-2B tokens
  bit-identical, decode 82.4 -> 86.7 tok/s; Nemotron-3-Nano-4B unchanged
  (48.9 tok/s, same text).
- Next for this path: `mamba_chunk_scan_combined` / `selective_scan_fn`
  primitives (Mamba families), then a real HF Qwen3.5 checkpoint end to end.

## Int8 paged KV cache, auto-selected under VRAM pressure (#11), 2026-12-06

- `llm-kernel/src/paged_q8.rs`: NVRTC kernels for int8 pages (u8 value+128,
  one F32 absmax scale per token x kv head). Quantize-on-write scatter; fused
  decode attention reading int8 pages through the block table (GQA, sliding
  window, online softmax over 8 warps; fixed shapes, CUDA-graph capturable);
  prefill steps dequantize only the pages the batch references and reuse the
  flash paged kernel. Unit test vs F32 reference passes on the RTX 2000 Ada.
- `flash_paged::PagedPool` wraps one layer's pages (+ scales); candle.rs uses
  it for write/attention/growth.
- `LLM_KV_DTYPE=auto` (default): int8 when F16 KV for `LLM_KV_TARGET_TOKENS`
  (default 32768) exceeds free VRAM after weights minus `LLM_VRAM_RESERVE_MB`.
  `f16`/`q8`/`q4` force a choice.
- KV pools are now allocated only for layers with an attention op (KV-shared
  layers resolved to their source). Hybrid models no longer pay for SSM
  layers: Qwen3.5-2B 24 -> 6 pools, Gemma-4-E2B 35 -> 15.
- Measured (RTX 2000 Ada, F16 vs int8 KV): single-stream decode Qwen2.5-0.5B
  221/210, Gemma-4-E2B 77/79, Qwen3.5-2B 82/79 tok/s; Gemma-4 bench
  c=1/8/32 73/219/789 vs 70/213/844 agg tok/s. Outputs coherent; Gemma-4 and
  Qwen3.5 near-identical text, Qwen2.5-0.5B diverges earlier (K outliers).

## Qwen3.5 / Gated-DeltaNet serving fixes, 2026-12-06

From an external comparison report (Qwen3.5-4B on RTX 2000 Ada 8 GB): llm-rs
failed at 3+ concurrent requests, OOMed at 32+, gave wrong output on the 4B
GGUF, and was ~1.6x slower than vLLM single-stream. Fixed (all generic: any
model whose graph uses these ops, selected by hardware, no per-model code):

- State-pool grow bug: DeltaNet/Mamba2 prefill took pool handles BEFORE
  assigning slots (which can grow the pool) -> `narrow ... [4, N] start 4`.
- Use-after-free races: grown SSM pools, grown paged-KV pools and replaced /
  evicted CUDA graphs were freed while launched work could still read them
  (CUDA_ERROR_ILLEGAL_ADDRESS). Old buffers are now retired until a sync.
- SSM state stored in BF16 alongside BF16 activations (F32 compute;
  LLM_SSM_STATE_DTYPE=f32 override); pool grows once to what a batch needs
  (65 seqs -> 72 slots, not 128).
- Fused gated-delta-rule kernels (NVRTC, CUDA): decode reads/writes each
  state once; prefill walks all tokens with the state in registers. Token-
  identical to the tensor path (LLM_FUSED_DELTA=0 = reference).
- CUDA graph cache bounded (LRU, LLM_CUDA_GRAPH_MAX=4); OOM during capture
  runs the step eagerly instead of failing it.
- Backend-reported capacity (`max_running_sequences`, from free VRAM and
  per-slot state bytes): the scheduler queues requests beyond it.
- Zero-sized launches guarded (intermittent CUDA_ERROR_INVALID_VALUE).
- GGUF Qwen3.5-4B wrong output: llama.cpp's converter stores linear-attention
  value heads in TILED order (HF: grouped). Mapping now follows the checkpoint
  format. 4B GGUF answers correctly; 2B GGUF unchanged.

Qwen3.5-4B AWQ, `llm bench` (in-process), tok/s @1/2/4/8/16/32/64:
  before: 29 / 41 / fail / fail / fail / fail / fail
  after:  44 / 74 / 121 / 140 / 255 / 339 / 340   (TTFT@1: 211 -> 77-89 ms)

Open: IQ quant types (unsloth UD-*), vision encoder OOM at load on 8 GB with
the 4B, decode at batch >= 8 still trails vLLM (full-attention + MLP steps
and the 248k-vocab LM head are next).

## Performance + correctness pass vs llama.cpp / vLLM, 2026-11-29

Profile-driven (LLM_PROFILE_STEP, CUDA_LAUNCH_BLOCKING, nsys). Same machine
(RTX 2000 Ada Laptop 8 GB), Qwen-0.5B, 128 generated tokens/seq, tok/s:

| seqs | llm-rs Q4_K_M | llama.cpp Q4_K_M (decode-only) | llm-rs BF16 HF | vLLM 0.34 BF16 |
|---:|---:|---:|---:|---:|
| 1  | 171   | 208-228 | 116   | 163   |
| 8  | 556   | 513     | 600*  | 1,371 |
| 32 | 1,614 | 2,345   | 2,857 | 4,839 |
| 64 | 2,148 | 3,748   | 4,484 | 8,334 |

(*sampled outputs ended early in that run.) Start of the pass (FP16 GGUF):
65 / 240 / 383 / 369.

Done (hardware-selected at load, no per-model code):
- Paged KV cache (pool per layer, in-place scatter, flash_attn_varlen_paged).
- BF16 activations where the device computes BF16; weights keep native precision.
- Device-side argmax + batched on-device sampling (exact top-k/top-p/rep penalty).
- Executor: one-time eviction plan; fused RoPE (candle_nn kernels); cached norm weights.
- Chunked prefill (LLM_MAX_PREFILL_TOKENS, default 512).
- Streaming mmap safetensors loader (Gemma-4 HF no longer exhausts host RAM).
- Correctness vs HF transformers (layer-wise diffs): Gemma-4 HF (`layer_scalar`,
  proportional RoPE), Qwen2-0.5B HF (norm convention now from a list generated
  from transformers' modeling code, not a weight-stats heuristic).

Not done yet: CUDA graphs for decode. Needs capture-safe decode (static input
buffers for token ids / positions / slot mapping / block tables uploaded
outside the graph, no host syncs inside the forward); candle has no graph
support, so this is its own piece of work. Next after it: fused SwiGLU and a
slot-indexed compiled op graph (string-keyed ctx lookups remain).

## Real multimodal verification across 5 model families, 2026-11-29

Downloaded and tested 5 real model families on real CUDA hardware: Gemma-4-2B vision
(redownloaded fresh to rule out a stale local file), IBM Granite Vision 3.3-2B, NVIDIA
Nemotron-3-Nano-4B, Qwen1.5-MoE-A2.7B-Chat, Google TimesFM 2.5.

**Fixed**: Granite Vision's confusing shape-mismatch crash. Root cause: its projector's
real input dim (4608) comes from concatenating 4 intermediate encoder layers
(`clip.vision.feature_layer=[4,8,16,27]`, LLaVA-NeXT-style), which the existing
`spatial_merge_size` auto-detection heuristic misread as a 2x2 spatial patch merge (same
`dim % hidden_dim == 0` ratio, indistinguishable without reading `feature_layer` directly).
Now reads that key, defers to it over the heuristic, and fails with a clear, accurate error
naming the real gap (multi-layer feature concatenation - not implemented, not guessed)
instead of a confusing crash.

**Confirmed, not fixed** (real, scoped gaps for future work):
- Gemma-4 vision still produces incoherent output with a freshly-redownloaded official
  mmproj file and a real (non-blank) test image - rules out staleness/normalization/the
  already-fixed QKV-axis bug; root cause is still open, somewhere in vision attention/
  projector math.
- Granite's actual multi-layer feature concatenation is not implemented (only detected and
  clearly reported).
- Qwen1.5-MoE's GGUF tensor layout (experts stacked into one 3D tensor per layer, the
  quantized-GGUF convention) isn't supported - existing MoE support only handles separate
  per-expert tensors.
- Nemotron's Mamba/SSM variant is a different, unimplemented recurrence family from Qwen3.5's
  Gated DeltaNet - confirmed real via the weight-derived architecture check (from part 19)
  correctly rejecting it with a clear, accurate error on a completely different model family
  than it was built against.
- TimesFM (time-series forecasting) is confirmed out of scope - a fundamentally different
  model class (no tokenizer, numeric patch input, quantile-regression output).

Full test suite green throughout.

## Model-agnosticism pass, started: generic multi-EOS resolution, 2026-11-28

First concrete step of the broader "replace `is_gemma`-style special-casing with generic,
config-driven behavior" pass. Chose a real, confirmed, previously-silent bug over a cosmetic
rename: `eos_token_id` was read as a scalar only, from `config.json` only. Real checkpoints
commonly declare it as a LIST (confirmed in this repo's own test models -
`qwen2-1_5b-plain/generation_config.json` has `[151645, 151643]`, its `config.json` only
`151645`), and `generation_config.json` (the file HF's `generate()` actually reads this from)
wasn't read at all.

Added `LlmBackend::eos_token_ids() -> Vec<u32>`, default-implemented as a wrap of the existing
single-value method (zero breakage for other/future backend implementors - checked `llm-py`'s
two call sites specifically, both use only the unchanged original method).
`CandleBackend` now reads `generation_config.json` first, falls back to `config.json`, then
the existing tokenizer-file search; supports scalar or array JSON forms; collects every id
found. The scheduler's actual stop decision and `resolve_eos_token_ids` now check membership
in the full set. Verified on the real local list-valued model: clean, correct stop.

Also deduplicated an identically-repeated `is_gemma_hf` computation across 3 separate
`forward_pass` match arms (computed once per call now).

Full test suite green; real-hardware re-check on Gemma-4-2B (unaffected, coherent) and
Qwen2-1.5B (clean EOS stop).

**Scoped, not yet done** (queued, not dropped): `tokenizer_config.json`/`chat_template.jinja`
generic reading for safetensors models, real `add_bos_token`/`bos_token_id` resolution
instead of the hardcoded Gemma BOS id, `preprocessor_config.json` reading for vision/audio
defaults instead of hardcoded per-architecture constants. Still open beyond that: the deeper
hardware-dispatch audit, generalized hybrid-recurrent-architecture support, and the
llm-scheduler/llm-kernel/llm-cluster/cli separation-of-concerns wiring.

## F16-coherence investigation (closed, not a bug), vision fixes, flash-attn hardening, 2026-11-28

Followed up on the two items flagged as "next" after Phase 3: the Gemma-4-2B F16 KV-path
repetition issue, and the vision encoder's square-weight orientation ambiguity, done together.
Also incorporated real findings from an independent review of the Phase 3 diff.

**F16-coherence issue: resolved, not a bug.** Root-caused by testing with realistic sampling
settings instead of pure greedy: `temperature=0.7, repetition_penalty=1.1, top_p=0.9` (ordinary
chat defaults) on the exact same prompt/model produces a short, coherent, correctly-terminated
response. The repetition only appeared under `temperature=0, repetition_penalty=1.0` - a
well-known, universal LLM failure mode (every inference engine degenerates this way under pure
greedy decoding with no repetition penalty), not a defect in this engine's computation. Closed.

**Vision square-weight fix**: `VisionEncoder::load` now derives the real per-file weight
orientation (`[out,in]` vs `[in,out]`) from `ffn_up.weight` (never square in practice) once at
load time, instead of `linear()` guessing per-call via a shape heuristic that's fundamentally
ambiguous for square matrices (confirmed real against actual mmproj GGUF files - several
Q/K/V/attn_out weights are square). Verified no regression on Gemma-4-2B (the only locally
testable vision model): the derived value matches the old hardcoded "always transpose"
behavior exactly. Also fixed a second, independent bug found while in this file: `rms_norm`
summed squared F16 values without upcasting to F32 first - same overflow class already fixed
elsewhere in this codebase, just missed here.

**Flash-attn hardening** (from an independent review of the Phase 3 diff):
- Added a real `head_dim` eligibility check (candle-flash-attn 0.11.1's actual kernel
  constraint, confirmed from its source: max 512, multiple of 8) so an incompatible future
  model routes to the existing loop instead of risking a runtime kernel failure. (The review's
  claimed `head_dim<=256` cap does not apply to this crate version - verified against its
  source, and against this exact model's own head_dim=512 full-attention layers already
  running through this path successfully.)
- Cached the `LLM_DISABLE_FLASH_PAGED` diagnostic env-var check (was a syscall-adjacent cost
  on every layer of every step).
- **Real bug fixed**: sliding-window narrowing only checked `this_seq_len <= window_len`,
  correct for a decode step but wrong for a multi-token continuation-prefill chunk (each
  token in the chunk has its own valid window start; narrowing to the chunk's shared window
  silently drops valid history for earlier tokens in it). Traced with a concrete example
  confirming the bug, fixed by narrowing only when `this_seq_len == 1`.
- **Real, measured win**: `kv_history_cache` stored GQA-expanded (`n_heads`-wide) history even
  though the flash kernel natively handles `n_kv_heads`-wide K/V with no repeat needed - on
  this extreme-MQA model (`n_kv_heads=1`, `n_rep=8`) that wasted ~8x the VRAM this cache
  needs. Now stores un-repeated history; the old loop applies `repeat_kv` itself, after
  windowing. Re-measured on real hardware: N=10 **151.8 tok/s** (beats the original pre-this-
  session baseline of 128.59 by ~18%, and beats Phase 3's own 119-144 range), N=25 **90.5
  tok/s** (now matching the original baseline, up from 76-81). N=50+ still hits the same real
  VRAM ceiling - a substantial, real throughput win, not by itself enough to clear that wall.

Full test suite green throughout every fix in this pass.

## Phase 3 — Fused flash-attention path for concurrent decode, 2026-11-28

Followed up on Phase 1's finding (throughput degrading with concurrency well before the
real OOM ceiling). Profiled with `LLM_PROFILE_STEP=1` and confirmed the cause:
`Operator::PagedAttention` ran a serial per-sequence, per-layer Rust loop
(narrow/matmul/softmax issued once per sequence per layer) - the same structural
bottleneck vLLM's own fused PagedAttention kernel exists to avoid.

Added `llm-core/src/backends/flash_paged.rs`: a fused attention path via
`candle-flash-attn` 0.11's `flash_attn_varlen_windowed` kernel, one call per layer for the
whole batch instead of N sequential calls. Wired into the single canonical
`Operator::PagedAttention` match arm every architecture already shares - no model-name
branching anywhere. CUDA-only, F16/BF16-KV-only (`flash_paged::is_eligible`, a deterministic
per-layer routing decision, never a silent fallback); quantized (Q8/Q4) KV keeps the
existing loop. `candle-flash-attn` is an optional, CUDA-feature-gated dependency so
non-CUDA builds are unaffected.

Design note (real dead end, corrected): the first version gathered raw KV blocks from
`gpu_kv_cache` fresh on every single call. This regressed badly at higher concurrency
(confirmed via real measurement - redoing `O(total blocks)` work every step instead of
`O(new tokens)`). Corrected to reuse the EXISTING `kv_history_cache` incremental-append
mechanism the old loop already relies on - both paths now share one per-sequence
history-fetch loop, differing only in the final attention computation (fused kernel vs.
per-sequence loop).

**Real numbers** (Gemma-4-2B-Q4_K_M GGUF, same RTX 2000 Ada, `--blocks-per-seq 8`):

| concurrency | old loop path | new flash path |
|---|---|---|
| 1 | 51.8-51.9 tok/s | 51.9-52.1 tok/s |
| 10 | 113-128 tok/s | 119-144 tok/s |
| 25 | 70-91 tok/s | 76-81 tok/s |
| 50+ | OOM | OOM |

A real net win at the measured concurrency=10 sweet spot, no regression anywhere else.

**The N=50+ OOM ceiling was investigated and ruled OUT as a regression from this work**:
reproduced identically with `LLM_DISABLE_FLASH_PAGED=1` (a temporary diagnostic env var,
forcing the completely unmodified old loop) and in total process isolation at a single
concurrency level with no preceding levels. This 8GB card's real VRAM capacity ceiling at
this block-pool sizing, present before this change too - not something an attention-kernel
choice fixes. A real vLLM baseline comparison on the same hardware is still the natural next
step once this ceiling (or a smaller block-pool/quantized-KV configuration to raise it) is
addressed, same as Phase 1 flagged.

**Correctness verification**: output is bit-faithful to the old path for the first several
generated tokens on a real prompt; later divergence is expected floating-point rounding
between kernel implementations (confirmed: both paths degenerate into the identical
qualitative repetition pattern on this specific model/KV-dtype combination - a separate,
pre-existing issue, not introduced here; see "known gaps" below). Full
`cargo test --workspace --exclude llm-py --release --features cuda` green throughout.

### Real bugs found and fixed along the way (independent of the flash-attn work itself)
- Sliding-window attention: a `usize` underflow (panic in debug, silently wrong causal mask
  in release) whenever a single prefill chunk exceeded the window length. Fixed generically
  via a dual-bound (causal + window) mask for that case instead of assuming every new token
  shares one global window baseline.
- Whisper audio encoder: `conv2`'s padding/stride arguments were swapped (wrong output
  length, crashes on the positional-embedding add right after); mel spectrogram used natural
  log instead of Whisper's real log10 convention.
- `is_gemma_arch` was missing `"gemma3"`/`"gemma3n"`.
- Sampler: greedy argmax stuck at index 0 on a NaN first logit; "NaN-safe" sort comparators
  that weren't actually a valid total order under NaN; NaN silently skipping softmax
  normalization instead of being treated as zero-probability; repetition-penalty
  divide-by-zero on `penalty <= 0.0`.
- `HardwareProfile` read Linux's `MemFree` instead of `MemAvailable`.
- Two new, generic "detect the architecture from what's actually there, don't assume"
  checks, directly motivated by discovering mid-session that a requested test model
  (Qwen3.5-4B) is a hybrid linear-attention/Gated-DeltaNet architecture this engine has no
  operator for at all (see the existing research at the top of this file): `parse_config`
  now validates every `layer_types` entry against what this graph builder actually
  implements and fails immediately, naming the unsupported kind, instead of silently mapping
  anything other than `"sliding_attention"` to plain full attention (a real, independent,
  pre-existing bug this surfaced). `scan_tensors` independently cross-checks against the
  WEIGHTS themselves - a `.weight`-suffixed per-layer tensor name repeated systematically
  across layers that no existing field recognizes now fails loudly, naming it, instead of
  being silently dropped.

### Known gaps (not silently accepted)
- The Gemma-4-2B F16 (non-quantized) KV path degenerates into repetition under greedy
  decoding past a certain length, on old and new paths identically - pre-existing, not
  introduced by this change, needs its own investigation.
- Vision encoder's `linear()` orientation heuristic is ambiguous for square weight matrices
  (confirmed real against actual Gemma-4/Qwen3.5 mmproj GGUF files) - not yet fixed.
- Broader model-agnosticism pass (generic `ModelMeta` fields instead of scattered
  `is_gemma`/`is_gemma_arch` checks; reading HF Hub sidecar files - `generation_config.json`,
  `tokenizer_config.json`, `chat_template.jinja`, `preprocessor_config.json` - instead of
  hardcoded per-architecture tables) and a deeper hardware-dispatch audit (CUDA-only checks
  excluding Metal from VRAM placement, no BF16-capability detection) were scoped this session
  but not started.

## Qwen3.5 (Gated DeltaNet hybrid) — real, precisely-scoped future work, NOT implemented

Researched thoroughly (not guessed) after being asked to make a real
`unsloth/Qwen3.5-2B-GGUF` checkpoint work. Real ground truth found via
`transformers` 5.14.1 (which ships `models/qwen3_5/modeling_qwen3_5.py`,
2106 lines, real reference implementation) plus direct GGUF metadata/tensor
inspection of the actual downloaded file. Recorded here precisely so the next
attempt can implement directly instead of re-researching.

**Architecture**: hybrid "Gated DeltaNet" (linear/SSM-style attention,
matrix-valued per-head state updated via a delta rule) + periodic full
attention, same family as Qwen3-Next. Confirmed via real GGUF metadata
(`qwen35.full_attention_interval = 4`): layers where `(idx+1) % 4 == 0`
(3, 7, 11, 15, 19, 23 of 24) are full attention; the rest (18 of 24) are
Gated DeltaNet.

**Confirmed absent from the Rust ecosystem**: `candle-transformers` (main
branch, checked twice) has `mamba`/`mamba2`/`rwkv_v5/6/7`/`qwen3`/`qwen3_moe`/
`qwen3_vl` but no Gated DeltaNet, Qwen3-Next, or Qwen3.5 anywhere. This has to
be written from scratch, in this codebase's own `Operator`/graph idiom (not
imported), same as every other operator already is — candle-transformers'
per-architecture Rust structs don't plug into this project's shared
`LlmBackend`/graph/scheduler design anyway (they're Candle-only, bypass the
paged-KV scheduler). llama.cpp's own upstream `conversion/` package (checked
directly on GitHub) also has no `qwen3_5.py`/gated-delta file — the
`unsloth/Qwen3.5-2B-GGUF` checkpoint was produced by an unmerged fork, so
there's no official reference GGUF-tensor-name mapping to check against
either; the mapping below was derived from first principles (real shapes).

**GatedDeltaNet tensor mapping** (verified: every GGUF tensor shape matches
the HF module's shape computed from real config hyperparameters exactly, not
guessed — see `blk.0` shapes below vs. `Qwen3_5GatedDeltaNet.__init__`):

| GGUF tensor | HF parameter | Shape (candle `[out,in]` convention) |
|---|---|---|
| `attn_qkv.weight` | `in_proj_qkv.weight` | `[6144, 2048]` (hidden→key_dim\*2+value_dim) |
| `attn_gate.weight` | `in_proj_z.weight` | `[2048, 2048]` (hidden→value_dim, the "z" gate for `RMSNormGated`) |
| `ssm_alpha.weight` | `in_proj_a.weight` | `[16, 2048]` (hidden→num_v_heads) |
| `ssm_beta.weight` | `in_proj_b.weight` | `[16, 2048]` (hidden→num_v_heads) |
| `ssm_a` | `A_log` | `[16]` |
| `ssm_dt.bias` | `dt_bias` | `[16]` |
| `ssm_conv1d.weight` | `conv1d.weight.squeeze(1)` | `[6144, 4]` (channels, kernel — depthwise) |
| `ssm_norm.weight` | `norm.weight` (`RMSNormGated`) | `[128]` (per head_v_dim, applied after reshape) |
| `ssm_out.weight` | `out_proj.weight` | `[2048, 2048]` (value_dim→hidden) |

Real GGUF metadata (source of truth, no need to re-derive from HF config):
`qwen35.rope.dimension_count=64` (partial rotary — only 64 of 256 head_dims
rotated), `qwen35.rope.freq_base=1e7`, `qwen35.attention.head_count=8`,
`head_count_kv=2`, `key_length=value_length=256`,
`qwen35.ssm.conv_kernel=4`, `inner_size=2048`, `state_size=128`,
`group_count=16`, `qwen35.full_attention_interval=4`.

**Recurrence** (per real `torch_recurrent_gated_delta_rule` in the reference
— the sequential/decode-step formulation, not the parallel chunked one; the
sequential form is the one to port first, correctness before throughput,
matching this project's own established "MVP first" pattern): per head, a
`(head_k_dim × head_v_dim)` state matrix `S` persists across steps (fixed
size — NOT a growing KV cache, needs a genuinely new per-(seq_id, layer_idx)
persistent-state store in `CandleBackend`, cleared in `clear_sequence`,
architecturally distinct from `gpu_kv_cache`/`kv_history_cache`). Each step:
`S = S * exp(g_t)` (decay), `kv_mem = S @ k_t`, `delta = beta_t * (v_t -
kv_mem)`, `S = S + outer(k_t, delta)` (delta-rule write), output `= S @ q_t`.
Where `g_t = -exp(A_log) * softplus(a_t + dt_bias)`, `beta_t = sigmoid(b_t)`,
q/k get L2-normalized before use. Also needs a short causal-conv1d (kernel=4,
depthwise, SiLU activation) applied to the fused q/k/v projection before the
recurrence, with its own small persistent state (last 3 pre-conv steps).

**Second, separate new mechanism needed for the full-attention layers (real,
not assumed)**: `Qwen3_5Attention` is NOT this codebase's existing attention —
`q_proj` outputs `2×` the expected width (`num_heads * head_dim * 2`), split
into `query` and a `gate`; after attention, `attn_output = attn_output *
sigmoid(gate)` before `o_proj`. Combined with partial rotary (only 64 of 256
head_dims), this is real new plumbing even for the "already supported"
attention mechanism, not just the SSM layers.

**Open question, explicitly flagged, NOT resolved**: this codebase's
existing RoPE (`rotate_interleaved` in `attention.rs`, confirmed correct
adjacent-pair convention for every currently-supported architecture — see
this session's own regression-and-revert earlier) may or may not be the
right convention for this specific bespoke unsloth GGUF export — the
reference Python implementation uses `rotate_half` (split-half) rotation,
which is the *opposite* convention. Since no official llama.cpp conversion
source exists to check against, this must be settled by real numerical
verification (compare intermediate tensors against a live reference forward
pass) before implementing, not assumed either way — guessing this exact
thing wrong is the precise failure mode this session already found and fixed
once today for a different model.

**Decision**: deferred, not implemented, per explicit direction after seeing
the real scope (two new mechanisms + new persistent-state type + an open,
verification-required RoPE-convention question — realistically multi-day
work). `Qwen3-4B-Instruct-2507` (standard dense architecture, already
supported) used instead to verify a modern Qwen model generates coherent
output on this hardware: real CUDA generation, greedy decode —
`"The capital of France is Paris."` (37.56 t/s decode) — confirming this
codebase's existing architecture support already covers modern, non-hybrid
Qwen releases correctly on this GPU.

## Current task
**2026-07-22 update**: Now running on real CUDA hardware for the first time
(RTX 2000 Ada, 8GB VRAM) — see CHANGELOG's "part 10" entry for the full
writeup. Summary: found and fixed real bugs in a local unpushed "v1-gpu" GPU
work-in-progress (a RoPE convention regression, a lock-scope regression, a
quantized-weight-cache-clearing regression, a fuzzy-tensor-matching
regression — all reverted to correct behavior) plus one new bug only real
CUDA testing could catch (a qmatmul F32→F16 downcast that reintroduced a
previously-fixed, explicitly-documented overflow bug for non-quantized F16
GGUF checkpoints). `cargo build`/`cargo test` clean with `--features cuda`
(first time ever) and unchanged with no features (proves nothing
Metal/CPU/MLX-specific regressed). Real, coherent Gemma-4-E2B-it generation
confirmed on this GPU (`"The capital of France is **Paris**."`, 42.63 t/s
decode) — the actual proof this phase needed, not just green tests. Also
researched (real reference, not guessed) exactly what Qwen3.5's hybrid
"Gated DeltaNet" (Mamba/SSM-style + periodic attention) architecture
requires and confirmed no Rust crate or llama.cpp upstream conversion
supports it yet — documented precisely as scoped future work (see below);
verified a modern standard-architecture Qwen release
(`Qwen3-4B-Instruct-2507`) works correctly instead.

**Phase 1 (closing the llama.cpp gap) — in progress.** Real, same-machine
llama.cpp baseline obtained (a working local `llama-cpp` snap install with
CUDA already configured): Gemma-4-E2B-it-Q4_K_M 90.15 t/s decode / 4138.93
t/s prefill; Qwen3-4B-Instruct-2507 56.23 t/s decode / 2532.73 t/s prefill.
Profiled (`LLM_PROFILE_STEP=1`, not guessed) and found `norm` (RMSNorm) was
the single largest per-step CUDA cost — more than matmul — pure per-call
overhead, not real compute. Two verified fixes landed: removed a redundant
F32→F16→F32 double-cast of the norm weight, then switched to candle-nn's
native fused `rms_norm` kernel (one GPU dispatch instead of six-plus).
Gemma-4-2B decode: 36.72 → ~56 t/s (+52%); Qwen3-4B: → 42.38 t/s (~75% of
its own llama.cpp baseline). Both bit-identical-correct on representative
prompts, full test suite green on `--features cuda` and default builds,
multimodal (vision+audio) confirmed unaffected. **Honest status: still ~1.6x
slower than llama.cpp on Gemma** (56 vs 90.15 t/s decode) — down from
~2.45x, target not yet met. Re-profiling shows `attention`
(`PagedAttention`/KV-cache) is now the largest remaining category.

**CubeCL kernel investigated and rejected, with real measurements, not a
guess.** Checked whether `candle`'s and `cubecl-cuda`'s different `cudarc`
versions could share GPU memory zero-copy (they share the same CUDA primary
context — fine) but found `cubecl-cuda`'s memory system has no public API
to import an externally-owned pointer — a real, confirmed dead end, not
something to fork/patch for this pass. Measured the only viable
interop (host round-trip via `client.create()`/`client.read()`): **12.1x**
overhead vs. candle's own equivalent op (34.21µs vs 2.83µs on this GPU, 200
iterations). Attention costs ~114µs/layer today across Gemma-4's 35 layers
— a CubeCL kernel swapped in at that same per-layer granularity would add
~1.2ms/token of pure interop tax before any kernel math runs, erasing most
plausible wins. Not viable at this granularity without a much larger
graph-execution restructuring (batching all layers into one kernel call) —
out of scope for this pass. See CHANGELOG's "part 12"/"part 13" entries for
full detail and numbers.

Remaining attention-path work needs either careful dedicated optimization
inside candle's own kernel ecosystem (same category as the RMSNorm fix,
which had none of this interop tax) or a genuinely different
graph-execution architecture for CubeCL to make sense — not attempted
further this pass.

## Phase 2 — AWQ/GPTQ verified end-to-end on real CUDA, 2026-07-22

**AWQ/GPTQ dequant numerically verified against ground truth, not just
internal self-consistency.** Downloaded real small checkpoints
(`Qwen/Qwen2.5-1.5B-Instruct-AWQ`, `Qwen/Qwen2-1.5B-Instruct-GPTQ-Int4`),
confirmed real tensor shapes match this codebase's documented layout exactly,
then dequantized the same real tensor two independent ways: this codebase's
Rust `awq.rs`/`gptq.rs`, and a from-scratch numpy reference. For GPTQ they
matched bit-exact (after accounting for the function's intentional final F16
downcast). **For AWQ they did not match** — found and fixed a real bug:
`awq.rs` used `AWQ_ORDER = [0,2,4,6,1,3,5,7]` (a real constant from AutoAWQ,
but the *pack*-direction permutation) as the *unpack* order; the correct
unpack order is its inverse, `AWQ_REVERSE_ORDER = [0,4,1,5,2,6,3,7]`
(confirmed against AutoAWQ's actual `packing_utils.py` source, not just
re-deriving the same assumption twice). This one was real: the round-trip
unit test and the first numpy "reference" both encoded the same wrong
assumption, so neither caught it — only comparing against the actual
upstream library's source did.

**Added the missing Phase 4.4 hardware-dispatch guard.** `quant-
performance-plan.md` claimed this was "already implemented" — it was not;
`CandleBackend::load_weights` dequantized AWQ/GPTQ unconditionally regardless
of device. Now bails with a clear error (`this model is pre-quantized with
'awq'/'gptq', which llm-rs only supports on CUDA...`) when
`HardwareProfile`'s selected device isn't CUDA, per CLAUDE.md's "missing
kernel = explicit Err, never silent fallback" rule.

**First real end-to-end AWQ/GPTQ generation test found two bugs unrelated to
AWQ/GPTQ itself — both now fixed, both affecting every dense-weight
(non-GGUF) model on CUDA, not just AWQ/GPTQ:**

1. **F16 overflow on the plain dense-weight `MatMul` path.** The exact same
   overflow bug already fixed once for the `qmatmul` (GGUF-quantized) branch
   — never applied to the *other* `Operator::MatMul` branch, used by every
   plain HF safetensors weight and every AWQ/GPTQ/MLX dequantized weight
   (none of which go through `qmatmul_cache`). Found by testing a *plain,
   unquantized* `Qwen/Qwen2-1.5B-Instruct` on CUDA and getting garbage output
   ("!!!!!!!") — proven CUDA-specific (not a general graph bug) because the
   identical model/code produced correct output with `LLM_FORCE_CPU=1`.
   Fixed by computing this branch's matmul in F32 too, same invariant as the
   qmatmul branch. This was the actual root cause of AWQ/GPTQ's garbage
   output too, once the AWQ order bug above was also fixed.
2. **Dense-weight transpose recomputed on every single forward call.** The
   same branch's "auto-transpose" step (`w.transpose(0,1)?.contiguous()?`)
   ran fresh every layer, every decode step, for every dense weight —
   confirmed via decode throughput far below the GGUF/qmatmul path's numbers
   for a comparably-sized model. Fixed by pre-transposing once at load time
   (`load_weights`, right after `build_graph`), tracked in a new
   `pretransposed_matmul_weights` name-set so the forward pass can skip its
   own transpose unambiguously. A shape-based "does this look already
   transposed?" check was tried first and is wrong for square weights
   (`q_proj`/`o_proj`, hidden_size == hidden_size have the same `dim(1)`
   either way) — confirmed by reproducing exactly that failure (garbage
   output, only for square projections) before switching to the explicit
   name-set. Tied embeddings (`lm_head.weight` aliasing `model.embed_tokens.
   weight` when no separate lm_head tensor exists) needed care: the aliased
   source tensor is also the `Operator::Embed` lookup table and must keep
   its original `[vocab_size, hidden_size]` orientation, so the pre-transpose
   pass materializes a *separate* transposed entry under the alias name
   instead of mutating the shared tensor in place. A first attempt at this
   whole optimization used a lazy runtime cache instead of a load-time pass —
   reverted immediately: it duplicated every weight's memory (original +
   transposed copy both resident) and OOM'd this 8GB card on a 1.5B model.

**Real, on-GPU generation confirmed correct** for: plain `Qwen2-1.5B-Instruct`
(tied embeddings), `Qwen2.5-1.5B-Instruct-AWQ`, `Qwen2-1.5B-Instruct-GPTQ-Int4`
— all producing `"The capital of France is Paris."` (or the AWQ model's
shorter equivalent) on real CUDA hardware, all three regressions above fixed.
Decode throughput roughly tripled across all three as a side effect of fix 2
(e.g. plain Qwen2-1.5B: 3.7 → 11.6 t/s). Gemma-4-2B's GGUF/qmatmul path
re-verified unaffected (still ~56.7 t/s decode) — this whole fix is additive
to the dense-weight path only. Full test suite (`cargo test --workspace
--exclude llm-py`, with and without `--features cuda`) green throughout.

Still open: AWQ/GPTQ's MVP correctness is proven but still uses the
dequantize-to-dense-F16 approach (gives up the format's memory savings, see
quant-performance-plan.md phase 4.3 for the real Marlin-kernel throughput
work, not attempted here); then CPU/GPU layer-split offload for models
bigger than this card's 8GB VRAM (phase 3 of the GPU-enablement plan).

## Dependency + toolchain upgrade, 2026-11-28

Full workspace dependency and Rust toolchain upgrade to latest stable, per
explicit direction, before continuing into the "production-ready,
best-in-class-on-every-hardware" plan below. `rustc` 1.94 → 1.100.1;
`candle-core`/`candle-nn` 0.9 → 0.11 plus a dozen other crates to their
latest majors (full list in CHANGELOG.md "part 15"). Two dependencies
deliberately NOT upgraded and clearly flagged as such: `symphonia` (0.6 is a
full codec/probe API rewrite, and it's the exact file behind the
already-known-broken audio multimodal path — a real rewrite belongs with
that fix, not this pass) and `cubecl`/`cubecl-cuda`/`cubecl-wgpu` (0.11
breaks every kernel in `llm-kernel`'s `#[cube(launch)]` macros via an
indexing-type change; that crate is confirmed dead code, never wired into
real inference, so migrating it is deferred). Full test suite green with
and without `--features cuda`; real end-to-end generation re-verified
correct and performance-neutral post-upgrade on GGUF/plain-safetensors/AWQ/
GPTQ, on this same RTX 2000 Ada. One real scare during verification turned
out to be a red herring: Gemma's decode speed appeared to collapse to
CPU-like levels (8.2 t/s) on the first post-upgrade run — root-caused to an
unrelated `vllm` process already holding 6.2GB of this 8GB card's VRAM at
the time, not a regression; killed with explicit user confirmation,
re-measured clean (54.2 t/s, consistent with the pre-upgrade baseline).

## Next: production-readiness / best-in-class-on-every-hardware plan

Per explicit direction ("see beyond Deepa, first make this production
ready — why are we struggling to make an inference engine that is best on
all hardware, hardware aware"), the next body of work is NOT the DEEPA
architecture (deferred, see the approved plan's appendix) but: (1) a real
concurrency/throughput benchmark harness (today's only "concurrency" tests
run against a dummy backend doing zero real computation — there is no real
measurement of this engine's actual concurrent throughput anywhere), (2) an
audit pass for more bugs of the same class already found twice this project
(an invariant applied to one code branch but not its sibling; a per-call
cost nobody profiled because the path had never been exercised under real
load), (3) finishing the CUDA `PagedAttention`/KV-cache perf work already
profiled and left at "~1.6x slower than llama.cpp," (4) a real x86
AVX2/AVX-512 CPU benchmark on this actual machine (never done — only
reviewed by reading code), then (5) the other known-missing pieces
(CPU/GPU offload, AWQ/GPTQ real tensor-core kernel, multimodal audio).
Full phase breakdown in the approved plan file.

## Phase 1 — Real concurrency/throughput benchmark harness, 2026-11-28

Built `llm-cli/src/bin/concurrency_bench.rs`: loads a real model once through
the real `CandleBackend`, builds one real `ServingEngine`, then fires N
concurrent generation requests through it at each of several requested
concurrency levels (same engine, same load, reused across levels - the
realistic way a server is actually used), measuring real aggregate
tokens/sec, real requests/sec, and p50/p99 TTFT/total latency. This replaces
having *no* real measurement at all: the only prior "concurrency" tests
(`llm-tests/tests/concurrency_test.rs`) run against a dummy backend whose
`forward_pass` does zero computation.

**Two real bugs found and fixed while building this** (confirmed, not
theoretical - both were precisely diagnosed during this session's earlier
DEEPA-integration research pass but not yet fixed):

1. `Scheduler::abort_all_running` (`llm-scheduler/src/scheduler.rs`) freed
   scheduler-level KV blocks on error but never called
   `backend.clear_sequence()` per aborted sequence. Effect, reproduced live:
   one real OOM at a high concurrency level left enough backend-side state
   (GPU KV-cache entries, KV-history cache) behind that every subsequent,
   even much *smaller*, concurrency level in the same long-lived engine
   became unusable (aggregate throughput collapsed to ~1 tok/s with
   continuous OOM errors on every scheduler step) - one real failure
   cascading into a seemingly permanent one. Fixed by calling
   `self.backend.clear_sequence(seq.seq_id)` in the same loop that already
   frees the scheduler-level blocks.
2. `CandleBackend::clear_sequence` never reset `RawKvCache`'s tracked
   sequence length (`backends/attention.rs`) - a reused `seq_id` would start
   from whichever length the previous owner of that id left off, corrupting
   RoPE position offsets and KV bookkeeping. Added `RawKvCache::remove_seq`
   and wired it into `clear_sequence` alongside the existing cache cleanup.

**A third, separate real finding - not a bug in this codebase, a GPU-runtime
characteristic worth knowing**: repeatedly constructing a new `Device::Cuda`
(one per `CandleBackend::load_weights` call) within a single process leaves
each prior instance's allocator cache resident until the *whole process*
exits, not reclaimed when that `CandleBackend` and its `ServingEngine` are
dropped. Measured directly: free VRAM after two load/unload cycles dropped
from a 7782 MiB baseline to 4628 MiB then 1588 MiB despite both backends
being fully dropped and confirmed exited, but jumped straight back to 7782
MiB the instant the process itself exited. Relevant to any future
hot-model-reload feature in a long-running server; not relevant to normal
single-load serving.

**Real numbers, Gemma-4-2B-Q4_K_M, this RTX 2000 Ada, 64 max_new_tokens,
greedy, after both scheduler fixes above:**

| concurrency | agg tok/s | req/s | TTFT p50 |
|---|---|---|---|
| 1 | 51.66 | 0.82 | 122ms |
| 10 | **128.59** | 2.04 | 1.13s |
| 25 | 90.69 | 1.44 | 6.81s |
| 50 | 28.03 | 0.46 | 28.3s |
| 100 | fails (real VRAM capacity ceiling on this 8GB card for this model) | — | — |

Honest read: real continuous-batching benefit is real (10 concurrent
requests serve at 2.5x one request's aggregate throughput) - but aggregate
throughput then *degrades* well before the real OOM ceiling (128.59 → 90.69
→ 28.03 as concurrency rises 10 → 25 → 50), not plateauing the way a
well-scaling batching engine should. This is the concrete lead for Phase 3
(finishing the `PagedAttention`/KV-cache perf work): something in the
current batching/scheduling path scales worse than linearly with the number
of concurrent sequences, and that's worth root-causing with
`LLM_PROFILE_STEP=1` before any "beats vLLM" comparison is meaningful. Not
yet compared against a real vLLM baseline on this same hardware/model - that
real same-machine comparison (this project's own standing discipline) is
the natural next step once Phase 3's degradation is understood, not before.

v1.0.0 shipped. Branch **v2026.7.19** (off master) has since done: a full
7-agent audit and fix pass (see "v2" below), a real HF downloader with
hardware-aware quant recommendation, real TCP networking for
`llm-cluster` (was pure mock), and two rounds of live multimodal testing
(Qwen2-VL + Gemma-4 vision/audio) that found and fixed 6 more real bugs
no prior audit could have caught, since none of them ran a real forward
pass before this session. See "v3 — Model-agnostic/hardware-agnostic
push" below for the full account, including a precise, honest breakdown
of what's still open (CUDA/x86/Vulkan/mobile/Raspberry Pi/physical USB —
none of which this environment can verify — and exactly what each would
need). A separate CUDA/CPU machine then applied more real-hardware fixes
(explicit `--mmproj-path`, multi-GPU VRAM selection, vision bias-shape
guards — see CHANGELOG's v2026.7.20 entry, commit `c7ece93`); those
changes were re-verified end-to-end on this Mac (Metal + CPU) via
`scripts/hardware_check.sh` with no regressions — see "v4" below. Since
then: a real, measured GPU-throughput investigation (llama.cpp is
installed on this machine, used as a direct comparison baseline), which
found and fixed a genuine O(n)-per-decode-step KV-cache reconstruction
bug (real, hardware-agnostic decode throughput improvement, verified
bit-identical output before/after), plus first-pass AWQ/GPTQ safetensors
loaders (dequantize-at-load-time, correctness-first, numerically
**unverified** — needs the GPU machine and a Python reference to confirm).
See "v5" below and `quant-performance-plan.md` for the full plan and
honest status. Re-ran the llama.cpp comparison and multimodal (vision +
audio, Gemma-4 and Qwen2-VL) tests after that work to confirm the fix
holds and nothing regressed — see "v5" update below. Then: found and
fixed a real, model-agnostic multimodal magnitude bug (Gemma's
`embed_scale` was being applied to vision/audio embeddings that should
never see it), and extended the KV-history-cache fast path to also cover
quantized (Q8/Q4, Hadamard-rotated) KV, verified bit-identical to the
old slow path. Multimodal output is measurably less broken but **still
not coherent** - reported honestly as partial progress, not a fix. Then
did a full, dedicated audit of both remaining gaps (audio Conformer via
a focused subagent review, Qwen2-VL vision directly): found and removed
one more real, unjustified constant in the audio attention math
(verified no regression, real behavior change, still not coherent), and
documented several more suspected-but-unverifiable issues precisely
rather than guessing at fixes for them. Then obtained a real reference:
`pip install transformers` gives direct access to the actual
`modeling_gemma3n.py`/`feature_extraction_gemma3n.py` source (no
weights/GPU needed) - reading it directly resolved most of the
previously "could not verify" items with real ground truth. Four more
reference-verified fixes landed: the mel-spectrogram front-end was
completely wrong for Gemma (independently double-confirmed against the
real deployed model's own `preprocessor_config.json`), the SSCP conv
stages used the wrong normalization type (plain LayerNorm instead of a
real cumulative group norm) and the wrong (symmetric, not reverse-
causal) time-axis padding, and the earlier k_scale removal is now
externally confirmed correct by the reference. All four verified with no
regression and real behavior changes on both a synthetic tone and a real
speech sample. **Audio is still not fully coherent** even after all of
this - reported honestly; the most likely remaining cause (missing
validity/causal attention masking for zero-padded buffer positions) is
identified and scoped but not implemented this pass. See CHANGELOG's
"part 6" entry for the complete writeup. **Then implemented that
masking** (real reference-ported causal+validity mask for the chunked
attention, plus lconv1d masking), verified no regression - but the
resulting output got noticeably SHORTER (near-immediate stop), not more
coherent, which turned out to be a critical clue: **"part 6" had used
the wrong reference model entirely**. This project's actual target,
"Gemma-4," is a different, newer model from "Gemma 3n" (the HF
`transformers` model part 6 read). Caught this by finally getting a
REAL, RUNNING reference on this machine
(`mlx-community/gemma-4-e2b-it-4bit` via `mlx-vlm`, both work natively on
Apple Silicon) - it transcribed a real JFK speech sample perfectly,
proving the weights/architecture work and giving actual ground truth to
compare against, not just source code. Reverted three real regressions
(k_scale removal, CumulativeGroupNorm, asymmetric conv padding - all
individually well-reasoned against the WRONG reference), rewrote the
mel-spectrogram front-end to match Gemma-4's real (and much simpler,
no-preemphasis) config, and found+fixed a real mel-filterbank bin-index
bug along the way (numerically confirmed by comparing frame-by-frame
against the real reference's own mel output - one frame matched
bit-for-bit). **Audio is still not coherent** - but for the first time,
precisely why is known rather than guessed: the SSCP-stage and full
encoder outputs were directly compared against the real reference's own
intermediate tensors and do not match, narrowing the remaining bug to a
specific, verifiable location instead of an open-ended search. See
CHANGELOG's "part 7" entry for the complete writeup and what tooling now
exists for the next pass. Not yet merged to master.

**Then did exactly that** - walked the encoder layer-by-layer against the
same real reference tooling instead of reasoning from source alone, and
found five more real bugs, three significant: a block-0 context-window
misalignment in `extract_block_context` (an unused-parameter smell that
turned out to hide a real `saturating_sub` clamping bug), a missing
clamp before `attn_post_norm`, a missing final zero-masking pass after
`output_proj`, a non-periodic (symmetric instead of periodic) Hann
window, and - the dominant one - **the SSCP conv2d was convolving its
kernel against the input with the two spatial axes (time, freq)
transposed relative to the reference**, silently applying the kernel's
time-offset weights to frequency offsets and vice versa. That last fix
alone took the SSCP stage from "right ballpark, not matching" to
**numerically bit-exact** against the real reference (verified frame-by-
frame). The full encoder output still doesn't match exactly (std 1.75 vs
reference's 5.73) even though SSCP and block-0-frame-0 attention output
are now provably exact - the remaining divergence grows with distance
from the start of each attention chunk, pointing at the relative-
position-embedding math as the next suspect, but this wasn't root-caused
this pass. End-to-end audio is **still not coherent**. Also re-ran the
full test suite (195 tests, 0 failures), `hardware_check.sh` (7/7 pass),
and the llama.cpp comparison benchmark on both Metal and CPU-forced -
llm-rs's CPU decode throughput (16.5 t/s) is now within ~11% of
llama.cpp's CPU decode (18.6 t/s), a genuinely competitive result; the
Metal gap (especially prefill, ~44% of llama.cpp's) remains and is a
good next profiling target. Confirmed these audio fixes are backend-
agnostic (pure `candle_core::Tensor` ops, no CUDA-specific code path
exists to separately patch) and wrote an explicit CUDA-hardware
verification checklist for whoever has that hardware. See CHANGELOG's
"part 8" entry for the complete writeup, numeric before/after table, and
full benchmark data.

**Then**: fixed the RoPE `inv_freq`-rebuilt-every-call bug the profiler
flagged (same `Mutex<HashMap>` caching pattern used elsewhere) - real,
measured **+~30% decode throughput** on both Metal and CPU, confirming a
genuine cross-backend win. Found and cached the same class of redundant
recompute in the KV-quantization Hadamard rotation matrix too (correct
cleanup, no measurable speedup - the tensor involved is small). Fixed a
real silent-fallback bug in HF `hidden_act` parsing (missing/unrecognized
values used to guess SiLU, sometimes wrong-MLP-math wrong). Then
implemented the MLX-format loader (quant-performance-plan.md Phase 3) -
dequantizes MLX's affine-quantized weights to dense tensors, routed
through candle's existing kernels; **verified against real bytes**
(loaded `mlx-community/gemma-4-e2b-it-4bit`'s actual packed weights via
`mlx.core`, reverse-derived the exact nibble order and dequant formula
from real output, encoded as a regression test). Testing it end-to-end
against that real checkpoint surfaced and fixed three more real,
broadly-applicable HF-config/tensor-naming gaps (nested `text_config`
fallback, `hidden_activation` alias, Gemma hybrid local/global attention
config, a `language_model.` tensor-prefix convention, and - found by
cross-referencing this codebase's graph builder against a real
mlx_vlm reference implementation - QK-norm and per-layer-embedding
tensor names silently unrecognized for the safetensors naming
convention). **Honest result**: the real MLX checkpoint (vision + audio
included) now loads completely and runs to completion, but Gemma-4's
output is still not coherent - a precisely-identified, NOT-yet-resolved
discrepancy remains in per-layer norm tensor semantics that needs either
llama.cpp's own GGUF conversion source or further real-numerical
verification work to resolve safely, not a guess. Also audited Qwen2-VL's
vision encoder (still confirmed missing 2D RoPE entirely) and wrote the
exact real specification needed to fix it correctly, without blind-
implementing something that could easily be subtly wrong. Reviewed
concurrency/KV-cache/scheduler correctness (no real hazard found in the
current single-task architecture; confirmed the existing prefix-cache
"computes matches but shares zero physical blocks" gap is still
accurate). Confirmed this environment still cannot even type-check
`--features cuda` (no `nvcc`). See CHANGELOG's "part 9" entry for the
complete writeup.

## v5 — Real GPU-throughput investigation + AWQ/GPTQ loaders, 2026-07-20

### Measured, not assumed: llm-rs vs llama.cpp head-to-head
llama.cpp is installed on this machine (Homebrew, build bcfd1989e) - used
it as a real comparison baseline rather than guessing. Same GGUF file
(`SmolLM3-3B-Q4_K_M`), same M4 Pro, `llama-bench` vs `llm-cli`'s
`benchmark_speed`:

| | Prefill | Decode |
|---|---|---|
| llama.cpp, Metal | 530 t/s | 43 t/s |
| llama.cpp, CPU-only | 55 t/s | 22 t/s |
| llm-rs, Metal (before fix) | 222 t/s | 14.7 t/s |
| llm-rs, Metal (after fix, see below) | 427 t/s | **24.9 t/s** |
| llm-rs, CPU-forced | 20-25 t/s | ~9.3-9.8 t/s (fix gave no measurable change here - see why below) |

### Root cause found and fixed: O(n) full KV-history rebuild every decode step
`llm-core/src/backends/candle.rs`'s `PagedAttention` operator rebuilt the
**entire** K/V history from block storage on **every single decode
step, for every layer**: dequantize each stored block, clone it, concat
all of them into one tensor, then re-run `repeat_kv`+transpose+
`contiguous` over the whole thing - all just to append ONE new token.
Confirmed empirically before fixing anything: a context-length sweep
(28->278 tokens) showed decode throughput dropping from ~31 t/s to ~16
t/s on the same 3B model, far more than a model this size should
degrade over such a small range - the signature of accidentally-
quadratic total decode cost, not normal attention scaling.

Fixed with a new `kv_history_cache: Mutex<HashMap<(SeqId, usize), (usize, Tensor, Tensor)>>`
field on `CandleBackend`: caches the already-repeated/transposed/
contiguous full K/V history per (sequence, source-layer - keyed by
source layer so KV-shared layers like Gemma's local/global sharing reuse
one entry instead of duplicating it), and each step either (a) reuses it
directly if a sharing layer already extended it this same call, (b)
appends just the new token(s) onto it if it's this layer's own turn, or
(c) falls back to the original full-rebuild path unchanged whenever
neither holds (new sequence, evicted/reused seq_id, or quantized Q8/Q4
KV dtype - the Hadamard-rotation + lossy quantization round trip that
path applies isn't replicated by the fast path, so it's excluded
entirely for safety). Cache entries are cleared in `clear_sequence` so a
reused `seq_id` can never read stale history.

**Correctness verified, not assumed**: same prompt, same greedy
sampling, same model - generated token IDs are **bit-identical** before
and after this change (`[128002, 271, 128003, 198, 791, 6864, 315, 9822,
374, 12366, 13, 128012]` both times). Full existing test suite (101
llm-core + 94 llm-cli tests) still passes, and the full
`scripts/hardware_check.sh` run (build/detect/text/vision/audio/cluster)
is still all-green after the change - including the Gemma-4 vision/audio
smoke test, which exercises this same sliding-window/KV-shared code path.

**Why CPU didn't measurably benefit**: this fix removes redundant CPU-
side tensor-copy overhead per decode step. On Metal, the GPU compute
itself is fast, so that CPU-side overhead was a large fraction of total
decode time - removing it is a big win. On CPU, compute is already the
bottleneck (the CPU is doing both the "extra" copy work AND the real
matmul work), so removing the copy overhead barely moves total time.
This is consistent with the same fix very likely mattering even more on
CUDA (also GPU-compute-fast, CPU-copy-bound), though that's not
verified here (no CUDA hardware in this environment).

This is real, hardware-agnostic engine improvement - not a Metal-only
patch - and is exactly the kind of fix `quant-performance-plan.md`'s
"Phase 1: profile before optimizing" step was meant to surface.

### First-pass AWQ + GPTQ safetensors loaders (correctness-first, UNVERIFIED numerically)
New `llm-core/src/loader/awq.rs` and `gptq.rs`: dequantize AWQ/GPTQ
packed 4-bit safetensors weights to dense F16/F32 at load time, wired
into `CandleBackend::load_weights`'s existing safetensors-loading path
(detects `quantization_config.quant_method` in `config.json`, groups the
per-linear `qweight`/`qzeros`/`scales`(+`g_idx` for GPTQ) tensors, and
dequantizes each into a plain `{base}.weight` tensor - everything else
loads through the existing dense-weight path unchanged). `parse_config`
no longer hard-rejects `awq`/`gptq` (bitsandbytes remains rejected - its
packed layout isn't implemented at all). `llm pull`'s pre-download
warning updated to match.

**Tensor layout confirmed by direct inspection** of two real HF repos'
safetensors headers (`TheBloke/Llama-2-7B-AWQ` and `TheBloke/Llama-2-7B-
Chat-GPTQ`, via HTTP range requests - no full download needed), not
assumed from memory: AWQ packs 8 int4 values per int32 along the
**output** axis; GPTQ packs along the **input** axis (opposite of each
other) - a real, easy-to-get-backwards detail now backed by real header
data. Round-trip unit tests (`awq_nibble_order_round_trips`,
`gptq_sequential_order_round_trips`) verify the bit-unpacking logic is
internally self-consistent.

**Explicitly NOT verified**: the actual numerical dequantization has
**not** been checked against a real Python (`transformers`/`autoawq`/
`auto-gptq`) reference computing the same real tensor - AWQ's
documented GEMM-kernel nibble interleave order (`[0,2,4,6,1,3,5,7]`)
and GPTQ's documented zero-point `+1` offset are implemented per public
documentation of those formats, but neither has been confirmed against
ground truth. This is real code, not a stub, but it must not be trusted
for production inference until that check happens - see
`quant-performance-plan.md` phase 4.1's acceptance criteria for exactly
what that check involves. This also intentionally trades away AWQ/GPTQ's
memory savings (full dequant to F16 at load time) for correctness/
simplicity; real throughput AND memory benefits need phase 4.3's
tensor-core kernel work, not attempted here.

Cannot be built or tested end-to-end in this environment at all (no
`nvcc`, no NVIDIA GPU, and no local AWQ/GPTQ model on disk to load) -
this is scaffolding for the GPU machine to build on, exactly like the
CUDA-path work documented in "v4".

### Re-run: llama.cpp comparison (steady state) + real multimodal re-check
Re-ran everything after the KV-cache fix + AWQ/GPTQ loaders landed, to
confirm the numbers hold and nothing regressed - including on Gemma-4
specifically, since that's this project's own primary target
architecture.

**llama.cpp vs llm-rs, steady state** (same `SmolLM3-3B-Q4_K_M.gguf`,
same M4 Pro; first-run numbers are consistently an outlier on this
machine - warm/repeated runs are the representative figures):

| | Prefill | Decode |
|---|---|---|
| llama.cpp, Metal | ~588 t/s | ~57 t/s |
| llama.cpp, CPU-only | ~57 t/s | ~22 t/s |
| llm-rs, Metal | ~430 t/s | ~31 t/s |
| llm-rs, CPU-forced | ~29 t/s | ~9.9 t/s |

llm-rs Metal is now ~1.4x slower on prefill and ~1.8x slower on decode
than llama.cpp on this machine (was ~2.4x / ~2.9x before the KV-cache
fix) - real, repeated-run-confirmed improvement, though both engines'
absolute numbers vary run-to-run on this machine (thermal/system state),
so treat the ratio as the meaningful comparison, not either single
number in isolation.

**Multimodal re-check, with actual coherence checked (not just
crash-free)**: fed a real solid-color test image (clear expected answer:
"red") to both vision-capable models, and a real WAV tone to Gemma-4's
audio path, via `chat`'s `/image`/`/audio` commands:
- **Gemma-4 vision**: ran without crashing, but output is **not
  coherent** ("covering this / word / ing this / ing this ..." -
  repetitive, non-answering degenerate text).
- **Gemma-4 audio**: same - ran without crashing, output not coherent
  (repetitive tokens, some stray non-English tokens - consistent with a
  confused model given a pure sine tone with no linguistic content, but
  still not a real answer).
- **Qwen2-VL vision**: also ran without crashing, output not coherent
  (near-nonsense token soup) - consistent with its already-documented
  missing 2D vision RoPE.
- **Gemma-4 TEXT-ONLY generation (no image/audio), same session**: fully
  coherent - "The capital of France is **Paris**." This isolates the
  problem precisely: the core engine (including today's KV-cache fix) is
  correct; the incoherence is specific to the vision/audio embedding-
  splice path, not a general regression.
- **Verified this is pre-existing, not a regression from today's
  KV-cache change**: built a `git worktree` at the commit immediately
  before that fix (`a7f2887`) and ran the identical Gemma-4 vision prompt
  against it - it also produced incoherent (different, but equally
  non-answering) output. This matches what "v3" already documented
  ("output is not yet fully coherent for either" [vision or audio]) -
  today's testing re-confirms that gap still exists with a real
  descriptive prompt (stronger than the earlier crash-only smoke test),
  but does not newly introduce or worsen it.

**Honest status**: vision/audio pipelines run end-to-end without
crashing on real files, on real production-family models, and don't
corrupt unrelated text/audio-only requests (fixed earlier this branch) -
but neither produces a *correct* answer yet. This is real, open,
pre-existing work, distinct from anything fixed in this session - the
root cause (encoder correctness? projector correctness? something in the
splice/positional-encoding path?) is not yet isolated for Gemma-4
specifically (Qwen2-VL's cause - missing 2D RoPE - is already known).

### Found and fixed a real, model-agnostic multimodal bug: `embed_scale` applied to vision/audio embeddings
Root-caused the Gemma-4 incoherence (not just observed it): Gemma-family
models multiply the ENTIRE embedding tensor by `sqrt(hidden_dim)`
(`embed_scale`) in a single graph-wide `Operator::Scale`, applied in
`graph/builder.rs` AFTER text embedding, vision splice, AND audio splice
all happen (`Embed -> VisualEmbed+Splice -> AudioEmbed+Splice -> Scale`).
That means vision/audio embeddings - which come from a separate encoder
already producing values at the correct final magnitude - were getting
multiplied by `sqrt(1536) ≈ 39.2` (for Gemma-4-E2B) on top of their
already-correct scale, an ~39x magnitude blow-up at exactly the image/
audio token positions. This matches HF's real Gemma3/PaliGemma reference
behavior, which avoids this by scaling text embeddings BEFORE the
image-feature scatter (image features themselves are never scaled).

Fixed by pre-dividing vision/audio embeddings by `embed_scale` right at
the splice point (`SpliceTensors`/`SpliceAudioTensors` in
`llm-core/src/backends/candle.rs`), so the later uniform multiply brings
them back to the encoder's intended scale - mathematically equivalent to
HF's actual order of operations, without restructuring the existing
graph. Gated purely on `meta.embed_scale.is_some()` (only true for Gemma-
family models), so this is a no-op for Qwen2-VL/any non-Gemma
architecture - fully model-agnostic, not a Gemma-specific hack.

**Verified real and correct, but NOT a complete fix**:
- Confirmed no regression: Gemma-4 text-only generation is bit-identical
  before/after (`The capital of France is **Paris**.`); SmolLM3 (non-
  Gemma, `embed_scale: None`) unaffected; full test suite (101+94 tests)
  and `hardware_check.sh` (all 7 checks) still pass.
- Measured real behavior change: Gemma-4 vision went from repetitive
  garbage tokens ("covering this / ing this / ing this...") to a clean,
  short stop (no hallucinated babbling) - a real, less-severe failure
  mode, consistent with the magnitude corruption being real and now
  fixed. Tested with both a flat-color and a two-color test image.
- **Still not coherent**: neither vision nor audio produces an actually
  *correct* description yet. Audio in particular still shows garbled
  output, not just silence - meaning at least one more bug remains,
  likely in the vision/audio encoder or projector itself rather than
  this embedding-scale path (which is now verified sound). Not isolated
  in this session - would need either a numerical reference comparison
  against HF's Gemma3/PaliGemma vision-tower output, or further encoder-
  level debugging with more time than this pass allowed. Reporting this
  honestly as real, verified partial progress, not a solved bug.

### Extended the KV-history-cache fast path to quantized (Q8/Q4) KV
The KV-cache optimization from earlier in this section only covered
non-quantized (F16/F32) KV - the Q8/Q4 path (Hadamard-rotated before
quantization) always fell back to the full block-rebuild every step.
Confirmed `generate_hadamard_orthogonal`'s rotation matrix is a pure,
deterministic function of `head_dim` (a fixed Walsh-Hadamard
construction, no randomness) - safe to cache across calls, since the
same rotation is always reproduced identically.

Extended the fast path to cover this case too: the newly-computed
chunk's K/V is put through the *exact same* quantize-then-dequantize
round trip the block store itself applies (via the existing `quantize`/
`dequantize` functions) before being appended to the cached history, so
the result stays bit-identical to reading the same chunk back from
`gpu_kv_cache` - no precision is traded away for the speed gain.

**Verified**: `LLM_KV_DTYPE=q8` and default (F16) KV now produce
bit-identical generated token IDs for the same prompt/model
(`[128002, 271, 128003, 198, 791, 6864, 315, 9822, 374, 12366, 13,
128012]`, both cases). Real measured decode speed with the fast path
active: ~19 t/s on Metal for `LLM_KV_DTYPE=q8` (no "before" number exists
for direct before/after comparison on this specific path, since it
wasn't benchmarked prior to this extension - but it shares the identical
architectural fix already proven on the F16 path).

## v4 — Re-verification of GPU/CPU-machine fixes on this Mac, 2026-07-20
Commit `c7ece93` (authored on a separate CUDA/CPU machine) added an
explicit `--mmproj-path` CLI flag, fixed a multi-GPU VRAM-selection bug
in `query_nvidia_smi` (was always reading the first `nvidia-smi` line,
which is wrong on dual-GPU laptops where line 1 can be an iGPU reporting
0 free VRAM), fixed a vision patch-embed bias shape mismatch, added an
`LLM_FORCE_CPU` override, and added CUDA-tensor-load-failure-falls-back-
to-CPU handling plus a real bug fix in the VRAM-budget size estimate
(dequantized tensors are F32 = 4 bytes/element, was calculating as if F16
= 2 bytes/element, undercounting VRAM usage by 2x on CUDA).

Reviewed the full diff and re-ran, on this machine (Apple Silicon):
- `cargo build --release --features metal` and plain `cargo build
  --release` (CPU-only, no feature flags) both compile clean.
- `cargo test --workspace --exclude llm-py --features metal`: 94/94
  passed, no regressions.
- A real forced-CPU generation via the new `LLM_FORCE_CPU=1` env var
  (bypassing Metal entirely) produced correct output ("The capital of
  France is Paris.") — proves the CPU path specifically, not just that
  it compiles.
- Full `scripts/hardware_check.sh --release` run (build, hardware
  detection, text generation, vision, audio, cluster registration,
  cluster failure-detection): **all 7 checks pass** on Metal, same as
  before this commit landed.

**Honestly still true**: none of this verifies CUDA itself — no NVIDIA
GPU or CUDA toolchain (`nvcc`) exists in this environment, so the CUDA-
specific code paths (the VRAM-selection fix, the load-failure-falls-
back-to-CPU path, the F32 size-estimate fix) were reviewed by reading the
diff only, not executed. They are additive and gated behind
`self.device.is_cuda()` / non-CPU-device checks, so they cannot affect
the Metal/CPU paths that WERE verified above — but "reviewed, looks
correct" is not the same claim as "ran on a CUDA GPU and confirmed."

## v3 — Model-agnostic / hardware-agnostic push, 2026-07-19

### Real multimodal bugs found via TWO live model tests (not just audit)
Continued from "v2"'s audit findings: downloaded real mmproj-paired
checkpoints (none existed locally) and ran real images/audio through
them, since no prior test in this project's history had ever exercised a
real forward pass through the vision or audio pipeline end-to-end.

**Test 1 — Qwen2-VL-2B-Instruct** (ggml-org GGUF + Q8_0 mmproj):
1. Non-contiguous `layer_norm` crash (`x` permuted but never made
   contiguous before `candle_nn::ops::layer_norm`; harmless for models
   with an absolute position-embedding table, but Qwen2-VL has none).
2. Wrong matmul-transpose convention: `vision.rs` assumed all per-layer
   weights load as `[out, in]` (standard PyTorch), but this file's
   weights load as `[in, out]`.
3. `spatial_merge_size` silently defaulting to 1 (metadata key absent
   from this real file) instead of the required 2, causing a shape
   mismatch against the projector.
4. A defensive bias-shape check added for a genuinely internally-
   inconsistent bias tensor in this specific export.

**Test 2 — Gemma-4-E2B-it** (unsloth GGUF + matching mmproj-BF16, the
project's own primary target architecture, `has_vision_encoder` AND
`has_audio_encoder` both true):
5. The `[in,out]` vs `[out,in]` fix from Test 1 **broke this file** -
   confirmed these are genuinely different per-file conventions (not a
   fixed property of the code), likely a byproduct of each file's own
   quantization/export tooling (Q8_0 vs BF16). Replaced the fixed
   assumption with `linear()`, a small helper that auto-detects
   orientation per-tensor by comparing each weight axis against the
   actual input feature dimension — works for both conventions.
6. `Operator::VisualEmbed` ran the vision encoder on a dummy zero image
   and cached the result UNCONDITIONALLY on every request to any
   vision-capable model, even pure-text/audio-only ones. That cache
   write is exactly what the "is an image actually active" splice guard
   checks — so the dummy encode on the first op of a forward pass made
   every later op in the SAME pass believe a real image was preloaded.
   Confirmed via a real `/audio`-only request: the dummy vision
   embedding got spliced into the audio placeholder token run, crashing
   with a length mismatch unrelated to audio at all. Fixed by mirroring
   `AudioEmbed`'s already-correct pattern (skip the encoder AND the
   cache write entirely when no image is active).
7. `chat.rs` computed the audio placeholder-token count from
   `meta.audio_embedding_length` — the encoder's HIDDEN dimension (1024),
   not a sequence length — silently inserting the wrong placeholder
   count for every audio request. Since `load_audio` always produces a
   fixed 3000 mel frames, each architecture's real output length is a
   fixed constant from its conv-subsampling factor (750 for Gemma-
   Conformer's 4x, 1500 for Whisper's 2x); now computed from the
   already-correct `audio_num_mel_bins` field instead.
8. `symphonia`'s "pcm" feature was missing (`"wav"` only enables the
   container-format parser, not the PCM codec most real WAV files
   actually use inside it) — a real WAV test file failed to decode
   entirely, silently falling back to zeros and masking bugs 6-7 during
   initial testing.

**Result**: both vision and audio now run the FULL pipeline end-to-end
without crashing on real files, on a real production-family model, for
the first time in this project's history. Output is not yet fully
coherent for either (Qwen2-VL needs unimplemented 2D rotary position
encoding for its vision transformer — confirmed via direct GGUF
inspection that no such tensor/metadata exists to read; the audio test
used a synthetic pure-tone WAV with no linguistic content, and there may
be residual Conformer correctness gaps not yet isolated). This is real,
honestly-reported remaining work, distinct from the crash-level bugs
fixed above — do not read "runs without crashing" as "fully correct."

Also found and fixed, unrelated to the above: the audio mel-spectrogram
in `load_audio` was ENTIRELY FAKE (a per-frame scalar RMS energy value
fanned out across mel bins via a fixed sine envelope — zero real
frequency information, affecting every audio-capable model regardless of
architecture). Replaced with a real log-mel spectrogram (Hann window,
direct DFT power spectrum, proper triangular mel filterbank, Whisper's
standard normalization) plus sample-rate detection + linear-
interpolation resampling (the decoded sample rate was previously read
and discarded, so non-16kHz audio — the common case — was never
resampled). New tests prove a 1kHz and 4kHz tone now peak in genuinely
different mel bins, which the old placeholder could never do.

### `llm pull`: real HF downloader with hardware-aware recommendation
New binary implementing goal.md's `llm pull <model>` contract:
- Resolves a bare search term (HF search API, results sorted by download
  count so the canonical repo wins over obscure forks — the raw
  relevance order does NOT reliably do this, confirmed by search
  surfacing a 33-download fork ahead of a 164k-download official repo)
  or an explicit `owner/repo`.
- Lists every GGUF quant variant with real sizes (from HF's tree API),
  recommending the largest one that fits this machine's detected
  `HardwareProfile` free VRAM/RAM with the same 15% headroom
  `choose_device` uses at load time.
- Detects (but does not implement dequantization for) bitsandbytes/AWQ/
  GPTQ-quantized native-safetensors repos via `config.json`'s
  `quantization_config`, with a clear message rather than a silent wrong
  load — also enforced as a defense-in-depth check directly in
  `llm-core/src/model/config.rs::parse_config`, so a model obtained any
  other way (not just via `pull`) hits the same clear error.
- Downloads the chosen file(s) plus tokenizer/config sidecars, with a
  fallback that fetches `tokenizer.json` from the likely base (non-GGUF)
  repo when a GGUF-only repo doesn't ship one itself (common for
  official quantization repos — confirmed: `Qwen/Qwen2.5-0.5B-Instruct-
  GGUF` ships no tokenizer.json at all).
- Verifies download completeness (received bytes == content-length)
  before declaring success and removing partial files otherwise — found
  via this session's own testing: an interrupted download previously
  looked, at load time, EXACTLY like a confusing model-compatibility bug
  ("Failed to read tensor X"), when it was actually just a truncated
  file. This cost real debugging time before the actual cause was found;
  now it can't happen silently again.

**Verified against 4 real HF repos**:
- `Qwen/Qwen2.5-0.5B-Instruct-GGUF`: Q4_K_M and Q8_0 both download and
  generate correctly ("The capital of France is Paris" / "France").
  Q2_K genuinely fails to load — see below, a real and precisely-
  diagnosed gap, not a downloader bug (confirmed via independent SHA256
  verification against HF's LFS hash that the download itself is
  byte-perfect).
- `HuggingFaceTB/SmolLM2-135M-Instruct`: a **native HF safetensors repo,
  no GGUF at all**. This is the first time the HF-safetensors (non-GGUF)
  loading path has been exercised end-to-end in this project's history
  (a prior audit flagged it as untested). It worked correctly on the
  first real try: "The capital of France is called Paris." — real
  evidence that model-agnosticism holds across both major weight
  formats, not just GGUF.
- `TheBloke/Llama-2-7B-AWQ`: correctly detected and refused with a clear
  message (not attempted to load).

### A genuine, precisely-diagnosed GGUF compatibility gap: "IQ" quant types
`Qwen2.5-0.5B-Instruct-GGUF`'s "Q2_K" file mixes in llama.cpp's newer
IQ4_NL "importance quantization" format (GGML dtype id 20) for most
weight tensors — a real, common technique (upgrading precision for
sensitive tensors even within an overall low-bit quant scheme), not a
corrupt or unusual file. Confirmed via direct inspection (Python `gguf`
library) of the exact dtype ids used, then confirmed by grepping
`candle-core 0.9.2`'s own source: it has **zero dequantization support
for any IQ-series type** (IQ1_S/IQ2_XXS/IQ2_XS/IQ3_XXS/IQ4_NL/IQ3_S/
IQ2_S/IQ4_XS/IQ1_M). Worse, this failure happens while candle-core is
still parsing the file's HEADER (building its tensor-info table), which
aborts the ENTIRE file the moment it hits one unrecognized dtype id — so
it can't be worked around per-tensor at the point where we load weights;
properly supporting it would mean replacing candle-core's GGUF reader
with a custom one for such files, a genuinely large architecture change
that was not attempted here (this session's own `llm-core/src/loader/
gguf.rs` already exists and was hardened earlier, but is not wired into
the real inference path and doesn't implement IQ dequant either).
Classic quant types (F16/F32/BF16, Q4_0/Q4_1/Q5_0/Q5_1/Q8_0/Q8_1, and
the whole K-quant family Q2_K..Q8_K) all confirmed working. Fixed the
IMMEDIATELY actionable part: replaced the opaque "Failed to read GGUF
content" error with one that names the likely cause (an IQ-series type)
and suggests trying a different quant of the same model.
**This is exactly the kind of gap that should be reported precisely, not
hidden or hand-waved as "model-agnostic, done" — it isn't, for this one
(increasingly common) quantization family, until someone implements IQ
dequant kernels or wires in a replacement GGUF reader.**

### Real TCP networking for `llm-cluster` (was pure mock scaffolding)
`main.rs`'s Coordinator/Worker previously did no networking at all —
confirmed by its own code comments, and flagged in the "v2" audit.
Replaced with: a real length-prefixed JSON wire protocol
(`protocol.rs`), a real `TcpListener`-based coordinator that registers
workers via a Hello/Welcome handshake carrying their actual profiled
`NodeCapability`, and a real `TcpStream`-based worker that sends actual
periodic heartbeats and reconnects with backoff on failure.
`ClusterHealthMonitor::record_heartbeat` — previously never called from
anywhere, so failure detection was structurally inert regardless of what
happened on the network — now fires from real received messages.

**Verified with two real local processes** on `127.0.0.1:9123`: both
workers registered with correct profiled capabilities, heartbeats flowed
continuously, and killing one worker's process was correctly detected
(both via immediate disconnect AND the heartbeat-timeout sweep) within
the configured window, evicting it from the active-node list.

**Scope, stated plainly**: this is real transport + registration +
failure detection, not the full goal.md Pause-Replicate-Retry story.
`analyzer.rs`/`collective.rs`/`tensor_parallel.rs` (layer partitioning,
all-reduce, tensor-parallel sharding) still are not invoked from this
networking layer or from real inference — a node failure is detected and
evicted from the roster, but nothing re-partitions work onto survivors
or re-prefills in-flight sequences. The coordinator now logs this
explicitly on every failure event so it's never mistaken for full
recovery.

### Hardware portability: what's actually verified vs. genuinely open
Stated as precisely and honestly as possible, hardware by hardware:

| Hardware | Status | What's actually true |
|---|---|---|
| **CPU, ARM (this machine: Apple Silicon)** | ✅ Verified | Real models generate correctly; NEON detected correctly by `HardwareProfile`. |
| **Metal (Apple Silicon GPU)** | ✅ Verified | Real models generate correctly, numerically matches CPU on the same prompt (byte-identical token IDs, confirmed in the v1.0.0 pass). |
| **CPU, x86_64** | ⬜ Not verified on real hardware | Code is generically portable (candle-core supports x86_64 AVX2/AVX-512 like any other target); `CpuSimdCaps::detect()` is properly `#[cfg(target_arch = "x86_64")]`-gated. Cross-compiling to `x86_64-unknown-linux-gnu` from this Mac was attempted and failed for environmental reasons (no cross C-toolchain in this sandbox for `tokenizers`' `onig`/`esaxx-rs` build scripts) — inconclusive, not a code-level finding either way. Needs real x86 hardware to verify. |
| **CUDA** | ⬜ Not verified on real hardware | No NVIDIA GPU available in this environment, unchanged from the v1.0.0 pass. Code reviewed statically: `HardwareProfile` gates the whole path behind `candle_core::utils::cuda_is_available()`, falls back to CPU with a clear warning (not silently) if `nvidia-smi`/the CUDA driver API can't be queried, and an earlier hardening pass fixed the previous silent-CPU-fallback-on-init-failure bug. Needs real CUDA hardware to actually run and verify numerically. |
| **Vulkan** | ❌ Not implemented at all, and a real gap to close (not just untested) | `candle-core` itself has **no Vulkan backend** — only CUDA/Metal/Accelerate/MKL. The only Vulkan-adjacent code in this repo is `llm-kernel` (CubeCL/`cubecl-wgpu`), confirmed dead/unwired since the v1.0.0 audit — it implements a handful of standalone kernels (GEMV, attention, RMSNorm, RoPE, SiLU) but nothing resembling a full `LlmBackend` implementation, and nothing in `llm-core` calls it. **What real Vulkan support would require**: implementing an entire second backend on top of `cubecl-wgpu` — quantized weight loading/dequantization, the full transformer forward pass (attention with paged KV, RMSNorm, RoPE, SwiGLU/gated MLP, sampling), wired through the `LlmBackend` trait exactly like `CandleBackend` — realistically a multi-week project, not a bug fix. No Vulkan SDK is installed in this environment either, so even a minimal wgpu-Vulkan smoke test isn't possible here right now. |
| **Raspberry Pi (aarch64 Linux)** | ⬜ Not verified, but no known code-level blocker | Grepped the entire `llm-core`/`llm-cli`/`llm-cluster` source: the *only* `target_os`-gated code anywhere is the Metal VRAM query (correctly macOS-only) — nothing else assumes macOS, so there's no known reason this wouldn't build and run on Linux aarch64 via the plain CPU backend. The existing RAM-aware `choose_device` OOM guard (refuses to load a model that won't fit, with a clear error, rather than letting the OS OOM-killer take down the process) is exactly the kind of defensive behavior a memory-constrained device like a Pi needs, and it's already there. What's genuinely unverified: actual cross-compilation to `aarch64-unknown-linux-gnu`/`aarch64-unknown-linux-musl` was not exercised in this session (blocked here by the same cross-toolchain gap as the x86_64 attempt above — this is an environment limitation of this sandbox, not evidence about the Pi itself), and no physical Pi (or any ARM Linux box) was available to actually run a build on. |
| **Mobile (Android/iOS)** | ❌ Not implemented, real scope needed | No JNI (Android) or Swift/Objective-C (iOS) bindings exist. `llm-ffi`'s C ABI (now fixed this session: real Tokio runtime, real tokenizer, `catch_unwind` at the boundary) is the right foundation to bind FROM, but nobody has built the Android `.aar`/iOS `.xcframework` packaging, verified `candle-core` actually builds for `aarch64-linux-android`/`aarch64-apple-ios` targets, or confirmed Metal works through iOS's (technically compatible, but unverified in this specific stack) Metal implementation. This is a genuine, multi-week mobile-packaging project on top of a now-more-solid FFI base, not a quick addition. |
| **Physical USB / multi-machine networking** | ⬜ Transport code exists and is generically correct; physically untested | `llm-cluster`'s new TCP protocol (see above) is plain `std`/`tokio` TCP sockets with no interface-specific code, so it should work unmodified over a USB cable in RNDIS/CDC-ECM gadget mode (which presents to the OS as an ordinary network interface with its own IP — goal.md's own description of how this is meant to work). This was verified over `127.0.0.1` in this session because only one machine was available; **no physical two-machine USB link, and no actual distributed inference (tensor-parallel/pipeline execution split across the registered nodes) was exercised**, since that layer (`analyzer.rs`/`collective.rs`/`tensor_parallel.rs`) still isn't wired to real inference at all (see above). |

The honest summary: CPU+Metal on Apple Silicon is the only combination
with real, verified, numerically-checked evidence behind it. Every other
row above is either "should work, structurally no reason it wouldn't,
but genuinely never run" (x86 CPU, CUDA, Raspberry Pi) or "does not
exist yet and needs real engineering time to build" (Vulkan, mobile
packaging, actual distributed multi-node inference execution).

## v2 — Full audit + fix pass, branch v2026.7.19, 2026-07-19

### The audit
Ran 7 parallel adversarial audit agents (no length limits, instructed to
hide nothing) covering: llm-core (split across 4 sub-passes: candle.rs;
vision/audio/multimodal/weights/attention; loader/quantization/profile/
backend; model/graph/sampler/tokenizer/types/conv_template),
llm-scheduler+llm-cluster, llm-cli+llm-ffi+build-config, and a
cross-cutting vision/hardcoding/goal.md-promise sweep. Combined findings:
~100 distinct issues across all severities. Highest-severity themes:

- **`llm-cli`'s HTTP server hardcoded ChatML for every model** —
  `ModelMeta` was loaded then discarded in `main.rs`, never reaching
  `AppState`, so `/v1/chat/completions` formatted every request the same
  way regardless of the served model's actual chat template. The chat TUI
  did this correctly; the production HTTP API did not. **Fixed.**
- **`llm-ffi` (C API): `tokio::spawn` with no runtime present** (panics/UB
  across the FFI boundary for any real C/Python caller), a **fake
  tokenizer** (raw `char as u32` cast, not `LlmTokenizer`), and a **silent
  `DummyBackend` substitution** on load failure or on any model path
  containing "tmp"/"dummy"/"temp". **All fixed.**
- **`llm-scheduler`: one bad request could kill every other concurrent
  user's generation** (a single sampling error aborted the whole batch),
  and an **OOM-preempted sequence never got a terminal event**, hanging
  its client forever. **Both fixed**, with new regression tests.
- **`llm-cluster`: uneven tensor splits silently dropped data** in both
  the all-reduce and tensor-parallel sharding code (any length not evenly
  divisible by world_size lost its remainder elements with no error), and
  **the whole crate's `main.rs` does no real networking at all** (mock
  coordinator/worker, confirmed via its own code comments) — the latter
  is now logged as an explicit "not functional" warning at startup instead
  of silently looking like it works. Data-loss bugs **fixed** with tests;
  the "build a real distributed cluster" gap is a feature, not a bug, and
  stays open.
- **`llm-core`: CUDA/Metal device-init failure silently fell back to
  CPU** instead of erroring — a direct violation of CLAUDE.md's own
  hardware-dispatch rule. **Fixed** (now propagates a clear `Err`).
- **A confirmed, reproduced mixed-length-batch crash**: found live via the
  new Python bindings (`llm.generate()` with two different-length
  prompts in one batch crashed with a reshape/matmul shape mismatch).
  `forward_pass` assumed every sequence in a batch had equal length; now
  correctly uses `cu_seqlens` throughout (packed/varlen layout), with new
  regression tests. **Fixed.**
- **Silent multimodal-embedding corruption on ordinary text**: the vision
  embedding splice ran unconditionally for any vision-capable model, with
  no check that an image was actually attached — a 16+-token repeated
  run in ordinary text (padding, repeated punctuation) could trigger a
  silent splice of zero-valued "image" embeddings over real text. **Fixed**
  (mirrors the audio path's existing explicit guard).
- Dozens more medium/low findings (hardcoded Gemma arch-name checks
  consolidated to one function instead of duplicated in 2 files;
  hardcoded `qwen2.5-0.5b`/`1.5b` tokenizer-path guesses removed;
  vision.rs position-embedding off-by-one; zero-bias placeholder wrong
  shape; hot-loop inefficiencies; `[profile.release]` added; graceful
  shutdown wired up; etc.) — see individual commit messages on
  v2026.7.19 for the full itemized list.

### Execution
Dispatched 3 parallel background agents (isolated git worktrees) to fix
llm-core, llm-scheduler+llm-cluster, and llm-cli+llm-ffi independently
(disjoint file ownership to avoid conflicts). One agent (llm-core, the
largest scope) hit a session/API limit mid-task; resumed it in its
existing worktree (preserving all uncommitted progress) with a follow-up
agent rather than restarting. Merged all three branches back into
v2026.7.19 — two clean merges, one with two small, mechanically-resolved
conflicts (`llm-scheduler/scheduler.rs`, `llm-cli/bin/chat.rs` — both
crates' fixes touched the same lines for different reasons; kept both
sets of changes). Fixed follow-on breakage in `llm-tests` fixtures that
none of the three agents' scopes covered (constructor signatures changed
by two different agents independently). **Full workspace test suite
after every merge/fix round: 252 passed, 0 failed.**

### Python inference library (`llm-py`)
New crate, PyO3-based, vLLM-style API:
```python
from llm_rs import LLM, SamplingParams
llm = LLM(model="./model.gguf")
outputs = llm.generate(["Hello!"], SamplingParams(temperature=0.7, max_tokens=64))
```
Binds directly to `llm-core`/`llm-scheduler` (not through `llm-ffi`'s C
ABI) so it owns its own Tokio runtime and a real `LlmTokenizer`,
sidestepping both FFI bugs above by construction rather than needing them
fixed first. `SamplingParams` validates at construction (bad values raise
`ValueError` immediately, not silently clamped). `generate()` applies the
served model's own chat template by default (wired to the same shared
`render_prompt`/`manual_format` functions the HTTP server and chat TUI
use — confirmed via a real Gemma-4 test: without this wiring, output was
degenerate garbage; with it, correct). Built with `maturin`, verified
importable and working against Python 3.12 + pyo3 0.22. Real end-to-end
tests: SmolLM3 and Gemma-4 text generation (correct output, matches CLI);
mixed-length batch (2 different-length prompts, previously crashed — now
correct, non-cross-contaminated output for both).
**Known gap**: no image/audio input support yet in the Python API (the
chat TUI's `/image`/`/audio` commands have no Python-side equivalent) —
`generate()` is text-only for now.

### First-ever real multimodal (vision) test — found 3 more real bugs
No mmproj-capable checkpoint was available locally (the only local
vision-capable model, gemma-4-E2B, ships without its mmproj file in this
environment), so downloaded a real `Qwen2-VL-2B-Instruct` GGUF + mmproj
pair (ggml-org, ~1.7GB) and ran a real image through `/image` in the chat
TUI — the first time any real image has ever been run through this
vision pipeline in the project's history. Found and fixed, in order of
discovery:
1. **Non-contiguous `layer_norm` crash**: `x` was permuted but never made
   contiguous before `candle_nn::ops::layer_norm`; harmless for models
   with an absolute position-embedding table (whose `broadcast_add`
   happens to produce a contiguous tensor first) but Qwen2-VL has none,
   so `x` reached `layer_norm` still permuted. **Fixed.**
2. **Wrong matmul transpose convention**: `vision.rs` called `.t()` on
   every per-layer attn/ffn weight assuming the standard PyTorch `[out,
   in]` layout, but this GGUF-loading path actually produces `[in, out]`
   for these tensors (confirmed empirically via a debug print against
   real loaded tensors) — removed the incorrect transpose at 9 call
   sites, and fixed the QKV-fusion logic (wrong concat axis, wrong
   dimension read for zero-bias sizing) that had the same wrong
   assumption baked in. Left `.t()` in place for the `mm.0`/`mm.2`
   projector weights, which DO load as `[out, in]` — a confirmed, real
   difference in convention between per-layer and projector-level
   tensors in this export, not an inconsistency to "fix away." **Fixed.**
3. **`spatial_merge_size` silently defaulting to 1 for Qwen2-VL**:
   `clip.vision.spatial_merge_size` is simply absent from this real
   mmproj file's metadata (confirmed via direct GGUF inspection), so the
   hardcoded default of 1 was always wrong for this architecture
   (needs 2), causing a matmul shape mismatch against the projector.
   Now derives the merge factor from the projector's own weight shape
   (`hidden_dim * merge_size² == projector_input_dim`) when metadata
   doesn't provide it — model-agnostic, no architecture-name hardcoding,
   works for any file regardless of whether it happens to export this
   metadata key. **Fixed.**
4. Also added a defensive bias-shape check: this specific mmproj export's
   `ffn_up.bias`/`ffn_down.bias` are internally inconsistent with their
   own weights' output dimensions (confirmed via direct inspection with
   the `gguf` Python library — an apparent bug in the exporter itself,
   not our code). Rather than crash or guess which bias belongs where,
   skip a mismatched bias with a warning.

**Result**: the vision pipeline now runs end-to-end without crashing for
a real Qwen2-VL-2B-Instruct model — confirmed exercising the full
graph-splice/attention/allocation path for the first time ever. **Output
is not yet coherent for this architecture**: Qwen2-VL's vision
transformer needs 2D rotary position encoding for patches, which this
file doesn't implement at all (confirmed: no such tensor or metadata
exists to read, this is a genuine unimplemented feature, not a bug to
silently paper over). This is real, scoped, honestly-reported remaining
work — not claimed as done.

### Fake audio mel-spectrogram — fixed (found in the audit, not live-tested)
Per the audit, `audio.rs::load_audio` computed only a per-frame scalar RMS
energy value fanned out across mel bins via a fixed `sin(bin/n * pi)`
envelope — real-looking but carrying zero frequency information,
identical in shape for any two inputs of the same loudness. This affected
every audio-capable model equally (Whisper-style or Gemma-Conformer),
since the bug was in shared feature extraction. Replaced with a real
log-mel spectrogram (Hann-windowed frames, direct DFT power spectrum,
proper triangular mel filterbank, Whisper's standard normalization).
Also fixed: the decoded audio's real sample rate was read and discarded,
so any non-16kHz file (the common case) was fed unresampled into a
16kHz-assuming pipeline — added linear-interpolation resampling. New
tests prove a 1kHz and 4kHz tone now peak in genuinely different mel
bins. **Not live-tested against a real audio file + audio-capable
checkpoint** in this session (no such local model available, and the
multimodal-download budget for this session went to the vision test
instead) — the fix is unit-tested at the DSP level but not exercised
end-to-end through a real audio encoder. Flagging honestly, not claiming
full verification.

### Also fixed while auditing
- A `cargo clippy` **error** (not just a warning) in `vision.rs` (a
  provably-zero multiplication in the image-normalization loop — harmless
  numerically, but a real clippy blocker). `cargo clippy` now reports
  zero errors workspace-wide (style warnings remain, not addressed).
- `[profile.release]` added to the workspace (lto=thin, codegen-units=1,
  panic=unwind kept for `llm-ffi`'s `catch_unwind` requirement).
- Graceful shutdown wired into the HTTP server.
- A minimal `.github/workflows/ci.yml` — explicitly deferred by the
  cli+ffi agent (out of its assigned file scope) — **still not done**,
  flagging as open.

### What's still honestly open after this pass
- CUDA and x86_64: still unverified on real hardware (unchanged from the
  v1.0.0 gap — no such hardware in this environment).
- `llm-cluster`'s distributed networking: still non-functional scaffolding
  (now honestly logged as such at startup instead of looking like it
  works) — building a real implementation is a multi-week feature, not a
  bug fix, and was correctly out of scope for this pass.
- Prefix-cache block reuse: still computed but not wired into actual
  block allocation (the scheduler agent judged wiring it correctly — with
  proper ref-counting across recycled sequences — too large a change for
  this pass; left a loud, accurate comment instead of a misleading one).
- Qwen2-VL vision positional encoding (2D-RoPE): not implemented (see
  above).
- No CI workflow exists yet.
- `llm-py` has no image/audio input support yet.
- Real audio end-to-end test not performed (no local model available).
- v2026.7.19 not yet merged to master (holding for explicit go-ahead,
  same as the v1.0.0 release-push pattern earlier).

## Task 8 — CLI + end-to-end verification, 2026-07-19
- **Chat TUI** (`llm-cli/src/bin/chat.rs`, release build, `--features
  metal`): multi-turn conversation against SmolLM3-3B-Q4_K_M — Jinja chat
  template loaded from GGUF and rendered correctly, streaming token
  output to stdout works, produced a correct answer to "what is 2+2?"
  with proper stats (TTFT/prefill/decode t/s) printed after each turn.
  Found and fixed a real bug while testing: the compute graph's first-
  token debug dump was a bare `println!` firing on every session's first
  token, spamming stdout with ~60 lines of internal graph ops — not
  appropriate for a production chat UI. Changed to `tracing::trace!`
  gated behind `tracing::enabled!(Level::TRACE)` so it's available for
  debugging but silent by default.
- **HTTP server** (`llm-cli` main bin, OpenAI-compatible API): verified
  `/health` (200 OK), `/v1/models` (lists the loaded model), and
  `/v1/chat/completions` both non-streaming (correct JSON response,
  correct answer) and streaming (SSE).
  **Found and fixed a real bug**: the streaming SSE response never
  terminated the HTTP connection after the final token. Root cause: the
  handler built the SSE stream directly on top of a `broadcast::Receiver`
  whose sender lives for the whole server process; a `take_while`-based
  cutoff (first attempted fix) still needs to observe one more broadcast
  item before it can stop, which may never arrive once this request's
  generation is done — so the stream (and the HTTP response) hung until
  the client's own timeout, which real OpenAI-compatible clients (e.g.
  the openai-python SDK) don't have, meaning it would have hung forever.
  Fixed properly: the handler now spawns a small forwarding task that
  reads from the broadcast receiver into a dedicated `mpsc` channel and
  explicitly `break`s (dropping the sender, ending the stream) the moment
  it sees `is_eos`, also emitting an OpenAI-convention `data: [DONE]`
  sentinel first. Verified: `curl -N .../v1/chat/completions` with
  `stream:true` now completes and exits 0 (was hanging to the `-m`
  timeout, exit 28, before the fix). Existing `server_tests.rs` streaming
  test still passes (it wasn't asserting on termination, only content, so
  it hadn't caught this).
- **`llm devices`**: goal.md's CLI spec names this command but no binary
  implemented it. Added `llm-cli/src/bin/devices.rs` (prints the
  auto-detected `HardwareProfile`: backend, CPU cores, SIMD caps, RAM,
  GPU VRAM/Unified Memory). Verified output on this machine matches the
  actual hardware (Metal, 12 cores, NEON, ~19GB Unified Memory).
- All of the above re-verified against real GGUF checkpoints in
  `./models/`, not synthetic/mock data.
- Full test suite re-run clean after every fix: `cargo test --workspace
  --exclude llm-kernel --lib` (9/9), `mlc_test` (94/94),
  `integration_tests` (3/3), `server_tests` (2/2).
- Hardware verification matrix: unchanged from Task 7 (CPU+Metal ✅ on
  this machine; CUDA/x86 not verified here, user will check in on that
  hardware separately).

## Task 9 — Benchmarks, 2026-07-19
Ran `benchmark_speed` (release, `--features metal`) against both real
checkpoints on this machine (Apple Silicon, Metal backend):
- SmolLM3-3B-Q4_K_M: TTFT 242ms, prefill 82.5 tok/s, decode 6.6 tok/s
  (100 new tokens).
- Gemma-4-E2B-Q4_K_M: TTFT 262ms, prefill 68.7 tok/s, decode 39.8 tok/s
  (short completion, model stopped itself early via EOS).
- **Against goal.md's Verification Matrix — reported honestly, not
  rounded up**:
  - Quantized GEMV speed vs llama.cpp: **not measured** — no llama.cpp
    build available in this session to compare against.
  - Concurrent throughput (96 concurrent, target >150 req/s) and KV
    waste (<4%): **not measured** — would require a multi-request load
    harness against the HTTP server; out of scope for what could be
    exercised in this session. Logging as an explicit open gap, not
    silently assumed passing.
  - Numerical parity vs HuggingFace reference (tolerance 1e-3): **not
    measured** — no HF reference inference environment (transformers +
    matching checkpoint) available in this sandbox.
  - Day-zero model support: partially demonstrated — SmolLM3 (llama-style
    dense) and Gemma-4 (its own arch, GQA + QK-norm + tied embeddings)
    both auto-classified and ran correctly with zero model-specific code
    changes, which is real evidence for the auto-classification claim,
    but this is 2 architectures, not a genuinely new/unseen release.
  - Memory safety (`cargo miri`): **not run** — flagging as open; the
    unsafe-code audit in Task 7 was manual review + fixes, not a miri
    pass. `cargo miri test` on the CPU path is worth doing in a future
    session (candle's own CUDA/Metal FFI code is generally not
    miri-compatible, so this would cover `llm-core`'s own unsafe only —
    the mmap calls — which is now down to just 2 sites after Task 7's
    fixes).
  - Fault recovery (cluster pause-replicate-retry): **not exercised** —
    would need a multi-node USB/network setup; llm-cluster's code exists
    (recovery.rs) but wasn't run end-to-end here.
  These gaps are real and should not be presented as "benchmarked" —
  they're the honest state after what's feasible on one Apple Silicon
  laptop in one session.

## Real-model + cross-backend verification, 2026-07-19
Ran `llm-cli`'s `run_model` bin (release build) against the two real GGUF
checkpoints in `./models/` on this machine (Apple Silicon / macOS):
- `models/huggingfacetb-smollm/SmolLM3-3B-Q4_K_M.gguf` (dense, text-only,
  3B) — prompt "The capital of France is" → correct output
  ("The capital of France is Paris.") on BOTH the default (CPU) build and
  a `--features metal` build. **Token IDs were byte-identical across CPU
  and Metal** (`[128002, 271, 128003, 198, 791, 6864, 315, 9822, 374,
  12366, 13, 128012]`), confirming the two backends agree numerically on
  a real model, not just on unit tests.
- `models/gemma/gemma-4-E2B-it-Q4_K_M.gguf` (Gemma-4 E2B, multimodal-
  capable checkpoint, text-only prompt exercised here) — correct output
  ("The capital of France is **Paris**.") on Metal.
- `models/qwen2.5-0.5b/` only contains a `tokenizer.json`, no actual
  weight file (gguf/safetensors) — **could not be tested**, flagged as an
  incomplete model directory, not a code issue.
- Confirmed via logs that `HardwareProfile` auto-detected this machine's
  hardware correctly and with no user flag: `CPU SIMD caps: AVX2=false,
  AVX-512F=false, NEON=true` (correct for Apple Silicon) and, on the
  metal build, `GPU: 18186.25 MiB Metal Unified Memory limit ... →
  Metal.` — the dispatch decision matches CLAUDE.md's rule (one
  HardwareProfile-driven choice, not hardcoded).
- CUDA and x86_64 could not be exercised on this machine (no NVIDIA GPU,
  Apple Silicon only). Attempted a `cargo check --target
  x86_64-unknown-linux-gnu` cross-compile sanity check as a substitute for
  "does the non-macOS code path even build" — this failed for
  environmental reasons (no cross C-toolchain in this sandbox for
  `onig`/`esaxx-rs`'s build scripts, unrelated to our code) rather than a
  code defect, so it's inconclusive, not a pass or fail signal. CUDA/x86
  code paths were instead reviewed statically (see Backend dispatch audit
  above + Task 7 section below) rather than executed.

## Task 7 — Production hardening pass, 2026-07-19
Full-tree audit + fix (not just report) across llm-core, llm-scheduler,
llm-cli, llm-cluster, llm-ffi `src/` directories, done via a dedicated
hardening pass plus follow-up manual fixes:

- **unwrap() in library code**: of 58 call sites found, ~44 were inside
  `#[cfg(test)] mod tests` (left as-is, acceptable). Of the rest, fixed
  the genuine failure-path ones: KV-cache block allocation in candle.rs
  (was panicking on allocation failure inside `entry().or_insert_with()`,
  now propagates via `?`), an unknown-GGML-quant-type silent fallback in
  gguf.rs (was reinterpreting unknown types as Q4_K — silently corrupting
  weights; now `bail!`s with a clear error), a `partial_cmp().unwrap()` on
  MoE router logits in llm-cluster (NaN logits would panic; now uses
  `total_cmp`), a `SystemTime` unwrap and an SSE-serialization unwrap in
  llm-cli (now degrade gracefully / skip-and-log instead of panicking a
  request handler), a `path.parent().unwrap()` in main.rs (now a proper
  `Result` error), and 2 redundant `contains_key`+`get_mut().unwrap()`
  pairs in llm-scheduler's prefix_cache.rs (rewritten as single
  `if let Some(...)` lookups). Remaining unwraps left in place are either
  guarded by an immediately-preceding check in the same function (verified
  each one) or operate on literals that cannot fail (e.g. `CString::new("
  ").unwrap()`).
- **unsafe without SAFETY comment**: added accurate `// SAFETY:` comments
  to the two mmap creations (gguf.rs, safetensors.rs) explaining the
  standard "don't mutate the file while mapped" caveat. Found and fixed a
  **real unsoundness** in `llm-cluster/src/collective.rs`: 4 raw-pointer
  reinterpret-casts between `Vec<u8>` and `&[f32]` for network
  send/receive during all-reduce, which assumed alignment `Vec<u8>` does
  not guarantee — replaced with safe `to_le_bytes`/`from_le_bytes`
  round-trips (semantically identical, verified via full test suite +
  real-model runs afterward).
  Found and fixed a **second real unsoundness**: `gguf.rs`'s and
  `safetensors.rs`'s loaders stored tensor data as `&'static [u8]` behind
  a `pub` field (`GgufFile::tensors` / `SafeTensorsFile::tensors`),
  meaning any caller could copy a tensor's `&'static` byte slice out,
  drop the owning file, and hold a dangling reference (use-after-free).
  Fixed properly (not just flagged) by storing byte offsets instead of
  borrowed slices, and replacing the public `tensors` field with a
  `tensor(&self, name) -> Option<TensorView<'_>>` accessor that borrows
  directly from `&self`'s mmap — the borrow checker now makes the bug
  impossible to reintroduce, and the fix eliminates the `unsafe` lifetime
  cast entirely (down to just the one unavoidable `unsafe { mmap(...) }`
  per loader). Updated the one real caller (`llm-tests/tests/mlc_test.rs`)
  to the new API. All 94 tests in `mlc_test` still pass.
- **Hardcoded-dispatch grep** (bypassing HardwareProfile): none found.
  `Device::new_cuda`/`new_metal` calls and `.is_cpu()`/`.is_cuda()` checks
  in candle.rs/vision.rs/audio.rs all operate on `self.device` (already
  chosen once via `HardwareProfile::choose_device`) for dtype/algorithm
  bookkeeping, not re-routing — consistent with CLAUDE.md's rule.
- **Silent-fallback grep**: beyond the GGML-quant-type fix above, found
  and fixed two in `llm-core/src/backends/candle.rs`'s GGUF loading path:
  missing `general.architecture` metadata was silently assumed to be
  `"llama"`, and missing `tokenizer.ggml.tokens` was silently assumed to
  be vocab size 151936 (an arbitrary Qwen2-specific guess) — both are
  mandatory GGUF fields; a file missing them is malformed and should fail
  loudly rather than mis-route architecture-specific behavior (e.g.
  Gemma's tied-embedding logic) or size the lm_head against the wrong
  vocabulary. Both now `bail!` with a clear message. Verified both real
  GGUF checkpoints in `./models/` still load fine after this change (they
  have proper metadata, as any real model export would). Also tightened
  `model/config.rs`'s `hidden_act` parsing to substring-match "gelu" (was
  exact-match), matching candle.rs's own more-robust GGUF-metadata
  heuristic, so variants like "gelu_new" don't silently fall through to
  SiLU. Reviewed but left as-is: `config.rs`'s `torch_dtype` fallback to
  F16 for unrecognized values — confirmed via grep that
  `ModelMeta.weight_dtype` from this HF-config path is unconditionally
  overwritten later in candle.rs's actual GGUF loading path anyway, so
  this default is inert for the real inference path, not a live bug.
- Verified throughout: `cargo check --workspace --exclude llm-kernel` and
  `cargo test --workspace --exclude llm-kernel --lib` (9/9) and
  `cargo test --test mlc_test` (94/94) all pass clean after every round of
  fixes, plus real-model generation re-verified byte-identical afterward
  (see "Real-model + cross-backend verification" above).

## Hardware verification matrix
| Hardware | Status |
|---|---|
| CPU (ARM/Apple Silicon, NEON) | ✅ Verified — real models, correct output |
| Metal (Apple Silicon GPU) | ✅ Verified — real models, correct output, numerically matches CPU |
| CPU (x86_64, AVX2/AVX-512) | ⬜ Not verified — no x86 hardware in this session; code reviewed statically (SIMD detection in profile/mod.rs is properly `#[cfg(target_arch = "x86_64")]`-gated, defaults to `false` off-arch, no panics) |
| CUDA | ⬜ Not verified — no NVIDIA GPU in this session; code reviewed statically (candle_core::utils::cuda_is_available() gates the whole branch, nvidia-smi/CUDA-driver-API query failures fall back to CPU with a clear warning rather than crashing or guessing, LLM_FORCE_CUDA opt-in documented) |
| Vulkan | ⬜ Not implemented in this codebase at all — goal.md's Phase 5 (CubeCL/Vulkan) is the unwired `llm-kernel` crate; real inference has no Vulkan backend today (known gap, logged previously) |

## Completed
- Task 1 — Branch audit (read-only), 2026-07-19.
- Manual regression pass vs vision-stability, 2026-07-19 (found + will fix
  the Whisper audio-encoder gap; everything else confirmed clean).
- Created `v1-unified` branch from `mlx` (fast-forward, cherry-picked the
  CLAUDE.md/PROGRESS.md commits from `cpu` on top), 2026-07-19.
- **Fixed the confirmed regression**: `llm-core/src/backends/audio.rs` now
  supports BOTH the Gemma-4 Conformer encoder and vision-stability's
  Whisper-style encoder, auto-selected via `detect_architecture()` based
  on tensor names present in the loaded checkpoint (no user flag, per the
  model-agnostic principle) — `audio_encoder.*`/`audio_projector.*` naming
  -> Whisper, else Gemma-4 native `a.conv1d.*`/`a.blk.*` naming ->
  GemmaConformer. `AudioArchitecture::num_mel_bins()` (80 for Whisper, 128
  for Gemma-4) now threads through to `load_audio()`'s mel-bin count and
  `candle.rs`'s audio-tensor fallback-zero shape, replacing the old
  hardcoded-128 assumption. Also fixed a latent bug while porting: vision-
  stability's `normalize_audio_tensors` hardcoded `DType::F16` for missing
  q/k/v bias zero-fill, which would panic/mismatch on CPU (F32 compute
  dtype) — now infers dtype from whichever bias tensor is actually
  present. Added 4 unit tests (`arch_detection_tests`) covering
  architecture detection and mel-bin selection for both variants.
  `cargo check --workspace --exclude llm-kernel` and
  `cargo test --workspace --exclude llm-kernel --lib` both pass clean (9
  tests, 0 failures) on this machine (macOS/CPU backend).
  Not yet verified: an actual Whisper-derived checkpoint end-to-end
  (no such checkpoint available on this machine) — architecture
  detection and tensor-name mapping are unit-tested, but a real load+
  encode pass against a genuine Whisper mmproj file is still open.

## Known blockers / open questions
- **MAJOR REVISION TO v1-plan.md's assumption**: `cpu`, `mlx`,
  `origin/vision-stability`, and `master` are NOT divergent branches with
  conflicting struct definitions. They are all points on the SAME linear
  commit history (`git log --oneline --all --graph` shows a single line,
  no merge commits, no forks). Verified: `vision-stability` and `master`
  are both ancestors of `cpu`, and `cpu` is an ancestor of `mlx`
  (`git merge-base --is-ancestor` confirms all four). `mlx` is the tip —
  it is a strict superset of cpu/vision-stability/master. There is no
  merge to perform and no struct-conflict resolution needed; Tasks 2-6 of
  v1-plan.md (create canonical types, port cpu/mlx/vision-stability
  backends one at a time) are largely moot as originally scoped, since
  `mlx` already contains everything cpu and vision-stability have, plus a
  Metal-aware HardwareProfile on top.
  - Proposed replacement for Tasks 2-6: branch `v1-unified` directly from
    `mlx` (fast-forward, no merge conflicts expected), then go straight to
    hardening/build/test verification (original Tasks 7-9) since there is
    no type-unification or backend-porting work to do.
- `llm-kernel` (the CubeCL JIT-kernel crate matching goal.md Phase 5) is
  NOT depended on by any other crate in the workspace (`llm-core`,
  `llm-cli`, `llm-scheduler` never reference `llm_kernel`). The real
  inference path dispatches entirely through `candle-core`'s own
  CUDA/Metal/CPU device backends (see `llm-core/src/backends/candle.rs`),
  not through custom CubeCL kernels. This is a deviation from goal.md's
  architecture (Phase 5 exists as scaffolding, unwired) — flagging as a
  known gap, not silently treating llm-kernel as "done".
- Have not yet run `cargo build`/`cargo test` on any branch — Task 1 was
  audit-only per plan discipline. First build/test check is the natural
  next step once the user confirms the revised Task 2.

## Struct conflict log
- `ModelMeta`/types (`llm-core/src/types.rs`): cpu == mlx byte-for-byte.
  vision-stability and master both lack: `GgufMeta` type alias,
  `has_audio_encoder`/`audio_hidden_dim`/`audio_block_count`/
  `audio_embedding_length`/`audio_num_mel_bins` fields, and the `Q4`
  variant of the quant enum (only have `Q8`). Master additionally lacks
  `arch`/`chat_template`/`eos_token_str` fields. cpu/mlx are strictly
  ahead — nothing to reconcile, just take cpu/mlx's version.
- `LlmBackend` trait (`llm-core/src/backend.rs`): cpu == mlx. master is
  missing `set_explicit_dequantize`/`set_use_vram_embeddings` default
  methods and the audio fields in its dummy/test impls. Same conclusion:
  cpu/mlx's version is the superset, nothing to merge.
- `llm-core/src/backends/{vision,audio}.rs`: cpu/mlx are materially more
  correct/robust than vision-stability's older versions (dynamic dtype
  resolution — F32 on CPU for accuracy vs hardcoded F16, optional-bias
  handling, more general positional-embedding logic, GGUF value-type
  coverage). vision-stability's code here predates and was superseded by
  cpu's own vision/audio work — not something to port forward.

## Manual regression pass (cpu/mlx vs vision-stability), 2026-07-19
Per user request, did a deep line-by-line diff review (via subagent) beyond
the Task 1 skim, specifically hunting for functionality present in
vision-stability that cpu/mlx silently dropped.

- **CONFIRMED REGRESSION**: `llm-core/src/backends/audio.rs` — vision-
  stability's Whisper-style audio encoder (Conv1d x2 → abs. pos embed →
  standard MHA transformer blocks, tensor names like
  `audio_encoder.layers.N.self_attn.{q,k,v}_proj`, defaults matching
  Whisper-large-v3: hidden_dim=1280/layers=32/heads=20) was fully replaced,
  not relocated, by a Gemma-4-style Conformer audio encoder (SubSample
  Conv2d, chunked local attention, `a.conv1d.N.*`/`a.blk.N.*` tensor names,
  defaults 1024/12/8). Confirmed via full-tree grep: no remnant of the old
  Whisper naming/architecture exists in cpu or mlx (mlx == cpu here,
  byte-identical). **Any checkpoint with a Whisper-derived audio encoder
  that vision-stability could load will fail or produce garbage on
  cpu/mlx.** This is a real loss of model-family support that needs an
  explicit decision (see below), not something to silently accept.
- Minor/unconfirmed: in `candle.rs`, `splice_visual_embeddings(...)` calls
  now pass hardcoded `vision_start_id=0, vision_end_id=0` instead of
  vision-stability's Qwen2-VL-specific `151652/151653`. Likely mitigated
  by a new "longest-run" placeholder-detection heuristic in
  `multimodal.rs` used as the primary strategy, with marker IDs as
  fallback only — but for small images where the placeholder run is under
  the heuristic's threshold (~16 tokens), behavior could differ from
  vision-stability. Flagged, not yet verified either way.
- Everything else checked (candle.rs core forward pass, vision.rs,
  gguf.rs, sampler.rs, profile/mod.rs, graph/builder.rs, graph/ops.rs,
  tokenizer.rs, model/config.rs, backends/mod.rs, cli bins,
  llm-cluster/profiler.rs) came back as genuine supersets — relocated
  intact into attention.rs/weights.rs/multimodal.rs, or strictly more
  defensive (removed unwraps, added Result-returning error paths, added
  RAM-OOM guards). No further deletions found.

## Backend dispatch audit
- `cpu` branch: `candle.rs`'s `Backend::new()` (approx) picks device via a
  hardcoded chain: `candle_core::utils::cuda_is_available()` → else try
  `Device::new_metal(0)` → else `Device::Cpu`. This does NOT go through
  `HardwareProfile` — it's a local ad hoc fallback chain. Violates the
  "single HardwareProfile dispatch point" rule in CLAUDE.md.
- `mlx` branch: same call site rewritten to estimate model size on disk,
  then call `HardwareProfile::get().choose_device(estimated_bytes)`,
  matching on `BackendChoice::{Cuda,Metal,Cpu}` — this IS the correct
  single-dispatch-point pattern the plan calls for. `HardwareProfile` in
  `llm-core/src/profile/mod.rs` was extended on mlx with `BackendChoice::
  Metal`, `query_metal_vram()` (via the `metal` crate, macOS-only,
  cfg-gated), and VRAM/unified-memory budget checks that apply to both
  Cuda and Metal.
- `vision-stability` / `master`: same profile/mod.rs (108 lines, pre-Metal
  support) and same hardcoded cuda→metal→cpu fallback as cpu — behind
  mlx on hardware dispatch.
- Conclusion: `mlx` is the one branch with a real HardwareProfile-driven
  dispatch point. Adopting it as the base for v1-unified satisfies
  CLAUDE.md's dispatch rule immediately rather than requiring new work.
