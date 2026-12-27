# ModelSeeker 🔍

**An LLM reverse-engineering lab for IT students.**

Download an open LLM to your own hardware, open it up, see every tensor
inside, split text into tokens, change weights with your own hands, and
compare before/after — no GPU, no PyTorch, no 500 MB downloads. The
architecture and tensor map are read from file **headers only** (a few
KB), so it runs on a student laptop.

Explanations come in simple English + Roman Urdu, with starter
lessons in `lessons/`.

**New: `compare-models`** — the comparison view developers actually
pick models with: two Hugging Face models side by side — architecture,
layers, heads, hidden size, vocab, **context window**, estimated
parameters and size, license, **cost** and **latency**. Prices are
never invented: pass `--price-a/--price-b` (USD per 1M tokens, from
the provider's price page) and ModelSeeker does the maths. Latency is
measured only against endpoints you supply (3 short requests, median),
with keys in env vars.

**New in v2:** `probe` — black-box behaviour testing of any
OpenAI-compatible API (Groq, OpenRouter, local Ollama/LM Studio):
31 scored test questions across math, logic, Urdu/Roman Urdu, coding,
hallucination traps, instruction following and refusal behaviour,
with a markdown + JSON report card and side-by-side compare.
`finetune-pack` — a ready-to-run Kaggle/Colab LoRA notebook +
dataset template to train Qwen2.5-1.5B-Instruct on your own data.

> **AUTHORIZED USE ONLY** — inspect and modify models you downloaded
> yourself, under each model's license. Respect license terms.

## Honest limits (read this first)

- **Closed models cannot be downloaded.** ChatGPT, Claude and Gemini
  live on company servers; users only ever receive answers, never the
  weight files. No tool can reverse-engineer them from outside.
  ModelSeeker works with **open-weight** models (GPT-2, Qwen, Llama,
  DeepSeek, Mistral...) from Hugging Face.
- **Training needs a GPU.** ModelSeeker itself does not train on your
  laptop; `finetune-pack` generates a notebook you run on free
  Kaggle/Colab GPU. Your training data must be your own — copying a
  closed model's answers to train yours (distillation) violates their
  terms and is not supported.
- **`probe` scores answers, nothing more.** It sends questions through
  a model's normal API and grades the replies. It does not extract
  weights, download closed models, or copy them. Only probe endpoints
  and keys you are allowed to use; hosted APIs may charge per call.
- Token splitting uses GPT-2 style BPE (`vocab.json` + `merges.txt`).
  Models with other tokenizers (SentencePiece, tiktoken) are reported
  plainly instead of guessed. For non-GPT-2 BPE models the split is a
  close approximation.
- BF16 tensors can be read (`stats`/`compare`) but not edited in v1.
- `info` parameter count is a config-maths estimate; `tensors` gives
  the exact tensor-by-tensor count (which can include buffer tensors
  like attention masks).

## Quick start

Requirements: Python 3.10+, `numpy`, `requests`. Internet for the
Hugging Face commands.

1. Install dependencies:
   ```
   pip install numpy requests
   ```
   Expected: packages install (or "already satisfied").

2. See a model's architecture:
   ```
   python modelseeker.py info gpt2
   ```
   Expected output starts:
   ```
   Model: gpt2
   Architecture: GPT2LMHeadModel (type: gpt2)
   Layers: 12
   Attention heads: 12
   ...
   Estimated parameters: ~124 million
   ```

3. Open the model and list every tensor inside (header only):
   ```
   python modelseeker.py tensors gpt2
   ```
   Expected output starts:
   ```
   gpt2: 160 tensors, 137,022,720 parameters, 522.7 MB of weights
   Source: single model.safetensors. Only file headers were downloaded
   ```
   followed by tensors grouped layer by layer. The 522 MB weights file
   itself is **not** downloaded.

4. See how text becomes tokens:
   ```
   python modelseeker.py tokens gpt2 "Hello student, AI kaise kaam karta hai?"
   ```
   Expected: 13 tokens with IDs, e.g. `'Hello' id=15496`,
   `'␣student' id=3710`, `'␣ka' id=38387`.

5. Experiment on a local file (create the tiny test model, then
   inspect, edit and compare):
   ```
   python tests/test_roundtrip.py
   python modelseeker.py stats tests/tiny.safetensors --tensor h.0.mlp.c_fc.weight
   python modelseeker.py edit tests/tiny.safetensors --tensor h.0.attn.c_attn.weight --scale 0.0 --out modified.safetensors
   python modelseeker.py compare tests/tiny.safetensors modified.safetensors
   ```
   Expected: stats show mean/std/min/max; edit reports the mean going
   to `0.000000` and verifies by re-reading; compare reports
   `1 of 4 tensors differ`.

6. Open the student web UI:
   ```
   python modelseeker.py serve
   ```
   Expected: `ModelSeeker lab: http://127.0.0.1:8765`. Open that
   address in your browser: type a model id (try `gpt2` or
   `Qwen/Qwen2.5-0.5B`), view the layer diagram and tensor table, and
   split your own text into tokens. Ctrl+C stops the server.

7. Read the lessons in order: `lessons/01-llm-kya-hai.md`,
   `lessons/02-layers-attention.md`, `lessons/03-weight-change.md`,
   `lessons/04-black-box-analysis.md`.

8. Probe a model's behaviour (black-box report card). Local Ollama,
   free, no key:
   ```
   python modelseeker.py probe --base-url http://localhost:11434/v1 --model qwen2.5:1.5b
   ```
   Hosted API (key stays in an env var, never in code):
   ```
   export MODELSEEKER_API_KEY=your-key
   python modelseeker.py probe --base-url https://api.groq.com/openai/v1 --model llama-3.1-8b-instant
   ```
   Expected: per-category scores, then `probe-report.md` and
   `probe-report.json` saved. Add `--compare-base-url` and
   `--compare-model` to test two models side by side.

9. Compare two models side by side (cost, context window, latency):
   ```
   python modelseeker.py compare-models gpt2 Qwen/Qwen2.5-0.5B
   ```
   Expected output:
   ```
                      gpt2                 Qwen/Qwen2.5-0.5B
   Context window     1,024 tokens         32,768 tokens
   Est. parameters    ~124M (0.12B)        ~494M (0.49B)
   License            mit                  apache-2.0
   Price / 1M tokens  not set — pass --price-a   ...
   Latency            not measured — pass --endpoint-a URL   ...
   ```
   Add real prices from the provider's price page
   (`--price-a 0.20 --price-b 0.60 --tokens 2000000`) for the cost
   row, and your own endpoints (`--endpoint-a http://localhost:11434/v1
   --api-model-a qwen2.5:0.5b`) to measure latency. ModelSeeker never
   invents a price.

10. Generate your fine-tuning pack:
   ```
   python modelseeker.py finetune-pack
   ```
   Expected: `finetune-pack/` folder with a Kaggle/Colab notebook,
   a `train.jsonl` dataset template, and a Roman Urdu guide. Add your
   own examples, run the notebook on free GPU, then `probe` your
   model before/after to measure the change.

## Commands

| Command | What it does |
|---|---|
| `info <hf-model-id>` | Architecture from `config.json`, explained simply |
| `tensors <hf-model-id>` | Every tensor (name/shape/dtype/size), grouped by layer, header-only download; sharded models supported via the safetensors index |
| `tokens <hf-model-id> "text"` | GPT-2 BPE token split with IDs |
| `stats <file.safetensors> [--tensor NAME]` | mean/std/min/max of local tensors (numpy memmap) |
| `edit <file> --tensor NAME --scale X --out NEW` | Scale/zero one tensor, save a new verified file; original untouched |
| `compare <a> <b>` | Which tensors changed, and by how much |
| `compare-models <hf-a> <hf-b> [--price-a X --price-b Y] [--tokens N] [--endpoint-a URL --endpoint-b URL]` | Side-by-side model comparison: architecture, context window, est. params/size, license, cost (user-supplied prices only), latency (median of 3, your endpoints only) |
| `serve [--port 8765]` | Dark-theme web UI on localhost (stdlib only) |
| `probe --base-url URL --model NAME [--compare-base-url URL --compare-model NAME]` | Black-box behaviour test: 31 scored prompts, latency, markdown+JSON report card. API key from `MODELSEEKER_API_KEY` env var only |
| `finetune-pack [--out DIR] [--model ID]` | Kaggle/Colab LoRA notebook + JSONL dataset template + Roman Urdu guide |

## How it works

A `.safetensors` file starts with an 8-byte header length followed by a
JSON map of every tensor (name, shape, dtype, byte offsets). ModelSeeker
fetches just those bytes with HTTP Range requests, so you can map a
multi-GB model in kilobytes. Local files are memory-mapped with numpy,
so `stats`/`compare` never load a whole model into RAM. Editing rewrites
only the chosen tensor's bytes and verifies by re-reading the result.

## Roadmap

Done in v2: black-box `probe` with compare, `finetune-pack` LoRA
notebook generator, lesson 4.

Next:
- Activation viewing: run a tiny model and watch layers light up
- SentencePiece/tiktoken tokenizers, BF16 editing
- Before/after answer comparison for edited models, inside the web UI
- More probe packs (science, Pakistan studies, security awareness)

### ModelSeeker PRO (paid tier)

The plan is open-core: this free tool builds the student community,
and a separate paid **ModelSeeker PRO** adds power features for
serious students and small teams:

- **probe-pro** — 170-prompt black-box battery (math, logic, Urdu,
  coding, hallucination, instruction, safety, consistency) with
  A–F grades and an HTML report with charts
- **Fingerprint** — guess which model family answered, from style
  signals in its replies
- **Batch-edit** — many tensor edits from one recipe file, verified
- **Dataset-builder** — turn your own notes/files into a clean
  `train.jsonl` for fine-tuning

**Price: PKR 1,499 in Pakistan / $19 worldwide, one-time payment.**
Launch offer: the first 10 buyers get Pro for **PKR 999** in
exchange for feedback/review.

**Buy Pro — $19 (instant download + license key, card via Polar):**
https://buy.polar.sh/polar_cl_ONtZHMrVK56ZYLJy6NUyLhEibuJsm4mRuPEjW28BQ0L

In Pakistan (PKR 1,499, launch PKR 999 for the first 10 buyers),
order with Easypaisa/JazzCash here:
https://cyber-agency.pages.dev/#order-pro
Submit the order form, we email you the payment details, and after
payment confirmation your license key is delivered by email.
Everything in this free repo stays free.

## License

MIT — see `LICENSE`. Models you inspect keep their own licenses.
