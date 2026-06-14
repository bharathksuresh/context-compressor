> **⚠️ ARCHIVED / SUPERSEDED.** Original phased README for the product-oriented proxy design. The
> current entry point is [`../../README.md`](../../README.md); the current build plan is
> [`../PLAN.md`](../PLAN.md). Kept for reference.

# Context Compressor

A transparent middleware that sits between an application and the Anthropic API, scores every token in the request context for importance, prunes low-value tokens, and forwards a smaller request to Claude. One dial controls how aggressively to compress.

This README is written to be **executed by a coding agent** (Claude Sonnet / Haiku). Each phase has an explicit goal, prerequisites, steps, and a verification check. Do phases in order. Do not skip verification.

---

## 0. Objective

Build a working Anthropic-compatible proxy that compresses request context with measurable, validated quality preservation. Start cheap (heuristic + off-the-shelf attention), validate the approach with perturbation tests, then upgrade to a fine-tuned scorer once the pipeline is proven end-to-end.

**Primary use case:** software-development contexts (repos, files, diffs, traces, multi-turn coding sessions).

**Non-goals (for v1):** abstractive summarization of context, multi-modal input, hosting Claude ourselves, real KV-cache eviction (impossible through a proxy — attention states are not exposed by the Anthropic API).

**Success criteria for v1:**
- Proxy passes uncompressed traffic byte-identically (dial = 0).
- At dial = 0.5, on a held-out set of 100 coding tasks, compressed context produces answers judged equivalent to uncompressed ≥95% of the time, at ≥40% token reduction on prose-heavy contexts.
- Effective cost (accounting for Anthropic prompt caching) beats uncompressed-but-cached baseline in multi-turn sessions.

---

## 1. Architecture (brief)

```
your app ──► [compressor :8000] ──► api.anthropic.com
                │
                ├── question / context split
                ├── always-keep mask (URLs, numbers, code, quoted strings, traces)
                ├── scorer (pluggable seam)
                │     ├── heuristic   (BM25 / keyword overlap)        ← Phase 2
                │     ├── attention   (Qwen2.5-1.5B, output_attentions)← Phase 3
                │     └── trained     (ModernBERT token classifier)    ← Phase 5
                ├── threshold from dial via calibration table
                ├── reassemble in original order, span-aware
                └── forward; return response + X-Compression-Stats header
```

The **scorer seam** is the contract: every scorer implements `score_tokens(question, context) → per-token keep-probability`. You can swap implementations without touching the rest of the pipeline. The proxy ships and runs on the heuristic scorer immediately; attention and trained scorers drop in later.

Full design rationale (two-path code/prose architecture, hierarchical selection, prompt-caching strategy) is in `docs/DESIGN.md` — to be copied from the v2 design document into the repo at Phase 1. **Read it before Phase 3.**

---

## 2. Repository layout (target)

```
context-compressor/
├── README.md                    # this file
├── docs/
│   └── DESIGN.md                # full design (copy from design v2)
├── pyproject.toml
├── compressor/
│   ├── __init__.py
│   ├── server.py                # FastAPI proxy
│   ├── pipeline.py              # split → score → mask → threshold → reassemble
│   ├── always_keep.py           # regex + span detection
│   ├── reassembly.py            # span-aware reconstruction
│   ├── calibration.py           # (content_type, dial) → threshold lookup
│   └── scorers/
│       ├── base.py              # ABC + Scorer protocol
│       ├── heuristic.py         # BM25 + keyword overlap
│       ├── attention.py         # Qwen/Llama attention extraction
│       └── trained.py           # ModernBERT (Phase 5)
├── scripts/
│   ├── download_models.py
│   ├── run_perturbation_eval.py
│   └── build_calibration_table.py
├── tests/
│   ├── test_passthrough.py
│   ├── test_always_keep.py
│   ├── test_scorers.py
│   └── fixtures/
├── data/                        # gitignored: labels, eval sets
├── models/                      # gitignored: downloaded weights
└── docker/
    └── Dockerfile
```

---

## 3. Phase 0 — Environment setup

**Goal:** working Python env with GPU support, models downloaded, tests pass empty.

**Prerequisites**
- Linux or macOS; Python 3.11+.
- NVIDIA GPU with ≥8 GB VRAM for Phase 3 (Qwen-1.5B in bf16 fits comfortably). CPU works but expect 10–50× slower attention extraction.
- ~20 GB free disk for model weights.
- An `ANTHROPIC_API_KEY` for end-to-end tests.

**Steps**

1. Initialize the repo and Python env:
   ```bash
   git init context-compressor && cd context-compressor
   python -m venv .venv && source .venv/bin/activate
   pip install --upgrade pip
   ```

2. Create `pyproject.toml` with these dependencies:
   ```toml
   [project]
   name = "context-compressor"
   version = "0.1.0"
   requires-python = ">=3.11"
   dependencies = [
     "fastapi>=0.110",
     "uvicorn[standard]>=0.27",
     "httpx>=0.27",
     "pydantic>=2.6",
     "transformers>=4.45",
     "torch>=2.3",
     "accelerate>=0.30",
     "tokenizers>=0.20",
     "tiktoken>=0.7",            # for Anthropic-compatible counting
     "rank-bm25>=0.2",
     "regex>=2024.5",
     "numpy>=1.26",
     "pytest>=8.0",
     "python-dotenv>=1.0",
     "anthropic>=0.34",          # end-to-end tests only
     "huggingface-hub>=0.24",
   ]
   ```

3. Install:
   ```bash
   pip install -e .
   ```

4. Verify GPU (optional but recommended):
   ```bash
   python -c "import torch; print('CUDA:', torch.cuda.is_available(), 'Device:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu')"
   ```

5. Create `.env` (gitignored):
   ```bash
   echo "ANTHROPIC_API_KEY=sk-ant-..." > .env
   echo ".env" >> .gitignore
   echo "models/" >> .gitignore
   echo "data/" >> .gitignore
   echo ".venv/" >> .gitignore
   echo "__pycache__/" >> .gitignore
   ```

**Verification:** `pytest tests/` runs (zero tests is fine; just confirms env). `python -c "import transformers, torch, fastapi"` succeeds.

---

## 4. Phase 1 — Proxy skeleton (passthrough)

**Goal:** an Anthropic-compatible server that forwards requests byte-identically and returns responses unchanged. No compression yet. This proves the plumbing before we touch ML.

**Steps**

1. Create `compressor/server.py`:
   ```python
   import os, json
   from fastapi import FastAPI, Request, Response
   from fastapi.responses import StreamingResponse
   import httpx

   ANTHROPIC_BASE = "https://api.anthropic.com"
   app = FastAPI(title="context-compressor")

   @app.post("/v1/messages")
   async def messages(request: Request):
       body = await request.body()
       # Pass through headers except hop-by-hop ones
       fwd_headers = {
           k: v for k, v in request.headers.items()
           if k.lower() not in {"host", "content-length", "connection"}
       }
       compression = float(request.headers.get("x-compression", "0.0"))

       # Phase 1: passthrough only. Compression hook will go here in Phase 2+.
       compressed_body = body

       streaming = b'"stream":true' in body or b'"stream": true' in body
       async with httpx.AsyncClient(timeout=httpx.Timeout(600.0)) as client:
           if streaming:
               req = client.build_request(
                   "POST", f"{ANTHROPIC_BASE}/v1/messages",
                   content=compressed_body, headers=fwd_headers,
               )
               upstream = await client.send(req, stream=True)
               return StreamingResponse(
                   upstream.aiter_raw(),
                   status_code=upstream.status_code,
                   headers={"X-Compression-Stats": json.dumps({"ratio": 1.0, "passthrough": True})},
                   media_type=upstream.headers.get("content-type", "text/event-stream"),
                   background=None,
               )
           resp = await client.post(f"{ANTHROPIC_BASE}/v1/messages",
                                    content=compressed_body, headers=fwd_headers)
           out_headers = dict(resp.headers)
           out_headers["X-Compression-Stats"] = json.dumps({"ratio": 1.0, "passthrough": True})
           return Response(content=resp.content, status_code=resp.status_code, headers=out_headers)

   @app.get("/health")
   def health(): return {"ok": True}
   ```

2. Run it:
   ```bash
   uvicorn compressor.server:app --host 0.0.0.0 --port 8000
   ```

3. Test end-to-end against the proxy:
   ```python
   # tests/test_passthrough.py
   import os, anthropic
   def test_passthrough():
       client = anthropic.Anthropic(base_url="http://localhost:8000")
       msg = client.messages.create(
           model="claude-haiku-4-5",
           max_tokens=50,
           messages=[{"role": "user", "content": "Say only the word: pong"}],
       )
       assert "pong" in msg.content[0].text.lower()
   ```

**Verification:** `pytest tests/test_passthrough.py` passes. Streaming also works:
```bash
curl -N http://localhost:8000/v1/messages \
  -H "x-api-key: $ANTHROPIC_API_KEY" -H "anthropic-version: 2023-06-01" \
  -H "content-type: application/json" \
  -d '{"model":"claude-haiku-4-5","max_tokens":50,"stream":true,"messages":[{"role":"user","content":"count to 3"}]}'
```

---

## 5. Phase 2 — Heuristic scorer + always-keep mask

**Goal:** real compression with zero ML. Establishes the pipeline contract end-to-end. This alone delivers value on filler-heavy contexts.

### 5.1 The scorer protocol

`compressor/scorers/base.py`:
```python
from typing import Protocol, Sequence
from dataclasses import dataclass

@dataclass
class TokenScore:
    token: str
    start: int          # byte offset in original context
    end: int
    keep_prob: float    # 0..1
    forced: bool = False  # always-keep span override

class Scorer(Protocol):
    def score(self, question: str, context: str) -> list[TokenScore]: ...
```

### 5.2 Always-keep mask

`compressor/always_keep.py` — detect spans that must never be modified:
- Code fences (```` ```...``` ````) and inline code (`` `...` ``)
- URLs (`https?://...`)
- Numeric literals (integers, floats, hex, percentages, versions)
- Quoted strings (single, double, backtick)
- Stack-trace lines (`File "...", line N` or language-specific patterns)
- Diff hunks (`@@ ... @@` blocks and `+`/`-` prefixed lines)
- Caller annotations `<keep>...</keep>`

Implement with the `regex` library (PCRE-style); return a list of `(start, end)` byte spans. The pipeline forces `keep_prob=1.0` and `forced=True` on tokens whose span overlaps any masked region.

### 5.3 Heuristic scorer

`compressor/scorers/heuristic.py`:
- Tokenize context into sentences/clauses (split on `.?!\n` respecting code fences).
- Score each unit with BM25 against the question tokens, plus a bonus for exact identifier overlap (camelCase / snake_case extraction).
- Distribute the unit score uniformly to its tokens.
- Output per-token `keep_prob` normalized to [0, 1] via a sigmoid on the BM25 score.

### 5.4 Pipeline wiring

`compressor/pipeline.py`:
```python
def compress(messages: list[dict], dial: float, scorer: Scorer,
             threshold_table: dict) -> tuple[list[dict], dict]:
    # 1. Split: last user message = question; everything else's text content = context.
    # 2. For each context block: scorer.score(question, block) -> TokenScores.
    # 3. Apply always-keep mask (force keep_prob = 1.0).
    # 4. Look up threshold = threshold_table[content_type][quantize(dial)].
    # 5. Drop tokens with keep_prob < threshold AND not forced.
    # 6. Reassemble surviving tokens span-aware (preserve sentence boundaries;
    #    collapse multiple dropped spans into a single "[...]" marker).
    # 7. Return new messages + stats.
```

Plug it into `server.py` between reading the body and forwarding.

### 5.5 Calibration (heuristic)

For Phase 2, hand-pick thresholds. A reasonable starting table (refine later):
```python
THRESHOLD_TABLE = {
    "prose": {0.2: 0.20, 0.4: 0.30, 0.6: 0.40, 0.8: 0.55},
    "code":  {0.2: 0.10, 0.4: 0.15, 0.6: 0.20, 0.8: 0.30},  # very conservative
    "mixed": {0.2: 0.15, 0.4: 0.25, 0.6: 0.35, 0.8: 0.45},
}
```

**Verification**
- Unit tests: always-keep regexes catch known patterns (`tests/test_always_keep.py`).
- Integration test: send a 5k-token prose context with question "what does the user want?" at `X-Compression: 0.6`. Ratio header reports >30% reduction; answer quality compared to dial=0 by eye (Phase 4 automates this).
- Regression test: dial=0 produces byte-identical output to passthrough.

---

## 6. Phase 3 — Attention-based scorer (Qwen / Llama)

**Goal:** drop in an attention-based scorer that beats the heuristic on real tasks. This is the experimental core you wanted — getting attention weights out of an open model and turning them into importance scores.

### 6.1 Model choice

Recommended default: **`Qwen/Qwen2.5-1.5B-Instruct`**.
- 1.5B params, ~3 GB in bf16 → fits on 8 GB GPU comfortably.
- Open weights, no gated access, no license acceptance.
- 32k context. Strong at code; multilingual.
- Available on Hugging Face Hub.

Alternatives:
| Model | Params | VRAM (bf16) | Gated? | Notes |
|---|---|---|---|---|
| `Qwen/Qwen2.5-1.5B-Instruct` | 1.5B | ~3 GB | No | Default. |
| `Qwen/Qwen2.5-Coder-1.5B-Instruct` | 1.5B | ~3 GB | No | Try this if code dominates. |
| `Qwen/Qwen2.5-7B-Instruct` | 7B | ~14 GB | No | Better attention quality, ~5× slower. |
| `meta-llama/Llama-3.2-1B-Instruct` | 1B | ~2.5 GB | Yes | Needs HF token + accepted license. 128k ctx. |
| `meta-llama/Llama-3.2-3B-Instruct` | 3B | ~6 GB | Yes | Same gating; better quality. |

**Important:** to read attention weights you must load with `attn_implementation="eager"`. Flash-Attention and SDPA implementations do **not** materialize attention matrices, so `output_attentions=True` silently returns `None`. Eager attention is slower and uses more memory but it is the only path that exposes the weights.

### 6.2 Download weights

`scripts/download_models.py`:
```python
from huggingface_hub import snapshot_download
import os
os.makedirs("models", exist_ok=True)
snapshot_download(
    repo_id="Qwen/Qwen2.5-1.5B-Instruct",
    local_dir="models/qwen2.5-1.5b-instruct",
    local_dir_use_symlinks=False,
)
print("done")
```
Run: `python scripts/download_models.py`. (For Llama: `huggingface-cli login` first with a token that has accepted the gated license.)

### 6.3 Attention extraction

`compressor/scorers/attention.py`:
```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from .base import Scorer, TokenScore

class AttentionScorer:
    def __init__(self, model_path: str, device: str = "cuda",
                 layers: tuple[float, float] = (0.6, 0.95),
                 sink_tokens: int = 4):
        self.tok = AutoTokenizer.from_pretrained(model_path)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_path,
            torch_dtype=torch.bfloat16,
            device_map=device,
            attn_implementation="eager",   # REQUIRED to get attentions
        ).eval()
        n_layers = self.model.config.num_hidden_layers
        self.layer_lo = int(layers[0] * n_layers)
        self.layer_hi = int(layers[1] * n_layers)
        self.sink_tokens = sink_tokens

    @torch.no_grad()
    def score(self, question: str, context: str) -> list[TokenScore]:
        # Format: context first (so question tokens attend back to it)
        prompt = f"<context>\n{context}\n</context>\n<question>\n{question}\n</question>"
        enc = self.tok(prompt, return_tensors="pt", return_offsets_mapping=True)
        input_ids = enc.input_ids.to(self.model.device)
        offsets = enc.offset_mapping[0].tolist()

        out = self.model(input_ids=input_ids, output_attentions=True, use_cache=False)
        # out.attentions: tuple of len n_layers, each (1, n_heads, seq, seq)

        # Find context-token range and question-token range by offset.
        ctx_start = prompt.index("<context>") + len("<context>\n")
        ctx_end   = prompt.index("</context>")
        q_start   = prompt.index("<question>") + len("<question>\n")
        q_end     = prompt.index("</question>")

        ctx_idx = [i for i, (s, e) in enumerate(offsets) if s >= ctx_start and e <= ctx_end]
        q_idx   = [i for i, (s, e) in enumerate(offsets) if s >= q_start and e <= q_end]

        # Aggregate: attention FROM question tokens TO context tokens,
        # averaged across heads, summed across selected layers.
        attn_to_ctx = torch.zeros(len(ctx_idx), device=self.model.device)
        for L in range(self.layer_lo, self.layer_hi):
            a = out.attentions[L][0]           # (n_heads, seq, seq)
            a = a.mean(dim=0)                  # (seq, seq) — head mean
            # rows = source (attending), cols = target (attended-to)
            sub = a[q_idx][:, ctx_idx]         # (n_q, n_ctx)
            attn_to_ctx += sub.mean(dim=0)     # average over question tokens

        # Zero out attention sinks (first few tokens always over-attended)
        for i, ti in enumerate(ctx_idx[: self.sink_tokens]):
            attn_to_ctx[i] = 0.0

        # Normalize to keep-probability in [0, 1] via robust scaling
        v = attn_to_ctx.float().cpu()
        v = (v - v.quantile(0.10)) / (v.quantile(0.90) - v.quantile(0.10) + 1e-6)
        v = v.clamp(0, 1)

        # Convert back to context-byte-offset TokenScores
        scores = []
        for j, tok_idx in enumerate(ctx_idx):
            s, e = offsets[tok_idx]
            s -= ctx_start; e -= ctx_start
            scores.append(TokenScore(
                token=self.tok.decode(input_ids[0, tok_idx]),
                start=s, end=e,
                keep_prob=float(v[j]),
            ))
        return scores
```

Notes on this aggregation:
- **Later layers > early layers.** Early layers do syntactic bookkeeping; later layers track semantics. `(0.6, 0.95)` skips the very last layer, which can be output-token-biased.
- **Cross-attention from question to context only.** We do not care about context→context or question→question attention.
- **Mean across heads** is the safe default. Per-head selection (top-k or learned weights) is a future improvement.
- **Sink suppression.** The first 1–4 tokens of any sequence reliably attract disproportionate attention; zero them out before normalization.
- **Robust normalization (10th/90th percentile)** beats min-max; min-max gives outliers too much pull.

### 6.4 Span aggregation

Token-level scores produce token-soup if applied naively. After scoring:
1. Group tokens into sentence/clause spans (reuse the splitter from Phase 2).
2. Span score = mean of the top-50% token scores within the span (trim outliers).
3. Threshold on **span** scores, not tokens.
4. Within a kept span, every token survives verbatim (matches the always-keep philosophy).

### 6.5 Long contexts (>8k tokens)

If `len(context_tokens) > 6000`, chunk the context into overlapping windows of 4000 tokens with 500-token stride, run the scorer on each (with the same question prepended), and take the per-token max across overlapping windows. This is enough for ~50k-token contexts. Beyond that, add a Stage-A pre-filter (BM25 over chunks) — see `docs/DESIGN.md`.

### 6.6 Wire it in

Make the scorer pluggable via config:
```python
SCORER = os.getenv("COMPRESSOR_SCORER", "heuristic")   # heuristic | attention | trained
```
At startup, instantiate the chosen scorer once and reuse it across requests. The Qwen model takes a few seconds to load; you do **not** want to reload per-request.

**Verification**
- Latency: at 8k context, scoring should complete in <500 ms on GPU, <10 s on CPU. Log it.
- Sanity: on a context where the answer is a single sentence, the highest-scored span should contain that sentence ≥80% of the time across a hand-built mini-set of 20 examples.
- Compression vs. heuristic: at fixed quality (Phase 4), attention should compress further than heuristic on at least 60% of test cases. If it doesn't, your aggregation is wrong before your model is wrong — recheck sink suppression, layer range, and head averaging.

---

## 7. Phase 4 — Perturbation validation

**Goal:** stop trusting your scorer and start measuring it. Without this you cannot tell heuristic from attention from trained.

### 7.1 The test

For each `(context, question, reference_answer)` example:
1. Score the context with the scorer under test.
2. Sort spans by score.
3. Delete the **lowest-scoring** k% of spans → "compressed" context.
4. Delete a **random** k% of spans → "random-baseline" context.
5. Ask Claude both questions; compare answers to `reference_answer` with a judge prompt.

A scorer is working iff at the same k%, the compressed answer-quality is meaningfully above the random baseline. If they tie, your scorer is doing nothing useful — investigate.

### 7.2 Eval set

Bootstrap quickly with a mix of:
- **Hand-built** (30 examples): take a few real coding contexts, write questions, write reference answers. Two hours of work; high signal.
- **Synthetic** (200 examples): pick a function from a public repo; ask Claude to generate a question answerable only from that function and write the reference answer. The "relevant span" is known by construction — gold for evaluation.
- **Issue→PR** (later, when scaled): see `docs/DESIGN.md` §10.1.1.

Store eval set under `data/eval/v1.jsonl` (gitignored — may contain copyrighted code).

### 7.3 Judge

```python
JUDGE_PROMPT = """You are evaluating answer equivalence.
Reference answer:
{ref}

Candidate answer:
{cand}

Does the candidate answer contain the same factual content as the reference,
without contradicting it? Output one token: YES or NO."""
```
Use `claude-haiku-4-5` for the judge; it's cheap and consistent. Run each comparison 3× and majority-vote.

### 7.4 Script

`scripts/run_perturbation_eval.py` should output a table like:
```
Scorer       k%   compressed_acc   random_acc   delta
heuristic    30%  0.84             0.61         +0.23
heuristic    50%  0.71             0.42         +0.29
attention    30%  0.91             0.61         +0.30
attention    50%  0.83             0.42         +0.41
```
If `delta` for `attention` is not bigger than `heuristic`, attention has no edge — debug before going further.

### 7.5 Build the real calibration table

Once perturbation eval works, sweep `k% ∈ {10, 20, 30, 40, 50, 60, 70}` and pick, per content type, the largest k that keeps `compressed_acc ≥ uncompressed_acc − budget(dial)`. Write to `compressor/calibration.py`.

**Verification:** the calibration script runs end-to-end and emits a JSON table. Replace the hand-picked thresholds from Phase 2 with this learned table.

---

## 8. Phase 5 — Trained scorer (when ready to fine-tune)

### 8.1 Should you fine-tune?

**Not yet.** Finish Phases 0–4 first. Attention scorers from off-the-shelf Qwen, with disciplined aggregation and perturbation validation, can match or beat poorly-trained scorers. Only fine-tune when:
- Perturbation eval shows a clear ceiling you can't move with aggregation tweaks (layer range, head selection, normalization).
- You have ≥5k labeled examples (see §8.3).
- You have a clear "what would training improve" hypothesis grounded in eval failures.

### 8.2 What to fine-tune (and what not to)

**Fine-tune:** `answerdotai/ModernBERT-base` (~150M params, bidirectional, 8k context) as a **token classifier**.
- Bidirectional is essential — a token's importance depends on what follows it. A decoder-only model cannot score correctly.
- Cheap to train (single GPU, hours).
- 8k context covers most prose chunks; long contexts handled by windowing.

**Do not fine-tune** the Qwen/Llama attention model for this. They're 1B+ generative models; you'd be wasting capacity. Use them only as off-the-shelf attention sources or as label generators.

### 8.3 Label generation (three sources, mix in this ratio for a coding focus)

1. **GitHub issue→PR mining (50% of training data) — free, in-distribution.**
   The merged PR identifies the code that mattered.
   - Mine `(issue, PR)` pairs from permissively-licensed repos (≥500 ⭐, Python + TypeScript first).
   - Filter: PR touches ≤5 files, ≤200 changed lines, CI green, not docs-only.
   - Checkout repo at **PR's parent commit** (pre-fix state — never label the fixed state, that leaks the answer).
   - Diff → changed files → AST nodes (tree-sitter). Changed nodes labeled 1.0; one-hop graph neighbors (callers, callees, referenced types) 0.7; everything else 0.0.
   - Question = issue title + body. Context = relevant files + distractor files from same repo at ~1:2 ratio.
   - Target: 5k–10k pairs → 50k–100k 8k-windows.

2. **LLM distillation (30%) — for prose contexts.** Prompt Claude with `(context, question)`: *"Copy verbatim the minimal set of sentences from the context needed to answer."* Align extracted substrings back to token positions. Use 3 temperature samples (0.3/0.7/1.0) and label each span by the fraction of samples that kept it — captures real ambiguity. Target 10k examples.

3. **Synthetic-by-construction (20%) — cheap volume.** Pick a function; ask Claude to generate questions answerable only from it. Relevant set known by construction. Target 5k examples.

**Validation tier (always run):** on a 500-example held-out set, do perturbation tests on labeled-positive spans — deleting them should degrade Claude's answer. If a label source fails this check, downweight it. Cheap insurance against label noise.

### 8.4 Training setup

- Hardware: single A100 40GB or RTX 4090. bf16. Hours-scale, not days.
- Input: `[CLS] question [SEP] context-window [SEP]`, max 8192 tokens.
- Head: `Linear(768→256) + GELU + Dropout(0.1) → Linear(256→1) → sigmoid`.
- Auxiliary content-type head (3-way: prose/code/mixed) on `[CLS]` at loss weight 0.1 — feeds the calibration lookup for free.
- Loss: soft-label `BCEWithLogitsLoss`, masked over question and special tokens. `pos_weight = clamp(neg/pos, 1, 5)` per batch. Label smoothing 0.05.
- Optimizer: AdamW; lr 3e-5 backbone, 1e-4 head; 5% linear warmup → cosine decay; weight decay 0.01.
- Batch: effective 32 (grad-accum as needed). 3 epochs. Grad-clip 1.0.
- Curriculum: epoch 1 windows ≤2k prose-weighted; epochs 2–3 full 8k full-mix.
- **Repo-level split** between train/val/test (no repo overlap) — required to test generalization.
- Eval during training: token-AUC and span-F1 per epoch; a 400-task end-to-end mini-benchmark per checkpoint at 3 fixed thresholds. **This benchmark — not token F1 — picks the shipped checkpoint.**
- Export `model.safetensors`; bake into the Docker image alongside the calibration table.

### 8.5 Hand-off

Once training is done, the trained scorer slots into the same `Scorer` protocol. Switch `COMPRESSOR_SCORER=trained` and re-run Phase 4 perturbation eval to confirm the upgrade.

---

## 9. Phase 6 — Code path (deferred but documented)

When prose token compression is solid, add structural code compression: tree-sitter parsing → symbol graph → relevance propagation from question seeds → keep / skeletonize / drop whole functions. This becomes the production path for code-heavy contexts because token-level pruning of code is fragile no matter how good the scorer.

Full design in `docs/DESIGN.md` §3.2. Not required for the v1 token-optimization experiment, but the always-keep mask in Phase 2 keeps code intact until then.

---

## 10. Phase 7 — Prompt-cache awareness (do not skip)

The dragon. Anthropic prompt caching gives ~90% input discount on cached prefixes. Naive question-conditioned compression changes the prefix every request → permanent cache misses → **you can pay more than uncompressed**.

Mitigations to implement before claiming any production win:
1. **Deterministic per-file compression.** Same file + same dial → byte-identical output across calls.
2. **Two-zone layout.** `[system][stable compressed corpus — cache breakpoint][volatile tail: recent turns + question]`. Question-aware scoring applies only to the volatile tail.
3. **Compress prefix question-agnostically** — replace the question with a fixed task descriptor ("software development assistance on this repository") so prefix scoring stays stable across turns.
4. **Track effective cost** in the stats header, comparing against the uncompressed-but-cached baseline. Land a failing test if a config regresses this.

This is the difference between a demo and a product.

---

## 11. Docker

`docker/Dockerfile`:
```dockerfile
FROM nvidia/cuda:12.4.1-runtime-ubuntu22.04
RUN apt-get update && apt-get install -y python3.11 python3.11-venv python3-pip git && rm -rf /var/lib/apt/lists/*
WORKDIR /app
COPY pyproject.toml .
RUN pip install -e .
COPY compressor/ ./compressor/
COPY models/qwen2.5-1.5b-instruct/ ./models/qwen2.5-1.5b-instruct/
ENV COMPRESSOR_SCORER=attention
ENV COMPRESSOR_MODEL_PATH=/app/models/qwen2.5-1.5b-instruct
EXPOSE 8000
CMD ["uvicorn", "compressor.server:app", "--host", "0.0.0.0", "--port", "8000"]
```
Build & run:
```bash
docker build -f docker/Dockerfile -t context-compressor .
docker run --gpus all -p 8000:8000 --env-file .env context-compressor
```

---

## 12. Order of operations (TL;DR for the agent)

1. Phase 0: env up, deps installed, GPU verified. ✅
2. Phase 1: passthrough proxy works, streaming works. ✅
3. Phase 2: heuristic scorer + always-keep mask compresses real requests at dial=0.5 without breaking answers on 5 hand-tested examples. ✅
4. Phase 3: attention scorer (Qwen2.5-1.5B) loads, returns scores, beats heuristic on a 20-example sanity set. ✅
5. Phase 4: perturbation eval automated; calibration table built from data. ✅
6. **Stop and evaluate.** Is the win convincing? If yes, optionally:
7. Phase 5: fine-tune ModernBERT only if Phase 4 shows a ceiling you can't move with aggregation. Otherwise ship Phase 4 + cache-awareness (Phase 7).
8. Phase 6: code path when prose compression is solid.

Each phase has a verification step. Do not advance with a failing verification.

---

## 13. Common pitfalls

- **`output_attentions=True` returns None.** You're using Flash-Attention or SDPA. Pass `attn_implementation="eager"`.
- **Attention scorer thinks the answer is "the".** You forgot to suppress sink tokens, or you averaged across all layers including early syntactic ones.
- **Compression "works" but answers regress on cached workflows.** You forgot Phase 7. Check effective cost, not raw ratio.
- **Code mysteriously breaks.** Token-level pruning corrupted an identifier. Always-keep mask should have caught it; check coverage. Long-term fix is the code path (Phase 6).
- **Loaded Qwen but VRAM OOMs at 8k context.** Eager attention is memory-hungry — `O(seq²)` per layer. Drop to fp16 or chunk the context (§6.5).
- **Trained scorer's token-F1 went up but end-to-end quality didn't.** Your labels are noisy. Re-run the perturbation validation tier (§8.3).

---

## 14. References

- **LLMLingua-2** (Pan et al., 2024) — bidirectional encoder for token-level pruning, labels distilled from a strong LLM. Closest prior art for the prose path; borrow the label recipe.
- **ModernBERT** (Warner et al., 2024) — modern bidirectional encoder, 8k context, fast.
- **Attention is not Explanation** (Jain & Wallace, 2019) — read this before treating raw attention as importance. Justifies the perturbation validation requirement.
- **H2O / SnapKV / Scissorhands** — KV-cache eviction methods. Not usable through the Anthropic API (no KV-cache access) but the heuristics for "which tokens carry real information" generalize.
- **Anthropic prompt caching docs** — read before Phase 7.
