# Build plan

Phase-by-phase, each with a **verification gate**. Hand this file to a coding agent (or work it by
hand). Do phases in order; do not advance past a failing gate. Read [`DESIGN.md`](DESIGN.md) and
[`ATTENTION.md`](ATTENTION.md) first — this file assumes them.

**Guiding rule:** every component only *scores or selects* spans of the original; nothing rewrites
text (DESIGN §2). The output is always a verbatim subsequence of the input.

---

## Target repository layout

```
context-compressor/
├── README.md                  # done
├── docs/                      # done (DESIGN, ATTENTION, PLAN, archive/)
├── pyproject.toml             # Phase 0
├── compressor/
│   ├── __init__.py
│   ├── chunk.py               # Phase 1: prose → sentence/clause spans with char offsets
│   ├── assemble.py            # Phase 1: select + reassemble verbatim with [...] markers
│   ├── compare.py             # Phase 1: run selector(s), print kept spans + ratio
│   └── selectors/
│       ├── __init__.py
│       ├── base.py            # Phase 1: Chunk dataclass + Selector protocol
│       ├── bm25.py            # Phase 1
│       ├── cross_encoder.py   # Phase 2
│       └── attention.py       # Phase 3  ← the experiment
├── examples/
│   ├── lease_sample.txt       # Phase 1: synthetic lease so it runs out of the box
│   └── gold.jsonl             # Phase 1: {doc, question, answer_span:[start,end]} records
├── eval/
│   └── perturb.py             # Phase 4: perturbation test harness
└── run.py                     # Phase 1: CLI entry point
```

---

## Phase 0 — Environment

**Goal:** a real Python with the deps, ready to import.

> **Windows note (important).** On this machine `python`/`python3` currently resolve to the Microsoft
> Store *stub* (`...\WindowsApps\python.exe`), which is not a usable interpreter. Install real Python
> 3.11+ first — from python.org or `winget install Python.Python.3.12` — and confirm
> `python -c "print(1)"` prints `1` before continuing. Use a venv to avoid the stub:
> `python -m venv .venv ; .\.venv\Scripts\Activate.ps1`.

**Steps**
1. Create the venv and activate it.
2. `pyproject.toml` dependencies (CPU-friendly; no GPU required for the default 0.5B model):
   ```toml
   [project]
   name = "context-compressor"
   version = "0.1.0"
   requires-python = ">=3.11"
   dependencies = [
     "regex>=2024.5",
     "rank-bm25>=0.2",            # BM25 selector (Phase 1)
     "numpy>=1.26",
     "torch>=2.3",               # attention selector (Phase 3); CPU build is fine
     "transformers>=4.45",       # attention selector + tokenizer
     "sentence-transformers>=3.0",  # cross-encoder selector (Phase 2)
     "pytest>=8.0",
   ]
   ```
3. `pip install -e .`

**Verification:** `python -c "import torch, transformers, rank_bm25, sentence_transformers, regex; print('ok')"`
prints `ok`. (`sentence-transformers` and `torch` are heavy; if a phase doesn't need them yet, lazy-import
inside the selector so BM25 works even before the ML deps finish installing.)

---

## Phase 1 — Skeleton that compresses with BM25

**Goal:** the full pipeline end to end on the sample lease, using the cheap lexical selector. Proves
chunking, the selector seam, selection, reassembly, and the CLI before any ML.

**Steps**
1. `examples/lease_sample.txt` — a synthetic ~2–4 page lease with clearly separated sections
   (Rent, Security Deposit, **Pets**, Maintenance, Termination, …). Put a couple of pet-related lines
   *outside* the Pets section on purpose (e.g. a "service animals" line under Accessibility) to test
   recall and expansion later.
2. `examples/gold.jsonl` — at least 3 records: `{"question": "...", "answer_span": [start, end]}`
   with the char offsets of the span that actually answers each question (pet policy, deposit amount,
   notice period). These are your ground truth for Phase 4 and for eyeballing now.
3. `selectors/base.py`:
   ```python
   from dataclasses import dataclass
   from typing import Protocol

   @dataclass(frozen=True)
   class Chunk:
       text: str
       start: int   # char offset into the original document
       end: int

   class Selector(Protocol):
       name: str
       def score(self, query: str, chunks: list[Chunk]) -> list[float]: ...
   ```
4. `chunk.py` — split a document into `Chunk`s at sentence/clause boundaries. Use `regex`; split on
   `.?!` followed by whitespace+capital and on blank lines/headings, but **do not** split inside
   `$1,200.00`, numbered list items (`1.`), abbreviations, or quoted strings. Every chunk must carry
   exact `(start, end)` offsets such that `document[start:end] == chunk.text`. Add a unit test asserting
   that round-trip for the sample.
5. `bm25.py` — tokenize query and each chunk (lowercase, split on non-alphanumerics), score chunks
   with `rank_bm25.BM25Okapi`. Return raw scores; normalization happens in selection.
6. `assemble.py`:
   - `select(chunks, scores, *, threshold=None, top_k=None, budget_tokens=None, expand_hops=0)` →
     indices to keep. Support threshold OR top-k OR greedy budget-fill by descending score. For now
     `expand_hops` may be a no-op stub (real in Phase 5).
   - `reassemble(document, kept_chunks)` → string: kept spans in original order, verbatim, with a
     single `\n[...]\n` between non-adjacent kept spans.
   - A rough token estimate (`len(text)//4`) is fine for the ratio report; note it's approximate.
7. `compare.py` + `run.py` — CLI:
   ```
   python run.py --doc examples/lease_sample.txt --query "What is the pet policy?" --method bm25 --top-k 5
   ```
   Print: the kept spans (with their scores), the reassembled `D'`, and `tokens_in → tokens_out (ratio)`.

**Verification:**
- `pytest` passes (chunk offset round-trip).
- The BM25 run on `"What is the pet policy?"` keeps the Pets section among its top chunks, and the
  reassembled output is a verbatim subsequence of the lease (assert this in a test).

---

## Phase 2 — Cross-encoder selector (the strong baseline)

**Goal:** a trained relevance ranker to measure attention against.

**Steps**
1. `cross_encoder.py` — wrap `sentence_transformers.CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")`.
   `score(query, chunks)` predicts a relevance logit for each `(query, chunk.text)` pair. Load the
   model once (module-level or lazy singleton), not per call.
2. Register it so `--method cross` works, and add `--method all` to run every available selector and
   print their kept spans side by side.

**Verification:** `python run.py --doc examples/lease_sample.txt --query "What is the pet policy?" --method all`
shows BM25 and cross-encoder selections side by side. The cross-encoder should rank the Pets section
at or near the top — including the off-section "service animals" line that BM25 may miss on pure
lexical overlap. (This is *why* we have a strong baseline.)

---

## Phase 3 — Attention selector (the experiment)

**Goal:** read attention out of a small LLM and turn it into per-chunk relevance. This is the point of
the project; implement it carefully and instrument it so you can *see* the failure modes from
[`ATTENTION.md`](ATTENTION.md).

**Steps** (follow [`ATTENTION.md`](ATTENTION.md) §3 closely)
1. Load `Qwen/Qwen2.5-0.5B-Instruct` with **`attn_implementation="eager"`** (mandatory — §6 of
   ATTENTION.md), `torch_dtype=torch.float32` on CPU (or `bfloat16` on GPU), `.eval()`. Load once.
2. Build the prompt **document-first, question-last**:
   `"<document>\n{doc}\n</document>\n<question>\n{question}\n</question>"`. Tokenize with
   `return_offsets_mapping=True` so each token maps to a char span of the *prompt* (subtract the
   document's start offset to get document-relative offsets).
3. One `model(input_ids, output_attentions=True, use_cache=False)`. Assert `out.attentions is not None`
   immediately (catches the eager mistake loudly).
4. Identify question-token indices and document-token indices by offset ranges.
5. Reduce to per-document-token scores, **with each step behind a flag so you can toggle it**:
   - mean over question rows; mean over heads;
   - sum over a configurable later-layer band (default last third, excluding the final layer);
   - **sink suppression** (`--suppress-sinks`, default on): zero the first `k` doc tokens and
     pure-punctuation/newline tokens;
   - robust normalize (10th/90th percentile clamp to [0,1]).
6. Aggregate token scores → chunk scores: each chunk gets the mean of its top-half token scores.
   Return chunk scores through the same `Selector` interface.
7. **Long-document handling:** if the prompt exceeds ~3–4k tokens, split the document into overlapping
   windows (≈2k tokens, 256 stride), run per window with the question appended to each, and take the
   per-token **max** across overlapping windows. (Eager attention is `O(seq²)` memory — ATTENTION §5.6.)
8. Add `--method attention`; ensure `--method all` now compares all three.

**Verification:**
- `out.attentions` is non-`None` and has shape `(L, 1, n_heads, seq, seq)` per layer (log it once).
- On a short doc whose answer is one sentence, the top-scored chunk contains that sentence in a clear
  majority of a hand-built ~10-example set. If it instead surfaces headings/newlines, your sink
  suppression or layer band is wrong — fix that before Phase 4 (ATTENTION §5.1, §5.2).
- Compare-all output lets you *see* where attention agrees and disagrees with the cross-encoder.

---

## Phase 4 — Perturbation eval (does attention actually beat the baselines?)

**Goal:** turn "it seems to work" into a number. This is the honest test (DESIGN §5).

**Steps**
1. `eval/perturb.py`. For each selector and each `k ∈ {20, 40, 60}%`, over the `examples/gold.jsonl`
   set (grow it to ~15–30 examples for signal):
   - score chunks; build `D'` by dropping the **lowest-scoring** k%; build a **random-drop** baseline
     at the same k%.
   - **Gold-span check** (no API needed): is the gold `answer_span` still present in `D'`? Record hit rate.
   - **(Optional) answer-quality check** (needs an API key): ask a strong model the question from each
     `D'`, judge against a reference answer; record accuracy. Keep this optional so the harness runs
     offline on the gold-span metric alone.
2. Emit a table:
   ```
   selector       k%   gold_kept   (answer_acc)   random_gold_kept
   bm25           40%  0.86        ...            0.41
   cross_encoder  40%  0.93        ...            0.41
   attention      40%  0.78        ...            0.41
   ```

**Verification:** the table runs end-to-end on the gold-span metric with no API key. Each real
selector beats the random baseline (if not, that selector is doing nothing — investigate). The
**comparison between selectors is the headline result of the project**: it tells you whether
attention earns its complexity, or whether the cross-encoder wins — either way, a real finding.

---

## Phase 5 — Learning extensions (open-ended)

Pick from [`ATTENTION.md`](ATTENTION.md) §7, each plugged into the same seam and scored by Phase 4:

1. Sink suppression on/off — measure the distortion.
2. Layer sweep — early vs. mid vs. late; watch semantics emerge with depth.
3. Per-head scoring — find the heads that actually track the answer (mini interpretability project).
4. Attention × value-norm vs. raw attention.
5. Attention rollout across layers.
6. Gradient × attention attribution.
7. Expansion hops: implement `expand_hops` two ways and compare —
   (a) naive doc→doc co-attention, (b) sentence-graph (adjacency + shared entities). DESIGN §6.

Each is a self-contained experiment: hypothesis → variant behind a flag → perturbation eval →
written-up finding. That loop *is* the learning.

---

## Deferred (archived, not in scope)

From the old design, revisit only if this becomes a product (DESIGN §8): Anthropic-compatible
proxy + Docker, AST/tree-sitter code path, ModernBERT fine-tuning + issue→PR label mining,
prompt-cache accounting, budget mode / streaming / stats headers. See [`archive/`](archive/).
