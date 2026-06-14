# Design

This document explains *what we're building and why*, at the level of decisions and trade-offs.
For transformer mechanics and the attention experiment itself, see [`ATTENTION.md`](ATTENTION.md).
For the step-by-step build, see [`PLAN.md`](PLAN.md).

---

## 1. Goal

Given a **document** `D` and a **question** `Q`, produce a compressed context `D'` such that:

- `D'` is a subsequence of `D` — every character in `D'` appears verbatim in `D`, in original order.
- A strong model answering `Q` from `D'` gives ~the same answer as answering `Q` from full `D`.
- `D'` is much smaller than `D` (that's the point — fewer tokens to the strong model).

This is **query-focused extractive compression**. The verbatim constraint is load-bearing; §2 explains why.

Secondary goal, and honestly the real one here: **understand transformers** by building the
selector that does this — especially the attention-based one.

## 2. Foundational principle: extract, never abstract

Two ways a helper model could shrink the lease before it reaches Claude:

- **Abstractive** — the helper *reads and rewrites*: "Pets: cats allowed, $300 deposit." This is
  summarization. It can be wrong. The helper can drop a condition, merge two clauses, or invent a
  number. And model output is non-deterministic, so you can't even reliably reproduce the error.
  This is the corruption risk that makes "route context through a weak model" feel dangerous.

- **Extractive** — the helper *only selects* spans of the original and passes them through
  untouched: "keep the sentences at offsets 4,210–4,890." The output is a literal substring of the
  lease. **There is no channel for hallucination.** The only failure is selecting the wrong spans:
  too little (the answer isn't in `D'` → recall miss) or too much (wasted tokens → precision miss).
  Both are measurable; neither fabricates.

**We only ever do extractive compression.** This is why "send it through Qwen first" is safe here in
a way it isn't for summarization: Qwen never writes the text Claude reads — it only points.

Consequence for the whole architecture: every component below is a **scorer that ranks spans of the
original**. None of them generate text. The differences between methods are *only* in how they rank.

## 3. Pipeline

```
document D ──► chunk ──► score(Q, chunks) ──► select ──► reassemble ──► D'  ──► (you paste into Claude)
                │            │                   │            │
                │            │                   │            └── kept spans, original order,
                │            │                   │                [...] markers between gaps
                │            │                   └── threshold or top-k; optional neighbor expansion
                │            └── the pluggable SELECTOR seam (BM25 | cross-encoder | attention)
                └── split prose into sentence/clause spans, each with (start,end) char offsets
```

Five small, independently testable pieces:

1. **Chunker** (`chunk.py`). Split `D` into sentence/clause spans, each carrying its exact
   `(start, end)` byte offsets into `D`. Offsets are what let us reassemble verbatim. Prose-aware:
   don't split inside quotes, numbered list items, or `$1,200.00`.

2. **Selector seam** (`selectors/base.py`). The one contract every method implements:

   ```python
   def score(query: str, chunks: list[Chunk]) -> list[float]:  # one relevance score per chunk
   ```

   Swapping methods touches nothing else. This seam is the whole point of the comparison.

3. **Selection** (`assemble.py`). Keep chunks above a threshold, or the top-k, or fill a token
   budget greedily by descending score. Optionally **expand**: pull in neighbors of kept chunks
   (adjacent sentences, or sentences sharing entities) — the robust version of the user's
   "fetch the next level of related tokens" idea, done at sentence granularity (see §6).

4. **Reassembly** (`assemble.py`). Emit kept chunks in original order, verbatim. Collapse dropped
   gaps into a single `[...]` marker so the strong model knows text was removed.

5. **Report** (`compare.py`). Show which spans each selector kept, their scores, and the token
   savings. In compare mode, run all selectors on the same `(D, Q)` side by side.

## 4. The selectors (three, deliberately)

We build three so the attention method has something honest to be measured against.

| Selector | What it is | Cost | Role |
|---|---|---|---|
| **BM25** (`bm25.py`) | Classic lexical overlap (query words vs chunk words, TF-IDF-ish). | ~free, CPU | The "stupid baseline." If attention can't beat this, that's a finding. |
| **Cross-encoder** (`cross_encoder.py`) | A small model trained for `(query, passage) → relevance` (e.g. `ms-marco-MiniLM`). | small, CPU-ok | The *strong* baseline. This is what production retrieval actually uses. |
| **Attention** (`attention.py`) | Run a small LLM on `Q+D`, read attention tensors, derive per-chunk relevance. | heaviest (eager attention) | **The experiment.** Detailed in [`ATTENTION.md`](ATTENTION.md). |

The point is not to pick a winner in advance. It's to *measure*. BM25 and the cross-encoder exist
so that "attention works!" has to mean "attention beats a cross-encoder," not "attention beats
nothing."

## 5. Evaluation: how we know if any of this works

Selection quality is the only thing that matters, so we measure it two ways.

- **Gold-span check (tiny, hand-built).** A handful of `(document, question, known-answer-location)`
  examples — e.g. the sample lease with the pet clause's offsets recorded. For each selector:
  did the kept set contain the gold span? At what compression ratio? This is fast and concrete and
  you can eyeball it.

- **Perturbation test (the real one).** Borrowed from the prior design, and the right tool for an
  *unsupervised* method like attention. For each `(D, Q, reference answer)`:
  1. Score chunks with the selector under test.
  2. Build `D'` by deleting the **lowest-scoring** k% of chunks.
  3. Build a baseline by deleting a **random** k% of chunks.
  4. Ask Claude `Q` from each; judge both answers against the reference.

  A selector is doing real work *iff*, at the same k%, its answer quality is clearly above the
  random baseline. If attention ties random, attention is doing nothing — and you'll have learned
  exactly that, cheaply. (This is the experimental discipline that "Attention is not Explanation"
  demands — see [`ATTENTION.md`](ATTENTION.md) §cons.)

The headline result of the whole project is one table: *for each selector, answer-quality vs.
compression ratio.* That table tells you whether the attention idea earns its complexity.

## 6. The "iterative expansion" idea, placed correctly

The original intuition: pick `n` tokens, then pick the tokens those `n` attend to, and so on —
growing the selection in hops. Two homes for it:

- **Naive (token co-attention).** Expand using doc→doc attention. Tempting but fragile: causal
  masking means a token only attends *backward*, so expansion flows one direction only, and the
  same sink/head problems from [`ATTENTION.md`](ATTENTION.md) apply. Worth *trying* as a learning
  exercise (Phase 5), not as the default.

- **Robust (sentence graph).** Expand at the **sentence** level using cheap, interpretable links:
  adjacency (the sentence before/after a kept one), shared named entities, or pronoun antecedents.
  Seed with the query-relevant sentences, then pull in linked sentences for a hop or two. This
  captures "the pet section *plus* the stray line about service animals three pages later" without
  depending on raw attention being trustworthy.

The expansion depth is a **knob** (`--expand-hops`). Default 0; turn it up to study the effect.

## 7. Model choice for the attention experiment

- Default: **`Qwen2.5-0.5B-Instruct`** — small enough to run attention extraction on CPU at
  experiment speed, open weights, no gating. Step up to `Qwen2.5-1.5B-Instruct` if you have a GPU
  and want cleaner attention.
- **Must load with `attn_implementation="eager"`.** Flash-Attention and SDPA never materialize the
  attention matrix, so `output_attentions=True` silently returns `None`. Eager is slower and
  memory-hungry but it is the *only* path that exposes the weights. ([`ATTENTION.md`](ATTENTION.md)
  explains why.)

## 8. What we cut and why

The earlier design ([`archive/design-v2.md`](archive/design-v2.md),
[`archive/README-phased-v1.md`](archive/README-phased-v1.md)) was a product spec. For a learning
experiment it's mostly noise. Explicitly **out of scope** here, with the reason:

| Cut | Why it's out (for now) |
|---|---|
| Anthropic-compatible **proxy / Docker** | Deployment plumbing. Teaches ops, not transformers. A local script is enough to see the idea work. |
| **AST / tree-sitter code path** | Different problem (structural, not attention-based). Belongs to the "code later" phase. Your lease is prose. |
| **ModernBERT fine-tuning + issue→PR label mining** | Big data/training effort. Only worth it *after* the unsupervised methods show a ceiling you want to push past. |
| **Prompt-cache accounting / two-zone layout** | A cost-optimization concern for a multi-turn product. Irrelevant to one-document Q&A. |
| **Budget mode, streaming, stats headers** | Interface polish for a proxy we're not building. |

None of this is deleted — it's archived, and it's the natural backlog *if* the core idea proves
out and you decide to productionize. The learning version stays small on purpose.

## 9. Non-goals

- Not abstractive summarization (see §2).
- Not multi-document retrieval / vector DBs (one document at a time).
- Not a benchmark-chasing exercise. The goal is *understanding*, with just enough measurement to
  keep us honest.
