> **⚠️ ARCHIVED / SUPERSEDED.** This is the earlier product-oriented design (proxy, Docker, AST code
> path, ModernBERT fine-tuning, prompt-cache accounting). The current learning-focused project
> deliberately cut most of it — see [`../DESIGN.md`](../DESIGN.md) §"What we cut and why". Kept for
> reference and as the backlog *if* this is ever productionized.

# Context Compressor — Design & Build Plan (v2)

A transparent middleware layer between an application and the Anthropic API. It selects the high-value parts of the request context, prunes the rest, and forwards a smaller request to Claude. The amount of pruning is controlled by a single dial that targets **answer-quality retention**, not a fixed token count.

**Primary target use case: software development contexts** — repos, files, diffs, error traces, issues, and multi-turn coding sessions.

Status: design v2 agreed; implementation pending. Open decisions flagged inline as **[DECIDE]**. Items resolved since v1 are marked **[RESOLVED]**.

---

## 0. Changes from v1

1. **Two-path architecture.** Code is compressed *structurally* (AST-level: whole functions/classes/files kept or dropped, bodies elided) instead of token-by-token. The learned token scorer handles prose (issues, docs, chat history). v1's always-keep-all-code rule made the compressor a passthrough on code-heavy contexts — the exact contexts we care about.
2. **Prompt-caching compatibility is now a first-class design constraint.** Question-conditioned compression that changes the prefix every call breaks Anthropic prompt caching (~90% discount on cached input) and can make the system *more* expensive than no compression. The pipeline now compresses the stable prefix deterministically and applies question-aware pruning only to the volatile tail. The success metric is **cache-adjusted cost**, not raw token ratio.
3. **Hierarchical selection** added to handle contexts far beyond the scorer's 8k window (file-level pre-filter → span-level scoring within selected files).
4. **Training plan fully specified** (Section 10): label generation via LLM distillation + a GitHub issue→PR mining pipeline that yields free, in-distribution supervision for code; training setup; evaluation and calibration protocols.
5. **Prior art adopted:** LLMLingua-2 (bidirectional encoder token classifier, labels distilled from a strong LLM) is essentially this design for prose. We borrow its label recipe and avoid attention-based labels, which are a weak importance signal.
6. Interface: compression stats moved from response body to a response header; streaming passthrough promoted from "deferred" to required.

---

## 1. Goal and shape

One dial, `compression ∈ [0, 1]`:

- `0` → passthrough. No scoring, no modification.
- `→1` → progressively more aggressive pruning, bounded by the tolerated quality-loss budget.

The dial is a **quality target**, not a token-reduction percentage. The same setting yields different reductions on different inputs (70% on filler-heavy prose, perhaps 15% on dense code). That is intended, content-adaptive behavior.

**Reframe for the dev use case:** the win is not only "same answer, fewer tokens." Freed budget can be spent pulling *more relevant material* into the window — more files, more callers, more docs. Compression is context **reallocation**, not just cost saving.

### Deployment form

A **Docker container** exposing an Anthropic-compatible endpoint. Apps point `base_url` at the container; the container compresses and forwards to `api.anthropic.com`. Trained scorer weights are baked into the image. GPU via `--gpus all` (CPU fallback for structural-only mode).

```
your app → [compressor container :8000] → api.anthropic.com
              ├── Stage A: file-level relevance pre-filter (cheap, repo-scale)
              ├── Stage B1 (code): tree-sitter skeletonizer + symbol-graph selection
              ├── Stage B2 (prose): learned token scorer (ModernBERT, GPU)
              ├── always-keep mask (inside kept blocks: identifiers, numbers, URLs, strings)
              ├── dial → threshold via calibration table
              ├── cache-aware assembly (stable prefix / volatile tail)
              └── forward; return response + X-Compression-Stats header
```

---

## 2. The dial: quality target, implemented as a calibrated threshold

A literal quality target would require judging the compressed answer against the full-context answer at call time. We avoid that with **offline calibration**:

1. On a held-out set, sweep the score threshold and measure answer-quality drop vs. uncompressed, broken down by content type (prose vs. code vs. mixed) and task type.
2. This produces a **calibration table**: `(content_type, dial) → threshold` that historically keeps quality drop under the dial's implied budget. Example mapping: dial 0.2 → ≤1% drop, 0.5 → ≤3%, 0.8 → ≤7%.
3. At runtime the dial is a table lookup. No extra model call.

Runtime mechanics:
- Score context spans → keep-probability.
- Look up threshold for `(detected content type, dial)`.
- Keep spans with probability ≥ threshold, plus all always-keep spans (hard floor).
- For code, the threshold operates on **AST-node scores** (functions/classes), not raw tokens.

**[RESOLVED]** A raw token-budget override **is** exposed (`X-Compression-Mode: quality | budget`). Budget mode exists for callers who need predictable cost; quality mode is the default and the documented recommendation. In budget mode the system fills the budget greedily by descending span score, never splitting always-keep spans.

---

## 3. Architecture: two compression paths

### 3.1 Why token-level pruning fails on code

Dropping individual tokens inside code corrupts syntax and silently poisons answers (v1 recognized this via the always-keep rule). But if code is always-keep and contexts are mostly code, nothing compresses. The resolution is granularity: **the unit of code compression is the AST node, not the token.** A function is either present (verbatim, untouched inside), skeletonized (signature + docstring kept, body elided to `...`), or dropped. This is how effective code-context systems behave in practice (repo maps, dependency-aware file selection).

### 3.2 Code path: structural compression (deterministic, no ML required)

Components:

1. **Parsing.** tree-sitter grammars (start: Python, TypeScript/JavaScript; then Go, Java, Rust). Every file → AST → list of top-level nodes (imports, classes, functions, module-level statements) with byte spans.
2. **Symbol graph.** Per repo/context snapshot: nodes = functions/classes/types; edges = calls, references, imports, inheritance. Built once per context hash and cached.
3. **Seed extraction from the question.** Identifiers mentioned in the question, file paths, line numbers, and **stack-trace frames** (parse tracebacks; every frame's function is a seed). Diff hunks in context also seed their enclosing functions.
4. **Relevance propagation.** Seeds get relevance 1.0; one-hop neighbors (callers, callees, referenced type definitions) 0.7; two-hop 0.4 (included only at low dial settings); rest 0. The dial maps to a propagation depth + node-score threshold via the calibration table.
5. **Per-node action by score:** keep verbatim → skeletonize (signature + docstring + type hints, body → `# ... elided`) → drop (file omitted, listed in a one-line manifest so the model knows it exists).
6. **Always-keep within kept nodes:** nothing inside a kept node is ever modified. Error traces and diffs are near-always-keep (relevance 1.0 by default; only droppable at dial > 0.9 with explicit config).

Properties: deterministic (same input → same output, which Section 7 relies on), language-aware, zero training required, runs on CPU. This path ships in week 1 and is likely the production path for code permanently.

### 3.3 Prose path: learned token scorer

For issues, docs, READMEs, conversation history, and the prose portions of mixed contexts.

- **Backbone:** ModernBERT-base (~150M params, 8k context, bidirectional). Fallback: DeBERTa-v3-base. Bidirectional is non-negotiable — a token's importance depends on what follows it, so a decoder-only backbone cannot score correctly.
- **Head:** Linear(768→256) + GELU + Dropout(0.1) → Linear(256→1) → sigmoid → per-token keep probability.
- **Auxiliary head:** 3-way content-type classifier (prose / code / mixed) on the [CLS] token — feeds the calibration lookup for free.
- **Input:** `[CLS] question [SEP] context-window [SEP]`. Only context tokens are scored and prunable; question and special tokens are never dropped.
- **Inference granularity:** score per token, **aggregate to sentence/clause spans** (mean of top-half token scores within span), threshold spans. This avoids token-soup output.

### 3.4 Hierarchical selection (contexts ≫ 8k)

Real dev contexts run 50k–200k+ tokens; the scorer sees 8k. Three stages:

- **Stage A — file-level pre-filter (whole-repo scale, cheap):** score files by (a) BM25 over identifiers/path against the question, (b) embedding similarity (small local embedding model), (c) symbol-graph distance from question seeds. Select top files within a working budget (e.g., 3× the final target).
- **Stage B — within-file compression:** code files → structural path (3.2); prose files and chat history → scorer windows (3.3) with the question prepended to every window.
- **Stage C — cache-aware assembly:** Section 7.

### 3.5 Pluggable scorer seam (unchanged from v1)

```
score_spans(question, context) -> list[(span, keep_probability)]
```

Implementations: `model` (trained ModernBERT), `structural` (code path — also usable standalone), `heuristic` (BM25/keyword overlap), `attention` (deprecated to experimental; attention is a poor importance proxy). Selected via config: `scorer = "auto" | "model" | "structural" | "heuristic"`. `auto` routes by detected content type. The container ships and runs before the model is trained; trained weights drop in without touching the call path.

---

## 4. The always-keep rule (revised)

v1: "never prune tokens inside code blocks, URLs, numbers, quoted strings."

v2: **never modify the interior of any kept span.** Selection happens at span/node granularity; within a selected span, every token survives verbatim. Hard always-keep spans (relevance forced to 1.0 at label time and inference time):

- Error traces / stack traces (parse and detect; every frame matters).
- Diff hunks and the question itself.
- URLs, numeric literals, and quoted strings inside prose.
- Any span the caller marks via `<keep>...</keep>` annotation **[new]** — cheap escape hatch for callers who know what matters.

This remains the highest-leverage correctness safeguard in the system.

---

## 5. Prune and reassemble

1. Split request into stable prefix and volatile tail (Section 7), and into question vs. context (Section 8).
2. Stage A file pre-filter (if context is multi-file / repo-shaped).
3. Stage B per-file compression (structural or scorer by type).
4. Apply always-keep mask; apply calibrated threshold for the dial.
5. Reassemble kept spans **in original order**. Code files render as: kept nodes verbatim, skeletonized nodes with `...` bodies, dropped-file manifest at top. Prose renders as kept sentences with `[...]` ellipsis markers between non-adjacent spans.
6. Question is forwarded **uncompressed**.
7. Hard floor: contexts under a configurable minimum (default 2k tokens) pass through untouched.

---

## 6. Interface contract

Anthropic-compatible endpoint. Dial set per-request so it can be tuned without restart.

```
POST /v1/messages
X-Compression: 0.6
X-Compression-Mode: quality          # or "budget"; budget uses X-Compression-Budget: <max_tokens>
{ model, messages, ... }             # standard Anthropic body, unmodified
```

Response: the **byte-identical** Anthropic response body. Stats move to a header so strict SDK parsers never break: **[RESOLVED]**

```
X-Compression-Stats: {"tokens_in":182000,"tokens_out":61000,"ratio":0.335,
  "content_type":"mixed","threshold_used":0.41,"cache_hit_prefix":true,
  "est_cost_saved_usd":0.31,"est_cost_saved_vs_cached_usd":0.09}
```

**Streaming is required, not deferred.** SSE responses pass through unmodified; compression happens before forwarding, so streaming costs nothing extra. Dev tools (IDEs, agents) are stream-first.

---

## 7. Prompt-caching compatibility (new, critical)

Anthropic prompt caching discounts cached input ~90%. Naive question-aware compression re-scores everything per request, so the prefix changes every call → permanent cache misses → **compressed-but-uncached can cost more than uncompressed-but-cached.** Design rules:

1. **Deterministic per-unit compression.** Each file compresses as a pure function of `(file_content_hash, dial, language)`. Same file, same dial → byte-identical output, across requests and turns. The structural path is naturally deterministic; the learned path achieves it for the stable prefix by scoring *question-agnostically* there (question slot filled with a fixed task descriptor, e.g. "software development assistance on this repository").
2. **Two-zone layout.** `[system prompt][compressed stable corpus — cache breakpoint][volatile tail: recent turns, latest diffs/traces, question]`. Question-aware scoring applies **only to the volatile tail**. The stable zone changes only when files actually change.
3. **Turn-over-turn stability.** In multi-turn sessions, previously compressed stable units are reused from a local LRU cache keyed by content hash — never re-scored, never re-rendered differently.
4. **Metric.** Report and optimize `effective_cost = uncached_in·p_in + cached_in·p_cache + out·p_out`, compared against the uncompressed-but-fully-cached baseline. A configuration that improves token ratio but worsens effective cost fails evaluation.

**Trade-off acknowledged:** question-agnostic prefix compression is less precise than question-aware. Mitigation: the prefix uses conservative dial settings (skeletonize rather than drop), and Stage A file selection for the *current* question can promote files from skeleton to verbatim inside the volatile tail.

---

## 8. Question/context split **[RESOLVED — documented strategy]**

- **RAG / doc+query / agentic coding (intended target):** last user message = question; attached material, tool results, and prior file context = context. Stack traces and diffs in the last message count as context-with-relevance-1.0, not question.
- **Free-form multi-turn chat:** last user message = question; turns older than N (default 4) become compressible history; recent turns pass through. History compression uses the prose path at a conservative cap (dial effectively ≤0.5) because importance is less well-defined.
- **Caller override:** optional `X-Compression-Question-Strategy: last_turn | annotated | none`, plus inline `<question>` annotation for callers with unusual shapes.

---

## 9. Build order (revised)

1. **Week 1–2 — Container + structural path.** FastAPI Anthropic-compatible proxy, dial plumbing, streaming passthrough, tree-sitter skeletonizer, symbol graph, Stage A file pre-filter, cache-aware assembly, heuristic prose scorer. **Delivers real compression for the dev use case with zero training.** End-to-end verifiable immediately.
2. **Week 2–4 — Data generation** (Section 10.1): issue→PR pipeline + distillation + synthetic. ~15–20k labeled examples → ~50–100k training windows.
3. **Week 4–5 — Training** (Section 10.2): ModernBERT token classifier. Single-GPU, hours per run.
4. **Week 5–6 — Evaluation & calibration** (Section 10.3): quality-vs-compression curves → calibration table baked into the image.
5. **Week 6 — Swap trained weights in** behind the scorer seam. No call-path changes.

---

## 10. Training plan (full specification)

### 10.1 Phase 1 — Label generation

The model learns `(question, context) → per-token keep probability`. Three label sources, one validation tier.

#### 10.1.1 Primary source A: GitHub issue→PR mining (code-focused, free supervision)

The key insight: **a merged PR that fixes an issue identifies exactly which code mattered for that issue.** This is in-distribution supervision for the software-dev use case at near-zero labeling cost.

**Step 1 — Repo selection.**
- Permissive licenses (MIT, Apache-2.0, BSD). Languages: Python + TypeScript first.
- ≥500 stars, active in last 12 months, CI present, issues enabled.
- Target ~300–500 repos for diversity; cap examples per repo (≤50) to prevent dominance.

**Step 2 — Mining (issue, PR) pairs.** Via GitHub API / GH Archive:
- Merged PRs whose body or commit messages contain closing keywords (`fixes #N`, `closes #N`, `resolves #N`) → linked issue.
- Filters: PR touches ≤5 files and ≤200 changed lines (focused fixes only); not docs-only; not pure formatting/rename (reject if >80% of diff lines are whitespace/import-order); issue body ≥200 chars after template stripping; CI green on merge.

**Step 3 — Snapshot and relevance set.**
- Checkout the repo at the **PR's parent commit** — the pre-fix state. The model must learn to find relevance in *unfixed* code; labeling the post-fix state leaks the answer.
- Parse the diff → changed files → map changed line ranges to enclosing AST nodes via tree-sitter → set of changed functions/classes.
- Expand one hop in the symbol graph: callers and callees of changed nodes, type/class definitions they reference, their import statements.
- Add anything explicitly named in the issue text: file paths, function names, and **all stack-trace frames** if the issue contains a traceback.

**Step 4 — Example construction.**
- `question` = issue title + cleaned body (strip issue templates, checklists, images; keep code blocks and tracebacks).
- `context` = concatenation of candidate files: all relevance-set files **plus distractors** from the same repo — hard negatives (same directory, similar names, shared imports) and easy negatives (random files), at roughly 1:2 relevant:distractor file ratio.
- **Soft labels:** changed nodes = 1.0; one-hop neighbors = 0.7; signature-only relevance (type defs referenced but not modified) = 0.5; everything else = 0.0. Always-keep spans (traces, etc.) forced to 1.0 at label time too, so training and inference distributions match.
- Window into ≤8k-token chunks with the question prepended to every window; record per-window positive rate.

**Step 5 — Volume, splits, QC.**
- Target 5–10k issue→PR pairs → 50–100k training windows.
- **Split by repo** (zero repo overlap between train/val/test) — tests generalization, prevents memorizing codebases.
- Auto-QC: relevance set non-empty; window positive rate within 2–40%; near-duplicate context dedup (MinHash). Manual audit of 100 random examples before any training run.

#### 10.1.2 Primary source B: LLM distillation (prose-focused, LLMLingua-2 recipe)

For issues-as-context, docs, READMEs, chat history — where there is no diff to supervise from.

- Inputs: (context, question) pairs from RAG-style QA sets, long technical docs + generated questions, and anonymized coding-chat transcripts.
- Prompt Claude: *"Copy verbatim the minimal set of sentences/spans from the context needed to answer the question. Output a JSON list of exact substrings. Do not paraphrase."*
- **Alignment:** exact substring match first; fuzzy fallback (difflib ratio ≥0.9) for whitespace drift; discard examples with <90% of extracted text aligned.
- **Soft labels:** run 3 samples (temperature 0.3/0.7/1.0); a span's label = fraction of samples that kept it. This captures genuine ambiguity instead of forcing hard 0/1.
- Target ~10k examples.

#### 10.1.3 Source C: synthetic-by-construction

Pick a function in a repo; have Claude generate 2–3 questions answerable only from it. Relevant set = that function + callees + referenced types, **known by construction** — no labeling step at all. Cheap volume filler and a clean sanity-check distribution. ~5k examples.

#### 10.1.4 Validation tier: perturbation testing

On ~500 held-out examples: delete a labeled-relevant span → re-ask the question → measure answer degradation (log-prob drop of the reference answer, or judge score). Confirms distilled/mined labels actually track answer-relevance. If a label source shows weak perturbation correlation, down-weight it in the training mix. Expensive, so validation-only — never a primary label source.

### 10.2 Phase 2 — Training setup

**Environment & hardware.** Single A100 / 4090, bf16, PyTorch + HF Transformers. ModernBERT-base (149M). This is an hours-scale job, not days.

**Data formatting.** `[CLS] question [SEP] window [SEP]`, max 8192 tokens. Loss computed on context tokens only (question/special tokens masked out). Mix per batch: ~50% issue→PR, 30% distilled prose, 20% synthetic.

**Loss.** Soft-label BCEWithLogits. `pos_weight = clip(neg_count/pos_count, 1, 5)` computed per batch. Label smoothing 0.05. Auxiliary content-type cross-entropy at weight 0.1.

**Optimization.** AdamW; lr 3e-5 backbone / 1e-4 head; 5% linear warmup then cosine decay; weight decay 0.01; effective batch 32 (gradient accumulation as needed); 3 epochs; gradient clipping 1.0.

**Curriculum.** Epoch 1: windows ≤2k tokens, prose-weighted. Epochs 2–3: full 8k windows, full mix. (Stabilizes early training; long-window attention patterns are the hard part.)

**Eval during training.** Per epoch: token-level AUC and span-level F1 on the held-out-repo split. Per checkpoint: a 400-task end-to-end mini-benchmark (200 prose QA + 200 code QA) at three fixed thresholds — this, not token F1, picks the shipped checkpoint.

**Export.** `model.safetensors` baked into the Docker image; optional ONNX export for CPU-only deployments of the prose path.

### 10.3 Phase 3 — Evaluation & calibration

**Prose quality:** LLM-judge equivalence — does the compressed-context answer match the uncompressed-context answer in substance? Score 0–1, judged blind to which is which, averaged over 500 held-out tasks.

**Code quality — functional metrics only.** Judge-similarity is misleading on code. Two harnesses:
- **Patch correctness:** held-out issue→PR pairs *with tests* (SWE-bench-lite style). Give Claude the compressed context + issue, request a patch, run the repo's tests. Metric: pass rate compressed vs. uncompressed.
- **Code QA exact-match:** questions with verifiable answers ("what exception does X raise when…", "what is the default value of…").

**Calibration sweep.** For each content type, sweep threshold 0.1→0.9 in 0.05 steps; at each point record quality retention, compression ratio, and **cache-adjusted effective cost** (Section 7.4). Build the `(content_type, dial) → threshold` table by picking, per dial, the most aggressive threshold whose measured quality drop stays under the dial's budget. Bake the table into the image. The quality-vs-compression curve doubles as the published benchmark.

**Ship gates.** (a) At dial 0.5 on code tasks: ≥3% quality drop fails. (b) Effective cost at dial 0.5 must beat the uncompressed-cached baseline on multi-turn sessions. (c) p95 added latency ≤150 ms for 50k-token contexts (Stage A on CPU, Stage B batched on GPU).

---

## 11. Risks & mitigations

- **Distilled label noise** → perturbation validation tier (10.1.4); down-weight weak sources.
- **Repo overfitting** → repo-level splits; per-repo example caps.
- **Long-range code dependencies broken by pruning** → one-hop expansion is the default floor; skeletonize rather than drop at low dials; dropped-file manifest lets the model request more (in agentic settings).
- **Scorer latency on huge contexts** → Stage A pre-filter keeps the GPU scorer off whole-repo input; window batching.
- **Cache regression** → effective-cost gate in CI eval; deterministic compression enforced by hashing outputs in tests.
- **Compression artifacts confusing the model** → explicit ellipsis markers (`# ... elided`, `[...]`) + a one-line system note that context was compacted; measured in the eval, not assumed.

---

## 12. Open decisions (updated)

- **[RESOLVED]** Budget-mode override → yes, via `X-Compression-Mode: budget` (Section 2).
- **[RESOLVED]** Question/context split → documented per-shape strategy + caller override (Section 8).
- **[RESOLVED]** Stats placement → response header (Section 6).
- **[DECIDE]** Skill `deployment/` section vs. standalone container repo. Leaning unchanged: the skill stays the how-to-build reference; the container is its own repo the skill points at.
- **[DECIDE]** Multi-turn history compression depth (summarize-old-turns abstractively vs. extractive-only). Extractive-only for v1; abstractive history summarization is a separate feature with hallucination risk.
- **[DECIDE]** Language priority after Python/TS (Go vs. Java vs. Rust) — pick by first design partner.

---

## 13. Repo layout

```
context-compressor/
  server/            # FastAPI Anthropic-compatible proxy, streaming, headers
  scorers/           # seam: model.py, structural.py, heuristic.py (attention.py experimental)
  codegraph/         # tree-sitter parsing, symbol graph, skeletonizer, trace/diff parsers
  selection/         # Stage A file pre-filter (BM25, embeddings, graph distance)
  assembly/          # cache-aware two-zone layout, reassembly, ellipsis rendering
  data/              # issue_pr.py, distill.py, synth.py, perturb_validate.py, qc.py
  train/             # train.py, config.yaml, curriculum.py
  calibrate/         # sweep.py, table_builder.py
  eval/              # llm_judge.py, patch_harness.py, code_qa.py, cost_model.py
  docker/            # Dockerfile (weights + calibration table baked in), compose
```
