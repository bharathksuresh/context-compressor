# Attention as a relevance signal — intuition, mechanics, and why it's hard

This is the heart of the project. The goal is to use a transformer's own attention to decide which
parts of a document matter for a question. Doing that well requires understanding what attention
*is*, what it *isn't*, and where the intuition breaks. This document is written to teach those
things, because that understanding is the actual deliverable.

> If you read one section for the "course-correction," read [§5 (Why it's hard)](#5-why-its-hard--the-cons).
> That's where the intuition meets reality.

---

## 1. A transformer, just enough to reason about attention

A decoder-only LLM (Qwen, Llama, GPT) processes a sequence of tokens like this:

1. **Tokenize.** Text → integer token IDs. `"pet policy"` might become `["pet", " policy"]` → `[4827, 5165]`.
   Tokens are sub-words, not words — this matters when you map scores back to characters.

2. **Embed.** Each token ID → a vector (e.g. 896 dims for Qwen-0.5B). Add positional information so
   the model knows order.

3. **Stack of `L` identical layers.** Qwen-0.5B has `L = 24`. Each layer does two things to every
   token's vector, in sequence:
   - **Multi-head self-attention** — the only place tokens *exchange information*. This is our subject.
   - **MLP (feed-forward)** — per-token processing, no mixing between tokens.
   Both are wrapped in residual connections (output = input + block(input)). Hold onto that — the
   **residual stream** is why attention weights alone don't tell the whole story (§5.3).

4. **Unembed.** The final layer's vectors → probabilities over the next token.

The thing to internalize: **attention is the transformer's only mechanism for one token to pull
information from another.** If the question is going to "know about" the pet clause, that knowledge
has to flow through attention at some layer. That's the seed of our whole idea.

## 2. What one attention head actually computes

Inside one head, every token produces three vectors from its current representation `x`:

- **Query** `q = x · W_Q` — "what am I looking for?"
- **Key** `k = x · W_K` — "what do I offer to others?"
- **Value** `v = x · W_V` — "what I'll hand over if attended to."

For token `i` attending to token `j`, the raw **attention score** is their query·key dot product,
scaled:

```
score(i, j) = (q_i · k_j) / sqrt(d_head)
```

Then a **softmax over all j** turns each token's row of scores into a probability distribution —
its **attention weights** `A[i, j]` (each row sums to 1). The token's output is the weighted sum of
everyone's value vectors:

```
out_i = Σ_j  A[i, j] · v_j
```

So `A[i, j]` = "how much of token `j`'s value did token `i` pull in." **That single number is what
we want to read.** `output_attentions=True` in HuggingFace returns exactly the `A` tensors.

**Shapes.** For one forward pass: `attentions` is a tuple of length `L` (one per layer). Each
element is `(batch, n_heads, seq, seq)`. For Qwen-0.5B that's `24` layers × `14` heads, each a
`seq × seq` matrix. So "the attention matrix" is really **`24 × 14 = 336` matrices** that often
disagree (§5.2).

**Causal mask.** In a decoder-only model, token `i` may only attend to tokens `j ≤ i` (you can't
see the future). So `A` is lower-triangular: `A[i, j] = 0` for `j > i`. This constrains our prompt
layout (§3) and breaks symmetric expansion (§5.4).

## 3. The idea, mechanically

**Hypothesis.** To represent or answer the question, the question's tokens must gather the relevant
facts. Those facts live in specific document tokens. So *the question tokens should attend more
strongly to the document tokens that carry the answer.* Read off that attention, and you've
localized the relevant spans — for free, from a model that was never trained to do retrieval.

Concretely:

1. **Layout (forced by the causal mask).** Put the document *first*, the question *last*:
   ```
   <document> ...45 pages... </document>
   <question> What is the pet policy? </question>
   ```
   Because attention only looks backward, the question tokens (late in the sequence) *can* attend
   to every document token (earlier). The reverse — document attending to question — is impossible
   here, which is fine: we only want question→document.

2. **Extract.** One forward pass with `output_attentions=True` (and `attn_implementation="eager"`,
   or you get `None` — see §6). Record token `(start, end)` char offsets via the tokenizer's
   `return_offsets_mapping` so you can map tokens back to document spans.

3. **Slice the sub-block.** From each layer's `(n_heads, seq, seq)` matrix, take rows = question
   token indices, columns = document token indices → `(n_heads, n_q, n_doc)`. This is the only part
   of the giant matrix we care about: *question attending to document.*

4. **Reduce to one score per document token.**
   - Average over question tokens (rows) — how much the question as a whole attends to doc token `j`.
   - Average over heads — the safe default (per-head selection is a §7 experiment).
   - Sum/average over a band of **later layers** (e.g. layers 14–22 of 24) — early layers do
     syntactic bookkeeping; semantics concentrate later. Skip the very last layer (output-biased).
   - **Suppress sinks** (§5.1): zero out the first few tokens and obvious delimiters before normalizing.
   - **Normalize robustly**: rescale by the 10th/90th percentile, not min/max (outliers otherwise dominate).

5. **Aggregate tokens → sentences.** Token-level keep/drop produces "token soup." Instead, give each
   sentence the mean of its top-half token scores, and threshold *sentences*. Within a kept
   sentence, every token survives verbatim (the §2-of-DESIGN extraction rule).

That's the attention selector. It's maybe 60 lines. The subtlety is entirely in step 4.

## 4. Why the intuition is *reasonable*

It isn't crazy — there's real signal here:

- **Induction and "retrieval" heads exist.** Mechanistic-interpretability work has found specific
  heads that copy/look-up earlier tokens. When a later token needs an earlier fact, some head often
  does carry that lookup. Our method is betting those heads light up over the answer span.
- **It's unsupervised and model-internal.** No training, no labels, no embedding index. For a
  learning project that's ideal: you're reading the model's actual computation, not a proxy.
- **It sometimes works in practice.** "Needle in a haystack" probes show attention often *does*
  concentrate on the relevant fact. The question is whether it does so *reliably enough* and
  *better than cheaper methods* — which is exactly what the eval in DESIGN §5 measures.

## 5. Why it's hard — the cons

This is the part to take seriously. Each con is also a transformer concept worth owning.

### 5.1 Attention sinks and massive activations
The very first token (often BOS) and low-content delimiters — newlines, periods, `"Section"`,
list bullets — reliably absorb a large fraction of attention mass *regardless of meaning*
(StreamingLLM, Xiao et al. 2023; "massive activations", Sun et al. 2024). The model uses them as a
no-op "park your attention here" slot. **Raw top-attention picks will be dominated by junk tokens.**
You must suppress sinks before reading anything — and the suppression list is heuristic and brittle.
*Learning payoff:* you'll see firsthand that softmax forces every row to sum to 1, so attention has
to go *somewhere* even when a token wants to attend to nothing.

### 5.2 Hundreds of heads that disagree
`24 layers × 14 heads = 336` attention maps. They specialize: positional heads (attend to fixed
offsets), previous-token heads, induction heads, a minority of genuinely semantic heads. Averaging
them dilutes the few useful ones with the many irrelevant ones; *selecting* the right heads is its
own learning problem (§7). "Use the attention matrix" hides the fact that the method's quality lives
almost entirely in *which heads and layers you trust.* *Learning payoff:* head specialization is the
core insight of mechanistic interpretability — you'll meet it concretely.

### 5.3 Attention weight ≠ information actually used
`A[i, j]` is just the softmax coefficient. The information that *moves* is `A[i, j] · v_j`, then
reshaped by the head's output projection, then *added to the residual stream* alongside everything
else. So:
- A token can have **high attention but a low-norm value** → contributes little.
- A token can have **low attention but matter** because its content rode the residual stream forward
  from an earlier layer.
Faithful alternatives weight attention by value-norm (`A · ‖v‖`), compose it across layers
(**attention rollout**, Abnar & Zuidema 2020), or use **gradient attribution** (how much does the
output change if this token changes). All are §7 experiments. *Learning payoff:* this is the precise
reason "attention is not explanation" (Jain & Wallace 2019) — the weights are necessary but not
sufficient to explain what the model used.

### 5.4 Causal masking breaks symmetric expansion
The "grow the selection by hops" idea wants doc tokens to attend to other doc tokens. But with the
causal mask, token `j` only attends *backward* (to `< j`). So expansion flows in one direction only:
a late sentence can pull in earlier ones, never later ones. A bidirectional encoder (BERT-family)
would fix this but isn't generative and gives different attention semantics. *Learning payoff:* you'll
feel exactly what the causal mask costs you. (DESIGN §6 routes expansion through a sentence graph to
sidestep this.)

### 5.5 It's unsupervised — so it must *beat the baselines*
A cross-encoder is *trained* on millions of `(query, passage, relevant?)` triples to do exactly this
ranking. BM25 is a 30-year-old lexical method that's shockingly strong. Attention extraction is
trained on *none of this* — it's a clever read of a model doing a different job (next-token
prediction). The honest bar isn't "does attention find the pet clause sometimes" — it's "does
attention beat a cross-encoder and BM25 on the perturbation eval." Often it doesn't. **If it loses,
that is a real, valuable result, not a bug** — you'll have learned where model-internal signals fall
short of purpose-built ones.

### 5.6 Cost and memory
Eager attention is `O(seq²)` memory *per layer* because it materializes the full matrix (that's why
Flash-Attention exists — to *avoid* doing so). On long documents this OOMs fast and is slow on CPU.
You'll chunk the document into overlapping windows and run per-window (PLAN Phase 3). *Learning
payoff:* you'll understand viscerally why production attention implementations never form the matrix.

## 6. The eager-attention gotcha (you will hit this)
`model(..., output_attentions=True)` returns `None` for the attentions unless you load the model with
`attn_implementation="eager"`. Flash-Attention and PyTorch SDPA compute the attention output without
ever building the `seq × seq` weight matrix, so there's nothing to hand back. Eager is the slow,
memory-hungry, explicit implementation — and the only one that exposes the weights. This single line
is the most common reason "I can't get attentions out."

## 7. Learning extensions (variants worth trying)
Once the baseline attention selector runs, these are high-value experiments — each isolates one of
the cons above and teaches the concept by contrast:

1. **Sink suppression on/off** — quantify how much junk tokens distort raw scores (§5.1).
2. **Layer sweep** — score using early vs. middle vs. late layers; watch semantics emerge with depth.
3. **Per-head analysis** — score with each head alone; find the few that actually track the answer
   (§5.2). This is a mini mechanistic-interpretability project.
4. **Attention × value-norm** vs. raw attention (§5.3) — does weighting by ‖v‖ improve faithfulness?
5. **Attention rollout** — compose attention across layers accounting for residual connections.
6. **Gradient × attention** — an attribution baseline; often more faithful, more expensive.
7. **Expansion hops** — naive doc→doc co-attention (§5.4) vs. the sentence-graph version; compare.

Each variant plugs into the same selector seam and is scored by the same eval. That's the loop:
*hypothesis → variant → perturbation eval → understanding.*

## 8. Reading list (short, high-signal)
- **Attention is not Explanation** (Jain & Wallace, 2019) — why raw attention ≠ importance. Read before trusting any of this.
- **Attention is not not Explanation** (Wiegreffe & Pinter, 2019) — the rebuttal; nuance.
- **Efficient Streaming LMs with Attention Sinks** (Xiao et al., 2023) — the sink phenomenon (§5.1).
- **Quantifying Attention Flow** (Abnar & Zuidema, 2020) — attention rollout (§5.3, §7.5).
- **A Mathematical Framework for Transformer Circuits** (Elhage et al., 2021) — heads, induction, the residual stream (§5.2, §5.3).
- **LLMLingua-2** (Pan et al., 2024) — the *supervised* extractive-compression approach; the thing attention is competing against.
