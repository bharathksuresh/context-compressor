# Context Compressor — a learning experiment in transformer attention

> **What this is.** A hands-on project for *understanding transformers from the inside* by
> building something concrete: a tool that, given a long document and a question, extracts
> only the spans relevant to the question and sends just those to a strong model (Claude).
>
> **Why this shape.** The interesting machine-learning question — *"can a model's own attention
> tell us which parts of a document matter for a query?"* — forces you to open up a transformer,
> pull out its attention tensors, and reason about what they actually mean. The failure modes of
> that idea are where most of the transformer learning lives.
>
> **Status.** Design + plan only. No code yet. This repo is written to be handed to a coding
> agent (or worked through by hand) phase by phase. See [`docs/PLAN.md`](docs/PLAN.md).

---

## The concrete problem

You have a 45-page apartment lease. You want to ask: *"What is the pet policy?"*

You don't want to paste 45 pages into Claude. You want to send **only the pet clause** (plus
any stray related lines), verbatim. So you need something that, *before* the request reaches
Claude, finds the relevant spans and drops the rest.

This is **query-focused extractive compression**. "Extractive" = it only ever *selects* spans of
the original text; it never rewrites them. That one property matters enormously (see below).

## The two ideas this project is built on

1. **Extraction, not summarization.** If a helper model only *points at* spans of the original
   ("keep characters 4,210–4,890"), the text Claude finally sees is byte-for-byte the lease. There
   is no way for the helper to hallucinate a fake pet clause — the worst it can do is point at the
   *wrong* span (a measurable precision/recall miss). This dissolves the usual worry about routing
   context through a weaker model. The hard problem is not corruption; it's *selection quality*.

2. **Attention as a selection signal — tested, not assumed.** The headline experiment: feed
   `question + document` to a small open model (e.g. Qwen2.5), read the **attention matrix**, look
   at how much the *question* tokens attend to each *document* token, and keep the high-attention
   ones. This is intuitive and it's the reason the project exists — but raw attention is a
   famously unreliable importance signal. So we build it as **one selector among baselines**
   (BM25, a cross-encoder) and let an honest evaluation decide whether it earns its place.

   The intuition *and* the reasons it tends to disappoint are written up in detail in
   [`docs/ATTENTION.md`](docs/ATTENTION.md) — that document is the heart of the learning.

## How the documents fit together

| Doc | What it's for |
|---|---|
| [`docs/DESIGN.md`](docs/DESIGN.md) | The architecture and the decisions behind it. Read first. |
| [`docs/ATTENTION.md`](docs/ATTENTION.md) | Transformer mechanics + the intuition for attention-as-relevance + every reason it can fail. The learning centerpiece. |
| [`docs/PLAN.md`](docs/PLAN.md) | Phase-by-phase build plan with verification gates. **This is the file you feed to an agent.** |
| [`docs/archive/`](docs/archive/) | The earlier, much larger design (Dockerized proxy, AST code path, ModernBERT fine-tuning, prompt-cache accounting). Preserved, deliberately out of scope for this learning version — see DESIGN §"What we cut and why". |

## Scope of this version (deliberately small)

- **Prose first.** Plain documents (leases, contracts, docs). Code/AST-aware compression is a
  *later* path, noted but not built.
- **One document, one question, run locally.** No proxy, no Docker, no caching, no fine-tuning.
  Those were in the old design; they're product concerns, not learning concerns, and they're
  archived until/unless this becomes a product.
- **The deliverable is understanding**, backed by a small runnable experiment that lets you *see*
  what each selection method keeps and *measure* whether attention beats the baselines.
