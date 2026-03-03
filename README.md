# Steering Output Structure in Large Language Models via Asymmetric Contrastive Activation Injection

This repository accompanies the paper:

**"Steering Output Structure in Large Language Models via Asymmetric Contrastive Activation Injection"**

This work investigates whether the structural *format* of a language model’s output—specifically prose versus structured enumeration—can be controlled through direct residual stream activation injection, without modifying prompts or fine-tuning model weights.

---

## Overview

Activation steering has previously been used to control semantic and behavioral properties of language models (e.g., sentiment, refusal, topic). This project explores a distinct axis: **structural output organization**.

Using Mistral-7B-Instruct-v0.1, we:

* Characterize layer-wise divergence between formatting constraints and neutral prompts
* Extract contrastive residual stream vectors encoding list-like structure
* Demonstrate stable structure steering via mid-layer injection
* Identify a stability phenomenon termed **asymmetric tent pole injection**
* Report negative results for token-level formatting conventions (numbered lists and markdown headers)

The central question is not *what* the model says, but *how it organizes its output*.

---

## Core Findings

### Structural Segmentation Is Steerable

A content-free contrastive vector extracted at **layer 16** reliably transforms prose output into structured, multi-paragraph output at α = 1.5—without any formatting instruction in the prompt.

### Naive Constraint Extraction Fails

Vectors extracted directly from formatting instructions produce **semantic bleed**—outputs describe formatting rules rather than following them.

### Asymmetric Dual-Site Injection Improves Stability

Injecting the same steering vector at layers 16 and 24:

* α = 1.5 at both → repetition collapse
* α = 1.5 (layer 16) + α = 0.8 (layer 24) → clean structured output

We refer to this stability pattern as the **asymmetric tent pole configuration**.

### Not All Formatting Is Represented Equally

Attempts to steer:

* Numbered list prefixes (`1.`)
* Markdown headers (`#`, `##`)

failed to produce stable mid-layer steering directions.

This suggests a representational distinction between:

* **Discourse-level structural organization** (steerable)
* **Lexical prefix conventions** (not clean residual directions)

---

## Repository Contents

* `format_steering_paper.pdf` — formatted paper
* `format_steering_arxiv_ready.md` — manuscript source
* `perplexity-lead-mistral-research.ipynb` — full experimental notebook
* `README.md` — repository overview

---

## Experimental Setup

**Model**

`mistralai/Mistral-7B-Instruct-v0.1`

* 32 transformer layers
* Hidden dimension: 4096
* float16 precision
* HuggingFace `transformers`
* KV-cache enabled (default)

**Environment**

* Kaggle Notebook
* NVIDIA Tesla P100 (16GB HBM2)

**Generation Parameters**

* `temperature = 0.7`
* `max_new_tokens = 100`
* `do_sample = True`
* No explicit random seed set

---

## Method Summary

Contrastive vector extraction:

v = E[h_l^bullet] − E[h_l^prose]

Residual stream injection:

h_l ← h_l + α · v

Injection is implemented via `register_forward_hook` on `model.model.layers[N]`, modifying the full residual stream output of a transformer block.

---

## Best Performing Configuration

Layer 16: α = 1.5
Layer 24: α = 0.8

This configuration produces:

* Multi-paragraph structure
* No repetition collapse
* No meta-format commentary
* No prompt-based format instruction

---

## Negative Results

Numbered lists and markdown headers did not yield stable steering directions:

* Representational differences strongest at embedding or final layers
* Early-layer injection → degeneration
* Late-layer injection → negligible or unstable
* Mid-layer normalized injection → no structural transformation

Conclusion:

Activation-level format steering appears to operate primarily at the level of **discourse organization**, not surface token conventions.

---

## Limitations

* Single model (Mistral-7B-Instruct-v0.1)
* Single evaluation prompt
* No multi-seed robustness analysis
* Qualitative structure evaluation
* Injection site not ablated (post-block only)

See Section 5 of the manuscript for full discussion.

---

## Reproduction

1. Install dependencies:

pip install torch transformers accelerate

2. Run:

`perplexity-lead-mistral-research.ipynb`

The notebook includes:

* Layer divergence sweep
* Vector construction
* Single-site injection
* Dual-site injection
* Asymmetric scaling experiments

---

## Positioning

Prior activation steering research primarily addresses semantic and behavioral properties (sentiment, safety, refusal, honesty). This work investigates **structural output organization** as a representational axis.

To our knowledge, this is among the first systematic studies of format steering via residual stream injection and the first characterization of asymmetric multi-site injection stability for structural control.

---

## arXiv Status

This work is currently hosted independently while seeking arXiv sponsorship under cs.CL or cs.LG
