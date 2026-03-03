# Steering Output Structure in Large Language Models  
## via Asymmetric Contrastive Activation Injection

This repository accompanies the paper:

**“Steering Output Structure in Large Language Models via Asymmetric Contrastive Activation Injection”**

- 📄 PDF: `format_steering_paper.pdf`
- 📝 Manuscript (Markdown source): `format_steering_arxiv_ready.md`
- 📓 Full experimental notebook: `perplexity-lead-mistral-research.ipynb`

---

## Overview

This project investigates whether **output structure** — specifically prose vs. structured enumeration — can be controlled via **activation steering**, without modifying prompts or fine-tuning model weights.

Using **Mistral-7B-Instruct-v0.1**, we:

- Characterize layer-wise divergence between formatting and neutral prompts  
- Extract contrastive residual stream directions encoding list-like structure  
- Demonstrate reliable structural steering via mid-layer injection  
- Identify a stability phenomenon termed **asymmetric tent pole injection**  
- Report negative results for token-level format conventions (numbered lists, markdown headers)

The focus is on controlling *how* the model organizes output rather than *what* it says.

---

## Key Findings

### 1. Structural segmentation is steerable

A content-free contrastive vector extracted at **layer 16** reliably transforms prose into multi-paragraph structured output at α = 1.5 — without any formatting instruction in the prompt.

---

### 2. Naive constraint extraction fails

Vectors derived directly from formatting instructions produce **semantic bleed** — meta-commentary about formatting rather than formatted output.

---

### 3. Asymmetric dual-site injection improves stability

Injecting the same steering vector at layers 16 and 24:

- α = 1.5 at both → repetition collapse  
- α = 1.5 (layer 16) + α = 0.8 (layer 24) → clean structured output  

We refer to this stability effect as the **asymmetric tent pole** configuration.

---

### 4. Not all formatting is equal

Attempts to steer:

- Numbered list prefixes (`1.`)
- Markdown headers (`#`, `##`)

did not produce stable mid-layer steering directions.

This suggests a representational distinction between:

- **Discourse-level structural organization** (steerable)
- **Lexical prefix conventions** (not clean residual directions)

---

## Repository Structure
