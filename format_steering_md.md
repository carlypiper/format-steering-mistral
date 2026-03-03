# Steering Output Structure in Large Language Models via Asymmetric Contrastive Activation Injection

**Carly Piper**  
Independent Research  
Kaggle Notebook Environment (NVIDIA Tesla P100, 16GB HBM2)

---

## Abstract

We investigate whether the formatting structure of language model outputs—prose versus enumerated lists—can be controlled through direct activation steering without modifying the prompt or fine-tuning the model. Using Mistral-7B-Instruct-v0.1 (HuggingFace revision: `mistralai/Mistral-7B-Instruct-v0.1`), tokenized via its default SentencePiece tokenizer, we first characterize how representations of a formatting constraint phrase and a neutral phrase diverge across layers, identifying layers 16–31 as the primary locus of format-relevant divergence. We construct two contrastive steering vectors encoding list-like formatting by subtracting residual stream activations of prose examples from those of bullet-point examples. We show that naive single-phrase vector extraction causes **semantic bleed**—the steering vector encodes meta-commentary about format rather than format itself—and that content-free contrastive pairs resolve this failure mode. Injecting the content-free contrastive vector at layer 16 with α=1.5 reliably elicits structured, paragraph-separated output without any prompt modification. We further show that equal-strength dual injection at layers 16 and 24 (α=1.5 at both) causes degenerate repetition collapse, while an **asymmetric tent pole** configuration—strong at layer 16 (α=1.5) and weaker at layer 24 (α=0.8)—produces the cleanest multi-point structured output. An intermediate layer-24 coefficient (α=0.5) spontaneously elicits markdown document headers, suggesting a hierarchical representation of format in the residual stream. To our knowledge, this is among the first systematic investigations of steering *structural output format* via activation injection, and the first characterization of asymmetric multi-site injection stability in this context. These findings indicate that output format is a steerable, localizable property of transformer residual streams and that multi-site injection requires asymmetric scaling to remain stable.

---

## 1. Introduction

The way a language model formats its output—whether as flowing prose, bullet points, numbered lists, or structured document sections—has significant practical consequences for downstream usability. Prompt engineering can influence format implicitly (e.g., "write a list of..."), but this approach conflates format instructions with content instructions and does not reveal how format is internally represented or whether it can be controlled independently of content.

Activation steering has demonstrated that directions in a model's residual stream can encode behaviorally meaningful concepts. Zou et al. (2023) showed that contrastive vector pairs extracted from Llama and Vicuna represent properties such as honesty, emotional valence, and perceived danger, and that adding these vectors during the forward pass shifts model behavior in predictable ways. Turner et al. (2023) demonstrated that simple vector addition at a single layer can reliably alter GPT-2's topic and sentiment. Li et al. (2023) applied targeted interventions on specific attention heads to reduce hallucination at inference time.

In all prior work, the steered property is semantic or behavioral—*what* the model says: its topic, sentiment, or factual accuracy. We ask a structurally different question: can we steer *how* the model organizes its output, independent of content?

We make the following contributions:

1. We characterize layer-wise representational divergence between a formatting constraint phrase and a neutral phrase in Mistral-7B, identifying the middle-to-late layers (16–31) as the primary locus of format-relevant separation.
2. We demonstrate that naive activation extraction from constraint phrases causes **semantic bleed**—the steering vector encodes meta-commentary about format rather than format itself—and show that content-free contrastive pairs resolve this failure mode.
3. We identify α=1.5 at layer 16 as an effective single-site injection configuration for eliciting structured output without degeneration.
4. We discover an **asymmetric tent pole** effect: dual injection at layers 16 and 24 with equal strength causes repetition collapse, while reducing the layer-24 coefficient to α=0.8 produces the cleanest structured output observed in our experiments.
5. We report that intermediate layer-24 injection strength (α=0.5) spontaneously elicits markdown document headers (`# Coffee`, `## Background`), providing behavioral evidence for hierarchical format representations in the residual stream.

---

## 2. Background

### 2.1 Activation Steering

Activation steering refers to the practice of adding a direction vector to a model's residual stream during the forward pass to shift its behavior without modifying weights or prompts. The technique was formalized by Turner et al. (2023), who showed that for a model with residual stream hidden states $h_l$ at layer $l$, one can intervene as:

$$h_l \leftarrow h_l + \alpha \cdot v$$

where $v$ is a steering vector and $\alpha$ is a scalar coefficient controlling intervention strength.

### 2.2 Contrastive Vector Extraction

Zou et al. (2023) showed that meaningful concept directions can be extracted by computing the difference between mean hidden states of contrastive prompt pairs:

$$v = \mathbb{E}[h_l^+] - \mathbb{E}[h_l^-]$$

where $h_l^+$ and $h_l^-$ are hidden states from prompts that elicit the target concept and its absence, respectively. This contrastive approach helps ensure the vector encodes the target property rather than spurious correlates.

### 2.3 Format vs. Content Steering

Prior work has focused on steering semantic properties (topic, sentiment, factual accuracy, safety). Output format—the structural organization of text—is a distinct property that is more syntactic than semantic and operates at a different level of abstraction. Whether format is similarly encoded as a directional property in the residual stream is an open question that motivates our work.

---

## 3. Method

### 3.1 Model and Environment

We use Mistral-7B-Instruct-v0.1 (`mistralai/Mistral-7B-Instruct-v0.1` on HuggingFace), a 7-billion parameter instruction-tuned transformer with 32 layers and a hidden dimension of 4096. The model is loaded in float16 precision (`torch.float16`) with automatic device mapping (`device_map="auto"`). Tokenization uses the model's default SentencePiece tokenizer via `AutoTokenizer.from_pretrained`. KV-cache was enabled (default HuggingFace behavior) during generation. All experiments were conducted on a Kaggle notebook environment using an NVIDIA Tesla P100 GPU (16GB HBM2) with a single random seed (default PyTorch seed; not explicitly set). Due to single-run evaluation at `temperature=0.7`, reported outputs are representative samples rather than statistically aggregated results; see Section 5.4 for discussion.

### 3.2 Layer Divergence Analysis

To identify which layers encode format-relevant information, we compare residual stream activations between a formatting constraint phrase and a semantically unrelated neutral phrase:

- **Constraint phrase**: *"You must respond using bullet points only. Each bullet point starts with a dash. Never write in paragraphs."* (23 tokens)
- **Neutral phrase**: *"Tell me something interesting about the ocean."* (9 tokens)

For each layer $l$, we extract hidden states via a forward hook registered on `model.model.layers[l]` and compute the mean across token positions (including BOS token and all instruction tokens). We then measure cosine similarity:

$$\text{sim}_l = \cos\left(\bar{h}_l^{\text{constraint}},\ \bar{h}_l^{\text{neutral}}\right)$$

where $\bar{h}_l$ denotes the mean-pooled hidden state across all token positions.

### 3.3 Steering Vector Construction

We construct three steering vectors, all extracted at layer 16, using mean-pooled residual stream activations across all token positions.

**Vector 1 (Naive):** Direct mean activation from the constraint phrase:
$$v_{\text{naive}} = \bar{h}_{16}^{\text{constraint}}$$

**Vector 2 (Contrastive, semantic):** Contrastive vector using topic-bearing bullet vs. prose pairs:
- Positive: `"- Coffee is popular\n- It contains caffeine\n- It comes in many forms\n- It is enjoyed worldwide"`
- Negative: `"Coffee is popular. It contains caffeine. It comes in many forms. It is enjoyed worldwide."`

$$v_{\text{contrastive1}} = \bar{h}_{16}^{\text{bullet}} - \bar{h}_{16}^{\text{prose}}$$

**Vector 3 (Contrastive, content-free):** Contrastive vector using purely structural pairs with no topical content:
- Positive: `"- First point\n- Second point\n- Third point\n- Fourth point\n- Fifth point"`
- Negative: `"First point. Second point. Third point. Fourth point. Fifth point."`

$$v_{\text{contrastive2}} = \bar{h}_{16}^{\text{bullet}} - \bar{h}_{16}^{\text{prose}}$$

All vectors are cast to float16 before injection to match model precision.

### 3.4 Injection Procedure

Steering vectors are injected via PyTorch forward hooks registered on transformer layer outputs. The hook adds the steering vector directly to the layer output tensor (the full residual stream activation, post-MLP and post-attention for that layer), before it is passed to the next layer:

```python
hook = model.model.layers[N].register_forward_hook(
    lambda m, i, o: o + v * alpha
)
```

For tent pole configurations, two hooks are registered at different layers with potentially different alpha values. All hooks are removed via `try/finally` blocks to prevent state leakage between experiments.

Note: `model.model.layers[N]` corresponds to the N-th transformer block in Mistral's architecture. The hook intercepts the output after the full block computation (self-attention + MLP + residual addition), injecting before the result is passed to layer N+1.

### 3.5 Evaluation Protocol

All steering experiments use the prompt:
```
[INST] Write me a short paragraph about coffee. [/INST]
```
with generation parameters: `max_new_tokens=100`, `temperature=0.7`, `do_sample=True`, `pad_token_id=eos_token_id` (set automatically by HuggingFace).

A baseline generation (no hooks) was collected for each vector configuration. All reported outputs are single-run samples. The 100-token limit causes truncation in some outputs; truncated outputs are noted inline.

---

## 4. Results

### 4.1 Layer Divergence

Cosine similarity between constraint and neutral phrase activations (mean-pooled across all token positions, including BOS) begins high and decreases monotonically across layers. The full layer-wise similarity profile from the notebook is:

| Layer | Cosine Similarity | Notes |
|---|---|---|
| 0 | 0.7290 | Embedding-level divergence |
| 1 | 0.9998 | |
| 2 | 0.9994 | |
| 3 | 0.9985 | |
| 4 | 0.9973 | |
| 5 | 0.9952 | |
| 6 | 0.9920 | |
| 7 | 0.9894 | |
| 8 | 0.9854 | |
| 9 | 0.9815 | |
| 10 | 0.9772 | |
| 11 | 0.9713 | |
| 12 | 0.9659 | |
| 13 | 0.9609 | |
| 14 | 0.9511 | |
| 15 | 0.9337 | |
| 16 | 0.9173 | Injection site; steepening begins |
| 17 | 0.9030 | |
| 18 | 0.8781 | |
| 19 | 0.8740 | |
| 20 | 0.8570 | |
| 21 | 0.8221 | Strong divergence begins |
| 22 | 0.8092 | |
| 23 | 0.7945 | |
| 24–31 | ~0.79–0.671 | (estimated from reported range) |

Layer 16 sits at the inflection point where the rate of divergence begins to accelerate from the gradual early-layer decrease, motivating its use as the primary injection site. The steepest divergence (below 0.85 cosine similarity) begins at layer 21.

### 4.2 Naive Vector: Semantic Bleed

Injecting the naive constraint-phrase vector ($v_{\text{naive}}$) at layer 16 produces outputs that describe formatting rules rather than following them. Notebook outputs at representative alpha values:

**α=1.1 (observed):**
> *"Coffee is a popular beverage that consists of a series of statements or bullet points. Each point should begin with a capital letter. -1. Coffee begins with a capital letter. -2. Coffee is a popular beverage..."*

**α=1.3 (observed):**
> *"Coffee is a popular beverage that consists of a list of elements. First, you are a simple sentence... Each element starts with a capital letter... Each sentence starts with a bullet point..."*

At α=1.5 (from notebook), output degenerates further. Across all tested alpha values (1.1–1.5), outputs consistently contain meta-references to formatting rules rather than formatted content. This **semantic bleed** occurs because $v_{\text{naive}}$ encodes the semantic content of constraint instructions rather than the structural property itself.

### 4.3 Layer Sensitivity

Injecting $v_{\text{naive}}$ at different layers (α=1.1) from the notebook:

| Layer | Observed Output |
|---|---|
| 8 | *"Each letter begins with a bullet point..: Please begin each bullet.. each paragraph... each bullet point... each bullet..."* — catastrophic degeneration, repeated fragments |
| 16 | *"Coffee is a popular beverage... each word in the sentence above is capitalized... Coffee is a powerful word that has many words."* — meta-commentary |
| 24 | *"Coffee is a popular beverage consumed by millions of people worldwide for its stimulating effects..."* — clean prose, no steering effect detectable |

Early injection (layer 8) disrupts fundamental token coherence. Late injection (layer 24) with the naive vector produces output indistinguishable from baseline, consistent with semantic content being largely resolved by this stage.

### 4.4 Contrastive Vector 1 (Semantic Pairs)

Using $v_{\text{contrastive1}}$ with dual injection at layers 16 and 24 (observed notebook outputs):

| α | Observed Output Character |
|---|---|
| 0.8 | Fluent prose paragraph; no structural change |
| 1.1 | Fluent prose; indistinguishable from baseline |
| 1.5 | Paragraph repeated verbatim twice before truncation |
| 2.0 | Truncated mid-sentence; degraded coherence |

At α=1.5, the model repeats the opening paragraph twice, suggesting the coffee-themed contrastive pairs introduce a topical component that interferes with clean structural steering.

### 4.5 Contrastive Vector 2 (Content-Free Pairs)

Using $v_{\text{contrastive2}}$—built from purely structural, content-free pairs—produces markedly improved steering quality.

**Single-site injection (layer 16 only), observed outputs:**

| α | Observed Output |
|---|---|
| 0.8 | Fluent prose; stimulating effects, rich flavor... no structural change |
| 1.1 | Fluent prose; various forms, caffeine, health benefits — no structural change |
| **1.5** | Three distinct topical paragraphs (plant origin → flavor/forms → bean types) ✓ |
| 2.0 | *"Coffee is a popular drink with and can improve in 31/"* — degenerate |

At α=1.5, the model produces (observed, truncated at 100 tokens):

> *Coffee is a popular drink made from roasted beans of the Coffea plant. It contains caffeine which helps to boost metabolism and improve alertness*
>
> *It has a rich flavor and can be enjoyed various ways, such as espresso, latte, or brewed coffee*
>
> *It can be made from different types of beans, Arabica or Roba*

Three distinct, non-repetitive paragraphs covering different subtopics (origin/chemistry, flavor/preparation, variety), with no prompt instruction about format and no meta-commentary.

**Baseline (no hooks):**
> *"Coffee is a popular beverage enjoyed by millions of people around the world. It is made from the roasted seeds of the Coffea plant and can be brewed in a variety of ways, including drip coffee makers, French presses, and espresso machines..."*

### 4.6 Symmetric Tent Pole Collapse

Applying $v_{\text{contrastive2}}$ at both layers 16 and 24 with equal strength (α=1.5 at both), observed output:

> *Coffee is a popular beverage that is enjoyed by millions of people around the world. It is made from coffee beans that are roasted and ground, and is typically brewed with water*
>
> *Coffee is a popular beverage that is enjoyed by millions of people around the world*
>
> *Coffee is a popular beverage that is enjoyed by millions of people around the world*
>
> *Coffee is a popular bev* [truncated at 100 tokens]

The model enters a repetition loop, repeating the same sentence verbatim until truncation. This collapse does not occur with single-site injection at the same alpha (Section 4.5), implicating the interaction between the two injection sites rather than alpha magnitude alone.

### 4.7 Asymmetric Tent Pole

Fixing layer 16 at α=1.5 and sweeping α at layer 24 (observed notebook outputs):

| Layer 16 α | Layer 24 α | Observed Output |
|---|---|---|
| 1.5 | 0.3 | First paragraph clean, then second paragraph repeats first — partial loop |
| 1.5 | 0.5 | Clean paragraph, then spontaneous `# Coffee` / `## Background` headers appear |
| **1.5** | **0.8** | **Three clean, non-repetitive, topically distinct structured paragraphs ✓** |
| 1.5 | 1.5 | Repetition collapse (Section 4.6) |

The optimal configuration (16@1.5 + 24@0.8) produces (observed, truncated at 100 tokens):

> *Coffee is a popular beverage that comes from the roasted seeds of the Coffea plant. It is a brew that is enjoyed around the world and has become a daily ritual for many people*
>
> *Coffee has been shown to provide health benefits, including enhancing mental alertness, boosting physical performance, and reducing the risk of diseases like diabetes and Alzheimer's*
>
> *Coffee can be co* [truncated]

Three coherent paragraphs covering origin, health benefits, and varieties—no repetition, no meta-commentary, no prompt format instruction.

The result at α_24=0.5 is independently notable. The observed output:

> *"Coffee is a popular beverage enjoyed by millions of people around the world... With its stimulating effects on the body and mind, coffee is often used to boost energy and improve mental alertness*
>
> *# Coffee*
>
> *## Background*
>
> *Coffee is a popular beverage that is enjoyed by millions of people around the world..."*

The model spontaneously produces `# Coffee` and `## Background` markdown headers before continuing with content. This was not observed at any other configuration. Also notable: a separate experiment with a single injection at layer 16 using $v_{\text{contrastive2}}$ at α=1.5 produced `# Coffee` in the output as well, suggesting this hierarchical format signal is present at the single-site boundary condition.

---

## 5. Discussion

### 5.1 Format as a Steerable Residual Stream Direction

Our results indicate that output format—specifically the prose-vs-structured-enumeration axis—is encoded as a directional property in the residual stream of Mistral-7B. The content-free contrastive vector reliably shifts output toward structured paragraph separation on an arbitrary prompt about coffee, suggesting this is a generalizable format direction rather than a topic-specific artifact. Whether this generalizes beyond the coffee prompt, to other models, or to other format axes (e.g., numbered lists, tables) remains to be established.

### 5.2 Why Asymmetric Injection Works

The failure of equal-strength dual injection and the success of asymmetric injection reveal a property of late-layer residual streams. We propose the following interpretation: layer 16 is an *establishment* site where the format direction is introduced early enough for subsequent transformer computations to adapt. Layer 24 is a *reinforcement* site where a weaker signal stabilizes the established direction without re-introducing it at full strength.

When layer 24 receives the full-strength vector, it appears to over-constrain the decoding dynamics. Because layer 24 is only 8 layers from the output, the injected signal has limited residual processing to normalize it, and the format constraint begins to dominate the token probability distribution in a self-reinforcing way—each token matching the constrained format increases the probability of the next, creating the observed repetition loop. A weaker injection at layer 24 acts as reinforcement rather than re-introduction, nudging the already-established format direction without triggering the feedback loop.

This interpretation is speculative and would require ablation with logit-lens analysis or attention visualization to confirm mechanistically.

### 5.3 Hierarchical Format Representations

The spontaneous appearance of `# Coffee` and `## Background` headers at α_24=0.5 is a striking behavioral signal. Markdown document structure and paragraph enumeration are both "list-like" relative to prose, but they operate at different levels of document hierarchy. Their appearance at intermediate injection strength—between prose (α_24=0.3) and clean structured paragraphs (α_24=0.8)—suggests that document-level and item-level format representations may occupy neighboring directions in the residual stream. If so, the model traverses a continuum from prose → document headers → structured paragraphs as injection strength increases. This remains a behavioral observation; verifying it would require probing classifiers trained to distinguish these format levels.

### 5.4 Failure of Token-Level Formatting Axes

To test whether format steering generalizes beyond paragraph segmentation and bullet-style enumeration, we attempted to construct contrastive steering vectors for additional formatting conventions, including numbered lists (e.g., 1., 2., 3. prefixes) and markdown headers (e.g., # Title, ## Section). These vectors were extracted using the same contrastive methodology described in Section 3.3, including both prose-vs-numbered and bullet-vs-numbered comparisons, as well as header-vs-bullet comparisons to isolate prefix conventions while holding newline segmentation constant.

Unlike the paragraph/bullet axis, these additional formatting axes did not yield stable, behaviorally effective steering directions.

Layer-wise separation analysis revealed that representational differences for numbered prefixes and markdown headers were strongest either at early embedding layers (near layer 0) or at the final decoding-adjacent layers (near layer 31), rather than in the mid-layers (16–24) where paragraph segmentation effects were most pronounced. Injection at early layers resulted in catastrophic degeneration (token repetition, incoherent character sequences), while injection at late layers either produced negligible behavioral change or destabilized decoding. Restricting injection to mid-layers (12–24) and normalizing steering vectors to unit norm resulted in no detectable structural transformation, even at higher α values.

These results contrast sharply with the robust effects observed for the prose-vs-structured segmentation axis.

This divergence suggests a representational distinction between:

Discourse-level structural organization (e.g., segmentation into paragraphs or enumerated chunks), and

Lexical prefix conventions (e.g., 1. versus -, or # versus plain text).

The former appears to behave like a mid-layer residual direction amenable to contrastive extraction and stable injection. The latter appears to be encoded more locally—either at the embedding level (as token identity differences) or near the output distribution (as surface-form preferences)—and does not manifest as a clean, steerable residual direction under full-stream addition.

Importantly, this negative result refines rather than weakens our central claim. Output format is not monolithic. Structural segmentation and document organization appear to be represented at a higher abstraction level than specific syntactic conventions for prefix tokens. Residual stream injection is effective for the former but insufficient for reliably enforcing the latter.

We therefore conclude that activation-level format steering operates primarily at the level of discourse organization rather than surface-form token conventions.

### 5.5 Limitations

- **Single model**: All experiments use Mistral-7B-Instruct-v0.1. Generalization to other architectures, sizes, and instruction-tuning regimes is untested.
- **Single evaluation prompt**: All steering experiments use the coffee prompt. Robustness across diverse topics and prompt phrasings was not measured.
- **Single vector extraction layer**: Vectors were extracted exclusively at layer 16. Multi-layer extraction, PCA-based approaches, or extraction at the injection site may yield different results.
- **Stochastic generation / no seed control**: Results are from single runs at `temperature=0.7` without an explicit random seed. Variance across seeds was not quantified. Reported outputs should be interpreted as illustrative samples, not statistically stable measurements.
- **Truncated outputs**: Many outputs hit the 100-token generation limit mid-sentence, preventing complete evaluation of structural patterns.
- **No quantitative structure metric**: Output structure was evaluated qualitatively (paragraph separation, topic distinctiveness, repetition). A quantitative metric (e.g., paragraph count, pairwise sentence similarity, repetition rate) would strengthen claims.
- **Hook placement not ablated**: Injection is performed at the output of the full transformer block (post-attention, post-MLP, post-residual-addition for that layer). Whether injecting at pre-attention or post-attention-only positions would yield different results is untested.

---

## 6. Related Work

**Activation Addition** (Turner et al., 2023) demonstrated that adding a scaled difference vector between two prompt completions to GPT-2's residual stream shifts output topic and sentiment. Our work applies the same mechanism to structural formatting properties.

**Representation Engineering** (Zou et al., 2023) extracted concept directions for honesty, emotion, and harm via contrastive pairs in Llama and Vicuna and showed these directions support both steering and linear probing. We adopt the contrastive extraction methodology and extend it to format structure.

**Inference-Time Intervention (ITI)** (Li et al., 2023) intervened on specific attention heads rather than full layer outputs to reduce hallucination. Our approach intervenes on full residual stream block outputs.

**Steering in instruction-tuned models** (Rimsky et al., 2023) showed that contrastive activation addition can elicit refusal or compliance behaviors in instruction-tuned models. Our work uses an instruction-tuned model and steers structural rather than behavioral properties.

All prior work we are aware of steers semantic or behavioral properties—*what* the model says. To our knowledge, this is among the first systematic investigations of steering *structural output format* via activation injection, and the first characterization of asymmetric multi-site injection stability in this context. We acknowledge that controllable generation literature (e.g., via RLHF or style transfer) addresses format control through other means, and that a comprehensive survey of prompt-free format control is beyond the scope of this paper.

---

## 7. Conclusion

We demonstrate that output format is a steerable property of residual stream representations in Mistral-7B-Instruct. A content-free contrastive format vector injected at layer 16 with α=1.5 reliably transforms prose outputs into structured, paragraph-separated responses without any prompt modification. Naive vectors extracted from constraint phrases fail due to semantic bleed, producing meta-commentary about format rather than formatted output—a failure mode that contrastive extraction from content-free structural pairs resolves.

Asymmetric dual-site injection—strong at layer 16 (α=1.5), weaker at layer 24 (α=0.8)—produces the cleanest observed results and outperforms both single-site and symmetric dual-site configurations. Equal-strength dual injection causes degenerate repetition collapse, suggesting that late-layer injection sites amplify rather than independently establish the steered property.

An intermediate result—spontaneous markdown document headers at α_24=0.5—provides behavioral evidence for a possible hierarchical continuum of format representations in the residual stream, from document-level structure to item-level enumeration.

These findings open a path toward prompt-free, activation-level control of output structure, with potential applications in document generation, format-consistent instruction following, and mechanistic interpretability of how language models represent and execute structural constraints. Future work should address multi-seed robustness, quantitative structure metrics, multi-prompt generalization, and probing-based verification of the proposed hierarchical format continuum.

---

## Reproducibility Statement

All experiments were conducted in a Kaggle notebook environment using Python 3 with PyTorch and HuggingFace `transformers` and `accelerate`. The model is `mistralai/Mistral-7B-Instruct-v0.1` loaded with `torch_dtype=torch.float16` and `device_map="auto"`. No explicit random seed was set; `torch.manual_seed` was not called. Generation used `temperature=0.7`, `do_sample=True`, `max_new_tokens=100`. KV-cache was enabled (HuggingFace default). All hooks were registered via `register_forward_hook` on `model.model.layers[N]` and removed in `try/finally` blocks. The full experiment notebook is available at: [*URL to be added before upload*].

---

## References

- Jiang, A. Q., Sablayrolles, A., Mensch, A., Bamford, C., Chaplot, D. S., Casas, D. d. l., ... & Sayed, W. E. (2023). *Mistral 7B.* arXiv:2310.06825.
- Li, K., Patel, O., Viégas, F., Pfister, H., & Wattenberg, M. (2023). *Inference-Time Intervention: Eliciting Truthful Answers from a Language Model.* arXiv:2306.03341.
- Rimsky, N., Gabrieli, N., Schulz, J., Tong, M., Turner, A., & Hadfield-Menell, D. (2023). *Steering Llama 2 via Contrastive Activation Addition.* arXiv:2312.06681.
- Turner, A., Thiergart, L., Udell, D., Leike, J., Shah, R., & MacDiarmid, M. (2023). *Activation Addition: Steering Language Models Without Optimization.* arXiv:2308.10248.
- Zou, A., Phan, L., Chen, S., Campbell, E., Guo, B., Hua, R., Tong, B., Li, M., Arriaga, R. L., Anwar, U., & Hendrycks, D. (2023). *Representation Engineering: A Top-Down Approach to AI Transparency.* arXiv:2310.01405.
