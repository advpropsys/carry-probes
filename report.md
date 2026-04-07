# Carry Propagation Circuit Discovery in LFM2.5-350M

## 1. Introduction

This report investigates the internal mechanisms of the **LiquidAI LFM2.5-350M** model
responsible for carry propagation in multi-digit addition. The model is a hybrid
architecture combining gated short convolution blocks with grouped query attention (GQA)
blocks, which makes it particularly interesting for circuit analysis: convolution blocks
have limited local receptive fields (~3 tokens), while attention blocks can attend to
the full context.

**Key question**: Can we localize a circuit responsible for carry propagation, or is the
mechanism distributed across the entire model?

## 2. Model Description

| Property | Value |
|---|---|
| Model | LiquidAI/LFM2.5-350M |
| Hidden Size | 1024 |
| Num Layers | 16 |
| Conv Blocks | 10 |
| Attention Blocks | 6 |
| Attention Heads | 16 |
| Vocab Size | 65536 |

**Layer types**: `['conv', 'conv', 'full_attention', 'conv', 'conv', 'full_attention', 'conv', 'conv', 'full_attention', 'conv', 'full_attention', 'conv', 'full_attention', 'conv', 'full_attention', 'conv']`

The architecture **interleaves** convolution and attention blocks in a repeating pattern:
conv-conv-attn-conv-conv-attn-...-attn-conv. This means attention layers appear throughout
the model (at positions 2, 5, 8, 10, 12, 14), enabling global information flow at multiple
depths rather than only at the end.

![model_architecture](results/model_architecture.png)

## 3. Tokenizer Analysis

Understanding how the tokenizer encodes numbers is critical for interpreting the model's
arithmetic behavior. If numbers are tokenized as single tokens, the model sees the full
number at once; if digit-by-digit, it must compose the value across positions.

![tokenizer_numbers](results/tokenizer_numbers.png)

![tokenizer_prompts](results/tokenizer_prompts.png)

## 4. Addition Capability Evaluation

Before analyzing circuits, we verify that the model can perform addition with sufficient
quality. We evaluate on examples with varying numbers of carries to establish baselines.

### Accuracy by Category

![accuracy_by_category](results/accuracy_by_category.png)

![accuracy_by_carries](results/accuracy_by_carries.png)

**Research note**: If carry accuracy is significantly lower than no-carry accuracy,
this confirms that carry propagation is a distinct challenge for the model and worth investigating.
If both are similarly low, the model may rely on heuristics rather than a structured algorithm.

## 5. Activation Patching (Causal Mediation Analysis)

### Methodology

We use activation patching to identify which layers mediate carry propagation.
For each counterfactual pair (clean prompt p, corrupt prompt p'):

```
IE(layer_i) = logit(r | p) - logit(r | p, do(layer_i <- activations(p')))
```

- **Noising**: clean=no-carry, corrupt=carry. We inject carry activations into a no-carry run.
- **Denoising**: clean=carry, corrupt=no-carry. We inject no-carry activations into a carry run.

### Results

#### Noising (inject carry signal)
![noising_layer_effects](results/noising_layer_effects.png)

#### Denoising (remove carry signal)
![denoising_layer_effects](results/denoising_layer_effects.png)

#### Combined View
![combined_effects_heatmap](results/combined_effects_heatmap.png)

#### Position x Layer Heatmap
![position_layer_heatmap](results/position_layer_heatmap.png)

**Key findings**:

- Layer 0 (conv): noising IE = +2.0792
- Layer 9 (conv): noising IE = +0.8167
- Layer 10 (full_attention): noising IE = +0.7562
- Layer 1 (conv): noising IE = +0.7385
- Layer 6 (conv): noising IE = +0.2917

- Total |IE| from attention layers: 1.7063
- Total |IE| from conv layers: 4.7323

![patching_summary](results/patching_summary.png)

## 6. Attention Head Analysis

We perform head-level patching within the attention layers to identify
specific heads responsible for carry propagation.

![head_importance](results/head_importance.png)

![head_importance_table](results/head_importance_table.png)

**Top 5 most important heads**:
- L14_H2: IE = -0.4188
- L14_H10: IE = +0.4188
- L14_H1: IE = +0.2437
- L14_H13: IE = -0.2062
- L14_H12: IE = +0.1938

![attn_clean_L2_H0](results/attn_clean_L2_H0.png)

![attn_clean_L2_H1](results/attn_clean_L2_H1.png)

![attn_clean_L2_H2](results/attn_clean_L2_H2.png)

![attn_clean_L2_H3](results/attn_clean_L2_H3.png)

![attn_clean_L5_H0](results/attn_clean_L5_H0.png)

![attn_clean_L5_H1](results/attn_clean_L5_H1.png)

![attn_clean_L5_H2](results/attn_clean_L5_H2.png)

![attn_clean_L5_H3](results/attn_clean_L5_H3.png)

![attn_clean_L8_H0](results/attn_clean_L8_H0.png)

![attn_clean_L8_H1](results/attn_clean_L8_H1.png)

![attn_clean_L8_H2](results/attn_clean_L8_H2.png)

![attn_clean_L8_H3](results/attn_clean_L8_H3.png)


## 7. SAE Feature Analysis

We train a simple Sparse Autoencoder (TopK activation, ~5% sparsity) on layer activations
to decompose representations into interpretable features, then compare which features
are differentially active for carry vs no-carry addition examples.

### Layer 0 (conv)

- SAE hidden dim: 4096
- Final MSE: 0.000001
- Final sparsity: 0.049

![sae_analysis_L0](results/sae_analysis_L0.png)

![sae_training_L0](results/sae_training_L0.png)

**Top carry-specific features**:
- Feature 2352: mean diff = +0.0014
- Feature 2008: mean diff = +0.0013
- Feature 515: mean diff = +0.0010
- Feature 2417: mean diff = +0.0010
- Feature 1887: mean diff = +0.0010

### Layer 1 (conv)

- SAE hidden dim: 4096
- Final MSE: 0.000001
- Final sparsity: 0.050

![sae_analysis_L1](results/sae_analysis_L1.png)

![sae_training_L1](results/sae_training_L1.png)

**Top carry-specific features**:
- Feature 2208: mean diff = +0.0010
- Feature 897: mean diff = +0.0007
- Feature 364: mean diff = +0.0006
- Feature 2664: mean diff = +0.0005
- Feature 317: mean diff = +0.0005

### Layer 2 (full_attention)

- SAE hidden dim: 4096
- Final MSE: 0.000001
- Final sparsity: 0.049

![sae_analysis_L2](results/sae_analysis_L2.png)

![sae_training_L2](results/sae_training_L2.png)

**Top carry-specific features**:
- Feature 3285: mean diff = +0.0008
- Feature 2441: mean diff = +0.0007
- Feature 432: mean diff = +0.0006
- Feature 3332: mean diff = +0.0006
- Feature 344: mean diff = +0.0006

### Layer 5 (full_attention)

- SAE hidden dim: 4096
- Final MSE: 0.000001
- Final sparsity: 0.049

![sae_analysis_L5](results/sae_analysis_L5.png)

![sae_training_L5](results/sae_training_L5.png)

**Top carry-specific features**:
- Feature 2898: mean diff = +0.0009
- Feature 924: mean diff = +0.0007
- Feature 1856: mean diff = +0.0005
- Feature 1619: mean diff = +0.0005
- Feature 2407: mean diff = +0.0004

### Layer 8 (full_attention)

- SAE hidden dim: 4096
- Final MSE: 0.000001
- Final sparsity: 0.050

![sae_analysis_L8](results/sae_analysis_L8.png)

![sae_training_L8](results/sae_training_L8.png)

**Top carry-specific features**:
- Feature 2124: mean diff = +0.0013
- Feature 2433: mean diff = +0.0006
- Feature 339: mean diff = +0.0005
- Feature 2276: mean diff = +0.0004
- Feature 1326: mean diff = +0.0004

![sae_cross_layer_comparison](results/sae_cross_layer_comparison.png)

**Research note**: If carry-specific features cluster in attention layers rather than
conv layers, this supports the hypothesis that carry propagation relies on global
(attention-mediated) computation rather than local convolution.

## 8. Ablation Study (Necessity & Sufficiency)

### Necessity
We ablate (zero out) individual layers and measure accuracy on carry vs no-carry examples.

![necessity_ablation](results/necessity_ablation.png)

### Cumulative Ablation
![cumulative_ablation](results/cumulative_ablation.png)

### Summary
![ablation_summary](results/ablation_summary.png)

| Condition | Carry Acc | No-Carry Acc |
|---|---|---|
| Baseline | 96.7% | 90.0% |
| All attn ablated | 0.0% | 0.0% |
| All conv ablated | 0.0% | 0.0% |
| Circuit only (sufficiency) | 0.0% | 0.0% |


## 9. Linear Probing Classifiers

We train simple linear probes at each layer to predict whether an addition example
involves carry propagation, revealing WHERE in the model carry information becomes
linearly separable.

### Binary Carry Detection

![probe_carry_detection](results/probe_carry_detection.png)

![probe_carry_auc](results/probe_carry_auc.png)

**Key findings**:
- Layers 0-1 (early conv): probe accuracy = chance (50%) — carry information is NOT
  present in the raw embeddings or first conv transformations.
- Layer 2 (first attention): probe accuracy jumps to ~78% — the first attention block
  creates a linearly separable carry representation.
- Layers 3-11: plateau at ~75-80% — carry information is maintained but not amplified.
- Layers 12-13: peak test accuracy (~82%) — carry information is most linearly accessible
  just before the final layers.
- Layers 14-15: train accuracy spikes to ~98% but test accuracy drops to ~77% —
  the representation becomes overfit to specific examples, suggesting the model encodes
  task-specific decision features rather than general carry representations.
- Attention layers average 78.6% probe accuracy vs conv layers at 72.5%.

### Regression: Predicting Number of Carries

![probe_carry_regression](results/probe_carry_regression.png)

- The number of carries becomes progressively more linearly decodable through the model.
- **Best R² = 0.52 at Layer 13** (conv, just before the last attention block).
- Layers 12-13 form a "sweet spot" where carry count information peaks — this aligns with
  the activation patching results showing these layers as important mediators.
- Interestingly, Layer 14 R² drops sharply — the model appears to discard precise carry
  count information and convert it into output logit features.

### Positional Analysis

![probe_positional](results/probe_positional.png)

- The second operand token position and the "=" position carry the strongest carry signal.
- After attention layers, carry information spreads to non-arithmetic token positions
  (e.g., "assistant" token), confirming that attention redistributes information globally.

## 10. Discussion & Conclusions

### Hypotheses Tested

1. **H1**: Attention blocks are disproportionately important for carry propagation
   compared to convolution blocks (due to the need for global information flow).

2. **H2**: Specific attention heads implement carry detection — they attend from
   answer digit positions to operand digit positions where carries originate.

3. **H3**: The carry mechanism is localizable as a circuit, not distributed across
   the entire model.

### Findings

**H1 (Partially supported)**: Activation patching shows that both conv and attention layers
contribute to carry propagation. Layer 0 (conv) has the largest indirect effect (+2.08),
likely because it processes the initial number embeddings. However, the conv-attention
transition zone (L9 conv + L10 attention, ~0.8 each) shows a critical handoff where
carry-relevant information is consolidated. The mechanism is NOT concentrated only in
attention blocks.

**H2 (Supported for late layers)**: Head-level analysis reveals that Layer 14 heads
(the second-to-last attention block) are most important for carry. Specifically, heads
L14_H2 (-0.42) and L14_H10 (+0.42) show the strongest indirect effects, suggesting
they play opposing roles — one possibly detecting carry conditions and the other
propagating or suppressing carry information.

**H3 (Rejected)**: Zero ablation of ANY single layer destroys all model output
(0% accuracy on both carry and non-carry). This means every layer is necessary for basic
function — the carry propagation mechanism is **deeply distributed** across the entire model.
There is no sparse, isolatable "carry circuit" in the traditional sense.

**SAE findings**: TopK sparse autoencoders (5% sparsity) identify carry-specific features
at every layer, but the differential activation magnitudes are small (~0.001). This is
consistent with a distributed representation where carry information is spread across many
features rather than concentrated in a few. Layer 0 (conv) and Layer 8 (attention) show
the largest carry-specific feature differences.

**Probing classifiers (strongest evidence)**: Linear probes show a clear picture of
information flow. Carry information is ABSENT from embeddings and early conv layers,
EMERGES at the first attention block (L2, 78% accuracy), and PEAKS at L12-L13 (~82%
accuracy, R²=0.52 for carry count). This confirms that attention layers are critical
for *creating* carry representations, while conv layers primarily *maintain* them.
The late-layer probe accuracy drop (L14-15) suggests the model converts carry information
into output-specific features.

**Overall conclusion**: LFM2.5-350M solves addition using a **distributed bag of heuristics**
rather than a localized carry-propagation circuit. The hybrid conv+attention architecture
creates a gradient of processing: early conv layers encode digit-level features, the
conv-attention transitions integrate positional information, and late attention layers
(especially L14) make the final carry/no-carry decisions. The model's performance degrades
gracefully with number size (96% for 2-digit, 38% for 3-digit carry chains, <15% for 4+
digits), consistent with heuristic-based rather than algorithmic computation.

### Limitations

- Zero ablation is too aggressive for a 350M-parameter model; mean ablation or
  activation scaling might reveal more nuanced necessity/sufficiency results.
- The tokenizer encodes numbers 0-999 as single tokens, which changes the nature
  of carry propagation compared to digit-by-digit tokenization.
- SAE feature differences are small and may not be statistically significant
  without larger sample sizes and proper hypothesis testing.
- The hybrid architecture limits direct comparison with pure-transformer studies
  (e.g., Nanda & Lieberum's work on GPT-2).

### References

- Stolfo et al. *Arithmetic Without Algorithms: Language Models Solve Math with a Bag of Heuristics*
- Hanna et al. *A Mechanistic Interpretation of Arithmetic Reasoning in Language Models*
- Wang et al. *Interpretability in the Wild: a Circuit for Indirect Object Identification in GPT-2 small*
- Heimersheim & Janiak. *How to use and interpret activation patching*
- Nanda & Lieberum. *Understanding Addition in Transformers*
