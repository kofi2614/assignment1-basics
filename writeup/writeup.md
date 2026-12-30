# CS336 Assignment 1 — Building a Transformer LM

[Spring 2026 handout · v26.0.3](../cs336_assignment1_basics.pdf) · [2. Tokenizer](#tokenizer) · [3. Architecture](#architecture) · [4. Training](#training) · [7. Experiments](#experiments)

Replace each **…** with your answer, result, or figure. Page links open the full prompts. Section numbers follow the handout.

<a id="tokenizer"></a>

## 2. Byte-Pair Encoding (BPE) Tokenizer

### 2.1 The Unicode Standard

#### Understanding Unicode (`unicode1`)

[pp. 3–4](../cs336_assignment1_basics.pdf#page=3) · 1 point

**(a)** What Unicode character does `chr(0)` return?

**Answer** `chr(0)` returns the Unicode null character (`U+0000`, also called NUL).

**(b)** How does the character’s `__repr__()` representation differ from what `print()` displays?

**Answer** `print(repr(chr(0)))` displays `'\x00'` including the quotes, while `print(chr(0))` writes the actual NUL character followed by a newline.

**(c)** What happens when this character occurs in the middle of text, as in `"this is a test" + chr(0) + "string"`?

**Answer** Python prints all 21 characters of `'this is a test\x00string'`, but most terminals show only `this is a teststring` because the NUL is invisible.

### 2.2 Unicode encodings

#### UTF-8 and byte sequences (`unicode2`)

[pp. 4–5](../cs336_assignment1_basics.pdf#page=4) · 3 points

**(a)** Why might you prefer UTF-8 over UTF-16 or UTF-32 for training a byte-level tokenizer?

**Answer** UTF-8 uses one byte for each ASCII character, compared with two in UTF-16 and four in UTF-32, so a byte-level tokenizer processes fewer input bytes on ASCII-heavy text. UTF-8 also avoids the choice between big-endian and little-endian byte order that UTF-16 and UTF-32 require.

**(b)** The handout’s `decode_utf8_bytes_to_str_wrong` decodes each byte separately as UTF-8 and joins the results. Give an input byte string that makes it fail and explain why.

**Input bytes** `b'\xc3\xa9'` (the UTF-8 encoding of `é`).

**Explanation** The decoder raises `UnicodeDecodeError` on `0xC3` because it tries to decode that byte before reading the required continuation byte `0xA9`.

**(c)** Give a two-byte sequence that cannot decode to any Unicode characters in UTF-8. Why is it invalid?

**Byte sequence** `b'\xff\xff'`

**Explanation** UTF-8 forbids `0xFF` anywhere in an encoded character, so neither byte can be part of a valid sequence.

### 2.5 BPE training experiments

#### BPE training on TinyStories (`train_bpe_tinystories`)

[pp. 9–10](../cs336_assignment1_basics.pdf#page=9) · 2 points

**(a)** Train on TinyStories with at most 10,000 vocabulary entries including `<|endoftext|>`. Save the vocabulary and merges. What were the elapsed time and peak memory use during training? What is the longest token in the saved vocabulary, and does it make sense?

*Budget* · CPU only, at most 30 minutes and 30 GB of RAM.

**Answer (1–2 sentences)** …

**(b)** Profile training. Which part takes the most time?

**Answer (1–2 sentences)** …

#### BPE training on OpenWebText (`train_bpe_expts_owt`)

[p. 10](../cs336_assignment1_basics.pdf#page=10) · 2 points

**(a)** Train on OpenWebText with at most 32,000 vocabulary entries and save the vocabulary and merges. What is the longest token, and does it make sense?

*Budget* · CPU only, at most 12 hours and 100 GB of RAM.

**Answer (1–2 sentences)** …

**(b)** How do the TinyStories and OpenWebText tokenizers compare?

**Answer (1–2 sentences)** …

### 2.7 Tokenizer experiments

#### Compare the tokenizers (`tokenizer_experiments`)

[pp. 12–13](../cs336_assignment1_basics.pdf#page=12) · 4 points

**(a)** Sample 10 documents from each dataset. Encode them with the matching tokenizer. What compression ratio does each tokenizer achieve?

| Dataset | Vocabulary size | Bytes | Tokens | Bytes per token |
|---|---:|---:|---:|---:|
| TinyStories | 10,000 | … | … | … |
| OpenWebText | 32,000 | … | … | … |

**Answer (1–2 sentences)** …

**(b)** Encode the same OpenWebText sample with the TinyStories tokenizer. How does the compression ratio or tokenization change?

**Answer (1–2 sentences)** …

**(c)** Estimate tokenizer throughput in bytes per second. How long would it take to tokenize the 825 GB Pile dataset?

**Answer (1–2 sentences)** …

**(d)** Encode the training and development splits of both datasets with their respective tokenizers. Why is NumPy’s `uint16` suitable for storing the IDs?

**Answer (1–2 sentences)** …

<a id="architecture"></a>

## 3. Transformer language model architecture

### 3.5 The full Transformer LM

#### Transformer LM resource accounting (`transformer_accounting`)

[pp. 27–28](../cs336_assignment1_basics.pdf#page=27) · 5 points

Use the assignment architecture with these GPT-2 XL dimensions.

| Vocabulary | Context | Layers | `d_model` | Heads | `d_ff` |
|---:|---:|---:|---:|---:|---:|
| 50,257 | 1,024 | 48 | 1,600 | 25 | 4,288 |

**(a)** How many trainable parameters does this model have? How much memory does loading only those parameters in single precision require?

**Answer (1–2 sentences)** …

**(b)** List and describe every matrix multiplication in a forward pass over one full context. How many FLOPs do they require in total? Add rows for each operation.

| Matrix multiplication and purpose | Operand shapes | Repetitions | Total FLOPs |
|---|---|---:|---:|
| … | … | … | … |
| **Full forward pass** | | | … |

**(c)** Which parts of the model account for the most FLOPs?

**Answer (1–2 sentences)** …

**(d)** Repeat the analysis for the three smaller GPT-2 configurations. Give each component’s share of forward FLOPs. How do those shares change as the model grows?

| Model | Layers | `d_model` | Heads | Parameters | FP32 memory | Forward FLOPs |
|---|---:|---:|---:|---:|---:|---:|
| Small | 12 | 768 | 12 | … | … | … |
| Medium | 24 | 1,024 | 16 | … | … | … |
| Large | 36 | 1,280 | 20 | … | … | … |
| XL | 48 | 1,600 | 25 | … | … | … |

| Component | Small (%) | Medium (%) | Large (%) | XL (%) |
|---|---:|---:|---:|---:|
| Attention projections | … | … | … | … |
| Attention scores and value aggregation | … | … | … | … |
| Feed-forward network | … | … | … | … |
| Vocabulary projection | … | … | … | … |

**Trend (1–2 sentences)** …

**(e)** Increase the GPT-2 XL context from 1,024 to 16,384 tokens. How do the total forward FLOPs and the components’ relative contributions change?

**Answer (1–2 sentences)** …

<a id="training"></a>

## 4. Training a Transformer LM

### 4.2 The SGD optimizer

#### Learning rate in the toy SGD example (`learning_rate_tuning`)

[pp. 30–31](../cs336_assignment1_basics.pdf#page=30) · 1 point

Run the example on pp. 30–31 for 10 iterations at each of `1e1`, `1e2`, and `1e3`. Compared with the original learning rate of 1, does the loss decrease faster, decrease slower, or diverge at each rate?

**Answer (1–2 sentences)** …

### 4.3 AdamW

#### AdamW resource accounting (`adamw_accounting`)

[pp. 32–33](../cs336_assignment1_basics.pdf#page=32) · 2 points

Assume `float32` throughout and `d_ff = 8 × d_model / 3`. Use `batch_size`, `vocab_size`, `context_length`, `num_layers`, `d_model`, and `num_heads`.

**(a)** What is the peak training memory? Derive each component and the total. For the activation term, use only the operations listed on pp. 32–33.

| Component | Memory expression in bytes |
|---|---|
| Parameters | … |
| Activations | … |
| Gradients | … |
| Optimizer state | … |
| **Peak total** | … |

**Activation breakdown** · Include the outputs of the block RMSNorms, Q/K/V projections, attention score calculation, softmax, weighted sum of values, output projection, three SwiGLU matrix multiplications, SiLU, element-wise product, final RMSNorm, output embedding, and cross-entropy.

**Work** …

**(b)** Substitute the GPT-2 XL dimensions into your expression from (a). Note whether you round `d_ff` to 4,288 or keep the ratio from (a). What are the numerical coefficients in `a × batch_size + b`? What is the largest integer batch size that fits in 80 GB?

**Expression with units** …

**Maximum batch size** …

**(c)** How many FLOPs does one AdamW update require?

**Expression and brief justification** …

**(d)** How many hours would GPT-2 XL training take on one H100? Assume 400,000 steps, batch size 1,024, peak throughput of 495 TFLOP/s, 50% model FLOPs utilization, and a backward pass that costs twice the forward pass.

**Hours and brief justification** …

<a id="experiments"></a>

## 7. Experiments

### 7.1 Experiment tracking

#### Experiment log (`experiment_log`)

[pp. 38–39](../cs336_assignment1_basics.pdf#page=38) · 3 points

Record every run in this section, including failed or divergent runs. Include training and validation loss curves against both gradient steps and elapsed time. Add rows or link a separate log.

**Experiment log** …

| Run ID | Dataset and change | Hyperparameters | Steps | Elapsed time | Final validation loss | Curves and notes |
|---|---|---|---:|---:|---:|---|
| … | … | … | … | … | … | … |

### 7.2 TinyStories

[Baseline settings, pp. 39–40](../cs336_assignment1_basics.pdf#page=39) · 10,000 tokens in the vocabulary, context length 256, `d_model = 512`, `d_ff = 1344`, RoPE theta 10,000, 4 layers, 16 heads, and about 327,680,000 training tokens.

**Baseline run** …

**Learning rate, warmup, AdamW coefficients, epsilon, and weight decay** …

#### Tune the learning rate (`learning_rate`)

[pp. 40–41](../cs336_assignment1_basics.pdf#page=40) · 3 points · 2 B200 hours

**(a)** Sweep learning rates. What strategy did you use? What final losses did you observe, and which runs diverged? Include learning curves for multiple rates and identify the model that met the TinyStories validation target of at most 1.45 loss per token.

*CPU or MPS alternative* · About 40 million training tokens and a target of at most 2.00 loss per token.

**Search strategy** …

| Learning rate | Final training loss | Final validation loss or divergence | Curve |
|---:|---:|---|---|
| … | … | … | … |
| … | … | … | … |
| … | … | … | … |

**Best checkpoint and validation loss** …

**(b)** How close is the best learning rate to the point where training diverges? How does increasing the rate affect convergence speed?

**Learning curves, including at least one divergent run** …

**Analysis** …

#### Vary the batch size (`batch_size_experiment`)

[p. 41](../cs336_assignment1_basics.pdf#page=41) · 1 point · 1 B200 hour

Vary the batch size from 1 to the GPU memory limit. Include several intermediate sizes, including 64 and 128 where possible. Retune the learning rate as needed. How does batch size affect training?

| Batch size | Learning rate | Final validation loss | Learning curve |
|---:|---:|---:|---|
| 1 | … | … | … |
| 64 | … | … | … |
| 128 | … | … | … |
| … | … | … | … |
| Largest that fits | … | … | … |

**Findings (a few sentences)** …

#### Generate TinyStories text (`generate`)

[p. 42](../cs336_assignment1_basics.pdf#page=42) · 1 point

Generate at least 256 new tokens unless the model emits `<|endoftext|>` first. How fluent is the sample? Which two or more factors affect its quality?

**Checkpoint, prompt, temperature, and top-p** …

**Generated text**

> …

**Fluency and contributing factors** …

### 7.3 Ablations and architecture changes

#### Remove RMSNorm (`layer_norm_ablation`)

[p. 42](../cs336_assignment1_basics.pdf#page=42) · 1 point · 0.5 B200 hours

Remove all RMSNorm layers and train again. What happens at the previous best learning rate? Can a lower learning rate restore stability?

**Curves without RMSNorm at the previous optimum and the best rate you found** …

**Impact of RMSNorm (a few sentences)** …

#### Compare post-norm and pre-norm (`pre_norm_ablation`)

[p. 43](../cs336_assignment1_basics.pdf#page=43) · 1 point · 0.5 B200 hours

Train a post-norm Transformer. How does its training behavior compare with the pre-norm baseline?

**Learning curves for both models** …

**Observations** …

#### Compare NoPE and RoPE (`no_pos_emb`)

[p. 43](../cs336_assignment1_basics.pdf#page=43) · 1 point · 0.5 B200 hours

Remove positional information entirely. How does the resulting NoPE model perform compared with the RoPE baseline?

**Learning curves for both models** …

**Observations** …

#### Compare SwiGLU and SiLU (`swiglu_ablation`)

[pp. 43–44](../cs336_assignment1_basics.pdf#page=43) · 1 point · 0.5 B200 hours

Replace the gated feed-forward network with an ungated SiLU network. Use `d_ff = 4 × d_model` for SiLU to approximately match the parameter counts. How does gating affect performance?

**Learning curves for both models** …

**Findings (a few sentences)** …

### 7.4 OpenWebText

#### Train and sample on OpenWebText (`main_experiment`)

[p. 45](../cs336_assignment1_basics.pdf#page=45) · 2 points · 2 B200 hours

Train on OpenWebText with the same Transformer architecture and number of iterations as TinyStories. Match the vocabulary size to your OpenWebText tokenizer. Retune the learning rate or batch size if needed.

**Training comparison** · How well does the model perform? How do its losses differ from TinyStories, and how should you interpret the difference?

**OpenWebText learning curve** …

**Loss comparison and interpretation** …

**Generation comparison** · Generate at least 256 new tokens unless the model emits `<|endoftext|>` first. How fluent is the text? Why might the output be worse with the same model and compute budget?

**Checkpoint, prompt, temperature, and top-p** …

**Generated text**

> …

**Fluency, contributing factors, and comparison with TinyStories** …

### 7.5 Your own modification and leaderboard

#### Improve validation loss under a time limit (`leaderboard`)

[pp. 45–46](../cs336_assignment1_basics.pdf#page=45) · 6 points · 10 B200 hours for experimentation · 45 minutes for the scored run

What did you change, and how low could you bring validation loss using only the supplied OpenWebText training data? Limit the scored run to 45 minutes on one B200. The handout expects a loss below 5.0.

**Changes and rationale** …

**Final validation loss and elapsed time** …

**Learning curve with elapsed time on the horizontal axis, showing a run under 45 minutes** …
