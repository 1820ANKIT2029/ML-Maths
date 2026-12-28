# Module 15: LLM Engineering

**PDF reference** pp. 27–29 · **8 topics** · **111 concept entries** · [Revision guide and notation](REVISION.md)

[Independent problem · The price of a rank constraint](../exercises/README.md#15-the-price-of-a-rank-constraint) · [Create a blank notebook](../tools/PRACTICE.md) · [Proof audit](../audit/15.md)

How does a sequence of tokens become a prediction, a training signal and eventually a response delivered under a deadline? This module follows that path from a single attention head to an operating service. The original lessons and exercises follow the derivation-first approach of [Stanford CS229](https://github.com/maxim5/cs229-2018-autumn).

## How to study

1. **Read the note.** Trace the diagram and predict each matrix shape. Work out the highlighted row–column product before reading its interpretation.
2. **Work through the lecture.** Follow the second derivation, apply it to the engineering case and attempt the two review problems before expanding the solutions.
3. **Open the notebook in Colab.** Use a Python CPU runtime and start from the first cell. Each problem set includes its own data, hand calculation, numerical checks, experiment, plot and extension. All notebooks are saved without outputs.

The syllabus groups the material into eight numbered topics. Each has its own note, lecture and notebook. The concept tables include the named methods and use representative entries to complete the specified counts.

## Suggested study routes

- **Model building** — [Architecture](notes/01_architecture.md) → [Training](notes/02_training.md) → [Adaptation](notes/03_adaptation.md). Follow a token through masked attention, the training objective and low-rank updates.
- **Serving a model** — [Inference](notes/04_inference.md) → [Serving](notes/05_serving.md) → [Optimization](notes/06_optimization.md). Derive cache size before comparing scheduling and quantization strategies.
- **Release review** — [Evaluation](notes/07_evaluation.md) → [Security](notes/08_security.md). Separate quality trade-offs from permissions that must hold for every action.

## Lab scope

The notebooks use NumPy and Matplotlib with small local examples. No downloads, model weights, API keys or GPU are required. A toy language model illustrates masking and gradient aggregation. Local simulators illustrate queueing and memory allocation. The quantization lab estimates packed bytes, and the security lab uses fictional policy fixtures. Deployment performance and production controls need separate verification in their target environment.

## Further study

- [LLM Visualization](https://bbycroft.net/llm) — Trace a token through attention and the output layer to see how the model scores possible next tokens.
- [Stanford CS336 — Language Modeling from Scratch](https://stanford-cs336.github.io/spring2025/) — Follow the assignments from building a tokenizer and training a transformer to evaluating the model.

## Syllabus Checklist

### 1–2. Architecture & Training Fundamentals

- [x] 1. Architecture (14 items: Tokenization to Long-context) · [Note](notes/01_architecture.md) · [Lecture](lectures/01_architecture.md) · [Notebook](notebooks/01_architecture.ipynb)
- [x] 2. Training (14 items: CLM, Data Prep, Distributed, FP16/BF16, Checkpointing) · [Note](notes/02_training.md) · [Lecture](lectures/02_training.md) · [Notebook](notebooks/02_training.ipynb)

### 3–4. Adaptation/Fine-tuning & Inference Engineering

- [x] 3. Adaptation & Fine-tuning (16 items: SFT, PEFT, LoRA/QLoRA, RLHF, PPO, DPO) · [Note](notes/03_adaptation.md) · [Lecture](lectures/03_adaptation.md) · [Notebook](notebooks/03_adaptation.ipynb)
- [x] 4. Inference Engineering (15 items: Prefill/Decode, TTFT/TPOT, PagedAttention, Speculative Decoding) · [Note](notes/04_inference.md) · [Lecture](lectures/04_inference.md) · [Notebook](notebooks/04_inference.ipynb)

### 5–8. Serving, Optimization, Eval & Security

- [x] 5. Serving & Deployment (15 items) · [Note](notes/05_serving.md) · [Lecture](lectures/05_serving.md) · [Notebook](notebooks/05_serving.ipynb)
- [x] 6. Optimization (14 items) · [Note](notes/06_optimization.md) · [Lecture](lectures/06_optimization.md) · [Notebook](notebooks/06_optimization.ipynb)
- [x] 7. Evaluation & Reliability (13 items) · [Note](notes/07_evaluation.md) · [Lecture](lectures/07_evaluation.md) · [Notebook](notebooks/07_evaluation.ipynb)
- [x] 8. Security (10 items) · [Note](notes/08_security.md) · [Lecture](lectures/08_security.md) · [Notebook](notebooks/08_security.ipynb)
