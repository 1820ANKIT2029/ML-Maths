# Module 16: Model Compression, Efficiency & Deployment

**PDF reference** pp. 29–30 · **4 topics** · **28 concept entries** · [Revision guide and notation](REVISION.md)

[Independent problem · Small weights, slow inference](../exercises/README.md#16-small-weights-slow-inference) · [Create a blank notebook](../tools/PRACTICE.md) · [Proof audit](../audit/16.md)

A model can fit on a device and still miss its deadline. How do you decide whether to shrink the weights, change the architecture, rewrite the graph or move the work to another processor? These original lessons follow the derivation and problem-set approach of [Stanford CS229](https://github.com/maxim5/cs229-2018-autumn).

## How to study

1. **Read the note.** Trace the diagram, identify the dimensions and work out the highlighted row–column product before checking the answer.
2. **Work through the lecture.** Derive the cost or error bound, explain its assumptions and attempt the three review problems.
3. **Open the notebook in Google Colab.** Use a Python CPU runtime and start at the first cell. Predict the result, inspect the calculation checks and plots, then change one assumption.

## What each experiment tells you

| Decision | Experiment | Evidence to collect |
|---|---|---|
| [Which weights can we remove?](notes/01_model_compression.md) | Compress and distill a digit classifier | Validation accuracy at a fixed weight budget |
| [Which operations can we redesign?](notes/02_efficient_architectures.md) | Factorize a spatial kernel channel by channel | Output error versus multiply–accumulates |
| [Can we simplify the graph?](notes/03_inference_optimization.md) | Fold normalization, export arrays and reload them | Logit agreement, decision changes and CPU timings |
| [Where is the bottleneck?](notes/04_hardware_acceleration.md) | Count tile traffic and model offloading | Arithmetic intensity, time bounds and transfer break-even |

## Scope

Each numbered topic has a note, a lecture and a standalone notebook. The compression lesson follows the seven named groups, including PTQ and QAT together. The remaining concept tables use representative methods to match the counts in the repository checklist.

The labs use NumPy, Matplotlib and scikit-learn with synthetic inputs or the bundled digits data. No API keys, model downloads or GPU are required. Notebooks are saved without outputs. Packed weight sizes and accelerator ceilings are analytical estimates. The inference notebook measures CPU time only when you run it. Use the intended deployment runtime to verify latency, peak memory and quality before making a hardware decision.

## Further study

- [Aman’s AI primers](https://aman.ai/) — Open **Model Compression** under **On-Device AI** to compare quantization, pruning and distillation.
- [Introduction to ONNX](https://onnx.ai/onnx/intro/) — Trace the inputs, operators and outputs of an exported graph. Does it produce the same scores as the original model?

## Syllabus Checklist

### 1–4. Compression, Architectures, Optimization & Hardware

- [x] 1. Model Compression (7: Pruning, PTQ/QAT, Formats, KD, SVD, Weight Sharing, NAS) · [Note](notes/01_model_compression.md) · [Lecture](lectures/01_model_compression.md) · [Notebook](notebooks/01_model_compression.ipynb)
- [x] 2. Efficient Architectures (6) · [Note](notes/02_efficient_architectures.md) · [Lecture](lectures/02_efficient_architectures.md) · [Notebook](notebooks/02_efficient_architectures.ipynb)
- [x] 3. Inference Optimization (9) · [Note](notes/03_inference_optimization.md) · [Lecture](lectures/03_inference_optimization.md) · [Notebook](notebooks/03_inference_optimization.ipynb)
- [x] 4. Hardware Acceleration (6) · [Note](notes/04_hardware_acceleration.md) · [Lecture](lectures/04_hardware_acceleration.md) · [Notebook](notebooks/04_hardware_acceleration.ipynb)
