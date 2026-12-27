# ML Maths & Pipelines — Complete Reference

Rigorous, derivation-first notes and executable Jupyter notebooks covering the entire 33-page Machine Learning syllabus — from core mathematics and classical algorithms to deep learning, LLMs, RAG, model compression, and MLOps.

Every completed topic follows the unified standard in [TEMPLATE.md](TEMPLATE.md):
1. **Formal Problem & Mathematical Pipeline Specification** (spaces, operators, leak-free composition $f_\theta \circ \phi_m \circ \cdots \circ \phi_1$)
2. **Definitions, Theorems & Complete Derivations**
3. **Hand-Worked Numerical Example** (every number verified in Python)
4. **From-Scratch Implementation** (NumPy / pure Python math matching the equations line-for-line)
5. **Leak-Free Production ML Pipeline** (`scikit-learn` `Pipeline` / `ColumnTransformer` / PyTorch where appropriate)
6. **Diagnostics, Assumptions, Complexity & Failure Modes**

## Setup

```bash
python -m venv .venv
.venv\Scripts\activate      # Windows
pip install -r requirements.txt
jupyter lab
```

> You can start Modules 01 and 02 before installing packages. Module 02 includes a Python standard library check for both worked examples. The first notebook in Module 03 revisits the same three deliveries with NumPy.

## Repository Structure

| # | Module | PDF Pages | Status |
|---|---|---|---|
| 01 | [Types of Learning](01_types_of_learning/README.md) | p. 1 | Completed |
| 02 | [Core Mathematical Prerequisites](02_core_math_prerequisites/README.md) | p. 1 | Completed |
| 03 | [Supervised Learning Algorithms](03_supervised_learning/README.md) | pp. 1–2 | Completed |
| 04 | [Unsupervised Learning Algorithms](04_unsupervised_learning/README.md) | pp. 2–3 | Completed |
| 05 | [Reinforcement Learning](05_reinforcement_learning/README.md) | pp. 3–4 | Completed |
| 06 | [Deep Learning](06_deep_learning/README.md) | pp. 4–8 | Completed |
| 07 | [Natural Language Processing](07_nlp/README.md) | pp. 8–9 | Completed |
| 08 | [Computer Vision](08_computer_vision/README.md) | pp. 9–10 | Completed |
| 09 | [Time Series & Forecasting](09_time_series/README.md) | pp. 10–11 | Completed |
| 10 | [Graph Machine Learning](10_graph_ml/README.md) | pp. 11–12 | Completed |
| 11 | [Probabilistic & Bayesian ML](11_probabilistic_bayesian_ml/README.md) | pp. 12–13 | Completed |
| 12 | [ML Pipeline Concepts](12_ml_pipeline_concepts/README.md) | pp. 13–24 | Completed |
| 13 | [Specialized & Advanced Topics](13_specialized_advanced_topics/README.md) | pp. 24–25 | Completed |
| 14 | [Generative AI Engineering](14_generative_ai_engineering/README.md) | pp. 25–27 | Completed |
| 15 | [LLM Engineering](15_llm_engineering/README.md) | pp. 27–29 | Completed |
| 16 | [Model Compression, Efficiency & Deployment](16_model_compression_deployment/README.md) | pp. 29–30 | Completed |
| 17 | [MLOps Engineering](17_mlops_engineering/README.md) | pp. 30–33 | Completed |

See [ROADMAP.md](ROADMAP.md) for the complete topic-by-topic progress tracker across all 33 pages.

## AI and machine learning resources

- [Artificial Intelligence: A Modern Approach](https://aima.cs.berkeley.edu/) — Chapters 19–22 connect learning from examples, probabilistic models, neural networks and reinforcement learning.
- [CS229 course archive](https://github.com/maxim5/cs229-2018-autumn) — Pair the Stanford lecture notes with the corresponding problem sets for extra practice.
- [Dive into Deep Learning](https://d2l.ai/) — Start with the linear regression implementation, then try the chapters on attention and transformers.

## Conventions

- Scalars: lowercase italic ($x, y, \lambda, \eta$)
- Column vectors: lowercase bold ($\mathbf{x}, \mathbf{w}, \boldsymbol{\theta}$)
- Matrices / tensors: uppercase bold ($\mathbf{X} \in \mathbb{R}^{n \times d}, \boldsymbol{\Sigma}$)
- Random variables: uppercase italic ($X, Y, Z$)
- Datasets: $\mathcal{D} = \{(\mathbf{x}_i, y_i)\}_{i=1}^n$, split into $\mathcal{D}_{\text{train}}, \mathcal{D}_{\text{val}}, \mathcal{D}_{\text{test}}$
- Empirical vs. population risk: $\hat{R}_n(h)$ vs. $R(h)$
- Pipeline transforms fitted **strictly** on $\mathcal{D}_{\text{train}}$ (or fold $\mathcal{D}_{\text{train}}^{(k)}$) are denoted $\hat{\phi}_{\text{train}}$
