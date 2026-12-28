# ML Maths & Pipelines

**Can you derive a model, implement it from a blank page and tell when it fails?** Use these notes as a course for a first pass and a reference when a particular model or proof needs another look.

[Study order and progress](ROADMAP.md) · [Independent problems](exercises/README.md) · [Blank notebook practice](tools/PRACTICE.md) · [Model projects](projects/README.md) · [Proof audit](audit/README.md)

## Start with three deliveries

1. [Choose the prediction target](01_types_of_learning/README.md). Explain why imitating a driver and planning a route require different evidence.
2. [Fit a line by hand](02_core_math_prerequisites/README.md#from-three-trips-to-a-matrix). Derive the two components of the gradient and explain how the signed errors can sum to zero while the slope still changes.
3. [Rebuild linear regression](03_supervised_learning/notebooks/01_linear_regression.ipynb). Reproduce the three-trip calculation, then fit on more data. Use the [comparison lab](12_ml_pipeline_concepts/notebooks/40_model_comparison.ipynb) to decide how you will evaluate a change.
4. [Design prediction intervals](projects/01_delivery/README.md). Keep the point forecast fixed. Derive a likelihood and test whether longer trips need wider intervals. A week later, solve the [fragile sensor problem](exercises/README.md#02-a-fragile-sensor) without looking up the derivation.

## How to study a topic

- **Understand.** Read the question in the note and draw the data flow. Identify which inputs and labels exist at prediction time.
- **Derive.** Close the note. Write the objective, shapes, units and assumptions. Use the lecture for the step you could not justify. Module 04 combines both roles in one file.
- **Implement.** Generate a [blank attempt](tools/PRACTICE.md). Test one hand-computed example, one boundary and one deliberate mistake before comparing with the worked code.
- **Revise.** Reconstruct the argument from a changed example after a delay. Record the first point of failure in the [study tracker](ROADMAP.md#track-your-evidence).
- **Extend.** Change one assumption. Define a control and an outcome that would favor the simpler model before seeing test results.

The collection includes 518 note and notebook pairs, 451 separate lectures, 16 revision guides and two project notebooks. Depth varies by topic. A [loss identity](06_deep_learning/notebooks/03_loss_functions.ipynb), a [memory mechanism](06_deep_learning/notebooks/55_mamba.ipynb), a [fitted classifier](projects/02_digits/compression.ipynb) and a [monitoring simulation](17_mlops_engineering/notebooks/09_monitoring.ipynb) answer different questions. Use each result within the scope of its data and checks.

## Module index

Page references follow the syllabus labels in the module guides. The last column gives a problem to attempt with the worked solution closed.

| # | Module | Pages | Pairs | Independent problem |
|---|---|---|---:|---|
| 01 | [Types of Learning](01_types_of_learning/README.md) | p. 1 | Overview | [One route log, three questions](exercises/README.md#01-one-route-log-three-questions) |
| 02 | [Core Mathematical Prerequisites](02_core_math_prerequisites/README.md) | p. 1 | 11 | [A fragile sensor](exercises/README.md#02-a-fragile-sensor) |
| 03 | [Supervised Learning Algorithms](03_supervised_learning/README.md) | pp. 1–2 | 43 | [A sparse solver from residuals](exercises/README.md#03-a-sparse-solver-from-residuals) |
| 04 | [Unsupervised Learning Algorithms](04_unsupervised_learning/README.md) | pp. 2–3 | 56 | [Two stable clusterings](exercises/README.md#04-two-stable-clusterings) |
| 05 | [Reinforcement Learning](05_reinforcement_learning/README.md) | pp. 3–4 | 41 | [What the logs cannot identify](exercises/README.md#05-what-the-logs-cannot-identify) |
| 06 | [Deep Learning](06_deep_learning/README.md) | pp. 4–8 | 68 | [Memory beyond the training length](exercises/README.md#06-memory-beyond-the-training-length) |
| 07 | [Natural Language Processing](07_nlp/README.md) | pp. 8–9 | 59 | [A causal model under intervention](exercises/README.md#07-a-causal-model-under-intervention) |
| 08 | [Computer Vision](08_computer_vision/README.md) | pp. 9–10 | 38 | [Split one ray segment](exercises/README.md#08-split-one-ray-segment) |
| 09 | [Time Series & Forecasting](09_time_series/README.md) | pp. 10–11 | 49 | [One forecast or twelve updates](exercises/README.md#09-one-forecast-or-twelve-updates) |
| 10 | [Graph Machine Learning](10_graph_ml/README.md) | pp. 11–12 | 28 | [Hidden edges in a walk](exercises/README.md#10-hidden-edges-in-a-walk) |
| 11 | [Probabilistic & Bayesian ML](11_probabilistic_bayesian_ml/README.md) | pp. 12–13 | 30 | [Which moments survive](exercises/README.md#11-which-moments-survive) |
| 12 | [ML Pipeline Concepts](12_ml_pipeline_concepts/README.md) | pp. 13–24 | 49 | [New customers versus new rows](exercises/README.md#12-new-customers-versus-new-rows) |
| 13 | [Specialized & Advanced Topics](13_specialized_advanced_topics/README.md) | pp. 24–25 | 13 | [When transfer hurts](exercises/README.md#13-when-transfer-hurts) |
| 14 | [Generative AI Engineering](14_generative_ai_engineering/README.md) | pp. 25–27 | 9 | [Retrieval or unsupported generation](exercises/README.md#14-retrieval-or-unsupported-generation) |
| 15 | [LLM Engineering](15_llm_engineering/README.md) | pp. 27–29 | 8 | [The price of a rank constraint](exercises/README.md#15-the-price-of-a-rank-constraint) |
| 16 | [Model Compression, Efficiency & Deployment](16_model_compression_deployment/README.md) | pp. 29–30 | 4 | [Small weights, slow inference](exercises/README.md#16-small-weights-slow-inference) |
| 17 | [MLOps Engineering](17_mlops_engineering/README.md) | pp. 30–33 | 12 | [Rollback with delayed outcomes](exercises/README.md#17-rollback-with-delayed-outcomes) |

## Run the material

The two opening guides and all 11 Module 02 labs use only the Python standard library for their calculations. From the project root, try these commands with Python 3.11 or later.

```sh
python tools/check.py --run "02*/notebooks/*.ipynb"
python tools/practice.py 03 01
```

The second command creates `practice/03_01_linear_regression.ipynb` and refuses to overwrite an existing attempt. To use JupyterLab and the core numerical packages, create an environment. The following commands use PowerShell on Windows.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m jupyter lab
```

On macOS or Linux use `.venv/bin/python` in place of `.\.venv\Scripts\python.exe`. For specialized notebooks, install [requirements-labs.txt](requirements-labs.txt) in the same environment. It includes the core packages. Some sections demonstrate optional libraries if available.

## Check your work

Run these commands with the Python interpreter from your environment. The first three checks use the standard library. The last command executes trusted lesson code, including the project notebooks, and needs the additional lab dependencies.

```sh
python tools/check.py
python tools/check_products.py
python tools/practice.py --check
python tools/check.py --run
```

[The checker](tools/check.py) checks local inline links, note and notebook pairing, audit coverage and Python syntax. With `--run` it executes cells in order in a fresh namespace per notebook, skips installation magics and leaves saved outputs untouched. It uses one Python process. The [matrix checker](tools/check_products.py) recomputes explicitly displayed numeric products with exact fractions. These checks do not verify remote links, Jupyter rendering or the validity of every proof. See the [authoring guide](TEMPLATE.md) for the independent checks to add when writing a lesson.

## AI and machine learning resources

- [Artificial Intelligence: A Modern Approach](https://aima.cs.berkeley.edu/) — Chapters 19–22 connect learning from examples, probabilistic models, neural networks and reinforcement learning.
- [CS229 course archive](https://github.com/maxim5/cs229-2018-autumn) — Pair the Stanford lecture notes with the corresponding problem sets for extra practice.
- [Dive into Deep Learning](https://d2l.ai/) — Start with the linear regression implementation, then try the chapters on attention and transformers.

## Conventions

Observations are rows of $\mathbf X\in\mathbb R^{n\times d}$. Parameters such as $\mathbf w$ are columns unless a lesson specifies another convention. Scalar symbols are lowercase and random variables such as $Y$ are uppercase. A hat indicates an estimate. $\hat R_n$ is the sample risk and $R$ the population risk.

Write down the reduction before differentiating. With residuals $\mathbf R\in\mathbb R^{n\times k}$, half the mean squared row norm is $\|\mathbf R\|_F^2/(2n)$ and elementwise MSE is $\|\mathbf R\|_F^2/(nk)$. They agree when $k=2$, which can hide a bug. Check a different output width as well.

Fit data-dependent transformations inside each training fold, choose settings using validation data and reserve the test set for a locked comparison. Use group or time splits when the prediction setting calls for them.
