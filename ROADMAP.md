# A study plan for mathematical machine learning

[Module index and syllabus pages](README.md#module-index) · [Blank practice](tools/PRACTICE.md) · [Problems](exercises/README.md) · [Projects](projects/README.md)

Use the module index for breadth. For depth, follow one question from assumptions to a decision. The stages below give a starting order. Move on when you can produce the requested evidence without following a worked solution.

## Study order

| Stage | Study together | What to produce before moving on |
|---|---|---|
| 1. Define the task | [01 · Learning types](01_types_of_learning/README.md) and [02 · Prerequisites](02_core_math_prerequisites/README.md#study-path) | For the courier, specify a target and an information cutoff. Derive a gradient, check it numerically and explain an example where a stationary point fails. |
| 2. Fit and evaluate | [03 · Supervised learning](03_supervised_learning/README.md) and [12 · Pipelines](12_ml_pipeline_concepts/README.md) | Rebuild least squares, ridge and Lasso. Test optimality in the original objective. Compare on matched folds with training-only preprocessing. |
| 3. Explain uncertainty | [04 · Unsupervised learning](04_unsupervised_learning/README.md) and [11 · Bayesian ML](11_probabilistic_bayesian_ml/README.md) | Connect centered PCA to SVD. Reconstruct a posterior predictive probability and explain the limits of a coverage claim. Complete [Project 01](projects/01_delivery/README.md). |
| 4. Learn representations | [06 · Deep learning](06_deep_learning/README.md), [07 · NLP](07_nlp/README.md) and [08 · Vision](08_computer_vision/README.md) | Derive a backward pass. Train a small sequence model against a baseline. Write an intervention that detects future information and a rendering check that conserves mass. |
| 5. Change the data assumptions | [05 · RL](05_reinforcement_learning/README.md), [09 · Forecasting](09_time_series/README.md), [10 · Graphs](10_graph_ml/README.md) and [13 · Transfer](13_specialized_advanced_topics/README.md) | Choose an action, forecast origin or edge as the unit of evaluation. Explain what the training data cannot identify. Build one counterexample where a plausible split or transfer rule fails. |
| 6. Work under constraints | [14 · Generative AI](14_generative_ai_engineering/README.md), [15 · LLMs](15_llm_engineering/README.md), [16 · Deployment](16_model_compression_deployment/README.md) and [17 · MLOps](17_mlops_engineering/README.md) | Separate retrieval errors from unsupported answers. Compare ranks under a budget in [Project 02](projects/02_digits/README.md), measure the cost and specify how delayed feedback changes rollback decisions. |
| 7. Design a variant | [Reproduce a claim and extend it](projects/README.md#reproduce-a-claim-and-extend-it) | State a falsifiable prediction, change one assumption and compare against a matched control. Explain the outcome even if the baseline wins. |

## Track your evidence

Copy the rows you need into a study journal. The table tracks one independent problem per module. Duplicate a row for each extra topic. Record a date or a link to your own work in each column, leaving gaps visible. A module can have extensive material while you are still working on its first proof.

| Module | Problem | Explained | Derived | Implemented | Validated | Recalled | Extended |
|---|---|---|---|---|---|---|---|
| 01 [Types of Learning](01_types_of_learning/README.md) | [One route log, three questions](exercises/README.md#01-one-route-log-three-questions) | | | | | | |
| 02 [Core Mathematical Prerequisites](02_core_math_prerequisites/README.md) | [A fragile sensor](exercises/README.md#02-a-fragile-sensor) | | | | | | |
| 03 [Supervised Learning Algorithms](03_supervised_learning/README.md) | [A sparse solver from residuals](exercises/README.md#03-a-sparse-solver-from-residuals) | | | | | | |
| 04 [Unsupervised Learning Algorithms](04_unsupervised_learning/README.md) | [Two stable clusterings](exercises/README.md#04-two-stable-clusterings) | | | | | | |
| 05 [Reinforcement Learning](05_reinforcement_learning/README.md) | [What the logs cannot identify](exercises/README.md#05-what-the-logs-cannot-identify) | | | | | | |
| 06 [Deep Learning](06_deep_learning/README.md) | [Memory beyond the training length](exercises/README.md#06-memory-beyond-the-training-length) | | | | | | |
| 07 [Natural Language Processing](07_nlp/README.md) | [A causal model under intervention](exercises/README.md#07-a-causal-model-under-intervention) | | | | | | |
| 08 [Computer Vision](08_computer_vision/README.md) | [Split one ray segment](exercises/README.md#08-split-one-ray-segment) | | | | | | |
| 09 [Time Series & Forecasting](09_time_series/README.md) | [One forecast or twelve updates](exercises/README.md#09-one-forecast-or-twelve-updates) | | | | | | |
| 10 [Graph Machine Learning](10_graph_ml/README.md) | [Hidden edges in a walk](exercises/README.md#10-hidden-edges-in-a-walk) | | | | | | |
| 11 [Probabilistic & Bayesian ML](11_probabilistic_bayesian_ml/README.md) | [Which moments survive](exercises/README.md#11-which-moments-survive) | | | | | | |
| 12 [ML Pipeline Concepts](12_ml_pipeline_concepts/README.md) | [New customers versus new rows](exercises/README.md#12-new-customers-versus-new-rows) | | | | | | |
| 13 [Specialized & Advanced Topics](13_specialized_advanced_topics/README.md) | [When transfer hurts](exercises/README.md#13-when-transfer-hurts) | | | | | | |
| 14 [Generative AI Engineering](14_generative_ai_engineering/README.md) | [Retrieval or unsupported generation](exercises/README.md#14-retrieval-or-unsupported-generation) | | | | | | |
| 15 [LLM Engineering](15_llm_engineering/README.md) | [The price of a rank constraint](exercises/README.md#15-the-price-of-a-rank-constraint) | | | | | | |
| 16 [Model Compression, Efficiency & Deployment](16_model_compression_deployment/README.md) | [Small weights, slow inference](exercises/README.md#16-small-weights-slow-inference) | | | | | | |
| 17 [MLOps Engineering](17_mlops_engineering/README.md) | [Rollback with delayed outcomes](exercises/README.md#17-rollback-with-delayed-outcomes) | | | | | | |

## What counts as evidence?

1. **Explained** — Give a new example, the observation unit, the assumptions and one way they could fail.
2. **Derived** — Reconstruct the hard step without help. For a system, state an invariant and show why the procedure preserves it.
3. **Implemented** — Write the essential operation in a blank file. Use a library as an independent reference where appropriate.
4. **Validated** — Test a boundary, an independent answer and a deliberate error. For fitted models, add a fair baseline and a held-out comparison.
5. **Recalled** — After a day and again a week later, solve a changed version without looking at the previous answer. Record where the reasoning stalled.
6. **Extended** — Modify one assumption. Predict an effect in advance and keep a result that challenges your explanation.

At the end of the month, mix two topics. For example, derive how a singular direction limits adapter rank, then test whether the conclusion survives a change in the input covariance. Use the [delayed recall prompts](exercises/README.md#delayed-recall) to choose the next pair.
