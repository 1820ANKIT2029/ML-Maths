# Module 17: MLOps Engineering

**PDF reference** pp. 30–33 · **12 topics** · **161 concept entries** · [Revision guide and worked release case](REVISION.md)

[Independent problem · Rollback with delayed outcomes](../exercises/README.md#17-rollback-with-delayed-outcomes) · [Create a blank notebook](../tools/PRACTICE.md) · [Proof audit](../audit/17.md)

A model wins an offline experiment. Which evidence justifies deploying it, and how would you know when to roll it back? These original lessons use the derivation and problem-set approach of [Stanford CS229](https://github.com/maxim5/cs229-2018-autumn) to connect model quality with operating decisions.

## How to study

1. **Note** — Read the motivating question and follow the data flow. Use the symbol table to predict each matrix shape. Calculate the highlighted row–column product before reading the explanation.
2. **Lecture** — Reproduce the derivation, identify its assumptions and work through the engineering case. Try the three review questions before opening their solutions.
3. **Notebook** — Open the individual file in a Python CPU runtime in Google Colab. Each problem set includes data, numerical checks, an experiment, a plot and an extension. All notebooks are saved without outputs.

## Suggested paths

| Goal | Study sequence |
|---|---|
| Make a training run reproducible | [Decision costs](notes/01_mlops_foundations.md) → [Experiments](notes/02_experiment_management.md) → [Historical features](notes/03_data_feature_pipelines.md) → [Orchestration](notes/04_pipeline_orchestration.md) |
| Promote a model safely | [Training infrastructure](notes/05_training_infrastructure.md) → [Registry](notes/06_registry_governance.md) → [Serving](notes/07_deployment_serving.md) → [CI/CD/CT](notes/08_ci_cd_ct.md) |
| Diagnose an incident | [Monitoring](notes/09_monitoring.md) → [Reliability](notes/10_reliability_sre.md) → [Kubernetes](notes/11_cloud_kubernetes.md) |
| Operate a generative assistant | [GenAI evaluation](../14_generative_ai_engineering/notes/08_generative_evaluation.md) → [LLMOps](notes/12_llmops.md) → [Release controls](notes/08_ci_cd_ct.md) |

## Lab scope

The checklist gives a count for each of the twelve main topics. Each has its own note, lecture and notebook. The numbered tables use representative concepts to match those counts. The labs use NumPy, Matplotlib and scikit-learn with synthetic inputs or small local records. No cloud account, cluster, API key, model download or live deployment is needed.

The orchestration, registry, delivery, scaling and LLMOps exercises simulate decisions locally. They teach how to reason about dependencies, permissions, costs and failure conditions. Actual deployment behavior depends on the configured services and workload.

## Further study

- [Learn PyTorch for Deep Learning](https://www.learnpytorch.io/) — Use Lesson 07 on experiment tracking to decide which settings and metrics to record for each run.
- [Full Stack Deep Learning](https://fullstackdeeplearning.com/course/2022/) — Try the deployment and monitoring labs (7 and 8) in the 2022 course. Which signals would justify a rollback?

## Syllabus Checklist

### 1–4. Foundations, Experiments, Data & Orchestration

- [x] 1. MLOps Foundations (11) · [Note](notes/01_mlops_foundations.md) · [Lecture](lectures/01_mlops_foundations.md) · [Notebook](notebooks/01_mlops_foundations.ipynb)
- [x] 2. Experiment Management (9) · [Note](notes/02_experiment_management.md) · [Lecture](lectures/02_experiment_management.md) · [Notebook](notebooks/02_experiment_management.ipynb)
- [x] 3. Data & Feature Pipelines (13) · [Note](notes/03_data_feature_pipelines.md) · [Lecture](lectures/03_data_feature_pipelines.md) · [Notebook](notebooks/03_data_feature_pipelines.ipynb)
- [x] 4. Pipeline Orchestration (15) · [Note](notes/04_pipeline_orchestration.md) · [Lecture](lectures/04_pipeline_orchestration.md) · [Notebook](notebooks/04_pipeline_orchestration.ipynb)

### 5–8. Training Infra, Registry, Deployment & CI/CD/CT

- [x] 5. Training Infrastructure (10) · [Note](notes/05_training_infrastructure.md) · [Lecture](lectures/05_training_infrastructure.md) · [Notebook](notebooks/05_training_infrastructure.ipynb)
- [x] 6. Model Registry & Governance (11) · [Note](notes/06_registry_governance.md) · [Lecture](lectures/06_registry_governance.md) · [Notebook](notebooks/06_registry_governance.ipynb)
- [x] 7. Model Deployment & Serving (15) · [Note](notes/07_deployment_serving.md) · [Lecture](lectures/07_deployment_serving.md) · [Notebook](notebooks/07_deployment_serving.ipynb)
- [x] 8. CI/CD/CT for ML (13) · [Note](notes/08_ci_cd_ct.md) · [Lecture](lectures/08_ci_cd_ct.md) · [Notebook](notebooks/08_ci_cd_ct.ipynb)

### 9–12. Monitoring, SRE, Cloud/K8s & LLMOps

- [x] 9. Monitoring & Observability (16) · [Note](notes/09_monitoring.md) · [Lecture](lectures/09_monitoring.md) · [Notebook](notebooks/09_monitoring.ipynb)
- [x] 10. Model Reliability & SRE (14) · [Note](notes/10_reliability_sre.md) · [Lecture](lectures/10_reliability_sre.md) · [Notebook](notebooks/10_reliability_sre.ipynb)
- [x] 11. Cloud & Kubernetes (15) · [Note](notes/11_cloud_kubernetes.md) · [Lecture](lectures/11_cloud_kubernetes.md) · [Notebook](notebooks/11_cloud_kubernetes.ipynb)
- [x] 12. LLMOps & GenAI Operations (19) · [Note](notes/12_llmops.md) · [Lecture](lectures/12_llmops.md) · [Notebook](notebooks/12_llmops.ipynb)
