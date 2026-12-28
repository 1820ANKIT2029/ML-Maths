# 17.1 · MLOps Foundations

[Module](../README.md) · [Notation](../REVISION.md#notation) · [Note](../notes/01_mlops_foundations.md) · [Lecture](../lectures/01_mlops_foundations.md) · [Notebook](../notebooks/01_mlops_foundations.ipynb)

## 1. What makes a prediction system worth operating after the first model is trained?

MLOps connects data collection, training, release and feedback so a team can reproduce a decision and improve it safely. A model score alone misses the consequences of mistakes and the work needed to keep predictions available.

1. Define the prediction time, action and measurable outcome.
2. Fit on earlier information and compare candidate policies against a baseline.
3. Release a versioned bundle, observe outcomes and feed verified labels into the next evaluation.

~~~text
Data snapshot -> training -> evaluation -> release
       ^                                  |
       +---- joined outcomes <- decisions -+
~~~

![A has fewer false alarms. B misses fewer delays. Their costs tie when a miss costs four times a false alarm.](../diagrams/01_mlops_foundations.svg)

## 2. Mathematical formulation and derivation

| Symbol | Meaning and shape |
|---|---|
| $n$ | number of labeled cases under evaluation |
| $E$ | candidate by two matrix of false alarms and misses |
| $c$ | two-vector of positive error costs |
| $p_i$ | calibrated probability of delay for case i |
| $t$ | threshold for sending an alert |

At probability p, alerting costs $c_F(1-p)$ in expectation and staying silent costs $c_Mp$ when correct decisions cost zero. Move terms in p to the same side.

$$
c_F(1-p)\le c_Mp\quad\Longleftrightarrow\quad p\ge t^*=\frac{c_F}{c_F+c_M}\tag{1}
$$

For a fixed policy count false alarms and misses in separate columns. Multiply by unit costs to obtain a vector of observed mean losses.

$$
\hat R=Ec/n,\qquad j^*=\arg\min_{j\in\mathcal F}\hat R_j\tag{2}
$$

The feasible set contains candidates meeting all mandatory service constraints. If it is empty there is no minimizing candidate. Defer the choice. This estimates future cost when the sample is representative and actions do not change the measured label. If intervention changes outcomes, use an appropriate controlled evaluation.

## 3. A worked example

Multiply **Error counts** by **Unit costs**. What shape should **Total cost** have? Calculate its first entry before continuing.

![Error counts times Unit costs gives Total cost](../diagrams/matrix/01_mlops_foundations.svg)

$$
\begin{bmatrix}8&4\\20&1\end{bmatrix}\quad\times\quad\begin{bmatrix}1\\6\end{bmatrix}=\begin{bmatrix}32\\26\end{bmatrix}\tag{3}
$$

The first entry is $(8)(1) + (4)(6)=32$. For 100 cases, A costs 0.32 per case and B costs 0.26. A makes twelve errors against B's twenty-one, so accuracy would choose A.

#### Where does the preference reverse?

Keep the false-alarm cost at one and write the miss cost as m. Subtract total costs.

$$
R_A^{\rm total}-R_B^{\rm total}=(8+4m)-(20+m)=3m-12\tag{4}
$$

A is cheaper below four. B is cheaper above four. This switch concerns two fixed policies. Reoptimizing thresholds can change their counts.

## 4. Extending the model

### How should we handle labels that arrive late?

Let $a_i$ be the outcome availability time, T the evaluation cutoff and $\ell_i$ the loss of the original recorded action. A dashboard measuring only visible outcomes computes

$$
\hat R_T=\frac{\sum_i\mathbf1[a_i\le T]\ell_i}{\sum_i\mathbf1[a_i\le T]}\tag{5}
$$

This estimates loss among visible cases when the denominator is positive. If delayed shipments report later, the initial estimate can be optimistic. Track label coverage and compare cohorts after a fixed maturity window.

## 5. Design choices and computational cost

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Threshold | alert volume | too many false alarms | costly misses |
| Feedback delay allowance | label maturity | incomplete labels | slow detection |

**Strengths**

- Connects model changes to decisions.
- Makes policy and data versions traceable.

**Limitations**

- Costs may vary by user or time.
- Delayed outcomes can bias short monitoring windows.

**Time and space.** Computing counts for J fixed policies on n cases takes $O(nJ)$ work and $O(J)$ streaming storage beyond model inference. A threshold comparison costs constant time per score.

| Concept | How it works and what to check |
|---|---|
| **1. Decision contract** | State who uses the prediction, what changes and when the outcome becomes observable. |
| **2. Baseline** | Measure the current rule before adding model complexity. |
| **3. Data ownership** | Assign an owner for each source and a response to missing or invalid data. |
| **4. Versioning** | Identify the code, data snapshot, model and decision policy used in each prediction. |
| **5. Reproducibility** | Capture dependency versions, seeds and nondeterministic operations. |
| **6. Validation** | Separate model selection from final evaluation and use deployment-relevant splits. |
| **7. Automation** | Turn recurring preparation and evaluation steps into repeatable jobs. |
| **8. Release criteria** | Set minimum quality and service requirements before comparing candidates. |
| **9. Observability** | Join prediction events to delayed outcomes using stable identifiers. |
| **10. Feedback loops** | Check whether actions change which outcomes are observed. |
| **11. Incident ownership** | Define escalation, fallback and rollback responsibilities before launch. |

## 6. Engineering case and experiment

A logistics team can make only a limited number of follow-up calls. The unconstrained rule flags all cases above the break-even probability. If capacity binds, prioritize positive expected savings and record which eligible shipments went without intervention.

**Lab.** Train a delay classifier and compare a default rule, an alert-cost threshold and a validation-selected threshold on fresh data.

**Check.** The selected threshold minimizes development cost only. Compare held-out cost and error counts to a constant baseline.

## 7. Problems for review

**1. With miss cost six and alarm cost one, what is the threshold?**

<details>
<summary>Worked solution</summary>

One seventh for calibrated probabilities and zero cost on correct outcomes.

</details>

**2. What if no labels have arrived?**

<details>
<summary>Worked solution</summary>

Report coverage zero and loss unavailable. A zero error count is not evidence of success.

</details>

**3. What identifies the deployed decision?**

<details>
<summary>Worked solution</summary>

The input and feature versions, model, threshold, action and event time all matter.

</details>

[Open the problem set](../notebooks/01_mlops_foundations.ipynb) · [Experiment Management](../notes/02_experiment_management.md) · [Data and Feature Pipelines](../notes/03_data_feature_pipelines.md) · [Monitoring and Observability](../notes/09_monitoring.md)

Further reading · [Rules of ML](https://developers.google.com/machine-learning/guides/rules-of-ml) · [MLOps and continuous training](https://cloud.google.com/architecture/mlops-continuous-delivery-and-automation-pipelines-in-machine-learning) · [ML Test Score](https://research.google/pubs/the-ml-test-score-a-rubric-for-ml-production-readiness-and-technical-debt-reduction/)
