# 12.12a · Choosing a Scoring Rule

[Module](../README.md) · [Notation](../REVISION.md#notation) · [Note](../notes/39_selection_criteria.md) · [Lecture](../lectures/39_selection_criteria.md) · [Notebook](../notebooks/39_selection_criteria.ipynb)

### 1. The Big Picture (What & Why)

**If one model makes fewer mistakes but costs twice as much to serve, which should ship?**

Selection requires stating the cost of each error and any constraints before looking for a winner. A hard latency limit can exclude a model even if it makes better predictions.

### 2. How It Works (Intuition & Algorithm)

~~~text
Specify costs in common units
      |
      v
Discard candidates that fail fixed requirements
      |
      v
Minimize estimated cost among eligible models
~~~

| Method or check | How to use it |
|---|---|
| **Predictive loss** | Choose an out-of-sample loss aligned with the task. |
| **Expected cost** | Weight event rates in shared units. |
| **Calibration** | Assess whether probabilities support downstream decisions. |
| **AIC** | For maximized log likelihood l and parameter count p, minimize $2p-2l$ under regular likelihood assumptions. |
| **BIC** | Minimize $p\log n-2l$ for n observations under regular model-selection assumptions. |
| **One standard error** | Prefer a simpler candidate within one estimated standard error of the best score. |
| **Latency** | Enforce a high-percentile response limit. |
| **Memory** | Check peak working storage on target hardware. |
| **Subgroup quality** | Require minimum performance in critical groups with uncertainty reported. |

### 3. Visual / Diagram

![Choosing a Scoring Rule · The most accurate system here has the greatest total cost once serving cost is added.](../diagrams/39_selection_criteria.svg)

The most accurate system here has the greatest total cost once serving cost is added.

### 4. The Math (Normal Form & Core Equations)

| Symbol | Meaning and shape |
|---|---|
| $D$ | m by p matrix of per-case event rates for m candidates and p event types |
| $w$ | p-vector of costs per event |
| $b$ | m-vector of serving costs per case |
| $t_j,T$ | latency of candidate j and allowed maximum |
| $s$ | m-vector of total costs per case |

$$
s=Dw+b,\qquad j^*=\arg\min_{j:t_j\le T}s_j\tag{1}
$$

The dot product is expected cost by linearity of expectation. False positives per case use the entire population as denominator. To convert a false positive rate conditional on negatives, multiply by the share of negatives.

$$
s_j=(1-\pi)\,\mathrm{FPR}_j\,w_{FP}+\pi\,\mathrm{FNR}_j\,w_{FN}+b_j\tag{2}
$$

Here $\pi$ is deployment prevalence and FNR is the miss rate among positives. Reusing validation rates assumes stable conditional error rates. Evaluate the selected procedure on untouched data.

#### Worked example

Multiply **FP and FN per case** by **Unit costs**. Predict the shape of **Error costs** and compute its top-left entry.

![FP and FN per case times Unit costs gives Error costs](../diagrams/matrix/39_selection_criteria.svg)

$$
\begin{bmatrix}2/25&1/50\\1/50&1/20\end{bmatrix}\quad\times\quad\begin{bmatrix}1\\4\end{bmatrix}=\begin{bmatrix}4/25\\11/50\end{bmatrix}\tag{3}
$$

The first entry is $(2/25)(1) + (1/50)(4)=4/25$. With equal serving costs the first model wins, 0.16 against 0.22, although its raw error rate is higher.

### 5. Key Hyperparameters & Trade-offs

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Miss cost | relative value of recall | ignores costly misses | tolerates many false alarms |

**Strength.** Explicit units make choices auditable.

**Assumptions and limitations.** Cost weights may themselves be uncertain.

**Time and space.** Once rates are available, combining criteria takes $O(mp)$ time and $O(m)$ output space. No extra prediction pass is needed.

### 6. Practical Checks & Companion Notebook

**Experiment.** Vary the cost of a miss, then impose a latency constraint.

**Sanity check.** Find the crossover at two and see how the feasible set changes the decision.

[Open the problem set](../notebooks/39_selection_criteria.ipynb)

### 7. Interview / Exam One-Liners & Connections

**What if all candidates fail the latency limit?**

<details>
<summary>Worked solution</summary>

There is no feasible winner. Change the implementation, candidate set or explicitly renegotiate the constraint.

</details>

**Related topics.** [Problem Definition and Decision Costs](../notes/01_problem_definition.md) · [Classification Metrics and Calibration](../notes/33_classification_metrics.md) · [Fair Comparisons Between Pipelines](../notes/40_model_comparison.md)

Further reading · [Metrics](https://scikit-learn.org/stable/modules/model_evaluation.html) · [Search](https://scikit-learn.org/stable/modules/grid_search.html)
