# 12.1 · Problem Definition and Decision Costs

[Module](../README.md) · [Notation](../REVISION.md#notation) · [Note](../notes/01_problem_definition.md) · [Lecture](../lectures/01_problem_definition.md) · [Notebook](../notebooks/01_problem_definition.ipynb)

### 1. The Big Picture (What & Why)

**When should a delivery team act on a predicted delay?**

A useful prediction changes a decision. Specify the action, prediction time, observation unit and cost of each error before choosing a model. A calibrated delay probability can support different actions as costs change.

### 2. How It Works (Intuition & Algorithm)

~~~text
Define one row and its prediction cutoff
      |
      v
Estimate outcome probabilities using available features
      |
      v
Choose the lowest expected cost and compare to a baseline
~~~

| Method or check | How to use it |
|---|---|
| **Unit** | One shipment at dispatch. |
| **Horizon** | Define when lateness becomes observable. |
| **Baseline** | Compare with always taking the same action. |
| **Guardrail** | Track alert capacity alongside cost. |

### 3. Visual / Diagram

![Problem Definition and Decision Costs · An unnecessary alert costs two units and a missed delay costs eight. The cheaper action changes at probability 0.2.](../diagrams/01_problem_definition.svg)

An unnecessary alert costs two units and a missed delay costs eight. The cheaper action changes at probability 0.2.

### 4. The Math (Normal Form & Core Equations)

| Symbol | Meaning and shape |
|---|---|
| $x$ | features available at decision time |
| $Y$ | binary outcome |
| $p$ | conditional probability of delay |
| $C$ | action by outcome cost matrix |
| $a$ | chosen row of C |
| $n$ | evaluation cases |

$$
r(x)=C[1-p,p]^\top,\qquad a^*(x)\in\arg\min_a r_a(x)\tag{1}
$$

Multiply each cost by its event probability and sum across outcomes. With zero correct-decision costs, alert when the false-alarm cost $c_F(1-p)$ is below the missed-event cost $c_Mp$. Moving the p terms together yields

$$
p>\frac{c_F}{c_F+c_M},\qquad \hat R=\frac1n\sum_i C_{a(x_i),y_i}\tag{2}
$$

The second expression measures realized cost on later labels. Fit probabilities on training rows, check calibration on validation data and freeze the action rule before final testing. If acting changes outcomes, historical predictions alone cannot identify the intervention effect.

#### Worked example

Multiply **Action costs** by **Outcome probabilities**. Predict the shape of **Expected costs** and compute its top-left entry.

![Action costs times Outcome probabilities gives Expected costs](../diagrams/matrix/01_problem_definition.svg)

$$
\begin{bmatrix}0&8\\2&0\end{bmatrix}\quad\times\quad\begin{bmatrix}7/10\\3/10\end{bmatrix}=\begin{bmatrix}12/5\\7/5\end{bmatrix}\tag{3}
$$

The first entry is $(0)(7/10) + (8)(3/10)=12/5$. At 30 percent risk, silence costs 2.4 in expectation and alerting costs 1.4. Alerting wins by one unit.

### 5. Key Hyperparameters & Trade-offs

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Decision threshold | alert volume | too many false alarms | missed delays |

**Strength.** Connects evaluation with operational consequences.

**Assumptions and limitations.** Changing costs or badly calibrated probabilities invalidate a fixed threshold.

**Time and space.** For n cases, A actions and K outcomes cost evaluation takes $O(nAK)$ time and $O(AK)$ cost storage.

### 6. Practical Checks & Companion Notebook

**Experiment.** Compare both actions across probabilities and calculate the savings from using a cost-sensitive policy.

**Sanity check.** At the threshold the two actions must have equal expected cost.

[Open the problem set](../notebooks/01_problem_definition.ipynb)

### 7. Interview / Exam One-Liners & Connections

**Why can accuracy prefer a worse policy?**

<details>
<summary>Worked solution</summary>

Accuracy assigns equal weight to every mistake. A rare expensive miss can outweigh several false alarms.

</details>

**Related topics.** [Train, Validation and Test Splits](../notes/26_basic_splits.md) · [Classification Metrics and Calibration](../notes/33_classification_metrics.md) · [Choosing a Scoring Rule](../notes/39_selection_criteria.md)

Further reading · [Rules](https://developers.google.com/machine-learning/guides/rules-of-ml) · [Metrics](https://scikit-learn.org/stable/modules/model_evaluation.html)
