# 13.1a · Transfer Learning

[Module](../README.md) · [Notation](../REVISION.md#notation) · [Note](../notes/01_transfer_learning.md) · [Lecture](../lectures/01_transfer_learning.md) · [Notebook](../notebooks/01_transfer_learning.ipynb)

### 1. The Big Picture (What & Why)

**Why can twenty labeled examples be enough for one model and hopelessly few for another?**

Transfer learning reuses a representation learned on a source task. If it already exposes the distinctions that matter to a target task, a small target dataset can be enough to learn a new decision rule. Training every parameter on that small sample would leave many more choices unconstrained.

**Real-world analogy.** A musician who knows the keyboard can learn a new piece without relearning where each note is.

**Best used for.** Small labeled target datasets, related image categories, speech tasks or text domains with an available source encoder.

### 2. How It Works (Intuition & Algorithm)

~~~text
Learn an encoder on source examples
      |
      v
Freeze the encoder and fit a target head on training labels
      |
      v
Validate against a scratch model and optionally fine-tune
~~~

### 3. Visual / Diagram

![Transfer Learning · A frozen encoder limits what the new head can recover. Fine-tuning reopens that choice.](../diagrams/01_transfer_learning.svg)

A frozen encoder limits what the new head can recover. Fine-tuning reopens that choice.

### 4. The Math (Normal Form & Core Equations)

| Symbol | Meaning and shape |
|---|---|
| $X$ | n target rows with d inputs each |
| $g_\theta$ | source encoder with parameters theta |
| $Z$ | n by h matrix of encoded rows |
| $W$ | h by c target head |
| $Y$ | n by c target responses |
| $\lambda$ | positive penalty strength |

$$
Z=g_\theta(X),\qquad \hat Y=ZW,\qquad J(W)=\frac{1}{2n}\|ZW-Y\|_F^2+\frac{\lambda}{2}\|W\|_F^2\tag{1}
$$

Consider centered regression targets and fixed features. Squared Frobenius norm sums errors over examples and outputs. Differentiating first with respect to the predictions gives the residual divided by n. Multiplying by the feature transpose accumulates each feature's contribution.

$$
\nabla_W J=\frac{Z^\top(ZW-Y)}{n}+\lambda W,\qquad (Z^\top Z+n\lambda I_h)\hat W=Z^\top Y\tag{2}
$$

Set the gradient to zero to obtain the system. Positive regularization makes the coefficient matrix invertible. Here $I_h$ is the identity matrix of order h. A frozen encoder gets no update. For fine-tuning, also subtract a small multiple of the loss gradient from the encoder parameters. For classification, replace the squared loss with a classification loss on the head scores.

#### Worked example

Multiply **Encoded target rows** by **New head**. Predict the shape of **Predictions** and work out its first entry.

![Encoded target rows times New head gives Predictions](../diagrams/matrix/01_transfer_learning.svg)

$$
\begin{bmatrix}2&1\\0&3\\-1&2\end{bmatrix}\quad\times\quad\begin{bmatrix}2\\-1\end{bmatrix}=\begin{bmatrix}3\\-3\\-4\end{bmatrix}\tag{3}
$$

The first entry is $(2)(2) + (1)(-1)=3$. The second target row has only feature two active, so its prediction is minus three. A new task can assign different importance to the same coordinates.

### 5. Key Hyperparameters & Trade-offs

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Encoder learning rate | how freely features move | cannot fix a poor representation | can erase useful features |
| Head penalty | weight shrinkage | sensitive to noisy labels | suppresses predictive directions |

**Strengths**

- Reuses source supervision.
- Cached features make head fitting cheap.

**Limitations**

- A mismatched source can cause negative transfer.
- Frozen features discard information permanently for the head.

**Time and space.** After encoding, a dense ridge solve takes $O(nh^2+h^3+nhc+h^2c)$ time and $O(nh+h^2+hc)$ working storage apart from labels. A new row costs one encoder pass and $O(hc)$ head work.

### 6. Practical Checks & Companion Notebook

**Experiment.** Compare a source-trained linear feature, a random feature and a full target fit as target sample size increases.

**Sanity check.** The source feature should help most when labels are scarce and the tasks share their predictive direction.

[Open the problem set](../notebooks/01_transfer_learning.ipynb)

### 7. Interview / Exam One-Liners & Connections

**Can a better source score guarantee better transfer?**

<details>
<summary>Worked solution</summary>

No. The source objective may reward invariance to the very attribute needed in the target task. Compare against a target-only fit on identical splits.

</details>

**Related topics.** [Domain Adaptation](../notes/02_domain_adaptation.md) · [Multi-task Learning](../notes/03_multitask_learning.md) · [Few-Shot Learning](../notes/05_few_shot.md)

Further reading · [Stanford CS231n · Transfer learning](https://cs231n.github.io/transfer-learning/)
