# 08.2d · Self-Supervised Vision

[Module](../README.md) · [Notation](../REVISION.md#notation) · [Note](../notes/21_self_supervised_vision.md) · [Lecture](../lectures/21_self_supervised_vision.md) · [Notebook](../notebooks/21_self_supervised_vision.ipynb)

### 1. The Big Picture (What & Why)

**Where do training targets come from without manual labels?**

An image supplies its own targets. Hide patches and recover them from visible context, or make a student representation agree with a teacher across related views. Both tasks can precede a supervised evaluation.

### 2. How It Works (Intuition & Algorithm)

~~~text
sample image views
   |
   +--> hide or transform
   |
   +--> predict targets
   |
   +--> update student
~~~

Decide whether the target is a patch value or a representation of another view. Hide information before the student sees it. Predict the selected targets and evaluate transfer with an independent task.

### 3. Visual / Diagram

![Original patches → Visible subset → Predict hidden content](../diagrams/21_self_supervised_vision.svg)

### 4. The Math (Normal Form & Core Equations)

| Symbol | Meaning and shape |
|---|---|
| $X$ | N by d flattened patches |
| $M$ | m by N hidden-row selector with m positive |
| $\hat X$ | predicted patch rows |
| $P,Q$ | student and teacher probability rows |
| $\theta_s,\theta_t$ | student and teacher parameters |
| $L_{\rm rec}$ | mean squared error on hidden entries |
| $L_{\rm view}$ | student cross entropy against a teacher row |
| $\rho$ | teacher moving-average coefficient |

$$
L_{\rm rec}=\frac{\|M(\hat X-X)\|_F^2}{md},\quad \nabla_{\hat X} L_{\rm rec}=\frac{2M^\top M(\hat X-X)}{md}\tag{1}
$$

For $R=\hat X-X$, the loss differential is $2\langle MR,M\,d\hat X\rangle_F/(md)$. Moving $M$ to the first argument gives $M^\top MR$. Distinct selected rows make $M^\top M$ a diagonal hidden-row projector and $I-M^\top M$ its visible-row complement. MAE encodes visible patches and reconstructs with a decoder. SimMIM processes a masked input and uses a simple pixel regression head with an absolute-error objective. A separate family trains by matching teacher distributions.

$$
L_{\rm view}=-\sum_j Q_j\log P_j,\qquad \theta_t\leftarrow\rho\theta_t+(1-\rho)\theta_s\tag{2}
$$

Here $\rho$ is the moving-average coefficient. Stop gradients through teacher probabilities. DINO uses a momentum teacher, centering and sharpening across views. iBOT adds masked patch-level distillation with the teacher as an online tokenizer. Monitor representation variation as well as the training loss.

#### Worked example

Use **Hidden selector** as the left matrix and **Patch residuals** as the right. Predict the shape of **Scored residuals** and compute the top-left entry.

![Hidden selector times Patch residuals gives Scored residuals](../diagrams/matrix/21_self_supervised_vision.svg)

$$
\begin{bmatrix}0&1&0&0\\0&0&0&1\end{bmatrix}\quad\times\quad\begin{bmatrix}1&0\\2&-2\\3&1\\0&2\end{bmatrix}=\begin{bmatrix}2&-2\\0&2\end{bmatrix}\tag{3}
$$

The first entry is $(0)(1) + (1)(2) + (0)(3) + (0)(0)=2$. Only rows two and four contribute. The sum of squared errors is twelve across four entries, giving mean squared error three.

### 5. Key Hyperparameters & Trade-offs

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Mask fraction | missing context | trivial recovery | ambiguous targets |

**Strength.** Uses unannotated images as training data.

**Assumptions and limitations.** A constant representation may minimize naive agreement losses. Check frozen-feature transfer.

**Time and space.** An MAE encoder with $N-m$ visible tokens stores $O((N-m)^2)$ dense scores per head, excluding the decoder.

### 6. Practical Checks & Companion Notebook

**Experiment.** Perturb only visible rows of the residual matrix. Compare the full loss with the masked loss.

**Sanity check.** Masked MSE should remain three. The full loss changes when the visible values change.

[Open the problem set](../notebooks/21_self_supervised_vision.ipynb)

### 7. Interview / Exam One-Liners & Connections

**Does zero masked loss imply every pixel is correct?**

<details>
<summary>Worked answer</summary>

No. Changing only rows one and three in the example has no effect because the mask selector annihilates those perturbations.

</details>

**Related topics.** [Vision Transformers](../notes/19_vision_transformers.md) · [Contrastive Vision](../notes/20_contrastive_vision.md)

Further reading · [MAE](https://arxiv.org/abs/2111.06377) · [SimMIM](https://arxiv.org/abs/2111.09886) · [DINO](https://arxiv.org/abs/2104.14294) · [iBOT](https://arxiv.org/abs/2111.07832)
