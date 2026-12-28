# 06.9e · Label Smoothing

[Module](../README.md) · [Notation](../REVISION.md#notation) · [Study note](../notes/63_label_smoothing.md) · [Full lecture](../lectures/63_label_smoothing.md) · [Problem set](../notebooks/63_label_smoothing.ipynb)

### 1. The Big Picture (What & Why)

**Why train on a target below one for the correct class?**

For a perfectly separable example, hard-label log loss always rewards a larger correct-class margin, even when the predicted class is already correct.

Label smoothing mixes the target with a small reference distribution to limit extreme confidence.

### 2. How It Works (Intuition & Algorithm)

Transfer a fraction of each hard label to a uniform distribution. Compare predicted probabilities with these softer targets before updating logits.

~~~text
one-hot row
   |
   +--> uniform mixture
   |
   +--> cross entropy
   |
   +--> logit gradient
~~~

### 3. Visual / Diagram

![one-hot row → uniform mixture → cross entropy → logit gradient](../diagrams/63_label_smoothing.svg)

### 4. The Math (Normal Form & Core Equations)

| Symbol | Meaning and shape |
|---|---|
| $Y$ | n by K indicators |
| $\epsilon$ | uniform mixing fraction |
| $U$ | matrix with entries 1/K |
| $P$ | softmax predictions |
| $T,Z$ | smoothed targets and logits |
| $y,j$ | true class and a different class |

$$
T=(1-\epsilon)Y+\epsilon U,\qquad L=-\langle T,\log P\rangle_F/n\tag{1}
$$

Both components have row sum one. Differentiating the log-softmax term in each row gives probabilities minus the mixed target divided by batch size.

$$
\nabla_Z L=(P-T)/n,\qquad z_y-z_j=\log\frac{1-\epsilon+\epsilon/K}{\epsilon/K}\tag{2}
$$

Here $Z$ contains logits and the second equality describes the optimum for a single example with correct index $y$ and any wrong index $j$ at positive smoothing. For $0<\epsilon\le1$ every target entry is positive. Cross entropy is minimized at $P=T$ since its excess over the target entropy is $D_{\rm KL}(T\Vert P)\ge0$ per row. Taking the ratio $P_y/P_j=e^{z_y-z_j}$ cancels the normalizer and gives the stated finite gap.

**Key assumptions.** The finite-margin expression assumes a positive smoothing fraction and at least two classes. The uniform component includes the true class.

#### Worked example

Find entry $(1,1)$ of **Soft target** by pairing the first row of **Mixing row** with the first column of **Hard and uniform**. Predict the output shape first.

![Mixing row times Hard and uniform gives Soft target.](../diagrams/matrix/63_label_smoothing.svg)

$$
\begin{bmatrix}4/5&1/5\end{bmatrix}\quad\times\quad\begin{bmatrix}1&0\\1/2&1/2\end{bmatrix}=\begin{bmatrix}9/10&1/10\end{bmatrix}\tag{3}
$$

The first entry is $(4/5)(1) + (1/5)(1/2)=9/10$. With two classes and .2 smoothing the correct target is .9. Its optimal logit gap is $\log 9$.

### 5. Key Hyperparameters & Trade-offs

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Smoothing fraction | uniform mass | large margins | underconfidence |

**Strength.** Changes targets without changing inference.

**Limitation.** It does not guarantee calibration.

**Time and space.** Dense targets cost $O(nK)$ work and space, or compute a mixture of two scalar losses per example.

### 6. Practical Checks & Companion Notebook

**Experiment.** Plot binary cross entropy as a function of the logit gap for hard and smoothed labels. Check the optimal gap.

**Sanity check.** The hard-label curve keeps decreasing. The smoothed curve turns upward once confidence exceeds its target.

[Open the problem set](../notebooks/63_label_smoothing.ipynb)

### 7. Interview / Exam One-Liners & Connections

**Self-test.** Is spreading mass only over incorrect classes equivalent?

<details>
<summary>Worked argument</summary>

If total incorrect mass is $a$, the uniform-mixture convention assigns $\epsilon(K-1)/K=a$. Match the two conventions by setting $\epsilon=aK/(K-1)$ when this lies in the allowed range.

</details>

**Related topics.** [Loss Functions](../notes/03_loss_functions.md) · [Knowledge Distillation](../notes/65_distillation.md)
