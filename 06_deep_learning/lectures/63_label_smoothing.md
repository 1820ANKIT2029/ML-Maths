# 06.9e · Label Smoothing

[Module](../README.md) · [Notation](../REVISION.md#notation) · [Study note](../notes/63_label_smoothing.md) · [Full lecture](../lectures/63_label_smoothing.md) · [Problem set](../notebooks/63_label_smoothing.ipynb)

**Syllabus coverage.** Label Smoothing

## 1. Why train on a target below one for the correct class?

For a perfectly separable example, hard-label log loss always rewards a larger correct-class margin, even when the predicted class is already correct.

Label smoothing mixes the target with a small reference distribution to limit extreme confidence.

![one-hot row → uniform mixture → cross entropy → logit gradient](../diagrams/63_label_smoothing.svg)

## 2. Mathematical formulation

Transfer a fraction of each hard label to a uniform distribution. Compare predicted probabilities with these softer targets before updating logits.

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

## 3. A worked example

Find entry $(1,1)$ of **Soft target** by pairing the first row of **Mixing row** with the first column of **Hard and uniform**. Predict the output shape first.

![Mixing row times Hard and uniform gives Soft target.](../diagrams/matrix/63_label_smoothing.svg)

$$
\begin{bmatrix}4/5&1/5\end{bmatrix}\quad\times\quad\begin{bmatrix}1&0\\1/2&1/2\end{bmatrix}=\begin{bmatrix}9/10&1/10\end{bmatrix}\tag{3}
$$

The first entry is $(4/5)(1) + (1/5)(1/2)=9/10$. With two classes and .2 smoothing the correct target is .9. Its optimal logit gap is $\log 9$.

## 4. Is spreading mass only over incorrect classes equivalent?

If total incorrect mass is $a$, the uniform-mixture convention assigns $\epsilon(K-1)/K=a$. Match the two conventions by setting $\epsilon=aK/(K-1)$ when this lies in the allowed range.

### Why does smoothing give a finite target margin?

Let $K$ be class count. At the optimum for one unrestricted logit vector, the correct class gets $1-\epsilon+\epsilon/K$ and each other class gets $\epsilon/K$. Take their ratio.

$$
z_{\rm correct}-z_{\rm other}=\log\frac{1-\epsilon+\epsilon/K}{\epsilon/K}.\tag{4}
$$

At $K=10,\epsilon=0.1$ the gap is $\log91$. As smoothing goes to zero the required gap diverges.

## 5. Design choices and computational cost

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Smoothing fraction | uniform mass | large margins | underconfidence |

**Strength.** Changes targets without changing inference.

**Limitation.** It does not guarantee calibration.

**Time and space.** Dense targets cost $O(nK)$ work and space, or compute a mixture of two scalar losses per example.

## 6. Experiment

Plot binary cross entropy as a function of the logit gap for hard and smoothed labels. Check the optimal gap.

<details>
<summary>Interpret the result</summary>

The hard-label curve keeps decreasing. The smoothed curve turns upward once confidence exceeds its target.

</details>

## 7. Problem set

1. Is spreading mass only over incorrect classes equivalent?
2. Find entry $(1,1)$ of **Soft target** by pairing the first row of **Mixing row** with the first column of **Hard and uniform**. Predict the output shape first.
3. Plot binary cross entropy as a function of the logit gap for hard and smoothed labels. Check the optimal gap.

[Work through the calculations](../notebooks/63_label_smoothing.ipynb) · [Loss Functions](../notes/03_loss_functions.md) · [Knowledge Distillation](../notes/65_distillation.md)

Further reading · [Research paper · arXiv 1906.02629](https://arxiv.org/abs/1906.02629)
