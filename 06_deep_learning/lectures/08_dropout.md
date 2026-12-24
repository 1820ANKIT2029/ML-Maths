# 06.1h · Dropout

[Module](../README.md) · [Notation](../REVISION.md#notation) · [Study note](../notes/08_dropout.md) · [Full lecture](../lectures/08_dropout.md) · [Problem set](../notebooks/08_dropout.ipynb)

**Syllabus coverage.** Dropout

## 1. Why amplify activations that survive dropout?

If every second lamp is disconnected at random, the surviving lamps must shine more brightly to preserve expected brightness.

Dropout randomly removes activations during training. Inverted scaling keeps the conditional mean fixed before the next nonlinear transformation.

![hidden vector → Bernoulli mask → divide by keep rate → linear readout](../diagrams/08_dropout.svg)

## 2. Mathematical formulation

Draw a mask during training and divide surviving activations by the keep probability. Remove this random operation at inference.

| Symbol | Meaning and shape |
|---|---|
| $h$ | d activations |
| $q$ | keep probability |
| $m$ | independent binary mask |
| $w$ | readout weights |
| $\tilde h$ | rescaled masked activations |

$$
\tilde h=\operatorname{diag}(m)h/q,\qquad m_j\sim\operatorname{Bernoulli}(q)\tag{1}
$$

Since $E[m_j]=q$ and $\operatorname{Var}(m_j)=q(1-q)$, each scaled entry is unbiased. Independent masks remove covariance terms in the weighted sum.

$$
E[\tilde h]=h,\qquad \operatorname{Var}(w^\top\tilde h)=\frac{1-q}{q}\sum_j w_j^2 h_j^2\tag{2}
$$

For squared prediction error, the expected loss equals the clean loss plus this variance term. It acts as a data-dependent quadratic penalty.

**Key assumptions.** The variance expression assumes independent Bernoulli masks, fixed activations and a strictly positive keep probability.

## 3. A worked example

Find entry $(1,1)$ of **Survivors** by pairing the first row of **Scaled mask** with the first column of **Features**. Predict the output shape first.

![Scaled mask times Features gives Survivors.](../diagrams/matrix/08_dropout.svg)

$$
\begin{bmatrix}2&0\\0&0\end{bmatrix}\quad\times\quad\begin{bmatrix}3\\4\end{bmatrix}=\begin{bmatrix}6\\0\end{bmatrix}\tag{3}
$$

The first entry is $(2)(3) + (0)(4)=6$. At keep probability .5 one realized output is $(6,0)$. Its sum differs from 7 even though the expected sum is 7.

## 4. Can the expected value move after a nonlinear map?

With one unit equal to 1 and keep rate .5, its squared output is equally likely to be 0 or 4. The mean is 2, exceeding the square of the mean. Disabling dropout at inference gives a deterministic approximation.

### What penalty appears under squared loss?

For scalar target $y$ let $a=w^\top\tilde h$. Expand around the mean prediction $\mu=E[a]$.

$$
E[(a-y)^2]=(\mu-y)^2+E[(a-\mu)^2]=(\mu-y)^2+\frac{1-q}{q}\sum_j w_j^2h_j^2.\tag{4}
$$

The cross term vanishes. Large input coordinates induce a larger effective penalty. At $q=1$ the extra term is zero.

## 5. Design choices and computational cost

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Drop rate | amount of noise | weak regularization | unstable training |

**Strength.** Cheap stochastic regularization.

**Limitation.** Too much noise can underfit small datasets.

**Time and space.** Training costs $O(nd)$ operations and mask storage. Evaluation uses an identity map.

## 6. Experiment

Simulate independent masks for two features. Check the predicted variance and mean of their sum across keep rates.

<details>
<summary>Interpret the result</summary>

The variance rises sharply at low keep probability. A single mask cannot validate the mean.

</details>

## 7. Problem set

1. Can the expected value move after a nonlinear map?
2. Find entry $(1,1)$ of **Survivors** by pairing the first row of **Scaled mask** with the first column of **Features**. Predict the output shape first.
3. Simulate independent masks for two features. Check the predicted variance and mean of their sum across keep rates.

[Work through the calculations](../notebooks/08_dropout.ipynb) · [Weight Initialization](../notes/09_initialization.md) · [L1 and L2 Regularization](../notes/59_regularization.md)

Further reading · [Research paper · arXiv 1207.0580](https://arxiv.org/abs/1207.0580)
