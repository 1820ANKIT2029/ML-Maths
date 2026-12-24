# 06.1h · Dropout

[Module](../README.md) · [Notation](../REVISION.md#notation) · [Study note](../notes/08_dropout.md) · [Full lecture](../lectures/08_dropout.md) · [Problem set](../notebooks/08_dropout.ipynb)

### 1. The Big Picture (What & Why)

**Why amplify activations that survive dropout?**

If every second lamp is disconnected at random, the surviving lamps must shine more brightly to preserve expected brightness.

Dropout randomly removes activations during training. Inverted scaling keeps the conditional mean fixed before the next nonlinear transformation.

### 2. How It Works (Intuition & Algorithm)

Draw a mask during training and divide surviving activations by the keep probability. Remove this random operation at inference.

~~~text
hidden vector
   |
   +--> Bernoulli mask
   |
   +--> divide by keep rate
   |
   +--> linear readout
~~~

### 3. Visual / Diagram

![hidden vector → Bernoulli mask → divide by keep rate → linear readout](../diagrams/08_dropout.svg)

### 4. The Math (Normal Form & Core Equations)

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

#### Worked example

Find entry $(1,1)$ of **Survivors** by pairing the first row of **Scaled mask** with the first column of **Features**. Predict the output shape first.

![Scaled mask times Features gives Survivors.](../diagrams/matrix/08_dropout.svg)

$$
\begin{bmatrix}2&0\\0&0\end{bmatrix}\quad\times\quad\begin{bmatrix}3\\4\end{bmatrix}=\begin{bmatrix}6\\0\end{bmatrix}\tag{3}
$$

The first entry is $(2)(3) + (0)(4)=6$. At keep probability .5 one realized output is $(6,0)$. Its sum differs from 7 even though the expected sum is 7.

### 5. Key Hyperparameters & Trade-offs

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Drop rate | amount of noise | weak regularization | unstable training |

**Strength.** Cheap stochastic regularization.

**Limitation.** Too much noise can underfit small datasets.

**Time and space.** Training costs $O(nd)$ operations and mask storage. Evaluation uses an identity map.

### 6. Practical Checks & Companion Notebook

**Experiment.** Simulate independent masks for two features. Check the predicted variance and mean of their sum across keep rates.

**Sanity check.** The variance rises sharply at low keep probability. A single mask cannot validate the mean.

[Open the problem set](../notebooks/08_dropout.ipynb)

### 7. Interview / Exam One-Liners & Connections

**Self-test.** Can the expected value move after a nonlinear map?

<details>
<summary>Worked argument</summary>

With one unit equal to 1 and keep rate .5, its squared output is equally likely to be 0 or 4. The mean is 2, exceeding the square of the mean. Disabling dropout at inference gives a deterministic approximation.

</details>

**Related topics.** [Weight Initialization](../notes/09_initialization.md) · [L1 and L2 Regularization](../notes/59_regularization.md)
