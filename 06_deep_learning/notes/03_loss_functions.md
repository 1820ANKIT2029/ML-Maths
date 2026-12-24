# 06.1c · Loss Functions

[Module](../README.md) · [Notation](../REVISION.md#notation) · [Study note](../notes/03_loss_functions.md) · [Full lecture](../lectures/03_loss_functions.md) · [Problem set](../notebooks/03_loss_functions.ipynb)

### 1. The Big Picture (What & Why)

**What quantity does a loss ask the network to predict?**

A trip usually takes ten minutes but occasionally takes an hour. A prediction minimizing squared errors differs from a typical trip duration.

A loss measures the cost of a prediction. Its population optimum determines what a perfectly trained predictor estimates.

### 2. How It Works (Intuition & Algorithm)

Ask which prediction should win if the same input has several plausible outcomes. Averaging losses over these outcomes determines what the network estimates.

~~~text
network output
   |
   +--> compare target
   |
   +--> reduce over batch
   |
   +--> differentiate
~~~

### 3. Visual / Diagram

![network output → compare target → reduce over batch → differentiate](../diagrams/03_loss_functions.svg)

### 4. The Math (Normal Form & Core Equations)

| Symbol | Meaning and shape |
|---|---|
| $Y,Z$ | n by k targets and outputs |
| $P$ | row probabilities |
| $t$ | scalar prediction |
| $\mu$ | conditional mean response |
| $L_1,L_2$ | absolute and half-squared errors averaged over examples |
| $n,k$ | example and output counts |

$$
L_2=\frac{\|Z-Y\|_F^2}{2n},\quad L_1=\frac1n\sum_{ij}|Z_{ij}-Y_{ij}|\tag{1}
$$

At fixed input write $Y-t=(Y-\mu)+(\mu-t)$. The expected cross term vanishes. For absolute error the slope away from atoms is the probability below the prediction minus the probability above it.

$$
E[(Y-t)^2]=\operatorname{Var}(Y)+(\mu-t)^2\tag{2}
$$

Squared error selects the mean. Absolute error selects a median. For mutually exclusive classes use $P=\operatorname{softmax}(Z)$ by row and cross entropy $-\sum_{ij}Y_{ij}\log P_{ij}/n$. For independent binary outcomes apply binary cross entropy separately.

**Key assumptions.** The conditional mean calculation requires a finite second moment. Cross entropy assumes target rows represent valid distributions.

#### Worked example

Find entry $(1,1)$ of **Selected rows** by pairing the first row of **Class targets** with the first column of **Class logits**. Predict the output shape first.

![Class targets times Class logits gives Selected rows.](../diagrams/matrix/03_loss_functions.svg)

$$
\begin{bmatrix}1&0\\0&1\end{bmatrix}\quad\times\quad\begin{bmatrix}-1&-2\\-3&-1\end{bmatrix}=\begin{bmatrix}-1&-2\\-3&-1\end{bmatrix}\tag{3}
$$

The first entry is $(1)(-1) + (0)(-3)=-1$. Treat the second matrix as illustrative negative scores before normalization. The diagonal picks matched class scores. For actual cross entropy subtract the log normalizer of each score row before selecting.

### 5. Key Hyperparameters & Trade-offs

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Huber threshold | where quadratic cost becomes linear | weak central curvature region | sensitivity to outliers |

**Strength.** Directly encodes the prediction target.

**Limitation.** A mismatched objective can optimize the wrong statistic.

**Time and space.** Computing losses and gradients for $n$ rows and $k$ entries takes $O(nk)$ work and at most $O(nk)$ memory.

### 6. Practical Checks & Companion Notebook

**Experiment.** Compare mean and median predictions on a skewed sample. Normalize the classification scores and calculate cross entropy two ways.

**Sanity check.** The minimum moves with the cost assigned to outliers. Rescale the curves before comparing their shapes.

[Open the problem set](../notebooks/03_loss_functions.ipynb)

### 7. Interview / Exam One-Liners & Connections

**Self-test.** Why does cross entropy reward calibrated probabilities?

<details>
<summary>Worked argument</summary>

If true class probabilities are $p$ and a proposed distribution is $q$, expected log loss is $H(p)+\operatorname{KL}(p\Vert q)$. The entropy term is fixed. The divergence is nonnegative and vanishes at equality.

</details>

**Related topics.** [Forward Propagation and Backpropagation](../notes/04_backpropagation.md) · [Vision Losses](../notes/15_vision_losses.md)
