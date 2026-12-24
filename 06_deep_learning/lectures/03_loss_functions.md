# 06.1c · Loss Functions

[Module](../README.md) · [Notation](../REVISION.md#notation) · [Study note](../notes/03_loss_functions.md) · [Full lecture](../lectures/03_loss_functions.md) · [Problem set](../notebooks/03_loss_functions.ipynb)

**Syllabus coverage.** Loss Functions

## 1. What quantity does a loss ask the network to predict?

A trip usually takes ten minutes but occasionally takes an hour. A prediction minimizing squared errors differs from a typical trip duration.

A loss measures the cost of a prediction. Its population optimum determines what a perfectly trained predictor estimates.

![network output → compare target → reduce over batch → differentiate](../diagrams/03_loss_functions.svg)

## 2. Mathematical formulation

Ask which prediction should win if the same input has several plausible outcomes. Averaging losses over these outcomes determines what the network estimates.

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

## 3. A worked example

Find entry $(1,1)$ of **Selected rows** by pairing the first row of **Class targets** with the first column of **Class logits**. Predict the output shape first.

![Class targets times Class logits gives Selected rows.](../diagrams/matrix/03_loss_functions.svg)

$$
\begin{bmatrix}1&0\\0&1\end{bmatrix}\quad\times\quad\begin{bmatrix}-1&-2\\-3&-1\end{bmatrix}=\begin{bmatrix}-1&-2\\-3&-1\end{bmatrix}\tag{3}
$$

The first entry is $(1)(-1) + (0)(-3)=-1$. Treat the second matrix as illustrative negative scores before normalization. The diagonal picks matched class scores. For actual cross entropy subtract the log normalizer of each score row before selecting.

## 4. Why does cross entropy reward calibrated probabilities?

If true class probabilities are $p$ and a proposed distribution is $q$, expected log loss is $H(p)+\operatorname{KL}(p\Vert q)$. The entropy term is fixed. The divergence is nonnegative and vanishes at equality.

### Which loss is sensitive to a single outlier?

Fit a constant $c$ to $0,1,20$. Differentiate half the sum of squared errors and examine the slope of the absolute error sum between observations.

$$
3L'_2(c)=3c-21,\qquad 3L'_1(c)=\sum_{y\in\{0,1,20\}}\operatorname{sign}(c-y)\quad(c\ne y).\tag{4}
$$

The first optimum is 7. The second slope jumps from −1 to 1 at the median 1. Moving 20 even farther right changes only the squared-loss solution.

## 5. Design choices and computational cost

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Huber threshold | where quadratic cost becomes linear | weak central curvature region | sensitivity to outliers |

**Strength.** Directly encodes the prediction target.

**Limitation.** A mismatched objective can optimize the wrong statistic.

**Time and space.** Computing losses and gradients for $n$ rows and $k$ entries takes $O(nk)$ work and at most $O(nk)$ memory.

## 6. Experiment

Compare mean and median predictions on a skewed sample. Normalize the classification scores and calculate cross entropy two ways.

<details>
<summary>Interpret the result</summary>

The minimum moves with the cost assigned to outliers. Rescale the curves before comparing their shapes.

</details>

## 7. Problem set

1. Why does cross entropy reward calibrated probabilities?
2. Find entry $(1,1)$ of **Selected rows** by pairing the first row of **Class targets** with the first column of **Class logits**. Predict the output shape first.
3. Compare mean and median predictions on a skewed sample. Normalize the classification scores and calculate cross entropy two ways.

[Work through the calculations](../notebooks/03_loss_functions.ipynb) · [Forward Propagation and Backpropagation](../notes/04_backpropagation.md) · [Vision Losses](../notes/15_vision_losses.md)

Further reading · [Stanford CS229 lecture notes](https://cs229.stanford.edu/notes2022fall/main_notes.pdf)
