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

Squared error selects the mean. For $E|Y|<\infty$, the left and right slopes of $E|Y-t|$ are $2P(Y<t)-1$ and $2P(Y\le t)-1$. Each observation at $t$ contributes slopes $-1$ and $+1$ respectively, and all difference quotients are bounded by one. Convexity makes $t$ optimal exactly when these slopes bracket zero, or $P(Y<t)\le 1/2\le P(Y\le t)$. This includes tied medians. For mutually exclusive classes use $P=\operatorname{softmax}(Z)$ by row and cross entropy $-\sum_{ij}Y_{ij}\log P_{ij}/n$. For independent binary outcomes apply binary cross entropy separately.

**Key assumptions.** The conditional mean calculation requires a finite second moment. Cross entropy assumes target rows represent valid distributions.

## 3. A worked example

The following targets repeat class zero on examples one and three. Predict which contributes the larger loss and why.

$$
Y=\begin{bmatrix}1&0\\0&1\\1&0\end{bmatrix},\quad
Z=\begin{bmatrix}\log 3&0\\0&\log 4\\0&\log 2\end{bmatrix}.\tag{3}
$$

![Three targets select probabilities 3/4, 4/5 and 1/3 from the corresponding rows. The third row contributes the largest loss.](../diagrams/matrix/03_loss_functions.svg)

For one row of logits $z$ and a distribution $y$ with $\sum_j y_j=1$, let $m=\max_j z_j$. Subtracting $m$ multiplies every exponential by the same factor $e^{-m}$, which cancels in softmax. The largest exponential is now one, so we avoid overflow.

$$
\log p_j=(z_j-m)-\log\sum_k e^{z_k-m},
\qquad \ell=-\sum_j y_j\log p_j=\log\sum_k e^{z_k}-\sum_j y_j z_j.
$$

For a one-hot target only the log probability of its class survives. Rows one and three both select the first class, with probabilities $3/4$ and $1/3$. Row two selects the second class with probability $4/5$. The third example therefore incurs the largest loss. The product of the selected probabilities is $1/5$, giving a mean loss of $(\log 5)/3$.

### Why does the gradient have zero row sums?

Differentiate the log normalizer with respect to $z_j$. Its derivative is $e^{z_j}/\sum_k e^{z_k}=p_j$. The linear term contributes $-y_j$, so averaging over the three examples gives

$$
\nabla_Z L=\frac{P-Y}{3}=
\frac13\begin{bmatrix}-1/4&1/4\\1/5&-1/5\\-2/3&2/3\end{bmatrix}.
$$

Each row sums to zero. Adding a constant to every logit in a row leaves its probabilities unchanged, so the directional derivative along that shift vanishes.

**Independent identity.** The diagonal of $Y(\log P)^\top$ contains the three row dot products. Computing $-\operatorname{tr}(Y(\log P)^\top)/3$ gives the same mean loss, but creates a $3\times3$ matrix. The elementwise calculation sums only the needed terms and scales linearly with batch size.

## 4. Why does cross entropy reward calibrated probabilities?

If true class probabilities are $p$ and a proposed distribution is $q$, expected log loss is $H(p)+\operatorname{KL}(p\Vert q)$. Indeed, split $-\log q_j=-\log p_j+\log(p_j/q_j)$ on the support $S=\{j:p_j>0\}$. If $q_j=0$ there, the loss is infinite. Otherwise $-\log u\ge 1-u$ gives $\sum_{j\in S}p_j\log(p_j/q_j)\ge 1-\sum_{j\in S}q_j\ge0$. Equality requires $q_j=p_j$ throughout $S$, leaving no mass outside it.

### Which loss is sensitive to a single outlier?

Fit a constant $c$ to $0,1,20$. Differentiate half the sum of squared errors and examine the slope of the absolute error sum between observations.

$$
3L'_2(c)=3c-21,\qquad 3L'_1(c)=\sum_{y\in\{0,1,20\}}\operatorname{sign}(c-y)\quad(c\ne y).\tag{4}
$$

The first optimum is 7. The slope of $3L_1$ jumps from $-1$ to $1$ at the median $1$. Moving 20 even farther right changes only the squared-loss solution.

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
2. Permute the three logit rows while leaving the targets fixed. Which swaps leave the mean cross entropy unchanged? Prove your answer.
3. Compare mean and median predictions on a skewed sample. Normalize the classification scores and calculate cross entropy two ways.

[Work through the calculations](../notebooks/03_loss_functions.ipynb) · [Forward Propagation and Backpropagation](../notes/04_backpropagation.md) · [Vision Losses](../notes/15_vision_losses.md)

Further reading · [Stanford CS229 lecture notes](https://cs229.stanford.edu/notes2022fall/main_notes.pdf)
