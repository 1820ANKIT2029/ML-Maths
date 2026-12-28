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

Squared error selects the mean. For $E|Y|<\infty$, the left and right slopes of $E|Y-t|$ are $2P(Y<t)-1$ and $2P(Y\le t)-1$. Each observation at $t$ contributes slopes $-1$ and $+1$ respectively, and all difference quotients are bounded by one. Convexity makes $t$ optimal exactly when these slopes bracket zero, or $P(Y<t)\le 1/2\le P(Y\le t)$. This includes tied medians. For mutually exclusive classes use $P=\operatorname{softmax}(Z)$ by row and cross entropy $-\sum_{ij}Y_{ij}\log P_{ij}/n$. For independent binary outcomes apply binary cross entropy separately.

**Key assumptions.** The conditional mean calculation requires a finite second moment. Cross entropy assumes target rows represent valid distributions.

#### Worked example

Given three examples, two classes and labels $(0,1,0)$, compute each true-class probability and the mean cross entropy. Why does selecting a class require a separate choice in each row?

$$
Y=\begin{bmatrix}1&0\\0&1\\1&0\end{bmatrix},\quad
Z=\begin{bmatrix}\log 3&0\\0&\log 4\\0&\log 2\end{bmatrix}.\tag{3}
$$

![Three targets select probabilities 3/4, 4/5 and 1/3 from the corresponding rows. The third row contributes the largest loss.](../diagrams/matrix/03_loss_functions.svg)

For each row, exponentiate the logits and divide by their row sum. For instance, the last row gives $(1,2)/3$. Its label is class zero, so its target probability is $1/3$ even though the model prefers class one.

$$
P=\begin{bmatrix}3/4&1/4\\1/5&4/5\\1/3&2/3\end{bmatrix},
\qquad
L=-\frac{\log(3/4)+\log(4/5)+\log(1/3)}{3}
=\frac{\log 5}{3}\approx0.5365.
$$

**Shape check.** $Y$ and $\log P$ both have shape $3\times2$. Multiply corresponding entries and sum across classes in each row. The resulting three losses are $-\log(3/4)$, $-\log(4/5)$ and $-\log(1/3)$. A matrix product $Y\log P$ would have incompatible inner dimensions.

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

If true class probabilities are $p$ and a proposed distribution is $q$, expected log loss is $H(p)+\operatorname{KL}(p\Vert q)$. Indeed, split $-\log q_j=-\log p_j+\log(p_j/q_j)$ on the support $S=\{j:p_j>0\}$. If $q_j=0$ there, the loss is infinite. Otherwise $-\log u\ge 1-u$ gives $\sum_{j\in S}p_j\log(p_j/q_j)\ge 1-\sum_{j\in S}q_j\ge0$. Equality requires $q_j=p_j$ throughout $S$, leaving no mass outside it.

</details>

**Related topics.** [Forward Propagation and Backpropagation](../notes/04_backpropagation.md) · [Vision Losses](../notes/15_vision_losses.md)
