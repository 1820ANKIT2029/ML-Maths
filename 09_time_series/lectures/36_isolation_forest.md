# 09.5b · Isolation Forest on Time Windows

[Module](../README.md) · [Notation](../REVISION.md#notation) · [Study note](../notes/36_isolation_forest.md) · [Lecture](../lectures/36_isolation_forest.md) · [Notebook](../notebooks/36_isolation_forest.ipynb)

**Syllabus coverage.** Isolation Forest on windows

## 1. Can an unusual shape be detected even without labelled faults?

Represent each recent stretch of a sensor trace by one point. Random cuts tend to isolate rare windows after fewer questions than typical windows. This makes a forest useful when several kinds of unusual behavior coexist.

![Isolation Forest on Time Windows · Window score and Cutoff](../diagrams/36_isolation_forest.svg)

A single spike can affect several adjacent windows. Merge nearby alerts before counting events.

## 2. Mathematical formulation and derivation

| Symbol | Meaning and shape |
|---|---|
| $y_t$ | sensor observation |
| $w$ | window length |
| $X$ | matrix with one window per row |
| $n$ | number of rows |
| $\psi$ | subsample size per tree |
| $h_b(x)$ | adjusted path length of row x in tree b |
| $B$ | tree count |

$$
X_{ij}=y_{i+j-1},\quad X\in\mathbb R^{n\times w},\qquad s(x)=2^{-\frac{\sum_{b=1}^B h_b(x)}{B c(\psi)}}\tag{1}
$$

In each tree pick a varying feature and a random threshold within its observed range. Continue until isolation or a depth cap. A leaf containing $m$ rows uses a reference search tree with $m-1$ random-order keys and $m$ external leaves. Choose one external leaf uniformly. With $c(1)=0$, a uniform root rank gives left and right leaf counts $j,m-j$ for $1\le j<m$. Weighting each subtree by its leaf fraction gives $c(m)=1+\frac{2}{m(m-1)}\sum_{j=1}^{m-1}j c(j)$. Multiply by $m(m-1)$ and subtract the preceding recurrence to obtain $c(m)-c(m-1)=2/m$ for $m\ge2$, starting with $c(2)=1$. Summing the differences gives the correction below.

$$
c(m)=2\sum_{j=1}^{m-1}\frac1j-\frac{2(m-1)}m,\quad m\ge1,\qquad \bar h=H\mathbf1_B/B\tag{2}
$$

H holds one path per row and tree. The all-ones vector averages the columns. Require subsample size $\psi\ge2$ for a positive denominator. A mean path equal to $c(\psi)$ gives score 0.5. Libraries may approximate the harmonic sum and reverse the sign. Calibrate on a later healthy block. Assign each score to the last sample in its window.

## 3. A worked example

Multiply **Path lengths** by **Tree weights**. Predict the dimensions of **Mean path** and compute its top-left entry.

![Path lengths times Tree weights gives Mean path](../diagrams/matrix/36_isolation_forest.svg)

$$
\begin{bmatrix}2&4\\5&5\end{bmatrix}\quad\times\quad\begin{bmatrix}1/2\\1/2\end{bmatrix}=\begin{bmatrix}3\\5\end{bmatrix}\tag{3}
$$

The first entry is $(2)(1/2) + (4)(1/2)=3$. The first window has mean depth three. Its score exceeds that of the depth-five window for the same subsample size.

### How does one extra split affect the anomaly score?

Let d be a row's average isolation depth. Divide its score at depth $d+1$ by the score at depth d. Assume every tree contributes one extra level.

$$
\frac{s(d+1)}{s(d)}=2^{-1/c(\psi)}\tag{4}
$$

When the reference path length is four, one extra split multiplies the score by roughly 0.84. Thus the same depth difference has different effects at different subsample sizes.

## 4. What happens if every window is centered separately?

A uniform level shift vanishes inside a shifted window. Keep the original window mean as an additional feature when level matters.

### How many trailing windows can include an isolated interior spike?

For stride one the spike appears in w successive windows. A pointwise alert count may overstate the event count by that factor.

## 5. Design choices and computational cost

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Window length | time context | shape information lost | irrelevant coordinates dilute faults |

**Strength.** Random partitions can capture nonlinear combinations without labels.

**Assumptions and limitations.** Overlapping windows are dependent and contaminated training data can normalize persistent faults.

**Time and space.** Typical balanced construction costs $O(B\psi\log\psi)$ for fixed width, storage $O(B\psi)$ and scoring $O(B\log\psi)$ per row.

## 6. Experiment

Fit a forest on early windows, choose a threshold on separate normal windows and score a later pulse.

<details>
<summary>Worked solution</summary>

Check the sign convention and look for elevated scores near the pulse. Inspect the lag before scores return to normal.

</details>

## 7. Problem set

1. What happens if every window is centered separately?
2. How many trailing windows can include an isolated interior spike?
3. Fit a forest on early windows, choose a threshold on separate normal windows and score a later pulse.

[Open the problem set](../notebooks/36_isolation_forest.ipynb) · [Statistical Process Control · CUSUM and EWMA](../notes/35_spc.md) · [LSTM Autoencoders and Reconstruction Error](../notes/37_reconstruction.md) · [MERLIN · Discord Discovery Across Lengths](../notes/41_merlin.md)

Further reading · [Isolation Forest](https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.IsolationForest.html)
