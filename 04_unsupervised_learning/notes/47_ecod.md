# 04.6.f · ECOD

[Module index](../README.md) · [Prerequisites and symbols](../REVISION.md#notation) · [Companion notebook](../notebooks/47_ecod.ipynb)

## 1. What information survives a change of measurement scale?

An instrument reports positive concentrations. Its replacement reports their logarithms. The ordering is identical, yet the numerical skewness can change.

ECOD measures how far each feature lies into either empirical tail.

```text
lower tail --+
upper tail --+-- max per feature --> add across features
skew term ---+
```

## 2. Mathematical formulation

Rows of $X\in\mathbb R^{n\times d}$ are observations $x_i^\top$ with $d$ features. $X^\top$ denotes the transpose of $X$ and $\mathbf1$ is a column of ones.

| Symbol | Meaning and dimensions |
|---|---|
| $L,R$ | Negative log lower and upper empirical probabilities of shape $q\times d$ |
| $s_j$ | Sign of training skewness |
| $U$ | Skew-based contribution |
| $a$ | Anomaly score for each query |

$$
L_{ij}=-\log\hat P(X_j\le x_{ij}),\quad R_{ij}=-\log\hat P(X_j\ge x_{ij})\qquad\tag{1}
$$

To score a low observation use its lower-tail probability. To score a high observation use the upper tail. Inclusive ranks matter for repeated values. When both tails are common, the row contributes relatively little surprise.

$$
O=\max(L,R,U),\qquad a=O\mathbf1_d\qquad\tag{2}
$$

Count ranks in the training distribution with ties included. Use $U_j=L_j$ for negative skew, $R_j$ for positive skew and $L_j+R_j$ for exactly zero skew in the PyOD convention. The elementwise maximum normally selects the rarer tail. The lab fixes training ranks and floors probabilities at $m/n$ for minimum count $m=1$ or $6$. Use nonconstant features because skewness is undefined at zero variance.

## 3. When a rank argument is sufficient

For a strictly increasing map $g$, $X_i\le x$ exactly when $g(X_i)\le g(x)$. Both inclusive tail counts and their log surprises $L,R$ survive the transformation. In this lesson's rule, for either nonzero skew sign,

$$
\max(L,R,U)=\max(L,R),\qquad U\in\{L,R\}.\qquad\tag{3}
$$

Even a sign reversal leaves this contribution unchanged. When skew is exactly zero the specified rule uses $U=L+R$, so moving into or out of this special case can change the score. For reference values $1,2,3$ and query $2$, both inclusive probabilities are $2/3$ and skewness is zero. The contribution is $2\log(3/2)$. Squaring on the positive half-line preserves both counts but makes the reference $1,4,9$ positively skewed. The contribution drops to $\log(3/2)$. Rounding can also introduce ties.

## 4. A worked example

![Feature scores multiplied by Sum weights gives Row score.](../diagrams/47_ecod.svg)

Find entry $(1,1)$ of **Row score**. Predict the shape before multiplying. Rows and columns in the diagram start at 1.

$$
\begin{bmatrix}3&1/2\\1&1\end{bmatrix}\quad\times\quad\begin{bmatrix}1\\1\end{bmatrix}=\begin{bmatrix}7/2\\2\end{bmatrix}\qquad\tag{4}
$$

A first row with log surprises 3 and 0.5 scores 3.5. A second row with two contributions of 1 scores 2. For nonzero skew a smallest tail probability $e^{-3}$ contributes 3.

## 5. Algorithm and assumptions

1. Sort each reference column.
2. Measure tail surprise on both sides.
3. Keep the stronger evidence per column and add.

**When to use it.** Wide numeric tables where a few extreme readings matter. Anomalies occupy marginal tails and reference ranks stay relevant.

**A point to watch.** Recomputing ranks on every query batch can change a point's score.

## 6. Experimental design

**Preprocessing Required:** Keep numeric units consistent. Fit any standardization only on the reference sample.

**Evaluation design:** Fit the score on reference observations, then set the alarm threshold using separate calibration rows. Measure false alarms and detection on a third sample. Larger lab scores indicate greater abnormality.

**Sanity Check:** Compare flags using the same calibration split for both tail methods.

**Question for the experiment.** How does the tail floor affect score ties and ROC AUC? Which comparisons between extreme values remain impossible?

<details>
<summary>Parameter choices, trade-offs and computational cost</summary>

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Tail floor | Resolution beyond range | Unbounded surprise | Tied extremes |
| Alarm quantile | Alert volume | Many false alarms | Reduced recall |

**Strengths (Pros):**

- No distance tuning
- Feature attribution

**Weaknesses (Cons):**

- Limited tail resolution
- Weak joint sensitivity

**Time & Space Complexity:** Sorting costs $O(dn\log n)$ time and $O(nd)$ space. Frozen-reference query time is $O(d\log n)$.

</details>

## 7. Problems

1. Can two test points beyond the largest reference value have different ranks in that column?
2. Prove invariance for strictly increasing transformations when skew is nonzero before and after. Inspect the zero-skew exception.
3. Compare inclusive tail surprises before and after a logarithm with a tied reference value.

<details>
<summary>Solution to problem 1</summary>

No. Both have upper count zero before flooring, so this feature cannot separate them.

</details>

[Work through problems 2 and 3 in Colab](../notebooks/47_ecod.ipynb) · [COPOD](46_copod.md) · [AutoEncoder-based Anomaly Detection](48_autoencoder_anomaly.md)

See the [PyOD ECOD implementation](https://pyod.readthedocs.io/en/latest/_modules/pyod/models/ecod.html) for the tail combination. The lab fixes the reference sample during scoring.
