# 04.6.a · Isolation Forest

[Module index](../README.md) · [Prerequisites and symbols](../REVISION.md#notation) · [Companion notebook](../notebooks/42_isolation_forest.ipynb)

## 1. Why normalize the number of splits?

A point in a sample of 256 rows usually takes more questions to isolate than a point among 16. A raw path length has little meaning without the sample size.

Isolation Forest flags points that random partitions separate unusually quickly.

```text
                    split
                 /         \
            isolated       split
            depth 1       /     \
                        ...     ...
```

## 2. Mathematical formulation

Rows of $X\in\mathbb R^{n\times d}$ are observations $x_i^\top$ with $d$ features. $X^\top$ denotes the transpose of $X$ and $\mathbf1$ is a column of ones.

| Symbol | Meaning and dimensions |
|---|---|
| $\psi$ | Tree sample size |
| $T$ | Tree count |
| $H$ | Corrected depths for $q$ queries, $q\times T$ |
| $c(m)$ | Expected search correction for $m$ observations |

$$
\bar h=H\mathbf1_T/T,\qquad s(x)=2^{-\bar h(x)/c(\psi)}\qquad\tag{1}
$$

Write each corrected path as the number of splits plus an estimate of how many additional splits a non-singleton leaf still needs. $H$ stores those lengths before averaging. The normalization $c(\psi)$ requires an initial sample size $\psi\ge2$ since $c(1)=0$.

$$
c(m)=2\sum_{j=1}^{m-1}1/j-2(m-1)/m\qquad\tag{2}
$$

No global loss is minimized. At a leaf of size $m$, add $c(m)$ to its depth, with $c(1)=0$. Dividing average depth by $c(\psi)$ compares it with random search. When the mean path length equals the reference correction, the score is $1/2$. Shorter paths raise the score. Use the negative of a library normality score when necessary.

## 3. Growth of the reference depth

In an idealized tree, choose a split rank uniformly from $1,\ldots,m-1$ and follow a uniformly selected observation. For a split into sizes $j$ and $m-j$ the left branch has probability $j/m$. Averaging both branches by symmetry gives

$$
c(m)=1+\frac{2}{m(m-1)}\sum_{j=1}^{m-1}j\,c(j),\qquad m\ge2.
$$

Multiply by $m(m-1)$ and subtract this equation from its counterpart at $m+1$. The surviving summand $2mc(m)$ gives $m(m+1)(c(m+1)-c(m))=2m$. Summing from $c(1)=0$ with $c(2)=1$ recovers the harmonic formula. Actual random cuts in feature space need not have uniform split ranks.

Write $H_m=\sum_{j=1}^m 1/j$. The idealized search-tree correction simplifies because $H_{m-1}=H_m-1/m$.

$$
c(m)=2H_m-2,\qquad c(m+1)-c(m)=\frac{2}{m+1}.\qquad\tag{3}
$$

Since $1/x$ decreases, integration bounds $c(2m)-c(m)=2\sum_{j=m+1}^{2m}1/j$ between $2\log((2m+1)/(m+1))$ and $2\log 2$. Both bounds approach $2\log 2$. Doubling sample size therefore adds roughly a constant to the reference depth. This is a reference model, and the observed depth distribution still depends on the data.

## 4. A worked example

![Tree depths multiplied by Sum weights gives Depth sums.](../diagrams/42_isolation_forest.svg)

Find entry $(2,1)$ of **Depth sums**. Predict the shape before multiplying. Rows and columns in the diagram start at 1.

$$
\begin{bmatrix}1&2&3\\4&4&4\end{bmatrix}\quad\times\quad\begin{bmatrix}1\\1\\1\end{bmatrix}=\begin{bmatrix}6\\12\end{bmatrix}\qquad\tag{4}
$$

The means are 2 and 4. With a common reference depth the first row gets the larger anomaly score. Doubling the mean depth squares its score.

## 5. Algorithm and assumptions

1. Draw a subsample per tree.
2. Split a random varying feature at a random value.
3. Average corrected isolation depths and rank short paths.

**When to use it.** Mixed-scale numeric anomaly screening. Anomalies are few and easy to isolate along measured axes.

**A point to watch.** An isolation score is not the probability of fraud.

## 6. Experimental design

**Preprocessing Required:** Keep numeric units consistent. Fit any standardization only on the reference sample.

**Evaluation design:** Fit the score on reference observations, then set the alarm threshold using separate calibration rows. Measure false alarms and detection on a third sample. Larger lab scores indicate greater abnormality.

**Sanity Check:** Compare score rankings across seeds and identify the rows with the highest isolation scores.

**Question for the experiment.** How do the false alarm rate and recall change as trees are added? Which variability does adding trees address?

<details>
<summary>Parameter choices, trade-offs and computational cost</summary>

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Sample size | Resolution | Misses structure | More computation |
| Trees | Averaging | Unstable ranks | Higher latency |

**Strengths (Pros):**

- No distance metric
- Fast scoring

**Weaknesses (Cons):**

- Axis-aligned bias
- Random variability

**Time & Space Complexity:** Balanced fitting is about $O(T\psi\log\psi)$ split work and $O(T\psi)$ nodes. Scoring costs $O(T\log\psi)$.

</details>

## 7. Problems

1. If mean depth equals twice the normalizing correction, what score results?
2. Derive the exact depth increment and approximate the change from doubling a large sample.
3. Compare the exact change at sizes 16 and 1024 with the logarithmic approximation.

<details>
<summary>Solution to problem 1</summary>

The score is $2^{-2}=0.25$.

</details>

[Work through problems 2 and 3 in Colab](../notebooks/42_isolation_forest.ipynb) · [One-Class SVM](43_one_class_svm.md) · [Local Outlier Factor (LOF)](44_lof.md)
