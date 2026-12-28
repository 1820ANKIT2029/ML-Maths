# 04.2.f · Linear Discriminant Analysis (LDA)

[Module index](../README.md) · [Prerequisites and symbols](../REVISION.md#notation) · [Companion notebook](../notebooks/17_lda.ipynb)

## 1. Which direction best separates two labeled groups?

A large feature may vary just as much inside each species as it does across species. Given species labels, we can ask which projection separates the means relative to the noise. This comparison requires supervision.

Fisher LDA uses known class labels to learn directions separating class centers.

```text
class A   o   |   x    class B
          o   |   x
          o   |   x
          <------->    separation along x
```

## 2. Mathematical formulation

Rows of $X\in\mathbb R^{n\times d}$ are observations $x_i^\top$ with $d$ features. $X^\top$ denotes the transpose of $X$ and $\mathbf1$ is a column of ones.

| Symbol | Meaning and dimensions |
|---|---|
| $K,n_c$ | Class count and class size |
| $\mu_c,\mu$ | Class and overall feature means |
| $S_W,S_B$ | Within and between scatter, $d\times d$ |
| $w$ | Projection vector |

$$
z_i=w^\top x_i\qquad\tag{1}
$$

For projected data $z_i$, the numerator measures variation among projected class means. The denominator measures the variation left within each class. Rescaling $w$ multiplies both by the same amount squared, so a length constraint can be imposed without changing the ratio.

$$
\max_w\frac{w^\top S_Bw}{w^\top S_Ww}\qquad\tag{2}
$$

Sum centered outer products $(x_i-\mu_{y_i})(x_i-\mu_{y_i})^\top$ for $S_W$. Sum $n_c(\mu_c-\mu)(\mu_c-\mu)^\top$ for $S_B$. Fix the denominator to one and differentiate with a multiplier $\lambda$. This gives $S_Bw=\lambda S_Ww$. For positive definite $S_W$, the substitution $v=S_W^{1/2}w$ turns the ratio into the Rayleigh quotient of $S_W^{-1/2}S_BS_W^{-1/2}$. Expanding $v$ in its eigenbasis shows the maximum equals the largest eigenvalue. A direction in the null space of $S_W$ may have positive between-class scatter, in which case the ratio has no finite value there. One option is to replace $S_W$ by $S_W+\rho I$ with $\rho>0$. Since the weighted center differences sum to zero, at most $K-1$ axes carry between-class signal.

## 3. Fisher's direction for two groups

Let $\delta$ be the difference of the class means. For $\delta=\mu_1-\mu_2$ and $n=n_1+n_2$, the two deviations from the global mean are $n_2\delta/n$ and $-n_1\delta/n$. Substitution gives $S_B=(n_1 n_2/n)\delta\delta^\top$. For positive definite within-class scatter $S_W$, put $v=S_W^{1/2}w$ and $b=S_W^{-1/2}\delta$. Cauchy–Schwarz gives

$$
\frac{(w^\top\delta)^2}{w^\top S_Ww}=\frac{(v^\top b)^2}{v^\top v}\le b^\top b.\qquad\tag{3}
$$

For distinct means equality holds exactly when $v$ is proportional to $b$. Transforming back gives $w\propto S_W^{-1}\delta$. Thus a noisy coordinate contributes less even when its mean shift is large.

## 4. A worked example

![Within residuals multiplied by Residual rows gives Within scatter.](../diagrams/17_lda.svg)

Find entry $(1,1)$ of **Within scatter**. Predict the shape before multiplying. Rows and columns in the diagram start at 1.

$$
\begin{bmatrix}-1&1&0&0\\0&0&-1&1\end{bmatrix}\quad\times\quad\begin{bmatrix}-1&0\\1&0\\0&-1\\0&1\end{bmatrix}=\begin{bmatrix}2&0\\0&2\end{bmatrix}\qquad\tag{4}
$$

The result is $2I_2$. For equally sized classes with means $(0,0)$ and $(2,0)$, $S_B$ has diagonal $(4,0)$. The horizontal direction yields ratio 2 and the vertical yields zero.

## 5. Algorithm and assumptions

1. Separate rows by known labels.
2. Compute within and between class scatter.
3. Project onto discriminant directions.

**When to use it.** Labeled multiclass tables before classification. This topic is supervised. Labels are available during fitting and shared within-class structure is informative.

**A point to watch.** Fitting discriminant axes before a split leaks labels.

## 6. Experimental design

**Preprocessing Required:** Use labeled examples for this supervised comparison. Estimate any centering or scaling from training rows.

**Evaluation design:** Fit scaling and the discriminant map on each training fold using its labels. Score the classifier on excluded labels.

**Sanity Check:** Measure classification accuracy on withheld labels.

**Question for the experiment.** Do the validation scores suggest that the extra discrimination axis helps? Check how classifier settings affect that conclusion.

<details>
<summary>Parameter choices, trade-offs and computational cost</summary>

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Dimensions | Axes kept | Loses separation | Exceeds rank limit |
| Shrinkage | Covariance stability | Singular solve | Erases anisotropy |

**Strengths (Pros):**

- Targets separation
- Compact coordinates

**Weaknesses (Cons):**

- Labels required
- Linear boundaries

**Time & Space Complexity:** Dense fitting costs $O(nd^2+d^3)$ time and $O(d^2+Kd)$ summary memory. Projection takes $O(dr)$.

</details>

## 7. Problems

1. Why can two classes produce at most one discriminant axis?
2. Prove the two-class optimum by transforming within-class scatter to the identity.
3. For diagonal scatter with entries 9 and 1 and mean gap (3, 1), compare the optimal direction with the raw mean gap.

<details>
<summary>Solution to problem 1</summary>

Their weighted center differences cancel, so both center differences lie on one line.

</details>

[Work through problems 2 and 3 in Colab](../notebooks/17_lda.ipynb) · [Randomized PCA](16_randomized_pca.md) · [Factor Analysis](18_factor_analysis.md)
