# 04.6.b · One-Class SVM

[Module index](../README.md) · [Prerequisites and symbols](../REVISION.md#notation) · [Companion notebook](../notebooks/43_one_class_svm.ipynb)

## 1. How does a kernel create a gap between normal examples?

Imagine two well-separated production settings, both acceptable. A sensor value halfway between them might indicate failure. We want a boundary that can leave that midpoint outside.

One-Class SVM learns a region containing most reference observations.

```text
normal region: score >= 0
    ( +0.15  +0.20 )         -0.50 outside
     similarity - offset
```

## 2. Mathematical formulation

Rows of $X\in\mathbb R^{n\times d}$ are observations $x_i^\top$ with $d$ features. $X^\top$ denotes the transpose of $X$ and $\mathbf1$ is a column of ones.

| Symbol | Meaning and dimensions |
|---|---|
| $\phi,w$ | Feature map and normal vector |
| $\rho$ | Boundary offset |
| $\xi_i$ | Nonnegative slack |
| $\nu$ | Trade-off in $(0,1]$ |
| $K$ | Kernel Gram matrix |

$$
f(x)=\sum_i\alpha_i k(x_i,x)-\rho\qquad\tag{1}
$$

The offset $\rho$ is the target feature score. Signed geometric distance is $f(x)/\|w\|$ when $w\ne0$. The slack $\xi_i$ permits training point $i$ to fall short. Support multipliers $\alpha_i$ determine how much each reference point contributes to a new score.

$$
\min_{w,\rho,\xi}\ \tfrac12\|w\|^2+\tfrac1{\nu n}\sum_i\xi_i-\rho\qquad\tag{2}
$$

Require $w^\top\phi(x_i)\ge\rho-\xi_i$. Write $C=1/(\nu n)$ and add $\sum_i\alpha_i(\rho-\xi_i-w^\top\phi(x_i))-\sum_i\beta_i\xi_i$ to the objective with $\alpha_i,\beta_i\ge0$. Stationarity in $w,\rho,\xi_i$ gives $w=\sum_i\alpha_i\phi(x_i)$, $\sum_i\alpha_i=1$ and $C-\alpha_i-\beta_i=0$. Substitution leaves $-\alpha^\top K\alpha/2$ to maximize, equivalently minimize $\alpha^\top K\alpha/2$ with $\mathbf1^\top\alpha=1$ and $0\le\alpha_i\le C$.

Complementary slackness gives $\beta_i\xi_i=0$ and $\alpha_i(\rho-\xi_i-(K\alpha)_i)=0$. Thus $0<\alpha_i<C$ forces $\xi_i=0$ and $\rho=(K\alpha)_i$. With no free multiplier, capped points give lower bounds on $\rho$ and zero multipliers give upper bounds. At most $\nu n$ points can have positive slack, since each such point uses the full cap and the multipliers sum to one. For query Gram rows $K_*$ scores are $K_*\alpha-\rho\mathbf1$.

## 3. An exact solution for two observations

Take training points $-1,1$ and kernel $k(x,y)=e^{-\gamma(x-y)^2}$ with $\gamma>0$. For $0<\nu<1$ symmetry gives equal dual weights. Indeed, writing them as $a,1-a$ yields

$$
\alpha^\top K\alpha=1-2(1-e^{-4\gamma})a(1-a).\qquad\tag{3}
$$

This is minimized at $a=1/2$, strictly below the cap $1/(2\nu)$. Both samples are on the boundary, so $\rho=(1+e^{-4\gamma})/2$. The midpoint score is $e^{-\gamma}-\rho$. It is positive at $\gamma=0.1$ and negative at both $\gamma=0.8$ and $\gamma=2$.

## 4. A worked example

![Similarities multiplied by Dual weights gives Raw scores.](../diagrams/43_one_class_svm.svg)

Find entry $(1,1)$ of **Raw scores**. Predict the shape before multiplying. Rows and columns in the diagram start at 1.

$$
\begin{bmatrix}1&1/2\\1/10&1/10\end{bmatrix}\quad\times\quad\begin{bmatrix}1/2\\1/2\end{bmatrix}=\begin{bmatrix}3/4\\1/10\end{bmatrix}\qquad\tag{4}
$$

Raw similarities are 0.75 and 0.1. With offset 0.6 the signed scores become 0.15 and $-0.5$. The second point lies outside.

## 5. Algorithm and assumptions

1. Scale features and compute the kernel.
2. Separate feature vectors from the origin.
3. Flag queries whose signed score is negative.

**When to use it.** Novelty detection with a mostly clean training sample. Reference data cover normal behavior.

**A point to watch.** The parameter nu does not prescribe the fraction of future anomalies.

## 6. Experimental design

**Preprocessing Required:** Keep numeric units consistent. Fit any standardization only on the reference sample.

**Evaluation design:** Fit the score on reference observations, then set the alarm threshold using separate calibration rows. Measure false alarms and detection on a third sample. Larger lab scores indicate greater abnormality.

**Sanity Check:** Check calibration false alarms as the kernel width changes.

**Question for the experiment.** How does gamma change the false alarms and recall after calibration? Distinguish the learned boundary from the calibrated threshold.

<details>
<summary>Parameter choices, trade-offs and computational cost</summary>

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| nu | Slack trade-off | Rigid coverage | Rejects many rows |
| gamma | RBF locality | Overly smooth | Tiny islands |

**Strengths (Pros):**

- Nonlinear support
- Only reference data needed

**Weaknesses (Cons):**

- Costly scaling
- Kernel sensitivity

**Time & Space Complexity:** Dense kernel construction costs $O(n^2d)$ time and $O(n^2)$ memory before optimization. An RBF query costs $O(sd)$ for $s$ support vectors.

</details>

## 7. Problems

1. What if the fitted offset increases while the kernel scores stay fixed?
2. Derive the midpoint decision for a symmetric pair using the dual and the free support vectors.
3. Evaluate the training scores and midpoint scores at three kernel widths without a library solver.

<details>
<summary>Solution to problem 1</summary>

Every signed score decreases by the same amount. The accepted region can only shrink.

</details>

[Work through problems 2 and 3 in Colab](../notebooks/43_one_class_svm.ipynb) · [Isolation Forest](42_isolation_forest.md) · [Local Outlier Factor (LOF)](44_lof.md)
