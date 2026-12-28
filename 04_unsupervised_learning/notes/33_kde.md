# 04.4.a · Kernel Density Estimation (KDE)

[Module index](../README.md) · [Prerequisites and symbols](../REVISION.md#notation) · [Companion notebook](../notebooks/33_kde.ipynb)

## 1. What distribution do we sample from a smoothed histogram of observations?

An instrument records a small cloud of points. A simple simulator chooses a recorded point uniformly and adds fresh measurement noise. We can describe exactly how much extra variation this creates.

KDE estimates a smooth density by averaging a small probability bump around each observation.

```text
sample bumps     /\        /\
               /    \    /    \
                   x1      x2
query density = average of both bump heights
```

## 2. Mathematical formulation

Rows of $X\in\mathbb R^{n\times d}$ are observations $x_i^\top$ with $d$ features. $X^\top$ denotes the transpose of $X$ and $\mathbf1$ is a column of ones.

| Symbol | Meaning and dimensions |
|---|---|
| $h$ | Positive smoothing length |
| $K$ | Nonnegative kernel integrating to one |
| $B$ | Query by training contribution matrix $q\times n$ |
| $u_a$ | Query vector of dimension $d$ |

$$
\hat p(u)=\frac1{nh^d}\sum_i K((u-x_i)/h)\qquad\tag{1}
$$

The argument $(u-x_i)/h$ measures distance from observation $i$ in bandwidth units. The dimension factor $h^d$ converts the kernel's volume back to the units of the original features. The validation score below is mean log density, which we maximize over bandwidths.

$$
L(h)=\frac1q\sum_a\log\hat p_{\rm train}(u_a)\qquad\tag{2}
$$

For the Gaussian kernel $K(v)=(2\pi)^{-d/2}e^{-\|v\|^2/2}$ define $B_{ai}=K((u_a-x_i)/h)/h^d$. Then $\hat p=B\mathbf1_n/n$. Substitution $u=x_i+hv$ multiplies volume by $h^d$, canceling the denominator, so every bump integrates to one. Select $h$ by maximizing held-out log density. Use log-sum-exp for tiny contributions.

## 3. Smoothing adds covariance

Let $I$ be a uniform index and $\epsilon$ an independent standard Gaussian vector. Conditional on $I=i$, $Y=x_I+h\epsilon$ has the Gaussian kernel centered at $x_i$. Averaging over $I$ gives the KDE. Let $\bar x$ denote the empirical mean.

$$
E[Y]=\bar x,\qquad \operatorname{Cov}(Y)=\frac1n\sum_i(x_i-\bar x)(x_i-\bar x)^\top+h^2 I_d.\qquad\tag{3}
$$

The centered cross terms vanish by independence. The denominator is $n$ because we are computing the covariance of the discrete empirical distribution. Every unit direction gains variance $h^2$.

## 4. A worked example

![Kernel values multiplied by Mixture weights gives Average shape.](../diagrams/33_kde.svg)

Find entry $(1,1)$ of **Average shape**. Predict the shape before multiplying. Rows and columns in the diagram start at 1.

$$
\begin{bmatrix}1&1/2\\1/2&1\end{bmatrix}\quad\times\quad\begin{bmatrix}1/2\\1/2\end{bmatrix}=\begin{bmatrix}3/4\\3/4\end{bmatrix}\qquad\tag{4}
$$

For samples at 0 and $\sqrt{2\log 2}$, evaluating at the samples with $h=1$ gives the displayed exponential factors. Multiply each average by $1/\sqrt{2\pi}$ to obtain density about 0.299.

## 5. Algorithm and assumptions

1. Select a bandwidth h.
2. Evaluate a normalized kernel at each training offset.
3. Average contributions to estimate query density.

**When to use it.** Low-dimensional continuous data with unknown distribution shape. Samples come from a continuous density and the scale is comparable across axes.

**A point to watch.** A density can exceed one. Probability requires integration.

## 6. Experimental design

**Preprocessing Required:** Use common measurement units and finite inputs. A density changes with units, so compare models on the same scale.

**Evaluation design:** Fit each candidate density on training folds. Compare $\frac1m\sum_{i=1}^m\log p(x_i)$ on $m$ excluded rows. Larger values mean more predictive probability density.

**Sanity Check:** Compare validation log density and inspect modes at both extremes of bandwidth.

**Question for the experiment.** Which bandwidth maximizes held-out log density? Explain how the added variance affects the shape of the estimate.

<details>
<summary>Parameter choices, trade-offs and computational cost</summary>

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Bandwidth | Smoothness | Spikes | Merged peaks |
| Validation folds | Bandwidth evidence | Variable choice | More fits |

**Strengths (Pros):**

- Flexible shape
- Normalized density

**Weaknesses (Cons):**

- Slow many queries
- High-dimensional sparsity

**Time & Space Complexity:** Storing samples takes $O(nd)$ space and time. A direct query costs $O(nd)$ time with $O(n)$ temporary weights.

</details>

## 7. Problems

1. How does doubling the bandwidth change a two-dimensional Gaussian bump at its center?
2. Derive the mean and covariance of a sample from a Gaussian KDE.
3. Draw a point uniformly from the set {-1, 1} and add independent noise of standard deviation 0.5. Check the resulting variance.

<details>
<summary>Solution to problem 1</summary>

The shape factor at zero is unchanged and $h^2$ quadruples, so the height becomes one quarter.

</details>

[Work through problems 2 and 3 in Colab](../notebooks/33_kde.ipynb) · [Parzen Windows](34_parzen_windows.md) · [Gaussian Mixture Density](35_gaussian_mixture.md)
