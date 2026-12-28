# 04.2.h · Independent Component Analysis (ICA)

[Module index](../README.md) · [Prerequisites and symbols](../REVISION.md#notation) · [Companion notebook](../notebooks/19_ica.ipynb)

## 1. Why can two uncorrelated recordings still be mixtures?

Two microphones hear the same two speakers in different proportions. Neither recording is a target. We would like to infer the signals that produced both. PCA lets us rotate and rescale the measurements until their covariance is the identity. We still have to decide which rotation, if any, corresponds to the original sources.

ICA separates mixtures by finding statistically independent signals.

```text
source 1 --+--> mix 1 = s1 + s2 --+-> half sum -> source 1
source 2 --+--> mix 2 = s1 - s2 --+-> half gap -> source 2
```

## 2. Mathematical formulation

Rows of $X\in\mathbb R^{n\times d}$ are observations $x_i^\top$ with $d$ features. $X^\top$ denotes the transpose of $X$ and $\mathbf1$ is a column of ones.

| Symbol | Meaning and dimensions |
|---|---|
| $S$ | Independent source columns $n\times r$ |
| $A$ | Mixing matrix $d\times r$ |
| $U$ | Whitened data $n\times r$ |
| $w$ | Unit extraction direction |

$$
X=SA^\top,\qquad \hat s=Uw\qquad\tag{1}
$$

Whitening makes the sample covariance approximately the identity. Any orthogonal rotation then preserves that covariance. To choose a rotation, the nonlinear contrast compares each projection to a standard Gaussian $v$ rather than measuring variance again.

$$
\max_{\|w\|=1}|E[G(w^\top u)]-E[G(v)]|^2\qquad\tag{2}
$$

Here $v$ is standard normal, $u$ one whitened row and $G$ a smooth contrast such as log cosh. Put $h(w)=E[G(w^\top u)]-E[G(v)]$ and $g=G'$. Differentiation gives $a=\nabla h=E[ug(w^\top u)]$, so the displayed objective has gradient $2h(w)a$. At a constrained stationary point with $h(w)\ne0$, the unit-sphere condition gives $a=\beta w$ with $\beta=w^\top a$.

For a FastICA step, hold the current multiplier fixed and approximate the Jacobian of $a$ by $E[uu^\top g'(w^\top u)]\approx I E[g'(w^\top u)]$. Whitening motivates this approximation without guaranteeing equality. Write $c=E[g'(w^\top u)]$. When $c\ne\beta$, an approximate Newton step for $a-\beta w=0$ gives $w-(a-\beta w)/(c-\beta)=(cw-a)/(c-\beta)$. Up to scale and sign its sample form is $U^\top g(Uw)/n-\operatorname{mean}(g'(Uw))w$. Restart if the candidate direction vanishes. Normalize and orthogonalize to prevent duplicate directions.

## 3. What independence adds after whitening

Consider a square invertible mixing matrix $A$ and centered column observations $x=As$. Suppose the sources are independent with unit variances. Then $E[xx^\top]=AA^\top$. Choose a whitening matrix $B$ satisfying $BAA^\top B^\top=I$. The whitened measurement $u=Bx$ is an orthogonal mixture $Os$ with $O=BA$.

Every further orthogonal rotation preserves this identity covariance. To see what that calculation misses, let $s_1,s_2$ be independent random signs, each equally likely to be $-1$ or $1$. Set

$$
u_1=(s_1+s_2)/\sqrt2,\qquad u_2=(s_1-s_2)/\sqrt2.\qquad\tag{3}
$$

Their product is always zero. Their covariance is therefore zero, yet knowing that $u_1$ is nonzero tells us exactly that $u_2$ is zero. In particular $E[u_1^2u_2^2]=0$ whereas $E[u_1^2]E[u_2^2]=1$. An objective sensitive to more than second moments can distinguish the rotations.

There is also a likelihood route. For a proposed inverse mixing matrix $W$ and independent source densities $p_j$, change of variables yields

$$
\ell(W)=n\log|\det W|+\sum_{i,j}\log p_j(w_j^\top x_i).\qquad\tag{4}
$$

The determinant corrects the volume change. Gaussian sources with equal variance yield the same likelihood for every orthogonal rotation. Even when independence identifies the directions, exchanging their order or reversing a sign preserves the interpretation if the source distributions are correspondingly relabeled or reflected.

## 4. A worked example

![Mixtures multiplied by Unmix gives Sources.](../diagrams/19_ica.svg)

Find entry $(1,2)$ of **Sources**. Predict the shape before multiplying. Rows and columns in the diagram start at 1.

$$
\begin{bmatrix}3&-1\\1&3\end{bmatrix}\quad\times\quad\begin{bmatrix}1/2&1/2\\1/2&-1/2\end{bmatrix}=\begin{bmatrix}1&2\\2&-1\end{bmatrix}\qquad\tag{5}
$$

If the channels are sum and difference, adding and subtracting them and dividing by two recovers source rows $(1,2)$ and $(2,-1)$. The example uses a known inverse to isolate the algebra.

## 5. Algorithm and assumptions

1. Center and whiten observations.
2. Search for non-Gaussian projections.
3. Decorrelate components after each update.

**When to use it.** Linear mixtures of independent non-Gaussian signals. Independent sources, full column rank and at most one Gaussian source.

**A point to watch.** Different signs or permutations do not imply different source recovery.

## 6. Experimental design

**Preprocessing Required:** Keep the original units when magnitudes already mean the same thing. Estimate any centering or scaling from training rows.

**Evaluation design:** For each fold, learn the representation on training rows and freeze it on validation rows. Compare pairwise distance distortion for projection, absolute source correlation for ICA, log likelihood for factor analysis and reconstruction error otherwise.

**Sanity Check:** Match recovered and simulated signals by absolute correlation.

**Question for the experiment.** The lab matches recovered signals to simulated sources. Explain why matching columns in their original order could make a correct separation look poor.

<details>
<summary>Parameter choices, trade-offs and computational cost</summary>

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Components | Source count | Merges signals | Unstable noise axes |
| Tolerance | Stopping | Slow termination | Crude solution |

**Strengths (Pros):**

- Separates sources
- Uses higher moments

**Weaknesses (Cons):**

- Sign and order ambiguity
- Sensitive to initialization

**Time & Space Complexity:** After whitening, each parallel iteration costs $O(nr^2+r^3)$ and $O(nr+r^2)$ space. Transform costs $O(dr)$.

</details>

## 7. Problems

1. Why is whitening insufficient for independent Gaussian sources?
2. Exhibit uncorrelated dependent variables using the four equally likely pairs of signs. Show which fourth-order quantity distinguishes them from the sources.
3. Enumerate the source distribution exactly. Rotate it and compare both covariance and the fourth-order cross moment without using a statistical test.

<details>
<summary>Solution to problem 1</summary>

Every rotation of whitened Gaussian coordinates gives the same joint law. No higher-order signal fixes the original orientation.

</details>

[Work through problems 2 and 3 in Colab](../notebooks/19_ica.ipynb) · [Principal Component Analysis (PCA)](12_pca.md) · [Normalizing Flows](36_normalizing_flows.md)

Further reading · [Stanford CS229 — Independent Component Analysis (ICA)](https://cs229.stanford.edu/notes_archive/cs229-notes11.pdf)
