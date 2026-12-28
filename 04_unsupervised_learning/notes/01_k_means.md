# 04.1.a.i · K-Means Clustering

[Module index](../README.md) · [Prerequisites and symbols](../REVISION.md#notation) · [Companion notebook](../notebooks/01_k_means.ipynb) · [Next lecture in the core sequence](35_gaussian_mixture.md)

## 1. What makes the average the right center?

Suppose four couriers finish their shifts at positions 1, 3, 7 and 9 along a road. We can park two vans anywhere. A courier walks to the nearer van. If we care especially about long walks, we might pay the square of each walking distance. Where should we park?

K-means represents each group by its average point.

```text
1   3        7   9
  ^            ^
mean 2       mean 8      cut at 5
```

## 2. Mathematical formulation

Rows of $X\in\mathbb R^{n\times d}$ are observations $x_i^\top$ with $d$ features. $X^\top$ denotes the transpose of $X$ and $\mathbf1$ is a column of ones.

| Symbol | Meaning and dimensions |
|---|---|
| $k$ | Group count |
| $C$ | Center matrix of shape $k\times d$, row $c_j^\top$ |
| $Z$ | One-hot assignment matrix, $n\times k$ |
| $n_j$ | Number assigned to group $j$ |

$$
z_i=\arg\min_j\|x_i-c_j\|_2^2\qquad\tag{1}
$$

Read $z_i$ as the index of the nearest center, choosing the smallest index on a tie. Row $i$ of $Z$ has a single 1 in column $z_i$, so row $i$ of $ZC$ is exactly the assigned center. The squared Frobenius norm adds one squared error for each coordinate of each row.

$$
J=\sum_i\|x_i-c_{z_i}\|^2=\|X-ZC\|_F^2\qquad\tag{2}
$$

For fixed assignments the derivative with respect to $c_j$ is $2n_jc_j-2\sum_{i:z_i=j}x_i$. Setting it to zero gives the mean. In matrix form $Z^\top ZC=Z^\top X$. The left factor is diagonal with counts. For nonempty groups, $C=\operatorname{diag}(n_1,\ldots,n_k)^{-1}Z^\top X$. Reassigning each row also minimizes its own term, so neither step raises $J$. An empty group has no term in this sum. We can move its center to the point with the largest current squared error, then reassign all rows. This preserves descent but ties can leave a group empty again.

## 3. A descent argument and what it does not prove

Suppose for a moment that we know which couriers will use one van. Call this group $G$, its size $m$ and its mean $\bar x$. For a proposed parking point $u$, insert and subtract $\bar x$ inside every distance. This gives

$$
\sum_{i\in G}\|x_i-u\|^2=\sum_{i\in G}\|x_i-\bar x\|^2+2(\bar x-u)^\top\sum_{i\in G}(x_i-\bar x)+m\|\bar x-u\|^2.\qquad\tag{3}
$$

The middle sum is zero by the definition of the mean. Thus moving a van a distance $a$ from the group mean increases the cost by exactly $ma^2$ if the assignments are fixed. This also proves uniqueness for a nonempty group without using a derivative.

Now release the assignments. Write $Z_t,C_t$ for the assignment matrix and centers at iteration $t$. The two minimizations give

$$
J(Z_{t+1},C_{t+1})\le J(Z_{t+1},C_t)\le J(Z_t,C_t).\qquad\tag{4}
$$

The right inequality holds row by row. The left one holds group by group. Since squared distances are nonnegative, the costs converge. If every group stays nonempty, (3) makes the left inequality strict whenever a center moves. After the first update only finitely many tuples of group means can occur. In exact arithmetic the centers therefore stop moving, and the fixed tie rule then repeats the same assignments. No step compares our answer with every possible partition.

For a counterexample, place three points at 0, 4 and 10. Starting with centers 0 and 5 gives groups $\{0\},\{4,10\}$. Their means 0 and 7 induce the same groups and cost 18. Centers 2 and 10 instead give cost 8. Both satisfy the update equations. This is the reason to compare several initializations.

## 4. A worked example

![Assignments Z^T multiplied by Inputs X gives Group sums.](../diagrams/01_k_means.svg)

Find entry $(2,1)$ of **Group sums**. Predict the shape before multiplying. Rows and columns in the diagram start at 1.

$$
\begin{bmatrix}1&1&0&0\\0&0&1&1\end{bmatrix}\quad\times\quad\begin{bmatrix}1\\3\\7\\9\end{bmatrix}=\begin{bmatrix}4\\16\end{bmatrix}\qquad\tag{5}
$$

Each diagonal count is 2. Divide the sums 4 and 16 by 2 to get centers 2 and 8. The four squared errors are all 1, so $J=4$.

## 5. Algorithm and assumptions

1. Choose k starting centers.
2. Assign each row to its closest center.
3. Average each group and repeat until stable.

**When to use it.** Compact numeric clusters such as customer usage profiles. Distances reflect similarity and cluster spreads are comparable.

**A point to watch.** Inertia alone favors ever larger $k$.

## 6. Experimental design

**Preprocessing.** Choose units that reflect the cost of displacement in each direction. On a two-dimensional map, use the same distance unit on both axes. Decide how to handle missing coordinates before computing distances.

**Evaluation design.** Draw two independent subsamples and fit the model separately to each. Compare labels on the shared rows using the adjusted Rand index, which is unchanged if cluster labels are permuted. Report the overlap size and repeat with fresh subsamples. No labels are used for fitting.

**Sanity check.** Compare inertia per row and silhouette as $k$ changes. Silhouette compares each point's average distance within its own group with its smallest average distance to another group.

**Question for the experiment.** Use the same samples at each cluster count. Can the smallest training error and the most reproducible partition select different counts? Explain why the costs themselves cannot select the number of vans.

<details>
<summary>Parameter choices, trade-offs and computational cost</summary>

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| k | Groups | Merges modes | Fragments groups |
| Restarts | Initializations | Poor local fit | Extra computation |

**Strengths (Pros):**

- Fast updates
- Simple prototypes

**Weaknesses (Cons):**

- Sensitive to extremes
- Favors round groups

**Time & Space Complexity:** $T$ iterations take $O(Tnkd)$ time and $O(nk+kd)$ working space with stored distances. A new point costs $O(kd)$.

</details>

## 7. Problems

1. Why can a second run find a lower cost even after convergence?
2. Derive the two minimization steps. Then use the three-point counterexample to show why convergence alone cannot certify the best partition.
3. Implement both updates without a clustering library. Track the objective after every full pass and check that it cannot increase. Compare two initializations.

<details>
<summary>Solution to problem 1</summary>

Assignments make the joint problem nonconvex. A different start can reach a different stable partition.

</details>

### Change one assumption

4. **Different demand.** Four stops at $0,3,5,6$ serve $1,w,1,1$ couriers respectively. For $w>0$ define $J_w=\sum_i w_i(x_i-c_{z_i})^2$, where $w_i$ is the demand at stop $i$. Derive the center update and explain whether demand changes the assignment rule for fixed centers. With two vans, justify checking only three cuts between consecutive stops. Find the smallest positive integer $w$ that changes the best cut from the one at $w=1$. Check your prediction against the notebook.
5. **Different units.** Take the four corners of a rectangle with width $4$ and height $1$. Multiply every vertical coordinate by $s>0$. For two centers, find where the best horizontal and vertical cuts exchange rank. Rule out the diagonal and singleton partitions. Explain what happens if you convert both axes by the same factor instead.
6. **Limited capacity.** Each van can take exactly two couriers. For positions $0,1,2,9$ and fixed van locations $0,9$, find the least costly feasible assignment. Show by exchanging two couriers that for any two ordered centers it is optimal to send the two leftmost couriers to the left van. Which part of (4) needs a new argument?

<details>
<summary>Worked solutions to problems 4–6</summary>

**4.** For positive demands the nearest center still minimizes each row's cost, because its weight multiplies every choice. For a group of total demand $W$, write $S=\sum_i w_i x_i$ and $Q=\sum_i w_i x_i^2$. Completing the square gives $Q-2cS+Wc^2=Q-S^2/W+W(c-S/W)^2$, so the center is $S/W$. Two distinct ordered centers split the line at their midpoint. A single group cannot be optimal here because assigning one extreme point its own center strictly lowers its cost. Thus an optimum occurs among the three consecutive cuts.

Applying $Q-S^2/W$ on each side gives costs $A=(13w+1)/(w+2)$, $B=9w/(w+1)+1/2$ and $C=(13w+25)/(w+2)$ for cuts after 0, 3 and 5 respectively. Since $C>A$ and $A-B=w(7w-11)/[2(w+1)(w+2)]$, the first cut wins at $w=1$ and the second wins for $w>11/7$. The first integer change is **2**. Doubling every demand doubles every cost and preserves the minimizers.

**5.** Each pair contributes half its squared separation. A vertical cut gives $s^2$ and a horizontal cut gives $16$. They tie at $s=4$. Pairing diagonals costs $16+s^2$. A singleton leaves three corners whose squared error about their mean is $2(16+s^2)/3$, by summing squared pair distances and dividing by three. Both alternatives exceed $\min(16,s^2)$. Scaling both axes by the same positive factor multiplies all costs by its square, so rankings stay fixed.

**6.** For $x\le y$ and $a\le b$, the excess cost of a crossed assignment is $(x-b)^2+(y-a)^2-(x-a)^2-(y-b)^2=2(y-x)(b-a)\ge0$. Repeatedly uncross assignments to preserve capacities and obtain the sorted allocation. Its cost is $0^2+1^2+7^2+0^2=50$. The right inequality of (4) now needs this joint assignment argument since independent choices can exceed capacity. The mean update still minimizes cost for the assigned rows.

</details>

[Work through problems 2–4 in Colab](../notebooks/01_k_means.ipynb) · [Gaussian Mixture Density](35_gaussian_mixture.md) · [K-Medians](03_k_medians.md)

Further reading · [Stanford CS229 — K-Means Clustering](https://cs229.stanford.edu/notes_archive/cs229-notes7a.pdf)
