# 03.2b · Radius Neighbors

**Module 03** · Supervised Learning · Syllabus 2b · [Open the notebook](../notebooks/12_radius_neighbors.ipynb)  
**Prerequisite** · [K-Nearest Neighbors (KNN)](11_knn.md)

[Matrix form](#matrix-form) · [Worked example](#worked-matrix-example) · [Derivation](#what-does-an-all-zero-row-mean-algebraically) · [Further analysis](#further-analysis) · [Quick revision](#quick-revision)

Fix a maximum distance and let the number of neighbors vary. This allows dense regions to contribute many examples and exposes queries with no nearby evidence.

**What should a classifier do if the nearest example is still very far away?**

![A radius of 0.5 selects one row at query 2.2 but no rows at query 6.](../diagrams/12_radius_neighbors.svg)

*The lower query has no local vote. A majority fallback still returns a label, so track coverage alongside accuracy.*

## A distance limit can be more meaningful than a vote count

Imagine estimating a delivery delay from drivers reporting nearby. In a busy area five drivers may be within one street. In a rural area the fifth driver may be in another town. A fixed radius lets the number of relevant observations adapt to local density.

For a query $q$, put a ball of radius $r$ around it in feature space. Keep every training example satisfying $d(q,x_i)\le r$. Count the retained rows as $m(q)$. A positive-class estimate is the number of positives divided by $m(q)$ whenever $m(q)>0$.

### Empty neighborhoods are a modeling decision

A missing neighborhood provides no local evidence. A majority-class fallback, a second model or an explicit refusal to predict may be appropriate. If the system can abstain, report both coverage and error on covered queries.

$$
\text{coverage}=\frac{\#\{q:m(q)>0\}}{\#\text{ queries}},\qquad
\text{covered error}=\frac{\#\text{ mistakes on covered queries}}{\#\text{ covered queries}}.\tag{1}
$$

If 90 queries out of 100 are covered and nine of those are wrong, coverage is 90% and covered error is 10%. The remaining ten queries need a stated policy. With zero covered rows the second metric is undefined.

In the lab a majority fallback produces a decision for every row. Accuracy therefore includes fallback decisions. Check the fallback rate too. After standardization the radius is in scaled feature units, so a physical limit measured in kilometres requires a distance definition that preserves geography.

## Matrix form

For $q$ queries and $n$ training rows, define the $q\times n$ mask $M_{ij}=\mathbf1[D_{ij}\le r]$ using the distance matrix $D$. The counts are $s=M\mathbf1_n$. Use the $n\times K$ one-hot class matrix $Y$.

$$
C=MY,\qquad \hat P_{i:}=C_{i:}/s_i\quad(s_i>0)\tag{2}
$$

$$
\mathrm{coverage}=\tfrac1q\sum_i\mathbf1[s_i>0]\tag{3}
$$

Each entry of $C$ counts neighbors of a particular class. If a row of $M$ is all zero, division cannot create a probability. Record that row as uncovered before applying a fallback.

### Minimize error inside the ball

Choose a fixed distance in scaled feature space. Give each row weight $u_i=\mathbf1[\|x-x_i\|\le r]$. Minimize $\sum_i u_i(t-\mathbf1[y_i=c])^2$ by setting its derivative $2t\sum_i u_i-2\sum_i u_i\mathbf1[y_i=c]$ to zero. Division gives the local fraction when any neighbor exists.

With zero total weight every $t$ has equal loss. Specify a fallback or abstain and report coverage separately.

$$
N_r(x)=\{i:\|x-x_i\|\le r\},\quad \hat p_c=\frac{\sum_{i\in N_r}\mathbf1[y_i=c]}{|N_r|}\tag{4}
$$

## Worked matrix example

$$
D=\begin{bmatrix}2.2&0.2&0.8&1.8\\6&4&3&2\end{bmatrix}\quad\xrightarrow{r=0.5}\quad M=\begin{bmatrix}0&1&0&0\\0&0&0&0\end{bmatrix}\tag{5}
$$

$$
s=\begin{bmatrix}1\\0\end{bmatrix},\quad M\begin{bmatrix}0\\1\\0\\0\end{bmatrix}=\begin{bmatrix}1\\0\end{bmatrix}\tag{6}
$$

The first query has one positive vote out of one. The second has zero votes out of zero, so it has no local probability. Coverage is $1/2$. A fallback label is a separate decision.

<details>
<summary>Check the arithmetic with scalar equations</summary>

For points $(0,2,3,4)$ and labels $(0,1,0,0)$ a radius 0.5 at 2.2 admits only point 2, giving probability 1. At 6 the nearest distance is 2 and no point qualifies. Using the global majority gives label 0. Coverage across these queries is $1/2$.

</details>

## What does an all-zero row mean algebraically?

Define a diagonal matrix $S=\operatorname{diag}(s)$ of neighborhood sizes. A normalization using $S^{-1}$ fails whenever a query is isolated. Instead define $S^\dagger$ with entries $1/s_i$ for positive counts and 0 otherwise. Put $A=S^\dagger M$.

$$
A\mathbf1_n=S^\dagger s=c,\qquad c_i=\mathbf1[s_i>0].\tag{7}
$$

The row sums of $AY$ are therefore $c$, since a one-hot target table satisfies $Y\mathbf1_K=\mathbf1_n$. The uncovered rows sum to zero. They do not represent a valid distribution over classes.

To encode a fallback distribution $\pi$ learned on the training fold, use the outer product

$$
P=AY+(\mathbf1_q-c)\pi^\top.\tag{8}
$$

Its row sums are $c+(\mathbf1_q-c)(\pi^\top\mathbf1_K)=\mathbf1_q$. With the two queries in the example and majority fallback $\pi=(1,0)^\top$, the resulting rows are $(0,1)$ and $(1,0)$. The first estimate came from a neighbor and the second came entirely from policy. Keep $c$ alongside $P$ so downstream evaluation can distinguish them.

### Trace one matrix entry

![Count the local votes before any fallback. Radius mask M (2 by 4) times One-hot labels (4 by 2) gives Votes MY (2 by 2). Row 2, column 2 gives 0.](../diagrams/matrix/12_radius_neighbors.svg)

The second row has zero votes for both classes. A zero in the positive column alone cannot distinguish an empty neighborhood from unanimous negatives.

## Further analysis

**How often will a radius query have no neighbors?**

A query lies at the center of a unit interval. Derive the smallest radius giving at least 95 percent coverage with ten independent uniform training points.

For $0\le r\le1/2$, one training point falls in the interval of radius $r$ with probability $2r$. All $n$ points miss independently. To keep the miss probability below or equal to $\delta$ we need

$$
P(N_r=0)=(1-2r)^n\le\delta\quad\Longleftrightarrow\quad r\ge(1-\delta^{1/n})/2.\tag{9}
$$

With $n=10$ and $\delta=.05$ this is about .129. At the left endpoint the available length is only $r$, so the same coverage requires twice the radius. A global radius can hide systematic differences in coverage.

**Implementation problem.** Simulate independent training sets. Check the empty-neighborhood rate at your chosen radius and at half that radius.

[Companion problem set](../notebooks/12_radius_neighbors.ipynb) · [Study note](../notes/12_radius_neighbors.md#problems)

**Connection to [K-Nearest Neighbors (KNN)](11_knn.md).** Compare the cost of a fixed count in a sparse region with the possibility of an empty radius query.

## Quick revision

**What to remember.** A fixed distance makes neighborhood size variable. Coverage is part of the result.

**Recall.** Can a larger radius decrease coverage?

<details>
<summary>Check your answer</summary>

No, every previously included point remains inside the larger ball. Accuracy can still fall when the extra neighbors have conflicting labels.

</details>

[Matrix notation](../REVISION.md#matrix-notation) · [All revision topics](../REVISION.md) · [Practice in Colab](../notebooks/12_radius_neighbors.ipynb)

## Notebook experiment

Where is the classifier missing local evidence, and which gaps disappear as the radius grows?

<details>
<summary>How to interpret the experiment</summary>

Zero-height segments are uncovered regions. Increasing the radius never removes neighbors for a given query, so coverage cannot decrease. Accuracy can decrease if the new neighbors have conflicting labels.

</details>

### From the example to a fitted model

The two noisy arcs require a curved boundary. This common dataset helps compare local votes, kernels, trees and neural networks.

$$
\hat h_k(x)=(\hat f_k\circ\hat\phi_k)(x)\tag{10}
$$

On each training fold, estimate feature means and standard deviations for scaling. Learn reference rows and fallback majority using only the training fold. Apply the frozen pipeline to its validation rows and compare **accuracy** across the same folds. Large radii cover more queries but mix classes. Compare validation accuracy with the fraction of queries requiring a fallback.

<details>
<summary>Formal prediction problem and risk</summary>

For independent pairs $(X,Y)\sim P$ on $\mathbb R^d\times\{0,1\}$, consider local votes inside a fixed ball. Use misclassification loss $\mathbf1[\hat y\ne y]$ for the final decision. For a candidate rule $h\in\mathcal H$, $R$ averages over new draws from $P$ and $\hat R_n$ averages over the $n$ observations.

$$
R(h)=\mathbb E_P[\ell(Y,h(X))],\qquad
\hat R_n(h)=\frac1n\sum_{i=1}^n\ell(y_i,h(x_i)).\tag{11}
$$

</details>

## Cost and failure modes

A direct scan costs $O(nd)$ per query and stores $O(nd)$ training values. Distances near the cutoff are sensitive to rounding. Report the empty-neighborhood rate by class, since rare regions can be hidden by majority fallback. Try KNN if density varies sharply.

## Check your understanding

1. Find the smallest closed radius that covers both example queries.
2. Plot validation coverage against radius before choosing an empty-neighborhood policy. Use only training and validation rows for this experiment.

<details>
<summary>Check your answer to exercise 1</summary>

The nearest distances are 0.2 and 2. A closed ball includes points on its boundary, so radius 2 covers both.

</details>

[Compare with K-Nearest Neighbors (KNN)](11_knn.md) · [Pipeline concepts](../../12_ml_pipeline_concepts/README.md) · [Module index](../README.md)
