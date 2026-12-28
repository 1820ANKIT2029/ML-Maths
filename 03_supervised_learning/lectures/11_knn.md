# 03.2a · K-Nearest Neighbors (KNN)

**Module 03** · Supervised Learning · Syllabus 2a · [Open the notebook](../notebooks/11_knn.ipynb)  
**Prerequisite** · [Logistic Regression](05_logistic_regression.md)

[Matrix form](#matrix-form) · [Worked example](#worked-matrix-example) · [Derivation](#from-a-distance-matrix-to-a-local-least-squares-problem) · [Further analysis](#further-analysis) · [Quick revision](#quick-revision)

Predict from the $k$ closest training rows. A local mean estimates a number. For classification, an average of one-hot labels gives the class fractions.

**When can a local vote beat a global boundary?**

![At 2.2 the closest point is class 1 at 2. Among the closest three points, the two at 3 and 4 give class 0 the majority.](../diagrams/11_knn.svg)

*The point at 4 is closer than the one at 0. Adding the second and third neighbors changes the prediction from class 1 to class 0.*

## Let the nearby examples make the prediction

A new apartment has no recorded sale price. Instead of fitting a single price formula for the entire city, look up apartments similar in floor area, travel time and age. A local average gives a price estimate. If the target is a label such as sold within a month, a vote gives a class.

KNN stores the labeled examples. For a new input $x$, compute a distance to every stored row, sort them and take the first $k$. In two dimensions the straight-line distance is

$$
d(x,x_i)=\sqrt{(x_1-x_{i1})^2+(x_2-x_{i2})^2}.\tag{1}
$$

The square root preserves order, so squared distances suffice for choosing neighbors. A vote among three labels $(1,0,0)$ produces class 0. The fraction $1/3$ is a local estimate of positive probability, with considerable uncertainty from just three observations.

### How local is local?

With $k=1$ a single mislabeled row can determine a whole region. With $k=n$, uniform weights and a fixed tie rule, every query receives the same prediction. Intermediate values trade sensitivity to noise against the ability to follow a curved boundary. Distance weighting offers another choice.

$$
\hat y(x)=\frac{\sum_{i\in N_k(x)} w_i y_i}{\sum_{i\in N_k(x)} w_i},\qquad w_i=1/d(x,x_i).\tag{2}
$$

If there are exact matches, use just those matches to avoid division by zero. For the apartment features, convert each column to deviations from its training mean in units of its training standard deviation. Otherwise the choice between square feet and square metres changes which homes appear similar.

## Matrix form

Use $X\in\mathbb R^{n\times d}$ for training rows and $Q\in\mathbb R^{q\times d}$ for queries. Let $D_{ij}=\|Q_{i:}-X_{j:}\|_2$. In each row of $A\in\mathbb R^{q\times n}$ put $1/k$ at the $k$ smallest distances and zero elsewhere. Let $Y$ be the $n\times K$ one-hot label matrix.

$$
\hat P=AY,\qquad \hat c_i=\arg\max_c\hat P_{ic},\qquad \hat y_{\rm reg}=Ay\tag{3}
$$

For any query, its row of $A$ sums to one. Multiplication by the class column $Y_{:c}$ returns the fraction of selected neighbors labeled $c$. Break distance ties consistently.

### Derive the best local decision

Store the training rows. Sort them by Euclidean distance $\sqrt{\sum_j(x_j-x_{ij})^2}$ and retain the nearest $k$. A constant label $c$ in this neighborhood makes $k-\sum_i\mathbf1[y_i=c]$ mistakes, so the most frequent class minimizes local zero-one loss.

For regression differentiate $\sum_{i\in N_k}(y_i-t)^2$ to get $2kt-2\sum_i y_i=0$, giving the neighborhood mean. Small neighborhoods follow detail and also follow noise.

$$
\hat p_c(x)=k^{-1}\sum_{i\in N_k(x)}\mathbf1[y_i=c]\tag{4}
$$

## Worked matrix example

$$
D=\begin{bmatrix}2.2&0.2&0.8&1.8\end{bmatrix},\quad A=\tfrac13\begin{bmatrix}0&1&1&1\end{bmatrix}\tag{5}
$$

$$
AY=\tfrac13\begin{bmatrix}0&1&1&1\end{bmatrix}\begin{bmatrix}1&0\\0&1\\1&0\\1&0\end{bmatrix}=\begin{bmatrix}2/3&1/3\end{bmatrix}\tag{6}
$$

At query 2.2, the three closest rows vote for classes 1, 0 and 0. Class 0 wins. With $k=1$ the second row alone determines the prediction, so it flips to 1.

<details>
<summary>Check the arithmetic with scalar equations</summary>

At query 2.2 the points $(0,2,3,4)$ with labels $(0,1,0,0)$ have distances $(2.2,0.2,0.8,1.8)$. One neighbor says 1. Three give $(1,0,0)$ so the positive fraction is $1/3$ and the vote flips to 0.

</details>

## From a distance matrix to a local least-squares problem

For $q$ queries and $n$ reference rows, the pairwise distance calculation can itself be vectorized. Let $u_i=\|Q_{i:}\|^2$ and $v_j=\|X_{j:}\|^2$. Expanding a squared norm gives

$$
D^{\odot 2}=u\mathbf1_n^\top+\mathbf1_qv^\top-2QX^\top.\tag{7}
$$

Each term has shape $q\times n$. Sorting each row of the squared distances yields the same neighbors as sorting $D$. Roundoff can create tiny negative squared distances, so clamp them to zero before taking a square root.

Fix one query, set $a_i=1$ for neighbors and zero elsewhere, and let $W=\operatorname{diag}(a)$. Fit one constant vector $p$ to their one-hot class labels by minimizing the sum of the weighted squared errors across classes.

$$
\begin{aligned}
J(p)&=\tfrac12\sum_i a_i\|Y_{i:}^\top-p\|^2,\\
\nabla_p J&=(\mathbf1^\top W\mathbf1)p-Y^\top W\mathbf1,\\
\hat p&=Y^\top a/(\mathbf1^\top a).
\end{aligned}\tag{8}
$$

The Hessian is $kI_K$ for $k$ equally weighted neighbors. Stacking $\hat p^\top$ for all queries gives $AY$. The fit is linear in the labels for fixed neighbors. As the query moves, its neighbors change abruptly. This explains the step-like decision boundary.

### Trace one matrix entry

![A single row of the neighborhood matrix. Selected rows (1 by 4) times One-hot labels (4 by 2) gives Class counts (1 by 2). Row 1, column 1 gives 2.](../diagrams/matrix/11_knn.svg)

The selected rows contribute two votes to class 0. Divide both counts by three to get class probabilities.

## Further analysis

**Why can more neighbors give a worse prediction?**

Assume independent errors with variance one. At a query with true mean zero, the nearest three means are 0, 0 and 3. Compare the expected squared errors of averaging two and three responses.

Condition on the locations. Write $m_j$ for the mean at neighbor $j$ and $m_*$ for the query mean. The average of $k$ independent errors of variance $\sigma^2$ has variance $\sigma^2/k$. Squaring the error and taking expectation removes the cross term.

$$
E[(\hat m_k-m_*)^2]=\left(k^{-1}\sum_{j=1}^k m_j-m_*\right)^2+\sigma^2/k.\tag{9}
$$

The two-neighbor estimate has risk $1/2$. The third point introduces bias one, increasing the risk to $4/3$. A fresh noisy target adds the same independent noise variance to both risks.

**Implementation problem.** Enumerate all eight possible independent sign errors. Check the exact risk of each average against its bias and variance.

[Companion problem set](../notebooks/11_knn.ipynb) · [Study note](../notes/11_knn.md#problems)

**Connection to [Radius Neighbors](12_radius_neighbors.md).** What happens to the variance term when neighborhood size is random?

## Quick revision

**What to remember.** The neighbor count sets how much local detail survives averaging.

**Recall.** Why standardize features before computing distances?

<details>
<summary>Check your answer</summary>

A feature measured in large units can dominate the distance sum. Fit the scale on training rows and reuse it on every query.

</details>

[Matrix notation](../REVISION.md#matrix-notation) · [All revision topics](../REVISION.md) · [Practice in Colab](../notebooks/11_knn.ipynb)

## Notebook experiment

Can the closest point outweigh two others? Compare equal voting and inverse distance voting at 2.2.

<details>
<summary>How to interpret the experiment</summary>

The closest positive example has weight 5. The other two weights sum to about 1.81. Counting neighbors and weighting their distances express different assumptions about how fast similarity decays.

</details>

### From the example to a fitted model

The two noisy arcs require a curved boundary. This common dataset helps compare local votes, kernels, trees and neural networks.

$$
\hat h_k(x)=(\hat f_k\circ\hat\phi_k)(x)\tag{10}
$$

On each training fold, estimate feature means and standard deviations for scaling. Learn reference features and labels using only the training fold. Apply the frozen pipeline to its validation rows and compare **accuracy** across the same folds. Compare perfect training accuracy at one neighbor with performance on unseen rows. Large neighborhoods may bridge the gap between arcs.

<details>
<summary>Formal prediction problem and risk</summary>

For independent pairs $(X,Y)\sim P$ on $\mathbb R^d\times\{0,1\}$, consider local votes over the k closest rows. Use misclassification loss $\mathbf1[\hat y\ne y]$ for the final decision. For a candidate rule $h\in\mathcal H$, $R$ averages over new draws from $P$ and $\hat R_n$ averages over the $n$ observations.

$$
R(h)=\mathbb E_P[\ell(Y,h(X))],\qquad
\hat R_n(h)=\frac1n\sum_{i=1}^n\ell(y_i,h(x_i)).\tag{11}
$$

</details>

## Cost and failure modes

Brute force uses $O(nd)$ storage and $O(nd+n\log n)$ time per query with sorting. Partial selection saves sorting. Standardize incomparable units. In high dimensions distances can concentrate. Compare a linear baseline and inspect ties or duplicated rows.

## Check your understanding

1. Construct an example where measuring a single feature in centimetres instead of metres flips the vote.
2. Multiply feature one by 100 and repeat with and without the scaler. Use only training and validation rows for this experiment.

<details>
<summary>Check your answer to exercise 1</summary>

Query the origin. Put class 0 at $(1,0)$ and class 1 at $(0,2)$. With $k=1$, distances 1 and 2 select class 0. Multiply only the first coordinate by 100, and distances 100 and 2 select class 1. Rescaling consistently inside a standardizer removes this unit dependence.

</details>

[Compare with Radius Neighbors](12_radius_neighbors.md) · [Pipeline concepts](../../12_ml_pipeline_concepts/README.md) · [Module index](../README.md)
