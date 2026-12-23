# 03.5a · Decision Trees (ID3, C4.5, CART)

**Module 03** · Supervised Learning · Syllabus 5a · [Open the notebook](../notebooks/24_decision_trees.ipynb)  
**Prerequisite** · [Logistic Regression](05_logistic_regression.md)

[Matrix form](#matrix-form) · [Worked example](#worked-matrix-example) · [Derivation](#gini-reduction-is-a-reduction-in-multi-output-squared-error) · [Further analysis](#further-analysis) · [Quick revision](#quick-revision)

A decision tree selects questions that make child nodes more homogeneous. Matrix multiplication counts class labels in all children of a proposed split at once.

**Why can a column of unique customer IDs look like a perfect predictor?**

![A queue threshold splits ten orders into a pure leaf of four late orders and a mixed leaf of two late and four on-time orders.](../diagrams/24_decision_trees.svg)

*Weight each child by the fraction of orders reaching it. The weighted Gini falls from 0.48 to about 0.267.*

## Learn a sequence of questions

Imagine deciding whether an order will be delayed. A tree might ask whether the dispatch queue exceeds ten orders. For the larger queue it might then ask whether a second driver is available. Each answer selects a branch. A terminal node, called a leaf, estimates the class distribution from the training rows that reach it.

At a node containing six late and four on-time orders, its positive fraction is $p=0.6$. The Gini impurity is $1-p^2-(1-p)^2=0.48$. Suppose a question sends four late orders to one side and the remaining two late plus four on-time orders to the other. The weighted impurity after splitting is

$$
\frac4{10}(0)+\frac6{10}\left[1-(2/6)^2-(4/6)^2\right]=\frac4{15}.\tag{1}
$$

The decrease is $0.48-4/15\approx0.2133$. Weighting by child size prevents a tiny pure child from receiving as much influence as a large one.

### How the algorithms differ

| Method | Candidate questions | What favors a split |
|---|---|---|
| ID3 | Multiway categorical branches | Large decrease in entropy |
| C4.5 | Categorical branches and numeric thresholds | High gain ratio among sufficiently informative splits |
| CART | Binary partitions | For classification, typically large Gini reduction. For regression, a reduction in prediction error |

A multiway split on a unique ID produces pure leaves by construction. The split information in the C4.5 denominator measures how much information is spent specifying a branch. In CART a numeric ID can still encourage memorization through repeated splits. Exclude meaningless identifiers before fitting.

### From scores to a model

Score valid questions, keep the best one and repeat within each child until a stopping condition is met. At prediction time follow only one path. Greedy selection evaluates an immediate improvement, so a weak first question can obscure a useful interaction.

## Matrix form

For a node with $n$ rows, let $Y\in\{0,1\}^{n\times K}$ be one-hot labels and $Z\in\{0,1\}^{n\times L}$ route each row to one of $L$ children. The count matrix $N$ is $L\times K$. Divide each row by its nonzero child size $s_j$ to get proportions $P$.

$$
N=Z^\top Y,\qquad s=N\mathbf1_K,\qquad P=\operatorname{diag}(s)^{-1}N\tag{2}
$$

$$
G_j=1-\sum_c P_{jc}^2,\qquad \Delta G=G_{\rm parent}-\frac{s^\top G}{n}\tag{3}
$$

An entry $N_{jc}=\sum_i Z_{ij}Y_{ic}$ counts examples that enter child $j$ and belong to class $c$. The weighted sum of impurities is the expected impurity after routing a row.

### Compare three ways to select a split

A constant leaf estimates class fractions $p_c$. Predicting these probabilities gives mean log loss $H=-\sum p_c\log_2 p_c$ in bits. Two independent draws disagree with probability $G=1-\sum p_c^2$, the Gini impurity. Weight child uncertainties by the chance of reaching them to get the decrease in impurity. ID3 chooses high information gain on categorical splits. C4.5 uses a gain filter and gain ratio $\Delta H/H(\{n_b/n_P\})$ to penalize fragmentation, and handles continuous thresholds. CART searches binary partitions, often by Gini decrease. Greedy splits can miss interactions with zero marginal gain.

$$
\Delta I=I(P)-\sum_b(n_b/n_P)I(b)\tag{4}
$$

## Worked matrix example

$$
N=\begin{bmatrix}4&0\\2&4\end{bmatrix},\quad s=\begin{bmatrix}4\\6\end{bmatrix},\quad P=\begin{bmatrix}1&0\\1/3&2/3\end{bmatrix}\tag{5}
$$

$$
\Delta G=0.48-\tfrac1{10}\begin{bmatrix}4&6\end{bmatrix}\begin{bmatrix}0\\4/9\end{bmatrix}=\tfrac{16}{75}\tag{6}
$$

The columns are late and on time. The parent has proportions 0.6 and 0.4. The first child is pure and the second is mixed. CART can use this Gini decrease. ID3 uses entropy reduction, while C4.5 also accounts for the information spent identifying a branch.

### What happens when each ID becomes a leaf?

A parent with two positives and two negatives has entropy 1 and Gini 0.5. A perfect two-way balanced split gives zero child impurity, gain 1 and gain ratio $1/1=1$. Four singleton IDs also give gain 1, but split entropy is 2, so their ratio is 0.5.

## Gini reduction is a reduction in multi-output squared error

Fix a proposed split and let $Z$ be the child indicator matrix. Predict the one-hot labels $Y$ with a table $P$ of child probabilities. Minimize $\|Y-ZP\|_F^2$, the sum of squared errors over every example and class. Differentiating each column gives

$$
Z^\top ZP=Z^\top Y,\qquad
P=\operatorname{diag}(s)^{-1}N.\tag{7}
$$

The equality uses disjoint child memberships and nonempty children. It recovers exactly the empirical proportions. To see the criterion, take child $j$ with $s_j$ examples and class vector $p_j$. Each one-hot vector $y_i$ has squared norm one, and $\sum_{i\in j}y_i=s_jp_j$. Hence

$$
\begin{aligned}
\sum_{i\in j}\|y_i-p_j\|^2
&=s_j-2p_j^\top(s_jp_j)+s_j\|p_j\|^2\\
&=s_j(1-\|p_j\|^2)=s_jG_j.
\end{aligned}\tag{8}
$$

Summing over children and dividing by the parent size proves the equivalence. In the delay example the squared error falls from $10(0.48)=4.8$ to $6(4/9)=8/3$. The per-row improvement is $16/75$. This gives a common mathematical explanation for the leaf estimates in classification and regression trees.

### Trace one matrix entry

![Normalize the two child count rows. Inverse sizes (2 by 2) times Label counts (2 by 2) gives Probabilities (2 by 2). Row 2, column 1 gives 1/3.](../diagrams/matrix/24_decision_trees.svg)

The second child contains two late orders out of six. Its other probability is 2/3, so the row sums to one.

## Further analysis

**When does splitting a mixed node give no Gini gain?**

Let the left child contain fraction p of the node. Express the Gini reduction using only p and the child class distributions. Characterize equality for two nonempty children.

Write $u,v$ for the two class proportion vectors. The parent proportions are $pu+(1-p)v$ and Gini impurity is $G(u)=1-u^\top u$. Expanding the parent square yields

$$
G(pu+(1-p)v)-pG(u)-(1-p)G(v)=p(1-p)\|u-v\|^2.\tag{9}
$$

When $0<p<1$ the gain is zero exactly when the two children have identical proportions. Even a large difference contributes little if one child has negligible weight.

**Implementation problem.** Use a three-class table with unequal child sizes. Compute the weighted impurity reduction directly and by the distance identity.

[Companion problem set](../notebooks/24_decision_trees.ipynb) · [Study note](../notes/24_decision_trees.md#problems)

**Connection to [Regression Trees](25_regression_trees.md).** Replace binary class indicators by numeric responses. How does the child-mean difference enter the gain?

## Quick revision

**What to remember.** Impurity measures the benefit of a split on training rows. Splits that isolate identifiers can fail on new data.

**Recall.** Why weight child impurities by the number of rows?

<details>
<summary>Check your answer</summary>

The quantity being estimated is the expected impurity of the child reached by a random row. An unweighted average would give a tiny leaf as much influence as a large one.

</details>

[Matrix notation](../REVISION.md#matrix-notation) · [All revision topics](../REVISION.md) · [Practice in Colab](../notebooks/24_decision_trees.ipynb)

## Notebook experiment

Search all distinct queue thresholds for a small binary dataset. Which rows determine the winning split?

<details>
<summary>How to interpret the experiment</summary>

The cuts 6 and 11 tie. One isolates two on-time orders and the other isolates two late orders. Several distinct questions can achieve the same training gain.

</details>

### From the example to a fitted model

The two noisy arcs require a curved boundary. This common dataset helps compare local votes, kernels, trees and neural networks.

$$
\hat h_k(x)=(\hat f_k\circ\hat\phi_k)(x)\tag{10}
$$

Keep the selected columns in their original units. Estimate split rules and leaf proportions using only the training fold. Apply the frozen pipeline to its validation rows and compare **accuracy** across the same folds. Both fits use binary CART-style splits. Switching the impurity to entropy alone does not implement ID3 or C4.5.

<details>
<summary>Formal prediction problem and risk</summary>

For independent pairs $(X,Y)\sim P$ on $\mathbb R^d\times\{0,1\}$, consider piecewise constant class probabilities on recursive partitions. Use misclassification loss $\mathbf1[\hat y\ne y]$ for the final decision. For a candidate rule $h\in\mathcal H$, $R$ averages over new draws from $P$ and $\hat R_n$ averages over the $n$ observations.

$$
R(h)=\mathbb E_P[\ell(Y,h(X))],\qquad
\hat R_n(h)=\frac1n\sum_{i=1}^n\ell(y_i,h(x_i)).\tag{11}
$$

</details>

## Cost and failure modes

For a sorted feature, scanning thresholds with counts takes $O(n)$ time and $O(K)$ count storage for $K$ classes. Initial sorting across features costs $O(dn\log n)$. Skip empty splits and define $0\log0=0$. Remove identifiers and check leaf sizes.

## Check your understanding

1. Find a balanced XOR dataset with zero information gain on both individual features.
2. Add a random identifier and compare shallow and unrestricted trees. Use only training and validation rows for this experiment.

<details>
<summary>Check your answer to exercise 1</summary>

Take $(0,0),(0,1),(1,0),(1,1)$ with labels $(0,1,1,0)$. Each coordinate split gives two balanced children, both with entropy one bit. Gain is zero despite perfect predictability from the pair.

</details>

[Compare with Regression Trees](25_regression_trees.md) · [Pipeline concepts](../../12_ml_pipeline_concepts/README.md) · [Module index](../README.md)
