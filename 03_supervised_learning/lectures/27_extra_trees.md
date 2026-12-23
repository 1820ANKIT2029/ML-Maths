# 03.5d · Extra Trees (Extremely Randomized Trees)

**Module 03** · Supervised Learning · Syllabus 5d · [Open the notebook](../notebooks/27_extra_trees.ipynb)  
**Prerequisite** · [Decision Trees (ID3, C4.5, CART)](24_decision_trees.md)

[Matrix form](#matrix-form) · [Worked example](#worked-matrix-example) · [Derivation](#score-many-random-questions-with-the-same-label-matrix) · [Further analysis](#further-analysis) · [Quick revision](#quick-revision)

Extra Trees randomizes candidate split thresholds. Each candidate still gets a score, and the algorithm keeps the strongest valid candidate at the node.

**Why might deliberately random thresholds help an ensemble?**

![When labels are 0, 0, 1, 1 at positions 0, 1, 2, 3, a cut at 0.6 leaves a mixed child and a cut at 1.5 makes two pure children.](../diagrams/27_extra_trees.svg)

*Any cut from 1 up to but excluding 2 separates the labels perfectly. Under a uniform draw on the full range, this interval has probability one third.*

## Randomize the questions, then score them

A conventional decision tree can search every eligible threshold. If a single feature dominates, many trees may ask the same first question and repeat the same mistakes. Extremely randomized trees introduce variety by drawing candidate thresholds and then comparing their quality.

### Follow a node with two inputs

Suppose queue length ranges from 2 to 12 and distance ranges from 1 to 5. Draw independent numbers $u_1=0.3$ and $u_2=0.75$.

$$
t_{\rm queue}=2+0.3(12-2)=5,\qquad
t_{\rm distance}=1+0.75(5-1)=4.\tag{1}
$$

Partition the node once at each proposed threshold and compare impurity reductions. If their gains are 0.08 and 0.19, keep the distance question. Draw fresh candidates inside each child. The best threshold over all possible distances may have been elsewhere.

### Where does the diversity come from?

| Choice | Typical random forest | Typical Extra Trees |
|---|---|---|
| Rows per tree | Bootstrap sample | Full training set |
| Features at a node | Random subset | Random subset |
| Threshold per candidate feature | Search for high gain | Draw a random valid candidate |

Averaging spreads the influence of an unfortunate draw across many trees. If a useful cut lies inside a narrow interval occupying fraction $p$ of the range, one uniform draw hits it with probability $p$. Given $B$ independent draws on the same range, the probability of hitting it at least once is $1-(1-p)^B$. Real trees also change the range as they split.

## Matrix form

For $n$ rows and $m$ candidate questions, let $B_{ij}=\mathbf1[x_{i,f_j}\le t_j]$. Unlike a leaf matrix, a row can satisfy several candidate questions. With $Y$ the $n\times K$ one-hot labels, each row of $N_L,N_R$ holds one candidate's child counts.

$$
t_j=\min_i x_{i,f_j}+u_j(\max_i x_{i,f_j}-\min_i x_{i,f_j}),\quad u_j\sim U[0,1)\tag{2}
$$

$$
N_L=B^\top Y,\qquad N_R=\mathbf1_m(\mathbf1_n^\top Y)-N_L\tag{3}
$$

Each column of $B$ is a separate left-or-right decision for every row. Subtracting the left counts from the parent totals gives the right counts without a second scan.

### Calculate the effect of randomized thresholds

At a node draw a subset of features.

For each nonconstant feature draw a threshold $t=x_{\min}+u(x_{\max}-x_{\min})$ with $u$ uniform on $[0,1)$. Score the valid candidates by impurity decrease and keep the best. Recurse and average leaf probabilities over trees.

For equal-variance estimates with pairwise correlation $\rho$, expanding the average variance gives $[Bv+B(B-1)\rho v]/B^2$. Randomization can lower correlation even if individual splits are weaker. Extra Trees often uses all rows per tree.

$$
\hat p(x)=B^{-1}\sum_{b=1}^B p_b(x)\tag{4}
$$

## Worked matrix example

$$
B=\begin{bmatrix}1&1\\0&1\\0&0\\0&0\end{bmatrix},\qquad Y=\begin{bmatrix}1&0\\1&0\\0&1\\0&1\end{bmatrix}\tag{5}
$$

$$
N_L=\begin{bmatrix}1&0\\2&0\end{bmatrix},\quad
N_R=\begin{bmatrix}1&2\\0&2\end{bmatrix}\tag{6}
$$

For inputs 0, 1, 2, 3 the candidate thresholds are 0.6 and 1.5. The first leaves a mixed right child, so its gain is $1/2-(3/4)(4/9)=1/6$. The second gives two pure children and a gain of $1/2$. Select the second.

### What the random draws control

On the range $[0,3]$, the two thresholds come from $u=0.2$ and $u=0.5$. Changing the first draw to $0.3$ moves the threshold from 0.6 to 0.9. No observation crosses the cut, so the first column of $B$ remains identical and its gain cannot change.

## Score many random questions with the same label matrix

The columns of $B$ represent alternative questions. Their supports can overlap. After forming $N_L$ and $N_R$, let $s_L=N_L\mathbf1_K$ and $s_R=N_R\mathbf1_K$. These are length-$m$ vectors of sample counts. Skip candidates whose children would be empty or too small.

For candidate $j$ the weighted left impurity is

$$
\frac{s_{L,j}}n\left(1-\frac{\|N_{L,j:}\|^2}{s_{L,j}^2}\right)
=\frac{s_{L,j}}n-\frac{\|N_{L,j:}\|^2}{n s_{L,j}}.\tag{7}
$$

Add the analogous right expression and use $s_{L,j}+s_{R,j}=n$. Subtract from the parent impurity with parent counts $t=Y^\top\mathbf1_n$. The result is

$$
\Delta_j=\frac1n\left(\frac{\|N_{L,j:}\|^2}{s_{L,j}}+
\frac{\|N_{R,j:}\|^2}{s_{R,j}}\right)-\frac{\|t\|^2}{n^2}.\tag{8}
$$

The first candidate gives $(1+5/3)/4-1/2=1/6$. The second gives $(4/2+4/2)/4-1/2=1/2$. Randomness enters the proposed questions. Conditional on those questions and the data, the scoring calculation is deterministic.

### Trace one matrix entry

![Compare the left children of two questions. Question mask Bᵀ (2 by 4) times One-hot labels (4 by 2) gives Left counts (2 by 2). Row 2, column 1 gives 2.](../diagrams/matrix/27_extra_trees.svg)

Question two sends both class-zero examples to the left. The right counts follow by subtracting from the parent counts.

## Further analysis

**Which split is most likely under a random threshold?**

Suppose one feature takes values 0, 1, 2 and 10. A threshold is drawn uniformly between the minimum and maximum. Find the probability of each distinct partition.

Let $x_{(j)}$ be the sorted distinct feature values. Exactly $j$ values go left when a continuous uniform threshold $T$ falls in the gap after $x_{(j)}$. Thus

$$
P(\#\text{ left}=j)=\frac{x_{(j+1)}-x_{(j)}}{x_{(n)}-x_{(1)}}.\tag{9}
$$

The probabilities are .1, .1 and .8. Exhaustive search would consider the same three partitions after any strictly increasing transformation. Random threshold sampling can change their probabilities because gap lengths change.

**Implementation problem.** Draw thresholds and compare observed split frequencies with the interval lengths. Repeat after a monotone square-root transformation.

[Companion problem set](../notebooks/27_extra_trees.ipynb) · [Study note](../notes/27_extra_trees.md#problems)

**Connection to [Random Forests](28_random_forests.md).** Distinguish the random choice of a threshold from the random choice of available features.

## Quick revision

**What to remember.** Random thresholds can reduce similarity among trees and also weaken individual splits.

**Recall.** Does drawing thresholds randomly mean the chosen split ignores the labels?

<details>
<summary>Check your answer</summary>

No. Randomness generates the candidates. Their class-count matrices determine their scores.

</details>

[Matrix notation](../REVISION.md#matrix-notation) · [All revision topics](../REVISION.md) · [Practice in Colab](../notebooks/27_extra_trees.ipynb)

## Notebook experiment

On the four-row example, which fractions of the input range propose the most informative partition?

<details>
<summary>How to interpret the experiment</summary>

Every threshold from 1 up to but excluding 2 makes the same perfect split. That interval occupies one third of the range. A large empty gap between adjacent input values can make a partition easy to sample.

</details>

### From the example to a fitted model

The two noisy arcs require a curved boundary. This common dataset helps compare local votes, kernels, trees and neural networks.

$$
\hat h_k(x)=(\hat f_k\circ\hat\phi_k)(x)\tag{10}
$$

Keep the selected columns in their original units. Estimate random split selections and leaf class frequencies using only the training fold. Apply the frozen pipeline to its validation rows and compare **accuracy** across the same folds. Using both features lets better random candidates compete at a node. Check if the change improves validation accuracy.

<details>
<summary>Formal prediction problem and risk</summary>

For independent pairs $(X,Y)\sim P$ on $\mathbb R^d\times\{0,1\}$, consider averages of randomized partition rules. Use misclassification loss $\mathbf1[\hat y\ne y]$ for the final decision. For a candidate rule $h\in\mathcal H$, $R$ averages over new draws from $P$ and $\hat R_n$ averages over the $n$ observations.

$$
R(h)=\mathbb E_P[\ell(Y,h(X))],\qquad
\hat R_n(h)=\frac1n\sum_{i=1}^n\ell(y_i,h(x_i)).\tag{11}
$$

</details>

## Cost and failure modes

For $m$ candidate features and depth $D$, scanning random thresholds costs about $O(BmnD)$ with $O(Bn)$ nodes at most for binary classification. Guard constant columns. Check variability across seeds and compare random forests if strong thresholds are rare.

## Check your understanding

1. Derive the gain for a draw of .9 and explain its symmetry with .2.
2. Repeat the validation comparison across five random seeds. Use only training and validation rows for this experiment.

<details>
<summary>Check your answer to exercise 1</summary>

The threshold 2.7 isolates the last row. The other child has proportions $2/3,1/3$, giving the same weighted impurity as isolating the first row. Gain is $1/6$.

</details>

[Compare with Random Forests](28_random_forests.md) · [Pipeline concepts](../../12_ml_pipeline_concepts/README.md) · [Module index](../README.md)
