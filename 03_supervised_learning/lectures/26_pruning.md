# 03.5c · Pruning Techniques

**Module 03** · Supervised Learning · Syllabus 5c · [Open the notebook](../notebooks/26_pruning.ipynb)  
**Prerequisite** · [Decision Trees (ID3, C4.5, CART)](24_decision_trees.md)

[Matrix form](#matrix-form) · [Worked example](#worked-matrix-example) · [Derivation](#why-larger-penalties-cannot-favor-a-larger-optimal-tree) · [Further analysis](#further-analysis) · [Quick revision](#quick-revision)

Pruning chooses how much training improvement justifies keeping extra leaves. Each candidate subtree defines a line whose intercept is training risk and whose slope is leaf count.

**How much training accuracy should we give up to remove a branch?**

![As the leaf penalty rises the cheapest tree moves from three leaves to two at 0.015, then to one at 0.025.](../diagrams/26_pruning.svg)

*At a penalty of 0.02, the three-leaf and one-leaf trees tie. The two-leaf tree beats both with a cost of 0.115.*

## Decide when a branch is worth keeping

A deep tree might fit a separate rule for three unusual orders. Training error falls, but the rule may be specific to those orders. Pruning asks whether the improvement justifies maintaining the extra predictions.

**Pre-pruning** restricts which branches a tree can grow. A maximum depth limits the number of consecutive questions, while a minimum leaf size blocks groups with too little evidence. These rules are fast but can stop growth before a useful later question.

**Post-pruning** starts with a grown tree and replaces selected subtrees with leaves. In cost-complexity pruning each extra leaf costs $\alpha$ in the same units as training risk. The risk of a subtree adds the impurities of its leaves, each multiplied by its fraction of the entire training set.

### Compare three candidates

| Tree | Risk | Leaves | Risk plus penalty |
|---|---:|---:|---|
| Detailed | 0.06 | 3 | $0.06+3\alpha$ |
| Intermediate | 0.075 | 2 | $0.075+2\alpha$ |
| Collapsed | 0.10 | 1 | $0.10+\alpha$ |

The first two tie at 0.015 and the last two at 0.025. The detailed and collapsed trees tie at 0.02, but the intermediate candidate is cheaper than either at that value. A pairwise comparison does not settle which tree is globally preferable. The lab uses a fixed penalty grid and scores each resulting tree on held-out rows.

## Matrix form

Suppose $m$ candidate trees have risks $r\in\mathbb R^m$ and leaf counts $l\in\mathbb R^m$. For a vector $a$ of $q$ nonnegative penalties, the $m\times q$ cost matrix compares all candidates. Minimize down each column.

$$
C=[r,\ l]\begin{bmatrix}\mathbf1_q^\top\\a^\top\end{bmatrix},\quad C_{ij}=r_i+a_j l_i\tag{1}
$$

$$
\alpha_{\rm tie}=\frac{R(\text{collapsed leaf})-R(\text{subtree})}{L_{\rm subtree}-1}\tag{2}
$$

Subtract the collapsed cost from the subtree cost. At a tie the reduction in training risk exactly pays for the $L_{\rm subtree}-1$ extra leaves.

### Find the penalty at which a branch disappears

Pre-pruning limits growth via depth or minimum leaf size. Post-pruning compares a fitted subtree $T_t$ to replacing it with a single leaf $t$. Let $R$ be total training impurity weighted by each leaf's fraction of all samples. At a tie $R(t)+\alpha=R(T_t)+\alpha |L(T_t)|$.

Rearranging gives the critical penalty. Every pruning of the current tree collapses a collection of disjoint branches. At branch $t$ with $L_t>1$ leaves, the cost change is $(L_t-1)(\alpha_t-\alpha)$. These changes add, so no pruning improves cost below the smallest $\alpha_t$. At that threshold collapsing a minimizing branch ties the current tree. For larger penalties, retaining that entire branch costs more. A partial pruning inside the branch cannot improve on collapsing it either. At the threshold it costs at least as much by the same argument, and it has more leaves. We may therefore keep the branch collapsed and repeat on the smaller tree, recomputing the thresholds.

Choose the penalty by validation. A fixed grid avoids constructing candidates from validation labels.

$$
R_\alpha(T)=R(T)+\alpha |L(T)|,\qquad \alpha_t=\frac{R(t)-R(T_t)}{|L(T_t)|-1}\tag{3}
$$

## Worked matrix example

$$
\begin{bmatrix}0.060&3\\0.075&2\\0.100&1\end{bmatrix}\begin{bmatrix}1&1&1\\0.01&0.02&0.03\end{bmatrix}=\begin{bmatrix}0.090&0.120&0.150\\0.095&0.115&0.135\\0.110&0.120&0.130\end{bmatrix}\tag{4}
$$

The column minima select three leaves, then two, then one. At 0.02 the two extreme candidates tie, yet the middle tree is cheaper. This matrix compares already constructed candidates. Weakest-link pruning generates a nested sequence of candidates.

### A pairwise pruning decision

A three-leaf subtree contributes 0.06 and its collapsed leaf contributes 0.10. The tie is $(.10-.06)/(3-1)=.02$. At .01 keep the branch since .09 is below .11. At .03 collapse since .13 is below .15.

## Why larger penalties cannot favor a larger optimal tree

For a fixed collection of candidate trees, choose minimizers $T_1,T_2$ at penalties $\alpha_1<\alpha_2$. Write their risks and leaf counts as $(R_1,L_1)$ and $(R_2,L_2)$. Each minimizer must beat the other at its own penalty, so

$$
\begin{aligned}
R_1+\alpha_1L_1&\le R_2+\alpha_1L_2,\\
R_2+\alpha_2L_2&\le R_1+\alpha_2L_1.
\end{aligned}\tag{5}
$$

Add the inequalities and cancel both risks. Then $(\alpha_2-\alpha_1)(L_2-L_1)\le0$. The penalty difference is positive, forcing $L_2\le L_1$. This argument concerns optimal **training objectives**. It makes no monotonicity claim about validation error.

The minimum of the affine cost lines is their lower envelope. In the example, comparing three leaves to two yields a crossing at $(0.075-0.060)/(3-2)=0.015$. Comparing two to one yields $0.025$. At the crossing of the outer two candidates, the middle candidate is cheaper. Only crossings on the lower envelope can change the optimum.

Use the matrix of costs to check a proposed list of trees. Generating the weakest-link sequence still requires the nested subtrees and their individual branch risks.

### Trace one matrix entry

![Evaluate every tree at the middle penalty. Risk and leaves (3 by 2) times Penalty column (2 by 1) gives Tree costs (3 by 1). Row 2, column 1 gives 0.115.](../diagrams/matrix/26_pruning.svg)

The second entry 0.115 is the minimum. Both the larger and the smaller tree cost 0.120.

## Further analysis

**Can a subtree be skipped along the pruning path?**

Compare candidate trees with 1, 2 and 4 leaves and respective training risks .30, .25 and .10. Determine whether the two-leaf tree ever minimizes penalized risk.

For leaf count $m$ write $C_m=R_m+\alpha m$. The two-leaf candidate must beat both endpoints simultaneously.

$$
C_2\le C_1\iff\alpha\le.05,\qquad C_2\le C_4\iff\alpha\ge.075.\tag{6}
$$

No penalty satisfies both inequalities. The other candidates tie at $\alpha=(.30-.10)/3=1/15$. Smaller penalties favor four leaves and larger penalties favor one. A search over penalties can skip an intermediate size entirely.

**Implementation problem.** Compute the winning size on both sides of the crossing between the smallest and largest candidates. Check the tie itself.

[Companion problem set](../notebooks/26_pruning.ipynb) · [Study note](../notes/26_pruning.md#problems)

**Connection to [Decision Trees (ID3, C4.5, CART)](24_decision_trees.md).** Why can a split with positive training gain disappear once we charge for the extra leaf?

## Quick revision

**What to remember.** Cost-complexity pruning trades a reduction in training impurity against the number of leaves.

**Recall.** Does minimizing the penalized training cost also choose the best penalty for new observations?

<details>
<summary>Check your answer</summary>

No. Compare validation scores across penalties using identical folds. A larger penalty raises the cost of every given tree even when its selected subtree generalizes better.

</details>

[Matrix notation](../REVISION.md#matrix-notation) · [All revision topics](../REVISION.md) · [Practice in Colab](../notebooks/26_pruning.ipynb)

## Notebook experiment

Trace all three costs. Which candidate is cheapest when the two extremes cross?

<details>
<summary>How to interpret the experiment</summary>

At 0.02 the two-leaf tree costs 0.115 while both alternatives cost 0.12. The lowest curve identifies the training objective winner at a fixed penalty. Validation is still needed to choose the penalty.

</details>

### From the example to a fitted model

The two noisy arcs require a curved boundary. This common dataset helps compare local votes, kernels, trees and neural networks.

$$
\hat h_k(x)=(\hat f_k\circ\hat\phi_k)(x)\tag{7}
$$

Keep the selected columns in their original units. Estimate branches retained and leaf probabilities using only the training fold. Apply the frozen pipeline to its validation rows and compare **accuracy** across the same folds. Compare validation accuracy against the number of surviving leaves. A plateau may support a simpler tree.

<details>
<summary>Formal prediction problem and risk</summary>

For independent pairs $(X,Y)\sim P$ on $\mathbb R^d\times\{0,1\}$, consider subtrees of a grown classification tree. Use misclassification loss $\mathbf1[\hat y\ne y]$ for the final decision. For a candidate rule $h\in\mathcal H$, $R$ averages over new draws from $P$ and $\hat R_n$ averages over the $n$ observations.

$$
R(h)=\mathbb E_P[\ell(Y,h(X))],\qquad
\hat R_n(h)=\frac1n\sum_{i=1}^n\ell(y_i,h(x_i)).\tag{8}
$$

</details>

## Cost and failure modes

For $M$ nodes a bottom-up pass costs $O(M)$ time and storage. Repeating naively can take $O(M^2)$. Treat near-ties carefully. A large train-validation gap suggests pruning. Excessive pruning can erase small important classes, so inspect class recall.

## Check your understanding

1. At what penalty should a four-leaf subtree of risk .05 be replaced by a leaf of risk .14?
2. Record the depth and leaf count at every penalty. Which smaller tree is within one fold standard deviation of the best? Use only training and validation rows for this experiment.

<details>
<summary>Check your answer to exercise 1</summary>

Solve $.05+4\alpha=.14+\alpha$ to get $\alpha=.03$. The simpler tree wins strictly above that value and ties at the threshold.

</details>

[Compare with Random Forests](28_random_forests.md) · [Pipeline concepts](../../12_ml_pipeline_concepts/README.md) · [Module index](../README.md)
