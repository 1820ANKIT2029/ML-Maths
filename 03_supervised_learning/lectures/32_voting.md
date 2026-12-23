# 03.6e · Voting Classifiers

**Module 03** · Supervised Learning · Syllabus 6e · [Open the notebook](../notebooks/32_voting.ipynb)  
**Prerequisite** · [Logistic Regression](05_logistic_regression.md)

[Matrix form](#matrix-form) · [Worked example](#worked-matrix-example) · [Derivation](#what-does-a-soft-vote-minimize) · [Further analysis](#further-analysis) · [Quick revision](#quick-revision)

Voting combines several decisions with fixed weights. Hard voting counts the winning labels. Soft voting averages the full probability distributions before choosing the winning class.

**How can two of three classifiers vote yes while their average probability says no?**

![Three probabilities 0.51, 0.52 and 0.01 yield two positive votes but a mean probability of 0.347, below the threshold of 0.5.](../diagrams/32_voting.svg)

*The third model is much more confident. Hard voting gives it one vote, while averaging preserves the size of its probability estimate.*

## Combine decisions or combine probabilities?

Three classifiers review the same message. Two very slightly favor spam. One is almost certain it is legitimate. The final decision depends on how much information each classifier passes to the ensemble.

**Hard voting** asks each member for its most likely class. A 51% vote and a 99% vote carry the same weight when members are equally weighted. **Soft voting** asks each member for a probability for every class and averages the corresponding entries.

### Write both rules for two classes

Let $p_j$ be the spam probability of classifier $j$ and $w_j$ its fixed nonnegative weight. Use a strict majority for this example.

$$
\text{hard positive if }\sum_j w_j\mathbf1[p_j>0.5]>\tfrac12\sum_j w_j,\tag{1}
$$

$$
\text{soft positive if }\sum_j w_jp_j>\tfrac12\sum_j w_j.\tag{2}
$$

One rule thresholds before averaging. The other thresholds after averaging. A threshold is nonlinear, so the operations need not agree. Specify a tie policy, especially for even numbers of members.

### When should confidence matter?

If predictions near 0.9 only occur with 60% observed positives, the probabilities are poorly calibrated. A soft vote may be distorted by this member. Inspect validation reliability or log loss as well as accuracy. Three identical learners still make identical mistakes. Compare every ensemble with its strongest individual member.

## Matrix form

For one query, put the $K$ class probabilities from each of $B$ models in a row of $P\in\mathbb R^{B\times K}$. Let $H$ contain a one-hot winner per row, with ties resolved consistently. Choose $w\ge0$ with $\mathbf1^\top w=1$.

$$
p_{\rm soft}=P^\top w,\qquad p_{\rm hard}=H^\top w,\qquad \hat c=\arg\max_c p_c\tag{3}
$$

Each class receives one weighted sum across models. Replacing a probability row with a one-hot winner before averaging can change the decision, even with identical weights.

### Derive the probability average

Hard voting replaces each distribution by a one-hot winner and counts votes. Soft voting combines class probabilities.

For nonnegative weights with positive sum, minimize $\sum_j w_j(t-p_{jc})^2$. The derivative $2\sum_j w_j(t-p_{jc})$ vanishes at the weighted mean. These means sum to one across classes. The resulting distribution reflects confidence, so an overconfident member can dominate.

$$
\hat p_c=\sum_j w_j p_{jc}/\sum_j w_j,\qquad \hat y=\arg\max_c\hat p_c\tag{4}
$$

## Worked matrix example

$$
P=\begin{bmatrix}0.49&0.51\\0.48&0.52\\0.99&0.01\end{bmatrix},\quad H=\begin{bmatrix}0&1\\0&1\\1&0\end{bmatrix},\quad w=\tfrac13\mathbf1_3\tag{5}
$$

$$
P^\top w=\tfrac13\begin{bmatrix}1.96\\1.04\end{bmatrix},\qquad H^\top w=\tfrac13\begin{bmatrix}1\\2\end{bmatrix}\tag{6}
$$

With columns ordered as classes 0 and 1, soft voting selects 0 and hard voting selects 1. The third classifier assigns just 0.01 probability to class 1. The hard rule discards the magnitude of that disagreement.

<details>
<summary>Check the arithmetic with scalar equations</summary>

For positive probabilities $(.51,.52,.01)$ the first two exceed 0.5 and the hard vote is positive. The mean is $1.04/3$ or about .347, so soft voting chooses negative. Equal weights do not imply the same decision rule.

</details>

## What does a soft vote minimize?

Take a one-hot target $y$ and class-probability vectors $p_b$ from the rows of $P$. Use nonnegative weights summing to one. The soft vote $\bar p=P^\top w$ is valid because $\mathbf1_K^\top\bar p=(P\mathbf1_K)^\top w=\mathbf1_B^\top w=1$ and no entry is negative.

Expand each member's squared probability error around the ensemble.

$$
\begin{aligned}
\sum_b w_b\|p_b-y\|^2
&=\sum_b w_b\|(p_b-\bar p)+(\bar p-y)\|^2\\
&=\sum_b w_b\|p_b-\bar p\|^2+\|\bar p-y\|^2.
\end{aligned}\tag{7}
$$

The cross term vanishes because $\sum_b w_b(p_b-\bar p)=0$. The soft vote is therefore at least as good as the weighted average member under this squared probability score (the multiclass Brier score). The identity gives no guarantee of beating the strongest member, or of winning under zero-one loss.

For the positive probabilities $0.51,0.52,0.01$, the soft score is $1.04/3$. If the true class is positive, hard voting gets the label right and soft voting gets it wrong. That outcome is compatible with the identity because classification accuracy evaluates only the winning class.

### Trace one matrix entry

![Preserve confidence until after aggregation. Class rows Pᵀ (2 by 3) times Equal weights (3 by 1) gives Soft vote (2 by 1). Row 2, column 1 gives 26/75.](../diagrams/matrix/32_voting.svg)

The exact positive share is 26/75, about 0.347. Thresholding each model first would give a positive share of 2/3.

## Further analysis

**When does adding a second voter reduce squared probability error?**

For binary labels, decompose the average Brier loss of two voters into the loss of their mean prediction and a disagreement term.

For label $y\in\{0,1\}$, probabilities $p,q$ and their mean $m=(p+q)/2$, expand both errors around $m$. The cross terms sum to zero.

$$
\tfrac12[(p-y)^2+(q-y)^2]=(m-y)^2+\tfrac14(p-q)^2.\tag{8}
$$

The mean prediction cannot have greater Brier loss than the average voter. It can be worse than the stronger voter. Disagreement pays off only relative to a baseline that already includes the weaker model.

**Implementation problem.** Calculate all three quantities on a short validation sample. Check the equality and determine whether the ensemble beats the best individual.

[Companion problem set](../notebooks/32_voting.ipynb) · [Study note](../notes/32_voting.md#problems)

**Connection to [Stacking (Stacked Generalization)](31_stacking.md).** What assumptions about the weights are relaxed by fitting a second model to held-out predictions?

## Quick revision

**What to remember.** Votes preserve the winning label. Probability averaging also preserves the degree of confidence.

**Recall.** What must agree across models before you average probability columns?

<details>
<summary>Check your answer</summary>

The class order. After alignment, also inspect calibration. A poorly calibrated model can dominate the soft decision through extreme probabilities.

</details>

[Matrix notation](../REVISION.md#matrix-notation) · [All revision topics](../REVISION.md) · [Practice in Colab](../notebooks/32_voting.ipynb)

## Notebook experiment

Give the third model a weight between zero and one. Which rule changes its prediction first?

<details>
<summary>How to interpret the experiment</summary>

The hard vote stays positive throughout. The mean probability crosses 0.5 near a weight of 0.061 because the first two members are only slightly above the threshold.

</details>

### From the example to a fitted model

The two noisy arcs require a curved boundary. This common dataset helps compare local votes, kernels, trees and neural networks.

$$
\hat h_k(x)=(\hat f_k\circ\hat\phi_k)(x)\tag{9}
$$

Keep the selected columns in their original units. Estimate member parameters and class order using only the training fold. Apply the frozen pipeline to its validation rows and compare **accuracy** across the same folds. Same learners and weights, different aggregation. Identify where changing the rule changes the class.

<details>
<summary>Formal prediction problem and risk</summary>

For independent pairs $(X,Y)\sim P$ on $\mathbb R^d\times\{0,1\}$, consider fixed voting rules over learned classifiers. Use misclassification loss $\mathbf1[\hat y\ne y]$ for the final decision. For a candidate rule $h\in\mathcal H$, $R$ averages over new draws from $P$ and $\hat R_n$ averages over the $n$ observations.

$$
R(h)=\mathbb E_P[\ell(Y,h(X))],\qquad
\hat R_n(h)=\frac1n\sum_{i=1}^n\ell(y_i,h(x_i)).\tag{10}
$$

</details>

## Cost and failure modes

Sum base fitting costs. Combining $M$ sets of $K$ probabilities costs $O(MK)$ time per row and $O(K)$ streaming storage. Inspect calibration and pairwise errors on validation folds. Correlated errors limit gains. Avoid tuning weights on the test set.

## Check your understanding

1. How much weight must the third model lose for the soft decision to become positive if the first two weights are one?
2. Double the weight of the local model and count changed validation predictions. Use only training and validation rows for this experiment.

<details>
<summary>Check your answer to exercise 1</summary>

Let its new weight be $w$. A positive vote requires $1.03+.01w>.5(2+w)$, hence $w<3/49$. Starting from one, it must lose more than $46/49$ of its original weight.

</details>

[Compare with Stacking (Stacked Generalization)](31_stacking.md) · [Pipeline concepts](../../12_ml_pipeline_concepts/README.md) · [Module index](../README.md)
