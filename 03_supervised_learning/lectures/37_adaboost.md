# 03.6j · AdaBoost

**Module 03** · Supervised Learning · Syllabus 6j · [Open the notebook](../notebooks/37_adaboost.ipynb)  
**Prerequisite** · [Gradient Boosting Machines (GBM)](33_gradient_boosting.md)

[Matrix form](#matrix-form) · [Worked example](#worked-matrix-example) · [Derivation](#derive-a-bound-on-the-training-error-from-the-weight-updates) · [Further analysis](#further-analysis) · [Quick revision](#quick-revision)

AdaBoost trains weak classifiers in sequence. Examples missed by the current rule gain influence, while each learner's contribution to the final vote depends on its weighted error.

**Why does the next stump pay more attention to a mistake?**

![Four equally weighted cases start at 25% each. After the fourth is misclassified it gets 50% and each correct case gets one sixth.](../diagrams/37_adaboost.svg)

*The mistaken row now carries the same training weight as all three correct rows combined. The next stump has a strong incentive to correct it.*

## Give the next learner a different training distribution

Suppose a simple rule makes one mistake among four cases. A second learner trained with the same priorities may repeat the same rule. AdaBoost changes the weights of the cases before asking the next learner to fit them.

Start with weights $D_i=1/n$. A weak learner such as a one-split tree predicts $h(x_i)\in\{-1,+1\}$. Its error is the total weight of the incorrect rows.

$$
e=\sum_iD_i\mathbf1[y_i\ne h(x_i)].\tag{1}
$$

If the four weights are $(0.1,0.1,0.1,0.7)$, a mistake on the last point costs 0.7, while mistakes on the first three together cost 0.3. Raw counts give the opposite ranking.

### Link the training weights to the final vote

The ensemble score is $F_T(x)=\sum_t\alpha_t h_t(x)$. The predicted sign comes from this weighted vote. A more reliable binary learner receives a larger positive coefficient. At $e=0.5$ the coefficient is zero because the learner is no better than a random sign under the current weights.

After a new vote, an incorrect row gets multiplied by $e^{\alpha_t}$ and a correct row by $e^{-\alpha_t}$ before normalization. The ratio of these multipliers is $\exp(2\alpha_t)=(1-e)/e$. Thus at weighted error $1/4$ the incorrectly classified cases become three times as important relative to the correct ones. Here $e$ in an exponent denotes the exponential base, while the error rate is the variable in the fraction.

## Matrix form

Let $H\in\{-1,1\}^{n\times T}$ store signed predictions, with $h_t=H_{:t}$. The vector $D_t$ is a distribution over rows and $y$ contains signed labels. For a binary weak learner with $0<e_t<1/2$, use the following convention.

$$
m_t=y\odot h_t,\quad e_t=D_t^\top\mathbf1[m_t<0],\quad \alpha_t=\tfrac12\log\frac{1-e_t}{e_t}\tag{2}
$$

$$
u=D_t\odot\exp(-\alpha_t m_t),\quad D_{t+1}=\frac{u}{\mathbf1_n^\top u},\qquad \hat y=\operatorname{sign}(H\alpha)\tag{3}
$$

A correct row has $m_i=1$ and a mistaken row has $m_i=-1$. Their exponential factors differ by a ratio of $\exp(2\alpha_t)$. Normalize only after applying both factors.

### Choose a learner's vote from its weighted error

For binary labels and stumps in $\{-1,1\}$ use exponential loss $e^{-yF(x)}$. Normalize current losses into weights $D_i$.

Adding $\alpha h$ multiplies loss by $e^{-\alpha}$ on correct rows and $e^\alpha$ on mistakes.

With weighted error $e$, minimize $Z=(1-e)e^{-\alpha}+ee^\alpha$. The derivative vanishes at $ee^\alpha=(1-e)e^{-\alpha}$, yielding the displayed coefficient for $0<e<1/2$. Renormalize by $Z$ and classify by the sign of the weighted sum. Libraries may rescale the binary coefficients while preserving decisions.

$$
\alpha_t=\tfrac12\log((1-e_t)/e_t),\quad D_{t+1,i}\propto D_{t,i}e^{-\alpha_t y_i h_t(x_i)}\tag{4}
$$

## Worked matrix example

$$
D_1=\tfrac14\mathbf1_4,\quad m_1=\begin{bmatrix}1\\1\\1\\-1\end{bmatrix},\quad e_1=1/4,\quad \alpha_1=\tfrac12\log 3\tag{5}
$$

$$
D_2=\tfrac16\begin{bmatrix}1\\1\\1\\3\end{bmatrix}\tag{6}
$$

The wrong row has three times the weight of each correct row after the update. The four weights sum to one. A new learner that fixes the last row while missing two of the first three has weighted error $1/3$.

### Verify normalization

The three correct examples get unnormalized mass $1/(4\sqrt3)$ each and the mistake gets $\sqrt3/4$. Their sum is $\sqrt3/2$. Dividing by this normalizer gives $1/6$ for each correct example and $1/2$ for the mistake.

## Derive a bound on the training error from the weight updates

Let $F_t=\sum_{j=1}^t\alpha_j H_{:j}$ denote the vector of accumulated scores, starting at zero. Define the average exponential loss $L_t=\mathbf1^\top\exp(-y\odot F_t)/n$. Normalize the previous losses to form $D_t$. Adding a new column changes the loss by a multiplicative factor,

$$
\frac{L_t}{L_{t-1}}
=\sum_i D_{t,i}\exp(-\alpha_t y_i h_{t,i})
=(1-e_t)e^{-\alpha_t}+e_t e^{\alpha_t}=Z_t.\tag{7}
$$

At $\alpha_t=\frac12\log((1-e_t)/e_t)$, both summands are $\sqrt{e_t(1-e_t)}$. Since $L_0=1$, multiplying round by round yields

$$
\frac1n\sum_i\mathbf1[y_iF_{T,i}\le0]
\le L_T=\prod_{t=1}^T 2\sqrt{e_t(1-e_t)}.\tag{8}
$$

The inequality follows pointwise. A nonpositive margin contributes at least one to the exponential loss. Positive margins still contribute a positive amount. At weighted error $1/4$ the factor is $\sqrt3/2\approx0.866$, so that round decreases exponential loss. The bound can remain loose, especially in the first few rounds.

The figure compares two candidate weak learners using the next distribution. Repeating the first learner now gives error $1/2$ and therefore zero additional vote. The second candidate makes two mistakes but carries less weighted error.

### Trace one matrix entry

![Which learner should receive the next vote?. Mistake masks (2 by 4) times Updated weights (4 by 1) gives Weighted errors (2 by 1). Row 2, column 1 gives 1/3.](../diagrams/matrix/37_adaboost.svg)

The second learner misses two lighter rows. Their combined weight is 1/3, below the current stump’s 1/2.

## Further analysis

**Why should a nearly random stump receive so little weight?**

Express the exponential loss reduction in terms of the edge over chance. Compare errors of .49 and .25.

Let $\epsilon$ be weighted error and $\delta=1/2-\epsilon$ the improvement over chance. For coefficient $a$ the multiplicative loss factor is $Z(a)=(1-\epsilon)e^{-a}+\epsilon e^a$. Equating its derivative to zero gives $a^*=\tfrac12\log((1-\epsilon)/\epsilon)$.

$$
Z(a^*)=2\sqrt{\epsilon(1-\epsilon)}=\sqrt{1-4\delta^2}\approx1-2\delta^2.\tag{9}
$$

For $0<\epsilon<1$ the curvature $Z''(a)=Z(a)>0$ proves that the stationary point is the unique minimum. At zero error $Z(a)=e^{-a}$ has no finite minimizer and the perfect learner can end training. The last approximation uses a first-order expansion of the square root near one. At error .49 the loss decreases by about .02 percent. At .25 it decreases by about 13.4 percent. These figures describe one round of training under the current weights.

**Implementation problem.** Compute the optimal coefficient and normalization factor for each error. Check their relationship with the edge.

[Companion problem set](../notebooks/37_adaboost.ipynb) · [Study note](../notes/37_adaboost.md#problems)

**Connection to [Gradient Boosting Machines (GBM)](33_gradient_boosting.md).** Which first-order quantity would you fit if you used an exponential loss instead of squared error?

## Quick revision

**What to remember.** Exponential loss increases the relative influence of mistakes at the next round.

**Recall.** Why stop or reconsider a candidate at weighted error 0.5?

<details>
<summary>Check your answer</summary>

Its vote coefficient is zero, so it changes neither the ensemble score nor the training weights. At zero error the logarithm diverges, so handle a perfect learner separately.

</details>

[Matrix notation](../REVISION.md#matrix-notation) · [All revision topics](../REVISION.md) · [Practice in Colab](../notebooks/37_adaboost.ipynb)

## Notebook experiment

Compare two candidate stumps after the first weight update. Could the one making more mistakes win?

<details>
<summary>How to interpret the experiment</summary>

The first stump misses only the heavy row and now costs 0.5. The second misses two light rows and costs one third. The next learner can improve the ensemble by making a different set of mistakes.

</details>

### From the example to a fitted model

The two noisy arcs require a curved boundary. This common dataset helps compare local votes, kernels, trees and neural networks.

$$
\hat h_k(x)=(\hat f_k\circ\hat\phi_k)(x)\tag{10}
$$

Keep the selected columns in their original units. Estimate stumps and voting weights using only the training fold. Apply the frozen pipeline to its validation rows and compare **accuracy** across the same folds. Look for diminishing returns on noisy arc labels. Reweighting repeatedly can emphasize ambiguous points.

<details>
<summary>Formal prediction problem and risk</summary>

For independent pairs $(X,Y)\sim P$ on $\mathbb R^d\times\{0,1\}$, consider weighted combinations of weak class predictions. Use exponential loss $e^{-yf(x)}$. Convert the binary labels to $\{-1,1\}$ for this derivation. For a candidate rule $h\in\mathcal H$, $R$ averages over new draws from $P$ and $\hat R_n$ averages over the $n$ observations.

$$
R(h)=\mathbb E_P[\ell(Y,h(X))],\qquad
\hat R_n(h)=\frac1n\sum_{i=1}^n\ell(y_i,h(x_i)).\tag{11}
$$

</details>

## Cost and failure modes

For $B$ rounds of sorted-stump fitting budget $O(Bdn\log n)$ time and $O(n+B)$ extra storage excluding sorting buffers. Stop at zero error and reject random-quality binary learners. Use log weights for long runs. Persistent noisy labels can absorb most weight.

## Check your understanding

1. Show that after the optimal update the selected stump has weighted error one half on the new distribution.
2. Increase the arc noise and check whether adding rounds still helps. Use only training and validation rows for this experiment.

<details>
<summary>Check your answer to exercise 1</summary>

At the optimum $ee^\alpha=(1-e)e^{-\alpha}$. The unnormalized weight on mistakes equals that on correct rows, so each group gets half after normalization.

</details>

[Compare with Gradient Boosting Machines (GBM)](33_gradient_boosting.md) · [Pipeline concepts](../../12_ml_pipeline_concepts/README.md) · [Module index](../README.md)
