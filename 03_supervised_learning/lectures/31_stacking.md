# 03.6d · Stacking (Stacked Generalization)

**Module 03** · Supervised Learning · Syllabus 6d · [Open the notebook](../notebooks/31_stacking.ipynb)  
**Prerequisite** · [Bagging (Bootstrap Aggregating)](29_bagging.md)

[Matrix form](#matrix-form) · [Worked example](#worked-matrix-example) · [Derivation](#derive-the-out-of-fold-design-as-a-sum-of-blocks) · [Further analysis](#further-analysis) · [Quick revision](#quick-revision)

Stacking trains a second model on predictions from several base models. During training each row must receive predictions from base fits that excluded that row.

**How can one learner combine other models without learning from their memorized answers?**

![Models trained on B and C predict A. The other two folds rotate in the same way, filling a table of predictions for the combiner.](../diagrams/31_stacking.svg)

*Each row in the combiner’s training table comes from base models that did not see that row. The fitted stack still needs separate evaluation data.*

## Teach a second model when to trust the first models

Imagine two delay predictors. A logistic model captures broad trends. A neighborhood classifier detects local exceptions. Stacking fits a third model, called a meta-model, using the predictions of the other two as its input features.

A tempting shortcut is to train both base models on all available rows and ask them to predict those same rows. A one-neighbor model would retrieve each unique training row itself. The meta-model would learn that this member is perfect and may rely entirely on it.

### Build a fair training table

Split the training data into three groups. The symbol $Z$ denotes the table of base predictions used to train the combiner.

| Base training rows | Rows receiving predictions in $Z$ |
|---|---|
| B and C | A |
| A and C | B |
| A and B | C |

Every row contributes a training label to the combiner, but each prediction in its row of $Z$ comes from a model that excluded that row. The same exclusion applies to scaling, encoding and feature selection. These are out-of-fold predictions.

### Training and serving are different steps

For binary classification the lab learns $P(Y=1\mid Z)=\sigma(b+w_1Z_1+w_2Z_2)$. The learned weights need not be positive or sum to one. At deployment refit each base pipeline on all the training data, then pass its new predictions through the fitted combiner. Hold out an additional outer fold to evaluate the stack. The arithmetic example below uses fixed trial weights to show how to read $Z$ before learning them.

## Matrix form

Let $m$ be the number of base models and $k(i)$ the inner fold containing row $i$. For binary classification, $Z\in\mathbb R^{n\times m}$ holds out-of-fold positive probabilities. Fit a logistic combiner with coefficients $a\in\mathbb R^m$.

$$
Z_{ij}=f_j^{(-k(i))}(x_i),\quad p=\sigma(Za+b\mathbf1_n)\tag{1}
$$

$$
\nabla_a L=Z^\top(p-y)/n,\qquad p_*=\sigma(Z_*a+b\mathbf1_q)\tag{2}
$$

The combiner treats a column of predictions like any other feature. Its validity depends on how that column was generated. Fit the entire base pipeline, including the scaler, inside each inner training fold.

### Fit a combiner without exposing its training labels

Assign each training row to an inner fold $k(i)$.

For every base model fit its full pipeline on the other folds and predict the omitted rows. This fills one column of $Z$ with out-of-fold predictions. Fit the meta-model $g$ on $(Z,y)$.

For a linear least squares combiner with loss $\|Zw-y\|^2/2$ and no intercept, the gradient is $Z^\top(Zw-y)$, giving normal equations $Z^\top Zw=Z^\top y$.

For classification use logistic loss on the probabilities. Refit each base on all available training rows before inference.

Use an outer split to evaluate the entire procedure.

$$
Z_{ij}=\hat f_j^{(-k(i))}(x_i),\qquad \hat y=g(\hat f_1(x),\ldots,\hat f_M(x))\tag{3}
$$

## Worked matrix example

$$
Z=\begin{bmatrix}0.2&0.4\\0.7&0.9\end{bmatrix},\quad y=\begin{bmatrix}0\\1\end{bmatrix},\quad a=0,\ b=0\tag{4}
$$

$$
\nabla_a L=\tfrac12\begin{bmatrix}0.2&0.7\\0.4&0.9\end{bmatrix}\begin{bmatrix}0.5\\-0.5\end{bmatrix}=\begin{bmatrix}-0.125\\-0.125\end{bmatrix}\tag{5}
$$

Both base probabilities are higher on the positive row. A first descent step increases both coefficients. To construct $Z_*$ for $q$ future rows, refit each base pipeline on all available training rows, keeping the learned combiner fixed.

### Compare with a fixed linear combiner

Two held-out probability columns are $(.2,.7)$ and $(.4,.9)$. A trial combiner with weights $(.25,.75)$ gives $.05+.30=.35$ and $.175+.675=.85$. For labels $(0,1)$ the mean squared probability error is $(.35^2+.15^2)/2=.0725$. An in-sample memorizer could misleadingly score zero.

## Derive the out-of-fold design as a sum of blocks

Let $S_k$ select the $n_k$ validation rows of inner fold $k$ from the $n$ training rows. Each $S_k$ is $n_k\times n$. Let $P_k$ be the $n_k\times m$ table of base predictions for those rows, fitted using the complement. Multiplying by $S_k^\top$ scatters the predictions back to their original positions. Then

$$
Z=\sum_k S_k^\top P_k,\qquad \sum_k S_k^\top S_k=I_n.\tag{6}
$$

The identity holds because every row is held out exactly once. It checks coverage but cannot detect a scaler or supervised encoder trained outside the inner split. The models that generated $P_k$ must each learn their preprocessing on their own training rows.

For mean binary log loss, the derivative with respect to row $i$'s logit is $(p_i-y_i)/n$. Multiplying by each input and summing gives $Z^\top(p-y)/n$ for the slopes and $\mathbf1^\top(p-y)/n$ for the intercept. For a logistic combiner, augment $Z$ with an intercept column. At the zero initialization the probabilities are $1/2$. In the example, the sum of the errors is zero. The two base columns have equal gradients because their difference is a constant vector, orthogonal to those errors.

**Identifiability.** Here $Z_{:2}=Z_{:1}+0.2\mathbf1$. The augmented matrix is rank deficient. Changing $(b,a_1,a_2)$ by $t(-0.2,-1,1)$ leaves the logits unchanged. A penalty on the slopes can stabilize the weights, and held-out comparisons reveal whether the extra base model is useful.

### Trace one matrix entry

![One combiner update before averaging. Zᵀ (2 by 2) times Errors (2 by 1) gives Gradient sum (2 by 1). Row 2, column 1 gives −1/4.](../diagrams/matrix/31_stacking.svg)

Both entries are −1/4. Averaging over two examples gives a gradient of −1/8 for each slope.

## Further analysis

**How does leakage appear in a prediction matrix?**

For a fixed linear smoother, show why an out-of-fold prediction cannot use the row's own target. Test whether a zero diagonal alone rules out leakage from another row in the same fold.

Use folds $\{1,2\}$ and $\{3,4\}$ and a learner returning the training mean. The out-of-fold column $z=Hy$ is generated by

$$
H=\tfrac12\begin{bmatrix}0&0&1&1\\0&0&1&1\\1&1&0&0\\1&1&0&0\end{bmatrix}.\tag{7}
$$

Every block mapping a fold's labels to its own rows is zero. A zero diagonal alone would still allow row 1 to use row 2. For an honest fold, all training operations including label-based feature selection must exclude both held-out rows.

**Implementation problem.** Construct the two-fold mean-prediction operator for four rows. Perturb one label and identify exactly which meta-features change.

[Companion problem set](../notebooks/31_stacking.ipynb) · [Study note](../notes/31_stacking.md#problems)

**Connection to [Voting Classifiers](32_voting.md).** What training data would you need to learn voter weights without using the test set?

## Quick revision

**What to remember.** Out-of-fold predictions teach the combiner how its members behave on unseen rows.

**Recall.** Why is an outer validation split needed if every row in $Z$ was held out?

<details>
<summary>Check your answer</summary>

Each row was held out from the base models, but its label trained the combiner. Only an outer split evaluates the entire stack on unseen examples.

</details>

[Matrix notation](../REVISION.md#matrix-notation) · [All revision topics](../REVISION.md) · [Practice in Colab](../notebooks/31_stacking.ipynb)

## Notebook experiment

Can a one-neighbor model get every training label right while getting every leave-one-out label wrong?

<details>
<summary>How to interpret the experiment</summary>

Every immediate neighbor has the opposite label on this deliberately alternating dataset. Removing the diagonal changes accuracy from 100% to 0%. The combiner must see how each learner behaves on omitted rows.

</details>

### From the example to a fitted model

The two noisy arcs require a curved boundary. This common dataset helps compare local votes, kernels, trees and neural networks.

$$
\hat h_k(x)=(\hat f_k\circ\hat\phi_k)(x)\tag{8}
$$

On each training fold, pass raw columns to the stack and fit scalers inside each inner training split. Learn base pipelines and out-of-fold combiner using only the training fold. Apply the frozen pipeline to its validation rows and compare **accuracy** across the same folds. The outer folds assess the complete stack. The inner folds generate the probabilities that train the combiner.

<details>
<summary>Formal prediction problem and risk</summary>

For independent pairs $(X,Y)\sim P$ on $\mathbb R^d\times\{0,1\}$, consider learned combinations of base predictions. Use negative log probability of the observed class, $-\log p_y(x)$. For a candidate rule $h\in\mathcal H$, $R$ averages over new draws from $P$ and $\hat R_n$ averages over the $n$ observations.

$$
R(h)=\mathbb E_P[\ell(Y,h(X))],\qquad
\hat R_n(h)=\frac1n\sum_{i=1}^n\ell(y_i,h(x_i)).\tag{9}
$$

</details>

## Cost and failure modes

With $F$ inner folds and $M$ learners expect $(F+1)M$ base fits per stack and $O(nM)$ meta-data storage for binary predictions. Nearly identical columns make coefficients unstable. Regularize and compare with simple voting. Put all learned transforms inside the base pipelines.

## Check your understanding

1. Show why a one-neighbor model on unique inputs can yield a perfect in-sample meta-feature.
2. Remove one base model. Compare the stack with each member on the outer folds. Use only training and validation rows for this experiment.

<details>
<summary>Check your answer to exercise 1</summary>

Each training row is its own unique nearest neighbor at distance zero. Its class probability is then the indicator of its own label. An omitted row cannot use this shortcut.

</details>

[Compare with Voting Classifiers](32_voting.md) · [Pipeline concepts](../../12_ml_pipeline_concepts/README.md) · [Module index](../README.md)
