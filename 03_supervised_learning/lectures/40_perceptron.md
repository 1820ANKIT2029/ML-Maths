# 03.7a · Perceptron

**Module 03** · Supervised Learning · Syllabus 7a · [Open the notebook](../notebooks/40_perceptron.ipynb)  
**Prerequisite** · [Support Vector Machines (SVM)](19_svm.md)

[Matrix form](#matrix-form) · [Worked example](#worked-matrix-example) · [Derivation](#how-one-mistake-moves-every-other-margin) · [Further analysis](#further-analysis) · [Quick revision](#quick-revision)

The perceptron makes a signed decision and updates its coefficients immediately on a mistake or tie. Unlike a probability model, it needs only the sign of each score.

**How does a single mistake rotate a linear decision boundary?**

![A positive example at 2 and a negative one at 0 are shown. Before the second update the boundary is at −0.5. After the second update it is at 0, so the negative example is now a tie.](../diagrams/40_perceptron.svg)

*The score changes from 1 + 2x to 2x. A correction improves the signed score of the mistaken row, but it can take more updates to classify it strictly.*

## Learn a boundary one mistake at a time

A perceptron processes one labeled example, makes a binary prediction and changes its weights if the example is misclassified or exactly on the boundary. With two features its score is $s=w_1x_1+w_2x_2+b$. Points with score zero form a straight line. Scores on opposite sides have opposite signs.

### The direction of the correction

Use labels $y\in\{-1,+1\}$. A correct prediction away from a tie has $ys>0$. If $ys\le0$, choose a positive step size $\eta$ and update

$$
w'=w+\eta yx,\qquad b'=b+\eta y.\tag{1}
$$

For a positive example this moves the weights along $x$. For a negative one it moves against $x$. Check the score of this same row after the change.

$$
y(w'^\top x+b')=y(w^\top x+b)+\eta(\|x\|^2+1).\tag{2}
$$

The extra one comes from updating the bias. In the proof below the bias is absorbed into a constant input, so the norm already includes that coordinate. A correction improves this row's signed score. It may also turn a previously correct example into a mistake.

### When should the process stop?

One complete pass through the data is an epoch. If an epoch needs no corrections, all training rows have positive signed score. The mistake bound below requires a positive separating margin $\gamma$ and a bound $R$ on the lengths of augmented inputs. Conflicting labels on the very same feature vector violate separability. An epoch limit prevents endless updates when that happens.

## Matrix form

For $n$ rows and $d$ inputs, let $A=[\mathbf1_n,X]$ and $\theta=(b,w^\top)^\top$. Signed labels $y_i$ are $-1$ or $1$. The vector $m$ tests every row at the current weights. Select one offending row $i$ and update before checking the next.

$$
m=\operatorname{diag}(y)A\theta,\qquad \theta_{\rm new}=\theta+\eta y_i A_{i:}^\top\quad\text{when }m_i\le0\tag{3}
$$

The intercept is the weight on the leading 1. Updating that coordinate by $\eta y_i$ moves the boundary, while updating the remaining coordinates can change its orientation.

### Bound the number of mistakes

Use signed labels and an augmented intercept. The update increases the mistaken row's signed score by $\eta\|x_i\|^2$.

For unit step, zero initialization and a unit separator $u$ with $y_i u^\top x_i\ge\gamma>0$, each mistake increases $u^\top w$ by at least $\gamma$.

After $M$ updates this gives $M\gamma\le u^\top w\le\|w\|$. Meanwhile $\|w+y_ix_i\|^2=\|w\|^2+2y_iw^\top x_i+\|x_i\|^2\le\|w\|^2+R^2$ when $\|x_i\|\le R$.

Thus $M^2\gamma^2\le MR^2$ and $M\le(R/\gamma)^2$.

$$
y_iw^\top x_i\le0\ \Longrightarrow\ w\leftarrow w+\eta y_i x_i\tag{4}
$$

## Worked matrix example

$$
A=\begin{bmatrix}1&2\\1&0\end{bmatrix},\quad y=\begin{bmatrix}1\\-1\end{bmatrix},\quad\theta_0=\begin{bmatrix}0\\0\end{bmatrix},\quad\eta=1\tag{5}
$$

$$
\theta_1=\begin{bmatrix}1\\2\end{bmatrix},\qquad \theta_2=\begin{bmatrix}1\\2\end{bmatrix}-\begin{bmatrix}1\\0\end{bmatrix}=\begin{bmatrix}0\\2\end{bmatrix}\tag{6}
$$

The first tie triggers a positive update. The second row now scores 1, giving signed score −1. After its update the full signed-score vector is $(4,0)^\top$. The second observation still lies on the boundary.

<details>
<summary>Check the arithmetic with scalar equations</summary>

Starting at $(0,0)$ use $x=(1,2)$ with label 1. The tie triggers an update to $(1,2)$. Next $x=(1,0)$ with label $-1$ gives signed score $-1$. Subtract the row to obtain $(0,2)$. The second point is now exactly on the boundary.

</details>

## How one mistake moves every other margin

Write $a_i=A_{i:}^\top$ for the augmented input, $D=\operatorname{diag}(y)$ and $e_i$ for a unit vector selecting the mistaken row. A perceptron step has the equivalent forms

$$
\theta'=\theta+\eta y_i a_i=\theta+\eta A^\top D e_i.\tag{7}
$$

Multiplying by $DA$ yields a rule for the entire vector of signed scores. With Gram matrix $K=AA^\top$,

$$
m'=m+\eta DKD e_i,\qquad
m'_j-m_j=\eta y_jy_i a_j^\top a_i.\tag{8}
$$

The current margin increases by $\eta\|a_i\|^2$. Another row's margin may fall if its label and geometric alignment disagree. In the example $K=\left[\begin{smallmatrix}5&1\\1&1\end{smallmatrix}\right]$. The first update adds $(5,-1)^\top$ to the margins. The second adds $(-1,1)^\top$, giving $(4,0)^\top$. A further pass is necessary because a tie still triggers the update.

If $c_i$ counts how often row $i$ has triggered a step, zero initialization and constant step size give $\theta=\eta A^\top D c$. Prediction can be written as a weighted sum of inner products with training rows. This is the bridge to the kernel perceptron.

### Trace one matrix entry

![Cross-effects of the two perceptron updates. Signed Gram matrix (2 by 2) times Update counts (2 by 1) gives Signed margins (2 by 1). Row 2, column 1 gives 0.](../diagrams/matrix/40_perceptron.svg)

The second example’s own gain of 1 cancels the −1 caused by the first update. A zero margin is a tie.

## Further analysis

**How many mistakes can the perceptron make on separable data?**

Assume bounded input length and a positive separating margin. Prove a finite mistake bound by comparing progress along a separator with growth of the weight norm.

Let $\|x_i\|\le R$ and assume a unit vector $u$ satisfies $y_i u^\top x_i\ge\gamma>0$ with labels $\pm1$. Start at zero. When $y_iw^\top x_i\le0$, update $w'=w+y_ix_i$. Each update increases $u^\top w$ by at least $\gamma$, while

$$
\|w'\|^2=\|w\|^2+2y_iw^\top x_i+\|x_i\|^2\le\|w\|^2+R^2.\tag{9}
$$

After $M$ mistakes, $M\gamma\le u^\top w_M\le\|w_M\|\le R\sqrt M$ by Cauchy–Schwarz. Therefore $M\le(R/\gamma)^2$. A bias can be included by augmenting the examples and recomputing both constants. With no positive margin the proof supplies no stopping guarantee.

**Implementation problem.** Train on four separable examples from zero weights. Record each mistaken update and check both inequalities and the final bound.

[Companion problem set](../notebooks/40_perceptron.ipynb) · [Study note](../notes/40_perceptron.md#problems)

**Connection to [Support Vector Machines (SVM)](19_svm.md).** How does increasing the geometric margin affect both the mistake bound and the separating hyperplane?

## Quick revision

**What to remember.** Each mistake changes the weights in a direction that improves the current signed score.

**Recall.** Does a correction guarantee that the updated row is now strictly correct?

<details>
<summary>Check your answer</summary>

No. Its signed score increases by $\eta\|A_{i:}\|^2$, but that may only bring it to zero or leave it negative. Other rows can also change sign.

</details>

[Matrix notation](../REVISION.md#matrix-notation) · [All revision topics](../REVISION.md) · [Practice in Colab](../notebooks/40_perceptron.ipynb)

## Notebook experiment

Train on the same features twice. What changes when a duplicate input receives the opposite label?

<details>
<summary>How to interpret the experiment</summary>

The consistent labels allow an epoch with zero updates. The conflicting pair cannot both have positive signed scores. The second run keeps revisiting the conflict even though every update improves the current row.

</details>

### From the example to a fitted model

A binary outcome depends on two measurements through linear log odds. Drawing random labels makes even the true decision rule imperfect.

$$
\hat h_k(x)=(\hat f_k\circ\hat\phi_k)(x)\tag{10}
$$

On each training fold, estimate feature means and standard deviations for scaling. Learn a separating weight vector and bias using only the training fold. Apply the frozen pipeline to its validation rows and compare **accuracy** across the same folds. The labels include noise. Check whether additional passes consistently improve the margin or validation accuracy.

<details>
<summary>Formal prediction problem and risk</summary>

For independent pairs $(X,Y)\sim P$ on $\mathbb R^d\times\{0,1\}$, consider linear threshold functions. Use perceptron loss $\max(0,-yf(x))$ with updates on ties. Convert the binary labels to $\{-1,1\}$ for this derivation. For a candidate rule $h\in\mathcal H$, $R$ averages over new draws from $P$ and $\hat R_n$ averages over the $n$ observations.

$$
R(h)=\mathbb E_P[\ell(Y,h(X))],\qquad
\hat R_n(h)=\frac1n\sum_{i=1}^n\ell(y_i,h(x_i)).\tag{11}
$$

</details>

## Cost and failure modes

One epoch costs $O(nd)$ time and $O(d)$ weight storage. Scale inputs to avoid very large updates. The mistake bound assumes separability. Watch oscillation on noisy labels and compare averaged updates or a regularized SVM.

## Check your understanding

1. Show that no affine line can classify all four XOR corners correctly.
2. Replace sampled labels by a deterministic threshold and plot mistakes per pass. Use only training and validation rows for this experiment.

<details>
<summary>Check your answer to exercise 1</summary>

Both diagonals have midpoint $(.5,.5)$. An affine score there must equal the average of the two endpoint scores on either diagonal. It cannot be strictly positive and strictly negative at once.

</details>

[Compare with Multi-layer Perceptron (MLP)](41_mlp.md) · [Pipeline concepts](../../12_ml_pipeline_concepts/README.md) · [Module index](../README.md)
