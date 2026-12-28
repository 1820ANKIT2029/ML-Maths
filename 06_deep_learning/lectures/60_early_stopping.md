# 06.9b · Early Stopping

[Module](../README.md) · [Notation](../REVISION.md#notation) · [Study note](../notes/60_early_stopping.md) · [Full lecture](../lectures/60_early_stopping.md) · [Problem set](../notebooks/60_early_stopping.ipynb)

**Syllabus coverage.** Early Stopping

## 1. Why can stopping before minimum training loss improve predictions?

A flexible regressor first captures a stable trend and later follows sampling noise. Training error alone cannot identify the best stopping time.

Early stopping uses validation performance to choose a checkpoint along the optimization trajectory.

![training updates → validation scores → save best state → restore and test](../diagrams/60_early_stopping.svg)

## 2. Mathematical formulation

Check a validation metric after each training interval. Save the best weights, stop after sustained lack of improvement and restore the best checkpoint.

| Symbol | Meaning and shape |
|---|---|
| $X$ | n by d design |
| $y$ | target column |
| $w_t$ | weights after t updates |
| $\eta$ | step size |
| $A$ | X transpose X |
| $\lambda,w_*^{(\lambda)}$ | curvature and optimum coordinate along the corresponding eigenvector |

$$
w_{t+1}=(I-\eta A)w_t+\eta X^\top y\tag{1}
$$

For half-sum squared loss and zero initial weights, diagonalize $A$. Subtract the fixed-point equation $Aw_*=X^\top y$ in the update to obtain $w_{t+1}-w_*=(I-\eta A)(w_t-w_*)$. Along an eigenvector with eigenvalue $\lambda>0$, iterating gives gap $-(1-\eta\lambda)^t w_*^{(\lambda)}$. Null directions remain at zero because $Xv=0$ implies $v^\top X^\top y=0$.

$$
w_t^{(\lambda)}=[1-(1-\eta\lambda)^t]w_*^{(\lambda)}\tag{2}
$$

For $0<\eta\lambda<1$ large-eigenvalue directions are learned faster. Stopping early suppresses slow directions. They may contain noise or useful signal, so use validation evidence.

**Key assumptions.** The closed form assumes a zero start and fixed quadratic objective. The filtering interpretation is simplest when the spectral factors lie between zero and one.

## 3. A worked example

Find entry $(1,1)$ of **Remaining gaps** by pairing the first row of **Error transition** with the first column of **Initial gaps**. Predict the output shape first.

![Error transition times Initial gaps gives Remaining gaps.](../diagrams/matrix/60_early_stopping.svg)

$$
\begin{bmatrix}1/10&0\\0&9/10\end{bmatrix}\quad\times\quad\begin{bmatrix}1\\1\end{bmatrix}=\begin{bmatrix}1/10\\9/10\end{bmatrix}\tag{3}
$$

The first entry is $(1/10)(1) + (0)(1)=1/10$. After one step only .1 of the fast error remains against .9 of the slow error. After ten updates their magnitudes differ enormously.

## 4. Why should the final test set be evaluated only after stopping?

Selecting the lowest observed test loss also selects favorable noise among many epochs. It makes the reported score optimistic. Reserve validation rows for selection and evaluate the restored checkpoint once on untouched rows.

### Which directions get learned first?

Start at zero and use two positive eigenvalues 1 and 10 of $X^\top X$. After five steps with $\eta=0.1$, compare the fraction of the least-squares coefficient learned in each direction.

$$
1-(1-0.1)^5\approx0.410,\qquad 1-(1-1)^5=1.\tag{4}
$$

Stopping now strongly suppresses the low-curvature component. This helps only when those suppressed directions are relatively noisy.

## 5. Design choices and computational cost

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Patience | epochs allowed without improvement | premature stop | wasted updates |

**Strength.** Needs no explicit weight penalty.

**Limitation.** Repeated validation can overfit small validation sets.

**Time and space.** Checking $n_v$ rows costs $O(n_v C)$ per evaluation for pass cost $C$. Saving a checkpoint takes one parameter copy.

## 6. Experiment

Fit an overparameterized linear model on noisy observations. Select by validation loss and evaluate only the chosen weights on the separate test set.

<details>
<summary>Interpret the result</summary>

Report the selected update and the final training loss separately. A finite optimum depends on this dataset and seed.

</details>

## 7. Problem set

1. Why should the final test set be evaluated only after stopping?
2. Find entry $(1,1)$ of **Remaining gaps** by pairing the first row of **Error transition** with the first column of **Initial gaps**. Predict the output shape first.
3. Fit an overparameterized linear model on noisy observations. Select by validation loss and evaluate only the chosen weights on the separate test set.

[Work through the calculations](../notebooks/60_early_stopping.ipynb) · [L1 and L2 Regularization](../notes/59_regularization.md) · [Learning Rate Scheduling](../notes/67_learning_rate_schedules.md)

Further reading · [Stanford CS229 lecture notes](https://cs229.stanford.edu/notes2022fall/main_notes.pdf)
