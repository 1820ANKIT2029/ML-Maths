# 12.13d · Early Stopping and Trial Pruning

[Module](../README.md) · [Notation](../REVISION.md#notation) · [Note](../notes/45_early_stopping.md) · [Lecture](../lectures/45_early_stopping.md) · [Notebook](../notebooks/45_early_stopping.ipynb)

**Syllabus coverage.** Early Stopping & Pruning (5)

## 1. When should training stop if validation performance is noisy?

Early stopping chooses a checkpoint within a run. Pruning reallocates resources across runs. In both cases an early score is only partial evidence about final performance.

![Early Stopping and Trial Pruning · With patience two and zero tolerance the run stops after epoch six. The seventh point shows what continued training might have done.](../diagrams/45_early_stopping.svg)

## 2. Mathematical formulation and derivation

| Symbol | Meaning and shape |
|---|---|
| $L$ | trial by epoch matrix of validation losses |
| $t$ | current validation check |
| $b_t$ | best accepted loss through t for one trial |
| $u_t$ | checks since an accepted improvement |
| $\epsilon,P$ | minimum improvement and positive integer patience |

$$
I_t=\mathbf1[L_{jt}<b_{t-1}-\epsilon],\qquad u_t=(1-I_t)(u_{t-1}+1)\tag{1}
$$

For trial j start with infinite best loss and zero failures. When the indicator is one, save the parameters and replace the best value. Otherwise retain the previous checkpoint.

$$
b_t=\begin{cases}L_{jt}&I_t=1\\b_{t-1}&I_t=0\end{cases},\qquad \tau=\min\{t:u_t\ge P\}\tag{2}
$$

If patience never expires, stop at the maximum budget. Restore the accepted checkpoint. Validation is used repeatedly, so evaluate once more on independent test data.

## 3. A worked example

Multiply **Loss histories** by **Pick second check**. Predict the shape of **Interim scores** and compute its top-left entry.

![Loss histories times Pick second check gives Interim scores](../diagrams/matrix/45_early_stopping.svg)

$$
\begin{bmatrix}9/10&3/5&7/10\\4/5&7/10&1/2\end{bmatrix}\quad\times\quad\begin{bmatrix}0\\1\\0\end{bmatrix}=\begin{bmatrix}3/5\\7/10\end{bmatrix}\tag{3}
$$

The first entry is $(9/10)(0) + (3/5)(1) + (7/10)(0)=3/5$. Trial one leads at the second check but trial two wins at the third. Aggressive pruning can discard slow learners.

### How much work does successive halving allocate?

Starting with m trials and budget r, divide the number of survivors by a factor h while multiplying each per-trial budget by h.

$$
(m/h^s)(r h^s)=mr\tag{4}
$$

At stage s the nominal budget stays fixed ignoring rounding. Reusing checkpoints reduces incremental work.

## 4. Is the last checkpoint always best?

No. Waiting for evidence of a plateau usually carries training past the best observed checkpoint.

### Why leave a warm-up period?

A schedule with delayed learning can appear unpromising before its learning rate or representation stabilizes.

## 5. Design choices and computational cost

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Patience | checks tolerated without improvement | quits during noise | spends extra compute |

**Strength.** Saves training work and limits overfitting.

**Assumptions and limitations.** The usefulness of early scores depends on learning dynamics.

**Time and space.** Per run use constant bookkeeping per check plus one checkpoint of model size. Inference costs the same as the restored model.

| Method or check | How to use it |
|---|---|
| **Patience** | Stop after repeated non-improvement. |
| **Minimum delta** | Require a meaningful decrease before resetting patience. |
| **Median pruning** | Compare intermediate results to peer histories at matching progress. |
| **Successive halving** | Promote a fixed fraction at checkpoints. |
| **Hyperband** | Use several brackets to balance breadth and depth. |

## 6. Experiment

Track gradient descent on a small noisy regression. Restore the best accepted coefficient vector and compare the validation curve with training loss.

<details>
<summary>Worked solution</summary>

The restored validation loss should match the saved value. Inspect the test loss only after stopping.

</details>

## 7. Problem set

1. Is the last checkpoint always best?
2. Why leave a warm-up period?
3. Track gradient descent on a small noisy regression. Restore the best accepted coefficient vector and compare the validation curve with training loss.

[Open the problem set](../notebooks/45_early_stopping.ipynb) · [Hyperparameter Search Strategies](../notes/42_search_strategies.md) · [Diagnosing Underfitting and Overfitting](../notes/47_fit_diagnostics.md) · [Regularization and Implicit Bias](../notes/49_regularization.md)

Further reading · [Hyperband](https://jmlr.org/papers/v18/16-558.html) · [Optuna](https://optuna.readthedocs.io/en/stable/tutorial/10_key_features/003_efficient_optimization_algorithms.html) · [Curves](https://scikit-learn.org/stable/modules/learning_curve.html)
