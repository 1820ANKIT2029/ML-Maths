# 06.1f · Batch Normalization

[Module](../README.md) · [Notation](../REVISION.md#notation) · [Study note](../notes/06_batch_norm.md) · [Full lecture](../lectures/06_batch_norm.md) · [Problem set](../notebooks/06_batch_norm.ipynb)

**Syllabus coverage.** Batch Normalization

## 1. Can the same input produce different outputs in two batches?

A height measured relative to a group's average changes when the comparison group changes.

Batch normalization standardizes each feature across training examples, then learns a scale and shift. Evaluation usually uses stored statistics.

![batch columns → center features → divide by deviation → scale and shift](../diagrams/06_batch_norm.svg)

## 2. Mathematical formulation

Read down each feature column. Subtract its minibatch mean, divide by its stabilized standard deviation and apply a learned affine transform.

| Symbol | Meaning and shape |
|---|---|
| $X$ | B by d input |
| $C$ | B by B centering operator |
| $v$ | feature variances |
| $\gamma,\beta$ | learned scale and shift |
| $\epsilon$ | positive stabilizer |
| $U,Y$ | centered inputs and final normalized outputs, both B by d |

$$
C=I-\mathbf1\mathbf1^\top/B,\qquad U=CX\tag{1}
$$

Multiplying by $C$ subtracts each column mean. Compute $v=(U\odot U)^\top\mathbf1/B$ and broadcast the vectors across rows.

$$
Y=U\operatorname{diag}\left(\frac{\gamma}{\sqrt{v+\epsilon}}\right)+\mathbf1\beta^\top\tag{2}
$$

The unscaled variance becomes $v/(v+\epsilon)$, close to one only when variance dominates the stabilizer. Convolutional batch normalization also averages across spatial locations per channel.

**Key assumptions.** Training statistics should represent the population encountered at inference. Very small or systematically grouped batches can give unstable estimates.

## 3. A worked example

Find entry $(1,1)$ of **Deviations** by pairing the first row of **Centering** with the first column of **Inputs**. Predict the output shape first.

![Centering times Inputs gives Deviations.](../diagrams/matrix/06_batch_norm.svg)

$$
\begin{bmatrix}1/2&-1/2\\-1/2&1/2\end{bmatrix}\quad\times\quad\begin{bmatrix}1&6\\3&2\end{bmatrix}=\begin{bmatrix}-1&2\\1&-2\end{bmatrix}\tag{3}
$$

The first entry is $(1/2)(1) + (-1/2)(3)=-1$. The variance vector is $(1,4)$. Ignoring the tiny stabilizer gives normalized rows $(-1,1)$ and $(1,-1)$.

## 4. Which input changes disappear after centering?

Since $C\mathbf1=0$, a shared shift of any feature vanishes. A positive scale also cancels when the stabilizer is zero and the variance is positive. Frozen evaluation statistics do not adapt to either change.

### How does one example affect another during training?

For one feature write $u=Cx$, $s^2=u^\top u/B+\epsilon$ and $\hat x=u/s$. Differentiate $s$ using $u^\top C=u^\top$.

$$
ds=\frac{u^\top dx}{Bs},\qquad d\hat x=\frac1s\left(C-\frac{\hat x\hat x^\top}{B}\right)dx.\tag{4}
$$

Off-diagonal entries transmit influence between examples. When inference uses fixed running statistics the transform becomes an independent affine function for each example.

## 5. Design choices and computational cost

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Batch size | precision of moment estimates | noisy statistics | memory pressure |

**Strength.** Provides a trainable feature scale.

**Limitation.** Small or nonrepresentative batches can distort training.

**Time and space.** Training and evaluation take $O(Bd)$ work using reductions. Running state takes $O(d)$.

## 6. Experiment

Hold the first example fixed and change its batch companion. Compare training normalization with frozen moments.

<details>
<summary>Interpret the result</summary>

The training output depends on the companion. The inference output stays constant if the statistics are genuinely frozen.

</details>

## 7. Problem set

1. Which input changes disappear after centering?
2. Find entry $(1,1)$ of **Deviations** by pairing the first row of **Centering** with the first column of **Inputs**. Predict the output shape first.
3. Hold the first example fixed and change its batch companion. Compare training normalization with frozen moments.

[Work through the calculations](../notebooks/06_batch_norm.ipynb) · [Layer Normalization](../notes/07_layer_norm.md) · [Dropout](../notes/08_dropout.md)

Further reading · [Research paper · arXiv 1502.03167](https://arxiv.org/abs/1502.03167)
