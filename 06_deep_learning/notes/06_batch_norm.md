# 06.1f · Batch Normalization

[Module](../README.md) · [Notation](../REVISION.md#notation) · [Study note](../notes/06_batch_norm.md) · [Full lecture](../lectures/06_batch_norm.md) · [Problem set](../notebooks/06_batch_norm.ipynb)

### 1. The Big Picture (What & Why)

**Can the same input produce different outputs in two batches?**

A height measured relative to a group's average changes when the comparison group changes.

Batch normalization standardizes each feature across training examples, then learns a scale and shift. Evaluation usually uses stored statistics.

### 2. How It Works (Intuition & Algorithm)

Read down each feature column. Subtract its minibatch mean, divide by its stabilized standard deviation and apply a learned affine transform.

~~~text
batch columns
   |
   +--> center features
   |
   +--> divide by deviation
   |
   +--> scale and shift
~~~

### 3. Visual / Diagram

![batch columns → center features → divide by deviation → scale and shift](../diagrams/06_batch_norm.svg)

### 4. The Math (Normal Form & Core Equations)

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

#### Worked example

Find entry $(1,1)$ of **Deviations** by pairing the first row of **Centering** with the first column of **Inputs**. Predict the output shape first.

![Centering times Inputs gives Deviations.](../diagrams/matrix/06_batch_norm.svg)

$$
\begin{bmatrix}1/2&-1/2\\-1/2&1/2\end{bmatrix}\quad\times\quad\begin{bmatrix}1&6\\3&2\end{bmatrix}=\begin{bmatrix}-1&2\\1&-2\end{bmatrix}\tag{3}
$$

The first entry is $(1/2)(1) + (-1/2)(3)=-1$. The variance vector is $(1,4)$. Ignoring the tiny stabilizer gives normalized rows $(-1,1)$ and $(1,-1)$.

### 5. Key Hyperparameters & Trade-offs

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Batch size | precision of moment estimates | noisy statistics | memory pressure |

**Strength.** Provides a trainable feature scale.

**Limitation.** Small or nonrepresentative batches can distort training.

**Time and space.** Training and evaluation take $O(Bd)$ work using reductions. Running state takes $O(d)$.

### 6. Practical Checks & Companion Notebook

**Experiment.** Hold the first example fixed and change its batch companion. Compare training normalization with frozen moments.

**Sanity check.** The training output depends on the companion. The inference output stays constant if the statistics are genuinely frozen.

[Open the problem set](../notebooks/06_batch_norm.ipynb)

### 7. Interview / Exam One-Liners & Connections

**Self-test.** Which input changes disappear after centering?

<details>
<summary>Worked argument</summary>

Since $C\mathbf1=0$, a shared shift of any feature vanishes. A positive scale also cancels when the stabilizer is zero and the variance is positive. Frozen evaluation statistics do not adapt to either change.

</details>

**Related topics.** [Layer Normalization](../notes/07_layer_norm.md) · [Dropout](../notes/08_dropout.md)
