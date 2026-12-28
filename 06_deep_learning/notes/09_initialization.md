# 06.1i · Weight Initialization

[Module](../README.md) · [Notation](../REVISION.md#notation) · [Study note](../notes/09_initialization.md) · [Full lecture](../lectures/09_initialization.md) · [Problem set](../notebooks/09_initialization.ipynb)

### 1. The Big Picture (What & Why)

**Why can a deep network fail before its first update?**

Every layer passes a signal to the next. Repeated small changes in scale compound over depth.

Initialization chooses random weight scales so that useful signals survive early forward and backward passes.

### 2. How It Works (Intuition & Algorithm)

Count the inputs and outputs of a layer. Match the initial weight variance to that count and to the fraction of signal that passes the activation.

~~~text
random weights
   |
   +--> weighted sum
   |
   +--> activation
   |
   +--> next second moment
~~~

### 3. Visual / Diagram

![random weights → weighted sum → activation → next second moment](../diagrams/09_initialization.svg)

### 4. The Math (Normal Form & Core Equations)

| Symbol | Meaning and shape |
|---|---|
| $x$ | d inputs |
| $W$ | d by h weights |
| $s^2$ | weight variance |
| $m$ | input second moment |
| $z$ | preactivation vector of width h |
| $h$ | output width |

$$
z=W^\top x,\qquad E[z_j^2]=d s^2m\tag{1}
$$

Assume independent zero-mean weights independent of the input. Expanding the squared sum removes cross terms. Symmetric preactivations pass half their second moment through ReLU.

$$
s_{\rm He}^2=2/d,\qquad s_{\rm Xavier}^2=2/(d+h)\tag{2}
$$

He scaling cancels the ReLU factor. For a linear layer, preserving $E[z_j^2]=m$ suggests $s^2=1/d$. In the reverse pass approximate the incoming gradient $g$ as independent of $W$, with second moment $r$ per component. Then $E[(Wg)_i^2]=\sum_{j=1}^h E[W_{ij}^2]E[g_j^2]=hs^2r$, suggesting $s^2=1/h$. Xavier uses the reciprocal of the average fan. These are approximate moment arguments.

**Key assumptions.** The second-moment calculation uses identically scaled inputs and independent, centered weights. Symmetry of the preactivation is essential to the ReLU factor of one half.

#### Worked example

Find entry $(1,1)$ of **Scores** by pairing the first row of **Input rows** with the first column of **Weights**. Predict the output shape first.

![Input rows times Weights gives Scores.](../diagrams/matrix/09_initialization.svg)

$$
\begin{bmatrix}1&-1\\1&1\end{bmatrix}\quad\times\quad\begin{bmatrix}1&1\\1&-1\end{bmatrix}=\begin{bmatrix}0&2\\2&0\end{bmatrix}\tag{3}
$$

The first entry is $(1)(1) + (-1)(1)=0$. The scores have mean square 2. This tiny deterministic matrix illustrates amplification. The half-moment rule is an expectation under symmetry.

### 5. Key Hyperparameters & Trade-offs

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Weight deviation | initial signal size | vanishing features | explosive scores |

**Strength.** A suitable scale helps train deeper stacks.

**Limitation.** Preserving second moments alone does not guarantee good conditioning.

**Time and space.** Sampling dense weights costs $O(dh)$ time and storage once. It adds no inference cost.

### 6. Practical Checks & Companion Notebook

**Experiment.** Propagate identical inputs and shared random directions through twenty ReLU layers under Xavier and He scaling.

**Sanity check.** Compare second moments rather than centered variances. Finite-width fluctuations will remain even under He scaling.

[Open the problem set](../notebooks/09_initialization.ipynb)

### 7. Interview / Exam One-Liners & Connections

**Self-test.** Why cannot zero initialization learn distinct hidden detectors?

<details>
<summary>Worked argument</summary>

Hidden units with identical incoming and outgoing parameters receive identical gradients under deterministic updates. This permutation symmetry persists after every step. Independent initialization breaks it.

</details>

**Related topics.** [Activation Functions](../notes/02_activations.md) · [Residual Connections](../notes/10_residual_connections.md)
