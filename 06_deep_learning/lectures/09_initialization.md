# 06.1i · Weight Initialization

[Module](../README.md) · [Notation](../REVISION.md#notation) · [Study note](../notes/09_initialization.md) · [Full lecture](../lectures/09_initialization.md) · [Problem set](../notebooks/09_initialization.ipynb)

**Syllabus coverage.** Weight Initialization (Xavier, He)

## 1. Why can a deep network fail before its first update?

Every layer passes a signal to the next. Repeated small changes in scale compound over depth.

Initialization chooses random weight scales so that useful signals survive early forward and backward passes.

![random weights → weighted sum → activation → next second moment](../diagrams/09_initialization.svg)

## 2. Mathematical formulation

Count the inputs and outputs of a layer. Match the initial weight variance to that count and to the fraction of signal that passes the activation.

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

## 3. A worked example

Find entry $(1,1)$ of **Scores** by pairing the first row of **Input rows** with the first column of **Weights**. Predict the output shape first.

![Input rows times Weights gives Scores.](../diagrams/matrix/09_initialization.svg)

$$
\begin{bmatrix}1&-1\\1&1\end{bmatrix}\quad\times\quad\begin{bmatrix}1&1\\1&-1\end{bmatrix}=\begin{bmatrix}0&2\\2&0\end{bmatrix}\tag{3}
$$

The first entry is $(1)(1) + (-1)(1)=0$. The scores have mean square 2. This tiny deterministic matrix illustrates amplification. The half-moment rule is an expectation under symmetry.

## 4. Why cannot zero initialization learn distinct hidden detectors?

Hidden units with identical incoming and outgoing parameters receive identical gradients under deterministic updates. This permutation symmetry persists after every step. Independent initialization breaks it.

### Why distinguish the mean from the second moment?

Let $z$ be standard normal and $a=\max(0,z)$. Symmetry halves the second moment. Integrating the positive half of $z$ times the Gaussian density gives the mean.

$$
E[a]=1/\sqrt{2\pi},\qquad E[a^2]=1/2,\quad \operatorname{Var}(a)=1/2-1/(2\pi).\tag{4}
$$

He initialization uses the second moment because the next independent zero-mean weights make cross terms vanish.

## 5. Design choices and computational cost

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Weight deviation | initial signal size | vanishing features | explosive scores |

**Strength.** A suitable scale helps train deeper stacks.

**Limitation.** Preserving second moments alone does not guarantee good conditioning.

**Time and space.** Sampling dense weights costs $O(dh)$ time and storage once. It adds no inference cost.

## 6. Experiment

Propagate identical inputs and shared random directions through twenty ReLU layers under Xavier and He scaling.

<details>
<summary>Interpret the result</summary>

Compare second moments rather than centered variances. Finite-width fluctuations will remain even under He scaling.

</details>

## 7. Problem set

1. Why cannot zero initialization learn distinct hidden detectors?
2. Find entry $(1,1)$ of **Scores** by pairing the first row of **Input rows** with the first column of **Weights**. Predict the output shape first.
3. Propagate identical inputs and shared random directions through twenty ReLU layers under Xavier and He scaling.

[Work through the calculations](../notebooks/09_initialization.ipynb) · [Activation Functions](../notes/02_activations.md) · [Residual Connections](../notes/10_residual_connections.md)

Further reading · [Research paper · arXiv 1502.01852](https://arxiv.org/abs/1502.01852)
