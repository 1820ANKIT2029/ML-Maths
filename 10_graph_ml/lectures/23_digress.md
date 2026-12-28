# 10.4f · DiGress · Discrete Graph Diffusion

[Module](../README.md) · [Notation](../REVISION.md#notation) · [Note](../notes/23_digress.md) · [Lecture](../lectures/23_digress.md) · [Notebook](../notebooks/23_digress.ipynb)

**Syllabus coverage.** DiGress

## 1. What if a noisy graph must still have categorical labels at every step?

DiGress changes categories through a Markov chain. A missing edge is itself a category. The denoiser uses the entire noisy graph to predict clean node and edge classes, then computes a distribution for one step backward.

![DiGress · Discrete Graph Diffusion · Each state remains unchanged with probability 0.8 and flips with probability 0.2. The left and right columns represent adjacent times.](../diagrams/23_digress.svg)

## 2. Mathematical formulation and derivation

| Symbol | Meaning and shape |
|---|---|
| $Q_t$ | row-stochastic category transition at step t |
| $\bar Q_t$ | product of transitions through t |
| $x_0$ | one-hot row of original category |
| $G_t$ | noisy graph |
| $i,k,j$ | initial intermediate and observed classes |
| $\hat p_i$ | predicted clean probability |

$$
\bar Q_t=Q_1\cdots Q_t,\qquad q(x_t\mid x_0)=\operatorname{Cat}(x_0\bar Q_t)\tag{1}
$$

Each matrix row gives a distribution over next categories. Sum over intermediate states by multiplying matrices. Separate transitions can be used for nodes and edges. For undirected graphs corrupt each unordered pair once. Train a graph transformer with cross-entropy on the original categories, including absence.

$$
q_{k\mid j,i}=\frac{\bar Q_{t-1}[i,k]Q_t[k,j]}{\bar Q_t[i,j]},\qquad p_\theta(k\mid G_t)=\sum_i\hat p_i(G_t)q_{k\mid j,i}\tag{2}
$$

The numerator is the joint probability of visiting k then j from i. Normalize by the total probability of j, considering only initial states with positive support for that observation. Take $\bar Q_0=I$. For fixed $j$, mask impossible initial classes and renormalize the predicted clean weights on the supported set. If no class has positive weight there, the mixture is undefined. The supported conditional rows each sum to one by matrix multiplication, so their weighted mixture is normalized. This computes a one-coordinate reverse distribution. Sampling coordinates independently from such mixtures can lose dependencies in the full reverse posterior.

## 3. A worked example

Multiply **First noise step** by **Second noise step**. Predict the shape of **Two-step channel** and compute its top-left entry.

![First noise step times Second noise step gives Two-step channel](../diagrams/matrix/23_digress.svg)

$$
\begin{bmatrix}4/5&1/5\\1/5&4/5\end{bmatrix}\quad\times\quad\begin{bmatrix}4/5&1/5\\1/5&4/5\end{bmatrix}=\begin{bmatrix}17/25&8/25\\8/25&17/25\end{bmatrix}\tag{3}
$$

The first entry is $(4/5)(4/5) + (1/5)(1/5)=17/25$. The two-step probability of ending in the original state is 0.68. It includes staying twice with probability 0.64 and flipping twice with probability 0.04.

### How likely was a hidden flip if the start and end are identical?

Take initial and final state zero in the two-step channel. The hidden state can be zero or one. Normalize the two paths by their total probability.

$$
P(x_1=1\mid x_0=x_2=0)=\frac{0.2^2}{0.8^2+0.2^2}=\frac1{17}\tag{4}
$$

A return to the start does not imply that no corruption occurred. With different endpoints the two possible single-flip paths have equal probability.

## 4. Does increasing the number of steps always make the graph sparser?

No. The limiting category proportions depend on the transition kernel. For a constant binary flip probability $0<f<1$, the mass $p$ on the first state updates to $f+(1-2f)p$. The gap from one half contracts by the factor $|1-2f|$. At $f=0$ nothing changes and at $f=1$ the states alternate.

### How can a noise kernel preserve a chosen category marginal m?

For a row distribution m use $Q=(1-\beta)I+\beta\mathbf1m$. Multiplying m by Q gives m for any mixing probability between zero and one.

## 5. Design choices and computational cost

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Noise rate | information lost per step | terminal state retains signal | reverse inference difficult |

**Strength.** All intermediate categories remain meaningful.

**Assumptions and limitations.** Sparse graphs have many absent pairs. Dense edge predictions are expensive and easy to bias toward absence.

**Time and space.** For n vertices and K edge classes dense edge logits use $O(n^2K)$ memory. T steps require T denoiser evaluations.

## 6. Experiment

Compute all two-step posteriors and reconstruct the first-step distribution by averaging over final observations.

<details>
<summary>Worked solution</summary>

Each posterior row must sum to one. The hidden flip probability for equal zero endpoints is one seventeenth.

</details>

## 7. Problem set

1. Does increasing the number of steps always make the graph sparser?
2. How can a noise kernel preserve a chosen category marginal m?
3. Compute all two-step posteriors and reconstruct the first-step distribution by averaging over final observations.

[Open the problem set](../notebooks/23_digress.ipynb) · [GDSS · Joint Graph Score Diffusion](../notes/22_gdss.md) · [GraphRNN](../notes/18_graphrnn.md)

Further reading · [DiGress](https://arxiv.org/abs/2209.14734) · [GDSS](https://arxiv.org/abs/2202.02514)
