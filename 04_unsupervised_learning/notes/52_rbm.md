# 04.7.c · Restricted Boltzmann Machines (RBM)

[Module index](../README.md) · [Prerequisites and symbols](../REVISION.md#notation) · [Companion notebook](../notebooks/52_rbm.ipynb)

## 1. Can we score a visible pattern without enumerating all hidden states?

A binary image has many possible hidden explanations. We want their combined contribution. In a restricted model, summing each hidden bit separately makes this possible.

An RBM models binary visible and hidden units with connections only across the two layers.

```text
hidden    h1          h2
           |\        /|
           |  \    /  |    no within-layer edges
           |  /    \  |
visible   v1          v2
```

## 2. Mathematical formulation

Rows of $X\in\mathbb R^{n\times d}$ are observations $x_i^\top$ with $d$ features. $X^\top$ denotes the transpose of $X$ and $\mathbf1$ is a column of ones.

| Symbol | Meaning and dimensions |
|---|---|
| $v,h$ | Binary visible and hidden vectors of lengths $d,r$ |
| $W$ | Couplings $d\times r$ |
| $a,b$ | Visible and hidden biases |
| $Z$ | Partition sum over every visible and hidden state |

$$
E(v,h)=-a^\top v-b^\top h-v^\top Wh\qquad\tag{1}
$$

The visible vector $v$ is observed while $h$ must be inferred. Given $v$, no hidden unit appears in another hidden unit's conditional logit. This is the restriction that permits parallel Gibbs draws within one layer.

$$
p(v,h)=e^{-E(v,h)}/Z,\qquad \max\sum_i\log\sum_h p(x_i,h)\qquad\tag{2}
$$

Changing hidden bit $j$ from zero to one increases negative energy by the signed amount $b_j+v^\top W_{:j}$. Thus the activation probability is its sigmoid $\sigma(t)=1/(1+e^{-t})$. For a batch $V$, hidden probabilities are $P=\sigma(VW+\mathbf1 b^\top)$. For a fixed $v$, $\log p(v)=\log\sum_h e^{-E(v,h)}-\log Z$. Each derivative of a log sum of exponentials is a weighted average of logit derivatives, with weights proportional to their exponentials. Since $\nabla_W(-E)=vh^\top$, the first sum gives $E_{h\mid v}[vh^\top]$ and the second gives $E_{\rm model}[vh^\top]$. For $n$ rows the mean log-likelihood gradient is therefore $V^\top P/n-E_{\rm model}[vh^\top]$. Ordinary contrastive divergence approximates the second term with short Gibbs chains starting at the data. The persistent variant in the lab carries chains across updates.

## 3. Summing out the hidden layer

Fix a visible vector $v$ and let $t=b+W^\top v$ be the hidden logits. Each hidden bit $h_j$ contributes either $1$ or $e^{t_j}$ to the product of exponentials. Distributing the sums gives

$$
\sum_h e^{-E(v,h)}=e^{a^\top v}\prod_j(1+e^{t_j}),\qquad F(v)=-a^\top v-\sum_j\log(1+e^{t_j}).\qquad\tag{3}
$$

Here $F$ is the visible free energy. In a log probability ratio $\log[p(v)/p(v')]$ the partition function cancels, leaving $F(v')-F(v)$. Absolute probabilities still require normalization over visible states.

## 4. A worked example

![Visible rows multiplied by Couplings gives Hidden logits.](../diagrams/52_rbm.svg)

Find entry $(1,1)$ of **Hidden logits**. Predict the shape before multiplying. Rows and columns in the diagram start at 1.

$$
\begin{bmatrix}1&0\\1&1\end{bmatrix}\quad\times\quad\begin{bmatrix}1&-1\\0&2\end{bmatrix}=\begin{bmatrix}1&-1\\1&1\end{bmatrix}\qquad\tag{4}
$$

At zero hidden bias the second observation produces logits $(1,1)$, so both hidden activation probabilities are $1/(1+e^{-1})$ or about 0.731. Conditional independence allows parallel draws.

## 5. Algorithm and assumptions

1. Sample hidden units given data.
2. Alternate visible and hidden conditional draws.
3. Increase data correlations and decrease model correlations.

**When to use it.** Small binary feature models and historical pretraining. Binary conditional distributions match the data and chains move between modes.

**A point to watch.** Reconstruction error is not the normalized log likelihood.

## 6. Experimental design

**Preprocessing Required:** Use bounded inputs. Bernoulli likelihoods here describe binary pixels.

**Evaluation design:** Keep an independent sample for evaluation. Fit parameters on training rows only and compare the diagnostic at two training budgets. Reconstruction error is a proxy for representation quality, not a normalized likelihood.

**Sanity Check:** Compare reconstructions and independent-chain samples.

**Question for the experiment.** Compare the held-out reconstruction error and the generated feature frequencies. Does improvement in one imply improvement in the other?

<details>
<summary>Parameter choices, trade-offs and computational cost</summary>

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Hidden units | Feature count | Limited dependencies | Redundant features |
| Gibbs steps | Negative phase quality | Biased gradient | Slow updates |

**Strengths (Pros):**

- Parallel conditional draws
- Shared features

**Weaknesses (Cons):**

- Expensive normalization
- Mixing difficulty

**Time & Space Complexity:** One epoch of $k$-step contrastive divergence costs $O(nkdr)$ with $O(dr)$ parameters plus batches. Conditional encoding costs $O(dr)$ per row.

</details>

## 7. Problems

1. Why can hidden units be sampled simultaneously given visible values?
2. Derive visible free energy and show how it gives a log probability ratio between two visible vectors.
3. Enumerate all four hidden states for two logits and compare the log sum with the softplus formula at zero visible bias.

<details>
<summary>Solution to problem 1</summary>

No hidden-hidden edges remain in the conditional energy. Its exponential factors into a separate term for each hidden unit.

</details>

[Work through problems 2 and 3 in Colab](../notebooks/52_rbm.ipynb) · [Variational Autoencoders (VAE)](51_vae.md) · [Deep Belief Networks (DBN)](53_dbn.md)
