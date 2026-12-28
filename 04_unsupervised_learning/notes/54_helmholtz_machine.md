# 04.7.e · Helmholtz Machines

[Module index](../README.md) · [Prerequisites and symbols](../REVISION.md#notation) · [Companion notebook](../notebooks/54_helmholtz_machine.ipynb)

## 1. What examples teach a recognition network while it sleeps?

During sleep the model generates a hidden state and an observation together. Because the hidden state is known, the recognition network can learn to infer it. Which inputs receive the most attention?

A Helmholtz machine learns separate pathways for generating data and inferring hidden causes.

```text
WAKE    real x  -> infer h     -> train generator
SLEEP   prior h -> simulate x  -> train recognition
```

## 2. Mathematical formulation

Rows of $X\in\mathbb R^{n\times d}$ are observations $x_i^\top$ with $d$ features. $X^\top$ denotes the transpose of $X$ and $\mathbf1$ is a column of ones.

| Symbol | Meaning and dimensions |
|---|---|
| $X,H$ | Binary visible and latent batches $n\times d,n\times r$ |
| $W,V$ | Recognition $d\times r$ and generative $r\times d$ weights |
| $q_\phi,p_\theta$ | Recognition and generative distributions |
| $\tilde X,\tilde H$ | Pairs sampled from the model |

$$
q(H=1\mid X)=\sigma(XW+\mathbf1 b^\top),\quad p(X=1\mid H)=\sigma(HV+\mathbf1 a^\top)\qquad\tag{1}
$$

The decoder maps hidden samples to probabilities $\hat X$. The recognition model maps visible samples to probabilities $\hat H$. The two matrices need not be transposes. The wake and sleep directions are fitted with different targets.

$$
J_w=-E_{X,q_\phi}\log p_\theta(X,H),\quad J_s=-E_{p_\theta}\log q_\phi(H\mid X)\qquad\tag{2}
$$

Here $a,b$ are bias vectors and $\sigma$ maps each conditional logit to a Bernoulli probability. For target $y$ and logit $t$ the negative log probability $\log(1+e^t)-yt$ has derivative $\sigma(t)-y$. In wake, draw $H$ from recognition on real rows $X$ and hold it fixed. With $\hat X=\sigma(HV+\mathbf1a^\top)$ the chain rule gives $\Delta V=\eta H^\top(X-\hat X)/n$ at rate $\eta$. For independent Bernoulli prior logits $c$, the same derivative gives $\Delta c=\eta(H^\top\mathbf1/n-\sigma(c))$.

In sleep, draw $\tilde H$ from the prior and $\tilde X$ from the decoder. Now $\hat H=\sigma(\tilde XW+\mathbf1 b^\top)$, so $\Delta W=\eta\tilde X^\top(\tilde H-\hat H)/n$. Each bias update is the corresponding mean target-minus-prediction residual times $\eta$.

## 3. Decomposing the sleep loss

For each generated input $x$, add and subtract the log posterior of the generative model inside the conditional cross entropy. Denote the recognition model by $q$ and the generative model by $p$. For each pair, $-\log q(h\mid x)=-\log p(h\mid x)+\log[p(h\mid x)/q(h\mid x)]$. Averaging first over $p(h\mid x)$ and then over $p(x)$ gives

$$
J_s=E_{p(x)}\left[H(p(h\mid x))+\operatorname{KL}(p(h\mid x)\Vert q(h\mid x))\right].\qquad\tag{3}
$$

The entropy $H$ is fixed during a recognition update. The KL divergence therefore drives learning, weighted by the probability that the model generates each input. A real pattern that is rarely dreamed receives little training even if recognition is poor there.

## 4. A worked example

![Latent H^T multiplied by Visible residual gives Wake direction.](../diagrams/54_helmholtz_machine.svg)

Find entry $(2,1)$ of **Wake direction**. Predict the shape before multiplying. Rows and columns in the diagram start at 1.

$$
\begin{bmatrix}1&1\\0&1\end{bmatrix}\quad\times\quad\begin{bmatrix}1/2&-1/2\\-1/2&1/2\end{bmatrix}=\begin{bmatrix}0&0\\-1/2&1/2\end{bmatrix}\qquad\tag{4}
$$

The first hidden unit is active twice and sees canceling errors. The second is active only on row two. For rate 0.2 and batch size two its weight change is $(-0.05,0.05)$.

## 5. Algorithm and assumptions

1. Wake by inferring hidden states from observations.
2. Train the decoder on these inferred pairs.
3. Sleep by generating pairs and training recognition.

**When to use it.** Small latent binary models illustrating wake-sleep learning. Generated pairs eventually cover realistic observations.

**A point to watch.** Sleep trains the recognition network using generated causes.

## 6. Experimental design

**Preprocessing Required:** Use bounded inputs. Bernoulli likelihoods here describe binary pixels.

**Evaluation design:** Keep an independent sample for evaluation. Fit parameters on training rows only and compare the diagnostic at two training budgets. Reconstruction error is a proxy for representation quality, not a normalized likelihood.

**Sanity Check:** Compare reconstruction on real examples and recognition error on generated pairs.

**Question for the experiment.** How does a longer wake–sleep run change reconstruction? What evidence would indicate that the dreams omit a common pattern?

<details>
<summary>Parameter choices, trade-offs and computational cost</summary>

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Latent size | Representable patterns | Underfit | Harder inference |
| Learning rate | Update scale | Slow learning | Oscillations |

**Strengths (Pros):**

- Fast recognition
- Works with discrete samples

**Weaknesses (Cons):**

- Biased inference training
- Poor dreams reinforce errors

**Time & Space Complexity:** One shallow wake-sleep pass costs $O(ndr)$ with $O(dr)$ parameters plus batch storage. One inference or generation costs $O(dr)$.

</details>

## 7. Problems

1. Which parameters receive the sleep-phase updates?
2. Decompose sleep cross entropy into a constant and a weighted KL divergence. Explain the role of the weighting distribution.
3. Compute the loss for two possible observations and increase the probability of the observation with worse recognition.

<details>
<summary>Solution to problem 1</summary>

The recognition network learns to predict the sampled hidden causes from simulated visible examples.

</details>

[Work through problems 2 and 3 in Colab](../notebooks/54_helmholtz_machine.ipynb) · [Deep Belief Networks (DBN)](53_dbn.md) · [EM Algorithm](55_em.md)

See [Hinton and colleagues on the wake-sleep algorithm](https://pubmed.ncbi.nlm.nih.gov/7761831/).
