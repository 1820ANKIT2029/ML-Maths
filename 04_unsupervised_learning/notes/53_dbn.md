# 04.7.d · Deep Belief Networks (DBN)

[Module index](../README.md) · [Prerequisites and symbols](../REVISION.md#notation) · [Companion notebook](../notebooks/53_dbn.ipynb)

## 1. Why train a second model on hidden codes?

A first network learns to reconstruct binary observations. Its inferred hidden patterns may occur at frequencies quite different from those the model generates. A second network can learn a better prior for these patterns.

A deep belief network combines a top undirected latent model with directed layers generating the observations.

```text
top layer        g
                 ^
                 |   undirected RBM
                 v
hidden layer     h
                 |   directed generation
                 v
visible pixels   x
```

## 2. Mathematical formulation

Rows of $X\in\mathbb R^{n\times d}$ are observations $x_i^\top$ with $d$ features. $X^\top$ denotes the transpose of $X$ and $\mathbf1$ is a column of ones.

| Symbol | Meaning and dimensions |
|---|---|
| $v$ | Visible binary vector |
| $h,g$ | First and second hidden layers with sizes $r,s$ |
| $W_1,W_2$ | Weights $d\times r$ and $r\times s$ |
| $a,b$ | Visible and first recognition biases |

$$
p(v,h,g)=p_{\rm top}(h,g)p_{\rm down}(v\mid h)\qquad\tag{1}
$$

With $h$ fixed, the downward conditional produces each visible coordinate independently in this binary model. The undirected top pair sets the distribution over $h$. That prior is obtained by summing the top joint mass over $g$.

$$
\mathcal L=E_{q(h\mid v)}[\log p_{\rm down}(v\mid h)+\log p_{\rm top}(h)-\log q(h\mid v)]\qquad\tag{2}
$$

Marginalize the top RBM over $g$ to obtain $p_{\rm top}(h)$. For positive recognition probabilities, write $\log p(v)=\log E_{q(h\mid v)}[p_{\rm down}(v\mid h)p_{\rm top}(h)/q(h\mid v)]$. Jensen's inequality moves the logarithm inside the expectation to give the bound. Bayes' rule gives the gap $\operatorname{KL}(q(h\mid v)\Vert p(h\mid v))$. With $q$ and the decoder fixed, the top prior term is a likelihood on inferred hidden samples. Use $Q=\sigma(XW_1+\mathbf1 b^\top)$ to sample binary training rows for the next RBM. Decode a sampled matrix $H$ with sigmoid logits $HW_1^\top+\mathbf1 a^\top$.

## 3. Which distribution should the upper layer fit?

Freeze the decoder and recognition distribution $q(h\mid v)$. For $n$ training observations define $\bar q(h)=n^{-1}\sum_i q(h\mid v_i)$. Changing the hidden prior from $p_0$ to $p_1$ changes the average variational bound by

$$
\Delta=\sum_h\bar q(h)\log\frac{p_1(h)}{p_0(h)}=\operatorname{KL}(\bar q\Vert p_0)-\operatorname{KL}(\bar q\Vert p_1).\qquad\tag{3}
$$

The equality follows by adding and subtracting the log of the aggregate distribution. A prior closer in this KL direction improves the bound. If $q$ was the exact old posterior, the old bound was tight. Then the new mean log likelihood is at least the new bound, which exceeds the old mean log likelihood whenever $\Delta>0$. With an approximate old posterior the old gap may absorb the improvement. Finite training of the upper RBM need not yield $\Delta>0$.

## 4. A worked example

![Hidden states multiplied by Decoder gives Visible logits.](../diagrams/53_dbn.svg)

Find entry $(2,1)$ of **Visible logits**. Predict the shape before multiplying. Rows and columns in the diagram start at 1.

$$
\begin{bmatrix}1&0\\1&1\end{bmatrix}\quad\times\quad\begin{bmatrix}2&0&-1\\0&2&1\end{bmatrix}=\begin{bmatrix}2&0&-1\\2&2&0\end{bmatrix}\qquad\tag{4}
$$

With zero bias the second hidden pattern gives logits $(2,2,0)$. The third output has probability 0.5 despite both hidden units being on because their votes cancel.

## 5. Algorithm and assumptions

1. Train an RBM on visible data.
2. Use its hidden states to train a second RBM.
3. Sample the top pair and decode downward.

**When to use it.** Historical generative modeling and greedy layerwise pretraining. The first model gives a useful latent distribution and the upper chain can mix.

**A point to watch.** The lower generative edges are directed. Stacking undirected layers gives a different model.

## 6. Experimental design

**Preprocessing Required:** Use bounded inputs. Bernoulli likelihoods here describe binary pixels.

**Evaluation design:** Keep an independent sample for evaluation. Fit parameters on training rows only and compare the diagnostic at two training budgets. Reconstruction error is a proxy for representation quality, not a normalized likelihood.

**Sanity Check:** Compare data and sample activation frequencies, beyond reconstruction alone.

**Question for the experiment.** Which dependencies are captured by generated patterns after longer training? Compare joint patterns as well as feature means.

<details>
<summary>Parameter choices, trade-offs and computational cost</summary>

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Top width | Prior capacity | Few modes | Noisy latent features |
| Top chain steps | Mixing | Start bias | Higher cost |

**Strengths (Pros):**

- Layerwise learning
- Top-down sampling

**Weaknesses (Cons):**

- Approximate recognition
- Slow latent mixing

**Time & Space Complexity:** One CD-1 pass at each layer costs $O(n(dr+rs))$ with $O(dr+rs)$ parameters. A sample needs $O(krs+dr)$ operations after $k$ top Gibbs steps.

</details>

## 7. Problems

1. Why is the second RBM trained on hidden samples rather than the original pixels?
2. Derive the bound change under a new hidden prior with the decoder and recognition model fixed.
3. Use three binary posterior distributions. Compare a uniform prior with their aggregate by direct averaging and by KL divergence.

<details>
<summary>Solution to problem 1</summary>

Its visible variables represent the first hidden layer. It is learning a prior over these codes.

</details>

[Work through problems 2 and 3 in Colab](../notebooks/53_dbn.ipynb) · [Restricted Boltzmann Machines (RBM)](52_rbm.md) · [Helmholtz Machines](54_helmholtz_machine.md)

See [Hinton, Osindero and Teh on deep belief networks](https://pubmed.ncbi.nlm.nih.gov/16764513/).
