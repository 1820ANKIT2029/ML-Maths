# 04.7.a · Autoencoders (AE)

[Module index](../README.md) · [Prerequisites and symbols](../REVISION.md#notation) · [Companion notebook](../notebooks/50_autoencoders.ipynb)

## 1. Can a reconstruction tell us what each latent coordinate means?

Two teams train linear encoders on the same observations. Their decoded outputs agree perfectly but the codes have different scales and directions. Is one of them wrong?

An autoencoder learns a compact code by reconstructing its input.

```text
input (d) -> encoder -> code (r) -> decoder -> output (d)
    |                                             |
    +------------ reconstruction loss ------------+
```

## 2. Mathematical formulation

Rows of $X\in\mathbb R^{n\times d}$ are observations $x_i^\top$ with $d$ features. $X^\top$ denotes the transpose of $X$ and $\mathbf1$ is a column of ones.

| Symbol | Meaning and dimensions |
|---|---|
| $W,V$ | Encoder $d\times r$ and decoder $r\times d$ weights |
| $Z$ | Codes $n\times r$ |
| $b,c$ | Bias vectors of lengths $r,d$ |
| $f,g$ | Entrywise activation functions |

$$
Z=f(XW+\mathbf1 b^\top),\qquad \hat X=g(ZV+\mathbf1 c^\top)\qquad\tag{1}
$$

The code width $r$ determines how many hidden coordinates carry the information in one row. The matrices $\mathbf1 b^\top$ and $\mathbf1 c^\top$ add the same biases to every row. A test row is encoded with the fitted parameters unchanged.

$$
L=\|X-\hat X\|_F^2/(2n)\qquad\tag{2}
$$

For an identity decoder the output derivative is $E=(\hat X-X)/n$. The chain rule gives $\nabla_V L=Z^\top E$ and $\nabla_W L=X^\top[(EV^\top)\odot f']$ where the derivative is evaluated at the hidden inputs. Writing $D=(EV^\top)\odot f'$, the shared biases accumulate row contributions, giving $\nabla_c L=E^\top\mathbf1$ and $\nabla_b L=D^\top\mathbf1$. Subtract the learning rate times each gradient. For binary outputs the lab instead uses per-bit Bernoulli loss $\log(1+e^t)-xt$ at logit $t$, summed over bits and averaged over rows. Its logit derivative $\sigma(t)-x$ gives the same residual formula for $E$ with $\hat X$ interpreted as probabilities.

## 3. A family of equivalent encoders

Use linear layers with zero biases, so $Z=XW$ and $\hat X=ZV$. Let $A$ be any invertible square matrix in the latent space. Define $W'=WA$ and $V'=A^{-1}V$. Then

$$
Z'=ZA,\qquad XW'V'=XWAA^{-1}V=XWV.\qquad\tag{3}
$$

The reconstruction objective cannot distinguish these solutions. With $A$ diagonal we can stretch one latent coordinate and compress its decoder by the same factor. Distances between codes may change substantially, which matters when clustering them.

## 4. A worked example

![Codes multiplied by Decoder gives Reconstructed.](../diagrams/50_autoencoders.svg)

Find entry $(2,1)$ of **Reconstructed**. Predict the shape before multiplying. Rows and columns in the diagram start at 1.

$$
\begin{bmatrix}1\\2\end{bmatrix}\quad\times\quad\begin{bmatrix}1&0&1\end{bmatrix}=\begin{bmatrix}1&0&1\\2&0&2\end{bmatrix}\qquad\tag{4}
$$

With zero output bias and an identity decoder, the codes recreate $(1,0,1)$ and $(2,0,2)$. If the second input was $(2,1,2)$ then only one entry is missed, so the displayed half-squared objective is $1/4$.

## 5. Algorithm and assumptions

1. Encode input rows into a bottleneck.
2. Decode the codes to input space.
3. Backpropagate reconstruction errors.

**When to use it.** Compression and feature learning on structured inputs. A bottleneck or regularizer prevents trivial copying.

**A point to watch.** Good reconstruction alone does not guarantee meaningful samples from arbitrary latent codes.

## 6. Experimental design

**Preprocessing Required:** Use bounded inputs. Bernoulli likelihoods here describe binary pixels.

**Evaluation design:** Keep an independent sample for evaluation. Fit parameters on training rows only and compare the diagnostic at two training budgets. Reconstruction error is a proxy for representation quality, not a normalized likelihood.

**Sanity Check:** Compare reconstruction on training and held-out patterns.

**Question for the experiment.** Does additional training improve held-out reconstruction? What would you still need to test before using the codes for grouping?

<details>
<summary>Parameter choices, trade-offs and computational cost</summary>

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Code width | Capacity | Discards signal | Identity shortcut |
| Epochs | Training budget | Unlearned decoder | Memorization |

**Strengths (Pros):**

- Learns nonlinear features
- Fast encoding

**Weaknesses (Cons):**

- No sampling prior
- Can copy noise

**Time & Space Complexity:** This shallow network costs $O(Tndr)$ for $T$ epochs and $O(dr+b_s(d+r))$ memory with batch size $b_s$. One reconstruction takes $O(dr)$.

</details>

## 7. Problems

1. Can a linear decoder undo every loss caused by a narrow linear encoder?
2. Explain why a linear bottleneck can preserve reconstruction while changing the geometry of the codes.
3. Construct an invertible shear on two latent coordinates. Verify identical outputs and compare distances.

<details>
<summary>Solution to problem 1</summary>

Only on data confined to a suitable low-dimensional subspace. A product through width $r$ has rank at most $r$.

</details>

[Work through problems 2 and 3 in Colab](../notebooks/50_autoencoders.ipynb) · [Variational Autoencoders (VAE)](51_vae.md) · [Restricted Boltzmann Machines (RBM)](52_rbm.md)
