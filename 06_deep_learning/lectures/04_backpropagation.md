# 06.1d · Forward Propagation and Backpropagation

[Module](../README.md) · [Notation](../REVISION.md#notation) · [Study note](../notes/04_backpropagation.md) · [Full lecture](../lectures/04_backpropagation.md) · [Problem set](../notebooks/04_backpropagation.ipynb)

**Syllabus coverage.** Forward propagation, Backpropagation

## 1. Why does backpropagation use transposed weight matrices?

One hidden unit contributes to several scores. To measure its responsibility for an error, add contributions from every path leaving it.

Forward propagation computes predictions. Backpropagation reuses intermediate derivatives in reverse order to obtain all parameter gradients.

![forward values → loss derivative → transpose weights → accumulate gradients](../diagrams/04_backpropagation.svg)

## 2. Mathematical formulation

Cache the preactivations. Starting at the output, distribute each error back through its weights, apply local slopes, then combine the per-example contributions.

| Symbol | Meaning and shape |
|---|---|
| $X$ | n by d input rows |
| $W,U$ | d by h and h by k weights |
| $A,H$ | hidden scores and activations |
| $Z,Y$ | output logits and target distributions |
| $D$ | logit derivatives |
| $f,f'$ | hidden activation and local slope |
| $L$ | mean cross entropy |
| $dZ$ | infinitesimal change in the logit matrix |

$$
A=XW,\quad H=f(A),\quad Z=HU,\quad D=(\operatorname{softmax}(Z)-Y)/n\tag{1}
$$

For mean categorical cross entropy the derivative of each log normalizer is its probability row. Perturb the output by $dZ=dH\,U+H\,dU$. Pairing with the gradient gives $dL=\operatorname{tr}(D^\top dZ)$.

$$
\nabla_U L=H^\top D,\quad \nabla_W L=X^\top[(DU^\top)\odot f'(A)]\tag{2}
$$

Cyclically permuting the trace moves $U$ beside $D^\top$ in the first term. Thus $DU^\top$ accumulates every outgoing path into the hidden gradient. Multiply by local slopes, then sum over examples using $X^\top$. Bias gradients are row sums.

**Key assumptions.** The chain rule here assumes a differentiable activation at the point being checked. Freeze all sources of randomness for a numerical check.

## 3. A worked example

Find entry $(1,1)$ of **Weight gradient** by pairing the first row of **Hidden transpose** with the first column of **Logit gradients**. Predict the output shape first.

![Hidden transpose times Logit gradients gives Weight gradient.](../diagrams/matrix/04_backpropagation.svg)

$$
\begin{bmatrix}1&2\\0&1\end{bmatrix}\quad\times\quad\begin{bmatrix}-1/5&1/5\\1/10&-1/10\end{bmatrix}=\begin{bmatrix}0&0\\1/10&-1/10\end{bmatrix}\tag{3}
$$

The first entry is $(1)(-1/5) + (2)(1/10)=0$. The first weight receives −.2 and twice .1, which cancel. The second feature occurs only on row two and contributes .1 to the first class.

## 4. How do we verify a matrix gradient without checking every entry?

For a perturbation $R$, compare $\operatorname{tr}((\nabla_W L)^\top R)$ with $[L(W+hR)-L(W-hR)]/(2h)$. Taylor expansion cancels terms of even order in the numerator. At a smooth point the error is $O(h^2)$ until roundoff dominates.

### Why does a shared bias receive a sum?

For output bias $c$ the perturbation is $dZ=\mathbf1\,dc^\top$. Use the same trace pairing as for weights.

$$
dL=\operatorname{tr}(D^\top\mathbf1\,dc^\top)=dc^\top D^\top\mathbf1,\qquad \nabla_c L=D^\top\mathbf1.\tag{4}
$$

The worked example gives $(-0.1,0.1)^\top$. Their sum is zero because adding a common offset to both logits leaves the distribution unchanged.

## 5. Design choices and computational cost

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Difference step | numerical check scale | cancellation | truncation error |

**Strength.** One reverse sweep finds every gradient.

**Limitation.** Forward activations occupy memory until reused.

**Time and space.** A dense reverse pass takes $O(nh(d+k))$ work and stores $O(nh+nk)$ intermediates.

## 6. Experiment

Derive the first-layer gradient for a tanh classifier. Verify a random directional derivative over a range of steps.

<details>
<summary>Interpret the result</summary>

Reuse the same inputs, labels and weights at each perturbation. A falling then rising error is expected.

</details>

## 7. Problem set

1. How do we verify a matrix gradient without checking every entry?
2. Find entry $(1,1)$ of **Weight gradient** by pairing the first row of **Hidden transpose** with the first column of **Logit gradients**. Predict the output shape first.
3. Derive the first-layer gradient for a tanh classifier. Verify a random directional derivative over a range of steps.

[Work through the calculations](../notebooks/04_backpropagation.ipynb) · [Artificial Neural Networks](../notes/01_neural_networks.md) · [Backpropagation Through Time](../notes/25_bptt.md)

Further reading · [Stanford CS229 lecture notes](https://cs229.stanford.edu/notes2022fall/main_notes.pdf)
