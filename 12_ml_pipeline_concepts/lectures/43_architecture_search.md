# 12.13b · Neural Architecture Search

[Module](../README.md) · [Notation](../REVISION.md#notation) · [Note](../notes/43_architecture_search.md) · [Lecture](../lectures/43_architecture_search.md) · [Notebook](../notebooks/43_architecture_search.ipynb)

**Syllabus coverage.** NAS (7)

## 1. How can we optimize a choice between discrete operations using derivatives?

Architecture search chooses the network structure. A differentiable relaxation temporarily mixes candidate operations. The mixture can be trained with gradients, but selecting a single operation changes the model.

![Neural Architecture Search · Both branches need compatible output shapes. Continuous weights let both paths influence the output during search.](../diagrams/43_architecture_search.svg)

## 2. Mathematical formulation and derivation

| Symbol | Meaning and shape |
|---|---|
| $O$ | n by m matrix of fixed scalar outputs from m candidate operations |
| $\alpha$ | length m vector of architecture logits |
| $p$ | softmax mixing weights |
| $y$ | n-vector of validation targets |
| $I$ | identity matrix of order m |

$$
p_j=\frac{\exp(\alpha_j)}{\sum_l\exp(\alpha_l)},\qquad \hat y=Op,\quad L=\frac1{2n}\|Op-y\|_2^2\tag{1}
$$

For fixed outputs the derivative with respect to p is the transpose of O applied to the residual divided by n. Differentiating each normalized exponential produces the symmetric softmax Jacobian.

$$
\frac{\partial p_j}{\partial\alpha_l}=p_j(I_{jl}-p_l),\qquad \nabla_\alpha L=(\operatorname{diag}(p)-pp^\top)O^\top(Op-y)/n\tag{2}
$$

Subtract a learning rate times this gradient. This partial derivative freezes the branch weights. A full bilevel derivative also accounts for how training weights change with architecture.

## 3. A worked example

Multiply **Operation outputs** by **Mix weights**. Predict the shape of **Mixed predictions** and compute its top-left entry.

![Operation outputs times Mix weights gives Mixed predictions](../diagrams/matrix/43_architecture_search.svg)

$$
\begin{bmatrix}1&3\\2&0\\0&4\end{bmatrix}\quad\times\quad\begin{bmatrix}1/4\\3/4\end{bmatrix}=\begin{bmatrix}5/2\\1/2\\3\end{bmatrix}\tag{3}
$$

The first entry is $(1)(1/4) + (3)(3/4)=5/2$. The first prediction is 2.5. Choosing only the second operation changes it to 3. Discretization can destroy a useful averaging effect.

### What is the full bilevel problem?

Let W be ordinary network parameters and let the inner solution depend on the architecture logits.

$$
\min_\alpha L_{\rm val}(W^*(\alpha),\alpha),\quad W^*(\alpha)\in\arg\min_W L_{\rm train}(W,\alpha)\tag{4}
$$

Practical methods approximate the expensive inner fit. Treating W as fixed drops an indirect term.

## 4. Why reserve validation data for architecture updates?

Weight fitting and structure choice are different levels of optimization. A final test must remain separate from both.

### What happens if every logit increases by the same amount?

The same positive factor multiplies numerator and denominator. Probabilities stay fixed and the logit gradients sum to zero.

### Recover the indirect gradient

For $Z=\sum_j e^{\alpha_j}$, the quotient rule gives $\partial_l p_j=(I_{jl} e^{\alpha_j} Z-e^{\alpha_j}e^{\alpha_l})/Z^2=p_j(I_{jl}-p_l)$. That covers the direct effect.

Assume a smooth interior branch of inner optima, twice differentiable training loss and nonsingular weight Hessian $H$. Put $B=\partial_\alpha(\nabla_W L_{\rm train})$. Differentiating the stationarity condition gives $H\,dW^*/d\alpha+B=0$. Thus
$$
\nabla_\alpha^{\rm total} L_{\rm val}
=\partial_\alpha L_{\rm val}-B^\top H^{-\top}\nabla_W L_{\rm val}.
$$
This identity concerns that local solution branch. A singular Hessian or a switch between optima can invalidate the differentiation.

## 5. Design choices and computational cost

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Softmax temperature | divide logits before softmax | near-discrete choices with tiny gradients | almost uniform weights |

**Strength.** Relaxation admits gradient-based exploration.

**Assumptions and limitations.** Shared weights may rank operations differently from separate training.

**Time and space.** Once outputs are available, the product and gradient cost $O(nm)$ time with a factored Jacobian and $O(nm)$ output storage. A discrete path evaluates only its chosen operation.

| Method or check | How to use it |
|---|---|
| **Random architectures** | Establish a baseline under equal budgets. |
| **Reinforcement learning** | Reward a controller for sampled networks. |
| **Evolutionary search** | Mutate and select graph structures. |
| **Differentiable search** | Optimize a continuous mixture of operations. |
| **One-shot weight sharing** | Train a supernetwork and score subnetworks. |
| **Progressive search** | Expand promising small structures. |
| **Multi-fidelity NAS** | Screen architectures on cheaper proxy runs. |

## 6. Experiment

Optimize a two-operation relaxation with frozen outputs. Check the analytic derivative against central differences.

<details>
<summary>Worked solution</summary>

The gradient should sum to zero. Compare relaxed and hard validation loss before drawing conclusions.

</details>

## 7. Problem set

1. Why reserve validation data for architecture updates?
2. What happens if every logit increases by the same amount?
3. Optimize a two-operation relaxation with frozen outputs. Check the analytic derivative against central differences.

[Open the problem set](../notebooks/43_architecture_search.ipynb) · [Hyperparameter Search Strategies](../notes/42_search_strategies.md) · [Early Stopping and Trial Pruning](../notes/45_early_stopping.md)

Further reading · [NAS](https://arxiv.org/abs/1808.05377) · [Search](https://scikit-learn.org/stable/modules/grid_search.html)
