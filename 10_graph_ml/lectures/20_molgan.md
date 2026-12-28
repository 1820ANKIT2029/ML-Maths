# 10.4c · MolGAN

[Module](../README.md) · [Notation](../REVISION.md#notation) · [Note](../notes/20_molgan.md) · [Lecture](../lectures/20_molgan.md) · [Notebook](../notebooks/20_molgan.ipynb)

**Syllabus coverage.** MolGAN

## 1. How can a generator learn a whole small graph without choosing the order of its edges?

MolGAN maps a random vector to a fixed collection of node and edge categories in one pass. A graph critic learns to distinguish generated samples from training graphs. A reward network can encourage a chosen property. The lab uses abstract colored graphs to study the representation.

![MolGAN · Each pair gets one category, including absence. The upper and lower triangles agree. D represents an unused padded position.](../diagrams/20_molgan.svg)

## 2. Mathematical formulation and derivation

| Symbol | Meaning and shape |
|---|---|
| $z$ | latent noise vector |
| $X$ | N by T node-type probabilities |
| $A$ | N by N by R edge categories including absence |
| $G_\theta$ | generator |
| $D_\phi$ | critic returning a real number |
| $R_\psi$ | learned reward predictor |
| $\lambda$ | adversarial weight from zero to one |

$$
(X,A)=G_\theta(z),\quad A_{ij:}=\operatorname{softmax}(l_{ij:}),\quad l_{ij:}=l_{ji:},\quad H'=\sigma\left(XW_0+\sum_{r\in\mathcal B} A_{::r}XW_r\right)\tag{1}
$$

The softmax applies to distinct active nodes. Tie both directions, sample once per unordered pair and set diagonal and padded pairs to the absence category with probability one. The critic can combine relation-specific messages using matrices $W_r$ over present types $\mathcal B$, then pool nodes invariantly. The self term uses $W_0$. Mask padding before aggregation.

$$
L_G=-E_z[\lambda D_\phi(G_\theta(z))+(1-\lambda)R_\psi(G_\theta(z))]\tag{2}
$$

A Wasserstein critic favors real graphs over generated ones with a gradient penalty to control its slope. Fit the reward network to measured rewards. For a differentiable relaxed graph $g=G_\theta(z)$, fix both networks during generator steps. The chain rule gives a per-draw gradient $-J_\theta G_\theta(z)^\top[\lambda\nabla_gD_\phi(g)+(1-\lambda)\nabla_gR_\psi(g)]$ with graph entries flattened. A hard category choice is locally constant for fixed noise away from ties. A straight-through estimator uses a surrogate derivative for that choice and can be biased.

## 3. A worked example

Multiply **Type I adjacency** by **Node categories**. Predict the shape of **Type I messages** and compute its top-left entry.

![Type I adjacency times Node categories gives Type I messages](../diagrams/matrix/20_molgan.svg)

$$
\begin{bmatrix}0&1&0\\1&0&0\\0&0&0\end{bmatrix}\quad\times\quad\begin{bmatrix}1&0\\0&1\\1&0\end{bmatrix}=\begin{bmatrix}0&1\\1&0\\0&0\end{bmatrix}\tag{3}
$$

The first entry is $(0)(1) + (1)(0) + (0)(1)=0$. The first two nodes exchange features. The isolated third row receives zero along type I. A different edge category has its own adjacency slice and weights.

### How often do independent directions disagree?

Take two independent draws for the two directions of one unordered pair, each with categorical probabilities p. Their agreement events for different categories are disjoint. The probability of matching on category r is the square of its probability.

$$
P(\mathrm{mismatch})=1-\sum_r p_r^2\tag{4}
$$

For probabilities 0.6, 0.3 and 0.1 the mismatch probability is 0.54. Sampling the upper triangle and reflecting it removes that failure.

## 4. Do symmetric logits guarantee a symmetric sampled graph?

Only if the draws are coupled. Independent categorical draws can disagree even with identical probabilities.

### Why might a large reward hide poor coverage?

Repeating one high-scoring graph gives a high mean reward with just one unique sample. Track multiple metrics.

## 5. Design choices and computational cost

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Adversarial weight | reward versus distribution matching | reward exploitation | property signal weak |

**Strength.** One pass generates all candidate edges.

**Assumptions and limitations.** Fixed capacity limits graph size. Optimizing one reward can collapse diversity. Evaluate uniqueness and validity separately.

**Time and space.** Pair logits require $O(N^2R)$ outputs. Dense relation mixing costs $O(RN^2d)$ for projected width d.

## 6. Experiment

Sample categories on abstract graphs. Compare independent direction draws with one draw per unordered pair.

<details>
<summary>Worked solution</summary>

The reflected adjacency must be symmetric and have no self-links. The comparison graph can disagree across its diagonal.

</details>

## 7. Problem set

1. Do symmetric logits guarantee a symmetric sampled graph?
2. Why might a large reward hide poor coverage?
3. Sample categories on abstract graphs. Compare independent direction draws with one draw per unordered pair.

[Open the problem set](../notebooks/20_molgan.ipynb) · [Junction Tree Variational Autoencoder](../notes/21_jt_vae.md) · [DiGress · Discrete Graph Diffusion](../notes/23_digress.md)

Further reading · [MolGAN](https://arxiv.org/abs/1805.11973)
