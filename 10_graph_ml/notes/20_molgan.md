# 10.4c · MolGAN

[Module](../README.md) · [Notation](../REVISION.md#notation) · [Note](../notes/20_molgan.md) · [Lecture](../lectures/20_molgan.md) · [Notebook](../notebooks/20_molgan.ipynb)

### 1. The Big Picture (What & Why)

**How can a generator learn a whole small graph without choosing the order of its edges?**

MolGAN maps a random vector to a fixed collection of node and edge categories in one pass. A graph critic learns to distinguish generated samples from training graphs. A reward network can encourage a chosen property. The lab uses abstract colored graphs to study the representation.

### 2. How It Works (Intuition & Algorithm)

~~~text
Decode noise into node and edge logits
      |
      v
Sample a symmetric categorical graph
      |
      v
Train a critic and update the generator with a reward
~~~

### 3. Visual / Diagram

![MolGAN · Each pair gets one category, including absence. The upper and lower triangles agree. D represents an unused padded position.](../diagrams/20_molgan.svg)

Each pair gets one category, including absence. The upper and lower triangles agree. D represents an unused padded position.

### 4. The Math (Normal Form & Core Equations)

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

Logits l score edge types. Tie both directions, sample once per unordered pair and exclude self-edges. The critic can combine relation-specific messages using matrices $W_r$ over present types $\mathcal B$, then pool nodes invariantly. The self term uses $W_0$. Mask padding before aggregation.

$$
L_G=-E_z[\lambda D_\phi(G_\theta(z))+(1-\lambda)R_\psi(G_\theta(z))]\tag{2}
$$

A Wasserstein critic favors real graphs over generated ones with a gradient penalty to control its slope. Fit the reward network to measured rewards. During generator steps hold both networks fixed and differentiate through a continuous relaxation or straight-through approximation. Hard sampling alone breaks that derivative.

#### Worked example

Multiply **Type I adjacency** by **Node categories**. Predict the shape of **Type I messages** and compute its top-left entry.

![Type I adjacency times Node categories gives Type I messages](../diagrams/matrix/20_molgan.svg)

$$
\begin{bmatrix}0&1&0\\1&0&0\\0&0&0\end{bmatrix}\quad\times\quad\begin{bmatrix}1&0\\0&1\\1&0\end{bmatrix}=\begin{bmatrix}0&1\\1&0\\0&0\end{bmatrix}\tag{3}
$$

The first entry is $(0)(1) + (1)(0) + (0)(1)=0$. The first two nodes exchange features. The isolated third row receives zero along type I. A different edge category has its own adjacency slice and weights.

### 5. Key Hyperparameters & Trade-offs

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Adversarial weight | reward versus distribution matching | reward exploitation | property signal weak |

**Strength.** One pass generates all candidate edges.

**Assumptions and limitations.** Fixed capacity limits graph size. Optimizing one reward can collapse diversity. Evaluate uniqueness and validity separately.

**Time and space.** Pair logits require $O(N^2R)$ outputs. Dense relation mixing costs $O(RN^2d)$ for projected width d.

### 6. Practical Checks & Companion Notebook

**Experiment.** Sample categories on abstract graphs. Compare independent direction draws with one draw per unordered pair.

**Sanity check.** The reflected adjacency must be symmetric and have no self-links. The comparison graph can disagree across its diagonal.

[Open the problem set](../notebooks/20_molgan.ipynb)

### 7. Interview / Exam One-Liners & Connections

**Do symmetric logits guarantee a symmetric sampled graph?**

<details>
<summary>Worked solution</summary>

Only if the draws are coupled. Independent categorical draws can disagree even with identical probabilities.

</details>

**Related topics.** [Junction Tree Variational Autoencoder](../notes/21_jt_vae.md) · [DiGress · Discrete Graph Diffusion](../notes/23_digress.md)

Further reading · [MolGAN](https://arxiv.org/abs/1805.11973)
