# 10.4d · Junction Tree Variational Autoencoder

[Module](../README.md) · [Notation](../REVISION.md#notation) · [Note](../notes/21_jt_vae.md) · [Lecture](../lectures/21_jt_vae.md) · [Notebook](../notebooks/21_jt_vae.ipynb)

**Syllabus coverage.** JT-VAE

## 1. Why generate a tree before assembling a graph with cycles?

A complicated graph can be described as overlapping reusable pieces. JT-VAE learns a tree describing how motifs touch, followed by an assembly model deciding which attachment is allowed. The tree can be acyclic even when a motif contains a cycle.

![Junction Tree Variational Autoencoder · The left motif and central connector share C. The connector and right motif share D. Joining the pieces must preserve these shared identities.](../diagrams/21_jt_vae.svg)

## 2. Mathematical formulation and derivation

| Symbol | Meaning and shape |
|---|---|
| $B$ | cluster-by-vertex incidence |
| $T$ | junction tree |
| $G$ | original graph |
| $z_T,z_G$ | tree and graph latent vectors |
| $\mu,\sigma$ | posterior mean and positive scale |
| $I$ | identity matrix |

$$
O=BB^\top,\qquad q(z\mid G)=\mathcal N(\mu,\operatorname{diag}(\sigma^2)),\quad z=\mu+\sigma\odot\epsilon,\quad\epsilon\sim\mathcal N(0,I)\tag{1}
$$

Off-diagonal entries of O count shared vertices. A valid junction tree keeps all clusters containing any given vertex connected. Overlap counts alone need not define a tree. Use separate encoders for topology and assembly. Reparameterization lets gradients reach both Gaussian parameters.

$$
\mathcal L=E_q[-\log p(T\mid z_T)-\log p(G\mid T,z_G)]+\frac12\sum_j(\mu_j^2+\sigma_j^2-1-\log\sigma_j^2)\tag{2}
$$

For an observed decomposition $(T,G)$ and $z=(z_T,z_G)$, factor the joint as $p(z)p(T\mid z_T)p(G\mid T,z_G)$. Write $p(T,G)=E_q[p(z,T,G)/q(z\mid G)]$. Convexity of $-\log$ bounds $-\log p(T,G)$ above by the expected negative decoder log likelihoods plus $E_q[\log q-\log p(z)]$. This objective assumes normalized decoders.

For each independent Gaussian coordinate and a standard normal prior, the log density ratio is $\tfrac12[z_j^2-(z_j-\mu_j)^2/\sigma_j^2-\log\sigma_j^2]$. Its two quadratic expectations are $\mu_j^2+\sigma_j^2$ and $1$, giving the displayed KL term. Train by sampling latents and backpropagating reconstruction and KL terms. The first decoder predicts tree topology and labels. The assembly decoder scores valid local attachment candidates and chooses consistent combinations.

## 3. A worked example

Multiply **Cluster membership** by **Membership transpose**. Predict the shape of **Overlaps** and compute its top-left entry.

![Cluster membership times Membership transpose gives Overlaps](../diagrams/matrix/21_jt_vae.svg)

$$
\begin{bmatrix}1&1&1&0\\0&0&1&1\end{bmatrix}\quad\times\quad\begin{bmatrix}1&0\\1&0\\1&1\\0&1\end{bmatrix}=\begin{bmatrix}3&1\\1&2\end{bmatrix}\tag{3}
$$

The first entry is $(1)(1) + (1)(1) + (1)(1) + (0)(0)=3$. The first two illustrated clusters contain three and two vertices, respectively. Off-diagonal ones count their single shared vertex C. No identity information about C remains in the product alone.

### How does the Gaussian penalty discourage memorization?

Take one latent coordinate with unit variance. Substitute that variance into the divergence from the unit Gaussian.

$$
\mathrm{KL}(\mathcal N(\mu,1)\|\mathcal N(0,1))=\mu^2/2\tag{4}
$$

A mean of two costs two loss units. With unit KL weight it must improve the expected reconstruction loss by more than two to beat a zero-mean alternative.

## 4. Does an acyclic cluster graph imply an acyclic output?

No. A single cluster can encode a complete ring. Tree edges describe relationships among clusters.

### What if a vertex appears at both ends of a tree path but nowhere in the middle?

The running intersection property fails. Its cluster occurrences are disconnected.

## 5. Design choices and computational cost

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Latent width | capacity for structure | poor reconstruction | large unused subspace |

**Strength.** Reusable motifs constrain the search.

**Assumptions and limitations.** Vocabulary coverage limits generalization. Locally allowed attachments may conflict later.

**Time and space.** For c clusters and n nodes dense overlap takes $O(c^2n)$ work and $O(c^2)$ output memory. Assembly search can branch exponentially.

## 6. Experiment

Build a toy cluster overlap matrix and check the running intersection condition on a three-cluster chain before and after adding a misplaced vertex.

<details>
<summary>Worked solution</summary>

The invalid membership adds an overlap between endpoints for a vertex absent in the center.

</details>

## 7. Problem set

1. Does an acyclic cluster graph imply an acyclic output?
2. What if a vertex appears at both ends of a tree path but nowhere in the middle?
3. Build a toy cluster overlap matrix and check the running intersection condition on a three-cluster chain before and after adding a misplaced vertex.

[Open the problem set](../notebooks/21_jt_vae.ipynb) · [MolGAN](../notes/20_molgan.md) · [DiGress · Discrete Graph Diffusion](../notes/23_digress.md)

Further reading · [JTVAE](https://arxiv.org/abs/1802.04364)
