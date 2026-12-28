# 09.5e · MSCRED · Multiscale Sensor Signatures

[Module](../README.md) · [Notation](../REVISION.md#notation) · [Study note](../notes/39_mscred.md) · [Lecture](../lectures/39_mscred.md) · [Notebook](../notebooks/39_mscred.ipynb)

**Syllabus coverage.** MSCRED

## 1. What if two sensors individually look normal but stop moving together?

Two pumps usually speed up together. If one reverses its pattern, each marginal range may still look healthy. The multi-scale convolutional recurrent encoder–decoder (MSCRED) reconstructs a sequence of matrices describing relationships between channels at several time scales.

![MSCRED · Multiscale Sensor Signatures · Observed coupling and Expected coupling](../diagrams/39_mscred.svg)

The off-diagonal relationship reverses while both diagonal energies can remain stable.

## 2. Mathematical formulation and derivation

| Symbol | Meaning and shape |
|---|---|
| $X_t^{(w)}$ | d sensors by w recent readings |
| $S_t^{(w)}$ | d by d signature at time t |
| $H_j$ | hidden feature map at step j |
| $a_j$ | attention weight |
| $L$ | history length |
| $R_t^{(w)}$ | signature residual |

$$
S_t^{(w)}=\frac1wX_t^{(w)}X_t^{(w)\top},\quad S_{t,ik}^{(w)}=\frac1w\sum_{j=1}^w X_{t,ij}^{(w)}X_{t,kj}^{(w)}\tag{1}
$$

Stack signatures as image channels for different widths w. Each diagonal is a mean square. An off-diagonal is a mean product, which equals a correlation only after appropriate centering and scaling. A convolutional encoder extracts patterns. At multiple depths a convolutional LSTM processes L successive feature maps.

$$
a_j=\frac{\exp(b_j)}{\sum_k\exp(b_k)},\quad U=\sum_{j=1}^L a_j H_j,\quad R_t^{(w)}=S_t^{(w)}-\hat S_t^{(w)},\quad \mathcal L=\sum_{t,w}\|R_t^{(w)}\|_F^2\tag{2}
$$

Similarity scores $b_j$ compare each hidden map with the latest map, for instance by a scaled inner product. The decoder combines attended maps U across depths. Minimize total squared entry errors by backpropagation on healthy sequences. Calibrate a residual threshold and rank sensors by row error energy.

## 3. A worked example

Multiply **Sensor rows** by **Scaled transpose**. Predict the dimensions of **Signature** and compute its top-left entry.

![Sensor rows times Scaled transpose gives Signature](../diagrams/matrix/39_mscred.svg)

$$
\begin{bmatrix}1&-1\\1&-1\end{bmatrix}\quad\times\quad\begin{bmatrix}1/2&1/2\\-1/2&-1/2\end{bmatrix}=\begin{bmatrix}1&1\\1&1\end{bmatrix}\tag{3}
$$

The first entry is $(1)(1/2) + (-1)(-1/2)=1$. Both channels share the same fluctuations. Negating the second row of the data changes both off-diagonals to minus one and leaves the diagonal unchanged.

### Can a signature be updated one reading at a time?

Write a window Gram matrix as the sum of channel outer products. Let $x_t$ be the column containing all sensor readings at t. Advancing the window deletes one column and adds one.

$$
S_{t+1}^{(w)}=S_t^{(w)}+\frac{x_{t+1}x_{t+1}^\top-x_{t-w+1}x_{t-w+1}^\top}{w}\tag{4}
$$

Each outer product has one row and one column per sensor. Replacing (1,1) by (1,-1) in a width-four window lowers each off-diagonal by one half and preserves both diagonals.

## 4. Can the signature tell which of two sensors leads?

Simultaneously permuting columns preserves the Gram matrix. Within-window timing is lost unless lagged channels or successive signatures supply it.

### If both off-diagonals change from one to minus one, what is the squared Frobenius error?

Each contributes four. The full symmetric matrix contributes eight even though only one unique sensor pair changed.

## 5. Design choices and computational cost

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Window width | interaction time scale | unstable estimates | short events averaged away |

**Strength.** Pairwise residuals identify affected sensor groups.

**Assumptions and limitations.** A symmetric discrepancy cannot establish which sensor failed first. Keep sensor ordering consistent.

**Time and space.** One signature costs $O(d^2w)$ time and $O(d^2)$ storage. Updating the outer-product sum costs $O(d^2)$ plus a history buffer.

## 6. Experiment

Hold the expected signature fixed and reverse one channel. Compare signature errors for two trailing widths to isolate the multiscale input stage.

<details>
<summary>Worked solution</summary>

Both windows first change when the first reversed sample arrives. With $r$ reversed samples in a width-$w$ window, each off-diagonal is $1-2r/w$ and the squared error is $8(r/w)^2$. Short windows grow faster and recover sooner.

</details>

## 7. Problem set

1. Can the signature tell which of two sensors leads?
2. If both off-diagonals change from one to minus one, what is the squared Frobenius error?
3. Hold the expected signature fixed and reverse one channel. Compare signature errors for two trailing widths to isolate the multiscale input stage.

[Open the problem set](../notebooks/39_mscred.ipynb) · [LSTM Autoencoders and Reconstruction Error](../notes/37_reconstruction.md) · [Spectral Residual Anomaly Detection](../notes/40_spectral_residual.md)

Further reading · [MSCRED](https://arxiv.org/abs/1811.08055)
