# 09.5c · LSTM Autoencoders and Reconstruction Error

[Module](../README.md) · [Notation](../REVISION.md#notation) · [Study note](../notes/37_reconstruction.md) · [Lecture](../lectures/37_reconstruction.md) · [Notebook](../notebooks/37_reconstruction.ipynb)

**Syllabus coverage.** LSTM/AE reconstruction error

## 1. How can we spot a pattern a compressor has never learned to reproduce?

An encoder summarizes a window of normal operation in a small state. A decoder reconstructs the input from that state. An unfamiliar pattern may leave a large residual, even when its individual readings look ordinary.

![LSTM Autoencoders and Reconstruction Error · Residual energy and Healthy cutoff](../diagrams/37_reconstruction.svg)

The detector marks the whole window. Inspect per-channel errors before attributing a fault.

## 2. Mathematical formulation and derivation

| Symbol | Meaning and shape |
|---|---|
| $X$ | w time steps by d channels |
| $x_j$ | column of d inputs at position j |
| $h_j,c_j$ | hidden and memory vectors of width r |
| $f,i,o,g$ | forget input output and candidate vectors |
| $W,b$ | gate matrix of size 4r by (d+r) and bias |
| $D_\theta$ | decoder with parameters included in model parameters theta |

$$
\begin{bmatrix}f_j\\i_j\\o_j\\g_j\end{bmatrix}=\begin{bmatrix}\sigma\\\sigma\\\sigma\\\tanh\end{bmatrix}_{\rm blocks}\left(W[x_j;h_{j-1}]+b\right),\quad c_j=f_j\odot c_{j-1}+i_j\odot g_j,\quad h_j=o_j\odot\tanh c_j\tag{1}
$$

Concatenate the input with the previous hidden vector, split the resulting affine output into four blocks and apply sigmoid to the first three. The elementwise product $\odot$ lets the cell keep old values and write a candidate independently. Start at zero and give the decoder the final states.

$$
\hat X=D_\theta(h_w,c_w),\quad s(X)=\frac{\|X-\hat X\|_F^2}{wd},\quad \theta\leftarrow\theta-\eta\nabla_\theta\frac1n\sum_{a=1}^n s(X_a)\tag{2}
$$

The squared Frobenius norm sums squared errors over all entries. Differentiating entrywise gives $\nabla_{\hat X}s=2(\hat X-X)/(wd)$, the gradient passed into the decoder. Backpropagate through time with step size $\eta$ on n healthy windows. Fit channel scales on this training period. Choose the alarm quantile on later healthy windows and timestamp each score at the window end.

## 3. A worked example

Multiply **Projection** by **Channel columns**. Predict the dimensions of **Reconstruction** and compute its top-left entry.

![Projection times Channel columns gives Reconstruction](../diagrams/matrix/37_reconstruction.svg)

$$
\begin{bmatrix}1/2&1/2\\1/2&1/2\end{bmatrix}\quad\times\quad\begin{bmatrix}2&2\\2&6\end{bmatrix}=\begin{bmatrix}2&4\\2&4\end{bmatrix}\tag{3}
$$

The first entry is $(1/2)(2) + (1/2)(2)=2$. In a linear bottleneck each column is a channel pair. Averaging preserves (2,2) but maps (2,6) to (4,4). Its mean squared error is four. This illustrates the bottleneck using a fixed projection.

### Which departures survive a linear bottleneck?

Let $v=(1,1)^\top/\sqrt2$ and $P=vv^\top$. A channel pair x can be separated into the part along v and the orthogonal residual. Since $v^\top v=1$, $v^\top(I-P)=0$. Also $P=P^\top=P^2$, so $(I-P)^\top(I-P)=I-P$. The residual equals $(x_1-x_2)(1,-1)^\top/2$.

$$
\|(I-P)x\|^2=x^\top(I-P)x=(x_1-x_2)^2/2\tag{4}
$$

Divide by two channels to get mean squared error. A gap of four gives four. A nonlinear or recurrent encoder changes which patterns lie along its learned representation.

## 4. Why keep a held-out healthy period?

Training errors can be artificially small. A later block estimates the errors of the frozen model on unseen normal patterns.

### What residual is invisible to the averaging projection?

A common shift of both channels lies along the retained direction. Even a very large common change has zero error for equal inputs.

## 5. Design choices and computational cost

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Latent width | capacity | healthy patterns lost | faults copied too |

**Strength.** Channel residuals support diagnosis.

**Assumptions and limitations.** Some anomalies reconstruct well. Reconstruction error alone cannot measure event probability.

**Time and space.** Comparable recurrent encoder and decoder widths cost $O(wr(d+r))$ per window and $O(wr)$ stored recurrent activations for training.

## 6. Experiment

Learn a rank-one linear autoencoder by SVD on healthy pairs. Compare a shared shift with an opposite shift.

<details>
<summary>Worked solution</summary>

The opposite shift should have greater residual energy because it points across the learned line.

</details>

## 7. Problem set

1. Why keep a held-out healthy period?
2. What residual is invisible to the averaging projection?
3. Learn a rank-one linear autoencoder by SVD on healthy pairs. Compare a shared shift with an opposite shift.

[Open the problem set](../notebooks/37_reconstruction.ipynb) · [LSTM, GRU and Bidirectional RNNs](../notes/17_recurrent_forecasting.md) · [MSCRED · Multiscale Sensor Signatures](../notes/39_mscred.md)

Further reading · [LSTM encoder–decoder anomaly detection](https://arxiv.org/abs/1607.00148) · [Gated recurrent encoder–decoder](https://arxiv.org/abs/1406.1078)
