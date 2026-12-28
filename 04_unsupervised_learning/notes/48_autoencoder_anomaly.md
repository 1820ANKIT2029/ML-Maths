# 04.6.g · AutoEncoder-based Anomaly Detection

[Module index](../README.md) · [Prerequisites and symbols](../REVISION.md#notation) · [Companion notebook](../notebooks/48_autoencoder_anomaly.ipynb)

## 1. Can an extreme observation be reconstructed perfectly?

Training observations lie near a line through the origin. A new observation lies exactly on that line but a hundred times farther away than any training point.

A reconstruction detector learns to reproduce normal examples and flags unusually large errors.

```text
normal reference -> train encoder/decoder
new row -> reconstruct -> squared error -> compare cutoff
```

## 2. Mathematical formulation

Rows of $X\in\mathbb R^{n\times d}$ are observations $x_i^\top$ with $d$ features. $X^\top$ denotes the transpose of $X$ and $\mathbf1$ is a column of ones.

| Symbol | Meaning and dimensions |
|---|---|
| $E,D$ | Encoder and decoder functions |
| $Z$ | Hidden codes $n\times r$ |
| $R$ | Reconstruction residual matrix |
| $s$ | Per-row mean squared errors |
| $\tau$ | Alarm threshold |

$$
Z=E(X),\qquad R=X-D(Z)\qquad\tag{1}
$$

Row $i$ of $R$ is a vector of signed measurement errors. Squaring before summation prevents cancellation. Keep its individual squared entries when explaining an alarm, since a single failing sensor can dominate the mean.

$$
J=\|R\|_F^2/(nd),\qquad s=(R\odot R)\mathbf1_d/d\qquad\tag{2}
$$

The symbol $\odot$ denotes entrywise multiplication. Write $\widehat X=D(Z)$. Since $J=\sum_i s_i/n$, the derivative for $\widehat X_{ij}$ is $2(\widehat X_{ij}-X_{ij})/(nd)$. Collecting entries gives $-2R/(nd)$. Backpropagate through the decoder and encoder to update parameters in a descent direction. After training freeze both maps. Choose $\tau$ as a high quantile of normal calibration errors and flag $s_i>\tau$.

## 3. The blind direction of a reconstruction score

Let $u$ be a unit vector along the fitted line and decompose $x=tu+v$ with $u^\top v=0$. A linear encoder returns $u^\top x$, and the decoder multiplies that scalar by $u$. Therefore

$$
\hat x=uu^\top x=tu,\qquad s(x)=\frac{\|x-\hat x\|^2}{d}=\frac{\|v\|^2}{d}.\qquad\tag{3}
$$

The coordinate $t$ drops out completely. With $u=(1,1)^\top/\sqrt2$, the point $(100,100)$ has code $100\sqrt2$ and zero error. The point $(1,-1)$ has code zero and score $2/2=1$. A separate density check on latent codes can catch extreme positions along a learned direction. Nonlinear decoders may also extrapolate well beyond their training range.

## 4. A worked example

![Squared errors multiplied by Average gives Row MSE.](../diagrams/48_autoencoder_anomaly.svg)

Find entry $(2,1)$ of **Row MSE**. Predict the shape before multiplying. Rows and columns in the diagram start at 1.

$$
\begin{bmatrix}1&1\\0&9\end{bmatrix}\quad\times\quad\begin{bmatrix}1/2\\1/2\end{bmatrix}=\begin{bmatrix}1\\9/2\end{bmatrix}\qquad\tag{4}
$$

Residual rows $(1,-1)$ and $(0,3)$ have mean squared errors 1 and 4.5. At cutoff 2 only the latter triggers. The second feature explains the entire larger error.

## 5. Algorithm and assumptions

1. Fit an encoder and decoder on reference rows.
2. Compute squared residuals per feature.
3. Calibrate a threshold on unseen normal rows.

**When to use it.** Nonlinear normal manifolds with representative clean examples. Anomalies reconstruct worse than ordinary examples.

**A point to watch.** A threshold chosen from training errors can be too low.

## 6. Experimental design

**Preprocessing Required:** Keep numeric units consistent. Fit any standardization only on the reference sample.

**Evaluation design:** Fit the score on reference observations, then set the alarm threshold using separate calibration rows. Measure false alarms and detection on a third sample. Larger lab scores indicate greater abnormality.

**Sanity Check:** Compare calibration and test score histograms at two code widths.

**Question for the experiment.** Does the wider bottleneck improve reconstruction of unusual rows too? Use the score histograms and recall to decide.

<details>
<summary>Parameter choices, trade-offs and computational cost</summary>

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Code width | Capacity | Underfits normal data | Copies anomalies |
| Epochs | Fit effort | High normal error | Memorizes training noise |

**Strengths (Pros):**

- Nonlinear patterns
- Residual localization

**Weaknesses (Cons):**

- Can reconstruct anomalies
- Threshold drift

**Time & Space Complexity:** For $P$ weights and $T$ epochs fit in $O(TnP)$ time with $O(P)$ parameters plus batch activations. Scoring costs $O(P+d)$.

</details>

## 7. Problems

1. If you double all residuals but keep the threshold fixed, what happens?
2. Derive the score of a rank-one orthogonal autoencoder for a vector decomposed along and across the fitted line.
3. Compare a far point along the diagonal with a nearby point on the perpendicular line. Inspect the codes and residuals.

<details>
<summary>Solution to problem 1</summary>

Every mean squared error quadruples. Some previously accepted rows can cross the threshold.

</details>

[Work through problems 2 and 3 in Colab](../notebooks/48_autoencoder_anomaly.ipynb) · [ECOD](47_ecod.md) · [Minimum Covariance Determinant](49_mcd.md)
