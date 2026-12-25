# 09.3b · Temporal Convolutional Networks

[Module](../README.md) · [Notation](../REVISION.md#notation) · [Study note](../notes/18_tcn.md) · [Lecture](../lectures/18_tcn.md) · [Notebook](../notebooks/18_tcn.ipynb)

**Syllabus coverage.** TCN

## 1. How can a short filter look far into the past without seeing the future?

A temporal convolutional network (TCN) stacks causal filters. Dilation spaces the taps apart, extending coverage without adding coefficients. Residual paths help train deep stacks.

![Temporal Convolutional Networks · Input pulse and Two taps at dilation 2](../diagrams/18_tcn.svg)

The response contains a delayed echo exactly two samples after the pulse.

## 2. Mathematical formulation and derivation

| Symbol | Meaning and shape |
|---|---|
| $x_t$ | input column at time t |
| $k$ | tap count |
| $d$ | dilation |
| $W_j$ | tap matrices |
| $b$ | bias |
| $R$ | receptive field width |

$$
y_t=b+\sum_{j=0}^{k-1}W_jx_{t-jd},\qquad Y=PW+\mathbf1 b^\top\tag{1}
$$

In row form $P$ concatenates current and delayed inputs and $W$ stacks transposed tap matrices. With stride one, each layer extends the earliest reachable time by $(k-1)d_l$ for dilation $d_l$.

$$
R=1+(k-1)\sum_{l=1}^L d_l=1+(k-1)(2^L-1)\tag{2}
$$

The final equality assumes one convolution per layer with dilations $1,2,4,\ldots$. Count both filters in a two-convolution block. Fit a final forecast head against future targets. Zero padding encodes an assumption about missing prehistory.

## 3. A worked example

Multiply **Causal filter** by **Pulse**. Predict the dimensions of **Response** and compute its top-left entry.

![Causal filter times Pulse gives Response](../diagrams/matrix/18_tcn.svg)

$$
\begin{bmatrix}1&0&0&0\\0&1&0&0\\1/2&0&1&0\\0&1/2&0&1\end{bmatrix}\quad\times\quad\begin{bmatrix}0\\1\\0\\0\end{bmatrix}=\begin{bmatrix}0\\1\\0\\1/2\end{bmatrix}\tag{3}
$$

The first entry is $(1)(0) + (0)(1) + (0)(0) + (0)(0)=0$. The matrix is lower triangular. Entry four receives half the pulse from entry two. No earlier row uses a future input.

### Can a large receptive field have missing lags?

With two taps per layer, each path selects either zero or the dilation of that layer. Reachable offsets are subset sums of the dilations.

$$
\mathcal R=\left\{\sum_l a_ld_l:\ a_l\in\{0,1\}\right\}\tag{4}
$$

Dilations one and four reach offsets zero, one, four and five. The span contains six positions but two and three are missing. Adding dilation two fills every offset through seven.

## 4. Does a wide receptive field imply all lags are used?

No. A single two-tap dilation-eight filter spans nine dates but reads only two. Intermediate layers determine connectivity.

### How many layers cover 30 observations?

With two taps and doubling dilation the width is $2^L$. Five layers span 32 points, sufficient when all 32 input slots are available.

## 5. Design choices and computational cost

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Dilation depth | longest reachable lag | short memory | padding dominates |

**Strength.** Training can process many times in parallel.

**Assumptions and limitations.** Large dilation gaps can omit intermediate lags. Verify coverage and alignment.

**Time and space.** One width-c layer uses $O(Tkc^2)$ work and $O(Tc)$ outputs plus $O(kc^2)$ weights.

## 6. Experiment

Build a causal dilated stack and perturb a future input. Inspect the impulse response.

<details>
<summary>Worked solution</summary>

A three-layer two-tap stack reaches eight consecutive positions and cannot affect earlier outputs.

</details>

## 7. Problem set

1. Does a wide receptive field imply all lags are used?
2. How many layers cover 30 observations?
3. Build a causal dilated stack and perturb a future input. Inspect the impulse response.

[Open the problem set](../notebooks/18_tcn.ipynb) · [LSTM, GRU and Bidirectional RNNs](../notes/17_recurrent_forecasting.md) · [WaveNet](../notes/19_wavenet.md)

Further reading · [Temporal convolutional networks](https://arxiv.org/abs/1803.01271)
