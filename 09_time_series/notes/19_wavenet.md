# 09.3c · WaveNet

[Module](../README.md) · [Notation](../REVISION.md#notation) · [Study note](../notes/19_wavenet.md) · [Lecture](../lectures/19_wavenet.md) · [Notebook](../notebooks/19_wavenet.ipynb)

### 1. The Big Picture (What & Why)

**How can a causal convolution produce a distribution over entire future paths?**

WaveNet models a sequence one conditional distribution at a time. For forecasting a quantized sensor signal, the head can predict probabilities over bins. Generated values feed back into the next prediction.

### 2. How It Works (Intuition & Algorithm)

~~~text
Shift the target by one step
     |
     v
Apply gated dilated filters with skip paths
     |
     v
Sample one next value and advance
~~~

### 3. Visual / Diagram

![WaveNet · Path A and Path B](../diagrams/19_wavenet.svg)

The paths share four observations. After that each draw changes the input to the following conditional distribution.

### 4. The Math (Normal Form & Core Equations)

| Symbol | Meaning and shape |
|---|---|
| $x_t$ | reading or bin at t |
| $H$ | forecast length |
| $T$ | last observed time |
| $P$ | causal patch rows |
| $W_f,W_g$ | filter and gate matrices |
| $Z$ | gated outputs |

$$
p(x_{T+1:T+H}\mid x_{1:T})=\prod_{j=1}^H p(x_{T+j}\mid x_{1:T+j-1})\tag{1}
$$

The chain rule converts joint prediction to one-step modeling. A gated block multiplies a signed feature by a sigmoid-controlled fraction. Residual connections return features to the stack and skip projections feed the output head.

$$
Z=\tanh(PW_f)\odot\sigma(PW_g),\qquad L=-\sum_t\log p_\theta(x_{t+1}\mid x_{1:t})\tag{2}
$$

The likelihood uses known past values during training. During rollout a separate history is maintained for each sampled path. This lesson uses numerical sensor bins and produces no audio.

#### Worked example

Multiply **Patch rows** by **Filter and gate logits**. Predict the dimensions of **Preactivations** and compute its top-left entry.

![Patch rows times Filter and gate logits gives Preactivations](../diagrams/matrix/19_wavenet.svg)

$$
\begin{bmatrix}1&0\\1&1\\0&1\end{bmatrix}\quad\times\quad\begin{bmatrix}1&2\\-1&0\end{bmatrix}=\begin{bmatrix}1&2\\0&2\\-1&0\end{bmatrix}\tag{3}
$$

The first entry is $(1)(1) + (0)(-1)=1$. The second row gives zero feature logit and gate logit two. Even a nearly open gate cannot pass a zero activation.

### 5. Key Hyperparameters & Trade-offs

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Bin count | output resolution | coarse values | few examples per bin |

**Strength.** Conditional sampling captures alternative trajectories.

**Assumptions and limitations.** A training alignment error can reveal the target. Simulated paths accumulate mistakes.

**Time and space.** A width-d layer with k taps costs $O(Tkd^2)$ in training. Cached generation needs H sequential steps and buffers for delayed states.

### 6. Practical Checks & Companion Notebook

**Experiment.** Simulate a binary autoregressive process with a known conditional law and compare path frequencies with the analytic mean.

**Sanity check.** Agreement should improve with more trajectories. Each simulated path still contains only zeros and ones.

[Open the problem set](../notebooks/19_wavenet.ipynb)

### 7. Interview / Exam One-Liners & Connections

**Why not always feed the conditional mean back?**

<details>
<summary>Worked solution</summary>

For a nonlinear predictor $g$, $E[g(X)]$ may differ from $g(E[X])$. A mean path can erase uncertainty needed by later predictions.

</details>

**Related topics.** [Temporal Convolutional Networks](../notes/18_tcn.md) · [DeepAR](../notes/30_deepar.md)

Further reading · [WaveNet](https://arxiv.org/abs/1609.03499)
