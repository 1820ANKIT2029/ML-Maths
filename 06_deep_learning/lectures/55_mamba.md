# 06.8c · Mamba

[Module](../README.md) · [Notation](../REVISION.md#notation) · [Study note](../notes/55_mamba.md) · [Full lecture](../lectures/55_mamba.md) · [Problem set](../notebooks/55_mamba.ipynb)

**Syllabus coverage.** Mamba

## 1. How can a state model ignore some tokens and keep others?

A stream alternates important measurements and filler. Fixed decay treats both alike even when the current input signals a change.

Mamba uses input-dependent state-space parameters so that an observation can affect what is written, retained and read.

![input projection → select step and maps → state scan → gated output](../diagrams/55_mamba.svg)

## 2. Mathematical formulation

Let the current input set the time scale and read/write maps. A longer effective time step can replace old information more aggressively.

| Symbol | Meaning and shape |
|---|---|
| $A$ | stable diagonal generator |
| $\Delta_t$ | positive step |
| $B_t,C_t$ | input-dependent write and read maps |
| $u_t$ | current input |
| $h_t,y_t$ | state and output |
| $\bar A_t,\bar B_t$ | discretized transition and write maps |

$$
h_t=\bar A_t h_{t-1}+\bar B_tu_t,\quad y_t=C_th_t,\quad \bar A_t=\exp(\Delta_t A)\tag{1}
$$

For fixed input over a step, exact discretization uses $\bar B_t=\int_0^{\Delta_t}e^{sA}B_t\,ds$. In a scalar illustrative case choose $A=-1$ and $B_t=1$. Integration gives

$$
h_t=e^{-\Delta_t}h_{t-1}+(1-e^{-\Delta_t})u_t\tag{2}
$$

A small step retains the old state. A large step overwrites it. The complete network includes additional projections, local convolution and gating. This scalar case isolates selective memory.

**Key assumptions.** The scalar integration assumes a constant input over one step. Input-dependent coefficients generally prevent reuse of a single convolution kernel.

## 3. A worked example

Find entry $(1,1)$ of **Alternative states** by pairing the first row of **Retention and write** with the first column of **Old and input**. Predict the output shape first.

![Retention and write times Old and input gives Alternative states.](../diagrams/matrix/55_mamba.svg)

$$
\begin{bmatrix}9/10&1/10\\1/10&9/10\end{bmatrix}\quad\times\quad\begin{bmatrix}2\\8\end{bmatrix}=\begin{bmatrix}13/5\\37/5\end{bmatrix}\tag{3}
$$

The first entry is $(9/10)(2) + (1/10)(8)=13/5$. Using the same pair of inputs for both gate settings gives 2.6 and 7.4. Each row represents a separate update.

## 4. Why can we no longer precompute one convolution kernel?

The contribution of input $j$ at time $t$ contains the intervening product $\bar A_t\cdots\bar A_{j+1}$. Two intervals of equal length can have different products. The updates still compose as affine maps once the input has fixed the gates.

### How can a token change its own write strength?

Treat the old scalar state and input as fixed. Differentiate the selective recurrence with respect to its step size.

$$
\frac{\partial h_t}{\partial\Delta_t}=e^{-\Delta_t}(u_t-h_{t-1}).\tag{4}
$$

When input and memory agree, changing the step has no effect. With a large positive step almost all old information has already disappeared.

### How can the gate learn from a mistake several steps later?

Suppose a sensor supplies a payload $u_t$ and a noisy cue $c_t$ that suggests whether a reading matters. The target $y_t$ is the latest important reading. The model sees both input channels, while the training loss alone sees the target. Use one scalar state initialized to zero and a shared pair of parameters $\theta=(b,w)^\top$.

Set $v_t=(1,c_t)^\top$ and choose the positive step $\Delta_t=\log(1+\exp(\theta^\top v_t))$. Then $e^{-\Delta_t}=1/(1+\exp(\theta^\top v_t))$. The write fraction in (2) is therefore a sigmoid.

$$
g_t=1-e^{-\Delta_t}=\sigma(\theta^\top v_t),\qquad
h_t=h_{t-1}+g_t(u_t-h_{t-1}).\tag{5}
$$

A fixed decay is the special case $w=0$. Its best intercept must also be fitted for the comparison to be fair.

Let $s_t=\nabla_\theta h_t$ be a two-entry column. The initial state is fixed, so $s_0=0$. Differentiate the state update, keeping the observed cue and payload fixed. The product rule gives

$$
\begin{aligned}
s_t &= s_{t-1}+(u_t-h_{t-1})\nabla_\theta g_t-g_ts_{t-1}\\
    &=(1-g_t)s_{t-1}+(u_t-h_{t-1})g_t(1-g_t)v_t.
\end{aligned}\tag{6}
$$

The first term carries the influence of earlier decisions. Dropping it treats the previous state as a constant at every step. For $B$ independent sequences of length $T$, minimize half the mean squared error across all positions.

$$
L=\frac{1}{2BT}\sum_{i,t}(h_{it}-y_{it})^2,\qquad
\nabla_\theta L=\frac1{BT}\sum_{i,t}(h_{it}-y_{it})s_{it}.\tag{7}
$$

**Two-step check.** Take $\theta=0$, cues $(1,-1)$ and payloads $(2,1)$. Both gates are $1/2$. The first state is 1 and its sensitivity is $(1/2,1/2)^\top$. The second payload equals the old state, so its direct contribution in (6) is zero. The second state still has sensitivity $(1/4,1/4)^\top$. An error at step two can therefore change the parameters responsible for storing the first reading.

## 5. Design choices and computational cost

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Step bias | write versus retain | frozen state | rapid overwrite |

**Strength.** Content controls memory duration.

**Limitation.** Information overwritten in the state is hard to recover.

**Time and space.** For $T$ positions, $d$ channels and $N$ modes the scan uses $O(TdN)$ work and $O(dN)$ recurrent state, plus projections.

## 6. Experiment

Compare a constant-step filter with a selective filter on a stream containing marked pulses and zeros.

Then fit (5) on noisy streams of length 24 in the [notebook](../notebooks/55_mamba.ipynb). Check (7) against central differences. Choose each model's checkpoint on validation streams and score the frozen comparison on fresh streams of length 96. This isolates the ability of a single gate to use a cue. It cannot measure the performance of a complete Mamba network.

<details>
<summary>Interpret the result</summary>

The pulse demonstration supplies event markers explicitly. In the learned experiment the cue is noisy and the true event flags stay hidden. Compare the fitted gate curves before interpreting the errors. The cue-aware model has one additional coefficient.

</details>

## 7. Problem set

1. Change only the second payload in the two-step check to $-1$. Derive both sensitivity entries and compare them with central differences. Which entry changes sign?
2. Hold the cue fixed at $-1$ for $m$ distractors. Find the largest write fraction that retains at least 90% of the original state's contribution. Compare $m=10$ and $m=100$.
3. Shuffle the cues within each training stream. Keep the targets and payloads fixed. Predict how the fitted slope and long-stream error change, then test across several seeds. Decide whether the gain came from the cue or the extra parameter.

[Work through the calculations](../notebooks/55_mamba.ipynb) · [S4D and S5](../notes/54_s4d_s5.md) · [Jamba](../notes/56_jamba.md)

Further reading · [Research paper · arXiv 2312.00752](https://arxiv.org/abs/2312.00752)
