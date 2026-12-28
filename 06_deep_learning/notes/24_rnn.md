# 06.3a · Vanilla RNN

[Module](../README.md) · [Notation](../REVISION.md#notation) · [Study note](../notes/24_rnn.md) · [Full lecture](../lectures/24_rnn.md) · [Problem set](../notebooks/24_rnn.ipynb)

### 1. The Big Picture (What & Why)

**How does a model remember earlier observations?**

An isolated temperature reading cannot reveal whether the sensor is warming or cooling. A running state can summarize earlier readings.

A recurrent network applies the same transition at each time, updating a hidden vector with the new input.

### 2. How It Works (Intuition & Algorithm)

Combine the new input and previous memory. Compress them into a fresh state, read out class scores and reuse the same parameters one step later.

~~~text
current input
   |
   +--> combine prior state
   |
   +--> tanh transition
   |
   +--> output scores
~~~

### 3. Visual / Diagram

![current input → combine prior state → tanh transition → output scores](../diagrams/24_rnn.svg)

### 4. The Math (Normal Form & Core Equations)

| Symbol | Meaning and shape |
|---|---|
| $x_t$ | d input values |
| $h_t$ | m hidden values |
| $W,U$ | input and recurrent matrices |
| $V$ | output map |
| $b$ | state bias |
| $z_t,y_t$ | output scores and target distribution |

$$
h_t=\tanh(Wx_t+Uh_{t-1}+b),\qquad z_t=Vh_t\tag{1}
$$

Stack the current input above the previous state and multiply by $[W,U]$. The hidden activation mixes coordinates after an affine sum. Training can sum cross entropy over valid time steps.

$$
L=-\sum_t y_t^\top\log\operatorname{softmax}(z_t)\tag{2}
$$

Each $y_t$ is a target distribution. Shared parameters allow variable lengths. A linear transition with zero initial state and bias unrolls as $h_t=\sum_{j=1}^t U^{t-j}Wx_j$, exposing the memory weights.

**Key assumptions.** The recurrence shares parameters across time and assumes the state can retain the information needed at the next step. Reset it between independent streams.

#### Worked example

Find entry $(1,1)$ of **Scores** by pairing the first row of **Joined weights** with the first column of **Input and past**. Predict the output shape first.

![Joined weights times Input and past gives Scores.](../diagrams/matrix/24_rnn.svg)

$$
\begin{bmatrix}1&1/2&0\\-1/2&1&1/2\end{bmatrix}\quad\times\quad\begin{bmatrix}2\\1\\0\end{bmatrix}=\begin{bmatrix}5/2\\0\end{bmatrix}\tag{3}
$$

The first entry is $(1)(2) + (1/2)(1) + (0)(0)=5/2$. A scalar input of 2 and previous state $(1,0)$ yield scores 2.5 and 0. Apply tanh to obtain the next two state entries.

### 5. Key Hyperparameters & Trade-offs

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| State width | memory capacity | lost information | quadratic recurrent cost |

**Strength.** Processes sequences online.

**Limitation.** Sequential dependence limits parallelism.

**Time and space.** Each step costs $O(md+m^2)$ before readout. Inference stores $m$ values and full training stores $O(Tm)$ states for length $T$.

### 6. Practical Checks & Companion Notebook

**Experiment.** Run identical pulses through a tanh recurrence at three feedback strengths.

**Sanity check.** Compare linear intuition with the bounded trajectories. A recurrent weight above one need not make the hidden state unbounded.

[Open the problem set](../notebooks/24_rnn.ipynb)

### 7. Interview / Exam One-Liners & Connections

**Self-test.** How long does an isolated pulse survive in a linear scalar recurrence?

<details>
<summary>Worked argument</summary>

With zero bias and zero later input, state equals $u^k$ times its initial value after $k$ steps. Magnitudes below one decay. A negative coefficient also alternates sign. With tanh, saturation can shrink the effect further.

</details>

**Related topics.** [Backpropagation Through Time](../notes/25_bptt.md) · [LSTM](../notes/26_lstm.md)
