# 06.8c · Mamba

[Module](../README.md) · [Notation](../REVISION.md#notation) · [Study note](../notes/55_mamba.md) · [Full lecture](../lectures/55_mamba.md) · [Problem set](../notebooks/55_mamba.ipynb)

### 1. The Big Picture (What & Why)

**How can a state model ignore some tokens and keep others?**

A stream alternates important measurements and filler. Fixed decay treats both alike even when the current input signals a change.

Mamba uses input-dependent state-space parameters so that an observation can affect what is written, retained and read.

### 2. How It Works (Intuition & Algorithm)

Let the current input set the time scale and read/write maps. A longer effective time step can replace old information more aggressively.

~~~text
input projection
   |
   +--> select step and maps
   |
   +--> state scan
   |
   +--> gated output
~~~

### 3. Visual / Diagram

![input projection → select step and maps → state scan → gated output](../diagrams/55_mamba.svg)

### 4. The Math (Normal Form & Core Equations)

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

#### Worked example

Find entry $(1,1)$ of **Alternative states** by pairing the first row of **Retention and write** with the first column of **Old and input**. Predict the output shape first.

![Retention and write times Old and input gives Alternative states.](../diagrams/matrix/55_mamba.svg)

$$
\begin{bmatrix}9/10&1/10\\1/10&9/10\end{bmatrix}\quad\times\quad\begin{bmatrix}2\\8\end{bmatrix}=\begin{bmatrix}13/5\\37/5\end{bmatrix}\tag{3}
$$

The first entry is $(9/10)(2) + (1/10)(8)=13/5$. Using the same pair of inputs for both gate settings gives 2.6 and 7.4. Each row represents a separate update.

### 5. Key Hyperparameters & Trade-offs

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Step bias | write versus retain | frozen state | rapid overwrite |

**Strength.** Content controls memory duration.

**Limitation.** Information overwritten in the state is hard to recover.

**Time and space.** For $T$ positions, $d$ channels and $N$ modes the scan uses $O(TdN)$ work and $O(dN)$ recurrent state, plus projections.

### 6. Practical Checks & Companion Notebook

**Experiment.** Compare a constant-step filter with a selective filter on a stream containing marked pulses and zeros.

**Sanity check.** The simulation supplies event markers explicitly. A trained model would have to learn the dependence on the input.

[Open the problem set](../notebooks/55_mamba.ipynb)

### 7. Interview / Exam One-Liners & Connections

**Self-test.** Why can we no longer precompute one convolution kernel?

<details>
<summary>Worked argument</summary>

The contribution of input $j$ at time $t$ contains the intervening product $\bar A_t\cdots\bar A_{j+1}$. Two intervals of equal length can have different products. The updates still compose as affine maps once the input has fixed the gates.

</details>

**Related topics.** [S4D and S5](../notes/54_s4d_s5.md) · [Jamba](../notes/56_jamba.md)
