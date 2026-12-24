# 06.3c · LSTM

[Module](../README.md) · [Notation](../REVISION.md#notation) · [Study note](../notes/26_lstm.md) · [Full lecture](../lectures/26_lstm.md) · [Problem set](../notebooks/26_lstm.ipynb)

### 1. The Big Picture (What & Why)

**How can a recurrent network keep a value nearly unchanged?**

A name at the start of a paragraph may matter many words later. Replacing the whole memory at every word risks erasing it.

An LSTM keeps a cell state with separate controls for retaining, writing and exposing information.

### 2. How It Works (Intuition & Algorithm)

Read the old cell through a forget gate, add selected new content and expose only the output-gated part of the updated memory.

~~~text
input and past
   |
   +--> compute gates
   |
   +--> update cell
   |
   +--> expose state
~~~

### 3. Visual / Diagram

![input and past → compute gates → update cell → expose state](../diagrams/26_lstm.svg)

### 4. The Math (Normal Form & Core Equations)

| Symbol | Meaning and shape |
|---|---|
| $x,h,c$ | input hidden and cell columns |
| $i,f,o$ | input forget and output gates |
| $g$ | candidate content |
| $W$ | stacked gate matrix |
| $a_i,a_f,a_o,a_g$ | four gate and candidate preactivations |
| $b$ | stacked biases |

$$
[a_i;a_f;a_o;a_g]=W[x_t;h_{t-1}]+b\tag{1}
$$

Apply sigmoid to the first three blocks and tanh to the last. Brackets with semicolons denote vertical concatenation. Each gate is as wide as the cell.

$$
c_t=f_t\odot c_{t-1}+i_t\odot g_t,\quad h_t=o_t\odot\tanh(c_t)\tag{2}
$$

Holding the gates and candidate fixed, the direct cell Jacobian is $\operatorname{diag}(f_t)$. Repeated near-one gates preserve a gradient path. Other dependencies through the hidden state contribute additional terms to the total derivative.

**Key assumptions.** The simple retention product follows the direct cell path with fixed gates. Other gradient paths through the hidden state can amplify or attenuate it.

#### Worked example

Find entry $(1,1)$ of **Cell** by pairing the first row of **Gate weights** with the first column of **Old and candidate**. Predict the output shape first.

![Gate weights times Old and candidate gives Cell.](../diagrams/matrix/26_lstm.svg)

$$
\begin{bmatrix}4/5&1/5\end{bmatrix}\quad\times\quad\begin{bmatrix}1/2\\-1/2\end{bmatrix}=\begin{bmatrix}3/10\end{bmatrix}\tag{3}
$$

The first entry is $(4/5)(1/2) + (1/5)(-1/2)=3/10$. The cell becomes .3. An output gate of .5 exposes only $.5\tanh(.3)$ even though the stored value is unchanged by that gate.

### 5. Key Hyperparameters & Trade-offs

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Forget bias | initial retention | fast erasure | slow adaptation |

**Strength.** An additive path supports long memory.

**Limitation.** Four projections per update increase work.

**Time and space.** For width $h$ and input size $d$, four projections cost $O(4h(d+h))$ per step with two persistent state vectors.

### 6. Practical Checks & Companion Notebook

**Experiment.** Vary forget gate bias with writes disabled. Plot retention over one hundred updates.

**Sanity check.** This isolates the direct path. A real LSTM also changes its gate activations in response to the data.

[Open the problem set](../notebooks/26_lstm.ipynb)

### 7. Interview / Exam One-Liners & Connections

**Self-test.** How large must a constant forget gate be to retain half the direct signal for 100 steps?

<details>
<summary>Worked argument</summary>

Solve $f^{100}=.5$ to obtain $f=.5^{1/100}\approx.9931$. Even .95 leaves less than one percent after 100 steps.

</details>

**Related topics.** [Backpropagation Through Time](../notes/25_bptt.md) · [GRU](../notes/27_gru.md)
