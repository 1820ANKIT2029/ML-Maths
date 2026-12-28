# 09.3a · LSTM, GRU and Bidirectional RNNs

[Module](../README.md) · [Notation](../REVISION.md#notation) · [Study note](../notes/17_recurrent_forecasting.md) · [Lecture](../lectures/17_recurrent_forecasting.md) · [Notebook](../notebooks/17_recurrent_forecasting.ipynb)

### 1. The Big Picture (What & Why)

**How can a network remember a useful event across many quiet steps?**

A recurrent neural network (RNN) carries state through an observed window. Long short-term memory (LSTM) units and gated recurrent units (GRUs) use gates to control that state. These gates choose how strongly to retain old information. An LSTM separates stored memory from the exposed state. A GRU interpolates directly in its hidden state.

### 2. How It Works (Intuition & Algorithm)

~~~text
Read the observed window in order
     |
     v
Use gates to update memory
     |
     v
Project the final encoding to future values
~~~

### 3. Visual / Diagram

![LSTM, GRU and Bidirectional RNNs · Forget gate 0.9 and Forget gate 0.5](../diagrams/17_recurrent_forecasting.svg)

These curves follow the direct memory path with no new writes. Real gates can change at every step.

### 4. The Math (Normal Form & Core Equations)

| Symbol | Meaning and shape |
|---|---|
| $x_t,h_t$ | input and hidden columns |
| $c_t$ | LSTM memory |
| $i,f,o$ | input, forget and output gates |
| $g$ | candidate content |
| $W,b$ | stacked gate weights and bias |

$$
[a_i;a_f;a_o;a_g]=W[x_t;h_{t-1}]+b,\qquad c_t=f\odot c_{t-1}+i\odot g,\quad h_t=o\odot\tanh(c_t)\tag{1}
$$

Apply sigmoid to the first three preactivation blocks and tanh to the fourth. A GRU instead forms reset and update gates $r,z$ by sigmoid projections of the same inputs. One common convention uses

$$
g=\tanh(Ux_t+V(r\odot h_{t-1})),\quad h_t=h_{t-1}+\operatorname{diag}(z)(g-h_{t-1})\tag{2}
$$

Here $U,V$ project inputs and reset memory. A linear readout of the final state can predict H horizons jointly using mean squared error. Backpropagate through time. A bidirectional RNN concatenates forward and reverse states within an already observed window.

#### Worked example

Multiply **Retention and write** by **Old and candidate**. Predict the dimensions of **GRU state** and compute its top-left entry.

![Retention and write times Old and candidate gives GRU state](../diagrams/matrix/17_recurrent_forecasting.svg)

$$
\begin{bmatrix}4/5&0&1/5&0\\0&3/10&0&7/10\end{bmatrix}\quad\times\quad\begin{bmatrix}1\\-1\\0\\1\end{bmatrix}=\begin{bmatrix}4/5\\2/5\end{bmatrix}\tag{3}
$$

The first entry is $(4/5)(1) + (0)(-1) + (1/5)(0) + (0)(1)=4/5$. Treat the old state and candidate as supplied values for this interpolation. A candidate of one is a limiting value for the tanh nonlinearity. The new coordinates are 0.8 and 0.4. The second coordinate puts most of its weight on new evidence.

### 5. Key Hyperparameters & Trade-offs

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Hidden width | state capacity | missed patterns | overfitting |

**Strength.** Gates adapt memory to the observations.

**Assumptions and limitations.** A backward state must never read future target values. Reset state between unrelated series.

**Time and space.** With T steps and hidden and input width d, a layer takes $O(Td^2)$ work and $O(Td)$ stored states for training.

### 6. Practical Checks & Companion Notebook

**Experiment.** Compare the direct memory of a scalar pulse under three forget gates.

**Sanity check.** The half-life gate must leave exactly half the original amplitude at step twelve.

[Open the problem set](../notebooks/17_recurrent_forecasting.ipynb)

### 7. Interview / Exam One-Liners & Connections

**Does the direct memory gradient always equal the product of forget gates?**

<details>
<summary>Worked solution</summary>

Only along the direct fixed-gate path. Gates themselves depend on hidden states, adding other derivative paths.

</details>

**Related topics.** [Temporal Convolutional Networks](../notes/18_tcn.md) · [DeepAR](../notes/30_deepar.md)

Further reading · [Gated recurrent encoder–decoder](https://arxiv.org/abs/1406.1078)
