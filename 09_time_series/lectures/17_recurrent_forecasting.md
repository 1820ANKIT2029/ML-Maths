# 09.3a · LSTM, GRU and Bidirectional RNNs

[Module](../README.md) · [Notation](../REVISION.md#notation) · [Study note](../notes/17_recurrent_forecasting.md) · [Lecture](../lectures/17_recurrent_forecasting.md) · [Notebook](../notebooks/17_recurrent_forecasting.ipynb)

**Syllabus coverage.** LSTM / GRU / BiRNN

## 1. How can a network remember a useful event across many quiet steps?

A recurrent neural network (RNN) carries state through an observed window. Long short-term memory (LSTM) units and gated recurrent units (GRUs) use gates to control that state. These gates choose how strongly to retain old information. An LSTM separates stored memory from the exposed state. A GRU interpolates directly in its hidden state.

![LSTM, GRU and Bidirectional RNNs · Forget gate 0.9 and Forget gate 0.5](../diagrams/17_recurrent_forecasting.svg)

These curves follow the direct memory path with no new writes. Real gates can change at every step.

## 2. Mathematical formulation and derivation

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

## 3. A worked example

Multiply **Retention and write** by **Old and candidate**. Predict the dimensions of **GRU state** and compute its top-left entry.

![Retention and write times Old and candidate gives GRU state](../diagrams/matrix/17_recurrent_forecasting.svg)

$$
\begin{bmatrix}4/5&0&1/5&0\\0&3/10&0&7/10\end{bmatrix}\quad\times\quad\begin{bmatrix}1\\-1\\0\\1\end{bmatrix}=\begin{bmatrix}4/5\\2/5\end{bmatrix}\tag{3}
$$

The first entry is $(4/5)(1) + (0)(-1) + (1/5)(0) + (0)(1)=4/5$. Treat the old state and candidate as supplied values for this interpolation. A candidate of one is a limiting value for the tanh nonlinearity. The new coordinates are 0.8 and 0.4. The second coordinate puts most of its weight on new evidence.

### How far does a gradient travel through memory?

Hold gate values fixed and isolate the direct cell-state path. With gates and candidate held fixed, differentiating $f_j\odot c_{j-1}$ gives $\operatorname{diag}(f_j)$. The chain rule multiplies these diagonal matrices across the $k$ updates.

$$
\left.\frac{\partial c_t}{\partial c_{t-k}}\right|_{\rm direct}=\prod_{j=t-k+1}^t\operatorname{diag}(f_j)\tag{4}
$$

A constant forget value 0.9 retains about 35 percent after ten steps. The complete derivative also includes paths through hidden states and gates. The calculation isolates one mechanism for long memory.

## 4. Does the direct memory gradient always equal the product of forget gates?

Only along the direct fixed-gate path. Gates themselves depend on hidden states, adding other derivative paths.

### How much retention gives a half-life of twelve steps?

Solve $f^{12}=1/2$. This gives $f=2^{-1/12}\approx0.944$. It is a target for a constant gate, not a guarantee of learned memory.

## 5. Design choices and computational cost

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Hidden width | state capacity | missed patterns | overfitting |

**Strength.** Gates adapt memory to the observations.

**Assumptions and limitations.** A backward state must never read future target values. Reset state between unrelated series.

**Time and space.** With T steps and hidden and input width d, a layer takes $O(Td^2)$ work and $O(Td)$ stored states for training.

## 6. Experiment

Compare the direct memory of a scalar pulse under three forget gates.

<details>
<summary>Worked solution</summary>

The half-life gate must leave exactly half the original amplitude at step twelve.

</details>

## 7. Problem set

1. Does the direct memory gradient always equal the product of forget gates?
2. How much retention gives a half-life of twelve steps?
3. Compare the direct memory of a scalar pulse under three forget gates.

[Open the problem set](../notebooks/17_recurrent_forecasting.ipynb) · [Temporal Convolutional Networks](../notes/18_tcn.md) · [DeepAR](../notes/30_deepar.md)

Further reading · [Gated recurrent encoder–decoder](https://arxiv.org/abs/1406.1078)
