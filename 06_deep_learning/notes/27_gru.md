# 06.3d · GRU

[Module](../README.md) · [Notation](../REVISION.md#notation) · [Study note](../notes/27_gru.md) · [Full lecture](../lectures/27_gru.md) · [Problem set](../notebooks/27_gru.ipynb)

### 1. The Big Picture (What & Why)

**Can one gate control both forgetting and writing?**

A running estimate can move partway from its old value to a new observation. The distance moved sets how much of the old estimate remains.

A GRU interpolates between an existing state and a candidate built with a reset gate.

### 2. How It Works (Intuition & Algorithm)

Use one gate to control what the candidate reads from memory and another to interpolate between that candidate and the old state.

~~~text
input and state
   |
   +--> reset past features
   |
   +--> build candidate
   |
   +--> interpolate
~~~

### 3. Visual / Diagram

![input and state → reset past features → build candidate → interpolate](../diagrams/27_gru.svg)

### 4. The Math (Normal Form & Core Equations)

| Symbol | Meaning and shape |
|---|---|
| $x,h$ | input and previous state |
| $r,z$ | reset and update gates |
| $U,W$ | recurrent and input weights |
| $g$ | candidate state |
| $A,b$ | stacked gate projection and biases |
| $h^+$ | next state |

$$
[r;z]=\sigma(A[x;h]+b),\qquad g=\tanh(Wx+U(r\odot h))\tag{1}
$$

The matrix $A$ computes both gate preactivations. In this convention $z$ is the fraction of new content. Other definitions use the complementary gate or apply reset after the recurrent projection.

$$
h^+=(1-z)\odot h+z\odot g=h+\operatorname{diag}(z)(g-h)\tag{2}
$$

Each coordinate lies between its past and candidate values. Closing the reset gate suppresses prior information in the candidate while leaving the direct carry route available.

**Key assumptions.** Here a larger update gate gives more weight to the candidate. Check this convention before transferring parameters between implementations.

#### Worked example

Find entry $(1,1)$ of **Increments** by pairing the first row of **Write fractions** with the first column of **Candidate changes**. Predict the output shape first.

![Write fractions times Candidate changes gives Increments.](../diagrams/matrix/27_gru.svg)

$$
\begin{bmatrix}1/4&0\\0&3/4\end{bmatrix}\quad\times\quad\begin{bmatrix}2\\-2\end{bmatrix}=\begin{bmatrix}1/2\\-3/2\end{bmatrix}\tag{3}
$$

The first entry is $(1/4)(2) + (0)(-2)=1/2$. Adding increments $(.5,-1.5)$ to $(-1,1)$ yields $(-.5,-.5)$. The two coordinates moved different fractions.

### 5. Key Hyperparameters & Trade-offs

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Update bias | initial write fraction | frozen state | forgotten context |

**Strength.** One persistent state simplifies streaming.

**Limitation.** The gate convention must match the implementation.

**Time and space.** Three projections require $O(3h(d+h))$ work per step and $O(h)$ persistent state.

### 6. Practical Checks & Companion Notebook

**Experiment.** Apply reset gates on either side of a channel-mixing matrix and vary the gate contrast.

**Sanity check.** Equal gate values commute with any linear map. Unequal gates expose the ordering difference.

[Open the problem set](../notebooks/27_gru.ipynb)

### 7. Interview / Exam One-Liners & Connections

**Self-test.** Can resetting before and after multiplication give different candidates?

<details>
<summary>Worked argument</summary>

Fix the reset vector $r$. Because tanh is injective, equal candidates for every state require identical linear maps, so $U\operatorname{diag}(r)=\operatorname{diag}(r)U$ in the bias-free case. Entry $(i,j)$ requires $U_{ij}(r_j-r_i)=0$. Mixing coordinates with different gate values breaks this equality.

</details>

**Related topics.** [LSTM](../notes/26_lstm.md) · [Vanilla RNN](../notes/24_rnn.md)
