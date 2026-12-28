# 06.3f · Deep RNN

[Module](../README.md) · [Notation](../REVISION.md#notation) · [Study note](../notes/29_deep_rnn.md) · [Full lecture](../lectures/29_deep_rnn.md) · [Problem set](../notebooks/29_deep_rnn.ipynb)

### 1. The Big Picture (What & Why)

**What does stacking recurrent layers add to time recurrence?**

Speech recognition needs local sound cues and longer patterns. Each recurrent layer can transform the full sequence for the next layer.

A deep RNN connects states both along time and vertically across layers.

### 2. How It Works (Intuition & Algorithm)

At each grid point combine the lower layer at this time with the same layer at the previous time. Reverse both paths for training.

~~~text
input frames
   |
   +--> lower state sequence
   |
   +--> upper state sequence
   |
   +--> readout
~~~

### 3. Visual / Diagram

![input frames → lower state sequence → upper state sequence → readout](../diagrams/29_deep_rnn.svg)

### 4. The Math (Normal Form & Core Equations)

| Symbol | Meaning and shape |
|---|---|
| $h_t^l$ | state at layer l and time t |
| $W_l,U_l$ | vertical and temporal maps |
| $g_t^l,e_t^l$ | preactivation gradient and direct loss gradient in the state |
| $a_t^l,b_l$ | preactivation and layer bias |
| $f$ | state activation |

$$
h_t^l=f(W_l h_t^{l-1}+U_l h_{t-1}^l+b_l)\tag{1}
$$

Set the bottom inputs to the observations. The current state contributes to two successors, its next time step and the next layer at the same time.

$$
g_t^l=f'(a_t^l)\odot(e_t^l+U_l^\top g_{t+1}^l+W_{l+1}^\top g_t^{l+1})\tag{2}
$$

Here $a$ is the affine preactivation. The head contribution $e_t^l$ is zero wherever no loss reads the state directly. At a terminal state it supplies the starting signal for the reverse pass. Terms outside the grid vanish.

**Key assumptions.** The path calculation assumes a rectangular layer–time grid with edges only from the previous layer and previous step.

#### Worked example

Find entry $(1,1)$ of **Contributions** by pairing the first row of **Two incoming maps** with the first column of **Lower and previous**. Predict the output shape first.

![Two incoming maps times Lower and previous gives Contributions.](../diagrams/matrix/29_deep_rnn.svg)

$$
\begin{bmatrix}1&1/2\\0&1\end{bmatrix}\quad\times\quad\begin{bmatrix}2\\4\end{bmatrix}=\begin{bmatrix}4\\4\end{bmatrix}\tag{3}
$$

The first entry is $(1)(2) + (1/2)(4)=4$. The two entries show how a current lower feature and an earlier feature can jointly affect an upper representation.

### 5. Key Hyperparameters & Trade-offs

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Layer count | transformation depth | weak hierarchy | long gradient paths |

**Strength.** Combines temporal and representational depth.

**Limitation.** Later times remain sequential.

**Time and space.** For length $T$, depth $L$ and common hidden width $h$ with input width $d$, work is $O(Tdh+TLh^2)$ with $O(TLh)$ training activations.

### 6. Practical Checks & Companion Notebook

**Experiment.** Count paths by dynamic programming and compare with binomial coefficients. Then include attenuation along every edge.

**Sanity check.** More paths need not produce a larger signal when each transition shrinks it.

[Open the problem set](../notebooks/29_deep_rnn.ipynb)

### 7. Interview / Exam One-Liners & Connections

**Self-test.** How many directed paths span two layers and three times from the first state?

<details>
<summary>Worked argument</summary>

One vertical and two temporal moves can be ordered in three ways. In general choose $L-1$ vertical moves among $T+L-2$ positions. The gradient sums products over all paths, with possible cancellation.

</details>

**Related topics.** [Vanilla RNN](../notes/24_rnn.md) · [Residual Connections](../notes/10_residual_connections.md)
