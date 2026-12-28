# 06.3b · Backpropagation Through Time

[Module](../README.md) · [Notation](../REVISION.md#notation) · [Study note](../notes/25_bptt.md) · [Full lecture](../lectures/25_bptt.md) · [Problem set](../notebooks/25_bptt.ipynb)

### 1. The Big Picture (What & Why)

**How can a late error reach a much earlier decision?**

A wrong final prediction may depend on a token seen ten steps earlier. The same recurrent weight participated at each step.

Backpropagation through time unrolls a recurrent network and adds the gradients from every use of each shared weight.

### 2. How It Works (Intuition & Algorithm)

Unroll one copy of the state update per time step. Sweep backward through these copies and add their contributions to the single shared matrix.

~~~text
unroll states
   |
   +--> last loss
   |
   +--> reverse recurrence
   |
   +--> sum weight gradients
~~~

### 3. Visual / Diagram

![unroll states → last loss → reverse recurrence → sum weight gradients](../diagrams/25_bptt.svg)

### 4. The Math (Normal Form & Core Equations)

| Symbol | Meaning and shape |
|---|---|
| $h_t$ | m hidden values |
| $U$ | m by m recurrent weight |
| $a_t$ | preactivation |
| $e_t$ | direct loss gradient in state |
| $\delta_t$ | total preactivation gradient |
| $x_t,W$ | current input and its projection matrix |

$$
a_t=Uh_{t-1}+Wx_t,\quad h_t=\tanh(a_t)\tag{1}
$$

A state affects its own loss and the next preactivation. Add the direct gradient to the future gradient transformed by the transpose. Then multiply by the local tanh derivative.

$$
\delta_t=(e_t+U^\top\delta_{t+1})\odot(1-h_t^{\odot2}),\quad \nabla_U L=\sum_t\delta_t h_{t-1}^\top\tag{2}
$$

Initialize the future term beyond the sequence at zero. Every term is an outer product since each occurrence of $U$ multiplies its own previous state. Truncation detaches earlier states at chunk boundaries.

**Key assumptions.** The displayed gradient includes every use of the recurrent matrix. Truncation detaches earlier states and changes the gradient estimate.

#### Worked example

Find entry $(1,1)$ of **Weight gradient** by pairing the first row of **Error columns** with the first column of **Previous states**. Predict the output shape first.

![Error columns times Previous states gives Weight gradient.](../diagrams/matrix/25_bptt.svg)

$$
\begin{bmatrix}1&-1\\2&0\end{bmatrix}\quad\times\quad\begin{bmatrix}1&2\\3&4\end{bmatrix}=\begin{bmatrix}-2&-2\\2&4\end{bmatrix}\tag{3}
$$

The first entry is $(1)(1) + (-1)(3)=-2$. Opposite time contributions can cancel or reverse the gradient.

### 5. Key Hyperparameters & Trade-offs

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Truncation length | backward reach | biased gradients | activation memory |

**Strength.** Correctly accumulates shared derivatives.

**Limitation.** Long products can underflow or explode.

**Time and space.** For hidden width $m$ and length $T$, recurrent training costs $O(Tm^2)$ and $O(Tm)$ saved states.

### 6. Practical Checks & Companion Notebook

**Experiment.** Implement a scalar backward recursion with a final squared loss. Compare the full gradient with finite differences and truncated versions.

**Sanity check.** Truncation keeps the forward state unchanged while discarding gradient paths. The full calculation should match the numerical derivative.

[Open the problem set](../notebooks/25_bptt.ipynb)

### 7. Interview / Exam One-Liners & Connections

**Self-test.** What can an operator norm bound tell us about long-range influence?

<details>
<summary>Worked argument</summary>

The one-step Jacobian is $J_t=\operatorname{diag}(1-h_t^{\odot2})U$. The diagonal factor has spectral norm at most one. By submultiplicativity, $\|J_t\cdots J_{t-k+1}\|_2\le\prod_{j=t-k+1}^t\|J_j\|_2$. The norm of a product across $k$ steps is at most $\|U\|_2^k$. A norm below one guarantees decay. A norm above one permits growth without guaranteeing it.

</details>

**Related topics.** [Vanilla RNN](../notes/24_rnn.md) · [Gradient Clipping](../notes/66_gradient_clipping.md)
