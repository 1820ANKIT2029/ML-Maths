# 06.1j · Residual Connections

[Module](../README.md) · [Notation](../REVISION.md#notation) · [Study note](../notes/10_residual_connections.md) · [Full lecture](../lectures/10_residual_connections.md) · [Problem set](../notebooks/10_residual_connections.ipynb)

### 1. The Big Picture (What & Why)

**Why does an identity shortcut help gradients travel?**

A useful representation may need only a small correction. Reconstructing the whole representation at every layer wastes capacity.

A residual block adds a learned change to a direct route through the network.

### 2. How It Works (Intuition & Algorithm)

Follow the short and long routes separately. Add the two outputs, then send the incoming gradient through both routes and sum the contributions.

~~~text
input x
   |
   +--> residual F and skip
   |
   +--> add aligned tensors
   |
   +--> next block
~~~

### 3. Visual / Diagram

![input x → residual F and skip → add aligned tensors → next block](../diagrams/10_residual_connections.svg)

### 4. The Math (Normal Form & Core Equations)

| Symbol | Meaning and shape |
|---|---|
| $x,y$ | d-vectors |
| $F$ | residual branch |
| $J_F$ | branch Jacobian |
| $g$ | incoming output gradient |
| $J_1,J_2$ | successive branch Jacobians evaluated at their own inputs |

$$
y=x+F(x),\qquad \nabla_x L=(I+J_F)^\top g\tag{1}
$$

The differential $dy=dx+J_Fdx$ contains an identity term. Stacking two blocks multiplies the Jacobians in forward order.

$$
(I+J_2)(I+J_1)=I+J_1+J_2+J_2J_1\tag{2}
$$

There are paths of several effective depths. A learned projection $P$ for a width change replaces the identity with $P$. A nonlinear activation after the addition also changes the direct derivative.

**Key assumptions.** Shortcut addition requires identical tensor shapes or a learned projection. A shortcut alone places no bound on the branch Jacobian.

#### Worked example

Find entry $(1,1)$ of **Output** by pairing the first row of **Block Jacobian** with the first column of **Input**. Predict the output shape first.

![Block Jacobian times Input gives Output.](../diagrams/matrix/10_residual_connections.svg)

$$
\begin{bmatrix}1&1/2\\0&1\end{bmatrix}\quad\times\quad\begin{bmatrix}2\\4\end{bmatrix}=\begin{bmatrix}4\\4\end{bmatrix}\tag{3}
$$

The first entry is $(1)(2) + (1/2)(4)=4$. For a linear residual with only upper-right entry .5, the shortcut preserves the second coordinate and adds 2 to the first.

### 5. Key Hyperparameters & Trade-offs

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Branch scale | correction magnitude | little learning signal | unstable depth |

**Strength.** Supports near-identity solutions.

**Limitation.** Elementwise addition requires aligned shapes.

**Time and space.** The skip adds $O(nd)$ work to a batch of $n$ vectors, with branch cost separate.

### 6. Practical Checks & Companion Notebook

**Experiment.** Compare a scalar stack of plain and residual maps over depth. Include a residual map whose derivative doubles the signal.

**Sanity check.** A shortcut helps in the small-correction regime. A repeated factor above one can still grow exponentially.

[Open the problem set](../notebooks/10_residual_connections.ipynb)

### 7. Interview / Exam One-Liners & Connections

**Self-test.** Do shortcuts guarantee stable gradients?

<details>
<summary>Worked argument</summary>

If $J_F=-I$, the block Jacobian is zero. If $J_F=I$, every block doubles the gradient. A direct route changes the optimization geometry but cannot prevent cancellation or amplification.

</details>

**Related topics.** [Forward Propagation and Backpropagation](../notes/04_backpropagation.md) · [Advanced CNN Architectures](../notes/17_advanced_cnns.md)
