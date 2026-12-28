# 06.3i · Differentiable Neural Computers

[Module](../README.md) · [Notation](../REVISION.md#notation) · [Study note](../notes/32_differentiable_neural_computer.md) · [Full lecture](../lectures/32_differentiable_neural_computer.md) · [Problem set](../notebooks/32_differentiable_neural_computer.ipynb)

### 1. The Big Picture (What & Why)

**How can memory follow the order of writes across nonadjacent slots?**

If an itinerary is stored in slots three, one and two, consecutive memory addresses no longer tell us the route.

A differentiable neural computer tracks memory usage and temporal links in addition to content matches.

### 2. How It Works (Intuition & Algorithm)

Record where the last write occurred. Use the next address to connect successive writes, then follow those links forward or backward from a read address.

~~~text
allocate slot
   |
   +--> write record
   |
   +--> update time links
   |
   +--> traverse records
~~~

### 3. Visual / Diagram

![allocate slot → write record → update time links → traverse records](../diagrams/32_differentiable_neural_computer.svg)

### 4. The Math (Normal Form & Core Equations)

| Symbol | Meaning and shape |
|---|---|
| $w_t$ | N nonnegative write weights |
| $p_t$ | precedence vector |
| $L_t$ | N by N temporal links |
| $r$ | current nonnegative read weights, possibly summing to less than one |
| $i,j$ | newer and older slot indices for an off-diagonal link |

$$
p_t=(1-\mathbf1^\top w_t)p_{t-1}+w_t\tag{1}
$$

A write can use a free slot selected from usage estimates or a content-matched slot. For different slots $i,j$ the edge from $j$ to $i$ is refreshed when $i$ follows $j$. Keep the diagonal zero.

$$
L_t[i,j]=(1-w_t[i]-w_t[j])L_{t-1}[i,j]+w_t[i]p_{t-1}[j]\tag{2}
$$

The old links incident on a fully overwritten slot disappear. Forward traversal is $L_t r$ and backward traversal is $L_t^\top r$. A controller learns a mixture of these directions and content addressing.

**Key assumptions.** The link equation is for distinct slots and a write whose total mass is at most one. The diagonal stays zero.

#### Worked example

Find entry $(1,1)$ of **Next address** by pairing the first row of **Temporal links** with the first column of **Current address**. Predict the output shape first.

![Temporal links times Current address gives Next address.](../diagrams/matrix/32_differentiable_neural_computer.svg)

$$
\begin{bmatrix}0&0&1\\1&0&0\\0&0&0\end{bmatrix}\quad\times\quad\begin{bmatrix}0\\0\\1\end{bmatrix}=\begin{bmatrix}1\\0\\0\end{bmatrix}\tag{3}
$$

The first entry is $(0)(0) + (0)(0) + (1)(1)=1$. From slot three the first step selects slot one. A second step reaches slot two. Its successor has zero mass.

### 5. Key Hyperparameters & Trade-offs

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Slot count | number of retained items | overwrites | quadratic link cost |

**Strength.** Combines order and content access.

**Limitation.** Dense link updates can dominate memory.

**Time and space.** For slot width $d$, memory and traversal work per step are $O(Nd+N^2)$ for a fixed number of heads.

### 6. Practical Checks & Companion Notebook

**Experiment.** Rebuild the temporal matrix for writes in order three, one, two. Walk forward until the links end.

**Sanity check.** The activity should disappear after the final successor. Indexing in the implementation begins at zero.

[Open the problem set](../notebooks/32_differentiable_neural_computer.ipynb)

### 7. Interview / Exam One-Liners & Connections

**Self-test.** Why does a link matrix need a different interpretation from a stochastic transition matrix?

<details>
<summary>Worked argument</summary>

The last written slot may have no successor, giving a zero column. Traversal can lose mass. Renormalizing blindly can invent a successor or divide by zero.

</details>

**Related topics.** [Neural Turing Machines](../notes/31_neural_turing_machine.md) · [Temporal Graph Networks](../notes/51_temporal_graphs.md)
