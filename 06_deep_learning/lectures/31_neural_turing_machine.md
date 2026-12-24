# 06.3h · Neural Turing Machines

[Module](../README.md) · [Notation](../REVISION.md#notation) · [Study note](../notes/31_neural_turing_machine.md) · [Full lecture](../lectures/31_neural_turing_machine.md) · [Problem set](../notebooks/31_neural_turing_machine.ipynb)

**Syllabus coverage.** Neural Turing Machines (NTM)

## 1. Can a network read and write memory with gradients?

A controller must copy a long list later. Compressing every item into one recurrent state can overwrite early entries.

A Neural Turing Machine couples a learned controller to an external array addressed with continuous weights.

![controller → soft address → erase and add → weighted read](../diagrams/31_neural_turing_machine.svg)

## 2. Mathematical formulation

Select memory rows softly. Erase part of their old content, add new values and retrieve a weighted average of the resulting rows.

| Symbol | Meaning and shape |
|---|---|
| $M$ | N slots by d features |
| $w,r$ | write and read distributions |
| $e,a$ | erase and add vectors |
| $M',u$ | updated memory and retrieved column |

$$
M'=M\odot(\mathbf1\mathbf1^\top-we^\top)+wa^\top\tag{1}
$$

Content addressing compares a key with each memory row and normalizes similarities. Location addressing can interpolate with the prior address, shift it and sharpen it. Each erase coefficient lies in the unit interval.

$$
u=(M')^\top r\tag{2}
$$

The read vector $u$ is a convex combination. A gradient $g$ arriving at $u$ contributes $rg^\top$ to the memory gradient, spreading credit across the same slots that supplied the read.

**Key assumptions.** The standard erase–add rule uses nonnegative addresses and erase entries between zero and one. Reset memory across unrelated examples.

## 3. A worked example

Find entry $(1,1)$ of **Read vector** by pairing the first row of **Read weights** with the first column of **Memory**. Predict the output shape first.

![Read weights times Memory gives Read vector.](../diagrams/matrix/31_neural_turing_machine.svg)

$$
\begin{bmatrix}3/4&1/4\end{bmatrix}\quad\times\quad\begin{bmatrix}1&0\\0&2\end{bmatrix}=\begin{bmatrix}3/4&1/2\end{bmatrix}\tag{3}
$$

The first entry is $(3/4)(1) + (1/4)(0)=3/4$. The result is $(.75,.5)$. It contains parts of two stored items. This interpolation may be undesirable for exact symbolic copying.

## 4. When does a write replace a slot exactly?

Set a one-hot write weight on that slot and all erase components to one. Its existing row vanishes and the new vector replaces it. Other rows have coefficient one on their old contents and zero on the addition.

### What does a soft write do to a later read?

Keep the read distribution $r$ fixed and expand $u=(M')^\top r$.

$$
u=M^\top r-e\odot[M^\top(w\odot r)]+(w^\top r)a.\tag{4}
$$

The erase term depends on old contents. The added vector is weighted by the overlap of the write and read addresses. Disjoint addresses eliminate both changes.

## 5. Design choices and computational cost

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Address sharpness | concentration on one slot | blended reads | saturated gradients |

**Strength.** Explicit memory can grow beyond controller width.

**Limitation.** Diffuse writes interfere with nearby records.

**Time and space.** A dense content read or write costs $O(Nd)$ time and memory.

## 6. Experiment

Write the same item with different address temperatures. Measure both retrieval error and disturbance to the other slot.

<details>
<summary>Interpret the result</summary>

A sharp address reduces interference in this example. It cannot correct an inaccurate key.

</details>

## 7. Problem set

1. When does a write replace a slot exactly?
2. Find entry $(1,1)$ of **Read vector** by pairing the first row of **Read weights** with the first column of **Memory**. Predict the output shape first.
3. Write the same item with different address temperatures. Measure both retrieval error and disturbance to the other slot.

[Work through the calculations](../notebooks/31_neural_turing_machine.ipynb) · [Differentiable Neural Computers](../notes/32_differentiable_neural_computer.md) · [Attention Mechanisms](../notes/33_attention.md)

Further reading · [Research paper · arXiv 1410.5401](https://arxiv.org/abs/1410.5401)
