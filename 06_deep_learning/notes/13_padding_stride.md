# 06.2c · Padding & Stride

[Module](../README.md) · [Notation](../REVISION.md#notation) · [Study note](../notes/13_padding_stride.md) · [Full lecture](../lectures/13_padding_stride.md) · [Problem set](../notebooks/13_padding_stride.ipynb)

### 1. The Big Picture (What & Why)

**How many windows fit along an image boundary?**

A three-pixel filter over five pixels can start three times without padding. Moving it two pixels per step skips a possible start.

Padding extends the domain. Stride selects the spacing between output locations.

### 2. How It Works (Intuition & Algorithm)

Lay out the padded signal, mark the first and last tap of each window and count how many complete windows fit.

~~~text
input
   |
   +--> pad edges
   |
   +--> move by stride
   |
   +--> count windows
~~~

### 3. Visual / Diagram

![input → pad edges → move by stride → count windows](../diagrams/13_padding_stride.svg)

### 4. The Math (Normal Form & Core Equations)

| Symbol | Meaning and shape |
|---|---|
| $n$ | input length |
| $p$ | padding on each side |
| $k$ | tap count |
| $d$ | dilation |
| $s$ | stride |
| $w$ | filter column |
| $P$ | L by k patch matrix |
| $L,y$ | output length and filtered signal |

$$
P_{ij}=x^{\rm pad}_{is+jd},\qquad y=Pw\tag{1}
$$

Index from zero. The last tap of window $i$ must satisfy $is+d(k-1)\le n+2p-1$. Solve this integer inequality for the largest possible start index.

$$
L=1+\left\lfloor\frac{n+2p-d(k-1)-1}{s}\right\rfloor\tag{2}
$$

This counts full windows when the effective kernel fits. Apply independently along each spatial dimension. At stride one an odd effective width permits symmetric same-size padding.

**Key assumptions.** Use integer strides and dilation of at least one. The effective kernel must fit the padded signal for a nonempty output.

#### Worked example

Find entry $(1,1)$ of **Outputs** by pairing the first row of **Stride two patches** with the first column of **Kernel**. Predict the output shape first.

![Stride two patches times Kernel gives Outputs.](../diagrams/matrix/13_padding_stride.svg)

$$
\begin{bmatrix}0&1&2\\2&3&4\\4&5&0\end{bmatrix}\quad\times\quad\begin{bmatrix}1\\0\\-1\end{bmatrix}=\begin{bmatrix}-2\\-2\\4\end{bmatrix}\tag{3}
$$

The first entry is $(0)(1) + (1)(0) + (2)(-1)=-2$. One zero at each edge gives three outputs −2, −2 and 4. The last response reflects the artificial jump to zero.

### 5. Key Hyperparameters & Trade-offs

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Stride | sampling interval | large maps | aliasing |

**Strength.** Subsampling reduces later work.

**Limitation.** A one-pixel shift can change all strided outputs.

**Time and space.** One filter uses $O(Lk)$ work and $O(L)$ output memory in one dimension.

### 6. Practical Checks & Companion Notebook

**Experiment.** Enumerate valid windows for several strides. Verify the floor formula with and without padding.

**Sanity check.** Count only complete windows. Boundary assumptions can change results even when the central responses agree.

[Open the problem set](../notebooks/13_padding_stride.ipynb)

### 7. Interview / Exam One-Liners & Connections

**Self-test.** When is asymmetric padding needed to preserve length at stride one?

<details>
<summary>Worked argument</summary>

Total padding must equal $d(k-1)$. If odd, no equal integer split exists. Which side gets the extra element determines the alignment.

</details>

**Related topics.** [Convolutional Neural Networks](../notes/11_cnn.md) · [Pooling Layers](../notes/14_pooling.md)
