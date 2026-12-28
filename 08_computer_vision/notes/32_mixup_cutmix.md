# 08.3d · Mixup and CutMix

[Module](../README.md) · [Notation](../REVISION.md#notation) · [Note](../notes/32_mixup_cutmix.md) · [Lecture](../lectures/32_mixup_cutmix.md) · [Notebook](../notebooks/32_mixup_cutmix.ipynb)

### 1. The Big Picture (What & Why)

**How should the target change when an image contains evidence from two classes?**

Mixup blends two training images everywhere. CutMix pastes a rectangular patch from a donor. Both use a soft target describing how much each source contributes under a chosen mixing rule.

### 2. How It Works (Intuition & Algorithm)

~~~text
pair training rows
   |
   +--> blend or paste
   |
   +--> mix labels
   |
   +--> soft cross entropy
~~~

Pair images only after splitting the data. Sample a blend coefficient or a paste region, construct the composite and use the actual retained fraction to combine the class targets.

### 3. Visual / Diagram

![Two source intensities → Mixup: constant blend → CutMix: pasted quarter](../diagrams/32_mixup_cutmix.svg)

### 4. The Math (Normal Form & Core Equations)

| Symbol | Meaning and shape |
|---|---|
| $X,Y$ | image and label rows for n examples |
| $P$ | n by n permutation |
| $I$ | identity |
| $\lambda$ | original-image fraction |
| $M$ | binary spatial keep mask |
| $A$ | n by n mixing operator |
| $\tilde X,\tilde Y$ | mixed image and target rows |
| $y_a,y_b$ | two source class distributions |
| $z,p$ | logits and normalized class scores |

$$
A=\lambda I+(1-\lambda)P,\qquad \tilde X=AX,\quad \tilde Y=AY\tag{1}
$$

Mixup often draws $\lambda$ from a symmetric beta distribution. For CutMix with a common mask use $\tilde X=M\odot X+(1-M)\odot PX$ and recompute $\lambda$ from the actual retained area. Use per-example coefficients when masks differ.

$$
-\tilde y^\top\log p=\lambda(-y_a^\top\log p)+(1-\lambda)(-y_b^\top\log p),\qquad \nabla_z L=p-\tilde y\tag{2}
$$

Here $p=\operatorname{softmax}(z)$ and the two source labels are distributions. Linearity in the targets proves the loss identity. For $0\le\lambda\le1$, $\sum_i\tilde y_i=1$, so the loss is $-\tilde y^\top z+\log\sum_i e^{z_i}$. Differentiating gives $p-\tilde y$. It does not imply the predictions on the two different image constructions coincide. For segmentation apply the spatial mask to label grids.

#### Worked example

Use **Mixing matrix** as the left matrix and **Class labels** as the right. Predict the shape of **Mixed targets** and compute the top-left entry.

![Mixing matrix times Class labels gives Mixed targets](../diagrams/matrix/32_mixup_cutmix.svg)

$$
\begin{bmatrix}3/4&1/4\\1/4&3/4\end{bmatrix}\quad\times\quad\begin{bmatrix}1&0\\0&1\end{bmatrix}=\begin{bmatrix}3/4&1/4\\1/4&3/4\end{bmatrix}\tag{3}
$$

The first entry is $(3/4)(1) + (1/4)(0)=3/4$. The first target is 75 percent class one and 25 percent class two. With an eight by eight image this corresponds to 16 donor pixels under CutMix.

### 5. Key Hyperparameters & Trade-offs

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Beta shape | mixing distribution | almost unchanged examples | nearly equal mixtures |

**Strength.** Soft targets encourage smooth transitions.

**Assumptions and limitations.** Donor area can poorly approximate visible object content. Keep pair sampling inside the training split.

**Time and space.** Mixing $n$ images of $p$ entries and $K$ labels costs $O(n(p+K))$ with indexed partners.

### 6. Practical Checks & Companion Notebook

**Experiment.** Compare a uniform blend and a pasted block of equal mean intensity. Check that mixed-target loss equals the weighted hard-label losses.

**Sanity check.** A pixel profile reveals the different spatial evidence even though both use the same label.

[Open the problem set](../notebooks/32_mixup_cutmix.ipynb)

### 7. Interview / Exam One-Liners & Connections

**How does clipping change the target?**

<details>
<summary>Worked answer</summary>

A requested four by four patch clipped to two by four contributes eight of 64 pixels. The actual donor share is $1/8$ and the recipient share $7/8$, even if the requested ratio was one quarter.

</details>

**Related topics.** [Multi-Label Image Classification](../notes/02_multi_label.md) · [Cutout and Random Erasing](../notes/31_cutout_erasing.md)

Further reading · [Mixup](https://arxiv.org/abs/1710.09412) · [CutMix](https://arxiv.org/abs/1905.04899)
