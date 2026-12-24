# 06.9c · Data Augmentation

[Module](../README.md) · [Notation](../REVISION.md#notation) · [Study note](../notes/61_augmentation.md) · [Full lecture](../lectures/61_augmentation.md) · [Problem set](../notebooks/61_augmentation.ipynb)

### 1. The Big Picture (What & Why)

**When is a transformed training example still correctly labeled?**

Rotating a picture of a cup may preserve its identity. Rotating a handwritten 6 can change the intended label.

Data augmentation trains on transformed examples to encourage a chosen invariance or a corresponding transformation of outputs.

### 2. How It Works (Intuition & Algorithm)

Split original examples first. For each training view, transform its labels consistently with the geometry and keep related views together.

~~~text
split original cases
   |
   +--> sample transform
   |
   +--> adjust target
   |
   +--> train on views
~~~

### 3. Visual / Diagram

![split original cases → sample transform → adjust target → train on views](../diagrams/61_augmentation.svg)

### 4. The Math (Normal Form & Core Equations)

| Symbol | Meaning and shape |
|---|---|
| $x_i,y_i$ | input and target |
| $T$ | random transformation |
| $S_T$ | target transformation |
| $f$ | predictor |
| $P$ | spatial permutation shared by input and dense label rows |
| $\ell$ | per-example loss |

$$
L=\frac1n\sum_i E_T[\ell(f(Tx_i),S_T y_i)]\tag{1}
$$

For invariant classification $S_T$ is the identity. For segmentation apply the same geometric transform to the mask. Split related originals first so that transformed siblings stay in one partition.

$$
X'=PX,\quad Y'=PY,\quad P^\top P=I\tag{2}
$$

A pixel permutation $P$ applied to both image and mask preserves their alignment. Orthogonality preserves Euclidean distances. Interpolated rotations are more complicated and categorical masks require suitable resampling.

**Key assumptions.** A transformed example must still have a valid target. Choose transformations that preserve the task or transform the annotation with the input.

#### Worked example

Find entry $(1,1)$ of **Aligned flip** by pairing the first row of **Flip** with the first column of **Pixel and mask**. Predict the output shape first.

![Flip times Pixel and mask gives Aligned flip.](../diagrams/matrix/61_augmentation.svg)

$$
\begin{bmatrix}0&0&1\\0&1&0\\1&0&0\end{bmatrix}\quad\times\quad\begin{bmatrix}2&1\\4&0\\8&0\end{bmatrix}=\begin{bmatrix}8&0\\4&0\\2&1\end{bmatrix}\tag{3}
$$

The first entry is $(0)(2) + (0)(4) + (1)(8)=8$. The positive mask follows pixel 2 to the last position. Flipping just the input would teach an inconsistent localization rule.

### 5. Key Hyperparameters & Trade-offs

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Transform magnitude | variation introduced | little invariance | semantic damage |

**Strength.** Training can encode domain knowledge.

**Limitation.** Incorrect transformations produce systematic label noise.

**Time and space.** A pixelwise transform costs $O(HWC)$ per image. On-the-fly sampling avoids storing copies.

### 6. Practical Checks & Companion Notebook

**Experiment.** Train a classifier on synthetic left-right features where the target is symmetric. Compare validation scores on swapped inputs with and without training-only flips.

**Sanity check.** The synthetic training set places signal mainly on one side. The label rule is unchanged under swapping.

[Open the problem set](../notebooks/61_augmentation.ipynb)

### 7. Interview / Exam One-Liners & Connections

**Self-test.** Why do many views not create independent test examples?

<details>
<summary>Worked argument</summary>

All views share their original object's identity and nuisance factors. Sampling across views can leak that identity. Estimate uncertainty across independent source objects instead.

</details>

**Related topics.** [Mixup and CutMix](../notes/64_mixup_cutmix.md) · [Early Stopping](../notes/60_early_stopping.md)
