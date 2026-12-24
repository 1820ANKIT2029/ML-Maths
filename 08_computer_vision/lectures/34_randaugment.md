# 08.3f · RandAugment

[Module](../README.md) · [Notation](../REVISION.md#notation) · [Note](../notes/34_randaugment.md) · [Lecture](../lectures/34_randaugment.md) · [Notebook](../notebooks/34_randaugment.ipynb)

**Syllabus coverage.** RandAugment

## 1. How can we control a large augmentation space with just two settings?

RandAugment samples operations from a library, applying a chosen number sequentially at a shared magnitude level. Each operation interprets that level in its own units. Searching fewer settings makes validation more manageable.

![Sample two operations → Rotate then shift → Shift then rotate](../diagrams/34_randaugment.svg)

Fix the number and magnitude of operations. Draw a fresh sequence for each training image, apply it in order and compare policies with the same training budget and validation split.

## 2. From the model to the equation

| Symbol | Meaning and shape |
|---|---|
| $N$ | operations per image |
| $M$ | shared magnitude |
| $K$ | library size |
| $T_j$ | transformation j |
| $H_j$ | matrix for a geometric operation |
| $p$ | homogeneous point |
| $x,x'$ | input image and transformed view |
| $i_j$ | sampled operation index at step j |
| $D$ | number of distinct operations drawn |

$$
x'=T_{i_N}^{(M)}\circ\cdots\circ T_{i_1}^{(M)}(x),\qquad p'=H_{i_N}\cdots H_{i_1}p\tag{1}
$$

The matrix form applies to the geometric subset. Order matters because rotation followed by translation generally differs from the reverse. Assuming independent uniform selection with replacement, the chance of missing one specific operation in one draw is $1-1/K$.

$$
\Pr(\text{selected at least once})=1-(1-1/K)^N,\qquad E[D]=K[1-(1-1/K)^N]\tag{2}
$$

Sum the inclusion indicators over the library to obtain the expected distinct count $D$. Choose settings using a validation metric after training. These probabilities describe one sampling convention, so specify whether repeats are allowed.

## 3. A worked example

Use **Translation** as the left matrix and **Quarter turn** as the right. Predict the shape of **Combined transform** and compute the top-left entry.

![Translation times Quarter turn gives Combined transform](../diagrams/matrix/34_randaugment.svg)

$$
\begin{bmatrix}1&0&2\\0&1&0\\0&0&1\end{bmatrix}\quad\times\quad\begin{bmatrix}0&-1&0\\1&0&0\\0&0&1\end{bmatrix}=\begin{bmatrix}0&-1&2\\1&0&0\\0&0&1\end{bmatrix}\tag{3}
$$

The first entry is $(1)(0) + (0)(1) + (2)(0)=0$. Applying the combined transform to the origin yields $(2,0)$. Reversing the operations yields $(0,2)$. Sample the annotation transform in the same order as the image transform.

## 4. What is the chance of a repeat for two operations?

After the first choice exactly one of $K$ choices repeats it. Under sampling with replacement the chance is $1/K$. Increasing the number of operations eventually gives diminishing diversity.

### How quickly do unused operations disappear?

For a library of four choices and three independent draws, a particular operation remains unused with probability $(3/4)^3=27/64$. The expected number of distinct operations is $4(1-27/64)=37/16$, about 2.31.

## 5. Modeling choices and cost

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Operation count | composition depth | limited diversity | unrecognizable images |

**Strength.** A small search space avoids choosing separate weights for every chain.

**Assumptions and limitations.** A common magnitude need not imply equal perceptual strength. Calibrate each operation's range.

**Time and space.** For $p$ pixels, $N$ sequential full-image transforms cost $O(Np)$ and $O(p)$ reusable space.

## 6. Experiment

Simulate repeated draws from a library and compare the mean distinct count to the indicator derivation.

<details>
<summary>Interpret the diagnostic</summary>

The measured count should approach the analytic expectation and never exceed the library size.

</details>

## 7. Problem set

1. What is the chance of a repeat for two operations?
2. Use **Translation** as the left matrix and **Quarter turn** as the right. Predict the shape of **Combined transform** and compute the top-left entry.
3. Simulate repeated draws from a library and compare the mean distinct count to the indicator derivation.

[Open the problem set](../notebooks/34_randaugment.ipynb) · [AugMix](../notes/33_augmix.md) · [AutoAugment](../notes/35_autoaugment.md)

Further reading · [RandAugment](https://arxiv.org/abs/1909.13719)
