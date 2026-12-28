# 08.3e · AugMix

[Module](../README.md) · [Notation](../REVISION.md#notation) · [Note](../notes/33_augmix.md) · [Lecture](../lectures/33_augmix.md) · [Notebook](../notebooks/33_augmix.ipynb)

### 1. The Big Picture (What & Why)

**How can a model learn stability across several kinds of image corruption?**

AugMix constructs multiple randomly transformed views, mixes their pixel values and blends the mixture with the original image. A consistency objective can encourage similar predictions for the original and independently augmented views.

### 2. How It Works (Intuition & Algorithm)

~~~text
sample transform chains
   |
   +--> weighted image mixture
   |
   +--> blend original
   |
   +--> compare predictions
~~~

Sample independent sequences of mild transforms, mix their results and blend with the original. Compare predictions from two fresh mixtures and the unchanged input while preserving the original supervised target.

### 3. Visual / Diagram

![One original view → Two transform branches → Weighted mixture](../diagrams/33_augmix.svg)

### 4. The Math (Normal Form & Core Equations)

| Symbol | Meaning and shape |
|---|---|
| $x$ | p original pixel values |
| $A$ | p by k transformed image columns |
| $w$ | k nonnegative weights summing to one |
| $m$ | mixture fraction |
| $P$ | three rows of class probabilities |
| $p_i,\bar p$ | one prediction and the mean over three views |
| $y,\lambda$ | true class target and consistency strength |

$$
x'=(1-m)x+mAw,\qquad \bar p=P^\top\mathbf1/3\tag{1}
$$

The transform weights can come from a Dirichlet distribution and $m$ from a beta distribution. Let the rows of $P$ describe the original and two independent augmentations. Compare each prediction with their shared mean using Jensen–Shannon divergence.

$$
L=-y^\top\log p_0+\frac{\lambda}{3}\sum_{i=0}^{2}D_{\rm KL}(p_i\Vert\bar p)\tag{2}
$$

The supervised term anchors the true label $y$. Expand the average KL term as $\tfrac13\sum_{ij}p_{ij}\log p_{ij}-\sum_j\bar p_j\log\bar p_j=H(\bar p)-\tfrac13\sum_i H(p_i)$, with zero-mass terms taken as zero. Strict concavity of entropy gives equality to zero exactly when all three distributions coincide. For $\lambda>0$ this also characterizes zero weighted penalty. At $\lambda=0$ the penalty vanishes for every prediction. Agreement alone would allow constant predictions.

#### Worked example

Use **Branch pixels** as the left matrix and **Branch weights** as the right. Predict the shape of **Mixture** and compute the top-left entry.

![Branch pixels times Branch weights gives Mixture](../diagrams/matrix/33_augmix.svg)

$$
\begin{bmatrix}0&1\\1&0\\1/2&1/2\end{bmatrix}\quad\times\quad\begin{bmatrix}1/4\\3/4\end{bmatrix}=\begin{bmatrix}3/4\\1/4\\1/2\end{bmatrix}\tag{3}
$$

The first entry is $(0)(1/4) + (1)(3/4)=3/4$. The branch average is $(0.75,0.25,0.5)$. Blending it halfway with a uniform 0.5 image gives $(0.625,0.375,0.5)$.

### 5. Key Hyperparameters & Trade-offs

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Consistency weight | pressure for agreement | unstable predictions | suppressed distinctions |

**Strength.** Several mild transformations can improve corruption robustness.

**Assumptions and limitations.** Use transformations that preserve labels. Track clean accuracy as well as corruption error.

**Time and space.** Mixing $k$ images of $p$ entries costs $O(kp)$ work. Consistency needs three prediction passes in this setup.

### 6. Practical Checks & Companion Notebook

**Experiment.** Separate two augmented prediction vectors symmetrically and verify both formulas for Jensen–Shannon divergence.

**Sanity check.** The average distribution stays fixed, while disagreement increases the consistency penalty.

[Open the problem set](../notebooks/33_augmix.ipynb)

### 7. Interview / Exam One-Liners & Connections

**Is entropy of the mean always larger than mean entropy?**

<details>
<summary>Worked answer</summary>

Concavity of entropy gives $H(\bar p)\ge\sum_iH(p_i)/3$. Their difference is exactly the nonnegative divergence used here. Equal rows attain zero.

</details>

**Related topics.** [Colour Jitter, Grayscale and Solarization](../notes/30_colour_augmentation.md) · [RandAugment](../notes/34_randaugment.md)

Further reading · [AugMix](https://arxiv.org/abs/1912.02781)
