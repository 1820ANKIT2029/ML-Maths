# 08.3b · Colour Jitter, Grayscale and Solarization

[Module](../README.md) · [Notation](../REVISION.md#notation) · [Note](../notes/30_colour_augmentation.md) · [Lecture](../lectures/30_colour_augmentation.md) · [Notebook](../notebooks/30_colour_augmentation.ipynb)

**Syllabus coverage.** Colour Jitter / Grayscale / Solarize

## 1. When should a color change preserve a visual label?

Photometric augmentation alters appearance while leaving coordinates fixed. Lighting changes may preserve object shape, but changing a traffic signal's color can change its class. Select color variation according to the task.

![Three color channels → Gray from weighted channels → Threshold inversion](../diagrams/30_colour_augmentation.svg)

Choose a physically plausible color change. Apply it to every pixel in the declared intensity range, clip when necessary and check whether the label remains recoverable.

## 2. From the model to the equation

| Symbol | Meaning and shape |
|---|---|
| $X$ | N RGB rows in the unit interval |
| $w$ | three grayscale weights summing to one |
| $g$ | N grayscale values |
| $s$ | saturation factor |
| $G$ | replicated grayscale rows |
| $Y_s$ | adjusted RGB rows before clipping |
| $J,S_\tau$ | brightness–contrast transform and solarization with cutoff tau |

$$
g=Xw,\quad G=g\mathbf1^\top,\qquad Y_s=G+s(X-G)\tag{1}
$$

At $s=0$ every channel equals its grayscale value. At $s=1$ the original returns. Since $Gw=g$, multiplication by $w$ shows grayscale is preserved before clipping. Let $b$ be a brightness offset, $a$ a contrast multiplier and $\mu$ a fixed center.

$$
J(x)=\operatorname{clip}(a(x-\mu)+\mu+b,0,1),\qquad S_\tau(x)=\begin{cases}x&x<\tau\\1-x&x\ge\tau\end{cases}\tag{2}
$$

The first transformation is a simple contrast and brightness example. Solarization inverts intensities at or above threshold $\tau$. Color jitter can also include hue rotation. State the color representation first. A weighted sum on encoded RGB approximates luma and differs from physical luminance.

## 3. A worked example

Use **RGB samples** as the left matrix and **Example weights** as the right. Predict the shape of **Gray values** and compute the top-left entry.

![RGB samples times Example weights gives Gray values](../diagrams/matrix/30_colour_augmentation.svg)

$$
\begin{bmatrix}1&0&0\\0&1&0\\0&0&1\end{bmatrix}\quad\times\quad\begin{bmatrix}3/10\\3/5\\1/10\end{bmatrix}=\begin{bmatrix}3/10\\3/5\\1/10\end{bmatrix}\tag{3}
$$

The first entry is $(1)(3/10) + (0)(3/5) + (0)(1/10)=3/10$. These deliberately rounded weights assign green twice the gray value of red. All weights are positive and sum to one, so a neutral gray input remains unchanged.

## 4. Do brightness and contrast commute?

Contrast around zero followed by adding $b$ gives $ax+b$. Reversing the order gives $ax+ab$. Subtracting the first result from the second gives $(a-1)b$ before clipping. A common final clip can only reduce or preserve the absolute difference because projection onto $[0,1]$ has slope zero or one on each linear piece. Clipping between operations changes the calculation.

### Can we recover the RGB image from its grayscale values?

For weights $(0.3,0.6,0.1)$ the color change $(0.2,-0.1,0)$ has zero dot product with the weight vector. Adding this change to neutral gray leaves grayscale unchanged. A whole plane of RGB values can share one gray result.

## 5. Modeling choices and cost

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Jitter magnitude | color variation | lighting sensitivity | class signal erased |

**Strength.** Coordinates stay aligned with masks.

**Assumptions and limitations.** Color may encode the target. Inspect clipping and avoid applying unit-range formulas to standardized inputs.

**Time and space.** A fixed sequence of channel operations takes $O(N)$ time and image storage.

## 6. Experiment

Build a synthetic RGB stripe image, compare grayscale and solarization and measure clipped pixels as saturation rises.

<details>
<summary>Interpret the diagnostic</summary>

The input is recovered at saturation one. The solarization rule flips high values and leaves low ones unchanged.

</details>

## 7. Problem set

1. Do brightness and contrast commute?
2. Use **RGB samples** as the left matrix and **Example weights** as the right. Predict the shape of **Gray values** and compute the top-left entry.
3. Build a synthetic RGB stripe image, compare grayscale and solarization and measure clipped pixels as saturation rises.

[Open the problem set](../notebooks/30_colour_augmentation.ipynb) · [Geometric Augmentation](../notes/29_geometric_augmentation.md) · [AugMix](../notes/33_augmix.md)

Further reading · [SimCLR](https://arxiv.org/abs/2002.05709)
