# 08.2f · NeRF and Instant-NGP

[Module](../README.md) · [Notation](../REVISION.md#notation) · [Note](../notes/23_nerf.md) · [Lecture](../lectures/23_nerf.md) · [Notebook](../notebooks/23_nerf.ipynb)

**Syllabus coverage.** NeRF & Instant-NGP

## 1. How does a neural network render a camera view it has never seen?

A neural radiance field (NeRF) maps a 3D position and viewing direction to density and color. To render one pixel, sample a ray and combine the contributions of points that remain visible behind earlier samples.

![Samples along a ray → Half opacity at every step → Background transmittance](../diagrams/23_nerf.svg)

Construct one camera ray per pixel. Evaluate color and density at ordered positions along it. Multiply each contribution by the light that survived the preceding intervals and supervise the final sum with a known view.

## 2. From the model to the equation

| Symbol | Meaning and shape |
|---|---|
| $o,d$ | camera origin and unit ray direction |
| $t_i,\delta_i$ | sample distance and interval length |
| $\sigma_i$ | nonnegative density |
| $C$ | n by 3 sample colors |
| $T_i$ | transmittance before interval i |
| $b$ | background RGB column |
| $x_i$ | sample position along the ray |
| $\alpha_i,w_i$ | interval opacity and visible contribution |
| $\hat c,c_r$ | rendered color and measured color for ray r |
| $R$ | number of training rays |

$$
x_i=o+t_i d,\quad \alpha_i=1-e^{-\sigma_i\delta_i},\quad T_i=\prod_{j<i}(1-\alpha_j)\tag{1}
$$

Within interval $i$, assume the density $\sigma_i$ and RGB column $c_i$ are constant. A distance $s$ into that interval the surviving fraction solves $dT/ds=-\sigma_i T$ with initial value $T_i$. Thus $T(s)=T_i e^{-\sigma_i s}$. Integrating the interval's color gives

$$
\int_0^{\delta_i} T_i e^{-\sigma_i s}\sigma_i c_i\,ds
=T_i(1-e^{-\sigma_i\delta_i})c_i=(T_i-T_{i+1})c_i.
$$

The visible weight is therefore $w_i=T_i\alpha_i$. Zero density gives zero weight. A high density behind a nearly opaque surface can still have a very small weight.

$$
\hat c=C^\top w+T_{n+1}b,\qquad L=\frac1R\sum_{r=1}^R\|\hat c_r-c_r\|_2^2\tag{2}
$$

Minimize the color discrepancy across $R$ training rays with observed colors $c_r$. Instant-NGP interpolates learned features from multiple hash-grid resolutions and uses a compact network. This changes feature lookup and training cost while retaining the compositing calculation.

## 3. A worked example

Three consecutive intervals each have opacity $1/2$. How much of the final color can still come from the background? The diagram uses pure red, green and blue over black so each visible weight can be read directly from one channel.

![Color transpose times Ray weights gives Pixel RGB](../diagrams/matrix/23_nerf.svg)

$$
T=(1,1/2,1/4,1/8)^\top,\qquad
w=(1/2,1/4,1/8)^\top.\tag{3}
$$

Keep the geometry fixed. Now mix two channels in each interval and set a gray background $b=(1/2,1/2,1/2)^\top$. Read **columns** of $C^\top$ as colors ordered from front to back.

$$
\hat c=
\begin{bmatrix}
1&0&1/2\\
1/2&1&0\\
0&1/2&1
\end{bmatrix}
\begin{bmatrix}1/2\\1/4\\1/8\end{bmatrix}
+\frac18\begin{bmatrix}1/2\\1/2\\1/2\end{bmatrix}
=\begin{bmatrix}10/16\\9/16\\5/16\end{bmatrix}.
$$

For example, green receives $1/4$ from the front layer, $1/4$ from the middle and $1/16$ from the background. The rear layer contributes no green even though its opacity is positive.

## 4. Why is brightness bounded when all colors are in range?

Since $T_1=1$, summing the telescoping weights gives $1-T_{n+1}$. Including the background yields a convex combination of colors in range.

### Why should changing sample spacing change opacity?

Split a constant-density interval of length $\delta$ into lengths $s$ and $\delta-s$. Write $a=e^{-\sigma s}$ and $u=e^{-\sigma(\delta-s)}$ for their transmission fractions. Their product is $au=e^{-\sigma\delta}$. If both pieces have the original color $c$ and the incoming transmittance is $T$, the combined contribution is

$$
T(1-a)c+Ta(1-u)c=T(1-au)c.
$$

Both the emitted color and the light available to later layers are unchanged. For the middle layer above, equal halves need opacity $1-1/\sqrt2$ each. Reusing $1/2$ for both halves would give a joint opacity of $3/4$, blocking too much of the rear layer. If color changes within the interval, constant density alone preserves transmission but does not guarantee identical RGB.

### When does a density receive no color gradient?

Let $B_i$ be the composited color of everything behind interval $i$ given unit incoming transmittance there. Hold the other samples, positions and colors fixed. The part of the pixel that depends on $\sigma_i$ is $T_i[(1-e^{-\sigma_i\delta_i})c_i+e^{-\sigma_i\delta_i}B_i]$. Hence

$$
\frac{\partial\hat c}{\partial\sigma_i}
=T_i\delta_i e^{-\sigma_i\delta_i}(c_i-B_i).
$$

If the interval has the same color as what lies behind it, this ray supplies no information about its density through color. Occlusion and saturation can also shrink the gradient. This derivative is with respect to one sample value. Shared network parameters can change several samples at once.

## 5. Modeling choices and cost

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Samples per ray | depth resolution | thin surfaces missed | slow rendering |

**Strength.** The same scene representation produces many views.

**Assumptions and limitations.** Accurate camera calibration and sufficiently diverse views matter. Moving objects violate a static field assumption.

**Time and space.** For $R$ rays and $n$ samples of network cost $F$, work is $O(RnF)$. Storing sample colors and densities takes $O(Rn)$ memory.

## 6. Experiment

Increase the opacity of three colored layers and track contributions including the remaining background transmittance.

<details>
<summary>Interpret the diagnostic</summary>

All four weights must sum to one. The front color dominates as opacity approaches one.

</details>

## 7. Problem set

1. Exchange the first and last colors of the mixed example. Predict the sign of each channel change before recomputing RGB. Does the remaining background fraction change?
2. Split the middle interval in the ratio $1:3$. Check that the resulting pixel matches the original. Repeat with a different color in the second piece and identify which equality breaks.
3. Implement a central difference check of the middle density derivative. Choose a background and rear color that make this derivative zero, then vary the front density. Explain how you would distinguish a color match from occlusion.

[Open the problem set](../notebooks/23_nerf.ipynb) · [3D Reconstruction and SLAM](../notes/11_reconstruction_slam.md) · [3D Gaussian Splatting](../notes/24_gaussian_splatting.md)

Further reading · [NeRF](https://arxiv.org/abs/2003.08934) · [Instant-NGP](https://arxiv.org/abs/2201.05989)
