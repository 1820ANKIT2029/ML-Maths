# Computer vision · Revision guide

[All 38 topics](README.md) · [Deep learning refresher](../06_deep_learning/REVISION.md)

## Notation

A color image has height $H$, width $W$ and $c$ channels. When flattened by rows it becomes a matrix with $N=HW$ rows and $c$ columns. The corresponding pixel at horizontal coordinate $x$ and vertical coordinate $y$ has zero-based row index $yW+x$. An image array accesses the vertical coordinate first. This small distinction matters when drawing boxes, flipping landmarks and aligning masks.

| Symbol | Meaning | Quick check |
|---|---|---|
| $n,d,K$ | Examples, feature width and classes | Read the local table when a symbol changes role |
| $X_{i:},X_{:j}$ | Row $i$ and column $j$ | A single feature vector is usually written as a column |
| $A^\top$ | Transpose | Turns a gather into its gradient accumulation |
| $[A,B]$, $[A;B]$ | Concatenate columns, stack rows | Match row counts or column counts respectively |
| $\mathbf1,I,e_j$ | Ones column, identity matrix and unit coordinate vector | Use the size implied by neighboring factors |
| $\mathbf1[C]$ | Indicator | One if condition $C$ holds and zero otherwise |
| $\operatorname{diag}(v)$ | Diagonal matrix from a vector | Left multiplication scales rows |
| $A\odot B$ | Corresponding entries multiplied | Match shapes after stated broadcasting |
| $\langle A,B\rangle_F$ | Sum of products of corresponding entries | Equals $\operatorname{tr}(A^\top B)$ |
| $\lVert A\rVert_F^2$ | Sum of squared matrix entries | Equals $\langle A,A\rangle_F$ |
| $\nabla_W L,J$ | Gradient of scalar loss in $W$, Jacobian of a vector map | Same shape as $W$, output width by input width |
| $E[\cdot]$, $\operatorname{Var}$ | Expectation, variance | Specify which sample, transformation or noise is random |
| $\sigma(z)$ | Sigmoid $1/(1+e^{-z})$ | Independent binary decisions |
| $\operatorname{softmax}(z)_i$ | $e^{z_i}/\sum_j e^{z_j}$ | Sum over the alternatives equals one |
| $D_{\rm KL}(p\Vert q)$ | $\sum_{j:p_j>0}p_j\log(p_j/q_j)$ | Natural logs, positive $q$ wherever $p$ is positive |

Worked matrices count rows and columns from one. Pixel coordinates usually start at zero. A pixel center on a width-$W$ image flips to $W-1-x$. A continuous box boundary on the interval $[0,W]$ flips to $W-x$. Mixing these conventions introduces a one-pixel error.

## One image, three meanings of a correct mask

![A scene, its panoptic partition and the label grid](diagrams/06_panoptic_segmentation.svg)

Suppose four foreground pixels contain two adjacent objects of the same class. Let $G$ contain the true object masks and $M$ the predictions. Rows are objects and columns are pixels.

$$
G=\begin{bmatrix}1&1&0&0\\0&0&1&1\end{bmatrix},
\quad M=\begin{bmatrix}1&1&1&0\\0&0&0&1\end{bmatrix},
\quad MG^\top=\begin{bmatrix}2&1\\0&1\end{bmatrix}.
$$

**Semantic question.** Is every pixel assigned to the right class? Both unions cover all four pixels. Foreground IoU is one.

**Instance question.** Which object owns pixel three? It moved from the second object to the first. To measure the damage, divide each intersection by the sum of predicted and true areas minus the intersection.

$$
J=\begin{bmatrix}2/3&1/4\\0&1/2\end{bmatrix}.
$$

**Panoptic question.** How many segments meet the strict overlap criterion? Only the first diagonal exceeds one half. The unmatched prediction and ground truth count once each, giving

$$
\mathrm{PQ}=\frac{2/3}{1+\frac12(1)+\frac12(1)}=\frac13.
$$

The entire difference comes from one pixel's instance identity. Compare the [semantic](notes/04_semantic_segmentation.md), [instance](notes/05_instance_segmentation.md) and [panoptic](notes/06_panoptic_segmentation.md) lessons.

## Why a gradient travels through a transpose

Let an upsampling matrix $U$ duplicate two coarse rows into four fine rows. Let $g$ be the gradient in the resulting scalar pixel scores. Since $y=Ux$ implies $dy=U\,dx$,

$$
dL=g^\top dy=g^\top U\,dx=(U^\top g)^\top dx.
$$

Take a concrete error vector. The two contributions to the first cell partly cancel. The second pair reinforces.

$$
U^\top g=
\begin{bmatrix}1&1&0&0\\0&0&1&1\end{bmatrix}
\begin{bmatrix}0.4\\-0.1\\0.2\\0.3\end{bmatrix}
=\begin{bmatrix}0.3\\0.5\end{bmatrix}.
$$

The transpose sums contributions and is generally different from an inverse. Here $U^\top U=2I$. Recovering an original vector after duplication requires dividing the accumulated result by two. See [semantic segmentation](lectures/04_semantic_segmentation.md) and [filter gradients](lectures/18_cnn_models.md).

## A point through the camera

Write a world point $X_w$ as a three-entry column. With world-to-camera rotation $R$ and translation $t$, let $(X,Y,Z)^\top=RX_w+t$. For a pinhole camera with principal point $(c_x,c_y)$ and focal lengths $(f_x,f_y)$ in pixels,

$$
Z\begin{bmatrix}u\\v\\1\end{bmatrix}=
\begin{bmatrix}f_x&0&c_x\\0&f_y&c_y\\0&0&1\end{bmatrix}
\begin{bmatrix}X\\Y\\Z\end{bmatrix}.
$$

Use $f_x=f_y=100$, principal point $(40,30)$ and camera coordinates $(1,0.5,5)$ meters. The pixel is $(60,40)$. A right camera with a horizontal baseline of 0.2 m sees it at $(56,40)$. Disparity is four pixels, giving depth $100(0.2)/4=5$ m. If the disparity estimate increases to five pixels, the recovered depth becomes four meters.

A single pixel supplies a ray, not a unique distance. For [stereo](notes/09_depth_estimation.md) the second view constrains depth. [SLAM](notes/11_reconstruction_slam.md) also estimates the poses. [NeRF](notes/23_nerf.md) renders by combining samples on a ray. [Gaussian splatting](notes/24_gaussian_splatting.md) projects spatial primitives onto the image.

## What should an augmentation change?

| Prediction target | Required response to an image transform | Check before training |
|---|---|---|
| Image class | Preserve it only for valid task symmetries | A horizontal flip may reverse the meaning of a sign |
| Box | Transform corners and clip to the visible canvas | Width and height stay positive |
| Mask | Transform the same grid and preserve discrete IDs | No new category appears from interpolation |
| Pose | Transform positions and update joint identities if needed | Left and right correspondences still make sense |
| Optical flow | Transform both positions and displacement vectors | A horizontal reflection reverses horizontal motion |
| Test-time dense scores | Align each prediction to the original grid | An identity view returns the original scores |

## Evaluation checklist

1. Split original images by the relevant independent unit before making crops or augmented versions. For video use source clips or sessions. For reconstruction hold out views under the declared scene protocol.
2. Learn normalization statistics and fit models using training data. Select thresholds, calibration choices and augmentation settings using validation data. Keep final test labels out of model selection.
3. State the unit of evaluation. Per-pixel accuracy, class-averaged IoU, object-level precision and recall, and image-level accuracy have different denominators.
4. Compare with a baseline and inspect failures by object size, occlusion, distance or viewpoint. For geometric tasks report the coordinate system, units and valid-pixel mask.
5. Treat synthetic notebook experiments as checks of mathematical claims. A successful toy calculation cannot establish accuracy on a new camera or dataset.

## Geometry and image formation

Use Richard Szeliski’s [Computer Vision: Algorithms and Applications](https://szeliski.org/Book/) to review image formation. Before revisiting [volume rendering](lectures/23_nerf.md), sketch two cameras looking at the same scene point. Explain which quantities change when the second camera moves and which must agree in world coordinates.
