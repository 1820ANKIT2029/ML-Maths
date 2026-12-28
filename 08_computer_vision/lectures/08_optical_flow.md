# 08.1h · Optical Flow

[Module](../README.md) · [Notation](../REVISION.md#notation) · [Note](../notes/08_optical_flow.md) · [Lecture](../lectures/08_optical_flow.md) · [Notebook](../notebooks/08_optical_flow.ipynb)

**Syllabus coverage.** Optical Flow

## 1. Why can an edge reveal motion in one direction but hide it in another?

Optical flow assigns an apparent displacement to each image point across two frames. A moving stripe reveals changes across its edge. Motion along a perfectly straight stripe leaves local appearance unchanged.

![A patch moves right → Edge: one known component → Corner: two constraints](../diagrams/08_optical_flow.svg)

Look for a small displacement that explains intensity changes in nearby pixels. Compare gradient directions across the patch to determine whether both motion components are observable.

## 2. From the model to the equation

| Symbol | Meaning and shape |
|---|---|
| $I$ | image intensity at position and time |
| $u,v$ | horizontal and vertical pixel displacements |
| $A$ | n by 2 spatial gradients in a patch |
| $b$ | negative temporal changes |
| $d$ | motion column |
| $I_x,I_y,I_t$ | horizontal, vertical and temporal intensity changes |
| $\lambda$ | nonnegative ridge coefficient |

$$
I_xu+I_yv+I_t\approx0,\qquad A=[I_x,I_y],\quad d=(u,v)^\top,\quad b=-I_t\tag{1}
$$

Brightness constancy gives $I(x+u,y+v,t+1)=I(x,y,t)$. Set $I_t=I(x,y,t+1)-I(x,y,t)$. Expand the next frame in space at $(x,y)$ to get $0=I_t+I_xu+I_yv+O(u^2+v^2)$ for bounded second spatial derivatives. A small neighborhood supplies several equations for one motion. The penalized objective has gradient $2A^\top(Ad-b)+2\lambda d$. Set it to zero and collect terms. For $\lambda>0$, every nonzero vector $v$ has quadratic form $\|Av\|^2+\lambda\|v\|^2>0$, so the minimizer is unique.

$$
\hat d=\arg\min_d \|Ad-b\|_2^2+\lambda\|d\|_2^2,\qquad (A^\top A+\lambda I_2)\hat d=A^\top b\tag{2}
$$

Here $I_2$ denotes the identity. Without regularization, two independent gradient directions are needed. A small eigenvalue of the normal matrix indicates the aperture problem. Pyramids and warping help with large motion. RAFT instead iteratively refines flow using learned feature correlations.

## 3. A worked example

Use **Patch gradients** as the left matrix and **Displacement** as the right. Predict the shape of **Negative time change** and compute the top-left entry.

![Patch gradients times Displacement gives Negative time change](../diagrams/matrix/08_optical_flow.svg)

$$
\begin{bmatrix}1&0\\0&1\\1&1\end{bmatrix}\quad\times\quad\begin{bmatrix}2\\-1\end{bmatrix}=\begin{bmatrix}2\\-1\\1\end{bmatrix}\tag{3}
$$

The first entry is $(1)(2) + (0)(-1)=2$. The three observations are 2, −1 and 1. The normal matrix has diagonal two and off-diagonal one. Both eigenvalues, three and one, are positive.

## 4. What if all spatial gradients point horizontally?

Then $A$ has a zero second column. Adding any vertical displacement leaves $Ad$ unchanged. A positive penalty chooses zero for that component, which is a prior choice.

### What if the camera exposure changes?

A stationary textured scene can have $I_t\ne0$ because the light changes. For a horizontal intensity slope of two per pixel and a uniform increase of four, the one-dimensional equation $2u+4=0$ predicts a false shift of minus two pixels. Brightness constancy is a modeling assumption.

## 5. Modeling choices and cost

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Patch radius | shared motion region | noisy estimate | mixed motions |

**Strength.** The normal matrix measures local ambiguity.

**Assumptions and limitations.** Occlusion and lighting changes violate brightness constancy. A penalty cannot recover missing evidence.

**Time and space.** Forming the local system takes $O(n)$ work with constant-size accumulated statistics.

## 6. Experiment

Reduce the second gradient direction to near zero. Compare motion error with and without a small penalty under fixed observation noise.

<details>
<summary>Interpret the diagnostic</summary>

The unregularized estimate amplifies noise as the second direction weakens. Regularization trades variance for bias.

</details>

## 7. Problem set

1. What if all spatial gradients point horizontally?
2. Use **Patch gradients** as the left matrix and **Displacement** as the right. Predict the shape of **Negative time change** and compute the top-left entry.
3. Reduce the second gradient direction to near zero. Compare motion error with and without a small penalty under fixed observation noise.

[Open the problem set](../notebooks/08_optical_flow.ipynb) · [Keypoint Detection and Pose Estimation](../notes/07_keypoints_pose.md) · [Video Understanding](../notes/14_video_understanding.md)

Further reading · [RAFT](https://arxiv.org/abs/2003.12039)
