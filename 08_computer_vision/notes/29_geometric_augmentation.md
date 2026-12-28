# 08.3a · Geometric Augmentation

[Module](../README.md) · [Notation](../REVISION.md#notation) · [Note](../notes/29_geometric_augmentation.md) · [Lecture](../lectures/29_geometric_augmentation.md) · [Notebook](../notebooks/29_geometric_augmentation.ipynb)

### 1. The Big Picture (What & Why)

**How do we rotate a training image without moving its labels to the wrong place?**

A geometric augmentation changes spatial coordinates. Image labels may stay fixed, but a mask, bounding box or landmark must follow the object. Decide what the task should preserve before selecting transformations.

### 2. How It Works (Intuition & Algorithm)

~~~text
choose transform
   |
   +--> warp image grid
   |
   +--> move annotations
   |
   +--> check alignment
~~~

Sample one spatial transform for the whole example. Move the landmarks and boxes using its forward map and resample the image on the destination grid. Overlay transformed labels before using the result for training.

### 3. Visual / Diagram

![Original landmarks → Horizontal flip → Apply the inverse](../diagrams/29_geometric_augmentation.svg)

### 4. The Math (Normal Form & Core Equations)

| Symbol | Meaning and shape |
|---|---|
| $p$ | homogeneous source point (x,y,1) |
| $H$ | invertible 3 by 3 transform |
| $\pi$ | divide by final coordinate |
| $I,I'$ | source and transformed images |
| $y$ | annotations |
| $T_H$ | label transformation |
| $p'$ | destination coordinates after homogeneous division |
| $u,v$ | destination pixel column and row |
| $\theta,\ell$ | predictor parameters and task loss |

$$
p'=\pi(Hp),\qquad I'(u,v)=I\!\left(\pi(H^{-1}(u,v,1)^\top)\right)\tag{1}
$$

Map landmarks forward wherever the homogeneous divisor is nonzero. Define a fill rule for undefined or out-of-bounds samples. To fill the output image, look up the source of every output pixel using the inverse. This avoids gaps left by rounding forward coordinates. Use bilinear sampling for continuous intensities and nearest-neighbor sampling for integer mask IDs.

$$
L(\theta)=E_H[\ell(f_\theta(I'),T_Hy)],\qquad H_{\rm total}=H_2H_1\tag{2}
$$

Here $f_\theta$ is the model and $\ell$ the task loss. The rightmost matrix acts first. For a box whose homogeneous divisor has one strict sign at all four corners, the divisor retains that sign throughout the box because it is affine. Straight edges then map to finite line segments. Transform all four corners before recomputing a rectangular envelope. Reject or specially clip boxes that cross the projective horizon. Clip to the image and discard invalid boxes. For pose flips also exchange left and right anatomical labels when required.

#### Worked example

Use **Horizontal mirror** as the left matrix and **Landmarks** as the right. Predict the shape of **Mirrored points** and compute the top-left entry.

![Horizontal mirror times Landmarks gives Mirrored points](../diagrams/matrix/29_geometric_augmentation.svg)

$$
\begin{bmatrix}-1&0&5\\0&1&0\\0&0&1\end{bmatrix}\quad\times\quad\begin{bmatrix}1&4\\2&3\\1&1\end{bmatrix}=\begin{bmatrix}4&1\\2&3\\1&1\end{bmatrix}\tag{3}
$$

The first entry is $(-1)(1) + (0)(2) + (5)(1)=4$. For width six and zero-based pixel centers, $(1,2)$ becomes $(4,2)$. Applying the reflection twice returns both points exactly. For continuous box edges the reflection is $x\mapsto W-x$ at image width $W$.

### 5. Key Hyperparameters & Trade-offs

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Rotation range | orientation variation | orientation overfitting | impossible labels |

**Strength.** A known transform gives exact point correspondences.

**Assumptions and limitations.** Mirroring can change text, digits or directional classes. Cropping can remove the intended object.

**Time and space.** Warping $N$ pixels costs $O(N)$ for fixed-size interpolation and $O(N)$ output space.

### 6. Practical Checks & Companion Notebook

**Experiment.** Flip a synthetic image and its two landmarks, then apply the inverse. Display the result and check both coordinate and pixel recovery.

**Sanity check.** Each colored landmark should still lie on a nonzero pixel. A second flip restores the exact source.

[Open the problem set](../notebooks/29_geometric_augmentation.ipynb)

### 7. Interview / Exam One-Liners & Connections

**Why rotate about the image center?**

<details>
<summary>Worked answer</summary>

For center $c$ and rotation $R$, the map $p'=R(p-c)+c$ fixes $c$. Expanding gives $Rp+(I-R)c$. Dropping the translation rotates around the origin and can shift the subject outside the crop.

</details>

**Related topics.** [Keypoint Detection and Pose Estimation](../notes/07_keypoints_pose.md) · [Test-Time Augmentation](../notes/38_test_time_augmentation.md)

Further reading · [Unsupervised Data Augmentation](https://arxiv.org/abs/1904.12848)
