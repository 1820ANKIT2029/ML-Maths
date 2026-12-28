# 08.1j · 3D Object Detection and LiDAR

[Module](../README.md) · [Notation](../REVISION.md#notation) · [Note](../notes/10_lidar_detection.md) · [Lecture](../lectures/10_lidar_detection.md) · [Notebook](../notebooks/10_lidar_detection.ipynb)

### 1. The Big Picture (What & Why)

**How can an unordered point cloud become a map of vehicles?**

LiDAR samples surfaces as 3D points. A detector can group them into vertical columns called pillars, pool their features and predict oriented boxes in a top-down grid.

### 2. How It Works (Intuition & Algorithm)

~~~text
LiDAR returns
   |
   +--> calibrated points
   |
   +--> pillar grid
   |
   +--> oriented boxes
~~~

Transform returns to one coordinate frame, assign them to horizontal cells and pool points without relying on their arrival order. Regress a box center, dimensions and orientation from the grid.

### 3. Visual / Diagram

![Returns from the sensor → Pool in vertical columns → Oriented footprint](../diagrams/10_lidar_detection.svg)

### 4. The Math (Normal Form & Core Equations)

| Symbol | Meaning and shape |
|---|---|
| $P$ | N by 3 sensor positions |
| $R,t$ | 3 by 3 rotation and translation column |
| $H$ | N by d point features |
| $M$ | G by N cell membership |
| $D$ | G by G count matrix |
| $P',F$ | transformed point rows and pooled cell features |
| $R_z(\theta)$ | rotation about the vertical axis by yaw angle theta |
| $s$ | three signs selecting one box corner |

$$
P'=PR^\top+\mathbf1t^\top,\qquad D=\operatorname{diag}(M\mathbf1),\quad F=D^{-1}MH\tag{1}
$$

Map each transformed horizontal coordinate to a cell by subtracting the grid origin, dividing by cell width and taking the floor. The formula averages features on occupied cells, with the inverse restricted to those cells. Fill empty cells separately. If $\Pi$ permutes points, then $H'=\Pi H$ and $M'=M\Pi^\top$. Hence $M'H'=MH$ and $M'\mathbf1=M\mathbf1$, so the means are unchanged. PointPillars learns point features and uses a symmetric maximum within a pillar.

$$
p_{\rm corner}=c+R_z(\theta)\operatorname{diag}(\ell,w,h)s/2,\quad s\in\{-1,1\}^3\tag{2}
$$

A box with center $c$, side lengths $\ell,w,h$ and yaw $\theta$ has eight sign choices. Rotate around the vertical axis and translate. A typical head combines classification with center, size and direction losses. Evaluate oriented 3D overlap in one coordinate frame.

#### Worked example

Use **Pillar averages** as the left matrix and **Height and intensity** as the right. Predict the shape of **Pillar features** and compute the top-left entry.

![Pillar averages times Height and intensity gives Pillar features](../diagrams/matrix/10_lidar_detection.svg)

$$
\begin{bmatrix}1/2&1/2&0\\0&0&1\end{bmatrix}\quad\times\quad\begin{bmatrix}1&2\\3&4\\2&1\end{bmatrix}=\begin{bmatrix}2&3\\2&1\end{bmatrix}\tag{3}
$$

The first entry is $(1/2)(1) + (1/2)(3) + (0)(2)=2$. The first two points belong to one pillar. Swapping them leaves its mean $(2,3)$ unchanged. Their maximum would instead be $(3,4)$.

### 5. Key Hyperparameters & Trade-offs

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Cell width | horizontal resolution | large sparse grid | nearby objects merged |

**Strength.** Symmetric pooling ignores point order.

**Assumptions and limitations.** Sensor frames and timestamps must agree. Thin objects may have very few returns.

**Time and space.** Pooling costs $O(Nd)$ work and a dense output requires $O(Gd)$ space.

### 6. Practical Checks & Companion Notebook

**Experiment.** Assign a small point cloud to cells of different widths, pool heights and check permutation invariance.

**Sanity check.** Wider aligned cells merge pillars. Reordering points must not change the pooled features.

[Open the problem set](../notebooks/10_lidar_detection.ipynb)

### 7. Interview / Exam One-Liners & Connections

**Does a mean tell us how many points were observed?**

<details>
<summary>Worked answer</summary>

No. Duplicating every point in a cell doubles its sum and count, leaving its mean unchanged. Include count or density as an additional feature when useful.

</details>

**Related topics.** [Object Detection in 2D and 3D](../notes/03_object_detection.md) · [3D Reconstruction and SLAM](../notes/11_reconstruction_slam.md)

Further reading · [PointPillars](https://arxiv.org/abs/1812.05784)
