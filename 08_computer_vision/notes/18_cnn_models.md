# 08.2a · CNN-Based Models

[Module](../README.md) · [Notation](../REVISION.md#notation) · [Note](../notes/18_cnn_models.md) · [Lecture](../lectures/18_cnn_models.md) · [Notebook](../notebooks/18_cnn_models.ipynb)

### 1. The Big Picture (What & Why)

**Why can one filter detect the same edge at many image positions?**

Convolutional networks slide shared kernels across an image. Each output compares a small neighborhood with the same learned pattern. Deeper layers combine the responses over larger regions.

### 2. How It Works (Intuition & Algorithm)

~~~text
image grid
   |
   +--> extract patches
   |
   +--> shared filters
   |
   +--> nonlinear feature map
~~~

Extract overlapping neighborhoods, apply every filter to every neighborhood and follow with a nonlinearity. Track the spacing and extent of each output when stacking blocks.

### 3. Visual / Diagram

![Two adjacent tones → Horizontal difference → Detected vertical boundary](../diagrams/18_cnn_models.svg)

### 4. The Math (Normal Form & Core Equations)

| Symbol | Meaning and shape |
|---|---|
| $X$ | H by W grid with c channels |
| $P$ | S flattened patches by q entries |
| $q$ | kernel area times c |
| $K$ | q by h filters |
| $b$ | h biases |
| $G$ | derivative at preactivation Z |
| $Y$ | S by h post-activation features |
| $L$ | downstream scalar objective |

$$
Z=PK+\mathbf1 b^\top,\qquad Y=\max(0,Z)\tag{1}
$$

A row of $P$ contains one neighborhood in a consistent order. Each column of $K$ describes a detector. Most deep learning libraries use cross-correlation, leaving the kernel unflipped. Let $G=(\nabla_Y L)\odot\mathbf1[Z>0]$, taking derivative zero at the ReLU kink. In $dL=\langle G,dZ\rangle_F$, collect the coefficients of $dP$, $dK$ and $db$ by pairing $G$ with $dZ=dP\,K+P\,dK+\mathbf1\,db^\top$.

$$
\nabla_K L=P^\top G,\quad \nabla_P L=GK^\top,\quad \nabla_b L=G^\top\mathbf1\tag{2}
$$

Overlapping patch gradients add at the original pixels. VGG stacks small kernels. ResNet adds a shortcut so a block learns a correction. MobileNet separates spatial filtering within each channel from pointwise channel mixing. Downsampling introduces sensitivity to the sampling grid.

#### Worked example

Use **Patches** as the left matrix and **Edge kernel** as the right. Predict the shape of **Responses** and compute the top-left entry.

![Patches times Edge kernel gives Responses](../diagrams/matrix/18_cnn_models.svg)

$$
\begin{bmatrix}0&0&1&1\\0&1&0&1\\1&1&1&1\end{bmatrix}\quad\times\quad\begin{bmatrix}-1\\1\\-1\\1\end{bmatrix}=\begin{bmatrix}0\\2\\0\end{bmatrix}\tag{3}
$$

The first entry is $(0)(-1) + (0)(1) + (1)(-1) + (1)(1)=0$. The two-by-two patches are flattened by rows. Only the second has brighter pixels at the right of each row. Its response is two. Constant regions give zero because the weights sum to zero.

### 5. Key Hyperparameters & Trade-offs

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Stride | spacing of sampled patches | high compute | aliasing and lost detail |

**Strength.** Shared weights reduce the parameter count.

**Assumptions and limitations.** Boundary padding and strides limit exact translation equivariance. Test small input shifts.

**Time and space.** Dense filtering costs $O(Sqh)$ work and $O(qh)$ weights. Materializing patches adds $O(Sq)$ storage.

### 6. Practical Checks & Companion Notebook

**Experiment.** Slide the worked filter over a synthetic vertical edge and compare the result with an image-wide intensity offset.

**Sanity check.** A single vertical edge produces one column of nonzero responses. Constant shifts cancel.

[Open the problem set](../notebooks/18_cnn_models.ipynb)

### 7. Interview / Exam One-Liners & Connections

**When can brightness shifts disappear?**

<details>
<summary>Worked answer</summary>

Adding constant $a$ to a patch adds $a\sum_j K_j$ to one filter's response. A zero-sum kernel removes the change away from padding boundaries.

</details>

**Related topics.** [Image Classification](../notes/01_image_classification.md) · [Vision Transformers](../notes/19_vision_transformers.md)

Further reading · [VGG](https://arxiv.org/abs/1409.1556) · [ResNet](https://arxiv.org/abs/1512.03385) · [MobileNets](https://arxiv.org/abs/1704.04861)
