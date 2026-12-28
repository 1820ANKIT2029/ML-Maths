# 08.1a · Image Classification

[Module](../README.md) · [Notation](../REVISION.md#notation) · [Note](../notes/01_image_classification.md) · [Lecture](../lectures/01_image_classification.md) · [Notebook](../notebooks/01_image_classification.ipynb)

### 1. The Big Picture (What & Why)

**How does an image become one class probability vector?**

A classifier assigns one label to an image. Imagine identifying the main subject of a wildlife photograph. A feature extractor measures visual patterns and a linear head gathers evidence for each alternative.

### 2. How It Works (Intuition & Algorithm)

~~~text
RGB image
   |
   +--> feature maps
   |
   +--> spatial pooling
   |
   +--> class probabilities
~~~

Apply the same classifier to each photograph after a fixed input transform. Average feature responses over the image and compare the resulting scores across mutually exclusive classes.

### 3. Visual / Diagram

![One image, one decision → Spatial scores → Pool, then classify](../diagrams/01_image_classification.svg)

### 4. The Math (Normal Form & Core Equations)

| Symbol | Meaning and shape |
|---|---|
| $F$ | S spatial sites by d channels |
| $h$ | d pooled features |
| $W$ | d by K class weights |
| $b$ | K biases |
| $z,p$ | logits and probabilities |
| $y$ | one-hot class target |
| $L$ | single-image cross entropy |
| $g$ | K logit derivatives |

$$
h=F^\top\mathbf1/S,\qquad z=W^\top h+b,\quad p=\operatorname{softmax}(z)\tag{1}
$$

Pooling gives each site equal weight. The loss $L=-y^\top z+\log\sum_j e^{z_j}$ compares the true class score with all alternatives. The derivative of the second term in coordinate $j$ is $p_j$. Write $g=p-y$. Since $z_j=\sum_a W_{aj}h_a+b_j$, we get $\partial L/\partial W_{aj}=h_ag_j$, $\nabla_b L=g$ and $\partial L/\partial h_a=\sum_j W_{aj}g_j$. Each $F_{sa}$ contributes $1/S$ to $h_a$, giving the two matrix gradients below.

$$
\nabla_W L=hg^\top,\qquad \nabla_F L=\mathbf1(Wg)^\top/S\tag{2}
$$

Averaging sends the same head gradient to every spatial site. Earlier nonlinear filters can still produce location-dependent gradients. Update weights by subtracting a positive learning rate times their gradients. Choose the largest logit for minimum predicted classification error under equal costs.

#### Worked example

Use **Site features** as the left matrix and **Class weights** as the right. Predict the shape of **Site logits** and compute the top-left entry.

![Site features times Class weights gives Site logits](../diagrams/matrix/01_image_classification.svg)

$$
\begin{bmatrix}2&0\\0&1\\2&1\end{bmatrix}\quad\times\quad\begin{bmatrix}1&-1\\-1&1\end{bmatrix}=\begin{bmatrix}2&-2\\-1&1\\1&-1\end{bmatrix}\tag{3}
$$

The first entry is $(2)(1) + (0)(-1)=2$. The mean row is $(2/3,-2/3)$. Thus class one has probability $1/(1+e^{-4/3})$, about 0.791. Pooling before this linear head gives the same logits.

### 5. Key Hyperparameters & Trade-offs

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Pooling resolution | spatial detail | tiny objects vanish | expensive maps |

**Strength.** One vector summarizes a variable-size feature map.

**Assumptions and limitations.** A single label assumes mutually exclusive classes. Split related views by subject before fitting.

**Time and space.** After encoding, pooling then scoring costs $O(Sd+dK)$ and stores $O(Sd+dK)$ features and weights.

### 6. Practical Checks & Companion Notebook

**Experiment.** Check the head gradient using symmetric perturbations of a weight. Compare pooling features with averaging logits.

**Sanity check.** For a linear head the logits agree. The finite-difference error should decrease until rounding becomes important.

[Open the problem set](../notebooks/01_image_classification.ipynb)

### 7. Interview / Exam One-Liners & Connections

**Does averaging commute with softmax?**

<details>
<summary>Worked answer</summary>

No. For logits $(0,0)$ and $(4,0)$ the mean first probability is about 0.741, whereas softmax of mean logits gives about 0.881. The order matters when combining crops.

</details>

**Related topics.** [Multi-Label Image Classification](../notes/02_multi_label.md) · [CNN-Based Models](../notes/18_cnn_models.md)

Further reading · [ResNet](https://arxiv.org/abs/1512.03385)
