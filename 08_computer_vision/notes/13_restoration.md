# 08.1m · Super-Resolution and Restoration

[Module](../README.md) · [Notation](../REVISION.md#notation) · [Note](../notes/13_restoration.md) · [Lecture](../lectures/13_restoration.md) · [Notebook](../notebooks/13_restoration.ipynb)

### 1. The Big Picture (What & Why)

**Can a larger image reveal detail that the sensor never recorded?**

Restoration seeks a clean image from degraded measurements. Super-resolution additionally estimates a finer grid. Multiple high-resolution patterns can produce exactly the same low-resolution observation.

### 2. How It Works (Intuition & Algorithm)

~~~text
latent pixels
   |
   +--> blur and sample
   |
   +--> measurement
   |
   +--> regularized recovery
~~~

Specify the blur, sampling process or noise source. Predict a candidate clean image, simulate what the sensor would measure and penalize disagreement together with an explicit or learned image prior.

### 3. Visual / Diagram

![Original fine grid → Identical two-pixel means → Another consistent source](../diagrams/13_restoration.svg)

### 4. The Math (Normal Form & Core Equations)

| Symbol | Meaning and shape |
|---|---|
| $x$ | n unknown clean intensities |
| $y$ | m observations |
| $A$ | m by n blur and sampling map |
| $e$ | noise |
| $D$ | adjacent differences |
| $\lambda$ | smoothness weight |
| $L,\hat x$ | penalized reconstruction loss and recovered intensities |

$$
y=Ax+e,\quad L(x)=\tfrac12\|Ax-y\|_2^2+\tfrac{\lambda}{2}\|Dx\|_2^2\tag{1}
$$

The first term enforces agreement with observations. The second discourages large neighbor differences. Differentiate to obtain $A^\top(Ax-y)+\lambda D^\top Dx$. At a stationary point, collect terms in $x$.

$$
(A^\top A+\lambda D^\top D)\hat x=A^\top y\tag{2}
$$

The system matrix has quadratic form $\|Av\|^2+\lambda\|Dv\|^2$. For $\lambda>0$ it is positive definite exactly when the two operators have no shared nonzero null direction. For optimal fits at $0<\lambda_1<\lambda_2$, write $R_i$ and $S_i$ for squared residual and squared roughness. Optimality gives $R_i+\lambda_i S_i\le R_j+\lambda_i S_j$ for each pair. Adding the two inequalities yields $(\lambda_2-\lambda_1)(S_2-S_1)\le0$, hence $S_2\le S_1$ and $R_2\ge R_1$. A neural restorer can learn a prior from paired training images. Compare reconstruction metrics with consistency after degrading the output again.

#### Worked example

Use **Downsampling** as the left matrix and **Fine samples** as the right. Predict the shape of **Measurements** and compute the top-left entry.

![Downsampling times Fine samples gives Measurements](../diagrams/matrix/13_restoration.svg)

$$
\begin{bmatrix}1/2&1/2&0&0\\0&0&1/2&1/2\end{bmatrix}\quad\times\quad\begin{bmatrix}0\\1\\1\\0\end{bmatrix}=\begin{bmatrix}1/2\\1/2\end{bmatrix}\tag{3}
$$

The first entry is $(1/2)(0) + (1/2)(1) + (0)(1) + (0)(0)=1/2$. Both observed values are one half. The opposite edge pattern $(1,0,0,1)$ gives the same result. No exact inverse can distinguish them using these measurements alone.

### 5. Key Hyperparameters & Trade-offs

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Smoothness weight | neighbor agreement | noise amplified | edges blurred |

**Strength.** The forward model exposes what measurements constrain.

**Assumptions and limitations.** A wrong blur model can invent detail. Use separate scenes for training and evaluation.

**Time and space.** A dense direct solve takes $O(n^3)$ work and $O(n^2)$ storage. Local operators support cheaper iterative steps.

### 6. Practical Checks & Companion Notebook

**Experiment.** Construct a noisy low-resolution observation and solve the smoothness-regularized problem across several weights.

**Sanity check.** As the penalty increases, residual norm is nondecreasing and roughness is nonincreasing. Compare two different inputs producing the same measurements.

[Open the problem set](../notebooks/13_restoration.ipynb)

### 7. Interview / Exam One-Liners & Connections

**Which perturbations are invisible?**

<details>
<summary>Worked answer</summary>

Adding $(a,-a,b,-b)$ to the input leaves both measured averages unchanged. This two-dimensional null space explains why an extra assumption is needed.

</details>

**Related topics.** [Image Generation and Synthesis](../notes/12_image_synthesis.md) · [Diffusion-Based Generation](../notes/22_diffusion_generation.md)

Further reading · [Image Super-Resolution](https://arxiv.org/abs/1501.00092)
