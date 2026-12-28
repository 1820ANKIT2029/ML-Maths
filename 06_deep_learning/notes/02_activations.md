# 06.1b · Activation Functions

[Module](../README.md) · [Notation](../REVISION.md#notation) · [Study note](../notes/02_activations.md) · [Full lecture](../lectures/02_activations.md) · [Problem set](../notebooks/02_activations.ipynb)

### 1. The Big Picture (What & Why)

**What happens to a gradient as a unit saturates?**

A sensor near its upper limit barely changes when its input rises. A sigmoid behaves similarly. Its small slope also weakens the signal sent backward.

An activation changes the response to a weighted sum. Softmax additionally couples outputs to form a probability distribution.

### 2. How It Works (Intuition & Algorithm)

Choose an elementwise response for hidden features. When classes compete for probability, normalize the entire row and propagate derivatives across the row.

~~~text
scores
   |
   +--> nonlinear map
   |
   +--> local derivative
   |
   +--> upstream gradient
~~~

### 3. Visual / Diagram

![scores → nonlinear map → local derivative → upstream gradient](../diagrams/02_activations.svg)

### 4. The Math (Normal Form & Core Equations)

| Symbol | Meaning and shape |
|---|---|
| $Z,H$ | n by h scores and activations |
| $G$ | derivative of loss in H |
| $\sigma$ | logistic function |
| $\Phi,\phi$ | standard normal CDF and density |
| $p$ | softmax probability column |
| $f,f'$ | scalar response and its derivative |
| $J$ | matrix of probability derivatives with respect to logits |

$$
H=f(Z),\quad \nabla_Z L=G\odot f'(Z)\tag{1}
$$

For independent coordinates the chain rule multiplies matching entries. Sigmoid has derivative $\sigma(z)(1-\sigma(z))$ and tanh has derivative $1-\tanh^2z$. ReLU passes the incoming derivative for positive inputs and blocks it for negative inputs.

$$
\operatorname{GELU}(z)=z\Phi(z),\quad \operatorname{Swish}(z)=z\sigma(\beta z)\tag{2}
$$

Product differentiation gives $\Phi(z)+z\phi(z)$ for GELU and $\sigma(\beta z)+\beta z\sigma(\beta z)(1-\sigma(\beta z))$ for Swish with slope parameter $\beta$. For softmax let $S=\sum_k e^{z_k}$. Differentiating $p_i=e^{z_i}/S$ gives $\partial p_i/\partial z_j=\mathbf1[i=j]p_i-e^{z_i}e^{z_j}/S^2=p_i(\mathbf1[i=j]-p_j)$. Thus $J=\operatorname{diag}(p)-pp^\top$ and $J^\top g=p\odot(g-\mathbf1(p^\top g))$ uses only a dot product and elementwise operations.

**Key assumptions.** The elementwise derivative assumes an independent scalar activation at each coordinate. For normalized class scores use the full softmax Jacobian.

#### Which outputs depend on each other?

For a scalar input $z$, ReLU is $\max(0,z)$ with slopes zero and one on the two open half-lines. At zero choose a subgradient. The logistic sigmoid $\sigma(z)=1/(1+e^{-z})$ has derivative $\sigma(z)(1-\sigma(z))$. The tanh derivative is $1-\tanh^2 z$. Both slopes shrink in the tails.

GELU uses $z\Phi(z)$ with standard normal cumulative distribution $\Phi$ and density $\phi$. Swish uses $z\sigma(\beta z)$. All five act coordinate by coordinate. Softmax uses $p_i=e^{z_i}/\sum_j e^{z_j}$, so the elementwise backward equation above must be replaced by $J^\top g$ for each column of incoming derivatives $g$.

#### Worked example

Find entry $(1,1)$ of **Score gradient** by pairing the first row of **Softmax Jacobian** with the first column of **Incoming gradient**. Predict the output shape first.

![Softmax Jacobian times Incoming gradient gives Score gradient.](../diagrams/matrix/02_activations.svg)

$$
\begin{bmatrix}1/4&-1/4\\-1/4&1/4\end{bmatrix}\quad\times\quad\begin{bmatrix}3\\1\end{bmatrix}=\begin{bmatrix}1/2\\-1/2\end{bmatrix}\tag{3}
$$

The first entry is $(1/4)(3) + (-1/4)(1)=1/2$. At equal probabilities, the output gradient becomes $(.5,-.5)$. A gradient common to both classes cancels.

### 5. Key Hyperparameters & Trade-offs

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Swish slope | gate sharpness | nearly linear | abrupt gating |

**Strength.** Smooth gates pass some negative information.

**Limitation.** A persistently negative ReLU receives no local gradient.

**Time and space.** Elementwise activation and a softmax vector-Jacobian product each take $O(nh)$ time and space.

### 6. Practical Checks & Companion Notebook

**Experiment.** Plot five scalar responses and compare their slopes at zero using central differences.

**Sanity check.** The centered ReLU difference is one half at its kink. That number is not a derivative there.

[Open the problem set](../notebooks/02_activations.ipynb)

### 7. Interview / Exam One-Liners & Connections

**Self-test.** Why is the softmax Jacobian singular?

<details>
<summary>Worked argument</summary>

Every row sums to $p_i-p_i\sum_jp_j=0$. Adding the same constant to every score cancels from the probability ratio. Subtracting the largest score is therefore safe and improves numerical stability.

</details>

**Related topics.** [Artificial Neural Networks](../notes/01_neural_networks.md) · [Batch Normalization](../notes/06_batch_norm.md)
