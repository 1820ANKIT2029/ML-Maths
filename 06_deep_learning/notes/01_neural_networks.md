# 06.1a · Artificial Neural Networks

[Module](../README.md) · [Notation](../REVISION.md#notation) · [Study note](../notes/01_neural_networks.md) · [Full lecture](../lectures/01_neural_networks.md) · [Problem set](../notebooks/01_neural_networks.ipynb)

### 1. The Big Picture (What & Why)

**Why do we need a hidden layer?**

A warning should light when exactly one of two switches is on. Increasing either input sometimes helps and sometimes hurts. A fixed slope cannot express that rule.

A neural network learns intermediate features and recombines them. Nonlinear units let a later linear readout separate cases that were inseparable in the input.

### 2. How It Works (Intuition & Algorithm)

Multiply every input by the same weight matrix, add biases, then suppress negative hidden scores. The output layer can now combine regions with different slopes.

~~~text
input rows
   |
   +--> weighted sums
   |
   +--> rectified features
   |
   +--> readout score
~~~

### 3. Visual / Diagram

![input rows → weighted sums → rectified features → readout score](../diagrams/01_neural_networks.svg)

### 4. The Math (Normal Form & Core Equations)

| Symbol | Meaning and shape |
|---|---|
| $X$ | n examples by d inputs |
| $W,U$ | d by h and h by k weights |
| $b,c$ | hidden and output biases |
| $H,Z$ | hidden features and output scores |
| $Y$ | target rows |
| $E$ | output residual Z minus Y, n by k |
| $L$ | mean half-squared error |

$$
H=\max(0,XW+\mathbf1 b^\top),\qquad Z=HU+\mathbf1 c^\top\tag{1}
$$

Apply each affine map to all rows with shared weights. The maximum is coordinatewise. For a real-valued target, let $E=Z-Y$. Varying $U$ changes the scores by $H\,dU$.

$$
L=\frac{\|E\|_F^2}{2n},\qquad \nabla_U L=H^\top E/n\tag{2}
$$

For each coefficient $U_{jk}$ sum $H_{ij}E_{ik}/n$ over rows. This is exactly entry $(j,k)$ of the product. A gradient step subtracts a positive learning rate times that derivative.

**Key assumptions.** The hidden map needs a nonlinearity to separate the two diagonals in the switch example. A purely affine model is sufficient when the target already depends linearly on the inputs.

#### Worked example

Find entry $(1,1)$ of **Preactivations** by pairing the first row of **Switch pairs** with the first column of **Difference filters**. Predict the output shape first.

![Switch pairs times Difference filters gives Preactivations.](../diagrams/matrix/01_neural_networks.svg)

$$
\begin{bmatrix}0&0\\0&1\\1&0\\1&1\end{bmatrix}\quad\times\quad\begin{bmatrix}1&-1\\-1&1\end{bmatrix}=\begin{bmatrix}0&0\\-1&1\\1&-1\\0&0\end{bmatrix}\tag{3}
$$

The first entry is $(0)(1) + (0)(-1)=0$. Rectify both differences and sum the columns. The resulting scores are 0, 1, 1, 0. This is the absolute difference of the switches.

### 5. Key Hyperparameters & Trade-offs

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Hidden width | the number of learned features | missing interactions | redundant parameters |

**Strength.** Learns useful interactions directly.

**Limitation.** Training is not jointly convex in both layers.

**Time and space.** Dense passes take $O(nh(d+k))$ work and store $O(nh)$ hidden activations.

### 6. Practical Checks & Companion Notebook

**Experiment.** Fit a readout on the four switch pairs with raw and rectified features. Compare both least-squares errors and verify the hidden-layer prediction.

**Sanity check.** The four rows define a truth table. Solving it demonstrates representation capacity, without estimating generalization to noisy data.

[Open the problem set](../notebooks/01_neural_networks.ipynb)

### 7. Interview / Exam One-Liners & Connections

**Self-test.** Can a deeper stack of affine maps alone solve this problem?

<details>
<summary>Worked argument</summary>

Two affine layers give $(XW+\mathbf1 b^\top)U+\mathbf1 c^\top=X(WU)+\mathbf1(b^\top U+c^\top)$ with biases repeated by row. Repeating this argument collapses the entire stack. An affine score has equal sums on opposite corners, so it cannot put one diagonal strictly above a threshold and the other strictly below.

</details>

**Related topics.** [Activation Functions](../notes/02_activations.md) · [Forward Propagation and Backpropagation](../notes/04_backpropagation.md)
