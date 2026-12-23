# 03.7b · Multi-layer Perceptron (MLP)

[Module index](../README.md) · [Matrix notation](../REVISION.md#matrix-notation) · [Full lecture](../lectures/41_mlp.md) · [Worked matrix example](../lectures/41_mlp.md#worked-matrix-example) · [Colab notebook](../notebooks/41_mlp.ipynb)

### 1. The Big Picture (What & Why)

**What signal tells a hidden unit how its weight should change?**

- **What is it?** A multilayer perceptron learns intermediate features and combines them to make predictions. Training adjusts both the features and their influence on the result.
- **Why do we use it?** A single linear score cannot solve XOR. Nonlinear hidden units build features whose combination can separate such patterns.
- **Real-World Analogy:** Several detectors recognize simpler patterns and a final decision combines their responses.
- **Best Used For:** Nonlinear classification and regression with scaled numeric inputs, including interlocking clusters.

### 2. How It Works (Intuition & Algorithm)

1. Initialize hidden and output weights differently across units.
2. Compute activations and output probabilities in a forward pass.
3. Backpropagate the prediction errors, update weights and repeat. Use only the forward pass to predict.

### 3. Visual / Diagram

```text
x1 --+--> ReLU unit 1 --+
     |                  +--> score -> sigmoid -> P(y=1)
x2 --+--> ReLU unit 2 --+
each hidden unit sees both inputs
```

![Each binary input feeds both hidden units. One computes the positive part of x₁ minus x₂ and the other computes the reverse. Thresholding their sum gives XOR.](../diagrams/41_mlp.svg)

*For input (1, 0), only the upper unit fires. For (0, 1), only the lower one fires. Equal inputs leave both units at zero.*

### 4. The Math (Normal Form & Core Equations)

**Symbols and dimensions**

A shape of $1$ means a scalar. Vectors are columns. $A^\top$ means the transpose of $A$, with rows and columns exchanged. The batch has $n$ observations, $d$ input features and $m$ hidden units. The example has one binary output.

| Symbol | Shape | Meaning in this model |
|---|---|---|
| $X,\ W,\ b$ | $n\times d,\ m\times d,\ m\times1$ | Input features, one weight row for each hidden unit and its bias. |
| $Z,\ H,\ G$ | $n\times m$ | Linear inputs to the hidden units, ReLU outputs and active-unit mask $G=\mathbf1[Z>0]$. |
| $v,\ c$ | $m\times1,\ 1$ | Weights from hidden units to the output and the output bias. |
| $p,\ y,\ e$ | $n\times1$ | Positive-class probabilities, binary labels and derivatives of average loss with respect to output scores. |
| $\Delta$ | $n\times m$ | Derivatives with respect to hidden scores. $\mathbf1_n$ repeats biases or sums row contributions. |
| $\alpha,\ \eta$ | $1$ | Strength of the squared-weight penalty and size of a gradient step. $\Vert \cdot\Vert _F^2$ sums squared entries. |

**Model / Hypothesis Equation (Normal Form):** $p(x)=\sigma(v^\top\max(0,Wx+b)+c)$ with logistic sigmoid $\sigma$ and elementwise ReLU. Here $\sigma(z)=1/(1+e^{-z})$. The positive part $[Z]_+$ replaces negative values by zero. The symbol $\odot$ multiplies corresponding entries.

**Loss / Objective Function:** For binary $y$ minimize $L=-\sum_i[y_i\log p_i+(1-y_i)\log(1-p_i)]/n$. The notebook’s quick fit adds $\alpha(\|W\|_F^2+\|v\|^2)/(2n)$ for L2 strength $\alpha$.

**How the equations follow**

First compute $Z$ and replace each negative entry by zero. Then the sigmoid $\sigma(u)=1/(1+e^{-u})$ transforms the final linear score to a probability. The average log-loss derivative for row $i$ is $e_i=(p_i-y_i)/n$.

$$
\frac{\partial L}{\partial Z_{ij}}=e_i v_j G_{ij},\qquad \frac{\partial L}{\partial W_{jk}}=\sum_{i=1}^n e_i v_j G_{ij}X_{ik}.\tag{1}
$$

Follow the factors from the output backward. The output error reaches unit $j$ through $v_j$. An inactive unit blocks it. The input $X_{ik}$ scales the remaining effect on the weight from feature $k$. Stacking these sums yields $\Delta^\top X$. The displayed gradients omit regularization.

**Matrix form**

$$
Z=XW^\top+\mathbf1_n b^\top,\quad H=[Z]_+,\quad p=\sigma(Hv+c\mathbf1_n)\tag{2}
$$

$$
e=(p-y)/n,\quad \Delta=(ev^\top)\odot\mathbf1[Z>0]\tag{3}
$$

$$
\nabla_W L=\Delta^\top X,\quad\nabla_b L=\Delta^\top\mathbf1_n,\quad\nabla_v L=H^\top e,\quad\partial_cL=\mathbf1_n^\top e\tag{4}
$$

**Optimization / Update Rule:** Use the gradients above, adding $\alpha W/n$ and $\alpha v/n$ to weight gradients. For each parameter $\theta$ a gradient step is $\theta\leftarrow\theta-\eta\nabla_\theta L$ with step size $\eta$. L-BFGS uses these gradients to build its search direction.

**Worked example**

$$
X=\begin{bmatrix}0&0\\0&1\\1&0\\1&1\end{bmatrix},\quad W=\begin{bmatrix}1&-1\\-1&1\end{bmatrix},\quad b=0\tag{5}
$$

$$
H=\begin{bmatrix}0&0\\0&1\\1&0\\0&0\end{bmatrix},\quad H\begin{bmatrix}1\\1\end{bmatrix}-0.5\mathbf1_4=\begin{bmatrix}-0.5\\0.5\\0.5\\-0.5\end{bmatrix}\tag{6}
$$

The positive scores occur exactly on the two XOR rows. For the backward pass, each entry of the gate $\mathbf1[Z>0]$ passes the gradient only if that unit was active. The gradient of $W$ has the same $m\times d$ shape as $W$.

**Trace one matrix entry**

![Trace the input gradient through the active units. Gate transpose Gᵀ (2 by 4) times XOR inputs X (4 by 2) gives GᵀX (2 by 2). Row 1, column 1 gives 1.](../diagrams/matrix/41_mlp.svg)

In this XOR example $y=(0,1,1,0)^\top$, $v=(1,1)^\top$ and $c=-0.5$. Only the two positive rows activate a hidden unit. Each has probability error $\sigma(0.5)-1=-\sigma(-0.5)$. Therefore $\nabla_W L=-\sigma(-0.5)G^\top X/4$ for the unpenalized mean loss.

**Key Assumptions:** Inputs are well-scaled and representative. Nonlinear activations and sufficient hidden capacity are needed to capture curved boundaries.

#### Further analysis

**Can two networks agree everywhere and still have different gradient sizes?**

Scale the incoming parameters of a ReLU unit by a positive constant and divide its outgoing weight by that constant. Derive the effect on the gradients away from a kink.

<details>
<summary>Worked argument</summary>

For input $x$ define $z=w^\top x+b$, output $f=v\max(0,z)$ and upstream derivative $g=\partial L/\partial f$. Since $\max(0,cz)=c\max(0,z)$ for $c>0$, replacing $(w,b,v)$ by $(cw,cb,v/c)$ leaves $f$ fixed.

$$
\nabla_w L=gv\mathbf1[z>0]x,\qquad \frac{\partial L}{\partial v}=g\max(0,z).\tag{7}
$$

At the new parameters the first gradient shrinks by $1/c$ and the second grows by $c$. Equal functions can respond differently to the same learning rate. The calculation excludes $z=0$ where the ordinary derivative is undefined.

</details>

[Full lecture and related problem](../lectures/41_mlp.md#further-analysis)

### 5. Key Hyperparameters & Trade-offs

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| hidden_layer_sizes | Hidden capacity | Misses curved regions | Overfit and memory cost |
| alpha | Weight shrinkage | Large unstable weights | Flattens decisions |
| max_iter | Update budget | Unfinished optimization | Extra work |

**Strengths (Pros):**

- Learns useful features
- Models nonlinear interactions

**Weaknesses (Cons):**

- Nonconvex fit
- Sensitive to scaling and initialization

**Time & Space Complexity:** For $P$ parameters and $T$ full gradient evaluations, time is $O(TnP)$. Full-batch storage is $O(P+nm)$ beyond the data for fixed L-BFGS history. One prediction uses $O(P)$ time and $O(m)$ scratch.

### 6. Practical Checks & Companion Notebook

**Preprocessing Required:** Standardize numeric features on the training split. For mixed tables, add fold-fitted imputation and one-hot encoding before the estimator.

**Sanity Check:** Plot the decision boundary on the two input axes. Compare validation accuracy with logistic regression across several seeds.

**Before the experiment.** Can the two hidden units solve XOR without changing their weights? What happens if the ReLU operation is removed?

**Practice:** [Open the Colab notebook](../notebooks/41_mlp.ipynb). Compute the highlighted entry by hand, verify it in **Matrix check**, then try the **Quick fit** or the full validation experiment.

### 7. Interview / Exam One-Liners & Connections

- **Common Mistake / Gotcha:** Stacking affine layers without a nonlinear activation still produces an affine map.
- **Related Topics:** [Perceptron](40_perceptron.md) · [Radial Basis Function Networks (RBF)](42_rbf_network.md) · [Extreme Learning Machines (ELM)](43_elm.md)

#### Problems

1. What fails in this example if we remove the ReLU?
2. Scale the incoming parameters of a ReLU unit by a positive constant and divide its outgoing weight by that constant. Derive the effect on the gradients away from a kink.
3. Compare predictions and both parameter gradients before and after scaling one active unit by four.

<details>
<summary>Check your reasoning</summary>

The two columns of $XW^\top$ cancel when summed. More generally, composing affine maps without a nonlinear activation still produces an affine map, which cannot separate XOR.

</details>

[Work through problems 2 and 3 in Colab](../notebooks/41_mlp.ipynb)
