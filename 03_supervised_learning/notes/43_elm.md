# 03.7d · Extreme Learning Machines (ELM)

[Module index](../README.md) · [Matrix notation](../REVISION.md#matrix-notation) · [Full lecture](../lectures/43_elm.md) · [Worked matrix example](../lectures/43_elm.md#worked-matrix-example) · [Colab notebook](../notebooks/43_elm.ipynb)

### 1. The Big Picture (What & Why)

**How much can a network learn if its hidden weights never change?**

- **What is it?** An extreme learning machine creates random hidden features once and keeps them fixed. It learns only the weights that combine those features into predictions.
- **Why do we use it?** Training every hidden weight requires iterative optimization. Freezing random nonlinear features leaves only an output regression to solve.
- **Real-World Analogy:** Start with a collection of fixed filters and learn how loudly each one should contribute.
- **Best Used For:** Fast nonlinear baselines for medium-sized dense tables where the hidden matrix fits in memory.

### 2. How It Works (Intuition & Algorithm)

1. Sample hidden weights and offsets once and freeze them.
2. Compute hidden features and solve for output weights with ridge regularization.
3. Transform each new row with the same random map and apply the fitted readout.

### 3. Visual / Diagram

```text
input X -> frozen W,b -> tanh features H --+
targets Y ---------------------------------+-> fit readout B
new x   -> same W,b   -> hidden row h -------> h times B
```

![A 100 by 2 input matrix passes through 20 fixed random units. The resulting 100 by 20 hidden matrix feeds a fitted 20 by 1 coefficient vector to produce 100 predictions.](../diagrams/43_elm.svg)

*The hidden layer has 40 random input weights and 20 random biases. This example fits only the 20 output weights, and reuses the same hidden map at prediction time.*

### 4. The Math (Normal Form & Core Equations)

**Symbols and dimensions**

A shape of $1$ means a scalar. Vectors are columns. $A^\top$ means the transpose of $A$, with rows and columns exchanged. Here $n$ counts training observations and $q$ counts new observations. The random layer has $m$ hidden units.

| Symbol | Shape | Meaning in this model |
|---|---|---|
| $X,\ W,\ b$ | $n\times d,\ d\times m,\ m\times1$ | Input rows, random weights from $d$ inputs to $m$ units and fixed random biases. |
| $H,\ H_*$ | $n\times m,\ q\times m$ | Hidden features for training rows and $q$ new inputs, computed using the same random map. |
| $Y,\ B$ | $n\times K,\ m\times K$ | Training targets and learned output weights for $K$ responses. |
| $A,\ \lambda$ | $n\times K,\ 1$ | Dual coefficients and squared-weight penalty strength. $I_m,I_n$ are identity matrices. |
| $\mathbf1_n,\ \tanh$ | $n\times1,\ \text{function}$ | Ones vector for repeating biases and the hyperbolic tangent applied to each hidden score. |

**Model / Hypothesis Equation (Normal Form):** $\hat y(x)=B^\top\tanh(W^\top x+b)$ where $W,b$ are fixed hidden parameters and $B$ holds learned output weights.

**Loss / Objective Function:** Minimize $J=\|Y-HB\|_F^2+\lambda\|B\|_F^2$, summing squared errors over rows and outputs with ridge strength $\lambda$.

**How the equations follow**

The random weights determine $H$ before any label is used. The scalar function $\tanh(z)=(e^z-e^{-z})/(e^z+e^{-z})$ keeps every activation between $-1$ and $1$. A feature at row $i$ and unit $j$ is $H_{ij}=\tanh(\sum_k X_{ik}W_{kj}+b_j)$. Holding it fixed turns training into a linear problem.

$$
\tfrac12\nabla_B J=H^\top(HB-Y)+\lambda B=0.\tag{1}
$$

Move $H^\top Y$ to the right to get the primal solve below. For $\lambda>0$ the same equation implies $B=H^\top A$ with $A=(Y-HB)/\lambda$. Substitution yields the dual solve. Both use one factorization for all $K$ target columns.

**Matrix form**

$$
H=\tanh(XW+\mathbf1_n b^\top),\quad (H^\top H+\lambda I_m)B=H^\top Y\tag{2}
$$

$$
(HH^\top+\lambda I_n)A=Y,\quad B=H^\top A,\qquad \hat Y_*=H_*B\tag{3}
$$

Multiplying the dual system by $H^\top$ yields the primal equations for $B=H^\top A$. The hidden map stays fixed in both calculations. Choose the smaller linear system when memory is limited.

**Optimization / Update Rule:** Solve the smaller displayed system. In the dual form $A$ contains one coefficient row per example. Without regularization a minimum-norm readout is $H^+Y$ using the pseudoinverse.

**Worked example**

$$
H=\begin{bmatrix}0\\0.5\end{bmatrix},\quad Y=\begin{bmatrix}0\\2\end{bmatrix},\quad\lambda=0.25\tag{4}
$$

$$
(0.25+0.25)B=[1]\quad\Longrightarrow\quad B=[2],\quad HB=\begin{bmatrix}0\\1\end{bmatrix}\tag{5}
$$

This single unit can be obtained from inputs 0 and 1 with zero bias and weight $\operatorname{atanh}(0.5)$. Removing the penalty would give weight 4 and interpolate both rows. With more units than examples, consider the $n\times n$ dual system.

**Trace one matrix entry**

![Share one hidden representation across outputs. Hidden transpose (2 by 2) times Two target columns (2 by 2) gives HᵀY (2 by 2). Row 1, column 2 gives 1.](../diagrams/matrix/43_elm.svg)

This separate two-output example uses two hidden units. The same hidden representation contributes to both targets. Each target has its own column in the readout solve.

**Key Assumptions:** Random features must vary across the input range. Too much saturation or too little diversity leaves an uninformative design.

#### Further analysis

**Can copying a hidden unit change a regularized prediction?**

Duplicate a fixed random feature while keeping the readout penalty unchanged. Determine how its effective penalty changes and how to restore the original predictions.

<details>
<summary>Worked argument</summary>

Let $h$ be a fixed hidden column and $s$ its total output weight. For $m$ copies, any weights summing to $s$ produce the same vector $hs$. Cauchy–Schwarz implies

$$
\sum_{j=1}^m w_j^2\ge\frac{(\sum_jw_j)^2}{m}=\frac{s^2}{m}.\tag{6}
$$

The minimum occurs at $w_j=s/m$. With a fixed positive penalty $\lambda$ the effective coefficient penalty becomes $\lambda/m$. Multiplying the penalty by $m$ restores the one-feature fit in this example. With many features, duplicating only one changes relative penalties.

</details>

[Full lecture and related problem](../lectures/43_elm.md#further-analysis)

### 5. Key Hyperparameters & Trade-offs

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Hidden width | Random feature count | Weak representation | Large dense solve |
| Weight scale | Tanh saturation | Almost linear | Near-binary activations |
| alpha | Readout shrinkage | Unstable coefficients | Weak readout |

**Strengths (Pros):**

- No hidden-layer backpropagation
- One factorization serves many outputs

**Weaknesses (Cons):**

- Seed-dependent accuracy
- Dense hidden matrix

**Time & Space Complexity:** For one output, primal training takes $O(ndm+nm^2+m^3)$ time and $O(nm+dm+m^2)$ space. One prediction takes $O(dm)$ time with $O(dm)$ model storage and $O(m)$ activations.

### 6. Practical Checks & Companion Notebook

**Preprocessing Required:** Standardize numeric features on the training split. For mixed tables, add fold-fitted imputation and one-hot encoding before the estimator. Freeze the random weights and offsets for all future inputs.

**Sanity Check:** Repeat the experiment across seeds and report the spread of validation MAE. Repeated predictions from one fitted model should match.

**Before the experiment.** Keep four hidden units and change only the random seed. Do the resulting fits agree between the measured points?

**Practice:** [Open the Colab notebook](../notebooks/43_elm.ipynb). Compute the highlighted entry by hand, verify it in **Matrix check**, then try the **Quick fit** or the full validation experiment.

### 7. Interview / Exam One-Liners & Connections

- **Common Mistake / Gotcha:** Drawing fresh hidden weights for test data changes the meaning of every column the readout learned.
- **Related Topics:** [Multi-layer Perceptron (MLP)](41_mlp.md) · [Radial Basis Function Networks (RBF)](42_rbf_network.md) · [Ridge Regression (L2)](02_ridge_regression.md)

#### Problems

1. Why can two runs differ even when the output solve is exact?
2. Duplicate a fixed random feature while keeping the readout penalty unchanged. Determine how its effective penalty changes and how to restore the original predictions.
3. Fit a one-column readout and its duplicated version. Check the prediction equality after adjusting regularization.

<details>
<summary>Check your reasoning</summary>

Different random draws change the feature matrix and the available functions. For an architecture comparison, hold validation rows fixed and repeat across several random seeds.

</details>

[Work through problems 2 and 3 in Colab](../notebooks/43_elm.ipynb)
