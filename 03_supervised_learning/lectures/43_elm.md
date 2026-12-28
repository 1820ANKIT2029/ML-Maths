# 03.7d · Extreme Learning Machines (ELM)

**Module 03** · Supervised Learning · Syllabus 7d · [Open the notebook](../notebooks/43_elm.ipynb)  
**Prerequisite** · [Multi-layer Perceptron (MLP)](41_mlp.md)

[Matrix form](#matrix-form) · [Worked example](#worked-matrix-example) · [Derivation](#one-factorization-fits-every-output) · [Further analysis](#further-analysis) · [Quick revision](#quick-revision)

An extreme learning machine draws a random hidden layer once and keeps it fixed. Only the output weights are estimated from labels. Reuse the same random map at prediction time.

**How much can a network learn if its hidden weights never change?**

![A 100 by 2 input matrix passes through 20 fixed random units. The resulting 100 by 20 hidden matrix feeds a fitted 20 by 1 coefficient vector to produce 100 predictions.](../diagrams/43_elm.svg)

*The hidden layer has 40 random input weights and 20 random biases. This example fits only the 20 output weights, and reuses the same hidden map at prediction time.*

## Train only the output layer of a neural network

A conventional multilayer perceptron adapts hidden weights by sending prediction errors backward through the network. An extreme learning machine (ELM) draws a set of hidden weights and biases once and keeps them unchanged. Each input now produces a row of nonlinear features. Training estimates how to combine those features.

### Trace the dimensions

For $n$ rows, $d$ input columns and $m$ hidden units, draw $W\in\mathbb R^{d\times m}$ and $b\in\mathbb R^m$. A unit outputs $\tanh(x^\top w_j+b_j)$, a smooth value between −1 and 1.

$$
X_{n\times d}W_{d\times m}+\mathbf1_{n\times1}b^\top_{1\times m}
\longrightarrow H_{n\times m}
\longrightarrow H\beta\in\mathbb R^n.\tag{1}
$$

For 100 observations, two features and 20 hidden units, there are 40 random input weights and 20 random biases. The no-intercept readout needs only 20 fitted coefficients. At prediction time use the original random weights. Drawing new ones would change the meaning of every fitted coefficient.

### Why use ridge for the readout?

Two units with similar weights can produce nearly identical columns of $H$. Several units with very large inputs may also saturate near the same constant. Solving for their coefficients without regularization can amplify small perturbations. A positive penalty controls this sensitivity. When $m$ is much larger than $n$, the dual form in the exercise can save memory.

Training is inexpensive when the hidden matrix is modest, but the basis may miss useful structure. Compare several seeds on the same validation rows before selecting a width.

## Matrix form

For $X\in\mathbb R^{n\times d}$ draw $W\in\mathbb R^{d\times m}$ and $b\in\mathbb R^m$. The hidden matrix $H$ has $m$ columns. For $K$ outputs let $Y$ have shape $n\times K$ and the readout $B$ have shape $m\times K$. The two ridge systems agree for $\lambda>0$.

$$
H=\tanh(XW+\mathbf1_n b^\top),\quad (H^\top H+\lambda I_m)B=H^\top Y\tag{2}
$$

$$
(HH^\top+\lambda I_n)A=Y,\quad B=H^\top A,\qquad \hat Y_*=H_*B\tag{3}
$$

Multiplying the dual system by $H^\top$ yields the primal equations for $B=H^\top A$. The hidden map stays fixed in both calculations. Choose the smaller linear system when memory is limited.

### Fit a readout on the frozen layer

Draw hidden weights and biases once, independent of labels. Freeze them.

For one output, let $\beta$ denote the single column of $B$ and $y$ the single column of $Y$. Solve $\min_\beta\|H\beta-y\|^2+\lambda\|\beta\|^2$. Its gradient is $2H^\top H\beta-2H^\top y+2\lambda\beta$.

A positive penalty gives a unique solution.

For $\lambda=0$ use the minimum-norm least squares solution $H^+y$. The inverse expression below assumes $\lambda>0$ or full column rank.

Only the readout is optimized, so representation quality depends on the random draw and feature scale.

$$
H=\tanh(XW+\mathbf1 b^\top),\qquad \beta=(H^\top H+\lambda I)^{-1}H^\top y\tag{4}
$$

## Worked matrix example

$$
H=\begin{bmatrix}0\\0.5\end{bmatrix},\quad Y=\begin{bmatrix}0\\2\end{bmatrix},\quad\lambda=0.25\tag{5}
$$

$$
(0.25+0.25)B=[1]\quad\Longrightarrow\quad B=[2],\quad HB=\begin{bmatrix}0\\1\end{bmatrix}\tag{6}
$$

This single unit can be obtained from inputs 0 and 1 with zero bias and weight $\operatorname{atanh}(0.5)$. Removing the penalty would give weight 4 and interpolate both rows. With more units than examples, consider the $n\times n$ dual system.

<details>
<summary>Check the arithmetic with scalar equations</summary>

For scalar inputs $(0,1)$ choose one fixed weight $\operatorname{atanh}(.5)$ and zero bias. Hidden outputs are $(0,.5)$. For targets $(0,2)$ and $\lambda=.25$ the numerator is 1 and denominator $.25+.25=.5$. Thus $\beta=2$ and predictions are $(0,1)$. Without shrinkage the weight would be 4.

</details>

## One factorization fits every output

For a frozen hidden matrix $H$ and target table $Y$, minimize a joint squared loss over the readout $B$. The Frobenius norm sums the squared entries of a matrix.

$$
J(B)=\tfrac12\|HB-Y\|_F^2+\tfrac{\lambda}{2}\|B\|_F^2.\tag{7}
$$

Put $E=HB-Y$. Since $dE=H\,dB$, the trace form of the differential is

$$
\begin{aligned}
dJ&=\operatorname{tr}(E^\top H\,dB)+\lambda\operatorname{tr}(B^\top dB)\\
&=\operatorname{tr}\left[(H^\top E+\lambda B)^\top dB\right].
\end{aligned}\tag{8}
$$

The gradient has shape $m\times K$, matching $B$. Its zero gives a single $m\times m$ system with $K$ right-hand sides. Factor the system once and solve for all columns. For $m\gg n$, solve the equivalent $n\times n$ system from the matrix form.

For the two-output illustration, choose hidden rows $(1/2,0)$ and $(0,1/2)$ and targets $(1,2)$ and $(2,0)$. Then $H^\top H=I_2/4$. With $\lambda=1/4$, the coefficient matrix is $I_2/2$, so $B=2H^\top Y=Y$. Each fitted output is half its target. Without a penalty, a rank-deficient hidden matrix requires an explicit choice such as minimum-norm least squares.

### Trace one matrix entry

![Share one hidden representation across outputs. Hidden transpose (2 by 2) times Two target columns (2 by 2) gives HᵀY (2 by 2). Row 1, column 2 gives 1.](../diagrams/matrix/43_elm.svg)

The same hidden unit contributes to both targets. Each target has its own column in the readout solve.

## Further analysis

**Can copying a hidden unit change a regularized prediction?**

Duplicate a fixed random feature while keeping the readout penalty unchanged. Determine how its effective penalty changes and how to restore the original predictions.

Let $h$ be a fixed hidden column and $s$ its total output weight. For $m$ copies, any weights summing to $s$ produce the same vector $hs$. Cauchy–Schwarz implies

$$
\sum_{j=1}^m w_j^2\ge\frac{(\sum_jw_j)^2}{m}=\frac{s^2}{m}.\tag{9}
$$

The minimum occurs at $w_j=s/m$. With a fixed positive penalty $\lambda$ the effective coefficient penalty becomes $\lambda/m$. Multiplying the penalty by $m$ restores the one-feature fit in this example. With many features, duplicating only one changes relative penalties.

**Implementation problem.** Fit a one-column readout and its duplicated version. Check the prediction equality after adjusting regularization.

[Companion problem set](../notebooks/43_elm.ipynb) · [Study note](../notes/43_elm.md#problems)

**Connection to [Ridge Regression (L2)](02_ridge_regression.md).** How does copying a column change the nonzero singular value and the implied shrinkage?

## Quick revision

**What to remember.** An extreme learning machine fixes its hidden features and solves for the readout.

**Recall.** Why can two runs differ even when the output solve is exact?

<details>
<summary>Check your answer</summary>

Different random draws change the feature matrix and the available functions. For an architecture comparison, hold validation rows fixed and repeat across several random seeds.

</details>

[Matrix notation](../REVISION.md#matrix-notation) · [All revision topics](../REVISION.md) · [Practice in Colab](../notebooks/43_elm.ipynb)

## Notebook experiment

Keep four hidden units and change only the random seed. Do the resulting fits agree between the measured points?

<details>
<summary>How to interpret the experiment</summary>

The target and optimizer are identical across runs. Any difference comes from the sampled features. The same hidden mapping is reused for fitting and plotting within each run. Increasing width gives the readout more candidate features but also enlarges the solve.

</details>

### From the example to a fitted model

A single control changes a response through a quadratic trend and a sinusoidal term. This shared example lets you compare smooth curves and tree-based steps across lessons.

$$
\hat h_k(x)=(\hat f_k\circ\hat\phi_k)(x)\tag{10}
$$

On each training fold, estimate feature means and standard deviations for scaling. Learn random hidden parameters and fitted output coefficients using only the training fold. Apply the frozen pipeline to its validation rows and compare **RMSE** across the same folds. Use fixed random features and vary width. Repeat with another seed to see how much of the apparent improvement survives.

<details>
<summary>Formal prediction problem and risk</summary>

For independent pairs $(X,Y)\sim P$ on $\mathbb R^d\times\mathbb R$, consider linear readouts on fixed random features. Use squared prediction error $(y-\hat y)^2$. For a candidate rule $h\in\mathcal H$, $R$ averages over new draws from $P$ and $\hat R_n$ averages over the $n$ observations.

$$
R(h)=\mathbb E_P[\ell(Y,h(X))],\qquad
\hat R_n(h)=\frac1n\sum_{i=1}^n\ell(y_i,h(x_i)).\tag{11}
$$

</details>

## Cost and failure modes

For $m$ units the dense primal method takes $O(ndm+nm^2+m^3)$ time and $O(nm+dm+m^2)$ storage. Avoid explicit inversion. Saturated units or strongly correlated columns waste capacity. Repeat across seeds and compare with trained hidden layers.

## Check your understanding

1. Derive the dual readout solve for many more units than rows.
2. Double the hidden weight scale. Measure how often the units saturate. Use only training and validation rows for this experiment.

<details>
<summary>Check your answer to exercise 1</summary>

For $\lambda>0$ solve $(HH^\top+\lambda I)a=y$ and set $\beta=H^\top a$. Multiplying the dual equation by $H^\top$ gives the primal normal equations. The solve now has size $n$ instead of the hidden width.

</details>

[Compare with Radial Basis Function Networks (RBF)](42_rbf_network.md) · [Pipeline concepts](../../12_ml_pipeline_concepts/README.md) · [Module index](../README.md)
