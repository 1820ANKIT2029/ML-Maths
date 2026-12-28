# 02.04 · Matrix calculus and backpropagation

[Module 02](../README.md) · [Notebook](../notebooks/04_matrix_calculus.ipynb) · [Revision](../REVISION.md)

**Why does a transpose appear in a weight gradient?** Each feature affects multiple outputs, and each weight is reused across examples. A transpose collects those contributions. We will derive the result by matching shapes and then test a weight far from the top-left corner.

## Jacobians map small changes

Use column vectors for a single example. For $g:\mathbb R^d\to\mathbb R^k$, let the **Jacobian** have entries $J_{ij}=\partial g_i/\partial x_j$. At a differentiable point,

$$
g(x+\delta x)=g(x)+J_g(x)\,\delta x+o(\lVert\delta x\rVert_2).
$$

The Jacobian is $k\times d$. A **differential** $dg=J_g\,dx$ denotes only the linear part of this change. For $z=g(x)$ followed by a scalar loss $L(z)$, write the scalar differential using column gradients.

$$
dL=(\nabla_z L)^\top dz
=(\nabla_z L)^\top J_g\,dx
=(J_g^\top\nabla_z L)^\top dx.
$$

The coefficient of $dx$ gives $\nabla_x L=J_g^\top\nabla_z L$. Forward changes follow $J_g$. Reverse gradients follow $J_g^\top$. For a chain of functions, repeated application avoids storing one enormous Jacobian.

For a twice differentiable scalar function, the Jacobian of its gradient is the **Hessian**. The product of the Hessian and a direction gives the first-order change in the gradient along that direction.

## A scalar pairing for matrices

For matrices $B,C$ of the same shape, multiply matching entries and sum. This is the Frobenius inner product,

$$
\langle B,C\rangle_F=\sum_{ij}B_{ij}C_{ij}
=\operatorname{tr}(B^\top C).
$$

The trace is the diagonal sum of a square matrix. Since $\operatorname{tr}(MN)=\sum_{ij}M_{ij}N_{ji}=\operatorname{tr}(NM)$ for compatible rectangular factors, a cyclic rotation preserves a trace. For example, $\operatorname{tr}(BCD)=\operatorname{tr}(DBC)$. Swapping just two adjacent factors generally changes the value or breaks the shapes.

Define the matrix gradient by $dL=\operatorname{tr}((\nabla_W L)^\top dW)$ when only $W$ varies. This formula pairs each weight perturbation with the corresponding partial derivative. To read off the gradient, put $dW$ last in the trace and transpose its coefficient.

## Differentiate two connected layers

Each row is now one example. Fit a two-layer **linear** model with an output bias and half the mean squared row norm as its objective.

$$
H=XW,\qquad Z=HU+\mathbf1 b^\top,\qquad
R=Z-Y,\qquad L=\frac{\lVert R\rVert_F^2}{2n}.
$$

| Quantity | Shape | Role |
|---|---|---|
| $X$ | $n\times d$ | Fixed input rows |
| $W$ | $d\times h$ | Shared feature weights |
| $H$ | $n\times h$ | Hidden rows |
| $U$ | $h\times k$ | Output weights |
| $b,\mathbf1$ | $k\times1$, $n\times1$ | Shared output offsets and column of ones |
| $Z,Y,R$ | $n\times k$ | Predictions, targets and prediction minus target |

**Check the sign.** Here $R=Z-Y$, the negative of the residual convention in [least squares](01_linear_algebra.md). Using $Y-Z$ would introduce a minus sign when differentiating the residual.

### 1. Differentiate the loss

For fixed targets, $dR=dZ$. Differentiating each squared entry cancels the factor of two.

$$
dL=\frac1n\sum_{ij}R_{ij}\,dZ_{ij}
=\operatorname{tr}(G^\top dZ),\qquad G=\frac{R}{n}.
$$

This convention averages over examples and sums over output coordinates. If you instead report the mean of every squared entry, its derivative is $2R/(nk)$. A finite-difference check must use the same scalar loss as the analytic gradient.

### 2. Apply the product rule

Expand $(W+dW)(U+dU)$. The product $dW\,dU$ is second order, so the first-order change in the output is

$$
dZ=X\,dW\,U+H\,dU+\mathbf1\,db^\top.
$$

Substitute this expression into $dL$. Rotate the first trace to place $dW$ last. Use $\operatorname{tr}(v\,db^\top)=v^\top db$ for the bias term.

$$
\begin{aligned}
dL
&=\operatorname{tr}(G^\top X\,dW\,U)
+\operatorname{tr}(G^\top H\,dU)
+\operatorname{tr}(G^\top\mathbf1\,db^\top)\\
&=\operatorname{tr}(UG^\top X\,dW)
+\operatorname{tr}(G^\top H\,dU)
+(G^\top\mathbf1)^\top db.
\end{aligned}
$$

### 3. Read off all three gradients

$$
\nabla_W L=X^\top G U^\top,\qquad
\nabla_U L=H^\top G,\qquad
\nabla_b L=G^\top\mathbf1.
$$

To compute the first expression efficiently, send $G$ back through $U^\top$ to obtain the hidden gradient. Then multiply by $X^\top$ to sum over examples. In index form,

$$
\frac{\partial L}{\partial W_{jq}}
=\sum_{i=1}^n X_{ij}\sum_{\ell=1}^k G_{i\ell}U_{q\ell}.
$$

The inner sum collects the outputs touched by hidden coordinate $q$. The outer sum collects rows that used $W_{jq}$. The bias is shared across all rows, which is why its gradient contains a row sum.

## Worked example with rectangular weights

The three routes from [linear algebra](01_linear_algebra.md) now have two targets each. Set $n=3,d=2,h=3,k=2$, $b=(0,0)^\top$ and

$$
X=\begin{bmatrix}1&0\\1&1\\0&1\end{bmatrix},\quad
W=\begin{bmatrix}1&0&1\\0&1&-1\end{bmatrix},\quad
U=\begin{bmatrix}1&0\\0&1\\1&1\end{bmatrix},\quad
Y=\begin{bmatrix}1&0\\1&1\\0&0\end{bmatrix}.
$$

The second input activates both features, so its hidden row is the sum of the two rows of $W$.

$$
H=\begin{bmatrix}1&0&1\\1&1&0\\0&1&-1\end{bmatrix},\qquad
Z=\begin{bmatrix}2&1\\1&1\\-1&0\end{bmatrix},\qquad
R=\begin{bmatrix}1&1\\0&0\\-1&0\end{bmatrix}.
$$

Three entries have squared error one. The loss is $3/(2\cdot3)=1/2$. To keep the arithmetic legible, multiply the gradients by $n=3$.

$$
3\nabla_W L=\begin{bmatrix}1&1&2\\-1&0&-1\end{bmatrix},\quad
3\nabla_U L=\begin{bmatrix}1&1\\-1&0\\2&1\end{bmatrix},\quad
3\nabla_b L=\begin{bmatrix}0\\1\end{bmatrix}.
$$

### Check one weight without reusing the derivative formula

Increase $W_{13}$ by $t$, counting indices from one. Only the first two examples have first input equal to one. Both their third hidden coordinates increase by $t$. Row three of $U$ is $(1,1)$, so both outputs on these two rows increase by $t$. The final row does not change. Recompute the loss directly.

$$
L(t)=\frac{2(1+t)^2+2t^2+1}{6}
=\frac12+\frac23t+\frac23t^2.
$$

The coefficient of $t$ is $2/3$, exactly the predicted derivative. The second derivative along this coordinate is $4/3$. For an arbitrary matrix direction $D$, with $U,b$ fixed, differentiating $X^\top R U^\top/n$ in that direction gives the Hessian action

$$
\mathcal H_W[D]=\frac{X^\top X D U U^\top}{n}.
$$

Its pairing with $D$ is $\lVert XDU\rVert_F^2/n\ge0$. The loss is convex in $W$ for fixed $U$. Joint optimization of both factors is a different problem because the factors multiply each other.

## Extending the derivation

For an elementwise activation $H=f(XW)$, the hidden differential becomes $dH=f'(XW)\odot(X\,dW)$. Moving the elementwise factor to the other side of the Frobenius pairing yields

$$
\nabla_W L=X^\top\big[(GU^\top)\odot f'(XW)\big].
$$

An operation such as softmax mixes coordinates and needs its own Jacobian action. For numerical checks, keep parameters and inputs fixed, avoid activation kinks and compute all analytic gradients before updating either factor. The dense reverse sweep takes $O(nh(d+k))$ operations and reuses hidden values from the forward pass.

**Applications** · [Backpropagation](../../06_deep_learning/notes/04_backpropagation.md) · [Softmax regression](../../03_supervised_learning/notes/06_softmax_regression.md) · [Low-rank adaptation](../../15_llm_engineering/notes/03_adaptation.md)

## Exercises to solve independently

1. Replace the loss by the mean over all squared entries and use **three** output coordinates. Derive the scaling of every gradient. Why could the original two-output case hide a normalization error?
2. Use $H=\tanh(XW)$. Derive the bias gradient for a new bias added just before the activation. Check its second entry by perturbing only that bias.
3. For a nonzero scalar $c$, replace $W$ by $cW$ and $U$ by $U/c$ in the linear model. Prove that predictions agree. How do the two weight gradients change, and what does this imply about a fixed learning rate?
