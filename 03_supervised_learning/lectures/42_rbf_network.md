# 03.7c · Radial Basis Function Networks (RBF)

**Module 03** · Supervised Learning · Syllabus 7c · [Open the notebook](../notebooks/42_rbf_network.ipynb)  
**Prerequisite** · [Kernel Ridge Regression](22_kernel_ridge.md)

[Matrix form](#matrix-form) · [Worked example](#worked-matrix-example) · [Derivation](#distinguish-a-radial-network-from-kernel-ridge-regression) · [Further analysis](#further-analysis) · [Quick revision](#quick-revision)

A radial basis network transforms each row into responses to nearby centers. With centers and widths fixed, predicting the target becomes a linear regression on those responses.

**Can a few localized bumps approximate a curved function?**

![A positive Gaussian at 0 with weight 4/3 and a negative Gaussian at 1 with weight −2/3 sum to 1 at zero and cancel at one.](../diagrams/42_rbf_network.svg)

*The visible dips come from signed readout weights. At the second center, contributions of +2/3 and −2/3 cancel exactly.*

## Learn a response from local regions

A radial basis function (RBF) network represents a curve by combining localized responses. Think of a calibration point where a measurement is especially informative. A hidden unit centered there responds most strongly nearby and weakly far away.

For center $c_j$ and input $x$, choose a Gaussian response

$$
\phi_j(x)=\exp\left(-\frac{\|x-c_j\|^2}{2s^2}\right),
\qquad \hat y(x)=b+\sum_{j=1}^m w_j\phi_j(x).\tag{1}
$$

The width $s$ is in input-distance units. The equivalent parameter $\gamma=1/(2s^2)$ becomes larger when the response is narrower. At the center the response is always one. One width away it is about 0.607. A negative readout weight subtracts a bump.

### Separate placement, width and height

1. **Placement.** Choose $m$ centers using only training inputs. The lab uses K-means to place centers near concentrations of examples. Its transform returns distances, which must still be converted to Gaussian responses.
2. **Width.** Convert the distance matrix to a feature matrix $\Phi$ of shape $n\times m$. Very wide units look alike. Very narrow ones can leave almost no activation between centers.
3. **Height.** Use the target values to fit the output weights. With centers and widths fixed, this is a linear regression problem on the new columns.

Unlike a normalized neighbor average, the activations need not sum to one. Far from all centers a network with an intercept tends to $b$. In the two-center hand calculation $b=0$. The larger lab fits an intercept.

## Matrix form

Let $X$ have $n$ rows and $d$ columns. Collect $m$ centers in $C\in\mathbb R^{m\times d}$. Let $u_i=\|x_i\|^2$ and $v_j=\|c_j\|^2$. Squared distances $D$ and responses $\Phi$ have shape $n\times m$. Use a readout without an intercept.

$$
D=u\mathbf1_m^\top+\mathbf1_n v^\top-2XC^\top,\qquad \Phi=\exp(-\gamma D)\tag{2}
$$

$$
(\Phi^\top\Phi+\lambda I_m)w=\Phi^\top y,\qquad\hat y_*=\Phi_*w\tag{3}
$$

The distance formula expands $\|x_i-c_j\|^2=\|x_i\|^2+\|c_j\|^2-2x_i^\top c_j$. In floating point, clip tiny negative roundoff values to zero before computing the responses.

### Solve for the output weights

Choose centers from training features, for example by clustering. A Gaussian unit peaks at its center and falls to $e^{-1}$ at distance $1/\sqrt\gamma$.

For fixed centers and widths, minimize $\|\Phi w-y\|^2+\lambda\|w\|^2$. Differentiate to get $2\Phi^\top(\Phi w-y)+2\lambda w=0$.

Rearranging yields the readout solve.

With few centers, the network has a compact explicit feature representation. A penalty on readout weights here differs from a kernel ridge penalty on function norm.

## Worked matrix example

$$
X=C=\begin{bmatrix}0\\1\end{bmatrix},\quad D=\begin{bmatrix}0&1\\1&0\end{bmatrix},\quad \gamma=\log 2\tag{4}
$$

$$
\Phi=\begin{bmatrix}1&1/2\\1/2&1\end{bmatrix},\quad \Phi w=\begin{bmatrix}1\\0\end{bmatrix}\quad\Longrightarrow\quad w=\begin{bmatrix}4/3\\-2/3\end{bmatrix}\tag{5}
$$

Here $\lambda=0$ and the square design is invertible, so exact interpolation is possible. At $x=0.5$ both squared distances are $1/4$. The fitted output is $(2/3)2^{-1/4}$.

### What happens far from the inputs?

At $x=3$ the two responses are $2^{-9}$ and $2^{-4}$. Their weighted sum is $(4/3)/512-(2/3)/16=-5/128$. Both basis responses are positive, yet the negative readout weight makes the prediction slightly negative. Farther away both terms approach zero.

## Distinguish a radial network from kernel ridge regression

For fixed centers, each observation becomes a row of $\Phi$. With a positive readout penalty and no intercept, solve the ridge normal equations and insert the solution into the training predictions.

$$
\hat y=\Phi(\Phi^\top\Phi+\lambda I_m)^{-1}\Phi^\top y.\tag{6}
$$

The identity $(\Phi\Phi^\top+\lambda I_n)\Phi=\Phi(\Phi^\top\Phi+\lambda I_m)$ lets us move the solve into sample space. Put $G=\Phi\Phi^\top$. Then

$$
\hat y=G(G+\lambda I_n)^{-1}y,\qquad
G_{ij}=\sum_l\phi_l(x_i)\phi_l(x_j).\tag{7}
$$

This network induces a kernel by taking dot products of its response vectors. Even if every training input is a center, this induced kernel generally differs from the original radial similarity. If $\Phi=K$ is symmetric, $G=K^2$.

In the hand example, $K$ has eigenvalues $3/2$ and $1/2$. The induced matrix has eigenvalues $9/4$ and $1/4$. With $\lambda=1/2$ the contrasting direction retains $(1/4)/(1/4+1/2)=1/3$ of its magnitude. Kernel ridge with the original $K$ retains $1/2$. This difference comes from which weights receive the quadratic penalty.

### Trace one matrix entry

![Compute the induced similarity between examples. Radial features Φ (2 by 2) times Feature transpose (2 by 2) gives Induced kernel (2 by 2). Row 1, column 2 gives 1.](../diagrams/matrix/42_rbf_network.svg)

The off-diagonal dot product is 1. The original radial similarity between the two inputs was only 1/2.

## Further analysis

**What happens when two radial centers almost coincide?**

For two Gaussian basis functions evaluated at their own centers, derive the condition number in terms of separation and width. Explain why large widths make a difference of responses hard to fit.

Let the centers be distance $d>0$ apart and let $s>0$ be the width. The cross activation is $a=\exp(-d^2/(2s^2))$. At the centers the design is

$$
\Phi=\begin{bmatrix}1&a\\a&1\end{bmatrix},\qquad \kappa_2(\Phi)=\frac{1+a}{1-a}.\tag{8}
$$

The sum direction has eigenvalue $1+a$ and the difference direction has eigenvalue $1-a$. Both are positive, hence also singular values. When $d/s$ approaches zero the latter vanishes. Fitting opposite responses then requires large coefficients of opposite signs.

**Implementation problem.** Compute the singular-value ratio for three widths at fixed separation and compare with the analytical expression.

[Companion problem set](../notebooks/42_rbf_network.ipynb) · [Study note](../notes/42_rbf_network.md#problems)

**Connection to [Kernel Ridge Regression](22_kernel_ridge.md).** When every center is a training point, compare the penalties on basis coefficients and on the function in kernel space.

## Quick revision

**What to remember.** A radial unit responds locally. Its width controls how far each center reaches.

**Recall.** Why can a network with positive hidden responses predict zero or a negative number?

<details>
<summary>Check your answer</summary>

The readout weights are signed. At the second center the terms $2/3$ and $-2/3$ cancel exactly.

</details>

[Matrix notation](../REVISION.md#matrix-notation) · [All revision topics](../REVISION.md) · [Practice in Colab](../notebooks/42_rbf_network.ipynb)

## Notebook experiment

Decompose the prediction into signed contributions. Why can the fitted response be zero at a point where both units are active?

<details>
<summary>How to interpret the experiment</summary>

At input 1 the first unit contributes $(4/3)(1/2)=2/3$ and the second contributes $-2/3$. Their sum is zero. The Gaussian responses are always positive, while their learned coefficients can have either sign.

</details>

### From the example to a fitted model

A single control changes a response through a quadratic trend and a sinusoidal term. This shared example lets you compare smooth curves and tree-based steps across lessons.

$$
\hat h_k(x)=(\hat f_k\circ\hat\phi_k)(x)\tag{9}
$$

On each training fold, estimate feature means and standard deviations for scaling. Learn cluster centers and readout coefficients using only the training fold. Apply the frozen pipeline to its validation rows and compare **RMSE** across the same folds. KMeans supplies distances to learned centers. Keep their count fixed and compare wide bumps with narrow ones.

<details>
<summary>Formal prediction problem and risk</summary>

For independent pairs $(X,Y)\sim P$ on $\mathbb R^d\times\mathbb R$, consider linear combinations of radial features. Use squared prediction error $(y-\hat y)^2$. For a candidate rule $h\in\mathcal H$, $R$ averages over new draws from $P$ and $\hat R_n$ averages over the $n$ observations.

$$
R(h)=\mathbb E_P[\ell(Y,h(X))],\qquad
\hat R_n(h)=\frac1n\sum_{i=1}^n\ell(y_i,h(x_i)).\tag{10}
$$

</details>

## Cost and failure modes

For $m$ fixed centers design and solve take $O(nmd+nm^2+m^3)$ time and $O(nm+m^2)$ memory. Fit centers within folds. Too-wide units give nearly identical columns and too-narrow ones vanish between centers. Monitor conditioning and use ridge.

## Check your understanding

1. Find the distance at which a unit falls to half its peak.
2. Fix width and double the number of centers. Compare design conditioning. Use only training and validation rows for this experiment.

<details>
<summary>Check your answer to exercise 1</summary>

Set $e^{-\gamma r^2}=1/2$. Taking logs and choosing a nonnegative distance gives $r=\sqrt{\log 2/\gamma}$.

</details>

[Compare with Extreme Learning Machines (ELM)](43_elm.md) · [Pipeline concepts](../../12_ml_pipeline_concepts/README.md) · [Module index](../README.md)
