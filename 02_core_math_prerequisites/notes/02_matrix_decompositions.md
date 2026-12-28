# 02.02 · Choosing a matrix decomposition

[Module 02](../README.md) · [Notebook](../notebooks/02_matrix_decompositions.ipynb) · [Revision](../REVISION.md)

**How do you fit a line, detect redundant features and compress a model with the same matrix?** Each factorization preserves different structure. Start with the [two-zone design](01_linear_algebra.md) and ask what you need from it.

$$
A=\begin{bmatrix}1&0\\1&1\\0&1\end{bmatrix},\qquad
y=\begin{bmatrix}2\\1\\2\end{bmatrix},\qquad
G=A^\top A=\begin{bmatrix}2&1\\1&2\end{bmatrix}.
$$

| Goal | Factorization | Check |
|---|---|---|
| Solve a tall, full-column-rank least-squares problem | Thin QR of $A$ | $Q^\top Q=I$ and $QR=A$ |
| Identify directions of a real symmetric matrix | Eigendecomposition of $G$ | $Gv_j=\lambda_j v_j$ |
| Inspect rank or build a low-rank approximation | Singular value decomposition of $A$ | Reconstruct $A$ and measure the discarded energy |
| Solve with a symmetric positive definite matrix | Cholesky of $G$ | $LL^\top=G$ with positive diagonal entries |

## QR turns least squares into a triangular solve

Let $A=[a_1,a_2]$. Form $q_1=a_1/\lVert a_1\rVert_2=(1,1,0)^\top/\sqrt2$. Subtract the projection of $a_2$ onto $q_1$ before normalizing the remainder.

$$
\begin{aligned}
r_{12}&=q_1^\top a_2=1/\sqrt2,\\
u_2&=a_2-q_1r_{12}=(-1/2,1/2,1)^\top,\\
r_{22}&=\lVert u_2\rVert_2=\sqrt{3/2},\qquad
q_2=u_2/r_{22}=(-1,1,2)^\top/\sqrt6.
\end{aligned}
$$

Thus $Q=[q_1,q_2]$ has orthonormal columns and $A=QR$, with

$$
R=\begin{bmatrix}\sqrt2&1/\sqrt2\\0&\sqrt{3/2}\end{bmatrix}.
$$

For $A\in\mathbb R^{n\times d}$ with $n\ge d$ and full column rank, thin $Q$ has shape $n\times d$ and $R$ is invertible of shape $d\times d$. Decompose the residual into a part perpendicular to the columns and a part within their span.

$$
\begin{aligned}
y-QRw&=(I-QQ^\top)y+Q(Q^\top y-Rw),\\
\lVert y-Aw\rVert_2^2
&=\lVert(I-QQ^\top)y\rVert_2^2+\lVert Q^\top y-Rw\rVert_2^2.
\end{aligned}
$$

The cross term vanishes because $(I-QQ^\top)Q=0$. The first squared length is fixed. Set the second to zero by solving $Rw=Q^\top y$. Here $Q^\top y=(3/\sqrt2,3/\sqrt6)^\top$. The bottom row gives $w_2=1$, and substitution into the first gives $w_1=1$.

If a residual column $u_j$ vanishes during orthogonalization, it has no new direction. For computation, use a library QR based on orthogonal transformations. For uncertain rank, use pivoting or inspect singular values.

## Eigenvectors reveal what the Gram matrix stretches

A real symmetric matrix $G$ has an orthonormal basis of eigenvectors. To see why, maximize $x^\top Gx$ on the unit sphere. A maximizer $v$ exists by continuity and compactness. For any $h$ perpendicular to $v$, perturb along the sphere. At $t=0$,

$$
0=\left.\frac{d}{dt}\frac{(v+th)^\top G(v+th)}{1+t^2\lVert h\rVert_2^2}\right|_{t=0}
=2h^\top Gv.
$$

Thus $Gv$ is parallel to $v$. Symmetry gives $v^\top Gh=(Gv)^\top h=0$, so $G$ maps the orthogonal complement of $v$ to itself. Repeat there, reducing the dimension by one at each step until the basis is complete.

The Gram matrix $G=A^\top A$ is symmetric and positive semidefinite because $x^\top Gx=\lVert Ax\rVert_2^2\ge0$. It is **positive definite** exactly when $A$ has no nonzero null vector.

Solve $\det(G-\lambda I)=(2-\lambda)^2-1=0$ to find $3$ and $1$. The equation $Gv=3v$ requires equal coordinates. The equation $Gv=v$ requires opposite coordinates. Normalizing gives

$$
v_1=\frac{1}{\sqrt2}(1,1)^\top,\quad
v_2=\frac{1}{\sqrt2}(1,-1)^\top,\quad
G=V\begin{bmatrix}3&0\\0&1\end{bmatrix}V^\top,\quad V=[v_1,v_2].
$$

For a unit vector $x=c_1v_1+c_2v_2$, the squared output length is $3c_1^2+c_2^2$ and $c_1^2+c_2^2=1$. The common-zone direction therefore produces the greatest stretch.

**PCA caveat.** These are directions of the raw design. For principal components, subtract training column means before computing the covariance $A_c^\top A_c/(n-1)$. Centering changes this example's leading direction. Use the training means again for future rows.

## SVD connects the input and output spaces

For each positive eigenvalue $\lambda_j$ of $A^\top A$, set $\sigma_j=\sqrt{\lambda_j}$ and $u_j=Av_j/\sigma_j$. With $v_i^\top v_j$ equal to one for $i=j$ and zero otherwise,

$$
u_i^\top u_j=\frac{v_i^\top A^\top A v_j}{\sigma_i\sigma_j}
=\frac{\lambda_j v_i^\top v_j}{\sigma_i\sigma_j}.
$$

So the $u_j$ are orthonormal. Any remaining zero-eigenvalue directions lie in $\ker A$. Expanding each input in the right eigenbasis gives the compact SVD

$$
A=U\Sigma V^\top=\sum_{j=1}^{r}\sigma_j u_jv_j^\top,
\qquad r=\operatorname{rank}(A).
$$

Here $U$ has shape $n\times r$, $V$ has shape $d\times r$, and $\Sigma$ is $r\times r$. For our example the singular values are $\sqrt3,1$ and the left vectors are $(1,2,1)^\top/\sqrt6$ and $(1,0,-1)^\top/\sqrt2$.

### Why does centered SVD recover PCA?

Let $X$ have $n>1$ rows and let $\bar x$ be the training mean as a column vector. Take the compact SVD of the centered matrix $X_c=X-\mathbf1\bar x^\top=U_c\Sigma_c V_c^\top$. Multiplication cancels $U_c^\top U_c=I$ in the sample covariance,

$$
C=\frac{X_c^\top X_c}{n-1}
=V_c\frac{\Sigma_c^2}{n-1}V_c^\top.
$$

The variance of the scalar scores $X_cv$ along any unit direction $v$ is

$$
v^\top C v=\sum_{j=1}^r\frac{\sigma_{c,j}^2}{n-1}(v_{c,j}^\top v)^2.
$$

The squared projections sum to at most one. For positive rank the first right singular vector therefore attains the largest possible variance, $\sigma_{c,1}^2/(n-1)$. Ties give a whole subspace of maximizing directions. If every row is identical, every direction has zero variance. For a nonconstant design, the fraction explained by the first component is $\sigma_{c,1}^2/\sum_j\sigma_{c,j}^2$.

**Check the effect of centering.** Let the rows be $(9,0),(10,2),(11,0)$. The centered columns are orthogonal and have squared lengths $2$ and $8/3$. Their sample variances are $1$ and $4/3$. PCA keeps the second axis and explains $4/7$ of the variance. Adding another 100 to every first coordinate leaves this result unchanged. A raw SVD instead sees the large offset.

### What is lost by keeping one direction?

Keeping only $\sigma_1 u_1v_1^\top$ gives

$$
A_1=\begin{bmatrix}1/2&1/2\\1&1\\1/2&1/2\end{bmatrix},
\qquad
\lVert A-A_1\rVert_F^2=4(1/2)^2=1=\sigma_2^2.
$$

The squared Frobenius norm is the sum of squared entries. To see why a rank-one fit cannot do better, fix a unit right direction $v$ and approximate $A$ by $bv^\top$. Expanding the error gives

$$
\lVert A-bv^\top\rVert_F^2
=\lVert A\rVert_F^2-\lVert Av\rVert_2^2+\lVert b-Av\rVert_2^2.
$$

The best $b$ is $Av$. The remaining error is smallest when $v$ maximizes the stretch, which we just proved is $v_1$. This fit merges the two columns completely. It preserves the effect of common movement but loses the contrast between zones.

**Solving with the SVD.** For a least-squares fit, the projected target has coordinates $u_j^\top y$. Divide each by its positive singular value and map back to get the minimum-norm coefficients $\hat w=\sum_{j=1}^r v_j(u_j^\top y)/\sigma_j$. Extra null-space components increase the coefficient norm without changing predictions. A small nonzero singular value can amplify noise in $y$.

## Cholesky exploits positive definiteness

For a symmetric positive definite matrix $G$, write $G=LL^\top$ with $L$ lower triangular and positive on the diagonal. Why do positive pivots persist? Partition $G$ at its first entry $a>0$ and eliminate one column,

$$
G=\begin{bmatrix}a&b^\top\\ b&C\end{bmatrix}
=\begin{bmatrix}\sqrt a\\b/\sqrt a\end{bmatrix}
\begin{bmatrix}\sqrt a&b^\top/\sqrt a\end{bmatrix}
+\begin{bmatrix}0&0\\0&C-bb^\top/a\end{bmatrix}.
$$

For any nonzero $z$, the vector $x=(-b^\top z/a,z^\top)^\top$ cancels the first term in the quadratic form. Thus $z^\top(C-bb^\top/a)z=x^\top Gx>0$. Factor this smaller positive definite block recursively until only a positive scalar remains. Each step fixes the positive diagonal entry and the column below it, which also proves uniqueness.

Match the three distinct entries of our matrix.

$$
\ell_{11}^2=2,\qquad
\ell_{21}\ell_{11}=1,\qquad
\ell_{21}^2+\ell_{22}^2=2.
$$

The solution is $L=\begin{bmatrix}\sqrt2&0\\1/\sqrt2&\sqrt{3/2}\end{bmatrix}=R^\top$. This agreement follows from $G=R^\top Q^\top QR=R^\top R$ and the positive diagonal of this $R$. To solve $Gw=b$, first solve $Lt=b$, then $L^\top w=t$.

**Numerical decision.** If $A$ has full column rank, its spectral condition number is $\kappa_2(A)=\sigma_1/\sigma_d$. Forming $G$ squares this number. In this example it rises from $\sqrt3$ to $3$. For a nearly redundant design, solve from $A$ directly by QR or SVD. When a positive definite matrix is already available, as in a regularized covariance calculation, Cholesky is a natural choice.

For dense $n\ge d$, thin QR and an economy SVD both cost $O(nd^2)$ arithmetic, with different constants. Factoring a given $d\times d$ matrix by Cholesky costs $O(d^3)$ and each subsequent triangular solve costs $O(d^2)$. Compare reconstruction errors and subspaces across implementations. Singular-vector signs can flip, and repeated singular values allow rotations within their subspace.

**Applications** · [PCA](../../04_unsupervised_learning/notes/12_pca.md) · [SVD](../../04_unsupervised_learning/notes/21_svd.md) · [Model compression](../../16_model_compression_deployment/notes/01_model_compression.md)

## Exercises to solve independently

1. Center both columns of the route design. Compute the new covariance and show which of $v_1,v_2$ now gives the larger variance.
2. Replace $a_2$ by $a_1+\epsilon a_2$. Derive how the second diagonal entry of $R$ depends on $\epsilon$. Predict what happens to a least-squares fit as $\epsilon$ approaches zero.
3. Suppose the downstream inputs are always proportional to $(1,-1)^\top$. Quantify the relative output error of $A_1$ and propose a rank-one approximation tailored to that input distribution.
