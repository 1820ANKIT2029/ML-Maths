# 02.01 · Linear algebra and least squares

[Module 02](../README.md) · [Notebook](../notebooks/01_linear_algebra.ipynb) · [Revision](../REVISION.md)

**Can two different coefficient vectors make exactly the same predictions?** The answer depends on the feature columns. We will use the same geometry to explain why an optimal fit can still miss every target.

## What a linear model can express

A courier serves two zones. The first route crosses zone A, the second crosses both zones, and the third crosses zone B. The observed delays in minutes are 2, 1 and 2. Suppose each zone adds a fixed delay and there is no intercept. This is an assumption to test.

$$
A=\begin{bmatrix}1&0\\1&1\\0&1\end{bmatrix},\qquad
w=\begin{bmatrix}u\\v\end{bmatrix},\qquad
Aw=\begin{bmatrix}u\\u+v\\v\end{bmatrix},\qquad
y=\begin{bmatrix}2\\1\\2\end{bmatrix}.
$$

Read the product two ways. A **row** dotted with $w$ predicts one delay. A **column** scaled by its weight contributes to every delay. Calling the columns $a_1,a_2$ gives $Aw=ua_1+va_2$.

A real vector space allows addition and multiplication by real scalars. A subspace contains zero and is closed under both operations. The **span** of the columns of $A$ is the subspace of all their linear combinations, also called the **column space**. Here it is the plane of vectors $p$ satisfying $p_2=p_1+p_3$. The target $y$ lies outside that plane because $1\ne 2+2$. Even a perfect solver must leave a residual.

## Rank, basis and null space

Columns are **linearly independent** when only the zero coefficient vector combines them to zero. An independent set that spans a space is a **basis** for it. Its size is the dimension of that space. The dimension of the column space is the **rank** of the matrix.

The first and third rows of $Aw=0$ force $u=v=0$. Thus $a_1,a_2$ form a basis for the plane. Every attainable prediction has unique coordinates in that basis.

For a general $n\times d$ matrix $A$, the **null space** is $\ker A=\{h\in\mathbb R^d:Ah=0\}$. The equivalence

$$
Aw=Aw' \quad\Longleftrightarrow\quad w-w'\in\ker A
$$

explains why identifiability is a property of the design. A nonzero null direction changes the weights while leaving every fitted training value unchanged.

**Why rank plus nullity equals $d$.** Take a basis $h_1,\ldots,h_k$ of $\ker A$ and extend it to a basis of $\mathbb R^d$ with vectors $b_1,\ldots,b_{d-k}$. When $A$ acts on a linear combination of these vectors, all $h_i$ terms disappear. The images $Ab_j$ therefore span the column space. If a combination of the $Ab_j$ vanishes, the same combination of the $b_j$ belongs to the null space. Independence of the extended basis forces every coefficient in that combination to be zero. Hence $\operatorname{rank}(A)=d-k$.

## Why squared error leads to perpendicular residuals

For vectors $p,q$ of the same length, the Euclidean inner product is $p^\top q=\sum_i p_iq_i$. Its induced norm is $\lVert p\rVert_2=\sqrt{p^\top p}$. Vectors with inner product zero are orthogonal.

Let $r=y-Aw$ and $J(w)=\tfrac12\lVert r\rVert_2^2$. Test a change of size $t$ in a coefficient direction $h$.

$$
\begin{aligned}
J(w+th)-J(w)
&=\tfrac12(r-tAh)^\top(r-tAh)-\tfrac12r^\top r\\
&=-t\,h^\top A^\top r+\tfrac12t^2\lVert Ah\rVert_2^2.
\end{aligned}
$$

If $A^\top r\ne0$, pick $h=A^\top r$. The first term becomes $-t\lVert A^\top r\rVert_2^2$, so sufficiently small positive $t$ lowers the loss. If $A^\top r=0$, only the nonnegative second term remains. This proves necessity **and** sufficiency of the normal equations

$$
A^\top(y-A\hat w)=0
\quad\Longleftrightarrow\quad
A^\top A\hat w=A^\top y.
$$

**Does a solution always exist?** Choose a basis of the column space and orthonormalize it by subtracting earlier projections and normalizing each remainder, as in [QR](02_matrix_decompositions.md). Write its vectors as $q_1,\ldots,q_r$. Set $p=\sum_j q_j(q_j^\top y)$, with the empty sum equal to zero. By construction $p$ belongs to the column space, so $p=A\hat w$ for some $\hat w$. For each basis vector, $q_i^\top p=q_i^\top y$. Hence $y-p$ is perpendicular to the whole column space and $\hat w$ satisfies the normal equations, even when $A^\top A$ is singular.

The fitted vector $\hat y=A\hat w$ is the orthogonal projection of $y$ onto the column space. At any optimum, moving to any other prediction gives the exact decomposition

$$
\lVert y-Aw\rVert_2^2
=\lVert y-\hat y\rVert_2^2+\lVert\hat y-Aw\rVert_2^2.
$$

Consequently the fitted vector is unique even when the coefficients are ambiguous.

## Solve the courier problem

The off-diagonal entry $a_1^\top a_2=1$ counts the one route shared by both zones. Each column has squared length two, and each picks out three minutes in the observed responses.

$$
\begin{bmatrix}2&1\\1&2\end{bmatrix}
\begin{bmatrix}\hat u\\\hat v\end{bmatrix}
=\begin{bmatrix}3\\3\end{bmatrix}.
$$

Subtracting the equations gives $\hat u=\hat v$, hence both equal 1. The predictions are $(1,2,1)^\top$, and the residual is $(1,-1,1)^\top$. Both column products vanish, $1-1=0$ and $-1+1=0$. The half-sum loss is $3/2$.

**A useful failure case.** The residuals sum to 1. They would have to sum to zero if the all-ones vector were in the column space, as it is for a model with a free intercept. That condition fails here.

### Add a redundant feature

Suppose the third feature counts zones visited. The new matrix is $B=[a_1,a_2,a_1+a_2]$. It still has rank two and now has the null vector $(-1,-1,1)^\top$. All of the following coefficients yield the same fit.

$$
w(t)=(1-t,1-t,t)^\top,\qquad t\in\mathbb R.
$$

Which is shortest? Complete the square in $\lVert w(t)\rVert_2^2=2(1-t)^2+t^2=3(t-2/3)^2+2/3$. The minimum-norm choice is $(1/3,1/3,2/3)^\top$. This is a convention for choosing among equivalent explanations. The data alone do not identify three separate effects.

## When fitting real data

For independent columns, the projection matrix is $P=A(A^\top A)^{-1}A^\top$. It is symmetric and $P^2=P$, so projecting a fitted vector again leaves it unchanged. Use [QR or SVD](02_matrix_decompositions.md) to compute the fit without forming this $n\times n$ matrix. A dense matrix-vector product uses $O(nd)$ operations. Explicitly storing $P$ would cost $O(n^2)$ entries.

When validating a prediction rule, build the feature map and fit coefficients using training rows alone. Orthogonality is a training identity. Its failure on a fresh batch does not by itself indicate a faulty solver.

**Applications** · [Linear regression](../../03_supervised_learning/notes/01_linear_regression.md) · [Ridge](../../03_supervised_learning/notes/02_ridge_regression.md) · [PCA](../../04_unsupervised_learning/notes/12_pca.md)

## Exercises to solve independently

1. Add an intercept to the original two-zone design. Can you fit the three observations exactly? Interpret the signs of the estimated zone effects and predict the delay for a route that crosses neither zone.
2. Replace $y$ by $y+c(1,-1,1)^\top$. Which of the fitted coefficients, residuals and loss change? Find the value of $c$ for which the residual vanishes.
3. Give the second route twice as much weight in the loss. Derive the new orthogonality condition, solve for both zone effects and explain why the ordinary residual products can now be nonzero.
