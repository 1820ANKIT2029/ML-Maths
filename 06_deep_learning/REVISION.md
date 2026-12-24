# Deep learning · Revision guide

[All 68 topics](README.md) · [Backpropagation problem set](notebooks/04_backpropagation.ipynb)

## Notation

The local symbol table takes priority. For example $T$ can be sequence length, a temperature or a transformation. Batch equations usually store examples as rows. A single state or feature vector is usually a column. A superscript $\top$ changes its orientation.

| Expression | Meaning | Dimension check |
|---|---|---|
| $X,W,b$ | Input rows, weight matrix and bias column | $n\times d,\ d\times h,\ h\times1$ |
| $XW+\mathbf1 b^\top$ | Same bias added to every input's linear response | $n\times h$ |
| $I,\mathbf1,e_j$ | Identity matrix, all-ones column, unit column with a one at index $j$ | Sizes follow the neighboring factors |
| $[A,B]$, $[A;B]$ | Concatenate columns or stack rows | Match row counts or column counts respectively |
| $A\odot B,\ A\oslash B$ | Elementwise product and division | Match shapes after any explicitly indicated broadcasting |
| $\operatorname{diag}(v)$ | Put a vector on the diagonal | A length-$d$ vector gives $d\times d$ |
| $\operatorname{tr}(A)$ | Sum of diagonal entries | Square matrix to scalar |
| $\langle A,B\rangle_F$ | Sum of pairwise products, equal to $\operatorname{tr}(A^\top B)$ | Equal shapes to scalar |
| $\lVert A\rVert_F^2$ | Sum of squared entries | Scalar |
| $\nabla_W L,\ J_f$ | Gradient of scalar loss and Jacobian of vector map | Same shape as $W$, and output dimension by input dimension |
| $E[X],\ \operatorname{Var}(X)$ | Expectation and variance under the stated random process | Identify what is random first |
| $\mathbf1[C]$ | Indicator of condition $C$ | Zero or one |
| $\sigma,\ f$ | Logistic sigmoid in gates, or the activation specified in a layer | Usually entrywise |
| $\operatorname{softmax}_{\rm row}$ | Exponentiate and normalize each row | Each valid output row sums to one |

Logs are natural unless stated otherwise. $O(\cdot)$ describes the growth of cost as the named dimensions increase. A zero-based index is used for offsets or positions when indicated. Worked matrix entries count from one.

## One prediction, one backward pass

Consider two examples $X$, one linear map $W$ and two class targets $Y$. Each row of $Y$ puts unit mass on the correct class. Start with all four weights zero and omit the bias.

$$
X=\begin{bmatrix}1&2\\1&0\end{bmatrix},
\qquad Y=\begin{bmatrix}1&0\\0&1\end{bmatrix},
\qquad Z=XW=0,\qquad
P=\begin{bmatrix}1/2&1/2\\1/2&1/2\end{bmatrix}.
$$

Both predictions are uniform. Mean cross entropy is $\log 2$. For a single row $z$ with target $y$, write the loss as $\log\sum_j e^{z_j}-y^\top z$. Differentiating the log normalizer gives the probabilities. Subtract the target and divide by the batch size.

$$
D=\frac{\partial L}{\partial Z}=\frac{P-Y}{2}
=\begin{bmatrix}-1/4&1/4\\1/4&-1/4\end{bmatrix}.
$$

A small weight change gives $dZ=X\,dW$. Move the fixed factor to the gradient side of the inner product.

$$
dL=\langle D,X\,dW\rangle_F=\langle X^\top D,dW\rangle_F,\qquad
\nabla_W L=X^\top D=\begin{bmatrix}0&0\\-1/2&1/2\end{bmatrix}.
$$

The first feature is constant, so its opposite errors cancel. The second feature appears only in the first row. With learning rate $\eta=0.2$, the updated second weight row is $(0.1,-0.1)$. The first example's class-one probability rises to $1/(1+e^{-0.4})$. The second stays at one half. Explain this asymmetry before adding a hidden layer.

**Check a direction.** Choose a matrix $R$ with one at entry $(2,1)$ and zeros elsewhere. At the initial weights the directional derivative must be $-1/2$.

$$
\frac{L(W+\delta R)-L(W-\delta R)}{2\delta}
\ \approx\ \langle\nabla_W L,R\rangle_F=-1/2 .
$$

Use the same batch, masks and normalization statistics on both sides. Avoid a ReLU kink when checking a smooth derivative. Halving a sufficiently small $\delta$ ideally quarters the central-difference truncation error until rounding becomes important.

## Which axis carries information?

| Family | What mixes? | A test to predict before opening the notebook |
|---|---|---|
| [CNN](lectures/11_cnn.md) | A patch matrix shares a filter bank across locations | Shift by one site with unit stride and compare interior outputs |
| [RNN](lectures/24_rnn.md) | A transition carries state through time | Send an impulse and vary a recurrent eigenvalue |
| [Attention](lectures/33_attention.md) | Each query builds a distribution over visible keys | Add the same constant to every allowed score in one row |
| [Autoencoder](lectures/39_autoencoders.md) | A restricted code must preserve useful variation | Rotate an orthonormal code and undo the rotation in the decoder |
| [Diffusion](lectures/44_diffusion.md) | A denoiser estimates corruption at a chosen noise scale | Hold noise error fixed and vary the signal fraction |
| [Graph network](lectures/46_gcn.md) | Adjacency determines whose rows interact | Permute feature rows and both graph axes together |
| [State-space model](lectures/53_s4.md) | State evolution encodes the effect of earlier inputs | Compare the recurrence and its impulse-response convolution from zero state |

## Three distinctions worth deriving

1. **Batch versus layer normalization.** For $X\in\mathbb R^{n\times d}$, centering columns multiplies by $I_n-\mathbf1_n\mathbf1_n^\top/n$ on the left. Centering rows multiplies by $I_d-\mathbf1_d\mathbf1_d^\top/d$ on the right. Predict which outputs change when only the last example changes.
2. **Prediction versus representation.** A perfect reconstruction can survive a rotation of latent coordinates. A claim that one coordinate represents a particular concept needs additional evidence. See [latent applications](lectures/42_latent_applications.md).
3. **Step size versus gradient norm.** Clipping to radius $c$ bounds a plain SGD step by $\eta c$. A momentum buffer or coordinatewise rescaling changes that argument. Compare [clipping](lectures/66_gradient_clipping.md) with [optimizers](lectures/05_optimizers.md).

## Before trusting an experiment

- Write the expected shapes and the quantity that should remain unchanged. Try one small calculation by hand.
- Keep a baseline with the same data and initialization. Change one mechanism at a time.
- For model selection, split independent examples before augmentation, use validation data for choices and reserve test data for the final estimate. Respect graph and temporal availability.
- Explain a discrepancy using a concrete observation, such as a row sum, a gradient sign or an unexpected dependence on a future token.
