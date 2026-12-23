# 03.7b · Multi-layer Perceptron (MLP)

**Module 03** · Supervised Learning · Syllabus 7b · [Open the notebook](../notebooks/41_mlp.ipynb)  
**Prerequisite** · [Perceptron](40_perceptron.md)

[Matrix form](#matrix-form) · [Worked example](#worked-matrix-example) · [Derivation](#work-through-the-entire-xor-backward-pass) · [Further analysis](#further-analysis) · [Quick revision](#quick-revision)

A multilayer perceptron learns nonlinear hidden features. The forward pass produces probabilities and the backward pass uses the chain rule to assign each parameter a gradient.

**What signal tells a hidden unit how its weight should change?**

![Each binary input feeds both hidden units. One computes the positive part of x₁ minus x₂ and the other computes the reverse. Thresholding their sum gives XOR.](../diagrams/41_mlp.svg)

*For input (1, 0), only the upper unit fires. For (0, 1), only the lower one fires. Equal inputs leave both units at zero.*

## Build a nonlinear feature, then learn how to use it

A single line cannot separate the opposite corners of an XOR pattern. A hidden layer can turn the inputs into features that make the final decision simple. Consider $x_1,x_2\in\{0,1\}$ and the activation $\operatorname{ReLU}(z)=\max(0,z)$.

$$
a_1=\operatorname{ReLU}(x_1-x_2),\qquad
a_2=\operatorname{ReLU}(x_2-x_1).\tag{1}
$$

| Input | First unit | Second unit | Sum | XOR |
|---|---:|---:|---:|---:|
| (0, 0) | 0 | 0 | 0 | 0 |
| (0, 1) | 0 | 1 | 1 | 1 |
| (1, 0) | 1 | 0 | 1 | 1 |
| (1, 1) | 0 | 0 | 0 | 0 |

Threshold the sum at 0.5. We chose the hidden weights by hand here to show what a network can represent. In training, backpropagation tells us how to adjust those weights using the prediction error.

### Trace one example through the layers

For $d$ input features and $m$ hidden units, $W$ has shape $m\times d$. Each row defines one unit. Compute $z=Wx+b$, then $a=\max(0,z)$ element by element. The output layer combines the activations into one logit $u=v^\top a+c$ and a probability $p=\sigma(u)$.

A hidden weight changes the loss along one path. Multiply the derivatives along that path.

$$
\frac{\partial\ell}{\partial W_{jk}}
=\underbrace{(p-y)}_{\text{output error}}\,
\underbrace{v_j}_{\text{output weight}}\,
\underbrace{\mathbf1[z_j>0]}_{\text{ReLU gate}}\,
\underbrace{x_k}_{\text{input}}.\tag{2}
$$

An inactive unit receives zero gradient through the gate for this row. A unit inactive on every training row may stop learning. For a batch, average these gradients before updating, and use the same original weights throughout the backward pass.

## Matrix form

For $X\in\mathbb R^{n\times d}$ and $m$ hidden units let $W\in\mathbb R^{m\times d}$, $b,v\in\mathbb R^m$ and $c$ be the output bias. The $n\times m$ matrices $Z,H$ contain preactivations and activations. Use binary mean cross-entropy.

$$
Z=XW^\top+\mathbf1_n b^\top,\quad H=[Z]_+,\quad p=\sigma(Hv+c\mathbf1_n)\tag{3}
$$

$$
e=(p-y)/n,\quad \Delta=(ev^\top)\odot\mathbf1[Z>0]\tag{4}
$$

$$
\nabla_W L=\Delta^\top X,\quad\nabla_b L=\Delta^\top\mathbf1_n,\quad\nabla_v L=H^\top e,\quad\partial_cL=\mathbf1_n^\top e\tag{5}
$$

The outer product $ev^\top$ sends each row's output error to every hidden unit. The gate suppresses inactive units. Multiplication by $X$ sums the surviving contributions to each input weight.

### Backpropagate through a hidden layer

A hidden layer learns features through a nonlinear activation. Without it, composing affine maps produces another affine map. Write $z=Wx+b$, $u=v^\top a+c$. Binary cross-entropy gives $\partial\ell/\partial u=p-y$.

Since $\partial u/\partial v=a$, the output weight gradient is $(p-y)a$.

The upstream derivative for $a$ is $(p-y)v$.

Multiply componentwise by the ReLU derivative to get $\delta$ for $z$, choosing zero at the kink. Each $z_j$ depends on $W_{jk}$ through $x_k$, giving $\delta_jx_k$. Compute all gradients before updating parameters.

$$
a=\operatorname{ReLU}(Wx+b),\quad p=\sigma(v^\top a+c),\quad \nabla_W\ell=[(p-y)v\odot\mathbf1_{Wx+b>0}]x^\top\tag{6}
$$

## Worked matrix example

$$
X=\begin{bmatrix}0&0\\0&1\\1&0\\1&1\end{bmatrix},\quad W=\begin{bmatrix}1&-1\\-1&1\end{bmatrix},\quad b=0\tag{7}
$$

$$
H=\begin{bmatrix}0&0\\0&1\\1&0\\0&0\end{bmatrix},\quad H\begin{bmatrix}1\\1\end{bmatrix}-0.5\mathbf1_4=\begin{bmatrix}-0.5\\0.5\\0.5\\-0.5\end{bmatrix}\tag{8}
$$

The positive scores occur exactly on the two XOR rows. For the backward pass, each entry of the gate $\mathbf1[Z>0]$ passes the gradient only if that unit was active. The gradient of $W$ has the same $m\times d$ shape as $W$.

### Backpropagate through one active unit

For scalar $x=2,W=1,b=0,v=.5,c=-1,y=1$ we get $z=a=2$, $u=0$, $p=.5$. Output weight gradient is $-.5(2)=-1$. Hidden weight gradient is $-.5(.5)(2)=-.5$. With step .1 these weights become .6 and 1.05.

## Work through the entire XOR backward pass

Take the four-row XOR design above with output weights $v=(1,1)^\top$, bias $c=-1/2$ and labels $y=(0,1,1,0)^\top$. Put $s=\sigma(-1/2)\approx0.37754$. Since $\sigma(1/2)=1-s$, the mean-loss score gradient and ReLU gate are

$$
e=\frac{s}{4}\begin{bmatrix}1\\-1\\-1\\1\end{bmatrix},\qquad
G=\mathbf1[Z>0]=\begin{bmatrix}0&0\\0&1\\1&0\\0&0\end{bmatrix}.\tag{9}
$$

Use derivative zero at a ReLU kink. The outer product $ev^\top$ copies each signed error to both hidden units. The gate then removes the entries for inactive units.

$$
\Delta=(ev^\top)\odot G
=-\frac{s}{4}\begin{bmatrix}0&0\\0&1\\1&0\\0&0\end{bmatrix}.\tag{10}
$$

For each weight $W_{jk}$ the chain rule gives $\partial L/\partial W_{jk}=\sum_i\Delta_{ij}X_{ik}$. The sum over samples is represented by a transpose and a matrix product. Evaluating all gradients gives

$$
\nabla_W L=-\frac{s}{4}I_2,\quad
\nabla_b L=\nabla_v L=-\frac{s}{4}\mathbf1_2,\quad
\partial_c L=0.\tag{11}
$$

For example, only row three activates hidden unit one and has first feature one. That weight gradient is $-s/4\approx-0.0944$. The classifier already gets every label right, but the probabilities are still far from 0 and 1. Cross-entropy keeps providing a learning signal. At exact ReLU kinks a symmetric finite difference need not match the chosen derivative.

### Trace one matrix entry

![Trace the input gradient through the active units. Gate transpose Gᵀ (2 by 4) times XOR inputs X (4 by 2) gives GᵀX (2 by 2). Row 1, column 1 gives 1.](../diagrams/matrix/41_mlp.svg)

For this symmetric example multiply the displayed result by −s/4 to recover the full hidden weight gradient.

## Further analysis

**Can two networks agree everywhere and still have different gradient sizes?**

Scale the incoming parameters of a ReLU unit by a positive constant and divide its outgoing weight by that constant. Derive the effect on the gradients away from a kink.

For input $x$ define $z=w^\top x+b$, output $f=v\max(0,z)$ and upstream derivative $g=\partial L/\partial f$. Since $\max(0,cz)=c\max(0,z)$ for $c>0$, replacing $(w,b,v)$ by $(cw,cb,v/c)$ leaves $f$ fixed.

$$
\nabla_w L=gv\mathbf1[z>0]x,\qquad \frac{\partial L}{\partial v}=g\max(0,z).\tag{12}
$$

At the new parameters the first gradient shrinks by $1/c$ and the second grows by $c$. Equal functions can respond differently to the same learning rate. The calculation excludes $z=0$ where the ordinary derivative is undefined.

**Implementation problem.** Compare predictions and both parameter gradients before and after scaling one active unit by four.

[Companion problem set](../notebooks/41_mlp.ipynb) · [Study note](../notes/41_mlp.md#problems)

**Connection to [Perceptron](40_perceptron.md).** Why can a positive rescaling preserve a decision boundary while changing the next update?

## Quick revision

**What to remember.** Backpropagation assigns error to hidden weights through the chain rule.

**Recall.** What fails in this example if we remove the ReLU?

<details>
<summary>Check your answer</summary>

The two columns of $XW^\top$ cancel when summed. More generally, composing affine maps without a nonlinear activation still produces an affine map, which cannot separate XOR.

</details>

[Matrix notation](../REVISION.md#matrix-notation) · [All revision topics](../REVISION.md) · [Practice in Colab](../notebooks/41_mlp.ipynb)

## Notebook experiment

Can the two hidden units solve XOR without changing their weights? What happens if the ReLU operation is removed?

<details>
<summary>How to interpret the experiment</summary>

The linear responses are exact opposites and cancel. ReLU keeps the positive part of each, so their sum becomes the absolute difference between the inputs. The final threshold can now distinguish the opposite corners.

</details>

### From the example to a fitted model

The two noisy arcs require a curved boundary. This common dataset helps compare local votes, kernels, trees and neural networks.

$$
\hat h_k(x)=(\hat f_k\circ\hat\phi_k)(x)\tag{13}
$$

On each training fold, estimate feature means and standard deviations for scaling. Learn weights and biases across layers using only the training fold. Apply the frozen pipeline to its validation rows and compare **accuracy** across the same folds. Compare a narrow and a deeper network. Repeat with another seed before attributing a difference to architecture.

<details>
<summary>Formal prediction problem and risk</summary>

For independent pairs $(X,Y)\sim P$ on $\mathbb R^d\times\{0,1\}$, consider compositions of affine layers and nonlinear activations. Use negative log probability of the observed class, $-\log p_y(x)$. For a candidate rule $h\in\mathcal H$, $R$ averages over new draws from $P$ and $\hat R_n$ averages over the $n$ observations.

$$
R(h)=\mathbb E_P[\ell(Y,h(X))],\qquad
\hat R_n(h)=\frac1n\sum_{i=1}^n\ell(y_i,h(x_i)).\tag{14}
$$

</details>

## Cost and failure modes

With $P$ weights each epoch costs $O(nP)$ time. Storage includes $O(P)$ weights and optimizer state plus batch activations. Scale inputs and use stable log losses. Check convergence, inactive units and multiple seeds. A single run may reach a poor local solution.

## Check your understanding

1. Use a central finite difference to check the hidden weight gradient. What fails at a ReLU kink?
2. Repeat each architecture with three seeds and report the variation in validation scores. Use only training and validation rows for this experiment.

<details>
<summary>Check your answer to exercise 1</summary>

Compute $[\ell(W+h)-\ell(W-h)]/(2h)$ for $h=10^{-5}$. It should be close to $-.5$. At a kink the one-sided slopes can differ, so the centered estimate need not equal the chosen subgradient.

</details>

[Compare with Extreme Learning Machines (ELM)](43_elm.md) · [Pipeline concepts](../../12_ml_pipeline_concepts/README.md) · [Module index](../README.md)
