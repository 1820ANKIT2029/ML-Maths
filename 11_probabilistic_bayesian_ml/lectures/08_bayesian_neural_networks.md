# 11.2a · Bayesian Neural Networks

[Module](../README.md) · [Notation](../REVISION.md#notation) · [Note](../notes/08_bayesian_neural_networks.md) · [Lecture](../lectures/08_bayesian_neural_networks.md) · [Notebook](../notebooks/08_bayesian_neural_networks.ipynb)

**Syllabus coverage.** BNN

## 1. Why learn a distribution over network weights?

Several neural networks may fit the same training observations and still predict different outcomes elsewhere. A Bayesian neural network (BNN) places a prior on the weights and averages predictions under the posterior. This makes disagreement visible at a new input.

![Bayesian Neural Networks · Each path uses a complete sampled parameter vector. Share that draw across inputs when estimating the joint behavior of an entire function.](../diagrams/08_bayesian_neural_networks.svg)

## 2. Mathematical formulation and derivation

| Symbol | Meaning and shape |
|---|---|
| $X$ | n by p feature rows |
| $y$ | n responses |
| $W$ | network weights with prior p |
| $f_W$ | network output |
| $q_\phi$ | approximate posterior with parameters phi |
| $\mu,s$ | weight means and positive standard deviations |

$$
p(y_*\mid x_*,D)=\int p(y_*\mid x_*,W)p(W\mid D)\,dW,\qquad H=\tanh(XW_1+\mathbf1b_1^\top),\quad f_W(X)=Hw_2\tag{1}
$$

Data D contain X and y. In the one-hidden-layer example $W_1$ maps features to h hidden units, $b_1$ contains h biases and $w_2$ maps to a scalar. Choose a likelihood such as $\mathcal N(f_W(X),\sigma^2I)$ with observation variance $\sigma^2$. Flatten all unknown weights and biases into one vector.

$$
W=\mu+s\odot\epsilon,\quad\epsilon\sim\mathcal N(0,I),\qquad J(\phi)=E_{q_\phi}[-\log p(y\mid X,W)]+\mathrm{KL}(q_\phi\|p)\tag{2}
$$

Sample noise independently of the parameters. Differentiate through W to minimize this negative ELBO, using a positive parameterization for s. Scale a minibatch likelihood sum by dataset size divided by batch size and count the prior penalty once. At prediction, average probabilities for classification or conditional moments for regression.

## 3. A worked example

Multiply **Hidden features** by **Sampled output weights**. Predict the shape of **Function samples** and compute its top-left entry.

![Hidden features times Sampled output weights gives Function samples](../diagrams/matrix/08_bayesian_neural_networks.svg)

$$
\begin{bmatrix}1&0\\1&1\\1&2\end{bmatrix}\quad\times\quad\begin{bmatrix}1&2\\2&1\end{bmatrix}=\begin{bmatrix}1&2\\3&3\\5&4\end{bmatrix}\tag{3}
$$

The first entry is $(1)(1) + (0)(2)=1$. The columns give predictions (1,3,5) and (2,3,4). Both draws agree at the middle input. Their different slopes produce uncertainty away from it.

### How can a single input have zero variance under different weights?

Let hidden feature column h be fixed and output weights have mean m and covariance S. Expand the variance of the scalar projection.

$$
E[h^\top w]=h^\top m,\qquad \operatorname{Var}(h^\top w)=h^\top S h\tag{4}
$$

If every weight difference is orthogonal to h, the projection is constant. At feature (1,1), the two worked weights differ by (1,-1) up to sign and therefore agree.

## 4. Why average probabilities instead of logits?

Softmax is nonlinear. The probability of a label is the expected conditional probability under the weight distribution.

### Is variability across weight samples enough for a noisy target?

Add the expected conditional noise variance. The spread of sampled means measures only uncertainty about the latent prediction.

### From a sampled loss to a gradient

Let $\ell(W)=-\log p(y\mid X,W)$ and $g=\nabla_W\ell$. Holding the sampled noise fixed, $dW=d\mu+\epsilon\odot ds$. Hence $d\ell=g^\top d\mu+(g\odot\epsilon)^\top ds$. Add the derivatives of the KL once. Exchanging expectation with differentiation is justified, for example, by an integrable local bound on the derivatives. For a sum of $n$ conditionally independent contributions and a uniform subset of $b$ observations, each contribution is included with probability $b/n$. Multiplying the batch sum by $n/b$ therefore gives an unbiased estimate of the full sum.

## 5. Design choices and computational cost

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Prior standard deviation | allowed weight magnitude | overly flat functions | extreme prior predictions |

**Strength.** Predictive sampling propagates weight uncertainty through nonlinearities.

**Assumptions and limitations.** A diagonal approximation can miss dependencies. Calibration depends on the prior and observation model.

**Time and space.** For P parameters the diagonal posterior stores $2P$ numbers. S samples require S forward passes per batch.

## 6. Experiment

Fit a small Bayesian network using reparameterized Gaussian weights and an analytic KL penalty. Compare predictive means and latent spread across inputs.

<details>
<summary>Worked solution</summary>

Use one weight draw for the whole grid. The conditional observation noise is separate from the plotted spread.

</details>

## 7. Problem set

1. Why average probabilities instead of logits?
2. Is variability across weight samples enough for a noisy target?
3. Fit a small Bayesian network using reparameterized Gaussian weights and an analytic KL penalty. Compare predictive means and latent spread across inputs.

[Open the problem set](../notebooks/08_bayesian_neural_networks.ipynb) · [Monte Carlo Dropout](../notes/09_mc_dropout.md) · [Last-Layer Laplace](../notes/12_last_layer_laplace.md) · [Epistemic and Aleatoric Uncertainty](../notes/14_uncertainty.md)

Further reading · [BNN](https://arxiv.org/abs/1505.05424) · [VI](https://arxiv.org/abs/1601.00670)
