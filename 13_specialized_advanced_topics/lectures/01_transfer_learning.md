# 13.1a · Transfer Learning

[Module](../README.md) · [Notation](../REVISION.md#notation) · [Note](../notes/01_transfer_learning.md) · [Lecture](../lectures/01_transfer_learning.md) · [Notebook](../notebooks/01_transfer_learning.ipynb)

## 1. Why can twenty labeled examples be enough for one model and hopelessly few for another?

Transfer learning reuses a representation learned on a source task. If it already exposes the distinctions that matter to a target task, a small target dataset can be enough to learn a new decision rule. Training every parameter on that small sample would leave many more choices unconstrained.

![Transfer Learning · A frozen encoder limits what the new head can recover. Fine-tuning reopens that choice.](../diagrams/01_transfer_learning.svg)

## 2. Mathematical formulation and derivation

| Symbol | Meaning and shape |
|---|---|
| $X$ | n target rows with d inputs each |
| $g_\theta$ | source encoder with parameters theta |
| $Z$ | n by h matrix of encoded rows |
| $W$ | h by c target head |
| $Y$ | n by c target responses |
| $\lambda$ | positive penalty strength |

$$
Z=g_\theta(X),\qquad \hat Y=ZW,\qquad J(W)=\frac{1}{2n}\|ZW-Y\|_F^2+\frac{\lambda}{2}\|W\|_F^2\tag{1}
$$

Consider centered regression targets and fixed features. Squared Frobenius norm sums errors over examples and outputs. Differentiating first with respect to the predictions gives the residual divided by n. Multiplying by the feature transpose accumulates each feature's contribution.

$$
\nabla_W J=\frac{Z^\top(ZW-Y)}{n}+\lambda W,\qquad (Z^\top Z+n\lambda I_h)\hat W=Z^\top Y\tag{2}
$$

Set the gradient to zero to obtain the system. Positive regularization makes the coefficient matrix invertible. Here $I_h$ is the identity matrix of order h. A frozen encoder gets no update. For fine-tuning, also subtract a small multiple of the loss gradient from the encoder parameters. For classification, replace the squared loss with a classification loss on the head scores.

## 3. A worked example

Multiply **Encoded target rows** by **New head**. Predict the shape of **Predictions** and work out its first entry.

![Encoded target rows times New head gives Predictions](../diagrams/matrix/01_transfer_learning.svg)

$$
\begin{bmatrix}2&1\\0&3\\-1&2\end{bmatrix}\quad\times\quad\begin{bmatrix}2\\-1\end{bmatrix}=\begin{bmatrix}3\\-3\\-4\end{bmatrix}\tag{3}
$$

The first entry is $(2)(2) + (1)(-1)=3$. The second target row has only feature two active, so its prediction is minus three. A new task can assign different importance to the same coordinates.

## 4. What does freezing a linear representation forbid?

Let the encoder be a fixed d by h matrix U. Substitute it into the prediction and collect the raw feature weights.

$$
\hat Y=(XU)W=X(UW),\qquad \operatorname{rank}(UW)\le h\tag{4}
$$

Every output weight vector lies in the column space of U. If the target depends on a perpendicular direction, even an unlimited target sample cannot rescue this linear head under isotropic inputs.

**Can a better source score guarantee better transfer?**

No. The source objective may reward invariance to the very attribute needed in the target task. Compare against a target-only fit on identical splits.

### How much target signal does a frozen feature lose?

Consider a scalar target $y=x^\top\beta+\varepsilon$, centered inputs with $\mathbb E[xx^\top]=I_d$, and noise with $\mathbb E[\varepsilon\mid x]=0$ and $\mathbb E[\varepsilon^2]=\sigma^2$. Freeze one unit direction $u$ learned on separate source data. We can still fit any scalar head $a$ to the feature $u^\top x$. For a fresh row independent of training, hold $a,u$ fixed and expand the expected squared prediction error.

$$
\begin{aligned}
R(a)&=\mathbb E[(x^\top(\beta-au)+\varepsilon)^2]\\
&=(\beta-au)^\top\mathbb E[xx^\top](\beta-au)
  +2(\beta-au)^\top\mathbb E[x\varepsilon]+\sigma^2\\
&=\|\beta\|_2^2-2a\,u^\top\beta+a^2+\sigma^2.
\end{aligned}
$$

The cross term vanishes by conditioning on $x$. Write $\rho=u^\top\beta$. Completing the square gives

$$
R(a)=\underbrace{\sigma^2}_{\text{noise}}
+\underbrace{\|\beta\|_2^2-\rho^2}_{\text{lost direction}}
+\underbrace{(a-\rho)^2}_{\text{head error}}.\tag{5}
$$

The best unpenalized head is $a=\rho$. A ridge head minimizes $R(a)/2+\lambda a^2/2$ in the population, so differentiating gives $(1+\lambda)a=\rho$. Equation (5) scores either head on predictive risk, excluding the penalty. Extra labels can reduce estimation error, but a fixed penalty may leave shrinkage bias.

For unit $\beta$, the lost term is $\sin^2\theta$ where $\theta$ is the angle between $u$ and $\beta$. With noise standard deviation $0.25$, the lowest possible frozen risk at angles $0^\circ,60^\circ,90^\circ$ is respectively $0.0625,0.8125,1.0625$. Reversing $u$ preserves this risk because the head can reverse its sign. A method with a higher population floor can still win on a small sample by estimating fewer parameters.

## 5. Design choices and computational cost

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Encoder learning rate | how freely features move | cannot fix a poor representation | can erase useful features |
| Head penalty | weight shrinkage | sensitive to noisy labels | suppresses predictive directions |

**Strengths**

- Reuses source supervision.
- Cached features make head fitting cheap.

**Limitations**

- A mismatched source can cause negative transfer.
- Frozen features discard information permanently for the head.

**Time and space.** After encoding, a dense ridge solve takes $O(nh^2+h^3+nhc+h^2c)$ time and $O(nh+h^2+hc)$ working storage apart from labels. A new row costs one encoder pass and $O(hc)$ head work.

## 6. Experiment

Compare a source-trained linear feature, a random feature and a full target fit as target sample size increases.

The source feature should help most when labels are scarce and the tasks share their predictive direction.

## 7. Problems for review

1. Replace isotropy with a positive definite covariance matrix $\Sigma$. Derive the best scalar head. Give an example in two dimensions where $u^\top\beta=0$ yet the frozen feature predicts some target variation.
2. Freeze two orthonormal directions. Express the lost term using their projection matrix, then test what happens when you duplicate the first direction in place of the second.
3. Propose a validation rule for choosing between a frozen head and a full fit at 16 labels. State how you would estimate uncertainty and which data must remain untouched during the choice.

[Open the problem set](../notebooks/01_transfer_learning.ipynb) · [Domain Adaptation](../notes/02_domain_adaptation.md) · [Multi-task Learning](../notes/03_multitask_learning.md) · [Few-Shot Learning](../notes/05_few_shot.md)

Further reading · [Stanford CS231n · Transfer learning](https://cs231n.github.io/transfer-learning/)
