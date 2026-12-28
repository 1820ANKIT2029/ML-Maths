# 02.09 · Learning theory and generalization

[Module 02](../README.md) · [Notebook](../notebooks/09_learning_theory.ipynb) · [Revision](../REVISION.md)

**Four delivery rules have the same error on future trips. How good will the best one look on a small evaluation set?** Comparing many estimates introduces a selection effect. This lesson derives its size in one exact case, bounds it more generally and connects the result to regularization.

## 1. State what is random

An observation $Z=(X,Y)$ contains features available at prediction time and an outcome. Let $P$ describe the population we want to predict. A hypothesis $h$ maps inputs to predictions and a loss $\ell(h(X),Y)$ scores a prediction.

$$
R(h)=\mathbb E_{Z\sim P}[\ell(h(X),Y)],\qquad
\hat R_n(h)=\frac1n\sum_{i=1}^n\ell(h(X_i),Y_i).
$$

**Population risk** $R(h)$ is an average over the target population. **Empirical risk** $\hat R_n(h)$ averages observed losses. For a fixed $h$ and observations with marginal distribution $P$, linearity of expectation gives $\mathbb E[\hat R_n(h)]=R(h)$ whenever the expected loss exists. Independence will matter for the concentration result below.

An empirical risk minimizer (ERM) chooses $\hat h\in\arg\min_{h\in\mathcal H}\hat R_n(h)$. Because the chosen hypothesis depends on the sample, the preceding fixed-model argument alone gives no guarantee about its score on those same rows.

## 2. How selection changes the average score

For each trip draw the late indicator and all $M$ feature bits as mutually independent fair bits. Draw these vectors independently across trips. Candidate $h_j$ predicts the $j$th bit. Each candidate has population error $1/2$.

Conditional on any label sequence, all $M$ columns of prediction errors are independent fair bits. The conditional distribution is the same for every sequence, so the mistake counts $K_j$ are independent $\operatorname{Binomial}(n,1/2)$ variables. Let $W=\min_j K_j$. The identity $W=\sum_{k=1}^n\mathbf 1[W\ge k]$ counts one unit for each threshold reached. It gives

$$
\mathbb E[W/n]=\frac1n\sum_{k=1}^nP(W\ge k)
=\frac1n\sum_{k=1}^n
\left[\sum_{r=k}^n\binom nr2^{-n}\right]^M.
$$

For two trips and two candidates, each count reaches one mistake with probability $3/4$ and two mistakes with probability $1/4$. The winning error averages $[(3/4)^2+(1/4)^2]/2=5/16$. On new independent trips the same winner still has error $1/2$. The notebook checks the $5/16$ by enumerating all 16 error matrices.

Real models often make correlated mistakes. The exact power $M$ in this calculation depends on independent error columns. The next bound works even for correlated candidate scores.

## 3. Bound every candidate at once

Assume $Z_1,\ldots,Z_n$ are independent and identically distributed from $P$, losses lie in $[0,1]$, and the finite class $\mathcal H$ of size $M$ is fixed independently of the evaluation sample. For previously trained models, condition on their separate training data. For a fixed finite hypothesis class, the same result also permits choosing the empirical minimizer on the sample itself.

### One candidate

For one loss $U\in[0,1]$ with mean $\mu$, define $K(t)=\log\mathbb E[e^{t(U-\mu)}]$. Clearly $K(0)=K'(0)=0$. Differentiation is valid because $U$ is bounded. Write $\mathbb E_t[g]=\mathbb E[g e^{t(U-\mu)}]/\mathbb E[e^{t(U-\mu)}]$.

$$
K'(t)=\mathbb E_t[U]-\mu,\qquad
K''(t)=\mathbb E_t[U^2]-(\mathbb E_t[U])^2.
$$

Since $U^2\le U$, the second derivative is at most $m(1-m)\le1/4$ for $m=\mathbb E_t[U]$. Integrating twice for $t>0$ yields $K(t)\le t^2/8$.

For $V\ge0$ and $a>0$, the pointwise inequality $V\ge a\,\mathbf1[V\ge a]$ gives Markov's inequality $P(V\ge a)\le\mathbb E[V]/a$ after taking expectations. Apply it with $V=\exp(t\sum_i(U_i-\mu))$, $a=e^{tn\epsilon}$ and $\epsilon>0$. Independence across rows factorizes its expectation, giving

$$
\begin{aligned}
P(\hat R_n(h)-R(h)\ge\epsilon)
&\le e^{-tn\epsilon}\prod_{i=1}^n\mathbb E[e^{t(U_i-\mu)}]\\
&\le \exp(-tn\epsilon+nt^2/8).
\end{aligned}
$$

The exponent has derivative $-n\epsilon+nt/4$, so choose $t=4\epsilon$ to obtain $e^{-2n\epsilon^2}$. Apply the same upper-tail argument to $1-U$ for the lower tail.

### A fixed finite class

For events $A_j$, the indicator of their union is at most the sum of their indicators. Taking expectations gives $P(\bigcup_j A_j)\le\sum_j P(A_j)$, even when the events overlap. Apply this union bound to the two tails of all $M$ candidates to obtain

$$
P\left(\max_{h\in\mathcal H}|\hat R_n(h)-R(h)|\ge\epsilon\right)
\le 2M e^{-2n\epsilon^2}.
$$

For $0<\delta<1$, set the right side to $\delta$ and solve. With probability at least $1-\delta$, **every** candidate has absolute gap at most

$$
\epsilon=\sqrt{\frac{\log(2M/\delta)}{2n}}.
$$

At $M=4,n=200,\delta=0.05$, the bound is about $0.1126$. A selected candidate with observed error $0.12$ therefore has population error at most about $0.2326$ on this simultaneous event. The bound can be loose. It is a statement over repeated samples.

### How far can ERM be from the best candidate?

Let $h^\star$ minimize population risk in this fixed class. On the same event,

$$
R(\hat h)
\le \hat R_n(\hat h)+\epsilon
\le \hat R_n(h^\star)+\epsilon
\le R(h^\star)+2\epsilon.
$$

The first and last inequalities use the uniform gap. The middle one uses the definition of ERM. Even an exact minimizer cannot remove the error due to excluding a useful hypothesis from the class.

## 4. Regularization changes the selection rule

One approach gives each candidate a positive weight $\pi(h)$ assigned before examining the sample, with $\sum_h\pi(h)=1$. Allocate failure budget $\delta\pi(h)$ to hypothesis $h$. The same union bound then controls each risk by

$$
R(h)\le \hat R_n(h)+\sqrt{\frac{\log(2/(\delta\pi(h)))}{2n}}.
$$

Giving a candidate less weight increases its penalty. This illustrates how a preference for simpler models can enter a selection criterion. It does not establish a generalization bound for an arbitrary neural network.

For a concrete continuous example, use centered data and a separate intercept. Ridge regression minimizes a different penalized objective

$$
J_\lambda(w)=\frac{\|y-Xw\|_2^2}{2n}+\frac{\lambda}{2}\|w\|_2^2.
$$

Setting its gradient $X^\top(Xw-y)/n+\lambda w$ to zero gives $(X^\top X+n\lambda I)w=X^\top y$. For $\lambda>0$, every nonzero vector $v$ has $\|Xv\|^2+n\lambda\|v\|^2>0$, so the coefficient matrix is positive definite and the solution unique.

In the three-trip example with centered distance $z=(-1,0,1)^\top$ and centered time $y=(-2,-1,3)^\top$, the slope is $5/(2+3\lambda)$. At $\lambda=1$ it equals one. Changing the data term to half a **sum** requires multiplying the penalty coefficient by $n$ to preserve the same fit.

## 5. Know when to change the argument

| Situation | Which assumption needs attention? | Practical response |
|---|---|---|
| Unbounded squared error or log loss | A loss need not lie in $[0,1]$. | Use a justified bounded metric or derive a bound under explicit tail assumptions. Clipping changes the target. |
| Repeated customers or overlapping time windows | Rows may be dependent. | Identify independent units and evaluate by group or time as deployment requires. |
| New candidates invented after inspecting validation scores | The candidate set depends on the sample. | Reserve an untouched evaluation set or evaluate the full search inside outer folds. |
| Future routes differ systematically | Test and deployment distributions differ. | Check support and measure performance on representative future periods. |

## Independent practice

1. Derive the required sample size for a uniform gap at most $0.1$ with $M=4,\delta=0.05$. How many additional observations does doubling $M$ require?
2. Make all candidate predictions identical in the fair-bit example. Recompute the expected minimum for two trips and two candidates. Which step in the exact argument changed?
3. On a two-feature design, scale just one column by ten. How must its ridge penalty change to preserve equivalent predictions and the original objective?

Continue to [ridge regression](../../03_supervised_learning/notes/02_ridge_regression.md), [model comparison](../../12_ml_pipeline_concepts/notes/40_model_comparison.md) and [generalization under shift](../../12_ml_pipeline_concepts/notes/48_generalization.md).
