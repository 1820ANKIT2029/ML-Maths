# 02.08 · Information theory for prediction

[Module 02](../README.md) · [Notebook](../notebooks/08_information_theory.ipynb) · [Revision](../REVISION.md)

**Two forecasts get the same decisions right. Which probabilities should we trust?** On the 24 flagged trips in [the delay table](06_probability.md), 16 deliveries were late. A model that always assigns a late probability of $2/3$ and one that assigns $0.9$ both predict “late” at a threshold of $0.5$. Their average log losses differ.

## 1. From surprise to entropy

Take a finite set of outcomes $\mathcal Y$. Let $p_y$ be the actual probability of $y$ in the distribution under study and $q_y$ the probability assigned by the model. Each vector sums to one. The **surprise** of observing $y$ under the model is $-\log q_y$. When the model assigns independent events probabilities $q_a$ and $q_b$, their combined surprise adds because $-\log(q_aq_b)=-\log q_a-\log q_b$.

The average surprise under $p$ is the **cross-entropy**. When the model matches $p$, it is the **entropy**.

$$
H(p,q)=-\sum_{y:p_y>0}p_y\log q_y,\qquad
H(p)=-\sum_{y:p_y>0}p_y\log p_y.
$$

All derivations use natural logs. To report losses in bits, divide the values and their gradients by $\ln 2$. A deterministic outcome has zero entropy. Two equally likely outcomes have entropy $\ln 2$ nats, or one bit. For entropy, $0\log 0=0$ by continuity. For expectations under $p$, sum only over outcomes with $p_y>0$. If any such outcome has $q_y=0$, the cross-entropy is infinite.

For the flagged sample, use $p=2/3$ for the observed late fraction. Write $q$ for the model's late probability. The two possible outcomes have forecast probabilities $q$ and $1-q$.

| $q$ | Late loss | On-time loss | Mean loss in nats |
|---|---:|---:|---:|
| $2/3$ | $-\log(2/3)$ | $-\log(1/3)$ | 0.636514 |
| $0.9$ | $-\log(0.9)$ | $-\log(0.1)$ | 0.837769 |

The extra penalty on eight on-time trips outweighs the improvement on sixteen late trips. This is a descriptive score on a fixed table. Estimate probabilities on training data and score fresh outcomes when judging a forecasting procedure.

## 2. Why does the correct distribution minimize log loss?

Subtract the entropy from the cross-entropy. Combining the logarithms yields the **Kullback–Leibler divergence**.

$$
H(p,q)-H(p)=
\sum_{y:p_y>0}p_y\log\frac{p_y}{q_y}
=D_{\mathrm{KL}}(p\Vert q).
$$

For $u>0$, the function $u-1-\log u$ has derivative $1-1/u$, so it reaches its minimum of zero at $u=1$. Apply $-\log u\ge 1-u$ to each ratio $u=q_y/p_y$ on the support of $p$.

$$
D_{\mathrm{KL}}(p\Vert q)
\ge \sum_{y:p_y>0} p_y\left(1-\frac{q_y}{p_y}\right)
=1-\sum_{y:p_y>0} q_y \ge 0.
$$

The finite case gives equality only when every positive-mass outcome receives exactly its true probability. Then no mass remains for other outcomes. A missing positive-mass outcome gives infinite loss. Thus matching $p$ minimizes expected log loss. In the alert example the penalty for predicting $0.9$ is about $0.201255$ nats per alert.

The direction matters. For $p=(1,0)$ and $q=(1/2,1/2)$, $D_{\mathrm{KL}}(p\Vert q)=\log 2$ while $D_{\mathrm{KL}}(q\Vert p)=\infty$.

## 3. How useful is the flag itself?

Let $Y$ be the late indicator and $F$ the flag. Before observing $F$, the best constant forecast is the marginal late rate. After observing $F$, the best group forecast uses the conditional late rate for each flag value. Their difference in expected log loss is the **mutual information**.

$$
\begin{aligned}
I(Y;F)&=H(Y)-H(Y\mid F),\\
H(Y\mid F)&=\sum_{f:p(f)>0}p(f)H\big(p(\cdot\mid f)\big).
\end{aligned}
$$

Expand each entropy into a sum. In $H(Y)$ replace $p(y)$ outside the logarithm by $\sum_f p(y,f)$. In $H(Y\mid F)$ combine $p(f)p(y\mid f)$ into $p(y,f)$. Subtract to get

$$
\begin{aligned}
I(Y;F)
&=\sum_{y,f:p(y,f)>0} p(y,f)\log\frac{p(y\mid f)}{p(y)}\\
&=\sum_{y,f:p(y,f)>0} p(y,f)\log\frac{p(y,f)}{p(y)p(f)}\\
&=D_{\mathrm{KL}}\big(p_{Y,F}\Vert p_Yp_F\big).
\end{aligned}
$$

The KL result gives nonnegativity. Equality means the joint distribution factorizes, exactly the definition of independence.

For the table of 100 deliveries, write $h(u)=-u\log u-(1-u)\log(1-u)$. The flagged and unflagged groups have different sizes, so weight their entropies by $24/100$ and $76/100$.

$$
\begin{aligned}
H(Y)&=h(0.2)\approx0.500402,\\
H(Y\mid F)&=0.24h(2/3)+0.76h(1/19)\approx0.309469,\\
I(Y;F)&\approx0.190933\ \text{nats per delivery}.
\end{aligned}
$$

A unique trip ID would appear to remove all uncertainty in a training table because every ID occurs with one label. This tells us little about new IDs. Information calculated from counts can exaggerate the usefulness of features with many possible values.

## 4. From probabilities to gradients

A classifier gives $k$ real scores, or **logits**, per observation. For one row $\mathbf z$ define $q_j=e^{z_j}/\sum_\ell e^{z_\ell}$. A target row $\mathbf y$ is a probability distribution, so $\sum_jy_j=1$. Substitute the softmax and collect the normalizer.

$$
\begin{aligned}
L&=-\sum_j y_j\log q_j
=-\sum_j y_j z_j+\log\sum_j e^{z_j},\\
\frac{\partial L}{\partial z_j}
&=-y_j+\frac{e^{z_j}}{\sum_\ell e^{z_\ell}}
=q_j-y_j.
\end{aligned}
$$

For $n$ rows with equal weights, the mean loss has gradient $(Q-Y)/n$. It has the same $n\times k$ shape as the logits. Each gradient row sums to zero, as adding one constant to every logit in that row leaves its probabilities unchanged. Subtracting the row maximum before exponentiation avoids overflow.

Continue to [softmax regression](../../03_supervised_learning/notes/06_softmax_regression.md), [loss functions](../../06_deep_learning/notes/03_loss_functions.md) and [variational inference](../../11_probabilistic_bayesian_ml/notes/03_variational_inference.md).

## Independent practice

1. Use the KL inequality with the uniform distribution to prove $H(p)\le\log k$ for $k$ outcomes. Determine when equality holds.
2. Construct two binary variables with zero mutual information and then change only their dependence, keeping both marginal distributions fixed.
3. A learner averages the negative log probabilities over all $nk$ entries after multiplying by the target matrix. Derive how that changes the gradient relative to averaging over the $n$ observations.
