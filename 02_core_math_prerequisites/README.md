# Module 02 · Core Mathematical Prerequisites

**Syllabus p. 1** · [Worked examples in Python](#check-both-examples-in-python) · [Practice questions](#check-your-understanding)

[11 lessons](#study-path) · [Revision](REVISION.md) · [Independent problem · A fragile sensor](../exercises/README.md#02-a-fragile-sensor) · [Proof audit](../audit/02.md)

The courier in [Module 01](../01_types_of_learning/README.md#check-the-baseline) predicts four minutes for every trip. The signed errors add to zero. **Can distance still improve the prediction?** Start by checking which trips the courier overestimates. Then use the same data to fit a line.

| Topic | Question to answer |
|---|---|
| [Linear algebra](#from-three-trips-to-a-matrix) | How does one matrix product make three predictions? |
| [Calculus](#from-errors-to-a-gradient) | Which coefficient should change, and in which direction? |
| [Statistics and optimization](#why-one-step-worked) | How do variance and covariance determine the best slope? |
| [Probability](#from-a-delay-alert-to-a-probability) | Why does catching 80% of delays differ from being right on 80% of alerts? |
| [Information theory](#scoring-a-probability-forecast) | How much does overconfidence cost? |

## Study path

Start with the two worked examples below if you are new to the notation. For a deeper pass, work through these **11 lessons**. Each lab runs on the Python standard library. Cover the derivation, predict the next line and check your answer on new inputs before moving on.

| # | Derivation | What to learn | Practice |
|---|---|---|---|
| 00 | [Proofs and counterexamples](notes/00_proofs.md) | Prove the best constant predictor and find when a stationary point fails. | [Notebook](notebooks/00_proofs.ipynb) |
| 01 | [Linear algebra](notes/01_linear_algebra.md) | Connect projections, rank and the null space to identifiability. | [Notebook](notebooks/01_linear_algebra.ipynb) |
| 02 | [Matrix decompositions](notes/02_matrix_decompositions.md) | Solve with QR, compare Cholesky and SVD, and bound compression error. | [Notebook](notebooks/02_matrix_decompositions.ipynb) |
| 03 | [Calculus](notes/03_calculus.md) | Differentiate logistic loss and test a Taylor approximation. | [Notebook](notebooks/03_calculus.ipynb) |
| 04 | [Matrix calculus](notes/04_matrix_calculus.md) | Derive a two-layer backward pass and check every weight. | [Notebook](notebooks/04_matrix_calculus.ipynb) |
| 05 | [Optimization](notes/05_optimization.md) | Explain step sizes, constrained optima, KKT conditions and sparsity. | [Notebook](notebooks/05_optimization.ipynb) |
| 06 | [Probability](notes/06_probability.md) | Move between counts, conditional distributions and expectations. | [Notebook](notebooks/06_probability.ipynb) |
| 07 | [Statistical inference](notes/07_statistical_inference.md) | Distinguish MLE, MAP, predictive probability and interval coverage. | [Notebook](notebooks/07_statistical_inference.ipynb) |
| 08 | [Information theory](notes/08_information_theory.md) | Derive the cost of the wrong forecast and the value of a signal. | [Notebook](notebooks/08_information_theory.ipynb) |
| 09 | [Learning theory](notes/09_learning_theory.md) | Quantify selection bias and derive a finite-class risk bound. | [Notebook](notebooks/09_learning_theory.ipynb) |
| 10 | [Numerical methods](notes/10_numerical_methods.md) | Diagnose ill-conditioning, overflow, cancellation and gradient-check errors. | [Notebook](notebooks/10_numerical_methods.ipynb) |

**Before regression**, work through 00–03 and 05. **Before neural networks**, add 04, 08 and 10. **Before evaluating a new model**, use 06–09 and the [closed-book revision guide](REVISION.md). The guide also includes a problem combining the topics.

## From three trips to a matrix

Each row is one trip. The subscript $i$ selects a row, a bar denotes a sample mean and a hat marks a prediction or fitted value. The mean distance is $\bar x=(1+2+3)/3=2$ km and the mean time is $\bar y=(2+3+7)/3=4$ minutes.

**Center** each distance by subtracting the training mean, $z_i=x_i-\bar x$. The **residual** is the observed time minus the prediction, $r_i=y_i-\hat y_i$. Start with the constant prediction $\hat y_i=4$.

| Distance $x_i$ (km) | Time $y_i$ (min) | Centered distance $z_i$ | Error $r_i=y_i-4$ | $z_i r_i$ |
|---:|---:|---:|---:|---:|
| 1 | 2 | −1 | −2 | 2 |
| 2 | 3 | 0 | −1 | 0 |
| 3 | 7 | 1 | 3 | 3 |
| **Total** | **12** | **0** | **0** | **5** |

The shortest trip takes two minutes less than predicted. The longest takes three minutes more. The residuals cancel in the sum, but multiplying by centered distance makes both contributions positive. A **positive slope** would move both predictions in the right direction.

Let $a$ be the **intercept** at the mean distance and $w$ the **slope** in minutes per kilometre. The dot product of the row $[1,z_i]$ with the column of coefficients $(a,w)^\top$ gives $\hat y_i=a+wz_i$. Stacking the three rows gives the **design matrix** $\mathbf A$.

$$
\underbrace{\begin{bmatrix}1&-1\\1&0\\1&1\end{bmatrix}}_{\mathbf A\ (3\times2)}
\underbrace{\begin{bmatrix}a\\w\end{bmatrix}}_{\boldsymbol\theta\ (2\times1)}
=
\underbrace{\begin{bmatrix}a-w\\a\\a+w\end{bmatrix}}_{\hat{\mathbf y}\ (3\times1)}.
$$

**Shape check.** The two entries in each row match the two coefficients. The three rows give three predictions. The transpose $\mathbf A^\top$ swaps rows and columns, so multiplying it by three residuals gives two numbers, one for each coefficient.

## From errors to a gradient

The residual vector is $\mathbf r=\mathbf y-\mathbf A\boldsymbol\theta$. Its squared length $\mathbf r^\top\mathbf r=\sum_i r_i^2$ measures total squared error. We use half that sum so the factor of two cancels when we differentiate.

$$
J(a,w)=\frac12\sum_{i=1}^n (y_i-a-wz_i)^2,
\qquad \mathrm{MSE}=\frac{2J}{n}.
$$

For one trip, the derivative of $\tfrac12 r_i^2$ with respect to $r_i$ is $r_i$. Since $r_i=y_i-a-wz_i$, its partial derivatives are $-1$ with respect to $a$ and $-z_i$ with respect to $w$. The **chain rule** multiplies these derivatives along each path.

$$
\frac{\partial J}{\partial a}=\sum_i r_i(-1),
\qquad
\frac{\partial J}{\partial w}=\sum_i r_i(-z_i).
$$

Stacking the partial derivatives gives the **gradient**. To evaluate it at the starting point, take the totals of the last two columns in the trip table and reverse their signs.

$$
\nabla J
=\begin{bmatrix}-\sum_i r_i\\-\sum_i z_i r_i\end{bmatrix}
=-\mathbf A^\top\mathbf r
=\begin{bmatrix}0\\-5\end{bmatrix}
\quad\text{at }(4,0).
$$

The zero first entry says that changing the intercept alone cannot improve this fit. The negative second entry says a small increase in slope will reduce the loss. **Gradient descent** subtracts the gradient multiplied by a learning rate $\eta$. Try $\eta=0.5$.

$$
\boldsymbol\theta_{\text{new}}
=\boldsymbol\theta-\eta\nabla J
=\begin{bmatrix}4\\0\end{bmatrix}
-0.5\begin{bmatrix}0\\-5\end{bmatrix}
=\begin{bmatrix}4\\2.5\end{bmatrix}.
$$

![Three observed delivery times and the fitted line. The vertical residuals are +0.5, −1 and +0.5 minutes.](../03_supervised_learning/diagrams/01_linear_regression.svg)

The new predictions are $1.5,4,6.5$ minutes. At 2 km the line still predicts 4 minutes. The observed time is 3 minutes, giving a residual of $-1$.

| Prediction rule | Residuals (min) | Sum of squares | $J$ | MSE (min²) |
|---|---|---:|---:|---:|
| Constant $4$ | $(-2,-1,3)$ | $14$ | $7$ | $14/3\approx4.67$ |
| Fitted $4+2.5z$ | $(0.5,-1,0.5)$ | $1.5$ | $0.75$ | $0.5$ |

This explains the $0.5$ MSE in Module 01 and the $0.75$ loss here. Both objectives have the same minimizer. Their gradients differ by a factor of $2/n$, so changing the loss convention also changes the size of a gradient step.

### Why one step worked

Centering makes the two columns of $\mathbf A$ **orthogonal**. Their dot product is $\sum_i z_i=0$. This removes the slope from the intercept equation and the intercept from the slope equation.

$$
\frac{\partial J}{\partial a}=n(a-\bar y)=3(a-4),
\qquad
\frac{\partial J}{\partial w}=w\sum_i z_i^2-\sum_i z_i(y_i-\bar y)=2w-5.
$$

The intercept starts at its optimum, $a=4$. The slope update is $w_{\text{new}}=w-0.5(2w-5)=2.5$. The step lands exactly at the minimum because the learning rate cancels the coefficient of $w$ in this particular derivative.

The same result follows from setting the slope derivative to zero. For a single predictor with an intercept, the least-squares slope is the sample covariance divided by the sample variance.

$$
\hat w
=\frac{\operatorname{Cov}_{\text{sample}}(x,y)}{\operatorname{Var}_{\text{sample}}(x)}
=\frac{\sum_i z_i(y_i-\bar y)/(n-1)}{\sum_i z_i^2/(n-1)}
=\frac{5/2}{2/2}=2.5.
$$

Covariance measures how distance and time vary together. Dividing by the variance of distance converts the result to minutes per kilometre. If every trip covered the same distance, that variance would be zero and the data could not determine a slope.

<details>
<summary>Why is this the unique minimum? A check using curvature</summary>

Expanding the squared errors and completing the squares gives

$$
J(a,w)=\frac34+\frac32(a-4)^2+(w-2.5)^2.
$$

Both squares are nonnegative and vanish together only at $(4,2.5)$. The **Hessian**, the matrix of second derivatives, tells us how sharply the loss curves in each direction.

$$
\mathbf H=\mathbf A^\top\mathbf A
=\begin{bmatrix}3&0\\0&2\end{bmatrix}.
$$

An **eigenvector** is a nonzero vector $\mathbf v$ with $\mathbf H\mathbf v=\lambda\mathbf v$. Here $(1,0)^\top$ and $(0,1)^\top$ are eigenvectors with eigenvalues $3$ and $2$. Both eigenvalues are positive, so the loss curves upward in every direction. In [principal component analysis](../04_unsupervised_learning/notes/12_pca.md), the eigenvectors of a covariance matrix identify directions of variation in the data.

</details>

**Predict a new trip.** Keep the training mean fixed. For 4 km the prediction is $4+2.5(4-2)=9$ minutes. Expanding the formula gives $\hat y=-1+2.5x$, the line in [Module 03](../03_supervised_learning/notes/01_linear_regression.md). The centered intercept $4$ refers to a 2 km trip. The original intercept $-1$ refers to 0 km. Both 0 km and 4 km lie outside the training range, so treat those predictions as extrapolations.

## From a delay alert to a probability

An alert system catches 16 of 20 late deliveries. **If you receive an alert, what is the chance your delivery is late?** To answer, count how many on-time deliveries also triggered an alert.

| Outcome | Flagged | No alert | Total |
|---|---:|---:|---:|
| Late | 16 | 4 | 20 |
| On time | 8 | 72 | 80 |
| **Total** | **24** | **76** | **100** |

Choose one of these 100 deliveries uniformly at random. Let $L$ mean late and $F$ mean flagged. The event after the conditioning bar tells you which group to count.

- **Recall** asks what fraction of late deliveries triggered an alert. Use the first row, $P(F\mid L)=16/20=0.80$.
- **Precision** asks what fraction of alerts corresponded to late deliveries. Use the first count column, $P(L\mid F)=16/24=2/3$.

The **law of total probability** adds the two ways to trigger an alert. Write $L^c$ for an on-time delivery.

$$
P(F)=P(F\mid L)P(L)+P(F\mid L^c)P(L^c)
=0.8(0.2)+0.1(0.8)=0.24.
$$

**Bayes’ rule** uses this total to reverse the conditioning.

$$
P(L\mid F)=\frac{P(F\mid L)P(L)}{P(F)}
=\frac{0.8\times0.2}{0.24}=\frac{16}{24}=\frac23.
$$

The fraction $2/3$ describes this sample. A change in the overall delay rate can change future precision even if the detector keeps the same recall and false alarm rate.

## Scoring a probability forecast

Among the flagged deliveries, let $Y=1$ for late and $Y=0$ for on time. This binary variable has a **Bernoulli distribution** with $p=2/3$ for a randomly chosen alert. Its expected value is the fraction of ones, $\mathbb E[Y\mid F]=1(2/3)+0(1/3)=2/3$.

Suppose we forecast the same probability $q$ of delay for every alert, with $0<q<1$. Binary log loss scores the probability assigned to the outcome that occurred. We use natural logarithms, so the unit is a **nat**.

$$
\ell(y,q)=-y\log q-(1-y)\log(1-q).
$$

| Forecast $q$ | Loss if late, $-\log q$ | Loss if on time, $-\log(1-q)$ | Mean loss over 24 alerts |
|---|---:|---:|---:|
| $2/3$ | 0.405 | 1.099 | 0.637 |
| $0.9$ | 0.105 | 2.303 | 0.838 |

Both forecasts predict “late” at a threshold of $0.5$. They have the same accuracy, $16/24$. The more confident forecast pays a larger penalty on the eight on-time deliveries.

Weight the two possible losses by their observed frequencies to get the **cross-entropy**.

$$
H(p,q)=-p\log q-(1-p)\log(1-q).
$$

Matching the observed fraction gives the **entropy** $H(p,p)$. The extra loss $H(p,q)-H(p,p)$ is the **Kullback–Leibler (KL) divergence** from the observed Bernoulli distribution to the forecast distribution. At $q=0.9$ it is about $0.201$ nats per alert.

The first forecast uses the outcomes it is scored on. For a real evaluation, estimate the rate on training data and score it on fresh alerts. [Logistic regression](../03_supervised_learning/notes/05_logistic_regression.md) can give each delivery its own probability.

## Check both examples in Python

Run the block with the Python standard library. Before running it, predict the slope and the 4 km forecast when the learning rate is halved. Both runs start from the same constant prediction.

```python
from math import isclose, log, log1p
from statistics import mean

x, y = [1, 2, 3], [2, 3, 7]
x_bar, y_bar = mean(x), mean(y)
z = [distance - x_bar for distance in x]

def loss_and_gradient(a, w):
    r = [time - (a + w * d) for d, time in zip(z, y)]
    loss = sum(e * e for e in r) / 2
    grad_a = sum(-e for e in r)
    grad_w = sum(-d * e for d, e in zip(z, r))
    return loss, grad_a, grad_w

loss, da, dw = loss_and_gradient(y_bar, 0)
assert (loss, da, dw) == (7, 0, -5)

# Check the slope derivative by perturbing the starting slope in both directions.
h = 1e-5
left = loss_and_gradient(y_bar, -h)[0]
right = loss_and_gradient(y_bar, h)[0]
assert isclose((right - left) / (2 * h), dw, rel_tol=1e-8)

print("eta, slope, J, MSE, prediction at 4 km")
for eta in (0.5, 0.25):
    a, w = y_bar - eta * da, -eta * dw
    J, _, _ = loss_and_gradient(a, w)
    print(eta, w, J, round(2 * J / len(y), 4), a + w * (4 - x_bar))

# Compare the two conditional probabilities from the same table.
flagged_late, missed_late = 16, 4
flagged_on_time, unflagged_on_time = 8, 72
late = flagged_late + missed_late
on_time = flagged_on_time + unflagged_on_time
recall = flagged_late / late
false_alarm_rate = flagged_on_time / on_time
p = flagged_late / (flagged_late + flagged_on_time)
print(f"Recall = {recall:.3f}, precision = {p:.3f}")
prior = late / (late + on_time)
alert_rate = recall * prior + false_alarm_rate * (1 - prior)
assert isclose(recall * prior / alert_rate, p)

for q in (p, 0.9):
    average = -p * log(q) - (1 - p) * log1p(-q)
    print(f"q = {q:.3f}, mean log loss = {average:.3f} nats")
```

The **finite difference** $(J(4,h)-J(4,-h))/(2h)$ checks the analytic derivative using two nearby slopes. In the probability calculation, `log1p(-q)` computes $\log(1-q)$ accurately even when $q$ is very small.

## Check your understanding

1. Why can the residuals sum to zero while changing the slope still improves the prediction?
2. Starting at $(a,w)=(4,0)$, what does one step with $\eta=0.25$ do to the slope, loss and 4 km forecast?
3. Suppose only 10% of future deliveries are late. The alert still catches 80% of delays and flags 10% of on-time deliveries. What fraction of alerts now correspond to delays?
4. The forecasts $2/3$ and $0.9$ predict the same class. Which one gives a smaller mean log loss on the original alerts, and why?

<details>
<summary>Check your answers</summary>

1. The intercept derivative uses $\sum_i r_i$, while the slope derivative uses $\sum_i z_i r_i$. The first sum is zero and the second is $5$.
2. The new slope is $0-0.25(-5)=1.25$. The loss is $J=0.75+(1.25-2.5)^2=2.3125$. At 4 km the forecast is $4+1.25(4-2)=6.5$ minutes.
3. Out of 100 deliveries we expect 8 true alerts and 9 false alerts. The new precision is $8/17\approx47.1\%$.
4. A forecast of $2/3$ matches the observed fraction. The gain from predicting $0.9$ on 16 late deliveries is smaller than the extra loss on the 8 on-time deliveries.

</details>

## Further study

- [Stanford CS229 syllabus](https://cs229.stanford.edu/syllabus-autumn2018.html) — Use the linear algebra and probability review notes to practice matrix products and conditional probabilities.
- [Dive into Deep Learning](https://d2l.ai/) — Work through the calculus and automatic differentiation sections in the preliminaries. Compare the gradient you obtain with the two sums above.
- [Probabilistic Machine Learning: An Introduction](https://probml.github.io/pml-book/book1.html) — Review conditional expectation, variance and covariance before moving to regression and Bayesian inference.
- [Deep Learning by Goodfellow, Bengio and Courville](https://www.deeplearningbook.org/) — Chapters 2–4 cover linear algebra, probability, information theory and numerical computation. Look for eigenvectors before PCA and numerical stability before softmax.
