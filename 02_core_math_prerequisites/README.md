# Module 02 · Core Mathematical Prerequisites

**Syllabus p. 1** · Linear algebra, statistics, calculus, optimization, probability and information theory

A courier predicts four minutes for every delivery. Across three trips, the signed errors add to zero. **Can distance still improve the prediction?** Work through the same three trips used in Module 03 to see why the answer depends on a second sum.

## From three trips to a matrix

The training distances have mean $\bar x=2$ km. Center each distance by subtracting that mean, so $z_i=x_i-\bar x$. The mean delivery time is $\bar y=4$ minutes.

| Distance $x_i$ (km) | Time $y_i$ (min) | Centered distance $z_i$ | Error $r_i=y_i-4$ | $z_i r_i$ |
|---:|---:|---:|---:|---:|
| 1 | 2 | −1 | −2 | 2 |
| 2 | 3 | 0 | −1 | 0 |
| 3 | 7 | 1 | 3 | 3 |
| **Sum** | | **0** | **0** | **5** |

The constant prediction overestimates the shortest trip and underestimates the longest. Both errors point toward a **positive slope**.

Let $a$ be the predicted time at the mean distance and $w$ the extra minutes per kilometre. Each row of the design matrix $\mathbf A$ supplies the two inputs to the dot product $\hat y_i=a+wz_i$.

$$
\underbrace{\begin{bmatrix}1&-1\\1&0\\1&1\end{bmatrix}}_{\mathbf A\ (3\times2)}
\underbrace{\begin{bmatrix}a\\w\end{bmatrix}}_{\boldsymbol\theta\ (2\times1)}
=
\underbrace{\begin{bmatrix}a-w\\a\\a+w\end{bmatrix}}_{\hat{\mathbf y}\ (3\times1)}.
$$

## From errors to a gradient

The residual vector is $\mathbf r=\mathbf y-\mathbf A\boldsymbol\theta$. Use half the sum of squared errors as the loss, $J=\tfrac12\mathbf r^\top\mathbf r$. At $(a,w)=(4,0)$ the loss is $\tfrac12(4+1+9)=7$.

Increasing $a$ lowers every residual equally. Increasing $w$ changes each residual by $-z_i$ per unit of slope. Applying the chain rule to $\tfrac12 r_i^2$ gives the two sums from the table.

$$
\nabla J
=\begin{bmatrix}-\sum_i r_i\\-\sum_i z_i r_i\end{bmatrix}
=-\mathbf A^\top\mathbf r
=\begin{bmatrix}0\\-5\end{bmatrix}
\quad\text{at }(4,0).
$$

Take one gradient descent step with learning rate $\eta=0.5$.

$$
\boldsymbol\theta_{\text{new}}
=\boldsymbol\theta-\eta\nabla J
=\begin{bmatrix}4\\0\end{bmatrix}
-0.5\begin{bmatrix}0\\-5\end{bmatrix}
=\begin{bmatrix}4\\2.5\end{bmatrix}.
$$

The predictions are now $1.5,4,6.5$ minutes. The residuals are $0.5,-1,0.5$, and the loss falls to **0.75**. Both sums in the gradient are now zero.

### Why one step worked

Centering makes $\sum_i z_i=0$, so the two columns of $\mathbf A$ are orthogonal. The best intercept stays at $\bar y$ as the slope changes. Setting the slope derivative to zero gives

$$
w=\frac{\sum_i (x_i-\bar x)(y_i-\bar y)}{\sum_i (x_i-\bar x)^2}
=\frac{5}{2}=2.5.
$$

This is the sample covariance of distance and time divided by the sample variance of distance. The common divisor $n-1$ cancels. Here $\eta=1/\sum_i z_i^2$ happens to reach the minimum in one step from the mean prediction. If all distances were equal, the denominator would be zero and the data could not determine a slope.

**Predict a new trip.** Keep the training mean fixed. For 4 km the prediction is $4+2.5(4-2)=9$ minutes. Expanding the centered formula gives $\hat y=-1+2.5x$, the line used in Module 03. The longest training trip was 3 km, so this prediction is an extrapolation.

## From a delay alert to a probability

Suppose 20 of 100 deliveries arrive late. A system flags 16 of the 20 late deliveries and 8 of the 80 on-time deliveries. If a delivery is flagged, how likely is it to be late?

Let $L$ mean late and $F$ mean flagged. The system catches $P(F\mid L)=16/20=0.8$ of late deliveries. For a customer who has received an alert, the relevant group is the 24 flagged deliveries. Bayes’ rule gives

$$
P(L\mid F)=\frac{P(F\mid L)P(L)}{P(F)}
=\frac{0.8\times0.2}{0.24}=\frac{16}{24}=\frac23.
$$

For binary cross-entropy, each delivery contributes $-\log p$, where $p$ is the probability assigned to the outcome that occurred. A forecast of $2/3$ for late delivery incurs a loss of $-\log(2/3)\approx0.405$ if late and $-\log(1/3)\approx1.099$ if on time. The less likely outcome costs more.

## Check both examples in Python

Run this with the Python standard library. Before changing the learning rate to $0.25$, predict how the slope and the 4 km forecast will change.

```python
from math import log
from statistics import mean

x, y = [1, 2, 3], [2, 3, 7]
x_bar = mean(x)
z = [distance - x_bar for distance in x]
a, w = mean(y), 0

def loss_and_gradient(a, w):
    r = [time - (a + w * d) for d, time in zip(z, y)]
    loss = sum(e * e for e in r) / 2
    grad_a = sum(-e for e in r)
    grad_w = sum(-d * e for d, e in zip(z, r))
    return loss, grad_a, grad_w

loss, da, dw = loss_and_gradient(a, w)
print("Initial loss and gradient", loss, da, dw)  # 7.0 0 -5
eta = 0.5
a, w = a - eta * da, w - eta * dw
print("New loss and gradient", *loss_and_gradient(a, w))  # 0.75 0.0 0.0
print("Slope and 4 km forecast", w, a + w * (4 - x_bar))  # 2.5 9.0

p_late = 16 / (16 + 8)
print("Probability of delay given an alert", p_late)  # 2/3
print("Log losses", round(-log(p_late), 3), round(-log(1 - p_late), 3))  # 0.405 1.099
```

## Further study

- [Stanford CS229 syllabus](https://cs229.stanford.edu/syllabus-autumn2018.html) — Use the linear algebra and probability review notes to practice matrix products and conditional probabilities.
- [Dive into Deep Learning](https://d2l.ai/) — Work through the calculus and automatic differentiation sections in the preliminaries. Compare the gradient you obtain with the two sums above.
- [Probabilistic Machine Learning: An Introduction](https://probml.github.io/pml-book/book1.html) — Review conditional expectation, variance and covariance before moving to regression and Bayesian inference.
- [Deep Learning by Goodfellow, Bengio and Courville](https://www.deeplearningbook.org/) — Chapters 2–4 cover linear algebra, probability, information theory and numerical computation. Look for eigenvectors before PCA and numerical stability before softmax.
