# 03.6l · NGBoost (Natural Gradient Boosting)

[Module index](../README.md) · [Matrix notation](../REVISION.md#matrix-notation) · [Full lecture](../lectures/39_ngboost.md) · [Worked matrix example](../lectures/39_ngboost.md#worked-matrix-example) · [Colab notebook](../notebooks/39_ngboost.ipynb)

### 1. The Big Picture (What & Why)

**How can a model predict both a typical value and changing uncertainty?**

- **What is it?** NGBoost learns a range of possible outcomes for each input. For example, it can estimate both a typical delivery time and how widely times might vary.
- **Why do we use it?** A mean prediction hides changing noise levels. Estimating a distribution lets two cases with the same mean have different intervals.
- **Real-World Analogy:** A weather report can give the same expected temperature on two days but a wider range for the stormy day.
- **Best Used For:** Regression where uncertainty varies by input, such as delivery times under different traffic conditions.

### 2. How It Works (Intuition & Algorithm)

1. Select an output distribution and initialize its parameters.
2. Calculate each row's loss gradient and solve the Fisher information system.
3. Fit one learner per parameter direction, choose a step and repeat. Return a distribution for new inputs.

### 3. Visual / Diagram

```text
input -> mean trees      -> mu --------+
      -> log-scale trees -> exp(s) ----+-> Normal forecast
                                       -> interval
```

![Two normal forecasts share a mean of 30 minutes. The standard deviations are 1 and 4, giving a narrow and a wide distribution respectively.](../diagrams/39_ngboost.svg)

*For these illustrative normal forecasts, the central 90% intervals are about 28.4–31.6 and 23.4–36.6 minutes. The second route needs a larger time buffer.*

### 4. The Math (Normal Form & Core Equations)

**Symbols and dimensions**

A shape of $1$ means a scalar. Vectors are columns. $A^\top$ means the transpose of $A$, with rows and columns exchanged. The column order is always mean first and log standard deviation second. A positive change in the second column multiplies the scale.

| Symbol | Shape | Meaning in this model |
|---|---|---|
| $\Theta,\ \mu,\ s$ | $n\times2,\ n\times1,\ n\times1$ | Model parameters for $n$ rows, with mean in the first column and log standard deviation in the second. |
| $\sigma_i,\ z_i$ | $1$ | Positive scale $e^{s_i}$ and standardized residual $(y_i-\mu_i)/\sigma_i$ of observed response $y_i$. |
| $g_i,\ I_i$ | $2\times1,\ 2\times2$ | Ordinary gradient of negative log density and Fisher information $E[g_i g_i^\top]$ under the fitted distribution. |
| $d_i,\ D,\ U$ | $2\times1,\ n\times2,\ n\times2$ | Natural descent target, all stacked target rows, and fitted weak-learner corrections. |
| $\eta,\ \rho$ | $1$ | Learning rate and line-search scale multiplying the fitted correction. |

**Model / Hypothesis Equation (Normal Form):** $Y_i\mid x_i\sim\mathcal N(\mu_i,\sigma_i^2)$ with learned location $\mu_i$ and log standard deviation $s_i$.

**Loss / Objective Function:** Minimize mean negative log likelihood $n^{-1}\sum_i(s_i+z_i^2/2)$ up to constants. Narrow forecasts pay a large standardized error when wrong.

**How the equations follow**

The Gaussian negative log density is $\ell_i=s_i+(y_i-\mu_i)^2e^{-2s_i}/2$ up to constants. Differentiating gives the two entries of $g_i$ below. Under the model $z$ has a standard normal distribution with $E[z^2]=1$, $E[z^4]=3$ and zero odd moments.

$$
E[(1-z^2)^2]=1-2E[z^2]+E[z^4]=2,\qquad E[z(1-z^2)]=0.\tag{1}
$$

These moments explain the second diagonal entry and the zeros off the diagonal of the Fisher matrix. Solving $I_i d_i=-g_i$ puts the mean correction in target units. For $|z_i|>1$ the scale target is positive, encouraging a wider distribution.

**Matrix form**

$$
g_i=\begin{bmatrix}-z_i/\sigma_i\\1-z_i^2\end{bmatrix},\quad I_i=\begin{bmatrix}\sigma_i^{-2}&0\\0&2\end{bmatrix}\tag{2}
$$

$$
d_i=-I_i^{-1}g_i=\begin{bmatrix}y_i-\mu_i\\(z_i^2-1)/2\end{bmatrix}\tag{3}
$$

**Optimization / Update Rule:** Fit a two-column correction $U$ to the natural descent directions $d_i$ above. Update $\Theta\leftarrow\Theta+\eta\rho U$ with shrinkage $\eta$ and line-search multiplier $\rho$.

**Worked example**

$$
y=\begin{bmatrix}5\\1\end{bmatrix},\quad\mu=\begin{bmatrix}1\\1\end{bmatrix},\quad \sigma=\begin{bmatrix}2\\2\end{bmatrix},\quad z=\begin{bmatrix}2\\0\end{bmatrix}\tag{4}
$$

$$
D=\begin{bmatrix}d_1^\top\\d_2^\top\end{bmatrix}=\begin{bmatrix}4&1.5\\0&-0.5\end{bmatrix}\tag{5}
$$

Fit a weak learner to each column of $D$. An exact step of size 0.1 would give means $(1.4,1)^\top$ and scales $(2e^{0.15},2e^{-0.05})^\top$. The second row already has the correct mean, but its scale target is negative.

**Trace one matrix entry**

![Rescale both rows of the negative gradient. Negative gradients (2 by 2) times Inverse Fisher (2 by 2) gives Natural targets (2 by 2). Row 1, column 2 gives 3/2.](../diagrams/matrix/39_ngboost.svg)

The first location correction becomes 4 while the log-scale correction becomes 1.5. Both are targets before shrinkage.

**Key Assumptions:** The forecast family should capture the outcome shape. Fisher information must be usable and the scale strictly positive.

#### Further analysis

**Do wider intervals always make a probabilistic forecast better?**

For a fixed Gaussian predictive mean and several held-out responses, find the single standard deviation minimizing mean negative log likelihood. State the exceptional case.

<details>
<summary>Worked argument</summary>

Let $r_i$ be the residuals and $M=n^{-1}\sum_i r_i^2$. For positive common scale $s$, average negative log likelihood up to a constant is

$$
L(s)=\log s+\frac{M}{2s^2},\qquad L'(s)=\frac{s^2-M}{s^3}.\tag{6}
$$

For $M>0$ the derivative changes sign at $\sqrt M$. The log term charges for spreading mass too widely. If $M=0$, likelihood favors collapse toward zero scale. This diagnostic uses a fixed mean and common scale. Evaluate a tuned forecast on fresh data.

</details>

[Full lecture and related problem](../lectures/39_ngboost.md#further-analysis)

### 5. Key Hyperparameters & Trade-offs

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| learning_rate | Update shrinkage | Slow adaptation | Unstable scale |
| n_estimators | Boosting rounds | Misses variation | Overconfident intervals |

**Strengths (Pros):**

- Predicts input-dependent spread
- Uses a distributional score

**Weaknesses (Cons):**

- More fits per round
- Calibration depends on family choice

**Time & Space Complexity:** For $T$ rounds and two parameters, tree fit time $A$ and $r$ line-search evaluations per round give roughly $O(T(2A+rn))$ time. Store $O(n+2TL)$ values for $L$ leaves per tree plus workspace. Score depth-$D$ trees in $O(2TD)$ time and constant scratch.

### 6. Practical Checks & Companion Notebook

**Preprocessing Required:** Tree splits need no standardization. Encode categorical columns and, if required by the estimator, impute missing values inside the pipeline.

**Sanity Check:** Compare empirical 90% coverage and interval widths across low- and high-noise inputs. Also check held-out log likelihood.

**Before the experiment.** How much does the preferred scale depend on the residual size?

**Practice:** [Open the Colab notebook](../notebooks/39_ngboost.ipynb). Compute the highlighted entry by hand, verify it in **Matrix check**, then try the **Quick fit** or the full validation experiment.

### 7. Interview / Exam One-Liners & Connections

- **Common Mistake / Gotcha:** Accurate means can coexist with unreliable intervals. Coverage alone rewards unnecessarily wide intervals.
- **Related Topics:** [Gaussian Processes](15_gaussian_processes.md) · [Bayesian Linear Regression](08_bayesian_linear_regression.md) · [Gradient Boosting Machines (GBM)](33_gradient_boosting.md)

#### Problems

1. When does the log-scale target switch from shrinking to expanding the interval?
2. For a fixed Gaussian predictive mean and several held-out responses, find the single standard deviation minimizing mean negative log likelihood. State the exceptional case.
3. Compare candidate scales for residuals 1 and minus 3. Locate the best scale analytically and verify it on a dense grid.

<details>
<summary>Check your reasoning</summary>

At $|z_i|=1$. Larger absolute standardized residuals give positive scale targets. Evaluate the resulting intervals on new observations because the fitted learners approximate these rowwise targets.

</details>

[Work through problems 2 and 3 in Colab](../notebooks/39_ngboost.ipynb)
