# 13.1b · Domain Adaptation

[Module](../README.md) · [Notation](../REVISION.md#notation) · [Note](../notes/02_domain_adaptation.md) · [Lecture](../lectures/02_domain_adaptation.md) · [Notebook](../notebooks/02_domain_adaptation.ipynb)

## 1. What if labeled training examples come from the wrong population?

Domain adaptation aims to predict in a target population that differs from the labeled source. Under covariate shift the input mix changes but the relationship between inputs and outcomes stays fixed. Ordinary training can give too little influence to cases that dominate deployment.

![Domain Adaptation · Multiplying the source shares by the ratios recovers the target shares.](../diagrams/02_domain_adaptation.svg)

## 2. Mathematical formulation and derivation

| Symbol | Meaning and shape |
|---|---|
| $p_S,p_T$ | source and target input densities or masses |
| $w_i$ | density ratio at source input i |
| $X,y$ | n by d source design and n labels |
| $D$ | diagonal matrix of n weights |
| $\beta$ | d coefficients |
| $R_T$ | expected target loss |

$$
R_T(f)=\mathbb E_T[\ell(f(X),Y)]=\mathbb E_S\!\left[\frac{p_T(X)}{p_S(X)}\ell(f(X),Y)\right]\tag{1}
$$

Inside the target integral replace the conditional label distribution by the identical source conditional. Multiply and divide the input density by the source density. This requires positive source density wherever the target has mass. For squared loss, replace the source expectation by a sample average.

$$
D=\operatorname{diag}(w),\quad J(\beta)=\frac{(X\beta-y)^\top D(X\beta-y)}{2n},\quad X^\top DX\hat\beta=X^\top Dy\tag{2}
$$

The gradient is the weighted residual projected back through X and divided by n. Setting it to zero gives the normal equations. Use least squares on rows scaled by square roots of weights, or add a ridge penalty if needed. Unlabeled target inputs alone cannot verify conditional stability.

## 3. A worked example

Multiply **Density ratios** by **Source shares**. Predict the shape of **Target shares** and work out its first entry.

![Density ratios times Source shares gives Target shares](../diagrams/matrix/02_domain_adaptation.svg)

$$
\begin{bmatrix}0.25&0\\0&4\end{bmatrix}\quad\times\quad\begin{bmatrix}0.8\\0.2\end{bmatrix}=\begin{bmatrix}0.2\\0.8\end{bmatrix}\tag{3}
$$

The first entry is $(0.25)(0.8) + (0)(0.2)=0.2$. Group B receives sixteen times the per-example influence of A. One noisy label in B can now have a large effect.

## 4. How many equally weighted observations would have similar precision?

Condition on fixed nonnegative weights with positive sum. For independent centered errors of common variance $v$, the variance of the weighted mean is $v\sum_i w_i^2/(\sum_i w_i)^2$. Set this equal to $v/n_{\rm eff}$ for $v>0$.

$$
n_{\rm eff}=\frac{(\sum_i w_i)^2}{\sum_i w_i^2}\le n\tag{4}
$$

Cauchy–Schwarz gives the inequality. Equal positive weights attain n. One dominant weight pushes the effective size toward one.

**Can matching input histograms fix a reversed labeling rule?**

No. The same input may have a different expected label in the two domains. Look for target supervision or additional structure.

## 5. Design choices and computational cost

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Weight cap | largest allowed ratio | biases the population mix | permits unstable estimates |
| Ridge penalty | numerical stabilization | unstable rare directions | shrinks useful effects |

**Strengths**

- Uses unlabeled target inputs.
- Makes the deployment objective explicit.

**Limitations**

- Cannot recover absent source regions.
- Incorrect conditional assumptions can increase target risk.

**Time and space.** Given ratios, weighted dense least squares needs $O(nd^2+d^3)$ work and $O(d^2)$ streaming Gram storage. Linear prediction takes $O(d)$ time and parameter space.

## 6. Experiment

Fit a deliberately restricted constant model before and after a shift in group proportions. Compare weighted and unweighted target losses.

The weighted constant should approach the target mean. Track how the effective sample size changes with the cap.

## 7. Problems for review

**1. If the true regression function lies in the model class, why might weighting help less?**

<details>
<summary>Worked solution</summary>

Both population objectives have the same conditional-mean solution under stable conditionals and adequate support. Weighting can still change finite-sample variance.

</details>

**2. Give group B a different label mean in the target population only. Which part of the derivation fails?**

<details>
<summary>Worked solution</summary>

The conditional substitution fails. Correcting group frequencies cannot change the observed conditional means.

</details>

[Open the problem set](../notebooks/02_domain_adaptation.ipynb) · [Transfer Learning](../notes/01_transfer_learning.md) · [Zero-Shot Learning](../notes/06_zero_shot.md) · [Federated Learning](../notes/12_federated_learning.md)

Further reading · [Sugiyama et al. · Covariate shift](https://jmlr.org/papers/v8/sugiyama07a.html)
