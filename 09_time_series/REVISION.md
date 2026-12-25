# Time series revision guide

[Module 09](README.md) · [Forecast origins](#forecast-origins) · [Matrix derivation](#matrix-derivation) · [Evaluation](#evaluation)

## Notation

The symbol tables in each lesson give the local meanings. A letter can play a different role in another model. In particular $B$ often shifts a series back one step, while in a regression it can denote a coefficient matrix.

| Symbol | Meaning |
|---|---|
| $t,T,h,H$ | Time index, forecast origin, steps ahead and maximum horizon |
| $y_t,x_t$ | Target at t and possible feature vector available at t |
| $\mathcal F_T$ | All information available by T, including announcements already released |
| $\hat y_{T+h\mid T}$ | Forecast for date $T+h$ made at T |
| $E_T,\operatorname{Var}_T$ | Expectation and variance conditional on $\mathcal F_T$ |
| $e_{T,h}$ | Realized forecast error $y_{T+h}-\hat y_{T+h\mid T}$ |
| $\epsilon_t$ | Innovation, the part unpredictable given previous information under the model |
| $B^s y_t$ | $y_{t-s}$ for seasonal lag s |
| $\Delta,\Delta_s$ | Ordinary difference $1-B$ and seasonal difference $1-B^s$ |
| $n,p,d$ | Commonly sample count, feature or lag count and channel count. In ARIMA d counts differences. |
| $X^\top,I,\mathbf1$ | Transpose, identity matrix and vector of ones with compatible dimensions |
| $X_{i:},X_{:j}$ | Row i and column j |
| $\operatorname{diag}(v),\odot$ | Diagonal matrix constructed from v and entrywise multiplication |
| $\mathbf1[A]$ | Indicator equal to one when condition A holds and zero otherwise |
| $\nabla_\theta L,\eta$ | Gradient of loss L with respect to parameters $\theta$ and step size |
| $\sigma(z)$ | Logistic sigmoid $1/(1+\exp(-z))$. A standalone $\sigma$ often denotes a standard deviation. |
| $\mathcal N(\mu,\Sigma)$ | Gaussian distribution with mean $\mu$ and covariance $\Sigma$ |
| $\alpha,\tau$ | Often a miscoverage probability and a quantile probability. In smoothing models $\alpha$ is a gain. |

For matrices $A\in\mathbb R^{m\times p}$ and $B\in\mathbb R^{p\times k}$, the result has m rows and k columns. The shared dimension specifies how many products enter each sum.

$$
(AB)_{ij}=\sum_{r=1}^p A_{ir}B_{rj},\qquad
\|A\|_F^2=\sum_{i=1}^m\sum_{r=1}^p A_{ir}^2.
$$

The colored matrix diagrams follow this rule. Teal selects the first row of the left matrix, amber the first column of the right matrix and navy their dot product.

## Forecast origins

Suppose daily observations are 2, 4, 3, 5, 7, 6, 8, 9. On day six we want to forecast two days ahead using the last two values. Define a feature row at origin t as $(1,y_t,y_{t-1})$. Its label is $y_{t+2}$.

~~~text
Date             1   2   3   4   5   6   |   7   8
Value            2   4   3   5   7   6   |   ?   ?
Last fit row             3   5  ---->6   |   (label observed)
Forecast row                     7   6   |  ---->?
                                     ^   |
                                 issue   |   future
~~~

Only origins two, three and four have both complete features and known labels. The row at five has a missing label on day six even though both its inputs are observed.

$$
X=\begin{bmatrix}1&4&2\\1&3&4\\1&5&3\end{bmatrix},
\qquad z=\begin{bmatrix}5\\7\\6\end{bmatrix},
\qquad x_6^\top=\begin{bmatrix}1&6&7\end{bmatrix}.
$$

For a reporting delay of r days, keep a training row only if $t+h+r\le T$. Calendar dates can be known in advance. Realized weather usually arrives later, so use the weather forecast available on the issue date when reproducing a past decision.

| Evaluation design | Forecast made at day six | When day seven arrives |
|---|---|---|
| Fixed origin | Produce days seven and eight together | Keep both predictions unchanged for scoring |
| Rolling one step | Predict day seven | Refresh inputs and predict day eight |
| Expanding training | Fit on all observations through six | Refit on all available history if the schedule calls for it |
| Sliding training | Fit on the latest w observations | Drop the oldest observation when adding a new one |

The first two rows define what is being evaluated. The last two define how training history is selected. A forecast can refresh its inputs without refitting its weights.

## Matrix derivation

Take the direct two-step model $z=X\beta+e$ from the example. Here $\beta$ contains an intercept and two lag weights. Expanding the squared loss gives

$$
J(\beta)=\tfrac12(z-X\beta)^\top(z-X\beta)
=\tfrac12 z^\top z-\beta^\top X^\top z+\tfrac12\beta^\top X^\top X\beta.
$$

Since $X^\top X$ is symmetric, its quadratic term contributes $X^\top X\beta$ to the gradient. At an unconstrained optimum,

$$
\nabla J=X^\top(X\beta-z)=0,\qquad
\begin{bmatrix}3&12&9\\12&50&35\\9&35&29\end{bmatrix}\hat\beta
=\begin{bmatrix}18\\71\\56\end{bmatrix}.
$$

The solution is $(3,0,1)^\top$. The fitted rule adds three to the older lag, so the day-eight forecast is ten. After the true value nine arrives, the signed error is minus one. The training error was zero because three independent equations determined three unknowns. This tiny sample provides little evidence of generalization.

**A useful diagnostic.** At the optimum, each design column has zero dot product with the fitted residual vector. An intercept therefore makes the training residuals sum to zero. This algebraic condition says nothing about autocorrelation or later bias. For numerical work solve least squares with QR or SVD. Ridge can stabilize nearly redundant columns.

## Evaluation

**1. Choose a baseline before fitting.** A last-value forecast repeats $y_T$. A seasonal naive forecast repeats the last observed cycle. For period s and positive horizon h its forecast is $y_{T+h-s\lceil h/s\rceil}$. Compare at identical dates, horizons and information cutoffs.

**2. Fit in chronological order.** Fit imputers, scalers, seasonal templates and learned frequencies within each training prefix. Select settings on later validation dates. Reserve a subsequent block for interval calibration if needed and keep the final test block separate. For monitoring, distinguish a retrospective smoother from a score actually available at the alarm time.

**3. Score by horizon.** For m eligible origins, let $e_i$ denote the error at the chosen horizon.

$$
\mathrm{MAE}=\frac1m\sum_i|e_i|,\qquad
\mathrm{RMSE}=\sqrt{\frac1m\sum_i e_i^2},\qquad
\mathrm{MASE}=\frac{\mathrm{MAE}}{\frac1{T-s}\sum_{t=s+1}^T|y_t-y_{t-s}|}.
$$

MAE uses original units. RMSE penalizes large misses more heavily. MASE compares average error to a training-period naive scale. Its denominator must be positive. Use the corresponding training scale per series or fold when aggregating. For errors $(-1,0,5)$, MAE is two and RMSE is $\sqrt{26/3}\approx2.94$.

**4. Evaluate uncertainty.** For a quantile q use mean pinball loss with per-case cost $\max(qe,(q-1)e)$. For intervals with endpoints $l_i,u_i$ report both empirical coverage and mean width.

$$
\widehat C=\frac1m\sum_i\mathbf1[l_i\le y_i\le u_i],\qquad
\overline W=\frac1m\sum_i(u_i-l_i).
$$

A very wide interval can cover almost everything. Compare width at similar coverage and inspect coverage by horizon, season and recent time block. Marginal coverage for individual dates does not imply simultaneous coverage of an entire path. Ordinary split conformal reasoning needs exchangeable scores. A chronological split alone cannot establish that condition.

**5. Evaluate alerts as events.** Specify a matching tolerance. Merge repeated alerts from overlapping windows according to a fixed rule and match each incident at most once. Record precision, recall, false alarms per unit time and delay from incident onset. Offline segmentation uses later evidence. Use an online detector when the decision must be made immediately.

## Check your understanding

| Observation | First question to investigate | Lesson |
|---|---|---|
| One-step results look much better than a weekly plan | Did the evaluation refresh inputs from later outcomes? | [Lag regression](notes/12_lag_regression.md) |
| Seasonal spikes grow with the level | Are ratios steadier than differences? | [Classical decomposition](notes/43_classical_decomposition.md) |
| Strong negative correlation follows differencing | Did the transformation introduce shared noise? | [Differencing](notes/48_differencing.md) |
| Intervals are too narrow after a volatility change | Do recent errors resemble calibration errors? | [Conformal prediction](notes/34_conformal.md) |
| A long run of small misses precedes an alarm | Would cumulative evidence detect the shift sooner? | [Control charts](notes/35_spc.md) |
| Individual sensor distributions look stable | Have cross-channel relationships changed? | [MSCRED](notes/39_mscred.md) |

Further reading · [Rolling-origin evaluation](https://otexts.com/fpp3/tscv.html) · [Forecast accuracy](https://otexts.com/fpp3/accuracy.html) · [Time series conformal prediction](https://arxiv.org/abs/2107.07511)
