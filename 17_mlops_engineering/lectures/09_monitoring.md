# 17.9 · Monitoring and Observability

[Module](../README.md) · [Notation](../REVISION.md#notation) · [Note](../notes/09_monitoring.md) · [Lecture](../lectures/09_monitoring.md) · [Notebook](../notebooks/09_monitoring.ipynb)

## 1. When a dashboard shows more errors, did the model get worse or did the population change?

Monitoring tracks service behavior, input distributions and model outcomes over time. Observability adds enough context to investigate why a signal changed. Group-level counts can separate a harder traffic mix from deterioration within groups.

1. Record the model version, decision time, inputs needed for diagnosis and delayed outcome key.
2. Compare current windows with a fixed reference using consistent bins and cohort definitions.
3. Decompose changes, check uncertainty and investigate a concrete operational cause.

~~~text
inputs -> feature quality -> predictions -> service metrics
                               |
outcomes arriving later -------+--> cohort errors --> investigate
~~~

![With error rates of 5 and 25 percent, a larger share of hard cases raises the overall rate even when each group's error stays fixed.](../diagrams/09_monitoring.svg)

## 2. Mathematical formulation and derivation

| Symbol | Meaning and shape |
|---|---|
| $M$ | g by n group membership matrix with one group per case |
| $e$ | n-vector of observed binary errors |
| $c$ | g-vector of positive group counts |
| $r$ | g-vector of mean error rates |
| $w$ | group shares summing to one |

Each row of M selects one group's errors. Divide their sum by group size to compute the rate. Keep empty groups separate rather than assigning zero risk.

$$
c=M\mathbf1_n,\quad r=\operatorname{diag}(c)^{-1}Me,\quad w=c/n,\quad R=w^\top r\tag{1}
$$

To compare baseline zero and current window one, add and subtract the risk of the baseline rates under the new group mix.

$$
R_1-R_0=(w_1-w_0)^\top r_0+w_1^\top(r_1-r_0)\tag{2}
$$

The first term measures composition change with rates held fixed. The second measures within-group change at the new mix. The decomposition is descriptive. It cannot prove the cause of an observed change.

## 3. A worked example

Multiply **Window shares** by **Group error rates**. What shape should **Overall errors** have? Calculate its first entry before continuing.

![Window shares times Group error rates gives Overall errors](../diagrams/matrix/09_monitoring.svg)

$$
\begin{bmatrix}0.75&0.25\\0.25&0.75\end{bmatrix}\quad\times\quad\begin{bmatrix}0.05\\0.25\end{bmatrix}=\begin{bmatrix}0.1\\0.2\end{bmatrix}\tag{3}
$$

The first entry is $(0.75)(0.05) + (0.25)(0.25)=0.1$. Baseline error is 0.10 and current error is 0.20. All ten percentage points are explained by the new mix in this example.

#### How much probability mass moved?

For two normalized histograms p and q on the same bins, total variation is half the sum of absolute differences.

$$
\operatorname{TV}(p,q)=\frac12\sum_j|p_j-q_j|,\qquad 0\le\operatorname{TV}\le1\tag{4}
$$

Positive and negative changes cancel in the signed sum, so the absolute sum counts the moved mass twice. Here TV is 0.5. A distribution change alone cannot establish degraded predictions.

## 4. Extending the model

### What if outcome coverage differs by group?

Let $a_j$ be the probability of observing the label for a member of group j. Among labeled examples the effective group weights become

$$
\tilde w_j=\frac{w_ja_j}{\sum_kw_ka_k}\tag{5}
$$

Even if labels are missing randomly within each group, the overall measured mean may differ from the deployed population mean. Standardizing by traffic shares helps under that assumption. Dependence on the unobserved error within a group requires additional evidence.

### Does the order of attribution matter?

Equation (2) changes the mix first, then the rates. An equally valid path changes the rates first. Let $\Delta w=w_1-w_0$ and $\Delta r=r_1-r_0$. Expand the current risk around the old window.

$$
\begin{aligned}
R_1-R_0 &=(w_0+\Delta w)^\top(r_0+\Delta r)-w_0^\top r_0\\
&=\Delta w^\top r_0+w_0^\top\Delta r
+\underbrace{\Delta w^\top\Delta r}_{\text{interaction}}.
\end{aligned}
$$

Changing the mix first allocates the interaction to the within-group term $w_1^\top\Delta r$. Changing rates first allocates it to the mix term $\Delta w^\top r_1$. If there is no preferred order, averaging the two paths divides the interaction equally.

$$
\text{mix}=\Delta w^\top\frac{r_0+r_1}{2},
\qquad
\text{within}=\frac{(w_0+w_1)^\top}{2}\Delta r.\tag{6}
$$

**Check on a changed window.** Keep the shares in equation (3). Now let the remote error rate rise from $0.25$ to $0.35$ while the local rate stays at $0.05$. The current risk is $0.25(0.05)+0.75(0.35)=0.275$, an increase of 17.5 percentage points. The interaction is $0.5(0.10)=0.05$.

| Attribution order | Mix (percentage points) | Within groups (percentage points) |
|---|---:|---:|
| Mix first | 10 | 7.5 |
| Rates first | 15 | 2.5 |
| Average of both | 12.5 | 5 |

All paths explain the same increase. Report the convention when comparing teams or dashboards. Without a common set of groups with observed rates in both windows, some counterfactual terms cannot be estimated directly.

### Which risks remain identifiable without labels?

Let the window contain $N>0$ cases, $O$ observed outcomes and $E$ confirmed errors. The missing $N-O$ outcomes can contain anywhere from zero to $N-O$ errors, so
$$
\frac EN\le R\le\frac{E+N-O}{N}.
$$
Both endpoints are attainable absent further assumptions. The raw observed rate needs $O>0$. Standardizing visible group rates to the true mix also needs observations for every positive-weight group and representative outcomes within each group. These bounds require neither assumption. If no labels arrive, they reduce to $[0,1]$.

## 5. Design choices and computational cost

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Window size | sample stability | noisy fluctuations | late signals |
| Minimum slice count | reporting precision | unstable subgroup estimates | rare groups disappear |

**Strengths**

- Separates population and within-group effects.
- Works with compact sufficient counts.

**Limitations**

- Group definitions can hide finer changes.
- Delayed or selective labels can distort measured rates.

**Time and space.** A streaming count update takes constant time for one known group. A complete pass takes $O(n+g)$ work and $O(g)$ aggregate storage. Dense M is pedagogical.

| Concept | How it works and what to check |
|---|---|
| **1. Telemetry contract** | Specify units, timestamps, identifiers, versions and retention. |
| **2. Metrics** | Aggregate request volume, error rates and latency distributions. |
| **3. Logs** | Record minimal structured events with sensitive data removed. |
| **4. Traces** | Connect stages of a single request to locate slow dependencies. |
| **5. Data quality** | Track invalid values, missingness and broken schema contracts. |
| **6. Feature freshness** | Measure age since the last successful update. |
| **7. Covariate shift** | Compare input frequencies between baseline and current populations. |
| **8. Prediction drift** | Track score distributions and decision rates for a fixed model version. |
| **9. Label shift** | Inspect changing label prevalence when representative outcomes arrive. |
| **10. Concept drift** | Investigate changes in conditional outcomes given comparable inputs. |
| **11. Delayed labels** | Report label maturity and coverage before comparing performance. |
| **12. Slice monitoring** | Break down errors by meaningful groups with sample counts. |
| **13. Calibration** | Compare predicted confidence with observed success rates. |
| **14. Training–serving skew** | Replay logged inputs through both feature implementations. |
| **15. Alert design** | Use minimum sample sizes, persistence and severity rules tied to action. |
| **16. Investigation** | Connect signals to upstream revisions, releases and changes in user mix. |

## 6. Engineering case and experiment

A delivery model begins receiving more remote orders. Report a fixed-mix comparison before recommending retraining. If remote orders also became harder because of a carrier change, the second component should become positive.

**Lab.** Build two labeled windows with exact group counts. Change the population mix first and then introduce a within-group regression.

**Check.** The two components must sum to the observed risk change. Identical within-group rates imply zero within-group contribution.

## 7. Problems for review

1. Construct two windows where every group's error falls yet aggregate error rises. Show both attribution orders. Which interpretation would you give a model owner and which would you give an operations team?
2. Suppose 60 of 300 remote outcomes have matured and 21 are errors. Without an assumption about the missing outcomes, bound the final remote error rate. Can a fixed rollback threshold already be justified?
3. Predefine a warning rule using minimum label coverage, a risk threshold and a persistence period. Simulate a mix-only change and a within-group regression with delayed labels. Compare false alarms and time to detection. Update the dashboard only with information available at each simulated time.

[Open the problem set](../notebooks/09_monitoring.ipynb) · [MLOps Foundations](../notes/01_mlops_foundations.md) · [CI/CD/CT for ML](../notes/08_ci_cd_ct.md) · [Model Reliability and SRE](../notes/10_reliability_sre.md)

Further reading · [TensorFlow Data Validation](https://www.tensorflow.org/tfx/data_validation/get_started) · [Monitoring distributed systems](https://sre.google/sre-book/monitoring-distributed-systems/) · [Rules of ML](https://developers.google.com/machine-learning/guides/rules-of-ml)
