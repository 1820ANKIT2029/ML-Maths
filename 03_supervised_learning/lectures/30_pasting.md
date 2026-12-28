# 03.6c · Pasting

**Module 03** · Supervised Learning · Syllabus 6c · [Open the notebook](../notebooks/30_pasting.ipynb)  
**Prerequisite** · [Bagging (Bootstrap Aggregating)](29_bagging.md)

[Matrix form](#matrix-form) · [Worked example](#worked-matrix-example) · [Derivation](#quantify-diversity-using-the-membership-matrix) · [Further analysis](#further-analysis) · [Quick revision](#quick-revision)

Pasting trains each learner on a subset drawn without replacement. Each row appears at most once per learner. Different learners can still share rows.

**How does sampling without replacement change overlap between trees?**

![Three subsets of size three are drawn from rows 0 to 5. A and B share rows 0 and 2, while C is disjoint from A.](../diagrams/30_pasting.svg)

*Each learner sees three distinct rows. Learners A and B share two of them even though each draw is without replacement.*

## Make diverse training sets without repeated rows

A team wants each learner to see 300 different transactions out of 1,000. Bootstrap sampling can repeat a transaction within a learner. Pasting selects each learner's subset without replacement so every selected transaction contributes once.

Two independently selected learners may still share rows. For instance, subsets $(0,1,2)$ and $(0,2,4)$ each contain three distinct rows but share two. To eliminate all overlap you would have to partition the data, which is a different training procedure.

### What does a row see across the ensemble?

If each learner draws $m$ rows from $n$, a particular row misses one learner with probability $1-m/n$. With $B$ independent subsets,

$$
P(\text{never sampled})=(1-m/n)^B,\qquad
E[\text{distinct rows used across learners}]=n[1-(1-m/n)^B].\tag{1}
$$

With $m=3,n=6,B=3$, the ensemble uses 5.25 distinct rows on average. The total number of training slots is nine. Increasing subset size gives each learner more information while increasing overlap. At full size a deterministic learner sees the same problem on every fit.

### Rare labels

If $r$ of the $n$ rows are positive, the chance that a subset misses all positives is $\binom{n-r}{m}/\binom nm$ when enough negatives exist. A model that needs both classes may fail to fit. Check class counts in the sampled subsets.

## Matrix form

Let $C\in\{0,1\}^{n\times B}$ indicate membership of $n$ rows in $B$ subsets, each of size $m$. The diagonal of the overlap matrix $G$ equals $m$. An off-diagonal entry counts rows shared by two learners.

$$
C^\top\mathbf1_n=m\mathbf1_B,\qquad G=C^\top C\tag{2}
$$

$$
E[G_{ab}]=\sum_{i=1}^nP(C_{ia}=C_{ib}=1)=m^2/n\quad(a\ne b)\tag{3}
$$

The dot product of two binary columns counts their shared ones. For independent draws each row appears in both with probability $(m/n)^2$. Sum this probability over all rows.

### Derive the expected overlap

Each learner sees a uniformly selected subset of $m$ distinct rows from $n$. A fixed row has inclusion probability $\binom{n-1}{m-1}/\binom nm=m/n$. Two independently drawn subsets both contain it with probability $(m/n)^2$. Sum over rows to get expected overlap. The average prediction is the mean across subset fits. At $m=n$ every learner receives identical data and a deterministic fitting rule gains no sampling diversity.

$$
E[|A\cap B|]=m^2/n\tag{4}
$$

## Worked matrix example

$$
C=\begin{bmatrix}1&1&0\\1&0&0\\1&1&0\\0&0&1\\0&1&1\\0&0&1\end{bmatrix},\qquad G=\begin{bmatrix}3&2&0\\2&3&1\\0&1&3\end{bmatrix}\tag{5}
$$

Columns A and B share rows 0 and 2. A and C share none. For independent uniform three-row draws from six rows the expected overlap is $9/6=1.5$, although the realized overlap is always an integer.

### Expected overlap versus one draw

In this three-learner draw the off-diagonal overlaps are 2, 0 and 1. Their empirical mean is 1. With independent uniform subsets the population mean is $3^2/6=1.5$. The first quantity describes this particular draw. The second describes an average over repeated sampling.

## Quantify diversity using the membership matrix

A learner's subset is the binary column $c_b$ of $C$. For two learners, the squared length of their difference counts exactly the rows that belong to only one subset. Expand using $G=C^\top C$.

$$
\|c_a-c_b\|^2=G_{aa}+G_{bb}-2G_{ab}=2(m-G_{ab}).\tag{6}
$$

For A and B, $m=3$ and $G_{AB}=2$, so only two membership decisions differ. A and C share no rows, and all six decisions differ. The ratio $G_{ab}/m$ is the cosine similarity of the two equal-length membership columns.

### Why overlap can induce dependence

Consider a simple learner that averages the responses in its subset, $f_b=c_b^\top y/m$. For fixed subsets selected independently of the responses, suppose $\operatorname{Cov}(y)=\sigma^2I_n$. The vector of all learner averages is $f=C^\top y/m$, giving

$$
\operatorname{Cov}(f\mid C)=\frac{\sigma^2}{m^2}C^\top C.\tag{7}
$$

Each diagonal is $\sigma^2/m$. Dividing an off-diagonal entry by that variance gives exactly $G_{ab}/m$. Thus the sample means for A and B have correlation $2/3$ in this toy model. More complicated learners need not have that correlation, since their response to shared examples can be nonlinear.

### Trace one matrix entry

![Count the overlap between A and B. Membership of A (1 by 6) times Membership of B (6 by 1) gives Shared rows (1 by 1). Row 1, column 1 gives 2.](../diagrams/matrix/30_pasting.svg)

The first and third products equal one. They correspond to rows 0 and 2 in the sample IDs.

## Further analysis

**How much randomness remains when we train on most rows?**

Derive the variance of the sample mean under sampling without replacement. Compare a three-row subset of four records with three draws with replacement.

For a fixed population of $n>1$ values with variance $v$ using divisor $n$, let $Y_i$ be the value in position $i$ of a uniform random permutation. Their sum is fixed. Exchangeability gives common pairwise covariance $c$ satisfying $0=nv+n(n-1)c$, hence $c=-v/(n-1)$. For a prefix of size $m$,

$$
\operatorname{Var}(\bar Y_m)=\frac{mv+m(m-1)c}{m^2}=\frac{v}{m}\frac{n-m}{n-1}.\tag{8}
$$

For $m=3,n=4$ the variance is a third of the with-replacement value. At full size there is no variation from row selection. The formula applies to the mean, while nonlinear learners have their own sensitivity to subsets.

**Implementation problem.** Enumerate all subsets and all ordered independent draws. Verify the finite-population correction using population variance.

[Companion problem set](../notebooks/30_pasting.ipynb) · [Study note](../notes/30_pasting.md#problems)

**Connection to [Random Forests](28_random_forests.md).** Why can trees trained on the same rows still differ when the full dataset is selected?

## Quick revision

**What to remember.** Subsample size controls both information per learner and overlap between learners.

**Recall.** What changes at $m=n$?

<details>
<summary>Check your answer</summary>

Every entry in $C$ becomes one. All subsets coincide, so a deterministic learner gets no diversity from the sampling step.

</details>

[Matrix notation](../REVISION.md#matrix-notation) · [All revision topics](../REVISION.md) · [Practice in Colab](../notebooks/30_pasting.ipynb)

## Notebook experiment

For six rows, how does subset size change the expected shared fraction and the chance of missing one rare positive?

<details>
<summary>How to interpret the experiment</summary>

The shared fraction rises from one sixth to one. The chance of missing the single positive falls from five sixths to zero. Small subsets create diversity at the price of less information per learner.

</details>

### From the example to a fitted model

A single control changes a response through a quadratic trend and a sinusoidal term. This shared example lets you compare smooth curves and tree-based steps across lessons.

$$
\hat h_k(x)=(\hat f_k\circ\hat\phi_k)(x)\tag{9}
$$

Keep the selected columns in their original units. Estimate subsample trees and leaf values using only the training fold. Apply the frozen pipeline to its validation rows and compare **RMSE** across the same folds. At full sample size the trees may repeat the same decisions. See whether reducing overlap smooths the prediction curve.

<details>
<summary>Formal prediction problem and risk</summary>

For independent pairs $(X,Y)\sim P$ on $\mathbb R^d\times\mathbb R$, consider averages of predictors fitted to subsets without replacement. Use squared prediction error $(y-\hat y)^2$. For a candidate rule $h\in\mathcal H$, $R$ averages over new draws from $P$ and $\hat R_n$ averages over the $n$ observations.

$$
R(h)=\mathbb E_P[\ell(Y,h(X))],\qquad
\hat R_n(h)=\frac1n\sum_{i=1}^n\ell(y_i,h(x_i)).\tag{10}
$$

</details>

## Cost and failure modes

With $B$ learners, fitting costs $O(BT(m))$ plus sampling and storage is $O(BS(m))$ for model sizes $S$. Watch for rare labels missing from small subsets and increased bias. Increase the fraction or use stratified subsamples when needed.

## Check your understanding

1. Compute the probability of disjoint subsets in the six-row example.
2. Switch replacement on while holding the sample fraction fixed. Compare distinct rows per learner. Use only training and validation rows for this experiment.

<details>
<summary>Check your answer to exercise 1</summary>

Fix the first subset. Only its complement is disjoint among $\binom63=20$ possible second subsets. The probability is $1/20$.

</details>

[Compare with Bagging (Bootstrap Aggregating)](29_bagging.md) · [Pipeline concepts](../../12_ml_pipeline_concepts/README.md) · [Module index](../README.md)
