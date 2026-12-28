# 03.3a · Naive Bayes (Gaussian, Multinomial, Bernoulli)

**Module 03** · Supervised Learning · Syllabus 3a · [Open the notebook](../notebooks/13_naive_bayes.ipynb)  
**Prerequisite** · [Logistic Regression](05_logistic_regression.md)

[Matrix form](#matrix-form) · [Worked example](#worked-matrix-example) · [Derivation](#estimate-the-likelihood-tables-from-labeled-data) · [Further analysis](#further-analysis) · [Quick revision](#quick-revision)

Start with the class priors, add the log evidence from each feature, then normalize across classes. Counts, presence flags and continuous measurements use different likelihoods.

**Does repeating a word twice count as more evidence than seeing it once?**

![The posterior for class A increases from 0.8 to almost 1 for multinomial counts. Bernoulli probabilities stay at 16/17 after the first appearance.](../diagrams/13_naive_bayes.svg)

*The two models happen to agree at two repeats. Bernoulli records the first word as present and the other as absent, regardless of further copies.*

## Turn a description of each class into a prediction

Consider sorting emails into work and personal folders. You can count how often each word appears in messages whose folder is known. Bayes' rule reverses the question. Given the words of a new message, which folder is more plausible?

$$
P(c\mid x)=\frac{P(c)P(x\mid c)}{\sum_k P(k)P(x\mid k)}.\tag{1}
$$

The prior $\pi_c=P(c)$ captures how often the folder occurs. The likelihood tells us how typical the message is within that folder. Normalize their products to get probabilities. With prior odds of 1 to 3 and a likelihood ratio of 6, posterior odds become 2 to 1, or probability $2/3$.

### Three different observation models

**Gaussian.** A continuous feature such as attachment size gets a separate mean and variance in each class. A value two standard deviations from the class mean contributes a factor $e^{-2}$ relative to that class's peak density. Small variance makes deviations more expensive.

**Multinomial.** Each word occurrence contributes evidence. If a class contains 12 copies of a word among 100 tokens and the vocabulary has 10 words, adding one to each token count gives $(12+1)/(100+10)=13/110$. A repeated word contributes a power of that probability.

**Bernoulli.** Record whether each word appeared at least once. If 12 of 100 documents contain a word, adding one count to both possible outcomes gives $(12+1)/(100+2)=13/102$. Absence contributes $1-13/102$. Repeating the word adds no further evidence.

The simplifying assumption concerns independence within a class. Words such as “credit” and “card” often occur together even after conditioning on the folder. Counting both independently may produce exaggerated confidence.

## Matrix form

Let $X$ be $n\times d$, $\Theta$ be $K\times d$ with one class per row and $\pi$ contain $K$ priors. Define $B=\mathbf1[X>0]$ and $U=\mathbf1_n(\log\pi)^\top$. In the Gaussian formula $M_c$ and $V_c$ are $n\times d$ arrays repeating the class mean and variance rows. Squares and divisions are entrywise. For counts, each row of $\Theta$ contains token probabilities. For binary data, its entries are probabilities of presence. Logs are entrywise. Each score matrix is $n\times K$.

$$
S_{\rm count}=U+X(\log\Theta)^\top\tag{2}
$$

$$
S_{\rm binary}=U+B(\log\Theta)^\top+(1-B)(\log(1-\Theta))^\top\tag{3}
$$

$$
S^{\rm Gauss}_{:c}=U_{:c}-\tfrac12\left[\log(2\pi V_c)+\frac{(X-M_c)^2}{V_c}\right]\mathbf1_d\tag{4}
$$

For counts, the $(i,c)$ entry of the product is $\sum_j X_{ij}\log\Theta_{cj}$. A zero count contributes zero. A zero Bernoulli flag contributes evidence of absence through $\log(1-\Theta_{cj})$.

### Write the likelihood for each kind of feature

Bayes gives posterior proportional to prior times likelihood. Conditional independence factors the likelihood for Gaussian or Bernoulli features. Gaussian terms are $-\tfrac12[\log(2\pi v_{cj})+(x_j-\mu_{cj})^2/v_{cj}]$. Bernoulli terms are $b_j\log p_{cj}+(1-b_j)\log(1-p_{cj})$ for presence flags. Multinomial counts instead assume independent token draws conditional on class and length. For fixed length $N=\sum_j x_j$, there are $N!/\prod_j x_j!$ token orders with these counts. Their combined likelihood is $\frac{N!}{\prod_j x_j!}\prod_j p_{cj}^{x_j}$ with the factorial factor common across classes, leaving $\sum_j x_j\log p_{cj}$. This score treats length as fixed or uninformative about class. A joint model with class-dependent lengths also adds $\log P(N\mid c)$. Smoothing adds pseudo-counts before normalization.

$$
s_c=\log\pi_c+\sum_j\log p(x_j|c),\qquad P(c|x)=e^{s_c}/\sum_k e^{s_k}\tag{5}
$$

## Worked matrix example

$$
X=\begin{bmatrix}2&0\\1&0\end{bmatrix},\qquad\Theta=\begin{bmatrix}0.8&0.2\\0.2&0.8\end{bmatrix}\tag{6}
$$

$$
\exp(S_{\rm count}-U)=\begin{bmatrix}0.64&0.04\\0.8&0.2\end{bmatrix},\quad P=\begin{bmatrix}16/17&1/17\\4/5&1/5\end{bmatrix}\tag{7}
$$

With equal priors the first count row gives odds of 16 to 1. Both messages have the same binary flags. Apply row-wise softmax to any score matrix.

### Compare likelihoods for the same observation

With equal priors, token probabilities $(.8,.2)$ versus $(.2,.8)$ and counts $(2,0)$ the likelihood ratio is $16$, so class A gets $16/17$. Using the same numbers as Bernoulli presence probabilities gives $.8(1-.2)/[.2(1-.8)]=16$ by coincidence. For a Gaussian observation 0 with means 0 and 2 and unit variances, the log ratio is 2.

## Estimate the likelihood tables from labeled data

Let $Y$ be the $n\times K$ one-hot label matrix, and let $N=Y^\top\mathbf1_n$ count documents per class. For training counts $X$, the matrix $T=Y^\top X$ has shape $K\times d$. Its entry $T_{cj}$ counts occurrences of token $j$ in class $c$.

For positive counts within a class, maximize $\sum_j T_{cj}\log\theta_{cj}$ subject to $\sum_j\theta_{cj}=1$. Differentiating after adding $\nu(1-\sum_j\theta_{cj})$ gives $T_{cj}/\theta_{cj}=\nu$. Summing $T_{cj}=\nu\theta_{cj}$ over the vocabulary gives $\nu=\sum_j T_{cj}$. Concavity of the log makes this a maximum. With some zero counts and positive total, assigning mass to unseen tokens only reduces the mass available to observed ones, so maximize on the observed support. With no observations the likelihood is constant. For additive smoothing, replace each count by $T_{cj}+a$, with $a>0$. The resulting estimators are

$$
\Theta^{\rm count}_{cj}=\frac{T_{cj}+a}{(T\mathbf1_d)_c+da},
\qquad
\Theta^{\rm presence}_{cj}=\frac{(Y^\top B)_{cj}+a}{N_c+2a}.\tag{8}
$$

The Bernoulli denominator counts documents plus two possible pseudo-outcomes per feature. For Gaussian features, the sample mean matrix is $\operatorname{diag}(N)^{-1}Y^\top X$. Compute variances from squared deviations around those means, with a small positive floor if necessary.

In the figure, classes A and B each contain one training document. The first word occurs three times in A but occurs in just one A document. The two models therefore see counts 3 and 1 respectively. This training example is separate from the two query rows above.

### Trace one matrix entry

![Pool training token counts by class. Yᵀ (2 by 2) times Training counts (2 by 2) gives Counts by class (2 by 2). Row 1, column 1 gives 3.](../diagrams/matrix/13_naive_bayes.svg)

With add-one smoothing the first row becomes (4/5, 1/5). This recovers the first class probabilities used above.

## Further analysis

**What happens when a word indicator is copied twice?**

Two classes have equal prior probability. A word occurs in 80 percent of class A and 20 percent of class B. Compute the posterior for A when the indicator appears once and when the same observed indicator is duplicated.

Observing the word once gives likelihood ratio four. Observing an exact copy supplies no new information because its conditional probability given the first indicator is one. A model treating $m$ copies as independent instead uses

$$
\frac{P_{\rm NB}(A\mid x)}{P_{\rm NB}(B\mid x)}=4^m,\qquad P_{\rm NB}(A\mid x)=\frac{4^m}{1+4^m}.\tag{9}
$$

The probability rises from .8 to $16/17$ even though the decision stays the same. Accuracy alone would miss this change in calibration.

**Implementation problem.** Normalize the two class scores in log space for one, two and four copies. Compare the answers with the true conditional probability.

[Companion problem set](../notebooks/13_naive_bayes.ipynb) · [Study note](../notes/13_naive_bayes.md#problems)

**Connection to [Bayesian Networks](14_bayesian_networks.md).** Which edge between two indicator variables would let a graph represent an exact copy?

## Quick revision

**What to remember.** The likelihood determines what counts as evidence, including whether absence and repetition matter.

**Recall.** What changes in the meaning of a column of $\Theta$?

<details>
<summary>Check your answer</summary>

Multinomial entries are token probabilities that sum to one across a vocabulary. Bernoulli entries are presence probabilities for individual features, so their sum need not be one.

</details>

[Matrix notation](../REVISION.md#matrix-notation) · [All revision topics](../REVISION.md) · [Practice in Colab](../notebooks/13_naive_bayes.ipynb)

## Notebook experiment

Compare the two text models as a word repeats. Which curve levels off immediately?

<details>
<summary>How to interpret the experiment</summary>

The multinomial likelihood ratio is $4^r$ for $r$ repeats. Bernoulli sees the same two presence flags every time. The curves coincide at two repeats only because the chosen probabilities make the ratios equal there.

</details>

### From the example to a fitted model

We simulate short messages using a four-word vocabulary. Word frequencies vary by class and message lengths vary independently of class.

$$
\hat h_k(x)=(\hat f_k\circ\hat\phi_k)(x)\tag{10}
$$

Keep the selected columns in their original units. Estimate class priors and conditional feature statistics using only the training fold. Apply the frozen pipeline to its validation rows and compare **accuracy** across the same folds. Compare the three likelihoods on variable-length messages. Presence throws away repetition and Gaussian densities treat counts as continuous.

<details>
<summary>Formal prediction problem and risk</summary>

For independent pairs $(X,Y)\sim P$ on $\mathbb N_0^4\times\{0,1\}$, consider products of class-specific feature likelihoods. Use negative log probability of the observed class, $-\log p_y(x)$. For a candidate rule $h\in\mathcal H$, $R$ averages over new draws from $P$ and $\hat R_n$ averages over the $n$ observations.

$$
R(h)=\mathbb E_P[\ell(Y,h(X))],\qquad
\hat R_n(h)=\frac1n\sum_{i=1}^n\ell(y_i,h(x_i)).\tag{11}
$$

</details>

## Cost and failure modes

Estimating sufficient statistics takes $O(nd)$ time and $O(Kd)$ storage for $K$ classes. Sum logs, smooth unseen words and floor tiny variances. Correlated tokens can yield overconfident predictions. Check log loss against logistic regression.

## Check your understanding

1. Replace counts by $(1,0)$. Which of the two text models changes its posterior?
2. Double all message lengths. Compare the models with log loss. Use only training and validation rows for this experiment.

<details>
<summary>Check your answer to exercise 1</summary>

The multinomial likelihood ratio falls to $0.8/0.2=4$, giving posterior $4/5$. Bernoulli sees the same presence flags and keeps $16/17$.

</details>

[Compare with Bayesian Networks](14_bayesian_networks.md) · [Pipeline concepts](../../12_ml_pipeline_concepts/README.md) · [Module index](../README.md)
