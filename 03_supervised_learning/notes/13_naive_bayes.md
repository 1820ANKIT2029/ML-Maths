# 03.3a · Naive Bayes (Gaussian, Multinomial, Bernoulli)

[Module index](../README.md) · [Matrix notation](../REVISION.md#matrix-notation) · [Full lecture](../lectures/13_naive_bayes.md) · [Worked matrix example](../lectures/13_naive_bayes.md#worked-matrix-example) · [Colab notebook](../notebooks/13_naive_bayes.ipynb)

### 1. The Big Picture (What & Why)

**Does repeating a word twice count as more evidence than seeing it once?**

- **What is it?** Naive Bayes combines how common each class is with the clues supplied by individual features. Different versions handle measurements, counts and yes-or-no flags.
- **Why do we use it?** Learning a full joint distribution needs many examples. Factoring evidence by feature lets a small sample support a wide vocabulary.
- **Real-World Analogy:** Each word casts a vote whose strength depends on how typical it is of each folder.
- **Best Used For:** Sparse document counts, binary word flags or continuous sensor readings for classification.

### 2. How It Works (Intuition & Algorithm)

1. Choose a likelihood for the feature type.
2. Estimate class frequencies and feature distributions within each label.
3. Add log evidence to each log prior and select the highest score.

### 3. Visual / Diagram

```text
class prior ------+
word counts ------+-> sum log evidence per class -> argmax
word likelihoods -+
```

![The posterior for class A increases from 0.8 to almost 1 for multinomial counts. Bernoulli probabilities stay at 16/17 after the first appearance.](../diagrams/13_naive_bayes.svg)

*The two models happen to agree at two repeats. Bernoulli records the first word as present and the other as absent, regardless of further copies.*

### 4. The Math (Normal Form & Core Equations)

**Symbols and dimensions**

A shape of $1$ means a scalar. Vectors are columns. $A^\top$ means the transpose of $A$, with rows and columns exchanged. Here $K$ counts classes. A feature index $j$ may refer to a word, a binary flag or a continuous measurement.

| Symbol | Shape | Meaning in this model |
|---|---|---|
| $X,\ B$ | $n\times d$ | Counts or measurements on $n$ rows with $d$ features, and presence indicators $B_{ij}=\mathbf1[X_{ij}>0]$. |
| $\pi,\ \Theta$ | $K\times1,\ K\times d$ | Class probabilities and feature probabilities. Each row of $\Theta$ describes token frequencies or flag probabilities within class $c$. |
| $M_c,\ V_c$ | $n\times d$ | Class $c$ means and variances repeated over the rows for the Gaussian model. |
| $U,\ S,\ P$ | $n\times K$ | Repeated log priors $U_{ic}=\log\pi_c$, unnormalized log scores and normalized class probabilities. |
| $N_{cj},\ \alpha$ | $1$ | Count of token $j$ in class $c$ and positive smoothing amount. $\mathbf1_d$ sums the $d$ feature contributions. |

**Model / Hypothesis Equation (Normal Form):** $\hat c=\arg\max_c[\log\pi_c+\log p(x\mid c)]$. Use independent Gaussian densities, Bernoulli flags or multinomial token counts.

**Loss / Objective Function:** Maximize the sum of log joint probabilities of observed rows and classes. Count data contribute $\sum_j x_j\log\Theta_{cj}$ up to a class-independent constant.

**How the equations follow**

Bayes' rule gives $P(c\mid x)\propto\pi_c p(x\mid c)$. The omitted denominator is common to all classes. Taking logarithms turns the product into a sum. Treat length as fixed or independent of class. For a message with counts $x_j$, each occurrence contributes another $\log\Theta_{cj}$.

$$
S_{ic}=\log\pi_c+\sum_j X_{ij}\log\Theta_{cj},\qquad P_{ic}=\frac{e^{S_{ic}}}{\sum_{a=1}^K e^{S_{ia}}}.\tag{1}
$$

Bernoulli features also contribute $\log(1-\Theta_{cj})$ when absent. Gaussian measurements instead pay a squared distance scaled by variance and a log-variance cost. In the formulas below, logs, squares and division act entry by entry. In $2\pi$ the symbol denotes the circle constant.

**Matrix form**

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

**Optimization / Update Rule:** With $N_{cj}$ tokens of type $j$ in class $c$, use $(N_{cj}+\alpha)/(\sum_jN_{cj}+d\alpha)$ for smoothing strength $\alpha$. For flags add $\alpha$ to the presence count and divide by class size plus $2\alpha$. For Gaussian features estimate per-class means and variances.

**Worked example**

$$
X=\begin{bmatrix}2&0\\1&0\end{bmatrix},\qquad\Theta=\begin{bmatrix}0.8&0.2\\0.2&0.8\end{bmatrix}\tag{5}
$$

$$
\exp(S_{\rm count}-U)=\begin{bmatrix}0.64&0.04\\0.8&0.2\end{bmatrix},\quad P=\begin{bmatrix}16/17&1/17\\4/5&1/5\end{bmatrix}\tag{6}
$$

With equal priors the first count row gives odds of 16 to 1. Both messages have the same binary flags. Apply row-wise softmax to any score matrix.

**Trace one matrix entry**

![Pool training token counts by class. Yᵀ (2 by 2) times Training counts (2 by 2) gives Counts by class (2 by 2). Row 1, column 1 gives 3.](../diagrams/matrix/13_naive_bayes.svg)

The one-hot matrix $Y$ records training classes, so $Y^\top X$ sums counts within each class. Adding one to both counts in $(3,0)$ gives $(4,1)$. Normalizing recovers token probabilities $(4/5,1/5)$.

**Key Assumptions:** Features are independent given class for Gaussian and Bernoulli models. Multinomial draws are independent tokens given class and length.

#### Further analysis

**What happens when a word indicator is copied twice?**

Two classes have equal prior probability. A word occurs in 80 percent of class A and 20 percent of class B. Compute the posterior for A when the indicator appears once and when the same observed indicator is duplicated.

<details>
<summary>Worked argument</summary>

Observing the word once gives likelihood ratio four. Observing an exact copy supplies no new information because its conditional probability given the first indicator is one. A model treating $m$ copies as independent instead uses

$$
\frac{P_{\rm NB}(A\mid x)}{P_{\rm NB}(B\mid x)}=4^m,\qquad P_{\rm NB}(A\mid x)=\frac{4^m}{1+4^m}.\tag{7}
$$

The probability rises from .8 to $16/17$ even though the decision stays the same. Accuracy alone would miss this change in calibration.

</details>

[Full lecture and related problem](../lectures/13_naive_bayes.md#further-analysis)

### 5. Key Hyperparameters & Trade-offs

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| alpha | Count smoothing | Unseen events dominate | Flattens evidence |
| var_smoothing | Gaussian variance floor | Tiny variances dominate | Blurs distinct distributions |

**Strengths (Pros):**

- Fast with sparse counts
- Works with modest data

**Weaknesses (Cons):**

- Correlated clues get counted twice
- Probabilities can be extreme

**Time & Space Complexity:** Fit in $O(nd)$ time with $O(Kd)$ parameters. Score one dense row in $O(Kd)$ time using $O(K)$ extra space.

### 6. Practical Checks & Companion Notebook

**Preprocessing Required:** The count model needs nonnegative entries. In this example pixel intensity acts as a count of ink units. Fit text vocabulary inside the pipeline for documents. Use binary flags for Bernoulli or continuous measurements for Gaussian NB.

**Sanity Check:** Compare per-class recall and log loss. Good classification with poor log loss suggests overconfident probabilities.

**Before the experiment.** Compare the two text models as a word repeats. Which curve levels off immediately?

**Practice:** [Open the Colab notebook](../notebooks/13_naive_bayes.ipynb). Compute the highlighted entry by hand, verify it in **Matrix check**, then try the **Quick fit** or the full validation experiment.

### 7. Interview / Exam One-Liners & Connections

- **Common Mistake / Gotcha:** Centering count features creates negative values that invalidate a multinomial count model.
- **Related Topics:** [Bayesian Networks](14_bayesian_networks.md) · [Linear Discriminant Analysis (LDA)](16_lda.md) · [Logistic Regression](05_logistic_regression.md)

#### Problems

1. What changes in the meaning of a column of $\Theta$?
2. Two classes have equal prior probability. A word occurs in 80 percent of class A and 20 percent of class B. Compute the posterior for A when the indicator appears once and when the same observed indicator is duplicated.
3. Normalize the two class scores in log space for one, two and four copies. Compare the answers with the true conditional probability.

<details>
<summary>Check your reasoning</summary>

Multinomial entries are token probabilities that sum to one across a vocabulary. Bernoulli entries are presence probabilities for individual features, so their sum need not be one.

</details>

[Work through problems 2 and 3 in Colab](../notebooks/13_naive_bayes.ipynb)
