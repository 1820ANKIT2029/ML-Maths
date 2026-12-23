# 03.3b · Bayesian Networks

**Module 03** · Supervised Learning · Syllabus 3b · [Open the notebook](../notebooks/14_bayesian_networks.ipynb)  
**Prerequisite** · [Naive Bayes (Gaussian, Multinomial, Bernoulli)](13_naive_bayes.md)

[Matrix form](#matrix-form) · [Worked example](#worked-matrix-example) · [Derivation](#why-summing-out-a-hidden-variable-changes-the-answer) · [Further analysis](#further-analysis) · [Quick revision](#quick-revision)

Represent dependencies with directed arrows. To infer a hidden fault from a warning light, multiply the local probability tables, sum over unobserved states and normalize.

**If two warning lights share a circuit, how can we account for their dependence?**

![The naive model has fault Y pointing to lights A and B. The network with shared wiring adds a directed edge from A to B.](../diagrams/14_bayesian_networks.svg)

*Adding the arrow from A to B changes the second light’s table from $P(B\mid Y)$ to $P(B\mid A,Y)$. It adds two free probabilities.*

## Draw the dependencies before multiplying probabilities

A monitoring system records a hidden fault $Y$ and two warning lights $A$ and $B$. The first light shares wiring with the second. Knowing the fault may leave some dependence between the lights. A Bayesian network expresses this possibility with arrows.

$$
Y\rightarrow A,\qquad Y\rightarrow B,\qquad A\rightarrow B.\tag{1}
$$

Each node stores a table giving its probability for each configuration of its immediate parents. Because each variable is binary, only the probability of one is needed. The other is its complement.

| Quantity | Values to estimate | Meaning |
|---|---:|---|
| $P(Y=1)$ | 1 | Frequency of faults |
| $P(A=1\mid Y)$ | 2 | First light under each fault state |
| $P(B=1\mid A,Y)$ | 4 | Second light for each pair of parent states |

This three-node graph uses seven free numbers, the same as a fully general table on eight joint states. Dropping the arrow from A to B reduces the last table to two entries and imposes conditional independence. Sparse graphs save parameters only when their independence assumptions are credible.

### Missing evidence versus negative evidence

If A was never read, both A values are possible. Sum over them. If A was checked and found off, keep just the term for $A=0$.

$$
P(y,B=1)=\sum_{a=0}^1 P(y)P(a\mid y)P(B=1\mid a,y).\tag{2}
$$

Divide by the sum over $y$ to turn these joint masses into a posterior. This is inference with fixed tables. The later notebook estimator learns those tables from labeled rows by counting matching parent states.

## Matrix form

Let $T_{ya}=P(A=a\mid Y=y)$ and $U_{ya}=P(B=1\mid A=a,Y=y)$. Each $2\times2$ table indexes fault states by row and first-light states by column. The prior $\pi$ has two entries. The symbol $\odot$ means entrywise multiplication.

$$
J=\operatorname{diag}(\pi)(T\odot U),\quad s=J\mathbf1_2,\quad P(Y\mid B=1)=s/(\mathbf1_2^\top s)\tag{3}
$$

The diagonal prior rescales entire rows. The entrywise product pairs factors for the same states. The multiplication by $\mathbf1_2$ sums over the two possible values of A, which has not been observed.

### Factor the joint distribution

Order a directed acyclic graph so parents precede children. The chain rule multiplies each conditional given all earlier nodes.

A node independent of earlier nonparents given its parents needs only its parent table.

For the edges $Y\to A$, $Y\to B$, $A\to B$, all three factors remain. Removing $A\to B$ imposes the naive Bayes assumption. Estimate each binary table entry by $(n_1+\alpha)/(n_0+n_1+2\alpha)$ from training counts.

With $A$ hidden sum the joint over both values before normalizing across $Y$.

$$
P(y,a,b)=P(y)P(a|y)P(b|a,y)\tag{4}
$$

## Worked matrix example

$$
T=\begin{bmatrix}0.8&0.2\\0.2&0.8\end{bmatrix},\quad U=\begin{bmatrix}0.1&0.6\\0.4&0.9\end{bmatrix},\quad\pi=\begin{bmatrix}0.5\\0.5\end{bmatrix}\tag{5}
$$

$$
J=\begin{bmatrix}0.04&0.06\\0.04&0.36\end{bmatrix},\quad s=\begin{bmatrix}0.10\\0.40\end{bmatrix},\quad P(Y\mid B=1)=\begin{bmatrix}0.2\\0.8\end{bmatrix}\tag{6}
$$

Each entry of $J$ is a joint probability including $B=1$. Adding the two columns accounts for both possible states of the unread light. The total probability of the evidence is 0.5.

<details>
<summary>Check the arithmetic with scalar equations</summary>

Let $P(Y=1)=.5$, $P(A=1|Y=0)=.2$, $P(A=1|Y=1)=.8$. For $Y=0$, the chance of $B=1$ at $A=0,1$ is $(.1,.6)$, and for $Y=1$ it is $(.4,.9)$. Marginalizing gives $.8(.1)+.2(.6)=.2$ and $.2(.4)+.8(.9)=.8$. With equal priors $P(Y=1|B=1)=.8$.

</details>

## Why summing out a hidden variable changes the answer

Think of evidence about light $A$ as a column $e\in\mathbb R^2$. Its entries indicate which of the two states remain possible. When B is on, the joint matrix $J$ already contains the probability of each pair $(Y,A)$ together with that evidence. Multiplication by $e$ selects or combines its columns.

$$
\begin{aligned}
e_{\rm off}&=(1,0)^\top,\quad e_{\rm on}=(0,1)^\top,\quad e_{\rm unseen}=(1,1)^\top,\\
s(e)&=Je,\qquad p(e)=\frac{s(e)}{\mathbf1^\top s(e)}.
\end{aligned}\tag{7}
$$

Using the joint matrix in the example, the fault probabilities are $0.04/(0.04+0.04)=1/2$ for A off and $0.36/(0.06+0.36)=6/7$ for A on. With A unobserved, sum the joint masses **before** dividing. The result is $0.40/0.50=0.8$.

A simple average of the two conditional probabilities would give the A states equal importance. Their actual weights given B on are $0.08/0.50$ and $0.42/0.50$. Applying the law of total probability recovers $0.16(1/2)+0.84(6/7)=0.8$. This calculation is a small instance of variable elimination.

### Trace one matrix entry

![Marginalize the unread light. Joint mass J (2 by 2) times Allowed states (2 by 1) gives Mass by fault (2 by 1). Row 2, column 1 gives 0.4.](../diagrams/matrix/14_bayesian_networks.svg)

The highlighted mass is the probability of a fault and B being on together. Normalize by the total probability of B being on.

## Further analysis

**Can observing an effect create dependence between independent causes?**

Two independent switches are each on with probability one half. A light is on if either switch is on. Compute the conditional dependence of the switches after observing the light.

Let $A,B$ be the switch indicators and $L=A\lor B$ the light. Conditioning on $L=1$ removes only the state $(0,0)$. The other three states have equal mass.

$$
P(B=1\mid L=1)=2/3,\qquad P(B=1\mid L=1,A=1)=1/2.\tag{8}
$$

Once $A$ explains the light, the evidence for $B$ weakens. The graph $A\to L\leftarrow B$ has a collider at $L$. Conditioning on it opens a path that was blocked before the observation.

**Implementation problem.** Enumerate the joint table. Condition on the light, then compare the second switch probability before and after learning that the first is on.

[Companion problem set](../notebooks/14_bayesian_networks.ipynb) · [Study note](../notes/14_bayesian_networks.md#problems)

**Connection to [Naive Bayes (Gaussian, Multinomial, Bernoulli)](13_naive_bayes.md).** Which conditional independence would a naive Bayes factorization impose on the two causes given the light?

## Quick revision

**What to remember.** A graph specifies the conditional tables needed for the joint distribution. Marginalization sums over missing states.

**Recall.** What if you know that light A is off?

<details>
<summary>Check your answer</summary>

Keep only the first column of $J$. Its two entries are equal, so the posterior probability of a fault is 0.5. Missing and observed-off evidence lead to different answers.

</details>

[Matrix notation](../REVISION.md#matrix-notation) · [All revision topics](../REVISION.md) · [Practice in Colab](../notebooks/14_bayesian_networks.ipynb)

## Notebook experiment

Compare an unread first light with an observed off light. Do they give the same probability of a fault?

<details>
<summary>How to interpret the experiment</summary>

With B on, observing A off yields equal masses 0.04 for the two states. Leaving A unread yields 0.8 probability of a fault. Substituting zero for a missing binary value would have changed the inference.

</details>

### From the example to a fitted model

Two warning lights depend on a hidden binary state that we observe as the training label. The second light also depends on the first.

$$
\hat h_k(x)=(\hat f_k\circ\hat\phi_k)(x)\tag{9}
$$

Keep the selected columns in their original units. Estimate conditional probability tables using only the training fold. Apply the frozen pipeline to its validation rows and compare **accuracy** across the same folds. The lab learns a two-light network from complete observations. Inspect the smoothed table for rare combinations.

<details>
<summary>Formal prediction problem and risk</summary>

For independent pairs $(X,Y)\sim P$ on $\{0,1\}^2\times\{0,1\}$, consider discrete directed graphical models. Use negative log probability of the observed class, $-\log p_y(x)$. For a candidate rule $h\in\mathcal H$, $R$ averages over new draws from $P$ and $\hat R_n$ averages over the $n$ observations.

$$
R(h)=\mathbb E_P[\ell(Y,h(X))],\qquad
\hat R_n(h)=\frac1n\sum_{i=1}^n\ell(y_i,h(x_i)).\tag{10}
$$

</details>

## Cost and failure modes

For $d$ binary nodes with at most $q$ parents each, tables cost $O(d2^q)$ space and counting takes $O(nd(q+1))$. Exact inference can grow exponentially with induced width. Smooth sparse cells. A good observational fit alone cannot establish causation.

## Check your understanding

1. Compute the posterior if both lights are on. Compare it with the result after marginalizing A.
2. Remove the A to B dependence in the generator. Compare with Bernoulli naive Bayes. Use only training and validation rows for this experiment.

<details>
<summary>Check your answer to exercise 1</summary>

The two joint masses for $Y=0,1$ are $.5(.2)(.6)=.06$ and $.5(.8)(.9)=.36$. The posterior is $.36/.42=6/7$, above the 0.8 obtained when only B is observed.

</details>

[Compare with Naive Bayes (Gaussian, Multinomial, Bernoulli)](13_naive_bayes.md) · [Pipeline concepts](../../12_ml_pipeline_concepts/README.md) · [Module index](../README.md)
