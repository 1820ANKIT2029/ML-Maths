# 03.3b · Bayesian Networks

[Module index](../README.md) · [Matrix notation](../REVISION.md#matrix-notation) · [Full lecture](../lectures/14_bayesian_networks.md) · [Worked matrix example](../lectures/14_bayesian_networks.md#worked-matrix-example) · [Colab notebook](../notebooks/14_bayesian_networks.ipynb)

### 1. The Big Picture (What & Why)

**If two warning lights share a circuit, how can we account for their dependence?**

- **What is it?** A Bayesian network draws arrows between related variables and uses a probability rule at each node. Observing one variable can change what we believe about another.
- **Why do we use it?** Naive Bayes can double-count connected alarms. A graph can condition the second alarm on both the fault and the first alarm.
- **Real-World Analogy:** Trace a warning through a wiring diagram with an unreliable sensor at each junction.
- **Best Used For:** Small discrete systems with known dependencies, such as fault diagnosis from partially observed indicators.

### 2. How It Works (Intuition & Algorithm)

1. Arrange variables in a directed acyclic graph.
2. Count outcomes separately for each parent configuration and normalize.
3. Multiply matching factors, sum out hidden states and normalize across fault hypotheses.

### 3. Visual / Diagram

```text
fault Y -----> alarm A
   |              |
   +----------> alarm B
observed B -> sum over hidden A -> infer Y
```

![The naive model has fault Y pointing to lights A and B. The network with shared wiring adds a directed edge from A to B.](../diagrams/14_bayesian_networks.svg)

*Adding the arrow from A to B changes the second light’s table from $P(B\mid Y)$ to $P(B\mid A,Y)$. It adds two free probabilities.*

### 4. The Math (Normal Form & Core Equations)

**Symbols and dimensions**

A shape of $1$ means a scalar. Vectors are columns. $A^\top$ means the transpose of $A$, with rows and columns exchanged. The training set has $n$ fully observed cases. Each table orders its binary states as 0 first, then 1.

| Symbol | Shape | Meaning in this model |
|---|---|---|
| $Y,\ A,\ B$ | $\text{binary}$ | Hidden fault and two warning lights. Lowercase $y,a,b$ denote particular observed or hypothesized states. |
| $\pi$ | $2\times1$ | Prior probabilities $\pi_y=P(Y=y)$, before reading either light. |
| $T,\ U$ | $2\times2$ | $T_{ya}=P(A=a\mid Y=y)$ and $U_{ya}=P(B=1\mid A=a,Y=y)$. Row index is the fault state. |
| $J,\ s$ | $2\times2,\ 2\times1$ | Joint masses including $B=1$ and their sums over the unknown first light. |
| $\mathbf1_2,\ \operatorname{diag}(\pi)$ | $2\times1,\ 2\times2$ | Ones vector for summing and diagonal prior matrix for scaling rows. $\odot$ multiplies matching entries. |

**Model / Hypothesis Equation (Normal Form):** $P(Y,A,B)=P(Y)P(A\mid Y)P(B\mid A,Y)$ for binary fault $Y$ and alarms $A,B$.

**Loss / Objective Function:** For complete data maximize $\sum_{i,v}\log P(x_{iv}\mid x_{i,\mathrm{parents}(v)})$, summing over rows $i$ and nodes $v$. The notebook’s quick fit adds one count per joint state to avoid empty cells. The matrix calculation uses $y$ for a particular value of the unknown fault $Y$.

**How the equations follow**

For one candidate explanation multiply the probabilities along its branches. With $B=1$ observed, this gives $J_{ya}=\pi_y T_{ya}U_{ya}$. Mutually exclusive explanations add.

$$
P(Y=y\mid B=1)=\frac{J_{y0}+J_{y1}}{\sum_{u=0}^1(J_{u0}+J_{u1})}.\tag{1}
$$

If light A was checked and found off, retain only column 0 in both numerator and denominator. If it was unread, sum both columns. The final division makes the two fault probabilities add to one. In the training objective $x_{iv}$ is the value of node $v$ in observation $i$. The parents of $v$ are the nodes with arrows into it.

**Matrix form**

$$
J=\operatorname{diag}(\pi)(T\odot U),\quad s=J\mathbf1_2,\quad P(Y\mid B=1)=s/(\mathbf1_2^\top s)\tag{2}
$$

**Optimization / Update Rule:** Normalize counts within each parent configuration. With both alarms observed, compare $\pi_y T_{ya}P(B=b\mid A=a,Y=y)$ across $y$.

**Worked example**

$$
T=\begin{bmatrix}0.8&0.2\\0.2&0.8\end{bmatrix},\quad U=\begin{bmatrix}0.1&0.6\\0.4&0.9\end{bmatrix},\quad\pi=\begin{bmatrix}0.5\\0.5\end{bmatrix}\tag{3}
$$

$$
J=\begin{bmatrix}0.04&0.06\\0.04&0.36\end{bmatrix},\quad s=\begin{bmatrix}0.10\\0.40\end{bmatrix},\quad P(Y\mid B=1)=\begin{bmatrix}0.2\\0.8\end{bmatrix}\tag{4}
$$

Each entry of $J$ is a joint probability including $B=1$. Adding the two columns accounts for both possible states of the unread light. The total probability of the evidence is 0.5.

**Trace one matrix entry**

![Marginalize the unread light. Joint mass J (2 by 2) times Allowed states (2 by 1) gives Mass by fault (2 by 1). Row 2, column 1 gives 0.4.](../diagrams/matrix/14_bayesian_networks.svg)

The highlighted mass is the probability of a fault and B being on together. Normalize by the total probability of B being on.

**Key Assumptions:** The graph encodes valid conditional independences. Counting needs observed training states and representative parent combinations.

#### Further analysis

**Can observing an effect create dependence between independent causes?**

Two independent switches are each on with probability one half. A light is on if either switch is on. Compute the conditional dependence of the switches after observing the light.

<details>
<summary>Worked argument</summary>

Let $A,B$ be the switch indicators and $L=A\lor B$ the light. Conditioning on $L=1$ removes only the state $(0,0)$. The other three states have equal mass.

$$
P(B=1\mid L=1)=2/3,\qquad P(B=1\mid L=1,A=1)=1/2.\tag{5}
$$

Once $A$ explains the light, the evidence for $B$ weakens. The graph $A\to L\leftarrow B$ has a collider at $L$. Conditioning on it opens a path that was blocked before the observation.

</details>

[Full lecture and related problem](../lectures/14_bayesian_networks.md#further-analysis)

### 5. Key Hyperparameters & Trade-offs

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Parent limit | Dependence complexity | Omits useful links | Large sparse tables |
| Pseudocount | Smoothing | Brittle zeros | Data overwhelmed by prior |

**Strengths (Pros):**

- Explains local dependencies
- Can marginalize missing evidence

**Weaknesses (Cons):**

- Graph design takes knowledge
- Exact inference can be expensive

**Time & Space Complexity:** For $d$ binary nodes with at most $q$ parents, fit in $O(nd(q+1))$ time and $O(d2^q)$ space. Elimination with induced width $w$ costs up to $O(d2^{w+1})$ time and space. This three-node query is constant size.

### 6. Practical Checks & Companion Notebook

**Preprocessing Required:** Encode both alarms and the fault as 0 or 1. The notebook’s quick fit observes both alarms. For an unobserved first alarm, sum over its states as in the matrix formula.

**Sanity Check:** Check each conditional table sums to one over the child. Compare marginalizing A with explicitly adding both joint masses.

**Before the experiment.** Compare an unread first light with an observed off light. Do they give the same probability of a fault?

**Practice:** [Open the Colab notebook](../notebooks/14_bayesian_networks.ipynb). Compute the highlighted entry by hand, verify it in **Matrix check**, then try the **Quick fit** or the full validation experiment.

### 7. Interview / Exam One-Liners & Connections

- **Common Mistake / Gotcha:** An unobserved light and a light known to be off give different evidence.
- **Related Topics:** [Naive Bayes (Gaussian, Multinomial, Bernoulli)](13_naive_bayes.md) · [Linear Discriminant Analysis (LDA)](16_lda.md) · [Mixture Discriminant Analysis](18_mixture_discriminant_analysis.md)

#### Problems

1. What if you know that light A is off?
2. Two independent switches are each on with probability one half. A light is on if either switch is on. Compute the conditional dependence of the switches after observing the light.
3. Enumerate the joint table. Condition on the light, then compare the second switch probability before and after learning that the first is on.

<details>
<summary>Check your reasoning</summary>

Keep only the first column of $J$. Its two entries are equal, so the posterior probability of a fault is 0.5. Missing and observed-off evidence lead to different answers.

</details>

[Work through problems 2 and 3 in Colab](../notebooks/14_bayesian_networks.ipynb)
