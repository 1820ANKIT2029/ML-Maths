# 11.4c · Conditional Random Fields

[Module](../README.md) · [Notation](../REVISION.md#notation) · [Note](../notes/25_crf.md) · [Lecture](../lectures/25_crf.md) · [Notebook](../notebooks/25_crf.ipynb)

### 1. The Big Picture (What & Why)

**Why predict an entire sequence of labels together?**

A conditional random field (CRF) assigns a probability to a complete label sequence given observed features. In sequence tagging, a locally plausible label may make the next label implausible. Global normalization allows the model to trade local evidence against transition consistency.

### 2. How It Works (Intuition & Algorithm)

~~~text
Score adjacent labels using observed features
      |
      v
Compute a partition function by passing forward messages
      |
      v
Fit conditional likelihood and decode the best path
~~~

### 3. Visual / Diagram

![Conditional Random Fields · All input features are observed. A token score can depend on the entire input X. Neighboring output labels still interact in the chain.](../diagrams/25_crf.svg)

All input features are observed. A token score can depend on the entire input X. Neighboring output labels still interact in the chain.

### 4. The Math (Normal Form & Core Equations)

| Symbol | Meaning and shape |
|---|---|
| $x,y$ | observed input and length T label sequence |
| $K$ | label count |
| $F(x,y)$ | summed feature vector |
| $\theta$ | feature weights |
| $M_t$ | K by K transition potential matrix |
| $\alpha_t$ | forward column of prefix weights |
| $Z$ | conditional partition function |

$$
p_\theta(y\mid x)=\frac{\exp(\theta^\top F(x,y))}{Z_\theta(x)},\qquad M_t(i,j)=\exp(\theta^\top f_t(i,j,x))\tag{1}
$$

Each feature vector $f_t$ describes a transition into label j from i at position t. Add these vectors, including a start feature, to form F. Initialize the first forward column from start scores and take final weights to be one. Summing over every previous label propagates the prefix mass.

$$
\alpha_t=M_t^\top\alpha_{t-1},\quad Z_\theta(x)=\mathbf1^\top\alpha_T,\qquad \nabla_\theta\log p_\theta(y\mid x)=F(x,y)-E_{p_\theta(\cdot\mid x)}[F(x,Y)]\tag{2}
$$

Differentiate log partition to obtain expected feature counts. Compute those expectations with forward and backward messages and ascend the log likelihood, optionally subtracting an L2 gradient. Use log-sum-exp for stability. Viterbi decoding replaces sums by maxima and tracks backpointers.

#### Worked example

Multiply **Transposed potentials** by **Prefix weights**. Predict the shape of **Next weights** and compute its top-left entry.

![Transposed potentials times Prefix weights gives Next weights](../diagrams/matrix/25_crf.svg)

$$
\begin{bmatrix}3&1\\1&2\end{bmatrix}\quad\times\quad\begin{bmatrix}2\\1\end{bmatrix}=\begin{bmatrix}7\\4\end{bmatrix}\tag{3}
$$

The first entry is $(3)(2) + (1)(1)=7$. The propagated weights are seven and four. If this is the last step the normalizer is eleven. The probability of ending in the first label is 7/11.

### 5. Key Hyperparameters & Trade-offs

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Transition penalty | shrinkage of learned transition weights | memorizes rare pairs | ignores sequence structure |

**Strength.** Accepts overlapping, input-dependent features without a generative input model.

**Assumptions and limitations.** An ordinary first-order chain cannot directly encode arbitrary long-range label constraints.

**Time and space.** Exact forward or Viterbi inference takes $O(TK^2)$ work. Forward scores alone use $O(K)$ memory and backpointers use $O(TK)$.

### 6. Practical Checks & Companion Notebook

**Experiment.** Check a two-position partition function by enumerating all label pairs. Compare the expected-count gradient with a finite difference.

**Sanity check.** The path weights sum to eleven and the gradient for the observed first-to-first transition is 5/11.

[Open the problem set](../notebooks/25_crf.ipynb)

### 7. Interview / Exam One-Liners & Connections

**Must each transition potential row sum to one?**

<details>
<summary>Worked solution</summary>

No. The complete path distribution is normalized once for the input. Local row normalization would change the model.

</details>

**Related topics.** [Markov Random Fields](../notes/24_markov_random_fields.md) · [Hidden Markov Models](../notes/26_hmm.md) · [Factor Graphs and Belief Propagation](../notes/28_belief_propagation.md)

Further reading · [CRF](https://arxiv.org/abs/1011.4088)
