# 11.4c · Conditional Random Fields

[Module](../README.md) · [Notation](../REVISION.md#notation) · [Note](../notes/25_crf.md) · [Lecture](../lectures/25_crf.md) · [Notebook](../notebooks/25_crf.ipynb)

**Syllabus coverage.** CRFs

## 1. Why predict an entire sequence of labels together?

A conditional random field (CRF) assigns a probability to a complete label sequence given observed features. In sequence tagging, a locally plausible label may make the next label implausible. Global normalization allows the model to trade local evidence against transition consistency.

![Conditional Random Fields · All input features are observed. A token score can depend on the entire input X. Neighboring output labels still interact in the chain.](../diagrams/25_crf.svg)

## 2. Mathematical formulation and derivation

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

## 3. A worked example

Multiply **Transposed potentials** by **Prefix weights**. Predict the shape of **Next weights** and compute its top-left entry.

![Transposed potentials times Prefix weights gives Next weights](../diagrams/matrix/25_crf.svg)

$$
\begin{bmatrix}3&1\\1&2\end{bmatrix}\quad\times\quad\begin{bmatrix}2\\1\end{bmatrix}=\begin{bmatrix}7\\4\end{bmatrix}\tag{3}
$$

The first entry is $(3)(2) + (1)(1)=7$. The propagated weights are seven and four. If this is the last step the normalizer is eleven. The probability of ending in the first label is 7/11.

### How does an observed transition update its weight?

Use the numerical example and suppose the training path starts and ends at label one. Its unnormalized weight is six. The feature counts only this transition.

$$
\frac{\partial\log p(y\mid x)}{\partial\theta_{11}}=1-6/11=5/11\tag{4}
$$

An ascent step increases the transition score. The correction is smaller when the transition is already probable.

## 4. Must each transition potential row sum to one?

No. The complete path distribution is normalized once for the input. Local row normalization would change the model.

### What is the difference between marginal decoding and Viterbi?

Marginal decoding selects the most probable label separately at each position. Viterbi maximizes the joint path probability. The two choices can differ.

### Recover the expected feature counts

For a finite label space, differentiating $Z=\sum_y e^{\theta^\top F(x,y)}$ gives $\nabla\log Z=Z^{-1}\sum_y e^{\theta^\top F(x,y)}F(x,y)$. To evaluate it without enumerating paths, put $\beta_T=\mathbf1$ and $\beta_{t-1}=M_t\beta_t$. At $t\ge2$, the mass of paths through $(i,j)$ is the product of prefix, transition and suffix weights, $\alpha_{t-1}(i)M_t(i,j)\beta_t(j)$. Divide by $Z$ and sum against $f_t(i,j,x)$. For the initial feature use $\alpha_1(j)\beta_1(j)/Z$. Adding the contributions gives the expected total feature vector.

## 5. Design choices and computational cost

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Transition penalty | shrinkage of learned transition weights | memorizes rare pairs | ignores sequence structure |

**Strength.** Accepts overlapping, input-dependent features without a generative input model.

**Assumptions and limitations.** An ordinary first-order chain cannot directly encode arbitrary long-range label constraints.

**Time and space.** Exact forward or Viterbi inference takes $O(TK^2)$ work. Forward scores alone use $O(K)$ memory and backpointers use $O(TK)$.

## 6. Experiment

Check a two-position partition function by enumerating all label pairs. Compare the expected-count gradient with a finite difference.

<details>
<summary>Worked solution</summary>

The path weights sum to eleven and the gradient for the observed first-to-first transition is 5/11.

</details>

## 7. Problem set

1. Must each transition potential row sum to one?
2. What is the difference between marginal decoding and Viterbi?
3. Check a two-position partition function by enumerating all label pairs. Compare the expected-count gradient with a finite difference.

[Open the problem set](../notebooks/25_crf.ipynb) · [Markov Random Fields](../notes/24_markov_random_fields.md) · [Hidden Markov Models](../notes/26_hmm.md) · [Factor Graphs and Belief Propagation](../notes/28_belief_propagation.md)

Further reading · [CRF](https://arxiv.org/abs/1011.4088)
