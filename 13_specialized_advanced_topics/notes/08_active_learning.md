# 13.1h · Active Learning

[Module](../README.md) · [Notation](../REVISION.md#notation) · [Note](../notes/08_active_learning.md) · [Lecture](../lectures/08_active_learning.md) · [Notebook](../notebooks/08_active_learning.ipynb)

### 1. The Big Picture (What & Why)

**If only ten more examples can be labeled, which ones should we ask for?**

An active learner chooses examples to send for annotation. In pool-based learning it scores available unlabeled inputs and spends a fixed budget where new labels might resolve uncertainty.

**Real-world analogy.** A student asks a tutor about confusing examples instead of asking for another copy of an easy exercise.

**Best used for.** Large unlabeled pools with expensive but reliable annotations and a separate representative test set.

### 2. How It Works (Intuition & Algorithm)

~~~text
Fit on a small labeled seed set
      |
      v
Rank the remaining inputs without revealing their labels
      |
      v
Request a batch of labels, remove the batch and refit
~~~

### 3. Visual / Diagram

![Active Learning · Keep the evaluation set outside the acquisition pool at every round.](../diagrams/08_active_learning.svg)

Keep the evaluation set outside the acquisition pool at every round.

### 4. The Math (Normal Form & Core Equations)

| Symbol | Meaning and shape |
|---|---|
| $X$ | n by d remaining pool inputs |
| $W$ | d by c classifier weights |
| $P$ | n by c predicted class probabilities |
| $H$ | length n entropy vector in nats |
| $b$ | batch size |
| $Y_L$ | one-hot labels on the labeled set L |

$$
P=\operatorname{softmax}_{\rm row}(XW),\qquad H=-(P\odot\log P)\mathbf1_c\tag{1}
$$

Each row sums the information content of possible labels weighted by their probabilities, with zero contribution at probability zero. Choose the b largest entropies and ask for labels. For the expanded set of size m use a cross-entropy update.

$$
J=-\frac1m\sum_{i\in L}\sum_j Y_{ij}\log P_{ij}^{L},\qquad W\leftarrow W-\eta X_L^\top(P^L-Y_L)/m\tag{2}
$$

Here $P^L$ contains predictions on the labeled design $X_L$ and eta is a positive learning rate. Entropy is a heuristic. Irreducible label noise can create permanently uncertain examples with little training value.

#### Worked example

Multiply **Entropy contributions** by **Sum classes**. Predict the shape of **Entropy** and work out its first entry.

![Entropy contributions times Sum classes gives Entropy](../diagrams/matrix/08_active_learning.svg)

$$
\begin{bmatrix}0.3466&0.3466\\0.0948&0.2303\end{bmatrix}\quad\times\quad\begin{bmatrix}1\\1\end{bmatrix}=\begin{bmatrix}0.6932\\0.3251\end{bmatrix}\tag{3}
$$

The first entry is $(0.3466)(1) + (0.3466)(1)=0.6932$. Rounded contributions for probabilities (0.5,0.5) sum to 0.6932. Those for (0.9,0.1) sum to 0.3251. The first case is queried first.

### 5. Key Hyperparameters & Trade-offs

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Batch size | labels acquired before refitting | many training rounds | redundant queries |
| Exploration share | fraction chosen randomly | misses confident errors | approaches passive sampling |

**Strengths**

- Makes annotation cost explicit.
- Can reduce the number of labels needed.

**Limitations**

- Depends on the seed set.
- Selected rows can be unrepresentative for evaluation.

**Time and space.** One dense scoring pass costs $O(ndc)$ time and $O(nc)$ probability storage plus refitting and selection. Inference is $O(dc)$ per case.

### 6. Practical Checks & Companion Notebook

**Experiment.** Compare uncertainty sampling to random sampling under identical label budgets across several seed sets.

**Sanity check.** The test indices never enter the pool. Plot mean accuracy at the same label counts for both policies.

[Open the problem set](../notebooks/08_active_learning.ipynb)

### 7. Interview / Exam One-Liners & Connections

**Should we evaluate only on queried cases?**

<details>
<summary>Worked solution</summary>

No. The acquisition policy intentionally changes their distribution. Keep a separate random or deployment-matched evaluation set.

</details>

**Related topics.** [Few-Shot Learning](../notes/05_few_shot.md) · [Online Learning](../notes/09_online_learning.md) · [Curriculum Learning](../notes/11_curriculum_learning.md)

Further reading · [Settles · Active learning literature survey](https://burrsettles.com/pub/settles.activelearning.pdf)
