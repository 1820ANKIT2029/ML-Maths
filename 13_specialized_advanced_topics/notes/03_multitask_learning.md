# 13.1c · Multi-task Learning

[Module](../README.md) · [Notation](../REVISION.md#notation) · [Note](../notes/03_multitask_learning.md) · [Lecture](../lectures/03_multitask_learning.md) · [Notebook](../notebooks/03_multitask_learning.ipynb)

### 1. The Big Picture (What & Why)

**When does solving two problems together improve both predictions?**

Multi-task learning uses one representation for several outputs. Each task supplies an additional training signal for the shared features. Independent fits cannot pool this information, while unrelated tasks can compete for the same capacity.

**Real-world analogy.** Learning both pitch and rhythm exercises the same listening skills but requires different decisions.

**Best used for.** Related targets on shared inputs, such as estimating delivery time and predicting delay, especially when some labels are sparse.

### 2. How It Works (Intuition & Algorithm)

~~~text
Encode each input once
      |
      v
Send shared features to separate heads and mask absent labels
      |
      v
Combine task losses and update the shared encoder and heads
~~~

### 3. Visual / Diagram

![Multi-task Learning · Both heads send gradients to U. Their directions can reinforce or oppose each other.](../diagrams/03_multitask_learning.svg)

Both heads send gradients to U. Their directions can reinforce or oppose each other.

### 4. The Math (Normal Form & Core Equations)

| Symbol | Meaning and shape |
|---|---|
| $X$ | n by d input matrix |
| $U,W$ | d by h shared encoder and h by m task heads |
| $Y$ | n by m responses with placeholders for missing entries |
| $M$ | binary observed-label mask |
| $D$ | diagonal with task weights divided by observed counts |
| $E$ | weighted residual matrix |

$$
\hat Y=XUW,\qquad J=\frac12\sum_{j=1}^m\frac{\alpha_j}{n_j}\sum_i M_{ij}(\hat Y_{ij}-Y_{ij})^2\tag{1}
$$

Task j has positive weight $\alpha_j$ and $n_j=\sum_i M_{ij}>0$ observed labels. Averaging within tasks avoids letting label count alone decide importance. For missing targets, use finite placeholders before masking so zero times a NaN cannot contaminate the gradient. Differentiate each prediction term then apply the chain rule through both linear maps.

$$
E=(M\odot(\hat Y-Y))D,\quad D_{jj}=\alpha_j/n_j,\qquad \nabla_WJ=(XU)^\top E,\quad\nabla_UJ=X^\top EW^\top\tag{2}
$$

Subtract a learning rate times each gradient using the same old parameters. The shared update sums the task contributions. Rank at most h couples the tasks. If h is too small, even perfect optimization can force a compromise.

#### Worked example

Multiply **Shared features** by **Task heads**. Predict the shape of **Two outputs** and work out its first entry.

![Shared features times Task heads gives Two outputs](../diagrams/matrix/03_multitask_learning.svg)

$$
\begin{bmatrix}1&2\\2&0\end{bmatrix}\quad\times\quad\begin{bmatrix}1&-1\\2&1\end{bmatrix}=\begin{bmatrix}5&1\\2&-2\end{bmatrix}\tag{3}
$$

The first entry is $(1)(1) + (2)(2)=5$. Row one predicts five for the first task and one for the second. Changing its second feature by one changes both predictions, by two and one respectively.

### 5. Key Hyperparameters & Trade-offs

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Shared width | rank budget | forces unrelated targets together | weakens sharing |
| Auxiliary weight | influence of a secondary loss | little useful transfer | main objective neglected |

**Strengths**

- Shares data across related tasks.
- Reuses computation at prediction time.

**Limitations**

- Incompatible objectives can interfere.
- Different output units can dominate a joint loss.

**Time and space.** A dense forward and backward pass takes $O(ndh+nhm)$ work and $O(dh+hm+nh+nm)$ storage beyond inputs. Prediction costs $O(dh+hm)$ per row.

### 6. Practical Checks & Companion Notebook

**Experiment.** Compare independent least squares to the best shared rank-one fit as task directions rotate.

**Sanity check.** A rank-one model cannot exactly express both orthogonal tasks. Evaluate against the clean target functions.

[Open the problem set](../notebooks/03_multitask_learning.ipynb)

### 7. Interview / Exam One-Liners & Connections

**Does lower combined loss guarantee every task improved?**

<details>
<summary>Worked solution</summary>

No. Report separate validation metrics with a matched single-task baseline for each output.

</details>

**Related topics.** [Transfer Learning](../notes/01_transfer_learning.md) · [Continual Learning](../notes/10_continual_learning.md) · [Federated Learning](../notes/12_federated_learning.md)

Further reading · [Ruder · Multi-task learning](https://arxiv.org/abs/1706.05098)
