# 07.3j · In-Context Learning

[Module](../README.md) · [Notation](../REVISION.md#notation) · [Note](../notes/28_in_context_learning.md) · [Lecture](../lectures/28_in_context_learning.md) · [Notebook](../notebooks/28_in_context_learning.ipynb)

### 1. The Big Picture (What & Why)

**Can examples in a prompt change the prediction with all model weights fixed?**

Zero-shot prompting describes a task. Few-shot prompting includes demonstrations. Chain-of-thought prompting adds intermediate reasoning examples for tasks where a decomposition helps. None requires a parameter update at inference.

### 2. How It Works (Intuition & Algorithm)

~~~text
demonstrations
   |
   +--> append query
   |
   +--> condition on examples
   |
   +--> score answer
~~~

Format the instruction, examples and new query consistently. Freeze parameters, compare alternative answer scores and repeat with different examples and orderings to identify prompt sensitivity.

### 3. Visual / Diagram

![demonstrations → append query → condition on examples → score answer](../diagrams/28_in_context_learning.svg)

### 4. The Math (Normal Form & Core Equations)

| Symbol | Meaning and shape |
|---|---|
| $D$ | demonstrations |
| $x$ | query |
| $y$ | answer |
| $K$ | m by d example keys |
| $q$ | d query vector |
| $Y$ | m by c label rows |
| $\tau$ | positive temperature |
| $\theta$ | frozen language model parameters |
| $\hat p$ | c probabilities predicted by the example mixer |

$$
p_\theta(y\mid D,x),\qquad a=\operatorname{softmax}(Kq/\tau)\tag{1}
$$

A frozen model with weights $\theta$ conditions on the prompt. A simplified attention classifier illustrates one possible mechanism. Assign demonstrations nonnegative weights summing to one and mix their label rows.

$$
\hat p=Y^\top a,\qquad \mathbf1^\top\hat p=(Y\mathbf1)^\top a=1\tag{2}
$$

The equality assumes normalized labels. The toy classifier cannot represent zero-shot behavior without a prior. A real model can rely on its pretrained knowledge and instructions. Compare answer correctness under reordered demonstrations.

#### Worked example

Use **Label transpose** as the left matrix and **Example weights** as the right. Predict the shape of **Label probabilities** and compute the top-left entry.

![Label transpose times Example weights gives Label probabilities](../diagrams/matrix/28_in_context_learning.svg)

$$
\begin{bmatrix}1&0&1\\0&1&0\end{bmatrix}\quad\times\quad\begin{bmatrix}1/5\\3/5\\1/5\end{bmatrix}=\begin{bmatrix}2/5\\3/5\end{bmatrix}\tag{3}
$$

The first entry is $(1)(1/5) + (0)(3/5) + (1)(1/5)=2/5$. The second label wins with 0.6 despite appearing once. Similarity weighting can outweigh a majority.

### 5. Key Hyperparameters & Trade-offs

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Demonstration count | task evidence | ambiguous format | irrelevant context |

**Strength.** Rapid task changes require no training run.

**Assumptions and limitations.** Exclude answers and near duplicates of evaluation items from examples.

**Time and space.** The toy mixture costs $O(m(d+c))$ work and storage. Full prompts also incur model attention cost.

### 6. Practical Checks & Companion Notebook

**Experiment.** Compare class probabilities across temperatures and verify invariance to reordering complete demonstrations.

**Sanity check.** High temperature approaches equal example weights, favoring the majority label.

[Open the problem set](../notebooks/28_in_context_learning.ipynb)

### 7. Interview / Exam One-Liners & Connections

**Can example order matter in this toy model?**

<details>
<summary>Worked answer</summary>

Jointly permuting labels and keys by $P$ gives $(PY)^\top Pa=Y^\top a$. Positional information can break this property in actual prompts.

</details>

**Related topics.** [Prompt Tuning](../notes/26_prompt_tuning.md) · [Instruction Tuning](../notes/29_instruction_tuning.md)

Further reading · [Language Models Are Few-Shot Learners](https://arxiv.org/abs/2005.14165) · [Chain-of-Thought Prompting](https://arxiv.org/abs/2201.11903)
