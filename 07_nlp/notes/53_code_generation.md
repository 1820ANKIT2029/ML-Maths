# 07.5i · Code Generation

[Module](../README.md) · [Notation](../REVISION.md#notation) · [Note](../notes/53_code_generation.md) · [Lecture](../lectures/53_code_generation.md) · [Notebook](../notebooks/53_code_generation.ipynb)

### 1. The Big Picture (What & Why)

**How should we evaluate several proposed solutions to one programming problem?**

Code generation predicts program tokens from a specification. Many distinct programs implement the same behavior. Functional evaluation measures whether a candidate passes tests. Pass at k measures the chance that at least one selected candidate succeeds.

### 2. How It Works (Intuition & Algorithm)

~~~text
specification
   |
   +--> candidate programs
   |
   +--> test outcomes
   |
   +--> pass at k
~~~

Keep a fixed specification and test suite for each task. Evaluate candidate outcomes against all tests, count fully passing solutions and aggregate the chance of at least one success per task.

### 3. Visual / Diagram

![specification → candidate programs → test outcomes → pass at k](../diagrams/53_code_generation.svg)

### 4. The Math (Normal Form & Core Equations)

| Symbol | Meaning and shape |
|---|---|
| $M$ | n by m indicators of passing individual tests |
| $c$ | fully passing candidates |
| $k$ | samples retained |
| $u$ | candidate pass indicators |
| $i,j$ | candidate and test indices |

$$
u_i=\prod_{j=1}^m M_{ij},\qquad c=\mathbf1^\top u\tag{1}
$$

Choose $k$ distinct candidates uniformly from the fixed pool. There are $\binom nk$ subsets and $\binom{n-c}k$ subsets containing only failures. Subtract the failure fraction from one.

$$
\widehat{\operatorname{pass@}k}=1-\frac{\binom{n-c}k}{\binom nk},\qquad 1\le k\le n\tag{2}
$$

The numerator is zero when fewer than $k$ failures exist. Average per task. This estimate concerns the given sampling and test protocol. Finite test suites can miss edge cases.

#### Worked example

Use **Test outcomes** as the left matrix and **Unit weights** as the right. Predict the shape of **Passed counts** and compute the top-left entry.

![Test outcomes times Unit weights gives Passed counts](../diagrams/matrix/53_code_generation.svg)

$$
\begin{bmatrix}1&1&1\\1&0&1\\0&1&0\\1&1&1\end{bmatrix}\quad\times\quad\begin{bmatrix}1\\1\\1\end{bmatrix}=\begin{bmatrix}3\\2\\1\\3\end{bmatrix}\tag{3}
$$

The first entry is $(1)(1) + (1)(1) + (1)(1)=3$. Two of four candidates pass all three tests. At $k=2$, only one of the six pairs has two failures, giving $5/6$.

### 5. Key Hyperparameters & Trade-offs

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Sample count | search budget | few alternatives | large evaluation cost |

**Strength.** Functional checks allow equivalent implementations.

**Assumptions and limitations.** Use disjoint tasks and review test coverage. Passing examples does not establish general correctness.

**Time and space.** Aggregating recorded outcomes takes $O(nm)$ work and $O(n)$ auxiliary space.

### 6. Practical Checks & Companion Notebook

**Experiment.** Use a fixed test-result matrix and compare the combinatorial formula with exhaustive subset enumeration. No generated program is executed.

**Sanity check.** Both estimates must agree at every sample count.

[Open the problem set](../notebooks/53_code_generation.ipynb)

### 7. Interview / Exam One-Liners & Connections

**Is pass at two twice pass at one?**

<details>
<summary>Worked answer</summary>

No. The success events overlap. In the worked example the two quantities are $5/6$ and $1/2$ respectively.

</details>

**Related topics.** [Structured Outputs](../notes/41_structured_outputs.md) · [Text Generation](../notes/52_text_generation.md)

Further reading · [Evaluating Large Language Models Trained on Code](https://arxiv.org/abs/2107.03374)
