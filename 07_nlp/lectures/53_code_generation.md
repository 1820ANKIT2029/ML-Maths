# 07.5i · Code Generation

[Module](../README.md) · [Notation](../REVISION.md#notation) · [Note](../notes/53_code_generation.md) · [Lecture](../lectures/53_code_generation.md) · [Notebook](../notebooks/53_code_generation.ipynb)

**Syllabus coverage.** Code Generation

## 1. How should we evaluate several proposed solutions to one programming problem?

Code generation predicts program tokens from a specification. Many distinct programs implement the same behavior. Functional evaluation measures whether a candidate passes tests. Pass at k measures the chance that at least one selected candidate succeeds.

![specification → candidate programs → test outcomes → pass at k](../diagrams/53_code_generation.svg)

Keep a fixed specification and test suite for each task. Evaluate candidate outcomes against all tests, count fully passing solutions and aggregate the chance of at least one success per task.

## 2. From the model to the equation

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

## 3. A worked example

Use **Test outcomes** as the left matrix and **Unit weights** as the right. Predict the shape of **Passed counts** and compute the top-left entry.

![Test outcomes times Unit weights gives Passed counts](../diagrams/matrix/53_code_generation.svg)

$$
\begin{bmatrix}1&1&1\\1&0&1\\0&1&0\\1&1&1\end{bmatrix}\quad\times\quad\begin{bmatrix}1\\1\\1\end{bmatrix}=\begin{bmatrix}3\\2\\1\\3\end{bmatrix}\tag{3}
$$

The first entry is $(1)(1) + (1)(1) + (1)(1)=3$. Two of four candidates pass all three tests. At $k=2$, only one of the six pairs has two failures, giving $5/6$.

## 4. Is pass at two twice pass at one?

No. The success events overlap. In the worked example the two quantities are $5/6$ and $1/2$ respectively.

### Why is sampling with replacement different?

For two successes in four candidates and two independent draws with replacement, success probability is $1-(1-2/4)^2=3/4$. Without replacement it is $5/6$. The first scheme may select the same failure twice.

## 5. Modeling choices and cost

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Sample count | search budget | few alternatives | large evaluation cost |

**Strength.** Functional checks allow equivalent implementations.

**Assumptions and limitations.** Use disjoint tasks and review test coverage. Passing examples does not establish general correctness.

**Time and space.** Aggregating recorded outcomes takes $O(nm)$ work and $O(n)$ auxiliary space.

## 6. Experiment

Use a fixed test-result matrix and compare the combinatorial formula with exhaustive subset enumeration. No generated program is executed.

<details>
<summary>Interpret the diagnostic</summary>

Both estimates must agree at every sample count.

</details>

## 7. Problem set

1. Is pass at two twice pass at one?
2. Use **Test outcomes** as the left matrix and **Unit weights** as the right. Predict the shape of **Passed counts** and compute the top-left entry.
3. Use a fixed test-result matrix and compare the combinatorial formula with exhaustive subset enumeration. No generated program is executed.

[Open the problem set](../notebooks/53_code_generation.ipynb) · [Structured Outputs](../notes/41_structured_outputs.md) · [Text Generation](../notes/52_text_generation.md)

Further reading · [Evaluating Large Language Models Trained on Code](https://arxiv.org/abs/2107.03374)
