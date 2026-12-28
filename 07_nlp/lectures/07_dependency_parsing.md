# 07.1g · Dependency Parsing

[Module](../README.md) · [Notation](../REVISION.md#notation) · [Note](../notes/07_dependency_parsing.md) · [Lecture](../lectures/07_dependency_parsing.md) · [Notebook](../notebooks/07_dependency_parsing.ipynb)

**Syllabus coverage.** Dependency Parsing

## 1. Why can choosing the strongest head for each word produce an invalid sentence tree?

A dependency tree describes who modifies whom. Each non-root token selects a governing head. Independent decisions can make two words govern each other.

![token vectors → head scores → tree constraint → directed arcs](../diagrams/07_dependency_parsing.svg)

Score possible governors for each dependent, mask self-links and decode the best legal tree. Assign relation labels such as subject and object to the selected arcs.

## 2. From the model to the equation

| Symbol | Meaning and shape |
|---|---|
| $H,D$ | head and dependent feature rows |
| $U$ | bilinear weight matrix |
| $S$ | head by dependent scores |
| $Y$ | binary arc indicators |
| $\mathcal T$ | permitted rooted trees |
| $h_j$ | gold head of dependent j |
| $L$ | summed local negative log likelihood |

$$
S=HUD^\top,\qquad \hat Y=\arg\max_{Y\in\mathcal T}\langle S,Y\rangle_F\tag{1}
$$

Each dependent column must sum to one and no directed cycle is allowed. Include a special root row. A local training objective normalizes each column over eligible heads, excluding self arcs.

$$
L=\sum_j\left[\log\sum_{i\ne j}e^{S_{ij}}-S_{h_jj}\right]\tag{2}
$$

Here $h_j$ is the annotated head and indices refer to token identities. This objective trains local scores. Following parent pointers from any word must reach the root in a finite acyclic assignment. Otherwise a word repeats and creates a cycle. A maximum spanning arborescence imposes this global condition at inference. Enforce a single root child separately when the annotation requires one.

## 3. A worked example

Use **Head features** as the left matrix and **Dependent keys** as the right. Predict the shape of **Arc scores** and compute the top-left entry.

![Head features times Dependent keys gives Arc scores](../diagrams/matrix/07_dependency_parsing.svg)

$$
\begin{bmatrix}1&1\\0&3\\3&0\end{bmatrix}\quad\times\quad\begin{bmatrix}1&0\\0&1\end{bmatrix}=\begin{bmatrix}1&1\\0&3\\3&0\end{bmatrix}\tag{3}
$$

The first entry is $(1)(1) + (1)(0)=1$. Rows are root, word one and word two. Both best incoming arcs score three and form a cycle. Replacing either arc with a root attachment gives a valid score of four.

## 4. Is a column sum of one sufficient?

The two arcs in the example satisfy every local column constraint, yet neither word can be reached from the root. Connectivity adds an essential global condition.

### How many legal assignments remain with two words?

Each word can select the other word or root, giving four local assignments. Remove the two-word cycle. If exactly one root child is required, also remove the assignment with two root attachments. Two trees remain.

## 5. Modeling choices and cost

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Head distance limit | allowed attachments | long arcs omitted | more candidates |

**Strength.** Trees expose directional grammatical relations.

**Assumptions and limitations.** Projective constraints exclude crossings that some languages require.

**Time and space.** Projected width $d$ gives $O(T^2d)$ scoring and $O(T^2)$ storage. Projective chart decoding takes $O(T^3)$ time.

## 6. Experiment

Enumerate valid attachments for two words and compare with independent maximization as the root score changes.

<details>
<summary>Interpret the diagnostic</summary>

At root score one the illegal cycle scores six and the best valid tree scores four.

</details>

## 7. Problem set

1. Is a column sum of one sufficient?
2. Use **Head features** as the left matrix and **Dependent keys** as the right. Predict the shape of **Arc scores** and compute the top-left entry.
3. Enumerate valid attachments for two words and compare with independent maximization as the root score changes.

[Open the problem set](../notebooks/07_dependency_parsing.ipynb) · [Constituency Parsing](../notes/08_constituency_parsing.md) · [Information Extraction](../notes/49_information_extraction.md)

Further reading · [Deep Biaffine Attention for Neural Dependency Parsing](https://arxiv.org/abs/1611.01734)
