# 07.4k · Structured Outputs

[Module](../README.md) · [Notation](../REVISION.md#notation) · [Note](../notes/41_structured_outputs.md) · [Lecture](../lectures/41_structured_outputs.md) · [Notebook](../notebooks/41_structured_outputs.ipynb)

### 1. The Big Picture (What & Why)

**Can a decoder prevent malformed fields before they appear?**

Structured decoding tracks which continuations can still produce a valid output. JSON syntax permits many objects. A schema may further require specific fields, types and allowed values.

### 2. How It Works (Intuition & Algorithm)

~~~text
partial output
   |
   +--> parser state
   |
   +--> allowed tokens
   |
   +--> renormalize
~~~

Advance a parser with each candidate token, eliminate prefixes that cannot complete the grammar and normalize only the surviving mass. At termination validate both the schema and field values.

### 3. Visual / Diagram

![partial output → parser state → allowed tokens → renormalize](../diagrams/41_structured_outputs.svg)

### 4. The Math (Normal Form & Core Equations)

| Symbol | Meaning and shape |
|---|---|
| $p$ | V next-token probabilities |
| $m$ | V legal token indicators |
| $D$ | diagonal keep matrix |
| $Z$ | retained probability |
| $q$ | renormalized legal distribution |
| $D_{\rm KL}$ | relative entropy in nats |

$$
D=\operatorname{diag}(m),\quad Z=\mathbf1^\top Dp,\qquad q=Dp/Z\tag{1}
$$

A parser simulates the full character sequence of each token. It permits a token only if its continuation can complete the grammar. For $Z>0$ the constrained probabilities have a constant ratio to the original on valid entries.

$$
D_{\rm KL}(q\Vert p)=\sum_{i:m_i=1} q_i\log(1/Z)=-\log Z\tag{2}
$$

A large divergence indicates the constraint removes much of the model's preferred mass. Local masking does not generally sample the globally conditioned sequence distribution because future completion probabilities differ.

#### Worked example

Use **Grammar mask** as the left matrix and **Raw probabilities** as the right. Predict the shape of **Allowed mass** and compute the top-left entry.

![Grammar mask times Raw probabilities gives Allowed mass](../diagrams/matrix/41_structured_outputs.svg)

$$
\begin{bmatrix}1&0&0\\0&0&0\\0&0&1\end{bmatrix}\quad\times\quad\begin{bmatrix}1/5\\1/2\\3/10\end{bmatrix}=\begin{bmatrix}1/5\\0\\3/10\end{bmatrix}\tag{3}
$$

The first entry is $(1)(1/5) + (0)(1/2) + (0)(3/10)=1/5$. The legal alternatives retain mass 0.5. After normalization their probabilities are 0.4 and 0.6. The divergence is $\log2$.

### 5. Key Hyperparameters & Trade-offs

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Grammar scope | permitted forms | valid variants rejected | malformed content admitted |

**Strength.** Constraints remove syntax errors at valid termination.

**Assumptions and limitations.** Detect impossible prefixes and truncation. Validate meanings after parsing.

**Time and space.** For $V$ tokens and per-token parser cost $c$, naive masking costs $O(Vc)$ work and $O(V)$ mask space.

### 6. Practical Checks & Companion Notebook

**Experiment.** Mask a three-token vocabulary and verify the divergence identity while illegal mass increases.

**Sanity check.** Normalized allowed probabilities remain fixed when both legal weights shrink proportionally.

[Open the problem set](../notebooks/41_structured_outputs.ipynb)

### 7. Interview / Exam One-Liners & Connections

**Can valid JSON violate a requested schema?**

<details>
<summary>Worked answer</summary>

A JSON array is valid syntax but fails a contract requiring an object with a numeric age field. An object with a negative age can also fail a range rule.

</details>

**Related topics.** [Beam Search and Sampling](../notes/38_decoding.md) · [Function and Tool Calling](../notes/40_tool_calling.md)

Further reading · [Grammar-Constrained Decoding](https://arxiv.org/abs/2305.13971)
