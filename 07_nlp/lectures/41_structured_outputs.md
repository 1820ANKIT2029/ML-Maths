# 07.4k · Structured Outputs

[Module](../README.md) · [Notation](../REVISION.md#notation) · [Note](../notes/41_structured_outputs.md) · [Lecture](../lectures/41_structured_outputs.md) · [Notebook](../notebooks/41_structured_outputs.ipynb)

**Syllabus coverage.** Structured Outputs (JSON mode, grammar-constrained)

## 1. Can a decoder prevent malformed fields before they appear?

Structured decoding tracks which continuations can still produce a valid output. JSON syntax permits many objects. A schema may further require specific fields, types and allowed values.

![partial output → parser state → allowed tokens → renormalize](../diagrams/41_structured_outputs.svg)

Advance a parser with each candidate token, eliminate prefixes that cannot complete the grammar and normalize only the surviving mass. At termination validate both the schema and field values.

## 2. From the model to the equation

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

## 3. A worked example

Use **Grammar mask** as the left matrix and **Raw probabilities** as the right. Predict the shape of **Allowed mass** and compute the top-left entry.

![Grammar mask times Raw probabilities gives Allowed mass](../diagrams/matrix/41_structured_outputs.svg)

$$
\begin{bmatrix}1&0&0\\0&0&0\\0&0&1\end{bmatrix}\quad\times\quad\begin{bmatrix}1/5\\1/2\\3/10\end{bmatrix}=\begin{bmatrix}1/5\\0\\3/10\end{bmatrix}\tag{3}
$$

The first entry is $(1)(1/5) + (0)(1/2) + (0)(3/10)=1/5$. The legal alternatives retain mass 0.5. After normalization their probabilities are 0.4 and 0.6. The divergence is $\log2$.

## 4. Can valid JSON violate a requested schema?

A JSON array is valid syntax but fails a contract requiring an object with a numeric age field. An object with a negative age can also fail a range rule.

### When does local masking differ from conditioning on eventual validity?

Two first tokens have equal probability but future completion probabilities 1 and 0.1. Both are locally legal, so local masking gives each 0.5. Conditioning on eventual success gives the first token $1/(1+0.1)=10/11$.

### Conditioning on a complete sequence

Let $V$ mean that the eventual sequence is valid. For prefix $h$ with $P(V\mid h)>0$, set $a_i=P(V\mid h,i)$ on tokens with positive model probability $p_i$. Bayes' rule gives
$$
P(i\mid h,V)=\frac{p_i a_i}{\sum_j p_j a_j}.
$$
A binary grammar mask recovers this law when the completion probability is the same positive constant on every permitted token of positive mass and vanishes on excluded tokens. Mere feasibility does not ensure equal completion probabilities. In the local KL sum, omit terms with $q_i=0$. If $Z=0$ the masked probability law is undefined. Stop or use an explicitly defined fallback.

## 5. Modeling choices and cost

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Grammar scope | permitted forms | valid variants rejected | malformed content admitted |

**Strength.** Constraints remove syntax errors at valid termination.

**Assumptions and limitations.** Detect impossible prefixes and truncation. Validate meanings after parsing.

**Time and space.** For $V$ tokens and per-token parser cost $c$, naive masking costs $O(Vc)$ work and $O(V)$ mask space.

## 6. Experiment

Mask a three-token vocabulary and verify the divergence identity while illegal mass increases.

<details>
<summary>Interpret the diagnostic</summary>

Normalized allowed probabilities remain fixed when both legal weights shrink proportionally.

</details>

## 7. Problem set

1. Can valid JSON violate a requested schema?
2. Use **Grammar mask** as the left matrix and **Raw probabilities** as the right. Predict the shape of **Allowed mass** and compute the top-left entry.
3. Mask a three-token vocabulary and verify the divergence identity while illegal mass increases.

[Open the problem set](../notebooks/41_structured_outputs.ipynb) · [Beam Search and Sampling](../notes/38_decoding.md) · [Function and Tool Calling](../notes/40_tool_calling.md)

Further reading · [Grammar-Constrained Decoding](https://arxiv.org/abs/2305.13971)
