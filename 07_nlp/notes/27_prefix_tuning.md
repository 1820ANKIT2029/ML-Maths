# 07.3i · Prefix Tuning

[Module](../README.md) · [Notation](../REVISION.md#notation) · [Note](../notes/27_prefix_tuning.md) · [Lecture](../lectures/27_prefix_tuning.md) · [Notebook](../notebooks/27_prefix_tuning.ipynb)

### 1. The Big Picture (What & Why)

**How can a task add attention memory without rewriting the model?**

Prefix tuning supplies learned key and value rows to attention at multiple layers. Ordinary tokens may read this memory while the base projections remain fixed.

### 2. How It Works (Intuition & Algorithm)

~~~text
layer queries
   |
   +--> append memory
   |
   +--> normalize jointly
   |
   +--> context vector
~~~

Create trainable key and value memory for each selected attention layer. Allow every real query to read that memory alongside its visible context and optimize the task loss.

### 3. Visual / Diagram

![layer queries → append memory → normalize jointly → context vector](../diagrams/27_prefix_tuning.svg)

### 4. The Math (Normal Form & Core Equations)

| Symbol | Meaning and shape |
|---|---|
| $Q,K,V$ | T by d query key and value rows |
| $K_p,V_p$ | m by d prefix rows |
| $A_p,A_x$ | prefix and token weight blocks |
| $M$ | additive mask, zero for allowed keys and negative infinity otherwise |
| $Y$ | T by d attention output |
| $G$ | loss derivative at this output |

$$
[A_p,A_x]=\operatorname{softmax}_{\rm row}\left(Q[K_p;K]^\top/\sqrt d+M\right)\tag{1}
$$

For each query normalize across all allowed keys together, applying the causal mask to ordinary future positions. Splitting the value product by row blocks gives

$$
Y=[A_p,A_x][V_p;V]=A_pV_p+A_xV\tag{2}
$$

If $G$ is the output derivative, the direct gradient in $V_p$ is $A_p^\top G$. Prefix keys also change the normalizer, so even a zero prefix value can affect the answer.

#### Worked example

Use **Joint attention** as the left matrix and **Prefix and tokens** as the right. Predict the shape of **Contexts** and compute the top-left entry.

![Joint attention times Prefix and tokens gives Contexts](../diagrams/matrix/27_prefix_tuning.svg)

$$
\begin{bmatrix}1/5&4/5&0\\1/2&1/5&3/10\end{bmatrix}\quad\times\quad\begin{bmatrix}10\\0\\2\end{bmatrix}=\begin{bmatrix}2\\28/5\end{bmatrix}\tag{3}
$$

The first entry is $(1/5)(10) + (4/5)(0) + (0)(2)=2$. The first column attends to prefix value ten. Its contributions are two and five before adding the token values.

### 5. Key Hyperparameters & Trade-offs

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Prefix length | extra memory | weak steering | token dilution |

**Strength.** Memory can target individual layers.

**Assumptions and limitations.** Reserve positions and mask ordinary future keys correctly.

**Time and space.** Direct prefixes need $2md$ values per layer and $O(Tmd)$ additional attention work.

### 6. Practical Checks & Companion Notebook

**Experiment.** Increase the number of tied prefix logits. Compare joint softmax with the analytic mass for four visible tokens.

**Sanity check.** At four prefix rows the mass should split equally.

[Open the problem set](../notebooks/27_prefix_tuning.ipynb)

### 7. Interview / Exam One-Liners & Connections

**What if all logits coincide?**

<details>
<summary>Worked answer</summary>

For $m$ prefix rows and $T$ visible tokens the total prefix weight is $m/(m+T)$. It shrinks for longer visible sequences.

</details>

**Related topics.** [Prompt Tuning](../notes/26_prompt_tuning.md) · [Long Context Handling](../notes/35_long_context.md)

Further reading · [Prefix-Tuning](https://arxiv.org/abs/2101.00190)
