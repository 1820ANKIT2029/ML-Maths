# 07.5n · Grammatical Error Correction

[Module](../README.md) · [Notation](../REVISION.md#notation) · [Note](../notes/58_grammar_correction.md) · [Lecture](../lectures/58_grammar_correction.md) · [Notebook](../notebooks/58_grammar_correction.ipynb)

### 1. The Big Picture (What & Why)

**When should a system leave a sentence unchanged?**

Grammatical error correction (GEC) can predict edits such as KEEP, DELETE, REPLACE or APPEND at each token. A high penalty for unnecessary changes favors precision on already correct text.

### 2. How It Works (Intuition & Algorithm)

~~~text
source tokens
   |
   +--> edit logits
   |
   +--> threshold edits
   |
   +--> reconstruct sentence
~~~

Align source text to a corrected reference and label local changes. Score edits against keeping the original, apply only confident changes and check whether the next round introduces unnecessary edits.

### 3. Visual / Diagram

![source tokens → edit logits → threshold edits → reconstruct sentence](../diagrams/58_grammar_correction.svg)

### 4. The Math (Normal Form & Core Equations)

| Symbol | Meaning and shape |
|---|---|
| $H$ | T by d token rows |
| $W$ | d by K edit weights |
| $P$ | edit probabilities |
| $Y$ | one-hot edit labels |
| $c_f,c_m$ | false edit and missed edit costs |
| $p$ | probability that the proposed correction is warranted |
| $L$ | average tag loss |

$$
P=\operatorname{softmax}_{\rm row}(HW),\qquad L=-\langle Y,\log P\rangle_F/T\tag{1}
$$

Consider a binary choice with one proposed correction. Let $p$ be its calibrated probability of being necessary and correct. Editing costs $c_f(1-p)$ in expectation. Keeping costs $c_mp$. Compare the two.

$$
c_f(1-p)<c_mp\iff p>\frac{c_f}{c_f+c_m}\tag{2}
$$

This threshold assumes positive costs and only two outcomes. GECToR predicts edit tags and can apply several rounds. For multiple valid rewrites, inspect false positives alongside reference-based evaluation.

#### Worked example

Use **Token rows** as the left matrix and **Keep and replace** as the right. Predict the shape of **Edit logits** and compute the top-left entry.

![Token rows times Keep and replace gives Edit logits](../diagrams/matrix/58_grammar_correction.svg)

$$
\begin{bmatrix}1&0\\0&1\\1&0\end{bmatrix}\quad\times\quad\begin{bmatrix}3&0\\0&2\end{bmatrix}=\begin{bmatrix}3&0\\0&2\\3&0\end{bmatrix}\tag{3}
$$

The first entry is $(1)(3) + (0)(0)=3$. Only the middle token favors replacement. In “she go home” it can receive a go-to-goes replacement tag.

### 5. Key Hyperparameters & Trade-offs

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Edit threshold | willingness to change | overcorrection | missed errors |

**Strength.** Edit tags preserve unchanged source spans.

**Assumptions and limitations.** Multiple edits can interact. Validate on both clean and errorful sentences.

**Time and space.** Dense tagging costs $O(TdK)$ work and $O(TK)$ output storage per round.

### 6. Practical Checks & Companion Notebook

**Experiment.** Plot both expected costs and compare the exact crossing with the threshold formula.

**Sanity check.** At probability 0.8 both choices cost 0.8.

[Open the problem set](../notebooks/58_grammar_correction.ipynb)

### 7. Interview / Exam One-Liners & Connections

**What changes when a false edit costs four times a miss?**

<details>
<summary>Worked answer</summary>

Set $c_f=4,c_m=1$. The decision threshold is 0.8. A correction with probability 0.7 is withheld.

</details>

**Related topics.** [Named Entity Recognition](../notes/05_ner.md) · [Neural Machine Translation](../notes/45_translation.md)

Further reading · [GECToR](https://arxiv.org/abs/2005.12592)
