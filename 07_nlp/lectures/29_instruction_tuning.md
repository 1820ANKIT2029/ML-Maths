# 07.3k · Instruction Tuning

[Module](../README.md) · [Notation](../REVISION.md#notation) · [Note](../notes/29_instruction_tuning.md) · [Lecture](../lectures/29_instruction_tuning.md) · [Notebook](../notebooks/29_instruction_tuning.ipynb)

**Syllabus coverage.** Instruction Tuning

## 1. How does a language model learn to follow varied task descriptions?

Instruction tuning trains on requests paired with desired answers. A response-only objective gives direct credit to the answer tokens while the preceding instruction still provides context.

![format example → shift labels → mask prompt loss → update weights](../diagrams/29_instruction_tuning.svg)

Use consistent role separators. Mark the exact answer-token locations after shifting labels, include the desired end marker and normalize the loss by supervised positions.

## 2. From the model to the equation

| Symbol | Meaning and shape |
|---|---|
| $Z$ | T by V prediction logits |
| $Y$ | T by V shifted labels |
| $m$ | T response indicators |
| $P$ | row probabilities |
| $N$ | number of active positions |
| $L$ | response-token average cross entropy |
| $T,V$ | prediction positions and vocabulary size |

$$
P=\operatorname{softmax}_{\rm row}(Z),\quad N=\mathbf1^\top m,\qquad L=-\frac1N\sum_{t,j}m_tY_{tj}\log P_{tj}\tag{1}
$$

The mask labels the token being predicted. Differentiate each row of cross entropy and scale by its share of the active-token total.

$$
\nabla_Z L=\operatorname{diag}(m)(P-Y)/N\tag{2}
$$

A zero row removes that direct target. It does not prevent attention to the instruction. An alternative full-sequence objective also predicts the prompt and changes the effective token weighting.

## 3. A worked example

Use **Response mask** as the left matrix and **Token losses** as the right. Predict the shape of **Mean answer loss** and compute the top-left entry.

![Response mask times Token losses gives Mean answer loss](../diagrams/matrix/29_instruction_tuning.svg)

$$
\begin{bmatrix}0&1/2&1/2\end{bmatrix}\quad\times\quad\begin{bmatrix}4\\1\\2\end{bmatrix}=\begin{bmatrix}3/2\end{bmatrix}\tag{3}
$$

The first entry is $(0)(4) + (1/2)(1) + (1/2)(2)=3/2$. The response average is 1.5. Including the instruction would give $7/3$, so reported losses need their masking policy.

## 4. Do long answers count more?

A global token mean assigns ten times as much mass to a ten-token answer as to a one-token answer. Averaging per-response means gives each example equal weight.

### What happens when a batch has no answer targets?

If truncation removes all answer positions, $N=0$ and the normalized loss is undefined. Preserve target space during formatting or omit invalid examples. Dividing by a tiny constant cannot restore the missing training signal.

## 5. Modeling choices and cost

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Task sampling weight | examples from one task | task neglected | other skills displaced |

**Strength.** Shared training can transfer across instructions.

**Assumptions and limitations.** Split by source and task template to test generalization. Require a nonempty answer mask.

**Time and space.** For $T$ positions and vocabulary $V$ a dense head loss costs $O(TV)$ time and probability storage.

## 6. Experiment

Vary prompt length with fixed answer losses. Compare full and masked averages.

<details>
<summary>Interpret the diagnostic</summary>

The masked loss stays at 1.5 even as the full average approaches four.

</details>

## 7. Problem set

1. Do long answers count more?
2. Use **Response mask** as the left matrix and **Token losses** as the right. Predict the shape of **Mean answer loss** and compute the top-left entry.
3. Vary prompt length with fixed answer losses. Compare full and masked averages.

[Open the problem set](../notebooks/29_instruction_tuning.ipynb) · [Causal Language Modeling](../notes/20_causal_lm.md) · [Constitutional AI](../notes/30_constitutional_ai.md)

Further reading · [Scaling Instruction-Finetuned Language Models](https://arxiv.org/abs/2210.11416)
