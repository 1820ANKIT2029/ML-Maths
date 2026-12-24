# 07.3h · Prompt Tuning

[Module](../README.md) · [Notation](../REVISION.md#notation) · [Note](../notes/26_prompt_tuning.md) · [Lecture](../lectures/26_prompt_tuning.md) · [Notebook](../notebooks/26_prompt_tuning.ipynb)

**Syllabus coverage.** Prompt Tuning

## 1. How can a frozen language model learn a task from continuous input vectors?

Prompt tuning prepends adjustable vectors to ordinary token embeddings. They supply context to the frozen network and need not coincide with vocabulary entries.

![trainable rows → prepend to input → frozen model → update prompt](../diagrams/26_prompt_tuning.svg)

Initialize a short continuous prompt and prepend it to every task example. Compute loss on the answers, keep the language model fixed and use its input gradients to change only the prompt.

## 2. From the model to the equation

| Symbol | Meaning and shape |
|---|---|
| $P$ | m by d prompt rows |
| $X$ | T by d tokens |
| $H$ | combined input |
| $S$ | m by (m + T) row selector |
| $G$ | input derivative |
| $L$ | task loss |
| $\eta$ | step size |
| $P^+$ | updated prompt |

$$
H=\begin{bmatrix}P\\X\end{bmatrix},\qquad P=SH\tag{1}
$$

Freeze the model and compute a loss on task outputs. A prompt perturbation changes the combined input by $S^\top dP$. Pair this with $G=\nabla_H L$ to recover the prompt gradient.

$$
dL=\langle G,S^\top dP\rangle_F=\langle SG,dP\rangle_F,\qquad P^+=P-\eta SG\tag{2}
$$

The positive learning rate $\eta$ applies only to the selected rows. Gradients still travel through the frozen network. Prompt positions consume input capacity and normally have no target labels.

## 3. A worked example

Use **Prompt selector** as the left matrix and **Input gradients** as the right. Predict the shape of **Prompt gradient** and compute the top-left entry.

![Prompt selector times Input gradients gives Prompt gradient](../diagrams/matrix/26_prompt_tuning.svg)

$$
\begin{bmatrix}1&0&0\end{bmatrix}\quad\times\quad\begin{bmatrix}2&-1\\0&3\\1&1\end{bmatrix}=\begin{bmatrix}2&-1\end{bmatrix}\tag{3}
$$

The first entry is $(1)(2) + (0)(0) + (0)(1)=2$. Only the first row changes. With rate 0.1 the prompt increment is $(-0.2,0.1)$.

## 4. Can a prompt help if its positions are invisible?

If every path from prompt rows to supervised outputs is masked, their partial derivatives vanish and gradient descent cannot update them.

### How much context does the prompt consume?

For a combined limit of 1024 positions, a 32-position prompt and a reserved 128-token answer leave $1024-32-128=864$ content tokens. Longer prompts can remove relevant evidence before prediction.

## 5. Modeling choices and cost

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Prompt length | trainable rows | little capacity | lost context budget |

**Strength.** Only a small parameter table is stored per task.

**Assumptions and limitations.** Permit gradients through the frozen computation. Caching detached input states can block learning.

**Time and space.** Storage is $O(md)$ prompt weights. Full attention uses $O((T+m)^2d)$ work per head.

## 6. Experiment

Fit one prompt row in a frozen linear readout and compare visible and masked prompts.

<details>
<summary>Interpret the diagnostic</summary>

The masked loss is constant because its derivative is zero.

</details>

## 7. Problem set

1. Can a prompt help if its positions are invisible?
2. Use **Prompt selector** as the left matrix and **Input gradients** as the right. Predict the shape of **Prompt gradient** and compute the top-left entry.
3. Fit one prompt row in a frozen linear readout and compare visible and masked prompts.

[Open the problem set](../notebooks/26_prompt_tuning.ipynb) · [Prefix Tuning](../notes/27_prefix_tuning.md) · [In-Context Learning](../notes/28_in_context_learning.md)

Further reading · [The Power of Scale for Parameter-Efficient Prompt Tuning](https://arxiv.org/abs/2104.08691)
