# 07.3c · Fine-Tuning

[Module](../README.md) · [Notation](../REVISION.md#notation) · [Note](../notes/21_fine_tuning.md) · [Lecture](../lectures/21_fine_tuning.md) · [Notebook](../notebooks/21_fine_tuning.ipynb)

**Syllabus coverage.** Fine-tuning

## 1. When should a pretrained encoder change for a new task?

Fine-tuning starts from features learned on a larger corpus. A frozen classifier learns a decision boundary. Updating the encoder can also reorganize examples that overlap in the original representation.

![pretrained encoder → task features → class head → update chosen layers](../diagrams/21_fine_tuning.svg)

Split independent examples, train a new task head and record a frozen baseline. Unfreeze selected layers, compare validation performance and keep a separate final test split.

## 2. From the model to the equation

| Symbol | Meaning and shape |
|---|---|
| $H$ | n by d encoder outputs |
| $W$ | d by K classifier |
| $Y$ | one-hot labels |
| $\theta$ | encoder parameters |
| $P$ | class probabilities |
| $X$ | batch of n inputs |
| $D$ | n by K logit gradient |
| $L$ | mean classification loss |

$$
H=f_\theta(X),\quad P=\operatorname{softmax}_{\rm row}(HW),\qquad L=-\langle Y,\log P\rangle_F/n\tag{1}
$$

Let $D=(P-Y)/n$. Perturbing the scores gives $dH\,W+H\,dW$. Matching coefficients of the two variations gives separate gradients for the head and features.

$$
\nabla_W L=H^\top D,\qquad \nabla_H L=DW^\top\tag{2}
$$

Backpropagate the second matrix through the encoder when unfrozen. A smaller encoder learning rate can preserve useful features. Select checkpoints using validation examples from distinct source documents.

## 3. A worked example

Use **Features** as the left matrix and **Class weights** as the right. Predict the shape of **Logits** and compute the top-left entry.

![Features times Class weights gives Logits](../diagrams/matrix/21_fine_tuning.svg)

$$
\begin{bmatrix}1&0\\0&1\\1&1\end{bmatrix}\quad\times\quad\begin{bmatrix}1&-1\\-1&1\end{bmatrix}=\begin{bmatrix}1&-1\\-1&1\\0&0\end{bmatrix}\tag{3}
$$

The first entry is $(1)(1) + (0)(-1)=1$. The final example has equal scores. A better representation may separate it from both pure examples.

## 4. Why can a zero classifier delay adaptation?

If $W=0$, then $DW^\top=0$ on the first step. The head gradient can still be nonzero.

### How can training drift be penalized?

Let $\theta_0$ be the pretrained vector. Adding $\rho\|\theta-\theta_0\|^2/2$ contributes gradient $\rho(\theta-\theta_0)$. At initialization it vanishes. Later it pulls the weights toward their starting point instead of toward zero.

## 5. Modeling choices and cost

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Encoder rate | pretrained weight movement | underadaptation | forgetting |

**Strength.** Pretraining can lower labeled data needs.

**Assumptions and limitations.** Near duplicates across partitions inflate transfer scores.

**Time and space.** A head costs $O(ndK)$ work and $O(dK)$ weights. Full tuning also stores encoder gradients.

## 6. Experiment

Train a linear head over fixed features with two learning rates. Track validation log loss on new feature rows.

<details>
<summary>Interpret the diagnostic</summary>

Check the validation curve before selecting a rate. This isolates the frozen-encoder baseline.

</details>

## 7. Problem set

1. Why can a zero classifier delay adaptation?
2. Use **Features** as the left matrix and **Class weights** as the right. Predict the shape of **Logits** and compute the top-left entry.
3. Train a linear head over fixed features with two learning rates. Track validation log loss on new feature rows.

[Open the problem set](../notebooks/21_fine_tuning.ipynb) · [LoRA, QLoRA and Adapters](../notes/25_lora.md) · [Instruction Tuning](../notes/29_instruction_tuning.md)

Further reading · [Universal Language Model Fine-tuning for Text Classification](https://arxiv.org/abs/1801.06146)
