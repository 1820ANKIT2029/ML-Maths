# 08.1q · Image Captioning

[Module](../README.md) · [Notation](../REVISION.md#notation) · [Note](../notes/17_image_captioning.md) · [Lecture](../lectures/17_image_captioning.md) · [Notebook](../notebooks/17_image_captioning.ipynb)

**Syllabus coverage.** Image Captioning

## 1. How does a visual representation become a sentence of variable length?

Captioning predicts words conditioned on an image and the words already produced. The same image can have several accurate captions. Each step can attend to different visual details.

![Visual evidence → First word attends here → Next word changes focus](../diagrams/17_image_captioning.svg)

Encode visual regions once. At each word, use the prefix to read a fresh context, score possible continuations and stop when the end token is generated.

## 2. From the model to the equation

| Symbol | Meaning and shape |
|---|---|
| $V$ | n by d image values |
| $A$ | T by n region weights |
| $H$ | T by h decoder states |
| $W$ | (d + h) by K vocabulary map |
| $Y$ | T by K shifted targets |
| $C$ | T by d attended visual features |
| $I,y_t$ | conditioning image and target token at position t |
| $L$ | mean next-token log loss |

$$
C=AV,\qquad P=\operatorname{softmax}_{\rm row}([C,H]W)\tag{1}
$$

The decoder uses only earlier words to build each prefix state. For image $I$ and caption tokens $y_t$ ending with a stop symbol, the chain rule factors the conditional likelihood into next-token probabilities.

$$
p(y\mid I)=\prod_{t=1}^T p(y_t\mid y_{<t},I),\qquad L=-\langle Y,\log P\rangle_F/T\tag{2}
$$

Taking the negative logarithm turns the product into $\sum_t-\log P_{t,y_t}$. With one-hot rows $Y_{t:}$ each term is $-\sum_k Y_{tk}\log P_{tk}$. Dividing by $T$ averages over the tokens including the stop symbol. Teacher forcing supplies reference prefixes during training. At inference generate from the model's own prefix and stop at the end symbol or a length limit. Evaluate entity correctness and missing objects alongside overlap with references.

## 3. A worked example

Use **Word attention** as the left matrix and **Region features** as the right. Predict the shape of **Word contexts** and compute the top-left entry.

![Word attention times Region features gives Word contexts](../diagrams/matrix/17_image_captioning.svg)

$$
\begin{bmatrix}9/10&1/10\\1/5&4/5\end{bmatrix}\quad\times\quad\begin{bmatrix}2&0\\0&1\end{bmatrix}=\begin{bmatrix}9/5&1/10\\2/5&4/5\end{bmatrix}\tag{3}
$$

The first entry is $(9/10)(2) + (1/10)(0)=9/5$. The contexts are $(1.8,0.1)$ and $(0.4,0.8)$. The first word can emphasize the subject while the second reads an attribute from another region.

## 4. How can we detect a language-only shortcut?

Keep prefixes fixed and shuffle the paired images. If the loss hardly changes across many examples, inspect whether visual features contribute to the observed predictions.

### Why does the end token need a training target?

Two models might both assign probability 0.8 to “dog” after “a”. If their probabilities of stopping after “a dog” are 0.9 and 0.1, their conditional probabilities for the completed suffix are 0.72 and 0.08. Ignoring termination makes these unequal captions appear identical.

## 5. Modeling choices and cost

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Length limit | maximum generated words | truncated descriptions | repetition |

**Strength.** Each word can draw on visual evidence.

**Assumptions and limitations.** Reference wording varies. Inspect whether captions change appropriately when a region disappears.

**Time and space.** Cross-attention mixing uses $O(Tnd)$ work and $O(Tn)$ explicit weights, excluding vocabulary projection.

## 6. Experiment

Move from matched region values to swapped ones with fixed prefix attention. Compare the loss assigned to two target words.

<details>
<summary>Interpret the diagnostic</summary>

The correct pairing should have lower loss in this two-word example.

</details>

## 7. Problem set

1. How can we detect a language-only shortcut?
2. Use **Word attention** as the left matrix and **Region features** as the right. Predict the shape of **Word contexts** and compute the top-left entry.
3. Move from matched region values to swapped ones with fixed prefix attention. Compare the loss assigned to two target words.

[Open the problem set](../notebooks/17_image_captioning.ipynb) · [Visual Question Answering](../notes/15_visual_question_answering.md) · [Multimodal Vision–Language Models](../notes/25_vision_language_models.md)

Further reading · [Show and Tell](https://arxiv.org/abs/1411.4555)
