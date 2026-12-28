# 08.2j · Grounding DINO and OWL-ViT

[Module](../README.md) · [Notation](../REVISION.md#notation) · [Note](../notes/27_open_vocabulary_detection.md) · [Lecture](../lectures/27_open_vocabulary_detection.md) · [Notebook](../notebooks/27_open_vocabulary_detection.ipynb)

**Syllabus coverage.** Grounding DINO & OWL-ViT

## 1. How can a detector look for a category named only at inference?

Open-vocabulary detection compares localized features with text. A query such as “red backpack” must be associated with the correct box even when several objects share the same category.

![Regions and text → Phrase scores per region → Select matching region](../diagrams/27_open_vocabulary_detection.svg)

Use names or phrases as classifier inputs. Compare them with localized image features and keep the box coordinates attached to each score. Verify that the chosen region satisfies all descriptive attributes.

## 2. From the model to the equation

| Symbol | Meaning and shape |
|---|---|
| $R$ | n by d unit region rows |
| $T$ | k by d unit phrase rows |
| $\tau$ | positive temperature |
| $S$ | pair logits |
| $Y$ | binary pair labels |
| $B_i$ | predicted box |
| $P$ | region–phrase confidence estimates |
| $\mathcal M,B_i^*$ | set of positive matches and corresponding true boxes |
| $\lambda$ | overlap loss coefficient |

$$
S=RT^\top/\tau,\qquad P=\sigma(S)\tag{1}
$$

Each entry measures the compatibility of one candidate region and one phrase. A simplified independent matching loss permits several phrases to describe one region. For a binary target $y$ and score $s$, substituting $p=\sigma(s)$ into $-y\log p-(1-y)\log(1-p)$ gives $\log(1+e^s)-ys$. Average over the $nk$ pairs. Let $\mathcal M$ index matched regions, counting each region once for the overlap penalty against its target $B_i^*$.

$$
L=\frac1{nk}\sum_{ij}[\log(1+e^{S_{ij}})-Y_{ij}S_{ij}]+\frac{\lambda}{|\mathcal M|}\sum_{i\in\mathcal M}(1-\operatorname{IoU}(B_i,B_i^*))\tag{2}
$$

Omit the second term for empty matches. Weight $\lambda$ trades localization against phrase assignment. OWL-ViT uses image tokens for detection with text-derived classifiers. Grounding DINO fuses language and image features, uses language-guided query selection and grounds phrases at token level. Treat the loss here as a comparison model.

## 3. A worked example

Use **Region rows** as the left matrix and **Phrase transpose** as the right. Predict the shape of **Compatibility** and compute the top-left entry.

![Region rows times Phrase transpose gives Compatibility](../diagrams/matrix/27_open_vocabulary_detection.svg)

$$
\begin{bmatrix}1&0\\0&1\\4/5&3/5\end{bmatrix}\quad\times\quad\begin{bmatrix}1&0\\0&1\end{bmatrix}=\begin{bmatrix}1&0\\0&1\\4/5&3/5\end{bmatrix}\tag{3}
$$

The first entry is $(1)(1) + (0)(0)=1$. Region three has scores 0.8 and 0.6 and can plausibly match both queries. These are similarities before temperature scaling, not calibrated probabilities.

## 4. What does a global image embedding lose?

Swapping two region positions leaves their average unchanged. A global vector can indicate a backpack is present yet fail to specify which side of the image contains it.

### Which phrase mixture aligns exactly with the third region?

The unit row $(0.8,0.6)$ has direction $\arctan(0.6/0.8)\approx36.87^\circ$. A query pointing there gives the third region cosine one, exceeding the pure first and second scores of 0.8 and 0.6.

## 5. Modeling choices and cost

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Score threshold | accepted region pairs | spurious matches | missed uncommon names |

**Strength.** Text provides flexible category specifications.

**Assumptions and limitations.** Prompt wording and nearby objects can cause misgrounding. Hold out categories for open-vocabulary evaluation.

**Time and space.** All pair scores cost $O(nkd)$ and $O(nk)$ space after encoding.

## 6. Experiment

Rotate a text query from the first concept to the second and inspect which region wins.

<details>
<summary>Interpret the diagnostic</summary>

An intermediate query can prefer the mixed region over either pure region. Check the endpoints explicitly.

</details>

## 7. Problem set

1. What does a global image embedding lose?
2. Use **Region rows** as the left matrix and **Phrase transpose** as the right. Predict the shape of **Compatibility** and compute the top-left entry.
3. Rotate a text query from the first concept to the second and inspect which region wins.

[Open the problem set](../notebooks/27_open_vocabulary_detection.ipynb) · [Object Detection in 2D and 3D](../notes/03_object_detection.md) · [Contrastive Vision](../notes/20_contrastive_vision.md)

Further reading · [Grounding DINO](https://arxiv.org/abs/2303.05499) · [OWL-ViT](https://arxiv.org/abs/2205.06230)
