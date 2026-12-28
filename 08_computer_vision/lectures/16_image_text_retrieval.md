# 08.1p · Image–Text Retrieval

[Module](../README.md) · [Notation](../REVISION.md#notation) · [Note](../notes/16_image_text_retrieval.md) · [Lecture](../lectures/16_image_text_retrieval.md) · [Notebook](../notebooks/16_image_text_retrieval.ipynb)

**Syllabus coverage.** Image-Text Retrieval

## 1. How does an image find its matching caption in a large library?

A dual encoder maps images and text to comparable vectors. Search ranks text for a given image or images for a given text. Correct matches need not all lie on a single diagonal.

![Image query → Compare three captions → Highest score first](../diagrams/16_image_text_retrieval.svg)

Normalize each embedding, calculate all pairwise similarities and rank candidates separately for each query. Check that the scoring key allows every legitimate caption for the same photograph.

## 2. From the model to the equation

| Symbol | Meaning and shape |
|---|---|
| $U$ | n by d unit image rows |
| $V$ | m by d unit text rows |
| $S$ | n by m similarities |
| $G_i$ | relevant texts for image i |
| $R_i(k)$ | top k indices |
| $u_i,v_j$ | one image and one caption vector written as columns |
| $k$ | retrieval depth |

$$
S=UV^\top,\qquad \|u_i-v_j\|_2^2=2-2S_{ij}\tag{1}
$$

Expand $\|u_i-v_j\|^2=\|u_i\|^2+\|v_j\|^2-2u_i^\top v_j$. Because both norms equal one, largest cosine and smallest Euclidean distance yield the same ranking. Use rows for image-to-text and columns for the reverse. A common image–text benchmark reports the fraction of queries with a hit.

$$
\operatorname{Recall@}k=\frac1n\sum_{i=1}^n\mathbf1[R_i(k)\cap G_i\ne\emptyset]\tag{2}
$$

This hit convention differs from the fraction of all relevant items retrieved per query. During training raise the similarity of annotated matches against competing items. During evaluation group all valid captions and report both search directions.

## 3. A worked example

Use **Image rows** as the left matrix and **Text transpose** as the right. Predict the shape of **Cosines** and compute the top-left entry.

![Image rows times Text transpose gives Cosines](../diagrams/matrix/16_image_text_retrieval.svg)

$$
\begin{bmatrix}1&0\\0&1\end{bmatrix}\quad\times\quad\begin{bmatrix}4/5&0&1\\3/5&1&0\end{bmatrix}=\begin{bmatrix}4/5&0&1\\3/5&1&0\end{bmatrix}\tag{3}
$$

The first entry is $(1)(4/5) + (0)(3/5)=4/5$. Image one ranks caption three first, followed by one and two. Image two ranks caption two first. The first caption can still be a correct match even when ranked second.

## 4. Does a positive temperature change top-k retrieval?

Dividing scores by the same positive number preserves their order. It can change the normalized probabilities while keeping that ranking. Equal scores stay tied, with a uniform distribution if all scores coincide.

### How much does a second correct caption change the reported metric?

For a query with two correct captions ranked first and fourth, the top-two hit indicator is one, but the fraction of relevant captions retrieved is $1/2$. Report which definition is used before comparing systems.

## 5. Modeling choices and cost

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Retrieval depth k | returned candidates | missing alternatives | more irrelevant results |

**Strength.** Candidate embeddings can be cached.

**Assumptions and limitations.** Single-caption scoring can penalize legitimate paraphrases. Separate images before splitting captions.

**Time and space.** Exact scoring takes $O(nmd)$ work and $O(nm)$ score memory unless streamed.

## 6. Experiment

Evaluate top-k hits with one caption per image and with all valid captions.

<details>
<summary>Interpret the diagnostic</summary>

Additional correct annotations can raise the measured hit rate without changing a single score.

</details>

## 7. Problem set

1. Does a positive temperature change top-k retrieval?
2. Use **Image rows** as the left matrix and **Text transpose** as the right. Predict the shape of **Cosines** and compute the top-left entry.
3. Evaluate top-k hits with one caption per image and with all valid captions.

[Open the problem set](../notebooks/16_image_text_retrieval.ipynb) · [Contrastive Vision](../notes/20_contrastive_vision.md) · [Grounding DINO and OWL-ViT](../notes/27_open_vocabulary_detection.md)

Further reading · [CLIP](https://arxiv.org/abs/2103.00020)
