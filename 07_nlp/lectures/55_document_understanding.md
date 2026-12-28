# 07.5k · Document Understanding and DocVQA

[Module](../README.md) · [Notation](../REVISION.md#notation) · [Note](../notes/55_document_understanding.md) · [Lecture](../lectures/55_document_understanding.md) · [Notebook](../notebooks/55_document_understanding.ipynb)

**Syllabus coverage.** Document Understanding (DocVQA, LayoutLM)

## 1. Which amount is the invoice total when the same page also lists tax and subtotal?

Document question answering (DocVQA) combines text with visual structure. LayoutLM-style models associate words with page coordinates so a nearby label can distinguish two identical-looking amounts.

![OCR tokens → normalize boxes → combine layout and text → select answer](../diagrams/55_document_understanding.svg)

Read OCR words with their bounding boxes. Transform coordinates consistently with any page resizing, combine text and location, then rank spans using a question representation. Check whether the answer remains tied to the correct field.

## 2. From the model to the equation

| Symbol | Meaning and shape |
|---|---|
| $X$ | T by d word features |
| $B$ | T by 4 normalized boxes |
| $W$ | 4 by d projection |
| $P$ | T by d sequence positions |
| $q$ | question vector |
| $a$ | T field selection probabilities |
| $y$ | one-hot answer field |
| $L$ | field selection log loss |

$$
H=X+BW+P,\qquad a=\operatorname{softmax}(Hq)\tag{1}
$$

For a simplified linear layout model, divide horizontal coordinates by page width and vertical coordinates by page height. LayoutLM uses learned coordinate embeddings and contextualization. With one-hot answer target $y$, expand the gradient through the box projection.

$$
L=-y^\top\log a,\qquad \nabla_W L=B^\top(a-y)q^\top\tag{2}
$$

Each token contributes its coordinates times its answer probability error and question vector. Real answers can span multiple tokens or require image features. Evaluate OCR and document reasoning separately.

## 3. A worked example

Use **Box coordinates** as the left matrix and **Center map** as the right. Predict the shape of **Box centers** and compute the top-left entry.

![Box coordinates times Center map gives Box centers](../diagrams/matrix/55_document_understanding.svg)

$$
\begin{bmatrix}1/10&1/10&3/10&1/5\\1/10&7/10&3/10&4/5\end{bmatrix}\quad\times\quad\begin{bmatrix}1/2&0\\0&1/2\\1/2&0\\0&1/2\end{bmatrix}=\begin{bmatrix}1/5&3/20\\1/5&3/4\end{bmatrix}\tag{3}
$$

The first entry is $(1/10)(1/2) + (1/10)(0) + (3/10)(1/2) + (1/5)(0)=1/5$. Both centers have horizontal coordinate 0.2. Their vertical coordinates 0.15 and 0.75 distinguish top and bottom fields.

## 4. Why normalize coordinates?

Doubling page resolution doubles both raw coordinates and page dimensions. Their ratios stay fixed, so identical layouts remain comparable.

### How can a crop break normalized coordinates?

A point at pixel 600 on a width-1000 page starts at 0.6. Crop 200 pixels from the left and its new coordinate is $(600-200)/800=0.5$. Rescaling the image without updating its annotations moves the implied evidence.

### Follow the box perturbation

For $s=Hq$ and $\mathbf1^\top y=1$, the loss is $\log\sum_i e^{s_i}-y^\top s$. Hold $B,X,P,q$ fixed. Then $ds=B\,dW\,q$ and
$$
dL=(a-y)^\top B\,dW\,q
=\operatorname{tr}\!\left([B^\top(a-y)q^\top]^\top dW\right).
$$
The gradient has one row per box coordinate and one column per hidden feature. The center-distance plot in the notebook illustrates spatial disambiguation with a separate scoring rule.

## 5. Modeling choices and cost

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Coordinate bins | spatial precision | nearby fields collide | sparse position statistics |

**Strength.** Layout resolves ambiguity in repeated templates.

**Assumptions and limitations.** Hold out document templates when testing transfer. Check crop and rotation transforms.

**Time and space.** Box projection costs $O(Td)$ with four coordinates. Full attention adds $O(T^2d)$ work.

## 6. Experiment

Score two visually identical fields using vertical distance to a label. Move the label from top to bottom.

<details>
<summary>Interpret the diagnostic</summary>

The preferred field switches at the midpoint of their centers.

</details>

## 7. Problem set

1. Why normalize coordinates?
2. Use **Box coordinates** as the left matrix and **Center map** as the right. Predict the shape of **Box centers** and compute the top-left entry.
3. Score two visually identical fields using vertical distance to a label. Move the label from top to bottom.

[Open the problem set](../notebooks/55_document_understanding.ipynb) · [Question Answering](../notes/48_question_answering.md) · [Information Extraction](../notes/49_information_extraction.md)

Further reading · [LayoutLM](https://arxiv.org/abs/1912.13318)
