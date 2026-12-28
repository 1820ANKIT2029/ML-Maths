# 08.2i · Segment Anything (SAM)

[Module](../README.md) · [Notation](../REVISION.md#notation) · [Note](../notes/26_segment_anything.md) · [Lecture](../lectures/26_segment_anything.md) · [Notebook](../notebooks/26_segment_anything.ipynb)

**Syllabus coverage.** SAM

## 1. What should a model return when one click could mean the whole object or one of its parts?

SAM predicts masks from prompts such as points, boxes or coarse masks. An image encoder can be reused for multiple prompts. A lightweight decoder proposes masks and estimates their quality.

![One positive click → Two compatible masks → A negative click excludes B](../diagrams/26_segment_anything.svg)

Cache the image representation, encode positive and negative prompts and ask the mask decoder for alternatives. Revisit ambiguous boundaries with additional prompts while reusing the image features.

## 2. From the model to the equation

| Symbol | Meaning and shape |
|---|---|
| $F$ | S by d decoded image features |
| $U$ | k by d prompt-dependent mask vectors |
| $Z$ | k by S logits |
| $P$ | mask probabilities |
| $y$ | binary target mask |
| $q$ | predicted mask quality |
| $\hat M_j$ | thresholded candidate mask j |
| $\ell_{\rm mask},\lambda$ | mask supervision loss and quality penalty strength |

$$
Z=UF^\top,\qquad P=\sigma(Z)\tag{1}
$$

Each mask vector acts like a dynamic pixel classifier. For ambiguous prompts the decoder can emit several alternatives. A simplified training objective assigns mask supervision to the best candidate and fits a quality score for each mask.

$$
L=\min_j\ell_{\rm mask}(P_j,y)+\lambda\sum_j(q_j-\operatorname{IoU}(\hat M_j,y))^2\tag{2}
$$

Here $\hat M_j$ is the thresholded mask, $\lambda$ is a quality weight and $\ell_{\rm mask}$ can combine focal and Dice losses. For a nonempty target treat measured IoU as a fixed target. With a unique minimizing mask, only its mask loss contributes to the derivative of the minimum. At a tie the minimum can be nondifferentiable, so specify a branch selection rule. Every quality output still receives the derivative $2\lambda(q_j-\operatorname{IoU}(\hat M_j,y))$. At inference rank with predicted quality and check prompt consistency. A negative click can exclude an unwanted part.

## 3. A worked example

Use **Mask vectors** as the left matrix and **Pixel features transpose** as the right. Predict the shape of **Mask logits** and compute the top-left entry.

![Mask vectors times Pixel features transpose gives Mask logits](../diagrams/matrix/26_segment_anything.svg)

$$
\begin{bmatrix}2&-1\\-1&2\end{bmatrix}\quad\times\quad\begin{bmatrix}1&1&0&0\\0&1&1&0\end{bmatrix}=\begin{bmatrix}2&1&-1&0\\-1&1&2&0\end{bmatrix}\tag{3}
$$

The first entry is $(2)(1) + (-1)(0)=2$. Both candidates include pixel two at a strict positive-logit threshold. Candidate one also selects pixel one, while candidate two selects pixel three. A negative click at pixel three disambiguates them.

## 4. Does the highest-quality proposal always satisfy a new click?

No. If it includes a newly excluded pixel, its previous score refers to an earlier prompt. Recompute or filter the proposals using the new constraint.

### What can be saved by caching the image encoder?

For encoder cost 100 units and prompt-decoder cost five units, ten independent encodings cost $10(100+5)=1050$. Reusing the image features costs $100+10(5)=150$. That is a sevenfold reduction, excluding storage and transfer time.

## 5. Modeling choices and cost

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Mask threshold | included area | background leakage | missing boundaries |

**Strength.** One image embedding supports many interactive refinements.

**Assumptions and limitations.** Estimated IoU can be miscalibrated on a new image domain. Measure correction clicks as well as overlap.

**Time and space.** The final mask product costs $O(kSd)$ with $O(kS)$ logit memory after decoding.

## 6. Experiment

Compare candidate masks against a known target and filter by a positive then a negative click. Track IoU over thresholds.

<details>
<summary>Interpret the diagnostic</summary>

At a zero cutoff only candidate one includes pixel two and excludes pixel three.

</details>

## 7. Problem set

1. Does the highest-quality proposal always satisfy a new click?
2. Use **Mask vectors** as the left matrix and **Pixel features transpose** as the right. Predict the shape of **Mask logits** and compute the top-left entry.
3. Compare candidate masks against a known target and filter by a positive then a negative click. Track IoU over thresholds.

[Open the problem set](../notebooks/26_segment_anything.ipynb) · [Instance Segmentation](../notes/05_instance_segmentation.md) · [Grounding DINO and OWL-ViT](../notes/27_open_vocabulary_detection.md)

Further reading · [Segment Anything](https://arxiv.org/abs/2304.02643)
