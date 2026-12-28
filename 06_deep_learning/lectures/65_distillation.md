# 06.9g · Knowledge Distillation

[Module](../README.md) · [Notation](../REVISION.md#notation) · [Study note](../notes/65_distillation.md) · [Full lecture](../lectures/65_distillation.md) · [Problem set](../notebooks/65_distillation.ipynb)

**Syllabus coverage.** Knowledge Distillation

## 1. What can a student learn beyond the correct label?

A teacher may assign the next highest probability to a visually similar class. A one-hot target contains no information about this similarity.

Knowledge distillation trains a smaller network to match soft predictions from a teacher while optionally retaining the original labels.

![teacher scores → soften distributions → match student → deploy student](../diagrams/65_distillation.svg)

## 2. Mathematical formulation

Freeze the teacher, soften both distributions using the same temperature and train the student on a weighted combination of hard and soft feedback.

| Symbol | Meaning and shape |
|---|---|
| $Z_t,Z_s$ | teacher and student logits |
| $T$ | temperature |
| $p_t,p_s$ | softened probabilities |
| $\alpha$ | distillation weight |
| $L_{\rm hard}$ | ordinary cross entropy with true labels |

$$
p_j=\operatorname{softmax}(Z_j/T),\qquad j\in\{t,s\}\tag{1}
$$

For each example combine ordinary student label loss at temperature one with a divergence measured at the shared temperature. Hold teacher outputs fixed.

$$
L=(1-\alpha)L_{\rm hard}+\alpha T^2\operatorname{KL}(p_t\Vert p_s)\tag{2}
$$

Drop the constant teacher entropy. The remaining cross entropy is $\log\sum_i e^{Z_{s,i}/T}-p_t^\top Z_s/T$, so the softened divergence gradient in student logits is $(p_s-p_t)/T$. At high temperature the probabilities themselves differ by order $1/T$ for fixed logits. Multiplying by $T^2$ compensates for this shrinkage.

**Key assumptions.** Teacher and student need aligned class meanings and the same positive temperature for the soft term. Keep the teacher fixed.

## 3. A worked example

Find entry $(1,1)$ of **Weighted cost** by pairing the first row of **Soft teacher** with the first column of **Student costs**. Predict the output shape first.

![Soft teacher times Student costs gives Weighted cost.](../diagrams/matrix/65_distillation.svg)

$$
\begin{bmatrix}7/10&1/5&1/10\end{bmatrix}\quad\times\quad\begin{bmatrix}1\\2\\4\end{bmatrix}=\begin{bmatrix}3/2\end{bmatrix}\tag{3}
$$

The first entry is $(7/10)(1) + (1/5)(2) + (1/10)(4)=3/2$. Illustrative class costs average to 1.5. When each cost is negative log student probability this dot product is the soft-target cross entropy.

## 4. Why do identical class rankings not imply zero distillation loss?

KL compares all probabilities. Scores $(2,0)$ and $(1,0)$ rank identically yet yield different softmax distributions. Adding a common scalar to every logit leaves the distribution unchanged.

### Why multiply by temperature squared?

Differentiate the softened divergence with respect to student logits $z_s$ while holding the teacher fixed. Write $\bar z$ for the average logit across $K$ classes.

$$
\nabla_{z_s}(T^2D_{\rm KL})=T(p_s-p_t),\qquad p_i\approx\frac1K+\frac{z_i-\bar z}{KT}.\tag{4}
$$

At large $T$, $e^{z_i/T}=1+z_i/T+O(T^{-2})$. The normalizer is $K(1+\bar z/T+O(T^{-2}))$, whose reciprocal is $(1-\bar z/T+O(T^{-2}))/K$. Multiplication yields the centered approximation. One inverse temperature comes from differentiation and another from the shrinking probability difference. Scaling offsets both.

## 5. Design choices and computational cost

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Temperature | teacher softness | near-hard targets | weak class differences |

**Strength.** Transfers teacher structure into a compact model.

**Limitation.** Biases and mistakes may also transfer.

**Time and space.** Training adds a teacher pass or $O(nK)$ cached scores. Inference needs only the student.

## 6. Experiment

Measure gradient norms before and after temperature compensation. Check the scaled gradient by a finite difference.

<details>
<summary>Interpret the result</summary>

The unscaled gradient becomes small at high temperatures. Compensation stabilizes its order of magnitude rather than keeping it exactly constant.

</details>

## 7. Problem set

1. Why do identical class rankings not imply zero distillation loss?
2. Find entry $(1,1)$ of **Weighted cost** by pairing the first row of **Soft teacher** with the first column of **Student costs**. Predict the output shape first.
3. Measure gradient norms before and after temperature compensation. Check the scaled gradient by a finite difference.

[Work through the calculations](../notebooks/65_distillation.ipynb) · [Label Smoothing](../notes/63_label_smoothing.md) · [Encoder-Only Transformers](../notes/36_encoders.md)

Further reading · [Research paper · arXiv 1503.02531](https://arxiv.org/abs/1503.02531)
