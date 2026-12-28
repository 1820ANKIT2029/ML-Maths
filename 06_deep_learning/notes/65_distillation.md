# 06.9g · Knowledge Distillation

[Module](../README.md) · [Notation](../REVISION.md#notation) · [Study note](../notes/65_distillation.md) · [Full lecture](../lectures/65_distillation.md) · [Problem set](../notebooks/65_distillation.ipynb)

### 1. The Big Picture (What & Why)

**What can a student learn beyond the correct label?**

A teacher may assign the next highest probability to a visually similar class. A one-hot target contains no information about this similarity.

Knowledge distillation trains a smaller network to match soft predictions from a teacher while optionally retaining the original labels.

### 2. How It Works (Intuition & Algorithm)

Freeze the teacher, soften both distributions using the same temperature and train the student on a weighted combination of hard and soft feedback.

~~~text
teacher scores
   |
   +--> soften distributions
   |
   +--> match student
   |
   +--> deploy student
~~~

### 3. Visual / Diagram

![teacher scores → soften distributions → match student → deploy student](../diagrams/65_distillation.svg)

### 4. The Math (Normal Form & Core Equations)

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

#### Worked example

Find entry $(1,1)$ of **Weighted cost** by pairing the first row of **Soft teacher** with the first column of **Student costs**. Predict the output shape first.

![Soft teacher times Student costs gives Weighted cost.](../diagrams/matrix/65_distillation.svg)

$$
\begin{bmatrix}7/10&1/5&1/10\end{bmatrix}\quad\times\quad\begin{bmatrix}1\\2\\4\end{bmatrix}=\begin{bmatrix}3/2\end{bmatrix}\tag{3}
$$

The first entry is $(7/10)(1) + (1/5)(2) + (1/10)(4)=3/2$. Illustrative class costs average to 1.5. When each cost is negative log student probability this dot product is the soft-target cross entropy.

### 5. Key Hyperparameters & Trade-offs

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Temperature | teacher softness | near-hard targets | weak class differences |

**Strength.** Transfers teacher structure into a compact model.

**Limitation.** Biases and mistakes may also transfer.

**Time and space.** Training adds a teacher pass or $O(nK)$ cached scores. Inference needs only the student.

### 6. Practical Checks & Companion Notebook

**Experiment.** Measure gradient norms before and after temperature compensation. Check the scaled gradient by a finite difference.

**Sanity check.** The unscaled gradient becomes small at high temperatures. Compensation stabilizes its order of magnitude rather than keeping it exactly constant.

[Open the problem set](../notebooks/65_distillation.ipynb)

### 7. Interview / Exam One-Liners & Connections

**Self-test.** Why do identical class rankings not imply zero distillation loss?

<details>
<summary>Worked argument</summary>

KL compares all probabilities. Scores $(2,0)$ and $(1,0)$ rank identically yet yield different softmax distributions. Adding a common scalar to every logit leaves the distribution unchanged.

</details>

**Related topics.** [Label Smoothing](../notes/63_label_smoothing.md) · [Encoder-Only Transformers](../notes/36_encoders.md)
