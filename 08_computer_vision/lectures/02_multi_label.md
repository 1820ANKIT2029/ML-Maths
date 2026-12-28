# 08.1b · Multi-Label Image Classification

[Module](../README.md) · [Notation](../REVISION.md#notation) · [Note](../notes/02_multi_label.md) · [Lecture](../lectures/02_multi_label.md) · [Notebook](../notebooks/02_multi_label.ipynb)

**Syllabus coverage.** Multi-Label Classification

## 1. Can an image contain both a bicycle and a person?

Multi-label classification predicts which categories occur anywhere in a scene. Separate binary scores allow several labels at once, including none of the tracked categories.

![Objects can coexist → Independent label scores → Two exceed the cutoff](../diagrams/02_multi_label.svg)

Build one target bit for each possible object category. Train all known labels together and decide separately which predicted scores are strong enough to report.

## 2. From the model to the equation

| Symbol | Meaning and shape |
|---|---|
| $X$ | n by d pooled image features |
| $W$ | d by K label weights |
| $Y$ | n by K binary targets |
| $Z,P$ | logits and probabilities |
| $\tau_j$ | decision threshold for label j |
| $L$ | binary cross entropy summed over labels and averaged over images |
| $\hat Y$ | n by K thresholded label indicators |

$$
Z=XW,\qquad P_{ij}=\sigma(Z_{ij}),\qquad \hat Y_{ij}=\mathbf1[P_{ij}\ge\tau_j]\tag{1}
$$

For each label the Bernoulli negative log likelihood is $-y\log p-(1-y)\log(1-p)$. Substitute $p=1/(1+e^{-z})$ to obtain a softplus minus $yz$. The derivative of $\log(1+e^z)-yz$ is $e^z/(1+e^z)-y=p-y$. Since $\partial Z_{ij}/\partial W_{aj}=X_{ia}$, sum $X_{ia}(P_{ij}-Y_{ij})$ over $i$ and divide by $n$.

$$
L=\frac1n\sum_{ij}[\log(1+e^{Z_{ij}})-Y_{ij}Z_{ij}],\qquad \nabla_W L=X^\top(P-Y)/n\tag{2}
$$

This averages over images and sums over labels. The gradient shares visual features across labels while the likelihood factorizes conditional on those features. Tune thresholds on validation images and inspect precision and recall for rare classes.

## 3. A worked example

Use **Image features** as the left matrix and **Label weights** as the right. Predict the shape of **Logits** and compute the top-left entry.

![Image features times Label weights gives Logits](../diagrams/matrix/02_multi_label.svg)

$$
\begin{bmatrix}1&0\\1&1\end{bmatrix}\quad\times\quad\begin{bmatrix}2&-1\\0&3\end{bmatrix}=\begin{bmatrix}2&-1\\2&2\end{bmatrix}\tag{3}
$$

The first entry is $(1)(2) + (0)(0)=2$. Image two has scores $(2,2)$. Both probabilities exceed 0.88. At a threshold of 0.5 both labels survive.

## 4. Why can micro F1 hide rare-class failure?

For counts $(TP,FP,FN)$ equal to $(99,0,0)$ and $(0,0,1)$, pooled F1 is $198/199$ while the mean of the two class F1 scores is 0.5.

### Can independent probabilities sum above one?

For probabilities 0.9 and 0.8 the expected count of positive labels is $0.9+0.8=1.7$. Linearity of expectation makes this true even when the label events are dependent. Under independence the probability of at least one label is $1-(1-0.9)(1-0.8)=0.98$. With unknown dependence we also need the intersection probability to evaluate the union.

## 5. Modeling choices and cost

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Threshold | required probability | extra labels | missed objects |

**Strength.** Handles co-occurring categories directly.

**Assumptions and limitations.** Unannotated objects are not necessarily negative. Apply a supervision mask when labels are missing.

**Time and space.** The dense head costs $O(ndK)$ work and $O(nK+dK)$ probability and weight storage.

## 6. Experiment

Sweep a cutoff on a small validation set. Compare micro F1 with macro F1 across two labels.

<details>
<summary>Interpret the diagnostic</summary>

A cutoff can remove all true positives for the rare class. Inspect the confusion counts alongside the averages.

</details>

## 7. Problem set

1. Why can micro F1 hide rare-class failure?
2. Use **Image features** as the left matrix and **Label weights** as the right. Predict the shape of **Logits** and compute the top-left entry.
3. Sweep a cutoff on a small validation set. Compare micro F1 with macro F1 across two labels.

[Open the problem set](../notebooks/02_multi_label.ipynb) · [Image Classification](../notes/01_image_classification.md) · [Instance Segmentation](../notes/05_instance_segmentation.md)

Further reading · [Asymmetric loss](https://arxiv.org/abs/2009.14119)
