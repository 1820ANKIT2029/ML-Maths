# 06.2m · Evaluation Metrics

[Module](../README.md) · [Notation](../REVISION.md#notation) · [Study note](../notes/23_vision_metrics.md) · [Full lecture](../lectures/23_vision_metrics.md) · [Problem set](../notebooks/23_vision_metrics.ipynb)

**Syllabus coverage.** Evaluation Metrics (Accuracy, Precision/Recall/F1, IoU, mAP, Dice Score)

## 1. Which metric rewards the error we care about?

A detector finds every target by flagging most locations. Recall looks excellent even when the false alarms overwhelm a reviewer.

Confusion counts quantify decisions at a threshold. Average precision summarizes ranking across thresholds after a matching rule is fixed.

![scores → threshold or rank → match labels → aggregate counts](../diagrams/23_vision_metrics.svg)

## 2. Mathematical formulation

Fix a matching rule and decision threshold before counting errors. To evaluate a ranking, walk down the predictions in decreasing confidence order.

| Symbol | Meaning and shape |
|---|---|
| $C$ | true rows and predicted columns |
| $TP,TN$ | correct positive and negative counts |
| $FP,FN$ | false positives and false negatives |
| $P,R$ | precision and recall |
| $D,J$ | Dice and intersection over union |

$$
C=\begin{bmatrix}TN&FP\\FN&TP\end{bmatrix},\quad P=\frac{TP}{TP+FP},\quad R=\frac{TP}{TP+FN}\tag{1}
$$

Accuracy divides the trace by total count. F1 is the harmonic mean of precision and recall. For binary masks the intersection is TP and the union adds both error counts.

$$
F_1=\frac{2TP}{2TP+FP+FN}=D,\quad J=\frac{TP}{TP+FP+FN},\quad D=\frac{2J}{1+J}\tag{2}
$$

Here $D$ is Dice and $J$ IoU, using the same hard mask and aggregation. For union size $U=TP+FP+FN>0$, dividing numerator and denominator of $D=2TP/(U+TP)$ by $U$ yields $2J/(1+J)$. For detection sort predictions by confidence, match each ground-truth object at most once and integrate precision against recall using the chosen protocol. Mean AP averages over classes and sometimes IoU thresholds.

**Key assumptions.** A predicted positive requires a specified threshold or matching rule. Keep the same convention for all methods being compared.

#### From a confusion table to a ranked list

Let $N$ be the total count. Accuracy is $(TP+TN)/N$ and $F_1=2PR/(P+R)=2TP/(2TP+FP+FN)$ when denominators are nonzero. The latter equals Dice on binary masks. Specify how undefined ratios are handled.

Under an uninterpolated ranking protocol, two objects and three predictions ordered as hit, duplicate, hit give $\mathrm{AP}=(1+2/3)/2=5/6$. The duplicate is a false positive. A different IoU threshold can change which predictions count as hits. Always report the matching, interpolation and averaging rules with mAP.

## 3. A worked example

Find entry $(1,1)$ of **Class totals** by pairing the first row of **Confusion counts** with the first column of **Ones**. Predict the output shape first.

![Confusion counts times Ones gives Class totals.](../diagrams/matrix/23_vision_metrics.svg)

$$
\begin{bmatrix}6&2\\1&3\end{bmatrix}\quad\times\quad\begin{bmatrix}1\\1\end{bmatrix}=\begin{bmatrix}8\\4\end{bmatrix}\tag{3}
$$

The first entry is $(6)(1) + (2)(1)=8$. Accuracy is 9/12, precision 3/5, recall 3/4, Dice 2/3 and IoU 1/2.

## 4. Does averaging Dice before transforming give the same result as transforming mean IoU?

For two masks with IoU 0 and 1 the mean Dice is .5. Transforming mean IoU gives $2/3$. Report whether counts were pooled or scores averaged.

### How can accuracy conceal total failure on rare positives?

Predict negative for 99 negative and one positive examples. Use the count definition of F1, leaving precision undefined when no positives are predicted.

$$
C=\begin{bmatrix}99&0\\1&0\end{bmatrix},\quad \mathrm{accuracy}=0.99,\quad R=0,\quad F_1=0.\tag{4}
$$

Accuracy answers how often the majority guess works. Recall directly tests whether any positive example was found.

## 5. Design choices and computational cost

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Threshold | positive predictions | many false alarms | missed targets |

**Strength.** Different metrics expose distinct trade-offs.

**Limitation.** Rank metrics do not measure probability calibration.

**Time and space.** Counting costs $O(n)$ time. Ranking $n$ predictions takes $O(n\log n)$ plus matching and $O(n)$ working storage.

## 6. Experiment

Sweep a binary threshold on six examples. Compute noninterpolated average precision from ranked positive positions.

<details>
<summary>Interpret the result</summary>

A threshold can change F1 without changing ranking. The lab explicitly defines precision as zero when nothing is selected.

</details>

## 7. Problem set

1. Does averaging Dice before transforming give the same result as transforming mean IoU?
2. Find entry $(1,1)$ of **Class totals** by pairing the first row of **Confusion counts** with the first column of **Ones**. Predict the output shape first.
3. Sweep a binary threshold on six examples. Compute noninterpolated average precision from ranked positive positions.

[Work through the calculations](../notebooks/23_vision_metrics.ipynb) · [Vision Losses](../notes/15_vision_losses.md) · [Object Detection](../notes/20_detection.md)

Further reading · [Research paper · arXiv 1405.0312](https://arxiv.org/abs/1405.0312)
