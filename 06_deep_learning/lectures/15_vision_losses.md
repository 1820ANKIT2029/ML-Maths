# 06.2e · Vision Losses

[Module](../README.md) · [Notation](../REVISION.md#notation) · [Study note](../notes/15_vision_losses.md) · [Full lecture](../lectures/15_vision_losses.md) · [Problem set](../notebooks/15_vision_losses.ipynb)

**Syllabus coverage.** Loss Functions (Vision: CE, BCE, Dice, IoU, Focal)

## 1. Why can a mostly correct segmentation miss every small object?

An image contains one foreground pixel out of a hundred. Predicting background everywhere gives high pixel accuracy and zero useful overlap.

Classification losses score individual labels. Overlap losses score whole masks. Focal loss reduces the contribution of easy cases.

![pixel logits → probabilities → weighted errors → mask score](../diagrams/15_vision_losses.svg)

## 2. Mathematical formulation

Choose whether errors should count per pixel, per mask or by difficulty. Compare how background pixels enter each denominator.

| Symbol | Meaning and shape |
|---|---|
| $p,y$ | predicted probabilities and binary targets |
| $I$ | soft intersection |
| $S$ | sum of mask masses |
| $p_t$ | probability of true class |
| $\gamma$ | nonnegative focal exponent |
| $D,J$ | soft Dice and intersection over union |

$$
I=p^\top y,\quad S=\mathbf1^\top(p+y),\qquad D=2I/S,\quad J=I/(S-I)\tag{1}
$$

Use categorical cross entropy for exclusive classes and binary cross entropy for individual binary targets. Here $p_t=yp+(1-y)(1-p)$ per pixel. Dice and IoU losses subtract their respective scores from one.

$$
L_{\rm focal}=-(1-p_t)^\gamma\log p_t,\qquad \nabla_p(1-D)=2(I\mathbf1-Sy)/S^2\tag{2}
$$

The quotient rule couples every pixel through $I,S$. Specify smoothing or a separate empty-mask rule when denominators vanish. At zero focal exponent the expression reduces to ordinary binary log loss.

**Key assumptions.** The overlap derivatives assume a nonzero denominator. Specify a smoothing or empty-mask policy before averaging.

#### Match the output to the loss

For one mutually exclusive class per pixel use softmax cross entropy $-\sum_c y_c\log p_c$. For independently present labels, apply a sigmoid to each logit and sum binary losses $-y\log p-(1-y)\log(1-p)$. The first enforces unit total probability. Independent outputs permit overlap.

For a mask, minimize $1-D$ or $1-J$ to couple pixels through a shared denominator. Define the empty-mask convention explicitly. Focal loss weights each example by its current difficulty. Choose the normalization unit carefully because averaging per image and pooling pixels globally give different influence to small objects.

## 3. A worked example

Find entry $(1,1)$ of **Intersection** by pairing the first row of **Target transpose** with the first column of **Probabilities**. Predict the output shape first.

![Target transpose times Probabilities gives Intersection.](../diagrams/matrix/15_vision_losses.svg)

$$
\begin{bmatrix}1&0&1\end{bmatrix}\quad\times\quad\begin{bmatrix}4/5\\1/5\\3/5\end{bmatrix}=\begin{bmatrix}7/5\end{bmatrix}\tag{3}
$$

The first entry is $(1)(4/5) + (0)(1/5) + (1)(3/5)=7/5$. The intersection is 1.4 and combined mass is 3.6. Soft Dice is $7/9$ and soft IoU is $7/11$.

## 4. Does a high focal exponent give every hard example a larger absolute loss?

No. The multiplier is between zero and one. It downweights easy cases much more strongly. For equal class weights this increases the relative influence of difficult examples.

### Why can an empty foreground make Dice training stall?

Assume $S>0$. Differentiate $D=2I/S$ with respect to the probability vector, using $\nabla I=y$ and $\nabla S=\mathbf1$.

$$
\nabla_p D=2y/S-2I\mathbf1/S^2.\tag{4}
$$

With $y=0$, both terms vanish even when false positives are large. Binary cross entropy still penalizes such predictions. Check the exact smoothing convention.

## 5. Design choices and computational cost

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Focal exponent | easy-example suppression | background dominance | little signal from ordinary examples |

**Strength.** Overlap accounts for imbalance.

**Limitation.** Overlap alone does not ensure calibrated probabilities.

**Time and space.** For $N$ pixels, losses cost $O(N)$ work with constant additional reduction statistics.

## 6. Experiment

Compute both overlap scores and plot focal versus log loss over true-class probability.

<details>
<summary>Interpret the result</summary>

Check agreement at exponent zero. Track foreground recall separately from total pixel accuracy.

</details>

## 7. Problem set

1. Does a high focal exponent give every hard example a larger absolute loss?
2. Find entry $(1,1)$ of **Intersection** by pairing the first row of **Target transpose** with the first column of **Probabilities**. Predict the output shape first.
3. Compute both overlap scores and plot focal versus log loss over true-class probability.

[Work through the calculations](../notebooks/15_vision_losses.ipynb) · [Loss Functions](../notes/03_loss_functions.md) · [Evaluation Metrics](../notes/23_vision_metrics.md)

Further reading · [Research paper · arXiv 1708.02002](https://arxiv.org/abs/1708.02002)
