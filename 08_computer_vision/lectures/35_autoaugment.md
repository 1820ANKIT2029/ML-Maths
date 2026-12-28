# 08.3g · AutoAugment

[Module](../README.md) · [Notation](../REVISION.md#notation) · [Note](../notes/35_autoaugment.md) · [Lecture](../lectures/35_autoaugment.md) · [Notebook](../notebooks/35_autoaugment.ipynb)

**Syllabus coverage.** AutoAugment

## 1. How can validation performance choose an augmentation policy?

AutoAugment searches for collections of short transformation sequences. Each operation has a probability and magnitude. A candidate policy is evaluated through a model trained using its transformations.

![Candidate policy A → Candidate policy B → Compare validation scores](../diagrams/35_autoaugment.svg)

Represent each policy as a collection of optional ordered operations. Train comparable models under sampled candidates, choose using validation data and retrain the selected policy before the final evaluation.

## 2. From the model to the equation

| Symbol | Meaning and shape |
|---|---|
| $a$ | candidate augmentation policy |
| $T$ | sampled transform |
| $\theta$ | model parameters |
| $\ell$ | task loss |
| $D_{\rm tr},D_{\rm val}$ | disjoint train and validation sets |
| $x,y$ | training image and invariant target |
| $H_i,p_i$ | linear transform i and its activation probability |
| $L_{\rm val}$ | validation loss using the candidate model |

$$
\theta^*(a)\in\arg\min_\theta E_{(x,y)\sim D_{\rm tr},T\sim a}\ell(f_\theta(Tx),y),\quad a^*\in\arg\min_a L_{\rm val}(\theta^*(a))\tag{1}
$$

This nested objective assumes label-preserving transforms and uses validation loss for policy selection. To analyze a subpolicy containing matrices $H_1,H_2$, activate each independently with probabilities $p_1,p_2$ and otherwise use the identity.

$$
E[H_{\rm total}]=[(1-p_2)I+p_2H_2][(1-p_1)I+p_1H_1]\tag{2}
$$

The four outcomes $I,H_1,H_2,H_2H_1$ have respective probabilities $(1-p_1)(1-p_2),p_1(1-p_2),(1-p_1)p_2,p_1p_2$. Their weighted sum expands the displayed product. Independence permits factorization even when the matrices do not commute. The expected transformed image generally cannot replace sampling during nonlinear training. The original search used a controller and reward from child-model validation.

## 3. A worked example

Use **Optional scale mean** as the left matrix and **Optional reflection mean** as the right. Predict the shape of **Expected operator** and compute the top-left entry.

![Optional scale mean times Optional reflection mean gives Expected operator](../diagrams/matrix/35_autoaugment.svg)

$$
\begin{bmatrix}3/2&0\\0&1\end{bmatrix}\quad\times\quad\begin{bmatrix}0&0\\0&1\end{bmatrix}=\begin{bmatrix}0&0\\0&1\end{bmatrix}\tag{3}
$$

The first entry is $(3/2)(0) + (0)(0)=0$. A horizontal coordinate scaled by two half the time has mean multiplier 1.5. Reflecting about the origin half the time makes its mean zero, although no sampled operation collapses that coordinate.

## 4. Why can the expected transform be misleading?

A symmetric random sign maps one to either one or minus one. Squaring each result gives expected value one. Squaring their average gives zero. More generally, with reflection probability $p$ the gap is $1-(1-2p)^2=4p(1-p)$, maximized at $p=1/2$. Nonlinear predictors can distinguish the two procedures.

### How often is a two-operation subpolicy inactive?

If two independent operations are enabled with probabilities 0.7 and 0.4, neither fires with probability $0.3(0.6)=0.18$ and both fire with probability $0.7(0.4)=0.28$. Exactly one fires with the remaining probability 0.54.

## 5. Modeling choices and cost

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Search budget | policies evaluated | poor coverage | cost and selection bias |

**Strength.** Task-specific probabilities accommodate different data regimes.

**Assumptions and limitations.** Repeated selection can overfit the validation set. Preserve a final test split.

**Time and space.** For $A$ policies, $E$ epochs and epoch cost $C$, training work scales as $O(AEC)$ with one child model in sequential memory.

## 6. Experiment

Enumerate reflection probabilities and compare the average of a squared feature with the square of its expectation.

<details>
<summary>Interpret the diagnostic</summary>

At probability one half the two results differ maximally, although every sampled transform preserves squared length.

</details>

## 7. Problem set

1. Why can the expected transform be misleading?
2. Use **Optional scale mean** as the left matrix and **Optional reflection mean** as the right. Predict the shape of **Expected operator** and compute the top-left entry.
3. Enumerate reflection probabilities and compare the average of a squared feature with the square of its expectation.

[Open the problem set](../notebooks/35_autoaugment.ipynb) · [RandAugment](../notes/34_randaugment.md) · [Test-Time Augmentation](../notes/38_test_time_augmentation.md)

Further reading · [AutoAugment](https://arxiv.org/abs/1805.09501)
