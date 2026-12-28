# 08.1n · Video Understanding

[Module](../README.md) · [Notation](../REVISION.md#notation) · [Note](../notes/14_video_understanding.md) · [Lecture](../lectures/14_video_understanding.md) · [Notebook](../notebooks/14_video_understanding.ipynb)

**Syllabus coverage.** Video Understanding

## 1. Can a model distinguish opening a door from closing it using the same frames?

Video understanding uses appearance and temporal relationships. A bag of frame features loses order. Differences, temporal convolutions or attention with positions can distinguish the direction of an action.

![First frame → Second frame → Third frame](../diagrams/14_video_understanding.svg)

Divide a video into clips from the same source partition. Sample frames, encode appearances and compare changes in chronological order before predicting the activity.

## 2. From the model to the equation

| Symbol | Meaning and shape |
|---|---|
| $X$ | T frame rows by d features |
| $D$ | T minus one by T difference operator |
| $m$ | d mean appearance |
| $v$ | d mean change |
| $W$ | 2d by K classifier |
| $x_t$ | frame t as a column |
| $T,K$ | number of frames and action classes |
| $p,y$ | predicted and true action distributions |

$$
m=X^\top\mathbf1/T,\qquad v=(DX)^\top\mathbf1/(T-1)=(x_T-x_1)/(T-1)\tag{1}
$$

Assume $T\ge2$. Each difference row subtracts frame $t$ from frame $t+1$. In the sum, all interior terms cancel. A simple action classifier concatenates average appearance and mean change. With a one-hot label $y$, train by cross entropy.

$$
p=\operatorname{softmax}(W^\top[m;v]),\qquad L=-y^\top\log p\tag{2}
$$

Reversal preserves the mean and negates the motion feature. The telescoping formula misses actions returning to the initial pose. A richer model can combine local changes, optical flow and longer temporal context.

## 3. A worked example

Use **Frame differences** as the left matrix and **Frame features** as the right. Predict the shape of **Motion features** and compute the top-left entry.

![Frame differences times Frame features gives Motion features](../diagrams/matrix/14_video_understanding.svg)

$$
\begin{bmatrix}-1&1&0\\0&-1&1\end{bmatrix}\quad\times\quad\begin{bmatrix}1&0\\2&1\\4&1\end{bmatrix}=\begin{bmatrix}1&1\\2&0\end{bmatrix}\tag{3}
$$

The first entry is $(-1)(1) + (1)(2) + (0)(4)=1$. Frame changes are $(1,1)$ and $(2,0)$. Their mean $(1.5,0.5)$ points from the initial pose toward the last one.

## 4. Can mean motion detect an out-and-back trip?

The trajectory $0,2,0$ has mean signed change zero like $0,0,0$. Its mean absolute change is two, so a separate motion-energy feature detects activity.

### How can sampling erase activity completely?

The scalar sequence $(0,1,0,1,0,1)$ alternates at every frame. Sampling every second frame from the first gives $(0,0,0)$. Starting one frame later gives $(1,1,1)$. Both sampled videos appear static. This is temporal aliasing.

## 5. Modeling choices and cost

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Sampling interval | distance between frames | redundant views | fast events missed |

**Strength.** Temporal features disambiguate actions with similar appearance.

**Assumptions and limitations.** Split by source video before extracting clips. Adjacent clips can otherwise leak across splits.

**Time and space.** Differences take $O(Td)$ time and $O(d)$ streaming memory after feature extraction.

## 6. Experiment

Reverse a clip and compare mean features, signed differences and absolute motion.

<details>
<summary>Interpret the diagnostic</summary>

The mean and motion magnitude remain unchanged. Signed motion changes direction.

</details>

## 7. Problem set

1. Can mean motion detect an out-and-back trip?
2. Use **Frame differences** as the left matrix and **Frame features** as the right. Predict the shape of **Motion features** and compute the top-left entry.
3. Reverse a clip and compare mean features, signed differences and absolute motion.

[Open the problem set](../notebooks/14_video_understanding.ipynb) · [Optical Flow](../notes/08_optical_flow.md) · [CNN-Based Models](../notes/18_cnn_models.md)

Further reading · [Two-Stream Networks](https://arxiv.org/abs/1406.2199)
