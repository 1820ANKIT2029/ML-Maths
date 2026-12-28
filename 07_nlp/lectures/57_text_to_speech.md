# 07.5m · Text-to-Speech Models

[Module](../README.md) · [Notation](../REVISION.md#notation) · [Note](../notes/57_text_to_speech.md) · [Lecture](../lectures/57_text_to_speech.md) · [Notebook](../notebooks/57_text_to_speech.ipynb)

**Syllabus coverage.** TTS (Tacotron, VITS, VALL-E)

## 1. How does a short text sequence control a longer sequence of acoustic frames?

Text-to-speech models learn content, timing and acoustic variation. A phoneme may occupy many frames. A duration expansion makes this mismatch explicit using a binary alignment matrix.

![text units → duration or attention → expanded features → acoustic targets](../diagrams/57_text_to_speech.svg)

Map text to linguistic units, estimate duration or alignment and expand the representation over time. Compare frame assignments and unit coverage before attributing a timing error to the acoustic predictor.

## 2. From the model to the equation

| Symbol | Meaning and shape |
|---|---|
| $H$ | n by d text states |
| $u$ | integer durations |
| $A$ | T by n frame assignments |
| $W$ | d by h output projection |
| $Y$ | target frame features |
| $T$ | total number of frames |
| $\hat Y$ | predicted T by h frame features |
| $L$ | half the mean squared frame norm of prediction errors |

$$
T=\sum_i u_i,\qquad \hat Y=AHW,\quad A^\top A=\operatorname{diag}(u)\tag{1}
$$

For a hard monotone alignment each frame has one owner. Columns never overlap and their squared lengths count duration. With a squared-error teaching objective differentiate through the two fixed factors.

$$
L=\|\hat Y-Y\|_F^2/(2T),\qquad \nabla_H L=A^\top(\hat Y-Y)W^\top/T\tag{2}
$$

Tacotron learns attention for acoustic prediction. VITS combines variational modeling, alignment, duration modeling and adversarial training. VALL-E predicts discrete neural codec tokens. The linear expansion isolates timing and is not a full synthesis model.

## 3. A worked example

Use **Frame assignment** as the left matrix and **Abstract features** as the right. Predict the shape of **Expanded features** and compute the top-left entry.

![Frame assignment times Abstract features gives Expanded features](../diagrams/matrix/57_text_to_speech.svg)

$$
\begin{bmatrix}1&0\\1&0\\0&1\end{bmatrix}\quad\times\quad\begin{bmatrix}2\\5\end{bmatrix}=\begin{bmatrix}2\\2\\5\end{bmatrix}\tag{3}
$$

The first entry is $(1)(2) + (0)(5)=2$. The alignment repeats feature two for two frames and feature five for one. Its column sums recover durations $(2,1)$.

## 4. Can the original states be recovered after expansion?

For positive durations $(A^\top A)^{-1}A^\top AH=H$. A zero-duration column loses its state entirely.

### Which text unit receives the larger gradient?

If every frame contributes derivative one in a scalar model with identity projection, then $A^\top\mathbf1=(2,1)^\top$ for the example. The first unit receives twice the total gradient because it owns twice as many frames.

### Which map can be inverted?

With $T>0$ and fixed $A,W$, set $R=AHW-Y$. Then $dL=\operatorname{tr}(R^\top A\,dH\,W)/T$, so the upstream gradient at $H$ is $A^\top R W^\top/T$. The transpose sums over the frames assigned to each unit. If every duration is positive, $(A^\top A)^{-1}A^\top$ averages these frames and recovers $H$ from $AH$. Applying it to $AHW$ recovers only $HW$. Recovery of arbitrary $H$ from that product additionally requires $W$ to have full row rank.

## 5. Modeling choices and cost

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Duration scale | frames per text unit | skipped units | excessive stretching |

**Strength.** Explicit timing makes alignment inspectable.

**Assumptions and limitations.** Hard assignment ignores gradual boundaries. Check missing and repeated units.

**Time and space.** Gathering expanded features costs $O(Td)$ and needs only $O(T)$ alignment indices.

## 6. Experiment

Use abstract features to verify expansion and recovery. Vary one duration and inspect frame weighting. This notebook stays silent.

<details>
<summary>Interpret the diagnostic</summary>

A longer first segment moves the frame mean toward its feature while the unweighted token mean stays fixed.

</details>

## 7. Problem set

1. Can the original states be recovered after expansion?
2. Use **Frame assignment** as the left matrix and **Abstract features** as the right. Predict the shape of **Expanded features** and compute the top-left entry.
3. Use abstract features to verify expansion and recovery. Vary one duration and inspect frame weighting. This notebook stays silent.

[Open the problem set](../notebooks/57_text_to_speech.ipynb) · [Neural Machine Translation](../notes/45_translation.md) · [Automatic Speech Recognition](../notes/56_speech_recognition.md)

Further reading · [Tacotron](https://arxiv.org/abs/1703.10135) · [VITS](https://arxiv.org/abs/2106.06103) · [VALL-E](https://arxiv.org/abs/2301.02111)
