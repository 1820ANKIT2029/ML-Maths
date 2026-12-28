# 07.5l · Automatic Speech Recognition

[Module](../README.md) · [Notation](../REVISION.md#notation) · [Note](../notes/56_speech_recognition.md) · [Lecture](../lectures/56_speech_recognition.md) · [Notebook](../notebooks/56_speech_recognition.ipynb)

**Syllabus coverage.** ASR (Whisper, wav2vec 2.0)

## 1. How can speech be transcribed without labeling every acoustic frame?

ASR maps many acoustic frames to fewer text symbols. Connectionist temporal classification (CTC) adds probabilities over monotone alignments. It illustrates a common recognition head for fine-tuned wav2vec 2.0.

![acoustic features → frame scores → collapse alignments → transcript](../diagrams/56_speech_recognition.svg)

Map frames to distributions over symbols and blank. During training sum all alignments compatible with the transcript. During evaluation compare the decoded words with the reference using edit operations.

## 2. From the model to the equation

| Symbol | Meaning and shape |
|---|---|
| $H$ | T by d frames |
| $W$ | d by K symbol weights |
| $P$ | T by K frame probabilities |
| $\pi$ | alignment path |
| $B$ | CTC collapse operator |
| $y$ | target transcript |
| $T,K$ | number of frames and symbols including blank |
| $L$ | negative transcript log likelihood |

$$
P=\operatorname{softmax}_{\rm row}(HW),\qquad p(y\mid H)=\sum_{\pi:B(\pi)=y}\prod_{t=1}^T P_{t,\pi_t}\tag{1}
$$

Merge consecutive equal symbols before deleting blanks. With two frames, a single symbol “a” can arise from two a's, an a then blank, or blank then a. Write $a_t,b_t$ for their probabilities.

$$
p(\text{a})=a_1a_2+a_1b_2+b_1a_2,\qquad L=-\log p(y\mid H)\tag{2}
$$

A forward table sums longer alignments in log space. wav2vec 2.0 pretrains on masked latent speech features. Whisper uses an encoder–decoder with autoregressive text predictions rather than this frame-factorized objective.

## 3. A worked example

Use **Frame probabilities** as the left matrix and **Select a** as the right. Predict the shape of **Symbol probabilities** and compute the top-left entry.

![Frame probabilities times Select a gives Symbol probabilities](../diagrams/matrix/56_speech_recognition.svg)

$$
\begin{bmatrix}4/5&1/5\\3/5&2/5\end{bmatrix}\quad\times\quad\begin{bmatrix}1\\0\end{bmatrix}=\begin{bmatrix}4/5\\3/5\end{bmatrix}\tag{3}
$$

The first entry is $(4/5)(1) + (1/5)(0)=4/5$. The single-a probability is $0.48+0.32+0.12=0.92$. The remaining 0.08 is the blank-only path.

## 4. Can two frames emit two identical letters?

No. Adjacent identical symbols merge. At least three frames are needed for a, blank, a.

### How can word error rate exceed one?

For a reference of four words, two substitutions, one deletion and three insertions give $(2+1+3)/4=1.5$. Insertions are not bounded by the reference length, so word error rate can exceed 100 percent.

### Sum longer alignments without enumerating paths

For a nonempty target $y_1,\dots,y_m$ and at least one frame, interleave blanks to get $z=(\varnothing,y_1,\varnothing,\dots,y_m,\varnothing)$ of length $S=2m+1$. Let $\alpha_t(s)$ be the mass ending at position $s$ of this expanded target. Initialize the first two entries at frame one to their emission probabilities, the rest to zero. At later frames,
$$
\alpha_t(s)=P_{t,z_s}\left[
\alpha_{t-1}(s)+\alpha_{t-1}(s-1)
+\mathbf1[s>2,\ z_s\ne\varnothing,\ z_s\ne z_{s-2}]\alpha_{t-1}(s-2)\right].
$$
Treat indices below one as zero and evaluate the skip condition only for $s>2$. A path can stay, advance once, or skip the intervening blank between distinct labels. Skipping between identical labels would merge them under collapse. These disjoint choices exhaust valid paths, so induction gives the table. Sum the last two states at frame $T$. For an empty target only the all-blank path remains. An impossible alignment has zero probability and infinite negative log likelihood.

## 5. Modeling choices and cost

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Frame stride | time resolution | many frames | too few alignments |

**Strength.** CTC avoids explicit boundaries.

**Assumptions and limitations.** Repeated transcript symbols require blank separation. Track word error rate by noise condition.

**Time and space.** For target length $U$, forward summation costs $O(TU)$ time and $O(U)$ rolling memory.

## 6. Experiment

Vary the first frame's symbol probability and sum all paths yielding one a using numeric arrays.

<details>
<summary>Interpret the diagnostic</summary>

With only blank and a the result equals one minus the blank-only probability.

</details>

## 7. Problem set

1. Can two frames emit two identical letters?
2. Use **Frame probabilities** as the left matrix and **Select a** as the right. Predict the shape of **Symbol probabilities** and compute the top-left entry.
3. Vary the first frame's symbol probability and sum all paths yielding one a using numeric arrays.

[Open the problem set](../notebooks/56_speech_recognition.ipynb) · [Neural Machine Translation](../notes/45_translation.md) · [Text-to-Speech Models](../notes/57_text_to_speech.md)

Further reading · [Whisper](https://arxiv.org/abs/2212.04356) · [wav2vec 2.0](https://arxiv.org/abs/2006.11477)
