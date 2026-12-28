# 07.4f · Weight Quantization

[Module](../README.md) · [Notation](../REVISION.md#notation) · [Note](../notes/36_quantization.md) · [Lecture](../lectures/36_quantization.md) · [Notebook](../notebooks/36_quantization.ipynb)

**Syllabus coverage.** Quantization (GPTQ, AWQ, GGUF, 4-bit, 8-bit)

## 1. Why can a tiny weight error cause a large output change?

Quantization stores weights with fewer discrete levels. The impact of rounding depends on which input directions are active. Calibration should resemble the intended workload.

![calibration rows → choose scales → round and clip → measure output error](../diagrams/36_quantization.svg)

Collect representative activation rows and choose a scale per group. Round and clip weights, reconstruct their effective values, then compare the original layer outputs with the compressed ones on held-out activations.

## 2. From the model to the equation

| Symbol | Meaning and shape |
|---|---|
| $X$ | n by d activations |
| $W$ | d by h weights |
| $s$ | positive scale |
| $b$ | bit width |
| $Q$ | largest magnitude |
| $\Delta$ | weight error |
| $\hat W$ | dequantized approximation to W |
| $n,d,h$ | calibration rows, input width and output width |

$$
Q=2^{b-1}-1,\quad \hat W=s\,\operatorname{clip}(\operatorname{round}(W/s),-Q,Q)\tag{1}
$$

Use a symmetric signed grid with zero. Set $\Delta=W-\hat W$. Expand the squared Frobenius norm of the output change and collect the activation Gram matrix $X^\top X$. Dividing by $n$ gives an empirical second moment, equal to covariance with divisor $n$ for centered rows.

$$
\|X\Delta\|_F^2=\operatorname{tr}(\Delta^\top X^\top X\Delta)\tag{2}
$$

GPTQ uses approximate second-order information to compensate errors during rounding. AWQ uses activation statistics to rescale salient channels. [GGUF](https://github.com/ggml-org/ggml/blob/master/docs/gguf.md) is a model file format supporting several tensor encodings. Four-bit storage uses half the raw weight bits of eight-bit storage before scales and metadata.

## 3. A worked example

Use **Activations** as the left matrix and **Rounding errors** as the right. Predict the shape of **Output errors** and compute the top-left entry.

![Activations times Rounding errors gives Output errors](../diagrams/matrix/36_quantization.svg)

$$
\begin{bmatrix}10&0\\0&1\end{bmatrix}\quad\times\quad\begin{bmatrix}1/10\\1/10\end{bmatrix}=\begin{bmatrix}1\\1/10\end{bmatrix}\tag{3}
$$

The first entry is $(10)(1/10) + (0)(1/10)=1$. Equal weight errors produce output errors one and 0.1. The first contributes 100 times the squared error.

## 4. What is the error bound without clipping?

Each entry changes by at most $s/2$. Hence $\|\Delta\|_F^2\le dh\,s^2/4$. Applying $\|Xv\|_2\le\|X\|_2\|v\|_2$ to every column of $\Delta$ and summing squared norms yields $\|X\Delta\|_F\le\|X\|_2\sqrt{dh}\,s/2$ using the spectral norm of $X$.

### What do scales cost in a four-bit model?

A group of 64 weights stores $64(4)=256$ raw bits. One 16-bit scale increases it to 272 bits, or 4.25 bits per weight. Additional offsets, padding and unquantized layers change the total file size.

## 5. Modeling choices and cost

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Bit width | number of levels | distortion | larger storage |

**Strength.** Compressed weights can reduce memory traffic.

**Assumptions and limitations.** Measure task loss on unseen calibration-like inputs. Low precision alone does not guarantee lower latency.

**Time and space.** Rounding $dh$ weights takes $O(dh)$ and raw storage is $bdh$ bits.

## 6. Experiment

Quantize the same weights with different signed grids and compare output errors.

<details>
<summary>Interpret the diagnostic</summary>

Grid refinement generally reduces error. Individual values can align unusually well with a coarser grid.

</details>

## 7. Problem set

1. What is the error bound without clipping?
2. Use **Activations** as the left matrix and **Rounding errors** as the right. Predict the shape of **Output errors** and compute the top-left entry.
3. Quantize the same weights with different signed grids and compare output errors.

[Open the problem set](../notebooks/36_quantization.ipynb) · [LoRA, QLoRA and Adapters](../notes/25_lora.md) · [Speculative Decoding](../notes/37_speculative_decoding.md)

Further reading · [GPTQ](https://arxiv.org/abs/2210.17323) · [AWQ](https://arxiv.org/abs/2306.00978)
