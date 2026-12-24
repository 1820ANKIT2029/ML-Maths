# 06.2a · Convolutional Neural Networks

[Module](../README.md) · [Notation](../REVISION.md#notation) · [Study note](../notes/11_cnn.md) · [Full lecture](../lectures/11_cnn.md) · [Problem set](../notebooks/11_cnn.ipynb)

**Syllabus coverage.** CNNs

## 1. How can one edge detector work across an image?

An edge patch may occur in any corner. Learning unrelated detectors at each position would require many redundant examples.

A convolution slides shared filters across local neighborhoods. Each output coordinate reports how strongly a patch matches one filter.

![image → extract patches → shared dot products → feature maps](../diagrams/11_cnn.svg)

## 2. Mathematical formulation

Collect each neighborhood into a row. Dot every row with the same bank of filters, then restore the spatial layout.

| Symbol | Meaning and shape |
|---|---|
| $P$ | L patches by q entries |
| $K$ | q by C filter bank |
| $b$ | C biases |
| $D$ | output gradient |
| $Y$ | L locations by C output channels |
| $k_h,k_w,C_{\rm in}$ | kernel height, width and input channels |

$$
Y=PK+\mathbf1 b^\top,\qquad q=k_h k_w C_{\rm in}\tag{1}
$$

Flatten each window in identical channel order. The kernel height and width are $k_h,k_w$ and the input has $C_{\rm in}$ channels. Deep learning libraries normally compute cross-correlation without reversing the filter.

$$
\nabla_K L=P^\top D,\qquad \nabla_P L=DK^\top\tag{2}
$$

The filter receives a sum over locations because each patch uses the same weights. To return patch gradients to the image, add contributions wherever windows overlap.

**Key assumptions.** Sharing one filter assumes a pattern can be useful at different locations. Exact shift equivariance also depends on stride and boundary handling.

## 3. A worked example

Find entry $(1,1)$ of **Responses** by pairing the first row of **Patches** with the first column of **Difference filter**. Predict the output shape first.

![Patches times Difference filter gives Responses.](../diagrams/matrix/11_cnn.svg)

$$
\begin{bmatrix}1&3\\3&2\\2&5\end{bmatrix}\quad\times\quad\begin{bmatrix}-1\\1\end{bmatrix}=\begin{bmatrix}2\\-1\\3\end{bmatrix}\tag{3}
$$

The first entry is $(1)(-1) + (3)(1)=2$. Adjacent differences of the signal $(1,3,2,5)$ are 2, −1 and 3. A negative result indicates a falling edge.

## 4. When does a shifted input yield a shifted output?

At stride one away from boundaries, shifting by $s$ replaces $x_{i+j}$ by $x_{i+j-s}$ in each sum. That is precisely the old response at $i-s$. Cropping and subsampling can break this equality.

### Why does the filter gradient sum over locations?

For one image and filter $w$, let $y=Pw$ with derivative $g=\nabla_y L$. Each row $p_i^\top$ is a patch.

$$
dL=g^\top P\,dw,\qquad \nabla_w L=P^\top g=\sum_i g_i p_i.\tag{4}
$$

Weights recur at all locations. Two equal patches with opposite errors cancel exactly, even though both predictions are individually wrong.

## 5. Design choices and computational cost

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Kernel size | local context | misses patterns | high cost |

**Strength.** Weights are reused over space.

**Limitation.** Working patches can occupy substantial memory.

**Time and space.** Direct work is $O(LqC)$ with $qC$ kernel parameters.

## 6. Experiment

Compare a patch-matrix implementation with explicit sliding differences and accumulate the input gradient.

<details>
<summary>Interpret the result</summary>

The sum of adjacent differences depends only on the endpoints. Interior gradients cancel.

</details>

## 7. Problem set

1. When does a shifted input yield a shifted output?
2. Find entry $(1,1)$ of **Responses** by pairing the first row of **Patches** with the first column of **Difference filter**. Predict the output shape first.
3. Compare a patch-matrix implementation with explicit sliding differences and accumulate the input gradient.

[Work through the calculations](../notebooks/11_cnn.ipynb) · [Convolution Variants](../notes/12_convolution_variants.md) · [Padding & Stride](../notes/13_padding_stride.md)

Further reading · [Stanford CS229 lecture notes](https://cs229.stanford.edu/notes2022fall/main_notes.pdf)
