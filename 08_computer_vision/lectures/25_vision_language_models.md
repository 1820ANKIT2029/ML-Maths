# 08.2h · Multimodal Vision–Language Models

[Module](../README.md) · [Notation](../REVISION.md#notation) · [Note](../notes/25_vision_language_models.md) · [Lecture](../lectures/25_vision_language_models.md) · [Notebook](../notebooks/25_vision_language_models.ipynb)

**Syllabus coverage.** Multimodal VLMs (LLaVA, InternVL, Flamingo, CogVLM)

## 1. How can an image become input to a language model?

A vision–language model (VLM) translates visual features into a representation a language decoder can use. The decoder conditions each answer token on image evidence and earlier text.

![Visual patches → Visual and text rows → Answer conditioned on both](../diagrams/25_vision_language_models.svg)

Connect a visual encoder to a language model with a projector, resampler or cross-attention. Supply image and instruction context and use the response tokens as the supervision signal.

## 2. From the model to the equation

| Symbol | Meaning and shape |
|---|---|
| $F$ | N by d visual features |
| $W$ | d by h connector |
| $X$ | T by h text rows |
| $H$ | joint context |
| $Y$ | one-hot next-token targets |
| $P$ | predicted token distributions |
| $m$ | answer mask |
| $V$ | N by h projected image rows |
| $L,G$ | answer log loss and gradient in V |

$$
V=FW,\qquad H=[V;X],\qquad L=-\frac{\langle\operatorname{diag}(m)Y,\log P\rangle_F}{\mathbf1^\top m}\tag{1}
$$

This prefix formulation projects each image feature to the decoder width. A mask excludes image and instruction targets from the loss. Answer tokens can still attend to those inputs. Require $\mathbf1^\top m>0$. For $G=\nabla_V L$, the differential is $\langle G,F\,dW+dF\,W\rangle_F=\langle F^\top G,dW\rangle_F+\langle GW^\top,dF\rangle_F$.

$$
\nabla_W L=F^\top G,\qquad \nabla_F L=GW^\top\tag{2}
$$

The first gradient trains the connector even if the vision encoder is frozen. LLaVA uses visual instruction tuning and a projector. InternVL emphasizes a large vision backbone aligned with language. Flamingo uses a visual resampler and gated cross-attention. CogVLM adds visual expert parameters inside the language model. The displayed equations isolate a simple connector.

## 3. A worked example

Use **Visual rows** as the left matrix and **Projection** as the right. Predict the shape of **Visual tokens** and compute the top-left entry.

![Visual rows times Projection gives Visual tokens](../diagrams/matrix/25_vision_language_models.svg)

$$
\begin{bmatrix}1&0\\0&1\end{bmatrix}\quad\times\quad\begin{bmatrix}1&0&2\\0&1&-1\end{bmatrix}=\begin{bmatrix}1&0&2\\0&1&-1\end{bmatrix}\tag{3}
$$

The first entry is $(1)(1) + (0)(0)=1$. Two image patches become two width-three vectors. A decoder with four text tokens processes six input rows under concatenation. Frozen weights still transmit gradients to their inputs.

## 4. Can distinct visual states map to the same token?

If $v^\top W=0$ for some nonzero $v$, then $(f+v)^\top W=f^\top W$. Rank-nullity gives $\dim\ker W^\top=d-\operatorname{rank}(W)\ge d-h$, so at least one such direction exists for $h<d$.

### What is the attention cost of adding image tokens?

With 128 text rows and 256 image rows, dense self-attention allocates $384^2$ entries per head. The text-only grid has $128^2$. The factor is nine. Compressing to 64 image rows changes it to $(192/128)^2=2.25$.

## 5. Modeling choices and cost

| Hyperparameter | What it controls | Effect when too low | Effect when too high |
|---|---|---|---|
| Visual token count | retained detail | fine print lost | large context cost |

**Strength.** A decoder can answer varied questions about one image.

**Assumptions and limitations.** A fluent answer may ignore visual evidence. Use paired image swaps and unanswerable questions.

**Time and space.** A linear connector takes $O(Ndh)$ work. Dense prefix self-attention has $O((N+T)^2)$ scores per head.

## 6. Experiment

Verify the gradient flowing into a linear connector with a frozen readout using directional finite differences.

<details>
<summary>Interpret the diagnostic</summary>

The derivative should be nonzero even though the readout is fixed. The quadratic test is exact up to roundoff for central differences.

</details>

## 7. Problem set

1. Can distinct visual states map to the same token?
2. Use **Visual rows** as the left matrix and **Projection** as the right. Predict the shape of **Visual tokens** and compute the top-left entry.
3. Verify the gradient flowing into a linear connector with a frozen readout using directional finite differences.

[Open the problem set](../notebooks/25_vision_language_models.ipynb) · [Visual Question Answering](../notes/15_visual_question_answering.md) · [Image Captioning](../notes/17_image_captioning.md)

Further reading · [LLaVA](https://arxiv.org/abs/2304.08485) · [InternVL](https://arxiv.org/abs/2312.14238) · [Flamingo](https://arxiv.org/abs/2204.14198) · [CogVLM](https://arxiv.org/abs/2311.03079)
