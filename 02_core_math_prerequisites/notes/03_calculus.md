# 02.03 · Calculus for a prediction loss

[Module 02](../README.md) · [Notebook](../notebooks/03_calculus.ipynb) · [Revision](../REVISION.md)

**How much will the loss change if we move one weight?** A derivative predicts a local change. A second derivative estimates how rapidly that prediction itself changes. We can check both against a single labeled trip.

## A one-parameter model

A delivery travels $x=2$ km and arrives late, so its label is $y=1$. For this exercise fix the intercept at zero. The score is $z=wx=2w$. The sigmoid maps it to a probability of delay.

$$
p=\sigma(z)=\frac{1}{1+e^{-z}},\qquad
f(w)=-\log p=\log(1+e^{-2w}).
$$

We use natural logarithms. At $w=0$ the model assigns probability $1/2$ and incurs loss $\log 2$. Increasing $w$ makes this observed positive label more probable. Predict the sign of the derivative before computing it.

## From finite changes to a derivative

For a nonzero change $h$, the slope of the secant between the two losses is $(f(w+h)-f(w))/h$. When its two-sided limit exists and is finite, define

$$
f'(w)=\lim_{h\to0}\frac{f(w+h)-f(w)}h.
$$

Equivalently, $f(w+h)=f(w)+f'(w)h+o(h)$, where $o(h)/h\to0$. This gives the **chain rule**. If $u=g(w)$ and $f(w)=k(g(w))$, then the intermediate change is $\Delta u=g'(w)h+o(h)$. Substituting it into $k(u+\Delta u)=k(u)+k'(u)\Delta u+o(\Delta u)$ leaves $k'(u)g'(w)$ as the coefficient of $h$.

The elementary derivatives needed here are $(e^z)'=e^z$ and $(\log z)'=1/z$ for $z>0$. Differentiate the sigmoid through the reciprocal.

$$
\frac{dp}{dz}
=\frac{e^{-z}}{(1+e^{-z})^2}
=\frac{1}{1+e^{-z}}\left(1-\frac{1}{1+e^{-z}}\right)
=p(1-p).
$$

Follow the path from weight to score, probability and loss in reverse.

$$
\begin{aligned}
f'(w)
&=\frac{d(-\log p)}{dp}\frac{dp}{dz}\frac{dz}{dw}\\
&=-\frac1p\,p(1-p)\,2
=2(p-1)=\frac{-2}{1+e^{2w}},\\
f''(w)&=2\frac{dp}{dw}=4p(1-p).
\end{aligned}
$$

At zero, $f'(0)=-1$ and $f''(0)=1$. As the model becomes confident in the correct answer, $p$ approaches one and the gradient tends to zero. If it becomes confidently wrong, $p$ approaches zero and the gradient approaches $-2$.

## How far can the local prediction be trusted?

For a twice continuously differentiable loss, integrate the derivative over the step. For $h>0$,

$$
\begin{aligned}
f(w+h)-f(w)
&=\int_0^h f'(w+s)\,ds\\
&=hf'(w)+\int_0^h\int_0^s f''(w+t)\,dt\,ds\\
&=hf'(w)+\int_0^h(h-t)f''(w+t)\,dt.
\end{aligned}
$$

The last equality counts how long each $t$ contributes, from $s=t$ to $s=h$. Replacing $f''(w+t)$ by $f''(w)$ gives the quadratic Taylor approximation $f(w)+hf'(w)+\tfrac12 h^2 f''(w)$. If $|f'''|\le M$ along the step, the omitted term has magnitude at most $M|h|^3/6$, since the curvature can change by at most $M|t|$.

For either sign of $h$, apply the same argument on $[0,1]$ to $s\mapsto f(w+sh)$. The exact gap above the tangent is $h^2\int_0^1(1-s)f''(w+sh)\,ds$. Subtracting the quadratic term leaves a bound of $M|h|^3\int_0^1s(1-s)\,ds=M|h|^3/6$.

For the positive trip, $0<f''(w)\le1$ because $p(1-p)=1/4-(p-1/2)^2$. The integral therefore bounds the gap between the true loss and the tangent by $h^2/2$.

| At $w=0.2$, expanding from zero | Value |
|---|---:|
| Tangent $\log 2-0.2$ | 0.493147 |
| Quadratic $\log 2-0.2+0.2^2/2$ | 0.513147 |
| Exact $\log(1+e^{-0.4})$ | 0.513015 |

A tangent gives the direction. Curvature explains why the exact improvement is smaller than the tangent predicts.

## Check a derivative independently

Use central differences to check the analytic derivative. Taylor expansions at $w+h$ and $w-h$ have the same constant and quadratic terms. Subtraction removes them, leaving $2hf'(w)+O(h^3)$ when the third derivative is bounded. Division by $2h$ gives

$$
D_h=\frac{f(w+h)-f(w-h)}{2h}=f'(w)+O(h^2).
$$

At $w=0.2$ the analytic derivative is about $-0.80262468$.

| $h$ | Central difference | Absolute error |
|---:|---:|---:|
| 0.1 | −0.80325459 | $6.30\times10^{-4}$ |
| 0.05 | −0.80278260 | $1.58\times10^{-4}$ |
| 0.01 | −0.80263100 | $6.32\times10^{-6}$ |

Halving the first step cuts the error by about four. Eventually subtracting almost equal floating-point values loses significant digits. Sweep several step sizes and keep the inputs fixed. At $w=0$, the identity $f(h)-f(-h)=-2h$ makes this particular check exact in real arithmetic for every $h$. Testing away from symmetry makes the check more informative.

**Two pitfalls.** At a kink such as $g(w)=|w|$ at zero, $D_h=0$ for every $h$, yet the one-sided derivatives differ. At extreme scores, computing $\log(1+e^t)$ directly can overflow. The identity $\max(t,0)+\log(1+e^{-|t|})$ keeps the exponential bounded. For the positive trip, $t=-2w$.

## More observations and more parameters

For either label $y_i\in\{0,1\}$, the binary log loss is $\ell_i=-y_i\log p_i-(1-y_i)\log(1-p_i)$. Differentiating with respect to the score $z_i$ gives

$$
\frac{\partial\ell_i}{\partial z_i}
=\left(-\frac{y_i}{p_i}+\frac{1-y_i}{1-p_i}\right)p_i(1-p_i)
=p_i-y_i.
$$

For $z_i=b+wx_i$, a **partial derivative** varies one parameter while holding the other fixed. Differentiating the mean loss $L=\sum_i\ell_i/n$ gives

$$
\frac{\partial L}{\partial b}=\frac1n\sum_i(p_i-y_i),\qquad
\frac{\partial L}{\partial w}=\frac1n\sum_i x_i(p_i-y_i).
$$

These two sums are the gradient. A pass over $n$ scalar observations takes $O(n)$ operations and can accumulate both sums in constant extra space. Divide by the same $n$ in both the loss and its gradient.

**A limitation of the example.** Our one positive trip has $f'(w)<0$ at every finite $w$. The infimum is zero as $w\to+\infty$. Positive curvature gives strict convexity here, yet there is no finite minimizer. Adding a penalty or collecting contradictory evidence can change that conclusion.

**Applications** · [Logistic regression](../../03_supervised_learning/notes/05_logistic_regression.md) · [Activations](../../06_deep_learning/notes/02_activations.md) · [Matrix calculus](04_matrix_calculus.md)

## Exercises to solve independently

1. Keep $x=2$ and change the label to zero. Derive the first two derivatives and explain how the tangent and curvature change at $w=0$.
2. Now observe three trips at $x=2$ with labels $1,1,0$. With zero intercept, solve for the minimizing weight of their average log loss. Verify that the predicted probability equals the observed fraction.
3. Add $\lambda w^2/2$ with $\lambda>0$ to the original one-trip loss. Prove there is a unique finite minimizer, bound its location and design a numerical search that must converge to it.
