# Mathematical notation

Use single dollar delimiters for inline expressions and double dollars on separate lines for display expressions. Preserve the author’s notation. Define new reusable macros centrally in `lib/math.ts`. The initial set includes `\R`, `\E`, `\Var` and `\argmin`. Avoid redefining them per article.

The following examples exercise the renderer only.

~~~mdx
Inline $x \in \R$.

$$
\begin{aligned}
a &= b \\
c &= d
\end{aligned}
$$

<Equation id="sample" name="Renderer example" tex="\begin{bmatrix}a & b \\ c & d\end{bmatrix}" />

<EqRef id="sample">See the matrix</EqRef>
~~~

Ordinary displays remain unnumbered. Use `Equation` for numbered displays, including matrices and piecewise expressions. Write LaTeX literally in a quoted MDX attribute. A JavaScript string expression requires escaped backslashes or a raw string. Avoid manual tags inside a numbered block.

Choose a stable ID beginning with a letter and continuing with letters, digits, underscores or hyphens. The actual fragment is `#eq-sample`. Numbering follows article order. Cross-article links add `topic="full.manifest.id"` to `EqRef`. Missing targets and duplicate anchors fail validation.

Providing `name` registers the equation in the formula reference. The optional attributes `symbols`, `conditions` and `model` hold supplied text. Leave them absent if unknown. Add author-supplied search terms in article aliases. Do not maintain a second formula file.

KaTeX runs during ingestion. Strict rendering errors and Rehype math diagnostics fail compilation. The renderer emits MathML and HTML. Wide displays scroll inside a focusable equation region. The copy button uses the original expression. If clipboard access fails, the viewer offers a manual copy dialog. Review rendered equations and their underlying source when importing a document.
