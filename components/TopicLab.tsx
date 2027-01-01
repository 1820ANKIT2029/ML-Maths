import { useState, type ReactNode } from "react";
import { Plot, colors } from "./LabPlot";

const seq = (n: number) => Array.from({ length: n }, (_, i) => i);
const sum = (x: number[]) => x.reduce((a, b) => a + b, 0);
const mean = (x: number[]) => sum(x) / x.length;
const sd = (x: number[]) => {
  const m = mean(x);
  return Math.sqrt(mean(x.map((v) => (v - m) ** 2)));
};
function quantile(x: number[], p = 0.5) {
  const s = x.toSorted((a, b) => a - b),
    pos = (s.length - 1) * p,
    i = Math.floor(pos);
  return s[i] + (pos - i) * (s[Math.ceil(pos)] - s[i]);
}
const fmt = (x: number) => String(+x.toFixed(4));
const pct = (x: number) => fmt(x * 100) + "%";
const list = (xs: number[]) => xs.map(fmt).join(", ");
const normalize = (x: number[]) => {
  const total = sum(x);
  return x.map((v) => v / total);
};

function bars(labels: string[], xs: number[], max = Math.max(...xs, 1)) {
  return xs.map((v, i) => (
    <div
      key={i}
      style={{
        display: "grid",
        alignItems: "center",
        gridTemplateColumns: "1fr 1fr auto",
        gap: 8,
      }}
    >
      <span>{labels[i]}</span>
      <meter style={{ width: "100%" }} min={0} max={max} value={v} />
      <b>{fmt(v)}</b>
    </div>
  ));
}
function picture(label: string, children: ReactNode) {
  return (
    <svg role="img" aria-label={label} viewBox="0 0 320 160">
      {children}
    </svg>
  );
}
function table(rows: (number | string)[][]) {
  return (
    <div style={{ overflowX: "auto" }}>
      <table>
        <tbody>
          {rows.map((row, i) => (
            <tr key={i}>
              {row.map((v, j) =>
                j === 0 ? (
                  <th scope="row" key={j}>
                    {v}
                  </th>
                ) : (
                  <td key={j}>{typeof v === "number" ? fmt(v) : v}</td>
                ),
              )}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

function editDistance(x: string[], y: string[]) {
  let prev = seq(y.length + 1);
  for (const [i, s] of x.entries()) {
    const next = [i + 1];
    for (const [j, t] of y.entries())
      next.push(
        Math.min(prev[j] + Number(s !== t), prev[j + 1] + 1, next[j] + 1),
      );
    prev = next;
  }
  return prev[y.length];
}

function bpe(steps: number) {
  const weights = [5, 2, 6, 3];
  let words = ["low", "lower", "newest", "widest"].map((w) => [...w, "</w>"]);
  const history: string[] = [];
  for (let step = 0; step < steps; step++) {
    const pairs = new Map<string, number>();
    words.forEach((word, i) =>
      word.slice(1).forEach((token, j) => {
        const key = word[j] + " " + token;
        pairs.set(key, (pairs.get(key) ?? 0) + weights[i]);
      }),
    );
    const [pair, count] = [...pairs].sort((x, y) => y[1] - x[1])[0];
    history.push(pair + " (" + count + ")");
    words = words.map((word) => {
      const out: string[] = [];
      for (let i = 0; i < word.length; i++) {
        if (word[i] + " " + word[i + 1] === pair) out.push(word[i] + word[++i]);
        else out.push(word[i]);
      }
      return out;
    });
  }
  return (
    <>
      <p>Pairs merged (frequency) · {history.join(" → ") || "None"}</p>
      {words.map((w, i) => (
        <div key={i}>
          {weights[i]} × {w.join(" | ")}
        </div>
      ))}
    </>
  );
}

export function TopicLab({
  kind,
  values: [a, b, c, d],
}: {
  kind: string;
  values: number[];
}) {
  const [input, setInput] = useState(
    (
      {
        demoStats: "2, 4, 4, 5, 7, 8, 10, 12",
        demoEdit: "kitten",
        demoClean: "  HéLLo,   WORLD!  ",
        demoText:
          "Machine Learning is a powerful field! Machines are learning from data.",
        demoGrams: "machine learning is a powerful tool",
      } as Record<string, string>
    )[kind] ?? "",
  );
  const [second, setSecond] = useState("sitting");
  function field(label: string, other = false) {
    return (
      <label>
        {label}
        <input
          type="text"
          style={{ width: "100%", minWidth: 0 }}
          maxLength={120}
          value={other ? second : input}
          onChange={(e) => (other ? setSecond : setInput)(e.target.value)}
        />
      </label>
    );
  }
  switch (kind) {
    case "demoGap":
      return (
        <>
          {bars(["Reference", "Solution"], [1000, a])}Relative gap ·{" "}
          {pct((a - 1000) / 1000)}
        </>
      );
    case "demoDrift": {
      const density = (x: number) =>
        Math.exp((-x * x) / 2) / Math.sqrt(2 * Math.PI);
      return (
        <>
          <Plot
            domain={[-6, 6, 0, 0.42]}
            curves={[
              ["Reference", density],
              ["Production", (x) => density(x - a)],
            ]}
          />
          KL divergence · {fmt((a * a) / 2)} nats · Wasserstein distance ·{" "}
          {fmt(Math.abs(a))}
        </>
      );
    }
    case "demoGeometry": {
      const shape = "M -32 27 V -27 H 12 L 32 -7 V 27 H 10 V 0 H -10 V 27 Z";
      return (
        <>
          {picture(
            "Original outline and transformed shape",
            <g transform="translate(160 80)">
              <path
                d={shape}
                stroke="currentColor"
                strokeDasharray="3 2"
                fill="none"
              />
              <path
                d={shape}
                fill={colors[0]}
                fillOpacity=".65"
                transform={
                  "rotate(" +
                  a +
                  ") scale(" +
                  (d ? -b : b) +
                  " " +
                  b +
                  ") matrix(1 0 " +
                  c +
                  " 1 0 0)"
                }
              />
            </g>,
          )}
          Area multiplier · {fmt(b * b)}× {d ? "(reflected)" : ""}
        </>
      );
    }
    case "demoRoute": {
      const left = b - [0, 3, 7][a];
      return (
        <>
          Remaining capacity · {left}
          {table(
            [3, 4, 5, 2, 6].map((v, i) => [
              "ABCDE"[i],
              "Demand " + v,
              i < a ? "Visited" : v <= left ? "Eligible" : "Masked",
            ]),
          )}
        </>
      );
    }
    case "demoSat": {
      const bits = a.toString(2).padStart(3, "0"),
        [x, y, z] = [...bits].map(Number),
        clauses = [x || !y, y || z, !x || !z];
      return (
        <>
          {bits} · {clauses.every(Boolean) ? "Satisfied" : "Unsatisfied"}
          {table(
            clauses.map((v, i) => ["Clause " + (i + 1), v ? "True" : "False"]),
          )}
        </>
      );
    }
    case "demoPomo": {
      const costs = [a, 15, 10, 13],
        avg = mean(costs);
      return (
        <>
          Baseline cost · {fmt(avg)}
          {table([
            ["Costs", ...costs],
            ["Advantages", ...costs.map((x) => avg - x)],
          ])}
        </>
      );
    }
    case "demoDiffuse":
      return (
        <>
          Transition probabilities to absent and present edges
          {table([
            ["Absent", 1 - a * b, a * b],
            ["Present", a * (1 - b), 1 - a * (1 - b)],
          ])}
        </>
      );
    case "demoLink":
      return (
        <>
          Dot product with (1, 2) · {fmt(a + 2 * b)}
          {bars(["Link probability"], [1 / (1 + Math.exp(-a - 2 * b))])}
        </>
      );
    case "demoPool": {
      const rows = [
        [1, 2, 0],
        [3, 1, 2],
        [2, 4, 1],
        [0, 1, 3],
      ];
      return table([
        ...rows.map((r, i) => ["Node " + (i + 1), ...r]),
        [
          "Pooled",
          ...seq(3).map((i) => {
            const col = rows.map((r) => r[i]);
            return [sum(col), mean(col), Math.max(...col)][a];
          }),
        ],
      ]);
    }
    case "demoWalk":
      return bars(
        ["Return", "Adjacent", "Outward"],
        normalize([1 / a, 1, 1 / b]),
      );
    case "demoTranslate":
      return (
        <>
          Head + relation · ({list([1 + a, 1 + b])}) · Target (3, 3) · Distance{" "}
          {fmt(Math.hypot(a - 2, b - 2))}
        </>
      );
    case "demoConfusion":
      return (
        <>
          {table([
            ["Actual", "Predicted +", "Predicted −"],
            ["Positive", a, 100 - a],
            ["Negative", b, 9900 - b],
          ])}
          {bars(
            ["Precision", "Recall", "F1"],
            [a / (a + b || 1), a / 100, (2 * a) / (100 + a + b)],
          )}
          {!a && !b
            ? "Precision shown as zero with no predicted positives."
            : ""}
        </>
      );
    case "demoScale": {
      const x = [10, 20, 30, 40, a];
      return table([
        ["Input", ...x],
        ["Min–max", ...x.map((v) => (v - 10) / (a - 10))],
        ["Z-score", ...x.map((v) => (v - mean(x)) / sd(x))],
        ["Robust", ...x.map((v) => (v - 30) / 20)],
        ["MaxAbs", ...x.map((v) => v / a)],
      ]);
    }
    case "demoText":
    case "demoGrams": {
      const stop = new Set(
        "a an the is are was were from of in on to and or for with it this that".split(
          " ",
        ),
      );
      const words = (
        (d ? input : input.toLowerCase()).match(
          c ? /[\p{L}\p{N}]+|[^\s]/gu : /[\p{L}\p{N}]+/gu,
        ) ?? []
      ).filter((x) => !b || !stop.has(x.toLowerCase()));
      const counts = new Map<string, number>();
      for (let i = 0; i + a <= words.length; i++) {
        const key = words.slice(i, i + a).join(" ");
        counts.set(key, (counts.get(key) ?? 0) + 1);
      }
      return (
        <>
          {field("Text")}
          <p>
            {words.length} tokens · {Math.max(0, words.length - a + 1)} n-grams
            · {counts.size} distinct
          </p>
          {[...counts].map(([key, n]) => key + " × " + n).join(" · ")}
        </>
      );
    }
    case "demoStats": {
      const xs = input.split(",").map((x) => (x.trim() ? Number(x) : NaN)),
        editor = field("Comma-separated numbers");
      if (xs.some((x) => !Number.isFinite(x) || Math.abs(x) > 1e12))
        return <>{editor}Enter finite numbers between −10¹² and 10¹².</>;
      const m = mean(xs),
        s = sd(xs),
        q = quantile(xs, 0.25),
        r = quantile(xs, 0.75),
        lo = q - a * (r - q),
        hi = r + a * (r - q),
        moment = (n: number) => mean(xs.map((x) => ((x - m) / s) ** n));
      return (
        <>
          {editor}
          {table([
            ["Count", xs.length],
            ["Range", list([Math.min(...xs), Math.max(...xs)])],
            ["Mean", m],
            ["IQR", r - q],
            ["Standard deviation", s],
            ["Quartiles", list([q, quantile(xs), r])],
            ["Skewness", s ? moment(3) : "N/A"],
            ["Excess kurtosis", s ? moment(4) - 3 : "N/A"],
            ["Fences", list([lo, hi])],
            ["Outliers", list(xs.filter((x) => x < lo || x > hi)) || "None"],
          ])}
        </>
      );
    }

    case "demoCluster": {
      const pts = seq(48).map((n) => {
        const i = n % 24,
          k = Math.floor(n / 24),
          r = (0.2 + 0.8 * Math.sqrt((i + 1) / 24)) * b,
          t = (i + 5 * k) * 2.399;
        return [Math.cos(t) * r + (k - 0.5) * a, Math.sin(t) * r, k];
      });
      const dist = (p: number[], q: number[]) =>
        Math.hypot(p[0] - q[0], p[1] - q[1]);
      const score = mean(
        pts.map((p) => {
          const within = mean(
              pts
                .filter((q) => q !== p && p[2] === q[2])
                .map((q) => dist(p, q)),
            ),
            other = mean(
              pts.filter((q) => p[2] !== q[2]).map((q) => dist(p, q)),
            );
          return (other - within) / Math.max(within, other);
        }),
      );
      return (
        <>
          {picture(
            "Two clusters of 24 observations",
            pts.map(([x, y, k], i) => (
              <circle
                key={i}
                cx={160 + 19 * x}
                cy={80 - 19 * y}
                r={3}
                fill={colors[1 + k]}
              />
            )),
          )}
          Mean silhouette · {fmt(score)}
        </>
      );
    }
    case "demoMatch": {
      const score = 0.3 * a + 0.5 * b + 0.2 * c;
      return (
        <>
          {bars(["Similarity (%)", "Threshold (%)"], [score, d], 100)}
          {score >= d ? "Match" : "No match"}
        </>
      );
    }
    case "demoEdit": {
      const tokens = (s: string) => [...(a ? s : s.toLowerCase())];
      return (
        <>
          {field("Source")}
          {field("Target", true)}Levenshtein distance (
          {a ? "case-sensitive" : "ignoring case"}) ·{" "}
          {editDistance(tokens(input), tokens(second))}
        </>
      );
    }
    case "demoClean": {
      let text = input.normalize("NFKC");
      if (!a) text = text.replace(/\p{P}/gu, "");
      if (!b) text = text.toLowerCase();
      if (!c) text = text.trim().replace(/\s+/g, " ");
      return (
        <>
          {field("Raw text")}Normalized ·{" "}
          <span style={{ whiteSpace: "pre-wrap" }}>“{text}”</span>
          <p>
            Original length {input.length} · Normalized length {text.length}
          </p>
        </>
      );
    }
    case "demoMissing":
      return (
        <>
          Complete rows under independent missingness ·{" "}
          {pct((1 - a / 100) ** b)} · Dropped {pct(1 - (1 - a / 100) ** b)}
        </>
      );
    case "demoImpute": {
      const xs = [2, 4, 6, 8, a];
      return (
        <>
          Observations · {list(xs)}
          {table([
            ["Mean", mean(xs)],
            ["Median", quantile(xs)],
            ["Mode", xs.indexOf(a) < 4 ? a : "No unique mode"],
          ])}
        </>
      );
    }
    case "demoDistance":
      return bars(
        ["Euclidean", "Mahalanobis"],
        [
          Math.hypot(b, c),
          Math.sqrt((b * b - 2 * a * b * c + c * c) / (1 - a * a)),
        ],
      );
    case "demoOutlier": {
      const xs = [8, 9, 10, 10, 11, 12, a],
        m = quantile(xs),
        mad = quantile(xs.map((x) => Math.abs(x - m)));
      return (
        <>
          Sample · {list(xs)}
          {table([
            ["Mean", mean(xs)],
            ["Median", m],
            ["MAD", mad],
            ["Z-score", (a - mean(xs)) / sd(xs)],
            ["Modified Z", (0.6745 * (a - m)) / mad],
          ])}
        </>
      );
    }
    case "demoKernel": {
      const weights = normalize(
        seq(31).map((i) => Math.exp(-0.5 * ((i - 15) / a) ** 2)),
      );
      return (
        <>
          {picture(
            "Normalized Gaussian weights at offsets −15 to 15",
            weights.map((v, i) => (
              <rect
                key={i}
                fill={colors[0]}
                x={5 + i * 10}
                y={155 - 180 * v}
                width={9}
                height={180 * v}
              />
            )),
          )}
          Center weight · {fmt(weights[15])} · Sum {fmt(sum(weights))}
        </>
      );
    }
    case "demoHampel": {
      const xs = [4, 5, 4, 5, 6, b, 6, 5, 4, 5, 4],
        window = xs.slice(2, 9),
        m = quantile(window),
        limit = a * 1.4826 * quantile(window.map((x) => Math.abs(x - m))),
        replace = Math.abs(b - m) > limit;
      return (
        <>
          Local median {m} · Limit {fmt(limit)} ·{" "}
          {replace ? "Replaced" : "Retained"}
          <p>
            Filtered series ·{" "}
            {list(xs.map((v, i) => (i === 5 && replace ? m : v)))}
          </p>
        </>
      );
    }
    case "demoMoving":
    case "demoEma": {
      const ema = kind === "demoEma",
        xs = seq(ema ? 80 : 100).map((i) =>
          ema
            ? (i < 25 ? -0.65 : i < 52 ? 0.85 : 0) +
              0.28 * Math.sin(i * 2.1) +
              0.18 * Math.cos(i * 1.3)
            : Math.sin(i / 12) +
              0.35 * Math.cos(i / 5) +
              0.4 * Math.sin(i * 2.34) +
              0.22 * Math.cos(i * 1.31),
        );
      const ys: number[] = [];
      for (const [i, x] of xs.entries()) {
        ys.push(
          ema
            ? a * x + (1 - a) * (ys[i - 1] ?? x)
            : mean(xs.slice(Math.max(0, i - (a - 1) / 2), i + (a + 1) / 2)),
        );
      }
      return (
        <Plot
          samples={xs.length - 1}
          domain={[0, xs.length - 1, -2, 2]}
          curves={[
            ["Observed", (x) => xs[Math.round(x)]],
            [ema ? "EMA" : "Moving average", (x) => ys[Math.round(x)]],
          ]}
        />
      );
    }
    case "demoBinary": {
      const n = Math.ceil(Math.log2(a));
      return (
        <>
          {bars(["One-hot", "Binary"], [a, n])}Column reduction ·{" "}
          {pct(1 - n / a)}
        </>
      );
    }
    case "demoTarget":
      return bars(
        ["Prior", "Observed", "Smoothed"],
        [0.25, c, (b * c + 0.25 * a) / (b + a)],
      );
    case "demoCost":
      return (
        <>
          {bars(["Threshold", "Probability"], [a / (a + b), c])}Predict{" "}
          {c >= a / (a + b) ? "positive" : "negative"}
        </>
      );
    case "demoCoverage": {
      const coverage = 1 - (1 - c / b) ** a;
      return (
        <>
          Expected majority coverage · {pct(coverage)} ·{" "}
          {Math.round(coverage * b)} of {b} distinct observations
        </>
      );
    }
    case "demoSmote":
      return (
        <>
          {picture(
            "Synthetic point between two observations",
            <>
              <path d="M40 140 L280 20" stroke="currentColor" />
              {[0, 1, a].map((v, i) => (
                <circle
                  key={i}
                  cx={40 + 240 * v}
                  cy={140 - 120 * v}
                  r={i === 2 ? 5 : 9}
                  fill={colors[i === 2 ? 2 : 1]}
                />
              ))}
            </>,
          )}
          (2, 2) → ({list([2 + 6 * a, 2 + 4 * a])}) → (8, 6)
        </>
      );
    case "demoIntensity": {
      const ramp = seq(32).map((i) => i / 31),
        out = ramp.map(
          (x) => Math.min(1, Math.max(0, (a * x - 0.5) * b + 0.5)) ** c,
        );
      return (
        <>
          {picture(
            "Original ramp above, adjusted below",
            [ramp, out].map((row, j) =>
              row.map((v, i) => (
                <rect
                  key={i}
                  x={10 * i}
                  y={80 * j}
                  width={10}
                  height={76}
                  fill={"hsl(0 0% " + pct(v) + ")"}
                />
              )),
            ),
          )}
          Mean output · {fmt(mean(out))}
        </>
      );
    }
    case "demoErase":
    case "demoMix": {
      const erase = kind === "demoErase",
        side = Math.sqrt(erase ? a : 1 - a),
        x = (erase ? b : 0.5) * (1 - side) * 320,
        y = (erase ? c : 0.5) * (1 - side) * 160;
      return (
        <>
          {picture(
            erase ? "Masked region" : "Blended images",
            <>
              <rect width={320} height={160} fill={colors[1]} />
              <circle cx={130} cy={80} r={65} fill="#fff" />
              {erase || b ? (
                <rect
                  x={x}
                  y={y}
                  width={320 * side}
                  height={160 * side}
                  fill={erase ? "#333" : colors[2]}
                />
              ) : (
                <rect
                  width={320}
                  height={160}
                  opacity={1 - a}
                  fill={colors[2]}
                />
              )}
            </>,
          )}
          {erase ? "Erased" : "Image A"} · {pct(a)}
        </>
      );
    }
    case "demoSobel": {
      const t = (a * Math.PI) / 180,
        grid = seq(9).map((i) =>
          ((i % 3) - 1) * Math.cos(t) + (Math.floor(i / 3) - 1) * Math.sin(t) >=
          -1e-10
            ? b
            : 20,
        );
      const dot = (w: number[]) => sum(w.map((v, i) => v * grid[i])),
        x = dot([-1, 0, 1, -2, 0, 2, -1, 0, 1]),
        y = dot([-1, -2, -1, 0, 0, 0, 1, 2, 1]);
      return (
        <>
          {table(
            seq(3).map((i) => [
              "Row " + (i + 1),
              ...grid.slice(i * 3, i * 3 + 3),
            ]),
          )}
          Gx {x} · Gy {y} · Magnitude {fmt(Math.hypot(x, y))}
        </>
      );
    }
    case "demoBlur": {
      const weights = normalize(
        seq(49).map((i) =>
          Math.exp(
            -(((i % 7) - 3) ** 2 + (Math.floor(i / 7) - 3) ** 2) / (2 * a * a),
          ),
        ),
      );
      return (
        <>
          {picture(
            "7 by 7 Gaussian kernel",
            weights.map((v, i) => (
              <rect
                key={i}
                x={83 + (i % 7) * 22}
                y={3 + Math.floor(i / 7) * 22}
                width={21}
                height={21}
                fill={colors[0]}
                opacity={v / weights[24]}
              >
                <title>{fmt(v)}</title>
              </rect>
            )),
          )}
          Center weight · {fmt(weights[24])} · Sum {fmt(sum(weights))}
        </>
      );
    }
    case "demoPatch": {
      const n = Math.floor((16 - a) / b) + 1;
      return (
        <>
          {picture(
            "Patch positions on a 16 by 16 image",
            <>
              <rect
                x={88}
                y={8}
                width={144}
                height={144}
                stroke="currentColor"
                fill="none"
              />
              {seq(n * n).map((i) => (
                <rect
                  key={i}
                  x={88 + (i % n) * b * 9}
                  y={8 + Math.floor(i / n) * b * 9}
                  width={9 * a}
                  height={9 * a}
                  fill={colors[1]}
                  fillOpacity=".1"
                  stroke={colors[0]}
                />
              ))}
            </>,
          )}
          {n} × {n} = {n * n} patches
        </>
      );
    }
    case "demoPixel": {
      const w = [(1 - a) * (1 - b), a * (1 - b), (1 - a) * b, a * b],
        pixels = [40, 100, 160, 240];
      return (
        <>
          {bars(
            pixels.map((x) => "Pixel " + x),
            w,
          )}
          Bilinear value · {fmt(sum(w.map((v, i) => v * pixels[i])))}
        </>
      );
    }
    case "demoContrast": {
      const p = normalize(
        [0.85, 0.7, 0.45, 0.2].map((v) => Math.exp((v - 0.85) / a)),
      );
      return (
        <>
          {bars(["Positive", "Negative 1", "Negative 2", "Negative 3"], p)}Loss
          · {fmt(-Math.log(p[0]))}
        </>
      );
    }
    case "demoBpe":
      return bpe(a);
    case "demoTfidf": {
      const idf = Math.log(1001 / (a + 1)) + 1;
      return (
        <>
          1,000 documents · Smoothed IDF {fmt(idf)} · TF-IDF {fmt(b * idf)}
        </>
      );
    }
    case "demoTokens": {
      const tokens = [
        ["Unbelievable", "results", "!"],
        [..."Unbelievable results!"],
        ["Un", "believ", "able", "results", "!"],
      ][a];
      return (
        <>
          {tokens.length} tokens ·{" "}
          {tokens.map((x) => (x === " " ? "␣" : x)).join(" | ")}
        </>
      );
    }
    case "demoCramer": {
      const v =
        Math.abs(a * d - b * c) /
        Math.sqrt((a + b) * (c + d) * (a + c) * (b + d));
      return (
        <>
          {table([
            ["Group", "Class 1", "Class 2"],
            ["A", a, b],
            ["B", c, d],
          ])}
          χ² {fmt((a + b + c + d) * v * v)} · Cramér’s V {fmt(v)}
        </>
      );
    }
    case "demoEntropy": {
      const p = [a, ...seq(3).map(() => (1 - a) / 3)];
      return (
        <>
          {bars(["A", "B", "C", "D"], p)}Entropy ·{" "}
          {fmt(-sum(p.map((v) => v * Math.log2(v))))} bits
        </>
      );
    }
    case "demoRank":
      return bars(
        seq(8).map((i) => (i + 1 === a ? "Selected " : "Rank ") + (i + 1)),
        seq(8).map((i) => 1 / (i + 1)),
      );
    case "demoHuber":
      return (
        <Plot
          domain={[-4, 4, 0, 8]}
          curves={[
            ["Quadratic", (x) => (x * x) / 2],
            ["Absolute", Math.abs],
            [
              "Huber",
              (x) =>
                Math.abs(x) <= a ? (x * x) / 2 : a * (Math.abs(x) - a / 2),
            ],
          ]}
        />
      );
    default:
      throw new Error("Unknown topic lab " + kind);
  }
}
