import { useState } from "react";
import { UnsupervisedLab } from "./UnsupervisedLab";
import {
  controls,
  majority,
  posterior,
  observations,
  stump,
  targets,
} from "@/lib/examples";
const colors = ["var(--accent)", "#6286de", "#dc8128", "#b673bf"];
function Plot({
  domain,
  curves,
  points = [],
  samples = 120,
  band = false,
}: {
  domain: number[];
  curves: [string, (x: number) => number][];
  points?: number[][];
  samples?: number;
  band?: boolean;
}) {
  const [x1, x2, y1, y2] = domain;
  const X = (x: number) => 40 + (330 * (x - x1)) / (x2 - x1),
    Y = (y: number) => 170 - (152 * (y - y1)) / (y2 - y1);
  const paths = curves.map(([, fn]) =>
    Array.from({ length: samples + 1 }, (_, i) => {
      const x = x1 + ((x2 - x1) * i) / samples;
      return X(x).toFixed(2) + "," + Y(fn(x)).toFixed(2);
    }),
  );
  return (
    <>
      <svg
        role="img"
        aria-label={curves.map(([s]) => s).join(", ")}
        viewBox="0 0 390 202"
      >
        <g fill="currentColor" fontSize="11">
          {[0, 0.5, 1].map((i) => (
            <g key={i}>
              <text x={40 + 330 * i} y={189} textAnchor="middle">
                {+(x1 + i * (x2 - x1)).toFixed(2)}
              </text>
              <text x="32" y={174 - 152 * i} textAnchor="end">
                {+(y1 + i * (y2 - y1)).toFixed(2)}
              </text>
              <path
                stroke="var(--rule)"
                d={
                  "M40 " +
                  (170 - 152 * i) +
                  "h330 M" +
                  (40 + 330 * i) +
                  " 18v152"
                }
              />
            </g>
          ))}
        </g>
        {band && (
          <polygon
            points={[...paths[1], ...paths[2].slice().reverse()].join(" ")}
            fill={colors[1]}
            opacity=".15"
          />
        )}
        {paths.map((p, i) => (
          <polyline
            key={i}
            fill="none"
            stroke={colors[band && i ? 1 : i]}
            strokeWidth="2"
            strokeDasharray={
              i ? (i === 1 ? "6 3" : band ? "6 3" : "2 3") : undefined
            }
            points={p.join(" ")}
          />
        ))}
        {points.map(([x, y], i) => (
          <circle key={i} cx={X(x)} cy={Y(y)} r="3" fill="currentColor">
            <title>{x + ", " + y}</title>
          </circle>
        ))}
      </svg>
      <div className="legend">
        {curves.map(([s], i) =>
          band && i === 2 ? null : (
            <span key={s} style={{ borderColor: colors[i] }}>
              {s}
            </span>
          ),
        )}
        {points.length > 0 && <span>Training data</span>}
      </div>
    </>
  );
}
const pct = (v: number) => (100 * v).toFixed(2) + "%";
function Result({
  kind,
  values: [a, b, c, d],
  radius,
}: {
  kind: string;
  values: number[];
  radius: boolean;
}) {
  switch (kind) {
    case "shrinkage": {
      const soft = (t: number) => Math.sign(b) * Math.max(0, Math.abs(b) - t);
      return (
        <>
          {[b, b / (1 + a), soft(a), soft(a * c) / (1 + a * (1 - c))].map(
            (v, i) => (
              <div className="row" key={i}>
                <span className="w-24">
                  {["OLS", "Ridge", "Lasso", "Elastic Net"][i]}
                </span>
                <span
                  className="relative flex-1 h-4 border-x"
                  style={{ background: "var(--rule)" }}
                >
                  <span
                    className="absolute inset-y-0"
                    style={{
                      background: colors[i],
                      left: 50 + (Math.min(0, v) * 100) / 6 + "%",
                      width: (Math.abs(v) * 100) / 6 + "%",
                    }}
                  />
                </span>
                <span className="w-16 text-right">{v.toFixed(3)}</span>
              </div>
            ),
          )}
        </>
      );
    }
    case "neighbors": {
      const pts = [
        [48, 48],
        [75, 71],
        [87, 42],
        [115, 83],
        [110, 125],
        [67, 129],
        [135, 50],
        [195, 49],
        [177, 90],
        [222, 83],
        [246, 46],
        [250, 139],
        [195, 141],
        [152, 150],
        [145, 103],
      ];
      const distances = pts.map(([x, y]) => Math.hypot(x - a, y - 100));
      const r = radius ? c : [...distances].sort((x, y) => x - y)[b - 1];
      const counts = [0, 0];
      const dots = pts.map(([x, y], i) => {
        const cls = i < 7 || i === 14 ? 0 : 1,
          chosen = distances[i] <= r;
        if (chosen) counts[cls]++;
        return (
          <circle
            key={i}
            cx={x}
            cy={y}
            fill={colors[cls]}
            r={chosen ? 6 : 4}
            stroke={chosen ? "currentColor" : "none"}
          />
        );
      });
      return (
        <>
          <svg
            role="img"
            aria-label="Query neighborhood with selected observations outlined"
            viewBox="0 0 300 195"
          >
            <circle
              cx={a}
              cy="100"
              r={r}
              fill="none"
              stroke="currentColor"
              strokeDasharray="4 2"
            />
            {dots}
            <path
              d={"M" + a + " 92v16m-8 -8h16"}
              stroke="currentColor"
              strokeWidth="3"
            />
          </svg>
          <div>
            Query (+) · Class A {counts[0]} · Class B {counts[1]} ·{" "}
            {counts[0] === counts[1]
              ? counts[0]
                ? "Tie"
                : "No neighbors"
              : counts[0] > counts[1]
                ? "Class A"
                : "Class B"}
          </div>
        </>
      );
    }
    case "process": {
      const predict = posterior(a, b);
      return (
        <Plot
          domain={[-3, 3, -3, 3]}
          points={observations}
          band
          curves={[
            ["Posterior mean", (x) => predict(x).mean],
            [
              "95% pointwise interval",
              (x) => predict(x).mean + 1.96 * predict(x).sd,
            ],
            ["Lower bound", (x) => predict(x).mean - 1.96 * predict(x).sd],
          ]}
        />
      );
    }
    case "loss":
      return (
        <Plot
          domain={[-2, 2, 0, 4]}
          curves={[
            ["Squared", (x) => x * x],
            ["Absolute", Math.abs],
            ["ε-insensitive", (x) => Math.max(0, Math.abs(x) - a)],
          ]}
        />
      );
    case "gamma":
      return (
        <>
          <Plot
            domain={[-3, 3, 0, 1]}
            curves={[["RBF kernel", (x) => Math.exp(-a * x * x)]]}
          />
          Length scale {(1 / Math.sqrt(2 * a)).toFixed(3)}
        </>
      );
    case "variance": {
      const v = (m: number) => a + (1 - a) / m;
      return (
        <>
          <Plot
            domain={[1, 100, 0, 1]}
            samples={99}
            curves={[["Relative ensemble variance", v]]}
          />
          Relative variance {v(b).toFixed(4)} · Variance reduction{" "}
          {pct(1 - v(b))}
        </>
      );
    }
    case "vote":
      return (
        <>
          Individual accuracy {pct(a)}
          <br />
          Majority-vote accuracy under independence {pct(majority(a, b))}
        </>
      );
    case "boost": {
      const { f, error } = stump(a, b);
      return (
        <>
          <Plot
            domain={[1, 5, -4, 8]}
            samples={4}
            curves={[
              ["Observed targets", (x) => targets[x - 1]],
              ["Predictions", (x) => f[x - 1]],
              ["Residuals", (x) => targets[x - 1] - f[x - 1]],
            ]}
          />
          Mean squared error {error.toFixed(4)}
        </>
      );
    }
    case "gain":
      return (
        <>
          Optimal left weight {(-a / (5 + c)).toFixed(3)} · Optimal right weight{" "}
          {(-b / (5 + c)).toFixed(3)}
          <br />
          Split gain{" "}
          {(
            0.5 * ((a * a + b * b) / (5 + c) - (a + b) ** 2 / (10 + c)) -
            d
          ).toFixed(3)}
        </>
      );
    case "normal":
      return (
        <>
          <Plot
            domain={[-7, 7, 0, 1]}
            samples={300}
            curves={[
              [
                "Gaussian · normalized peak",
                (x) => Math.exp(-((x - a) ** 2) / (2 * b * b)),
              ],
            ]}
          />
          95% prediction interval [{(a - 1.96 * b).toFixed(3)},{" "}
          {(a + 1.96 * b).toFixed(3)}]
        </>
      );
    case "parameters":
      return (
        <>
          Network architecture {[a, ...Array(c).fill(b), d].join(" → ")}
          <br />
          Total trainable parameters{" "}
          {((a + 1) * b + (c - 1) * (b + 1) * b + (b + 1) * d).toLocaleString(
            "en-US",
          )}
        </>
      );
    case "gradient":
      return (
        <>
          <Plot
            domain={[0, 20, -7, 4]}
            samples={20}
            curves={[["Log₁₀ relative magnitude", (x) => x * Math.log10(a)]]}
          />
          Relative magnitude after 20 layers {(a ** 20).toPrecision(4)}
        </>
      );
    case "basis": {
      const r = (center: number) => (x: number) =>
        Math.exp(-((x - center) ** 2) / (2 * a * a));
      return (
        <Plot
          domain={[-4, 4, -1, 1.5]}
          curves={[
            ["Center −2", r(-2)],
            ["Center 0", r(0)],
            ["Center 2", r(2)],
            ["Output", (x) => 0.9 * r(-2)(x) - 0.6 * r(0)(x) + 0.8 * r(2)(x)],
          ]}
        />
      );
    }
    default:
      return <UnsupervisedLab kind={kind} values={[a, b, c, d]} />;
  }
}
export function Lab({ kind }: { kind: string }) {
  const fields = controls[kind],
    initial = fields.map((f) => f[1]);
  const [values, update] = useState(initial),
    [radius, mode] = useState(false);
  return (
    <>
      <div className="row">
        <strong>Interactive example</strong>
        <button
          className="btn"
          onClick={() => {
            update(initial);
            mode(false);
          }}
        >
          Reset
        </button>
      </div>
      {kind === "neighbors" && (
        <select
          aria-label="Neighborhood method"
          value={radius ? "radius" : "knn"}
          onChange={(e) => mode(e.target.value === "radius")}
        >
          <option value="knn">KNN</option>
          <option value="radius">Radius Neighbors</option>
        </select>
      )}
      {fields.map(([name, , min, max, step], i) =>
        kind === "neighbors" && i === (radius ? 1 : 2) ? null : (
          <label key={name}>
            <span className="row">
              {name}
              <b>{values[i]}</b>
            </span>
            <input
              aria-label={name}
              type="range"
              min={min}
              max={
                kind === "compress" && i === 2
                  ? Math.min(max, values[0], values[1])
                  : max
              }
              step={step || 1}
              value={values[i]}
              onChange={(e) => {
                const next = values.map((v, j) =>
                  j === i ? +e.target.value : v,
                );
                if (kind === "compress") next[2] = Math.min(...next);
                update(next);
              }}
            />
          </label>
        ),
      )}
      {kind === "centroids" && (
        <button
          className="btn"
          disabled={values[0] >= 8}
          onClick={() => update([values[0] + 1])}
        >
          Next iteration
        </button>
      )}
      <div className="lab-result" aria-live="polite">
        <Result kind={kind} values={values} radius={radius} />
      </div>
    </>
  );
}
