import { lazy, Suspense, useState } from "react";
import {
  controls,
  betaDensity,
  majority,
  posterior,
  observations,
  stump,
  targets,
} from "@/lib/examples";
import { Plot, colors } from "./LabPlot";
import { BayesianLab, bayesianOptions } from "./BayesianLab";
const extraLabKinds = new Set([
  "kdeBandwidth",
  "kdeKernels",
  "kdeCurse",
  "parzenWindow",
  "gmmDensity",
  "emDensity",
  "affineFlow",
  "jacobianArea",
  "anomalyCutoff",
  "iforestScore",
  "lofRatio",
  "mahalanobis",
  "ecodTail",
  "baseRate",
  "hybridScore",
  "vaeKl",
  "boltzmannTemp",
  "emGenerative",
  "bmActivation",
]);

const DeepLearningLab = lazy(() => import("./DeepLearningLab").then(m => ({ default: m.DeepLearningLab })));
const ReinforcementLab = lazy(() => import("./ReinforcementLab").then(m => ({ default: m.ReinforcementLab })));
const TopicLab = lazy(() => import("./TopicLab").then(m => ({ default: m.TopicLab })));
const PipelineLab = lazy(() => import("./PipelineLab").then(m => ({ default: m.PipelineLab })));
const UnsupervisedLab = lazy(() => import("./UnsupervisedLab").then(m => ({ default: m.UnsupervisedLab })));
const UnsupervisedExtrasLab = lazy(() => import("./UnsupervisedExtrasLab").then(m => ({ default: m.UnsupervisedExtrasLab })));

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
    case "betaUpdate": {
      const prior = betaDensity(a, b);
      const updated = betaDensity(a + c, b + d);
      const peak = Math.max(...Array.from({ length: 201 }, (_, i) =>
        Math.max(prior(i / 200), updated(i / 200)),
      ));
      return (
        <>
          <Plot
            domain={[0, 1, 0, peak * 1.12]}
            samples={200}
            curves={[["Prior", prior], ["Posterior", updated]]}
          />
          <p>
            Posterior Beta({a + c}, {b + d}) · Mean {((a + c) / (a + b + c + d)).toFixed(4)}
          </p>
        </>
      );
    }
    case "quadraticDescent": {
      const steps = Array.from({ length: 7 }, (_, i) => {
        const w = 3.5 * (1 - 2 * a) ** i;
        return [w, w * w];
      });
      return (
        <>
          <Plot
            domain={[-4, 4, 0, 16]}
            curves={[["Loss L(w) = w²", (w) => w * w]]}
            points={steps}
            pointLabel="Parameter updates"
            connectPoints
          />
          <p>Initial loss 12.2500 · Loss after 6 updates {steps[6][1].toFixed(4)}</p>
          <details>
            <summary>Inspect each update</summary>
            <table>
              <thead>
                <tr><th>Step</th><th>Parameter w</th><th>Loss</th></tr>
              </thead>
              <tbody>
                {steps.map(([w, loss], i) => (
                  <tr key={i}>
                    <td>{i}</td><td>{w.toFixed(4)}</td><td>{loss.toFixed(4)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </details>
        </>
      );
    }
    case "penalties":
    case "adjusted":
    case "learning":
    case "costs":
    case "fairness":
    case "bagging":
    case "budget":
    case "ensembleWeight":
    case "randomSearch":
    case "halving":
    case "acquisition":
    case "annealing":
    case "mutation":
    case "darts":
    case "stopping":
    case "percentile":
    case "latency":
      return <PipelineLab kind={kind} values={[a, b, c]} />;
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
      const nearest = pts
        .map((_, i) => i)
        .sort((i, j) => distances[i] - distances[j])
        .slice(0, b);
      const r = radius ? c : distances[nearest[b - 1]];
      const left = Math.min(0, a - r - 4),
        top = Math.min(0, 96 - r);
      const counts = [0, 0];
      const dots = pts.map(([x, y], i) => {
        const cls = i < 7 || i === 14 ? 0 : 1,
          chosen = radius ? distances[i] <= r : nearest.includes(i);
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
            viewBox={[
              left,
              top,
              Math.max(300, a + r + 4) - left,
              200 - 2 * top,
            ].join(" ")}
          >
            <circle
              cx={a}
              cy="100"
              r={r}
              fill="none"
              stroke="currentColor"
              strokeDasharray="4 2"
            />
            {pts.map(
              ([x, y], i) =>
                (radius ? distances[i] <= r : nearest.includes(i)) && (
                  <line
                    key={i}
                    x1={a}
                    y1={100}
                    x2={x}
                    y2={y}
                    stroke="currentColor"
                    opacity=".28"
                  />
                ),
            )}
            {dots}
            <path
              d={"M" + a + " 92v16m-8 -8h16"}
              stroke="currentColor"
              strokeWidth="3"
            />
          </svg>
          <div>
            Query (+) · <span style={{ color: colors[0] }}>●</span> Class A{" "}
            {counts[0]} · <span style={{ color: colors[1] }}>●</span> Class B{" "}
            {counts[1]} ·{" "}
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
            points={[[b, v(b)]]}
            pointLabel="Selected ensemble"
            curves={[["Relative ensemble variance", v]]}
          />
          Relative variance {v(b).toFixed(4)} · Variance reduction{" "}
          {pct(1 - v(b))}
        </>
      );
    }
    case "vote": {
      const accuracy = majority(a, b);
      return (
        <>
          {[a, accuracy].map((value, i) => (
            <div key={i}>
              {i
                ? "Majority-vote accuracy under independence"
                : "Individual accuracy"}{" "}
              {pct(value)}
              <div className="h-3 rounded bg-[var(--rule)]">
                <div
                  className="h-full rounded"
                  style={{
                    width: pct(value),
                    background: i ? "var(--accent)" : "var(--muted)",
                  }}
                />
              </div>
            </div>
          ))}
        </>
      );
    }
    case "boost": {
      const { f, error } = stump(a, b);
      return (
        <>
          <Plot
            domain={[1, 5, 0, 10]}
            samples={4}
            curves={[["Predictions", (x) => f[x - 1]]]}
            points={targets.map((y, i) => [i + 1, y])}
            pointLabel="Observed targets"
            residuals
          />
          Mean squared error {error.toFixed(4)}
        </>
      );
    }
    case "gain": {
      const gain =
        0.5 * ((a * a + b * b) / (5 + c) - (a + b) ** 2 / (10 + c)) - d;
      return (
        <>
          Optimal left weight {(-a / (5 + c)).toFixed(3)} · Optimal right weight{" "}
          {(-b / (5 + c)).toFixed(3)}
          <br />
          Split gain {gain.toFixed(3)} ·{" "}
          {gain > 0 ? "Improves objective" : "No positive gain"}
        </>
      );
    }
    case "normal":
      return (
        <>
          <Plot
            domain={[-7, 7, 0, 1]}
            interval={[a - 1.96 * b, a + 1.96 * b]}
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
          Relative magnitude after 20 layers {(a ** 20).toPrecision(4)} ·{" "}
          {a < 1 ? "Vanishing" : a > 1 ? "Exploding" : "Stable"}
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
      return extraLabKinds.has(kind) ? (
        <UnsupervisedExtrasLab kind={kind} values={[a, b, c, d]} />
      ) : (
        <UnsupervisedLab kind={kind} values={[a, b, c, d]} />
      );
  }
}
export function Lab({ kind }: { kind: string }) {
  return <Suspense fallback={<p role="status">Loading example…</p>}><Controls kind={kind} /></Suspense>;
}
function Controls({ kind }: { kind: string }) {
  const fields = controls[kind],
    initial = fields.map((f) => f[1]);
  const [revision, reset] = useState(0);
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
            reset((n) => n + 1);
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
      {fields.map(([name, , min, max, step], i) => {
        const options = kind === "demoTokens" ? ["Word", "Character", "Subword"]
          : kind === "demoPool" ? ["Sum", "Mean", "Maximum"]
          : kind.startsWith("demo") && min === 0 && max === 1 && !step ? ["Off", "On"]
          : bayesianOptions(kind, i);
        if (options) return (
          <label key={name} className="row">
            {name}
            <select value={values[i]} onChange={(e) =>
              update(values.map((v, j) => i === j ? +e.target.value : v))
            }>
              {options.map((option, index) => (
                <option key={option} value={index}>{option}</option>
              ))}
            </select>
          </label>
        );
        return kind === "neighbors" && i === (radius ? 1 : 2) ? null : (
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
        );
      })}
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
        {kind.startsWith("demo") ? (
          <TopicLab key={revision} kind={kind} values={values} />
        ) : kind.startsWith("bayes") ? (
          <BayesianLab kind={kind} values={values} />
        ) : kind.startsWith("dl") ? (
          <DeepLearningLab kind={kind} values={values} />
        ) : kind.startsWith("rl") ? (
          <ReinforcementLab kind={kind} values={values} />
        ) : (
          <Result kind={kind} values={values} radius={radius} />
        )}
      </div>
    </>
  );
}
