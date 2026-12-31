import { Plot } from "./LabPlot";

function Bars({ entries }: { entries: [string, number][] }) {
  const maximum = Math.max(...entries.map(([, v]) => Math.abs(v)), 1e-9);
  return (
    <>
      {entries.map(([label, value]) => (
        <div key={label} className="row">
          <span className="w-32">{label}</span>
          <span className="flex-1">
            <span
              className="block h-3"
              style={{
                width: (Math.abs(value) / maximum) * 100 + "%",
                background: value < 0 ? "#dc8128" : "var(--accent)",
              }}
            />
          </span>
          <b>{+value.toFixed(4)}</b>
        </div>
      ))}
    </>
  );
}

function Candidates({
  limit,
  rows,
  unit,
}: {
  limit: number;
  rows: [string, number, number][];
  unit: string;
}) {
  const winner = rows
    .filter(([, cost]) => cost <= limit)
    .sort((a, b) => b[2] - a[2])[0];
  const max = Math.max(limit, ...rows.map(([, cost]) => cost));
  const scores = rows.map(([, , score]) => score);
  const low = Math.min(...scores),
    high = Math.max(...scores);
  const x = (cost: number) => 36 + (310 * cost) / max;
  return (
    <>
      <svg
        viewBox="0 0 380 180"
        role="img"
        aria-label={`Score by ${unit}. Shaded region meets the limit.`}
      >
        <rect
          x="36"
          width={x(limit) - 36}
          y="12"
          height="130"
          fill="var(--accent)"
          opacity=".12"
        />
        <path d="M36 12V142H346" stroke="currentColor" fill="none" />
        <path
          d={`M${x(limit)} 12V142`}
          stroke="var(--accent)"
          strokeDasharray="4 3"
        />
        <g fontSize="10" fill="currentColor">
          <text x="4" y="25">
            {high}
          </text>
          <text x="4" y="134">
            {low}
          </text>
          <text x="36" y="157">
            0
          </text>
          <text x="346" y="157" textAnchor="end">
            {max}
          </text>
          <text x="190" y="171" textAnchor="middle">
            {unit}
          </text>
          {rows.map(([name, cost, score]) => (
            <circle
              key={name}
              cx={x(cost)}
              cy={130 - (108 * (score - low)) / (high - low || 1)}
              r={name === winner?.[0] ? 7 : 4}
              fill={cost <= limit ? "var(--accent)" : "currentColor"}
            >
              <title>
                {name} · {cost} · {score}
              </title>
            </circle>
          ))}
        </g>
      </svg>
      <table>
        <thead>
          <tr>
            <th>Candidate</th>
            <th>{unit}</th>
            <th>Score</th>
          </tr>
        </thead>
        <tbody>
          {rows.map(([name, cost, score]) => (
            <tr
              key={name}
              style={
                name === winner?.[0]
                  ? { color: "var(--accent)", fontWeight: 700 }
                  : undefined
              }
            >
              <td>{name}</td>
              <td>{cost}</td>
              <td>
                {score}
                {score > 1 ? "%" : ""}
              </td>
            </tr>
          ))}
        </tbody>
      </table>
      {winner ? "Selected " + winner[0] : "No feasible candidate"}
    </>
  );
}
function acquisition(x: number, method: number, explore: number) {
  const mean = 0.37 + 0.1 * Math.cos(10 * x) + 0.08 * x;
  const deviation =
    0.022 +
    0.105 * Math.exp(-(((x - 0.82) / 0.14) ** 2)) +
    0.045 * Math.exp(-(((x - 0.03) / 0.11) ** 2));
  const delta = 0.28 - mean - 0.01 * explore,
    z = delta / deviation;
  const pdf = Math.exp((-z * z) / 2) / Math.sqrt(2 * Math.PI);
  const t = 1 / (1 + 0.2316419 * Math.abs(z));
  const q =
    pdf *
    (0.31938153 * t -
      0.356563782 * t * t +
      1.781477937 * t ** 3 -
      1.821255978 * t ** 4 +
      1.330274429 * t ** 5);
  const cdf = z >= 0 ? 1 - q : q;
  const utility =
    method === 1
      ? delta * cdf + deviation * pdf
      : method === 2
        ? cdf
        : explore * deviation - mean;
  return { x, mean, deviation, utility };
}

export function PipelineLab({
  kind,
  values: [a, b, c],
}: {
  kind: string;
  values: number[];
}) {
  switch (kind) {
    case "penalties":
      return (
        <Bars
          entries={[
            ["AIC", 2 * b],
            ["BIC", b * Math.log(a)],
          ]}
        />
      );
    case "adjusted":
      return (
        <>
          100 observations
          <Bars
            entries={[
              ["R²", a],
              ["Adjusted R²", 1 - ((1 - a) * 99) / (99 - b)],
            ]}
          />
        </>
      );
    case "learning": {
      const [train, validation] = [
        [
          [0.02, 0.04, 0.07, 0.09, 0.11],
          [0.48, 0.36, 0.29, 0.25, 0.22],
        ],
        [
          [0.24, 0.28, 0.29, 0.3, 0.3],
          [0.45, 0.37, 0.33, 0.32, 0.32],
        ],
        [
          [0.03, 0.05, 0.07, 0.08, 0.09],
          [0.35, 0.23, 0.16, 0.12, 0.1],
        ],
      ][a - 1];
      const interpolate = (ys: number[]) => (x: number) => {
        const sizes = [100, 250, 500, 750, 1000],
          i = sizes.findIndex((v) => v >= x);
        return i <= 0
          ? ys[0]
          : ys[i - 1] +
              ((ys[i] - ys[i - 1]) * (x - sizes[i - 1])) /
                (sizes[i] - sizes[i - 1]);
      };
      return (
        <>
          <Plot
            domain={[100, 1000, 0, 0.5]}
            samples={18}
            curves={[
              ["Training error", interpolate(train)],
              ["Validation error", interpolate(validation)],
            ]}
          />
          {
            [
              "A large gap suggests high variance. Try more data or regularization.",
              "Both errors stay high. Consider better features or a more expressive model.",
              "Both errors converge to a low value.",
            ][a - 1]
          }
        </>
      );
    }
    case "costs": {
      const A = 50 * a + 25 * b,
        B = 20 * a + 55 * b;
      return (
        <>
          <Bars
            entries={[
              ["Model A (₹)", A],
              ["Model B (₹)", B],
            ]}
          />
          {A === B
            ? "Equal cost"
            : A < B
              ? "Model A costs less"
              : "Model B costs less"}{" "}
          ·{" "}
          {a + b
            ? "Decision threshold " + (a / (a + b)).toFixed(3)
            : "No unique threshold"}
        </>
      );
    }
    case "fairness":
      return (
        <Candidates
          limit={a}
          unit="TPR disparity"
          rows={[
            ["A", 0.18, 94],
            ["B", 0.1, 92],
            ["C", 0.06, 90],
            ["D", 0.02, 86],
          ]}
        />
      );
    case "latency":
      return (
        <Candidates
          limit={a}
          unit="Latency (ms)"
          rows={[
            ["A", 30, 96],
            ["B", 15, 94],
            ["C", 5, 91],
          ]}
        />
      );
    case "budget":
      return (
        <Candidates
          limit={a}
          unit="Time (s)"
          rows={[
            ["Neural network", 200, 0.952],
            ["XGBoost-large", 100, 0.938],
            ["XGBoost-small", 40, 0.92],
            ["Random forest", 25, 0.902],
            ["LightGBM", 10, 0.891],
          ]}
        />
      );
    case "bagging":
      return (
        <Bars
          entries={[
            ["Single model", 1],
            ["Relative variance", b + (1 - b) / a],
          ]}
        />
      );
    case "ensembleWeight": {
      const variance = (w: number) => 4 * w * w + 9 * (1 - w) ** 2;
      return (
        <>
          <Plot
            domain={[0, 1, 0, 9]}
            curves={[["Variance by model 1 weight", variance]]}
            points={[[a, variance(a)]]}
            pointLabel="Selected weight"
          />
          Variance {variance(a).toFixed(4)}
        </>
      );
    }
    case "randomSearch": {
      const probability = (n: number) => 1 - (1 - a / 100) ** n;
      return (
        <>
          <Plot
            domain={[1, 300, 0, 1]}
            curves={[["Success probability by trial count", probability]]}
            points={[[b, probability(b)]]}
            pointLabel="Selected trials"
          />
          {(100 * probability(b)).toFixed(2)}% chance of finding a good
          configuration
        </>
      );
    }
    case "halving": {
      const stages = Array.from(
        { length: Math.floor(Math.log(81) / Math.log(a) + 1e-9) + 1 },
        (_, i) => [Math.floor(81 / a ** i), a ** i],
      );
      return (
        <>
          <Bars entries={stages.map(([n, r]) => [r + " units each", n])} />
          Total resource use {stages.reduce(
            (sum, [n, r]) => sum + n * r,
            0,
          )}{" "}
          units
        </>
      );
    }
    case "acquisition": {
      const sample = (x: number) => acquisition(x, a, b);
      const points = Array.from({ length: 101 }, (_, i) => sample(i / 100));
      const best = points.reduce((u, v) => (u.utility > v.utility ? u : v));
      const min = Math.min(...points.map((p) => p.utility));
      return (
        <>
          <Plot
            domain={[0, 1, 0, 0.8]}
            band
            curves={[
              ["Mean", (x) => sample(x).mean],
              ["±2σ", (x) => sample(x).mean - 2 * sample(x).deviation],
              ["Upper", (x) => sample(x).mean + 2 * sample(x).deviation],
            ]}
          />
          <Plot
            samples={100}
            domain={[0, 1, min, best.utility]}
            curves={[
              [
                [
                  "Expected improvement",
                  "Probability of improvement",
                  "Negative LCB",
                ][a - 1],
                (x) => sample(x).utility,
              ],
            ]}
            points={[[best.x, best.utility]]}
            pointLabel="Maximum"
          />
          Next configuration x = {best.x.toFixed(2)}
        </>
      );
    }
    case "annealing": {
      const probability = (t: number) => Math.exp(-b / t);
      return (
        <>
          <Plot
            domain={[0.05, 5, 0, 1]}
            curves={[["Acceptance probability by temperature", probability]]}
            points={[[a, probability(a)]]}
            pointLabel="Selected temperature"
          />
          {(100 * probability(a)).toFixed(2)}% acceptance probability
        </>
      );
    }
    case "mutation":
      return (
        <svg
          viewBox="0 0 340 190"
          role="img"
          aria-label="Add F times the displacement from x3 to x2 to x1"
        >
          <path d="M70 153L169 85" stroke="currentColor" />
          <path
            d={`M135 134l${99 * a} ${-68 * a}`}
            stroke="#dc8128"
            strokeWidth="3"
          />
          {[
            [70, 153],
            [169, 85],
            [135, 134],
            [135 + 99 * a, 134 - 68 * a],
          ].map(([x, y], i) => (
            <g key={i} fill="currentColor">
              <circle cx={x} cy={y} r="4" />
              <text
                x={x}
                y={i === 2 ? y + 19 : y - 10}
                textAnchor="middle"
                fontSize="12"
              >
                {["x₃", "x₂", "x₁", "Mutant"][i]}
              </text>
            </g>
          ))}
        </svg>
      );
    case "darts": {
      const weights = [a, b, c].map(Math.exp),
        sum = weights.reduce((x, y) => x + y);
      return (
        <Bars
          entries={weights.map((w, i) => [
            ["3×3 convolution", "Pooling", "Skip"][i],
            w / sum,
          ])}
        />
      );
    }
    case "stopping": {
      const losses = [
        0.83, 0.69, 0.58, 0.47, 0.39, 0.33, 0.29, 0.265, 0.25, 0.238, 0.231,
        0.234, 0.228, 0.235, 0.241, 0.25, 0.262, 0.275, 0.286, 0.301,
      ];
      let best = 0,
        stop = losses.length - 1;
      for (let i = 1; i < losses.length; i++) {
        if (losses[i] < losses[best] - b) best = i;
        else if (i - best >= a) {
          stop = i;
          break;
        }
      }
      return (
        <>
          <Plot
            samples={19}
            domain={[1, 20, 0, 0.9]}
            curves={[
              [
                "Training loss",
                (x) => 0.83 * Math.exp(-(x - 1) * 0.17) + 0.035,
              ],
              ["Validation loss", (x) => losses[Math.round(x) - 1]],
            ]}
            points={[
              [best + 1, losses[best]],
              [stop + 1, losses[stop]],
            ]}
            pointLabel="Best and final epochs"
          />
          End at epoch {stop + 1}. Restore epoch {best + 1} with loss{" "}
          {losses[best]}.
        </>
      );
    }
    case "percentile": {
      const history = [
          0.18, 0.22, 0.25, 0.28, 0.3, 0.33, 0.37, 0.42, 0.46, 0.51,
        ],
        q = (a / 100) * (history.length - 1),
        i = Math.floor(q),
        threshold = history[i] + (history[i + 1] - history[i]) * (q - i);
      return (
        <>
          <svg
            viewBox="0 0 380 78"
            role="img"
            aria-label="Historical losses, cutoff and current trial"
          >
            <path d="M20 40H360" stroke="currentColor" />
            {history.map((loss) => (
              <circle
                key={loss}
                cx={20 + (loss - 0.1) * 680}
                cy="40"
                r="4"
                fill="currentColor"
              >
                <title>{loss}</title>
              </circle>
            ))}
            <path
              d={`M${20 + (threshold - 0.1) * 680} 10v52`}
              stroke="var(--accent)"
              strokeWidth="2"
            />
            <circle cx={20 + (b - 0.1) * 680} cy="22" r="6" fill="#dc8128" />
            <text
              x="190"
              y="75"
              textAnchor="middle"
              fill="currentColor"
              fontSize="11"
            >
              Historical losses · orange marks the current trial
            </text>
          </svg>
          <Bars
            entries={[
              ["Threshold", threshold],
              ["Trial loss", b],
            ]}
          />
          {b > threshold ? "Prune trial" : "Continue training"}
        </>
      );
    }
  }
}
