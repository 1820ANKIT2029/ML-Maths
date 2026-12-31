const fmt = (v: number) => String(+v.toFixed(4));
const sum = (a: number[]) => a.reduce((s, v) => s + v, 0);
const normalize = (a: number[]) => a.map((v) => v / sum(a));
const softmax = (a: number[]) =>
  normalize(a.map((v) => Math.exp(v - Math.max(...a))));
const sequence = (n: number, fn: (i: number) => number) =>
  Array.from({ length: n }, (_, i) => fn(i));
const teal = "var(--accent)",
  orange = "#d97706";

function Bars({
  values,
  labels,
  percent = false,
  baseline,
  domain,
}: {
  values: number[];
  labels?: string[];
  percent?: boolean;
  baseline?: number[];
  domain?: [number, number];
}) {
  const all = values.concat(baseline ?? []),
    min = domain?.[0] ?? Math.min(0, ...all),
    max = domain?.[1] ?? Math.max(percent ? 1 : 0, ...all),
    span = max - min || 1;
  const pos = (x: number) => (100 * (x - min)) / span + "%";
  return (
    <div>
      {values.map((v, i) => (
        <div key={i} style={{ marginBlock: 8 }}>
          <div className="row">
            <span>{labels?.[i] ?? "Action " + (i + 1)}</span>
            <b>
              {[...(baseline ? [baseline[i]] : []), v]
                .map((x) => (percent ? fmt(x * 100) + "%" : fmt(x)))
                .join(" → ")}
            </b>
          </div>
          <div
            aria-hidden="true"
            style={{
              position: "relative",
              height: 9,
              background: "var(--rule)",
            }}
          >
            {min < 0 && (
              <span
                style={{
                  position: "absolute",
                  left: pos(0),
                  height: "100%",
                  borderLeft: "1px solid currentColor",
                }}
              />
            )}
            <div
              style={{
                position: "absolute",
                left: pos(Math.min(0, v)),
                width: (100 * Math.abs(v)) / span + "%",
                height: "100%",
                background: v < 0 ? orange : teal,
              }}
            />
            {baseline && (
              <span
                style={{
                  position: "absolute",
                  left: pos(baseline[i]),
                  borderLeft: "2px solid currentColor",
                  height: "100%",
                }}
              />
            )}
          </div>
        </div>
      ))}
    </div>
  );
}
function Curve({
  values,
  x0 = 0,
  x1 = values.length - 1,
  label,
  compare,
  marker,
  limit,
}: {
  values: number[];
  x0?: number;
  x1?: number;
  label: string;
  compare?: number[];
  marker?: number;
  limit?: number;
}) {
  const all = values.concat(compare ?? []),
    lo = Math.min(0, ...all),
    hi = Math.max(limit ?? 0, ...all) || 1;
  const X = (i: number) => 50 + (260 * i) / (values.length - 1),
    Y = (v: number) => 145 - (122 * (v - lo)) / (hi - lo);
  return (
    <svg
      viewBox="0 0 340 188"
      role="img"
      aria-label={label + " from " + x0 + " to " + x1}
      fontSize="11"
      fill="currentColor"
    >
      <path
        d={"M50 19V145 M50 " + Y(0) + "H310"}
        stroke="currentColor"
        fill="none"
        opacity=".5"
      />
      {[lo, hi].map((v) => (
        <text key={v} x="46" y={Y(v) + 4} textAnchor="end">
          {+v.toPrecision(3)}
        </text>
      ))}
      {[x0, (x0 + x1) / 2, x1].map((v, i) => (
        <text key={i} x={50 + i * 130} y="160" textAnchor="middle">
          {v}
        </text>
      ))}
      <text x="180" y="181" textAnchor="middle">
        {label}
      </text>
      {[values, compare].map(
        (ys, i) =>
          ys && (
            <polyline
              key={i}
              points={ys.map((v, j) => [X(j), Y(v)].join(",")).join(" ")}
              fill="none"
              strokeWidth={i ? 1.6 : 2.6}
              stroke={i ? orange : teal}
              strokeDasharray={i ? "5 4" : undefined}
            />
          ),
      )}
      {marker !== undefined && (
        <circle cx={X(marker)} cy={Y(values[marker])} r="4" fill={orange} />
      )}
    </svg>
  );
}
function Tree({ step }: { step: number }) {
  const nodes = [
    [170, 25, 10],
    [85, 75, 6],
    [255, 75, 4],
    [45, 125, 4],
    [125, 125, 2],
    [215, 125, 2],
    [295, 125, 2],
  ];
  if (step) nodes.push([125, 175, 0]);
  return (
    <>
      <svg
        viewBox="0 0 340 222"
        role="img"
        aria-label="Search tree with visit counts"
      >
        {nodes.slice(1).map(([x, y], i) => {
          const [u, v] = nodes[i === 6 ? 4 : Math.floor(i / 2)];
          return (
            <line
              key={i}
              x1={u}
              y1={v}
              x2={x}
              y2={y}
              stroke={[0, 3, 6].includes(i) ? teal : "#94a3b8"}
              strokeWidth={2}
            />
          );
        })}
        {nodes.map(([x, y, n], i) => {
          const active = [0, 1, 4, 7].includes(i);
          return (
            <g key={i}>
              <circle
                cx={x}
                cy={y}
                r="16"
                fill={active ? "#08776e" : "#e2e8f0"}
              />
              <text
                x={x}
                y={y + 4}
                fontSize="12"
                textAnchor="middle"
                fill={active ? "white" : "#17314a"}
              >
                {n + Number(active && step === 3)}
              </text>
            </g>
          );
        })}
        {step >= 2 && (
          <text
            x="125"
            y="214"
            textAnchor="middle"
            fontSize="12"
            fill="currentColor"
          >
            Rollout
          </text>
        )}
      </svg>
      {
        [
          "Selection · Follow the highlighted branch using UCT.",
          "Expansion · Add an unvisited child.",
          "Simulation · Estimate the return from the new child.",
          "Backup · Update the selected path. Root visits increase from 10 to 11.",
        ][step]
      }
    </>
  );
}
export function ReinforcementLab({
  kind,
  values: [a, b, c, d, e],
}: {
  kind: string;
  values: number[];
}) {
  switch (kind) {
    case "rlTree":
      return <Tree step={a} />;
    case "rlValue": {
      const v = (a / 100) * b + (1 - a / 100) * c;
      return (
        <>
          <Bars labels={["Q₁", "Q₂", "State value"]} values={[b, c, v]} />
          Advantages {fmt(b - v)} and {fmt(c - v)}
        </>
      );
    }
    case "rlExplore":
      return (
        <Bars
          percent
          labels={["Best action", "Action 2", "Action 3", "Action 4"]}
          values={[1 - (3 * a) / 4, a / 4, a / 4, a / 4]}
        />
      );
    case "rlDiscount":
      return (
        <>
          <Curve
            values={sequence(31, (i) => a ** i)}
            label="Discount weight by future step"
          />
          Weight at step 10 · {fmt(a ** 10)}
          <br />
          Effective horizon · {a === 1 ? "∞" : fmt(1 / (1 - a))}
        </>
      );
    case "rlQ": {
      const target = b + e * c;
      return (
        <Bars
          labels={["TD target", "TD error", "Updated Q"]}
          values={[target, target - a, a + d * (target - a)]}
        />
      );
    }
    case "rlBias":
      return (
        <>
          <Curve
            label="Expected maximum versus noise σ"
            x1={5}
            values={sequence(51, (i) => i / 10 / Math.sqrt(Math.PI))}
            marker={Math.round(a * 10)}
          />
          Expected maximization bias · {fmt(a / Math.sqrt(Math.PI))}
        </>
      );
    case "rlDuel": {
      const avg = (b + c + d) / 3;
      return (
        <>
          Mean advantage · {fmt(avg)}
          <Bars values={[b, c, d].map((v) => a + v - avg)} />
        </>
      );
    }
    case "rlReplay": {
      const errors = [0.2, 1, 3, 6, 10],
        p = normalize(errors.map((x) => (x + 0.001) ** a));
      return (
        <>
          <Bars values={p} percent labels={errors.map((x) => "|δ| = " + x)} />
          Normalized importance weights ·{" "}
          {p.map((x) => fmt((p[0] / x) ** b)).join(", ")}
        </>
      );
    }
    case "rlAtom":
      return (
        <Bars
          percent
          values={sequence(11, (i) => Math.max(0, 1 - Math.abs(i - a)))}
          labels={sequence(11, (i) => i).map((i) => "Atom " + i)}
        />
      );
    case "rlQuantile":
      return (
        <>
          <Curve
            x0={-5}
            x1={5}
              limit={5}
            values={[5 * (1 - a), 0, 5 * a]}
            label="Quantile loss versus prediction error"
          />
          Underprediction slope · {fmt(a)}
          <br />
          Overprediction penalty per unit · {fmt(1 - a)}
        </>
      );
    case "rlGradient": {
      const p = [0.4, 0.35, 0.25];
      return (
        <Bars
          percent
          baseline={p}
          values={softmax(
            p.map((v, i) => Math.log(v) + a * b * (Number(i === 0) - v)),
          )}
        />
      );
    }
    case "rlClip": {
      const raw = sequence(41, (i) => (i / 20) * a),
        clip = raw.map((v, i) =>
          Math.min(v, a * Math.max(1 - b, Math.min(1 + b, i / 20))),
        );
      return (
        <>
          <Curve
            label="Objective versus probability ratio"
            x1={2}
            values={clip}
            compare={raw}
            marker={Math.round(c * 20)}
          />
          Unclipped (dashed) · {fmt(c * a)}
          <br />
          PPO surrogate · {fmt(clip[Math.round(c * 20)])}
        </>
      );
    }
    case "rlEntropy": {
      const q = [2, 4, 6, 8],
        p = softmax(q.map((x) => x / a));
      return (
        <>
          <Bars values={p} percent labels={q.map((x) => "Q = " + x)} />
          Entropy · {fmt(-sum(p.map((x) => x * Math.log(x))))} nats
          <br />
          Soft value ·{" "}
          {fmt(8 + a * Math.log(sum(q.map((x) => Math.exp((x - 8) / a)))))}
        </>
      );
    }
    case "rlTarget": {
      const v = sequence(51, (i) => 10 * (1 - (1 - a) ** i));
      return (
        <>
          <Curve
            label="Target parameter by update"
            values={v}
            compare={v.map(() => 10)}
          />
          Starting at 0, tracking 10 (dashed). After 50 steps · {fmt(v[50])}
        </>
      );
    }
    case "rlError": {
      const v = sequence(c + 1, (i) => sum(sequence(i, (j) => a * b ** j)));
      return (
        <>
          <Curve label="State error bound by planning step" values={v} />
          Accumulated error bound · {fmt(v[c])}
        </>
      );
    }
    case "rlPlan":
      return (
        <Bars
          values={[a, a * b, a * (1 + b)]}
          labels={["Direct updates", "Simulated updates", "Total updates"]}
        />
      );
    case "rlPuct": {
      const q = [0.8, 0.6, 0.4],
        p = [0.3, 0.5, 0.2],
        n = [30, 10, 2],
        v = q.map((x, i) => x + (a * p[i] * Math.sqrt(42)) / (1 + n[i]));
      return (
        <>
          <Bars
            values={v}
            labels={q.map(
              (x, i) => `A${i + 1} · Q ${x}, prior ${p[i]}, visits ${n[i]}`,
            )}
          />
          Selected action · A{1 + v.indexOf(Math.max(...v))}
        </>
      );
    }
    case "rlBound": {
      const v = sequence(
        31,
        (i) => 2 * sum(sequence(i, (t) => b ** t * Math.min(1, t * a))),
      );
      return (
        <>
          <Curve
            label="Return error bound by rollout length"
            values={v}
            marker={c}
          />
          Bound at step {c} with maximum reward 1 · {fmt(v[c])}
        </>
      );
    }
    case "rlMpc": {
      const y = (i: number) => 160 - i * 19 + (i % 2) * 5;
      return (
        <>
          <svg
            viewBox="0 0 340 210"
            role="img"
            aria-label="Four-step receding horizon"
          >
            <rect
              x={30 + a * 35}
              y="15"
              width="140"
              height="170"
              fill={teal}
              fillOpacity=".09"
              stroke={teal}
              strokeDasharray="4 4"
            />
            {sequence(9, (i) => i).map((i) => (
              <text
                key={i}
                x={30 + i * 35}
                y="202"
                textAnchor="middle"
                fontSize="11"
                fill="currentColor"
              >
                {i}
              </text>
            ))}
            <polyline
              points={sequence(a + 1, y)
                .map((v, i) => [30 + i * 35, v].join(","))
                .join(" ")}
              fill="none"
              stroke={teal}
              strokeWidth="3"
            />
            <polyline
              points={sequence(5, (i) => y(a) - 22 * i + 1.5 * i * i)
                .map((v, i) => [30 + (a + i) * 35, v].join(","))
                .join(" ")}
              fill="none"
              stroke={orange}
              strokeDasharray="5 4"
              strokeWidth="2.5"
            />
            <circle cx={30 + 35 * a} cy={y(a)} r="5" fill={teal} />
          </svg>
          Executed through step {a} · Dashed prediction through step {a + 4}
        </>
      );
    }
    case "rlRoute": {
      const scores = [9 - 7 * a, 6 + a, 3 + 7 * a];
      return (
        <Bars
          percent
          labels={["Fast but risky", "Balanced", "Slow but safe"].map(
            (s, i) => s + " · " + fmt(scores[i]),
          )}
          values={softmax(scores)}
        />
      );
    }
    case "rlGame": {
      const payoff = (2 * a - 1) * (2 * b - 1);
      return (
        <>
          <table>
            <caption>Matching pennies · payoffs (A, B)</caption>
            <thead>
              <tr>
                <th>A / B</th>
                <th>Heads</th>
                <th>Tails</th>
              </tr>
            </thead>
            <tbody>
              <tr>
                <th>Heads</th>
                <td>+1, −1</td>
                <td>−1, +1</td>
              </tr>
              <tr>
                <th>Tails</th>
                <td>−1, +1</td>
                <td>+1, −1</td>
              </tr>
            </tbody>
          </table>
          <Bars
            domain={[-1, 1]}
            values={[payoff, -payoff]}
            labels={["Expected payoff A", "Expected payoff B"]}
          />
        </>
      );
    }
    case "rlSafety": {
      const policies = [
          [0.2, 2],
          [0.6, 4],
          [1.4, 6],
          [2.8, 8],
          [4.3, 9],
          [7.2, 10],
        ],
        best = policies.filter(([cost]) => cost <= a).at(-1)!;
      return (
        <>
          <svg
            viewBox="0 0 340 230"
            role="img"
            aria-label="Policy reward versus safety cost"
            fill="currentColor"
            fontSize="11"
          >
            <rect
              x="35"
              y="15"
              width={35 * a}
              height="175"
              fill={teal}
              opacity=".12"
            />
            <path
              d={"M" + (35 + 35 * a) + " 15V190"}
              stroke={teal}
              strokeDasharray="4 3"
            />
            {[0, 2, 4, 6, 8, 10].map((v) => (
              <g key={v}>
                <path
                  d={"M35 " + (190 - 16 * v) + "h280"}
                  stroke="currentColor"
                  opacity=".25"
                />
                <text x="16" y={194 - 16 * v}>
                  {v}
                </text>
                {v <= 8 && (
                  <text x={35 + 35 * v} y="205">
                    {v}
                  </text>
                )}
              </g>
            ))}
            {policies.map((p) => (
              <circle
                key={p[0]}
                cx={35 + p[0] * 35}
                cy={190 - p[1] * 16}
                fill={p[0] <= a ? teal : "#94a3b8"}
                r={p === best ? 7 : 4}
              >
                <title>{`Cost ${p[0]}, reward ${p[1]}`}</title>
              </circle>
            ))}
            <text x="35" y="12">
              Reward
            </text>
            <text x="143" y="224">
              Safety cost
            </text>
          </svg>
          Best feasible reward · {best[1]} at cost {best[0]}
        </>
      );
    }
    case "rlConservative": {
      const q = [2, 3, 7],
        p = softmax(q);
      return (
        <Bars
          baseline={q}
          values={q.map((x, i) => x - 0.8 * a * (p[i] - [0.6, 0.4, 0][i]))}
        />
      );
    }
    case "rlExpectile": {
      const q = [1, 2, 3, 4, 8];
      let l = 1,
        r = 8;
      for (let i = 0; i < 60; i++) {
        const m = (l + r) / 2;
        if (sum(q.map((x) => (x >= m ? a : 1 - a) * (x - m))) > 0) l = m;
        else r = m;
      }
      return (
        <>
          <svg
            viewBox="0 0 340 98"
            role="img"
            aria-label="Expectile on the observed Q-value scale"
          >
            <path d="M25 56H315" stroke="currentColor" />
            {q.map((x) => (
              <g key={x}>
                <circle cx={25 + x * 32} cy="56" r="5" fill={teal} />
                <text
                  x={25 + x * 32}
                  y="79"
                  fontSize="12"
                  textAnchor="middle"
                  fill="currentColor"
                >
                  {x}
                </text>
              </g>
            ))}
            <path
              d={"M" + (25 + l * 32) + " 15V64"}
              stroke={orange}
              strokeWidth="3"
            />
          </svg>
          Fitted expectile · {fmt(l)}
        </>
      );
    }
    case "rlGoal": {
      const path = [
        [0, 4],
        [1, 4],
        [2, 4],
        [2, 3],
        [3, 3],
        [3, 2],
        [4, 2],
      ];
      return (
        <>
          <svg
            viewBox="0 0 340 250"
            role="img"
            aria-label="Same trajectory evaluated against two possible goals"
          >
            {sequence(30, (i) => i).map((i) => (
              <rect
                key={i}
                x={35 + (i % 6) * 45}
                y={10 + Math.floor(i / 6) * 45}
                width="45"
                height="45"
                fill="none"
                stroke="currentColor"
                opacity=".2"
              />
            ))}
            <rect
              x={a ? 217 : 262}
              y={a ? 102 : 12}
              width="41"
              height="41"
              fill={orange}
              fillOpacity=".2"
              stroke={orange}
            />
            <polyline
              points={path
                .map(([x, y]) => [57.5 + x * 45, 32.5 + y * 45].join(","))
                .join(" ")}
              stroke={teal}
              fill="none"
              strokeWidth="3"
            />
            {path.map(([x, y], i) => (
              <circle
                key={i}
                cx={57.5 + x * 45}
                cy={32.5 + y * 45}
                r={i === 0 || i === 6 ? 6 : 3}
                fill={teal}
              />
            ))}
            <g fill="currentColor" textAnchor="middle" fontSize="11">
              <text x="57" y="230">
                Start
              </text>
              <text x={a ? 237 : 282} y={a ? 114 : 28}>
                Goal
              </text>
              <text x="237" y="158">
                Reached
              </text>
            </g>
          </svg>
          {a
            ? "Hindsight goal reached · reward 0"
            : "Original goal missed · reward −1"}
        </>
      );
    }
  }
}
