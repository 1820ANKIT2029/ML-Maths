import { Plot } from "./LabPlot";
const fmt = (n: number) => String(+n.toFixed(6));
function probabilities(scores: number[]) {
  const w = scores.map((s) => Math.exp(s - Math.max(...scores)));
  const total = w.reduce((x, y) => x + y, 0);
  return w.map((x) => x / total);
}
function Bars({ names, values }: { names: string[]; values: number[] }) {
  return (
    <>
      {values.map((v, i) => (
        <div key={i} style={{ marginBlock: 8 }}>
          <div className="row">
            <span>{names[i]}</span>
            <b>{+(100 * v).toFixed(2)}%</b>
          </div>
          <div style={{ background: "var(--rule)", height: 8 }}>
            <div
              style={{
                width: 100 * v + "%",
                background: "var(--accent)",
                height: "100%",
              }}
            />
          </div>
        </div>
      ))}
    </>
  );
}
const optimizers = ["SGD", "Momentum", "AdaGrad", "RMSProp", "Adam"];
function descent(rate: number, n: number, method: number) {
  const m = [0, 0],
    v = [0, 0],
    path = [[2.5, 2]];
  for (let t = 1; t <= n; t++) {
    path.push(
      path[t - 1].map((x, i) => {
        const g = (i ? 12 : 2) * x;
        if (method === 0) return x - rate * g;
        m[i] = 0.9 * m[i] + (method === 4 ? 0.1 : 1) * g;
        if (method === 1) return x - rate * m[i];
        const beta = method === 4 ? 0.999 : 0.9;
        v[i] = method === 2 ? v[i] + g * g : beta * v[i] + (1 - beta) * g * g;
        const num = method === 4 ? m[i] / (1 - 0.9 ** t) : g;
        const den = method === 4 ? v[i] / (1 - beta ** t) : v[i];
        return x - (rate * num) / (Math.sqrt(den) + 1e-8);
      }),
    );
  }
  return path;
}
function Kernel({ pos, index }: { pos: number; index: number }) {
  const input = [
    [1, 0, 2, 3, 1],
    [2, 1, 0, 1, 2],
    [0, 2, 3, 1, 0],
    [1, 3, 2, 0, 1],
    [2, 0, 1, 2, 3],
  ];
  const filter = [
    [1, 0, -1, 1, 0, -1, 1, 0, -1],
    Array(9).fill(1 / 9) as number[],
    [0, -1, 0, -1, 5, -1, 0, -1, 0],
  ][index];
  const output = Array.from({ length: 9 }, (_, k) =>
    filter.reduce(
      (s, w, i) =>
        s + w * input[Math.floor(k / 3) + Math.floor(i / 3)][(k % 3) + (i % 3)],
      0,
    ),
  );
  const r = Math.floor(pos / 3),
    c = pos % 3;
  return (
    <>
      <svg
        viewBox="0 0 340 143"
        role="img"
        aria-label="Input patch, filter and resulting feature map"
        fontSize="11"
        textAnchor="middle"
        fill="currentColor"
      >
        {[input.flat(), filter, output].map((arr, t) => {
          const size = t ? 3 : 5,
            x = [4, 147, 260][t];
          return (
            <g key={t}>
              <text x={x + size * 12} y="13">
                {["Input", ["Edge", "Blur", "Sharpen"][index], "Output"][t]}
              </text>
              {arr.map((v, i) => {
                const row = Math.floor(i / size),
                  col = i % size,
                  active =
                    t === 0
                      ? row >= r && row < r + 3 && col >= c && col < c + 3
                      : t === 1 || i === pos;
                return (
                  <g
                    key={i}
                    transform={`translate(${x + 24 * col} ${21 + 24 * row + (t ? 24 : 0)})`}
                  >
                    <rect
                      width="23"
                      height="23"
                      fill={active ? "var(--accent)" : "currentColor"}
                      opacity={active ? 0.26 : 0.06}
                    />
                    <text x="11.5" y="15">
                      {t === 1 && index === 1 ? "⅑" : +v.toFixed(1)}
                    </text>
                  </g>
                );
              })}
            </g>
          );
        })}
      </svg>
      Row {r + 1}, column {c + 1} · {fmt(output[pos])}
    </>
  );
}
export function DeepLearningLab({
  kind,
  values: [a, b, c, d, e],
}: {
  kind: string;
  values: number[];
}) {
  switch (kind) {
    case "dlKernel":
      return <Kernel pos={a} index={b} />;
    case "dlSoftmax":
      return (
        <Bars
          names={["Class A", "Class B", "Class C"]}
          values={probabilities([a / d, b / d, c / d])}
        />
      );
    case "dlAttention":
      return (
        <Bars
          names={["Key 1", "Key 2", "Key 3"]}
          values={probabilities([a, b, -a - b].map((x) => x / Math.SQRT2))}
        />
      );
    case "dlGraph": {
      const w = probabilities([a, b, c]);
      return (
        <>
          <Bars names={["Node 1 · 2", "Node 2 · 4", "Node 3 · 6"]} values={w} />
          Weighted feature · {fmt(2 * w[0] + 4 * w[1] + 6 * w[2])}
        </>
      );
    }
    case "dlSmooth":
      return (
        <Bars
          names={["Target", "Class 2", "Class 3", "Class 4"]}
          values={[1 - (3 * a) / 4, a / 4, a / 4, a / 4]}
        />
      );
    case "dlActivation": {
      const functions: [string, (x: number) => number][] = [
        ["ReLU", (x) => Math.max(0, x)],
        [
          "GELU (tanh approximation)",
          (x) =>
            0.5 *
            x *
            (1 + Math.tanh(Math.sqrt(2 / Math.PI) * (x + 0.044715 * x ** 3))),
        ],
        ["Swish", (x) => x / (1 + Math.exp(-x))],
        ["Sigmoid", (x) => 1 / (1 + Math.exp(-x))],
        ["Tanh", Math.tanh],
      ];
      return (
        <Plot
          domain={[-5, 5, -1.1, 5.1]}
          curves={a ? [functions[a - 1]] : functions}
        />
      );
    }
    case "dlOptimizer": {
      const path = descent(a, b, c),
        [x, y] = path[b];
      return (
        <>
          <Plot
            domain={[-3, 3, -2.5, 2.5]}
            curves={[]}
            points={path}
            connectPoints
            pointLabel={optimizers[c] + " updates"}
          />
          Initial loss · 30.25
          <br />
          Loss after {b} steps · {+(x * x + 6 * y * y).toPrecision(5)}
        </>
      );
    }
    case "dlDropout": {
      const mask = Array.from({ length: 8 }, (_, i) => {
        const n = Math.sin((i + 1) * 78.233 + b * 12.9898) * 43758.5453;
        return n - Math.floor(n) >= a;
      });
      return (
        <>
          <div style={{ display: "flex", gap: 4 }}>
            {mask.map((v, i) => (
              <span
                key={i}
                style={{
                  flex: 1,
                  textAlign: "center",
                  background: v ? "var(--accent)" : "var(--rule)",
                  color: v ? "var(--paper)" : "currentColor",
                }}
              >
                {v ? "✓" : "×"}
              </span>
            ))}
          </div>
          {mask.filter(Boolean).length} of 8 retained · Inverted scaling{" "}
          {fmt(1 / (1 - a))}×
        </>
      );
    }
    case "dlConv": {
      const k = (b - 1) * e + 1,
        n = Math.floor((a + 2 * c - k) / d) + 1;
      return (
        <>
          Effective kernel · {k} × {k}
          <br />
          {n > 0
            ? `Output · ${n} × ${n}`
            : "The kernel exceeds the padded input."}
        </>
      );
    }
    case "dlMemory": {
      const cell = a * b + c * d;
      return (
        <>
          Retained · {fmt(a * b)} · Written · {fmt(c * d)}
          <br />
          Cell state · {fmt(cell)}
          <br />
          Hidden state · {fmt(e * Math.tanh(cell))}
        </>
      );
    }
    case "dlDecay":
    case "dlGradient": {
      const n = kind === "dlDecay" ? 40 : 30;
      return (
        <>
          <Plot
            domain={[0, n, 0, Math.max(1, a ** n)]}
            curves={[
              [
                n === 40 ? "Memory retained" : "Gradient multiplier",
                (x) => a ** x,
              ],
            ]}
          />
          After {n} steps · {+(a ** n).toPrecision(5)}{" "}
          {a === 1 ? "(constant)" : a > 1 ? "(growing)" : "(decaying)"}
        </>
      );
    }
    case "dlCache": {
      const heads = [1, 8, 32][d],
        bytes = 2 ** e;
      return (
        <>
          {heads} KV heads · {bytes} bytes per value
          <br />
          KV cache · {fmt((2 * a * b * c * heads * 128 * bytes) / 2 ** 30)} GiB
        </>
      );
    }
    case "dlRope":
      return (
        <>
          <svg
            viewBox="0 0 300 190"
            role="img"
            aria-label="Feature pair rotated on the unit circle"
          >
            <circle
              cx="150"
              cy="95"
              r="78"
              stroke="currentColor"
              opacity=".4"
              fill="none"
            />
            <path d="M150 95H228" stroke="#d97706" strokeDasharray="3 2" />
            <line
              x1="150"
              y1="95"
              x2={150 + 78 * Math.cos(a * 0.4)}
              y2={95 - 78 * Math.sin(a * 0.4)}
              stroke="var(--accent)"
              strokeWidth="3"
            />
          </svg>
          Rotation · {fmt(0.4 * a)} radians
        </>
      );
    case "dlGaussian": {
      const pdf = (x: number) =>
        Math.exp((-x * x) / 2) / Math.sqrt(2 * Math.PI);
      return (
        <>
          <Plot
            domain={[-5, 5, 0, 1.4]}
            curves={[
              ["Prior", pdf],
              ["Posterior", (x) => pdf((x - a) / b) / b],
            ]}
          />
          KL divergence · {fmt((a * a + b * b - 1 - 2 * Math.log(b)) / 2)} nats
        </>
      );
    }
    case "dlNoise": {
      let signal = 1;
      for (let i = 0; i < a; i++) signal *= 1 - (0.0001 + (0.0199 * i) / 999);
      return (
        <Bars
          names={["Signal variance fraction", "Noise variance fraction"]}
          values={[signal, 1 - signal]}
        />
      );
    }
    case "dlFocal":
      return (
        <Plot
          domain={[0.01, 1, 0, 5]}
          curves={[
            ["Cross-entropy", (x) => -Math.log(x)],
            ["Focal loss", (x) => -((1 - x) ** a) * Math.log(x)],
          ]}
        />
      );
    case "dlScale":
      return (
        <>
          Depth · {fmt(1.2 ** a)}×<br />
          Width · {fmt(1.1 ** a)}×<br />
          Resolution · {fmt(1.15 ** a)}×
        </>
      );
    case "dlPenalty":
      return (
        <>
          <Plot
            domain={[0, 3, 0, Math.max(1, b * 4)]}
            curves={[["Gradient penalty", (x) => b * (x - 1) ** 2]]}
            points={[[a, b * (a - 1) ** 2]]}
            pointLabel="Selected norm"
          />
          Penalty · {fmt(b * (a - 1) ** 2)}
        </>
      );
  }
}
