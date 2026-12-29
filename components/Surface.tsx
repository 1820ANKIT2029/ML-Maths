// Orthographic projection of a sampled scalar field. Draw strips back to front.
function height(x: number, y: number) {
  const bell = (a: number, b: number, r: number) =>
    Math.exp(-((x - a) ** 2 + (y - b) ** 2) / r);
  return (
    1.52 * bell(0.47, 0.55, 0.26) +
    0.85 * bell(-0.7, -0.44, 0.31) -
    0.67 * bell(0.18, -0.48, 0.19) +
    0.12 * (y - x)
  );
}
const project = (x: number, y: number, z = height(x, y)) =>
  [221 + (x - y) * 103, 160 + (x + y) * 38 - 88 * z]
    .map((v) => v.toFixed(2))
    .join(",");
export function Surface() {
  const n = 36;
  const range = Array.from({ length: n + 1 }, (_, i) => (i * 2) / n - 1);
  return (
    <svg viewBox="0 0 450 282" className="surface" aria-hidden="true">
      <defs>
        <pattern id="dots" width="14" height="14" patternUnits="userSpaceOnUse">
          <circle cx="2" cy="2" r=".9" fill="currentColor" opacity=".24" />
        </pattern>
        <radialGradient id="fade">
          <stop offset=".54" stopColor="white" />
          <stop offset="1" stopColor="white" stopOpacity="0" />
        </radialGradient>
        <mask id="field">
          <rect width="450" height="282" fill="url(#fade)" />
        </mask>
        <linearGradient
          id="mesh"
          x1="0"
          x2="0.3"
          y1="0"
          y2="1"
          gradientUnits="objectBoundingBox"
        >
          <stop stopColor="var(--tint)" />
          <stop offset="1" stopColor="var(--paper)" />
        </linearGradient>
      </defs>
      <rect width="450" height="282" fill="url(#dots)" mask="url(#field)" />
      <g
        stroke="currentColor"
        fill="none"
        strokeWidth=".8"
        strokeDasharray="3 4"
        opacity=".64"
      >
        <path d="M221 11V260 M4 170L440 170 M15 94L427 246 M427 94L15 246" />
      </g>
      <g stroke="currentColor" strokeWidth=".86" strokeLinejoin="round">
        {range.slice(1).map((x, i) => (
          <path
            key={i}
            fill="url(#mesh)"
            d={
              "M" +
              [
                ...range.map((y) => project(range[i], y)),
                ...range.map((y) => project(x, y)).reverse(),
              ].join("L") +
              "Z " +
              range
                .map((y) => "M" + project(range[i], y) + "L" + project(x, y))
                .join(" ")
            }
          />
        ))}
      </g>
      <g
        fill="currentColor"
        fontSize="13"
        fontStyle="italic"
        fontFamily="Georgia"
      >
        <text x="230" y="21">
          z
        </text>
        <text x="424" y="260">
          x
        </text>
        <text x="14" y="260">
          y
        </text>
      </g>
    </svg>
  );
}
