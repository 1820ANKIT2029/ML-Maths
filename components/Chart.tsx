import { useState } from "react";
import type { Chart as Dataset } from "@/lib/site";
export function Chart({ data }: { data: Dataset }) {
  const [index, choose] = useState(0);
  const { points, label } = data.series[index];
  function scale(axis: 0 | 1) {
    const values = points.map((p) => p[axis]),
      low = Math.min(...values),
      high = Math.max(...values);
    return (v: number) => (v - low) / (high - low || 1);
  }
  const sx = scale(0),
    sy = scale(1);
  return (
    <>
      <figcaption>
        {data.title} — {data.description}
      </figcaption>
      <div className="filters">
        <select
          aria-label="Series"
          value={index}
          onChange={(e) => choose(+e.target.value)}
        >
          {data.series.map((s, i) => (
            <option value={i} key={i}>
              {s.label}
            </option>
          ))}
        </select>
        <button className="btn" onClick={() => choose(0)}>
          Reset
        </button>
      </div>
      <svg
        role="img"
        aria-label={label + " — " + data.y + " vs " + data.x}
        viewBox="0 0 500 270"
        fill="currentColor"
      >
        <path d="M50 10V230H490" stroke="currentColor" fill="none" />
        <text x="260" y="260">
          {data.x}
        </text>
        <text transform="translate(25,145) rotate(-90)">{data.y}</text>
        {points.map(([x, y], i) => (
          <circle
            key={i}
            cx={62 + sx(x) * 416}
            cy={217 - sy(y) * 195}
            r="4"
            fill="var(--accent)"
          >
            <title>{x + ", " + y}</title>
          </circle>
        ))}
      </svg>
      <details>
        <summary>View data</summary>
        <table>
          <thead>
            <tr>
              <th>{data.x}</th>
              <th>{data.y}</th>
            </tr>
          </thead>
          <tbody>
            {points.map(([x, y], i) => (
              <tr key={i}>
                <td>{x}</td>
                <td>{y}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </details>
    </>
  );
}
