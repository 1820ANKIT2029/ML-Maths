"use client";

import { useEffect, useRef, useState } from "react";

const statuses = [
  "Not started",
  "In progress",
  "Completed",
  "Mastered",
  "Needs revision",
  "Prerequisites pending",
];

export default function LevelStatus({ level }: { level: number }) {
  const select = useRef<HTMLSelectElement>(null);
  const [failed, setFailed] = useState(false);
  const key = "ml-roadmap:level-" + level;
  useEffect(() => {
    try {
      const value = localStorage.getItem(key);
      if (select.current && value && statuses.includes(value))
        select.current.value = value;
    } catch {
      // Keep the default until a save is attempted.
    }
  }, [key]);
  return (
    <label>
      Level {level} status
      <select
        ref={select}
        onChange={(event) => {
          try {
            localStorage.setItem(key, event.target.value);
            setFailed(false);
          } catch {
            setFailed(true);
          }
        }}
      >
        {statuses.map((s) => (
          <option key={s}>{s}</option>
        ))}
      </select>
      {failed && <span role="status"> Progress could not be saved.</span>}
    </label>
  );
}

export function RoadmapLinks() {
  useEffect(() => {
    function openLevel() {
      const target = document.getElementById(location.hash.slice(1));
      if (target instanceof HTMLDetailsElement && target.closest(".roadmap")) {
        target.open = true;
        target.querySelector("summary")?.focus({ preventScroll: true });
        target.scrollIntoView();
      }
    }
    openLevel();
    window.addEventListener("hashchange", openLevel);
    return () => window.removeEventListener("hashchange", openLevel);
  }, []);
  return null;
}
