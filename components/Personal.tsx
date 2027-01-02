"use client";
import { useEffect, useState } from "react";
import { Bookmark } from "lucide-react";
import { read, save, topics, type Entry } from "@/lib/browser";
import { href } from "@/lib/site";
type Data = {
  bookmarks: string[];
  history: string[];
  progress: Record<string, number>;
};
const topicPattern = /^[a-z0-9-]+(?:\.[a-z0-9-]+)*$/;
function parseReading(raw: unknown, valid: (id: string) => boolean): Data {
  if (!raw || typeof raw !== "object") throw Error();
  const { history, bookmarks, progress } = raw as Partial<Data>;
  function ids(a: unknown): string[] {
    if (!Array.isArray(a) || !a.every((x) => typeof x === "string" && valid(x)))
      throw Error();
    return [...new Set(a)];
  }
  if (
    !progress ||
    Array.isArray(progress) ||
    typeof progress !== "object" ||
    !Object.entries(progress).every(
      ([id, n]) =>
        valid(id) &&
        typeof n === "number" &&
        Number.isFinite(n) &&
        n >= 0 &&
        n <= 100,
    )
  )
    throw Error();
  return { history: ids(history), bookmarks: ids(bookmarks), progress };
}
function get(): Data {
  try {
    return parseReading(read("reading", null), (id) => topicPattern.test(id));
  } catch {
    return { history: [], bookmarks: [], progress: {} };
  }
}
export function Track({ id, article }: { id: string; article: boolean }) {
  const [saved, set] = useState(false);
  const [error, report] = useState(false);
  useEffect(() => {
    const data = get();
    data.history = [id, ...data.history.filter((i) => i !== id)];
    save("reading", data);
    const timer = setTimeout(() => set(data.bookmarks.includes(id)), 0);
    const body = article ? document.querySelector(".article") : null;
    let furthest = 0;
    function measure() {
      const rect = body?.getBoundingClientRect();
      if (!rect?.height) return;
      furthest = Math.max(
        furthest,
        Math.min(
          100,
          Math.round((100 * (innerHeight - rect.top)) / rect.height),
        ),
      );
    }
    function record() {
      if (!body) return;
      measure();
      const current = get();
      current.progress[id] = Math.max(current.progress[id] || 0, furthest);
      save("reading", current);
    }
    function onVisibilityChange() {
      if (document.hidden) record();
    }
    window.addEventListener("scrollend", measure);
    document.addEventListener("visibilitychange", onVisibilityChange);
    window.addEventListener("pagehide", record);
    return () => {
      clearTimeout(timer);
      window.removeEventListener("scrollend", measure);
      document.removeEventListener("visibilitychange", onVisibilityChange);
      window.removeEventListener("pagehide", record);
    };
  }, [id, article]);
  return (
    <>
      <button
        className="icon"
        title="Bookmark"
        aria-label="Bookmark topic"
        aria-pressed={saved}
        onClick={() => {
          const data = get();
          data.bookmarks = saved
            ? data.bookmarks.filter((i) => i !== id)
            : [id, ...data.bookmarks];
          const stored = save("reading", data);
          report(!stored);
          if (stored) set(!saved);
        }}
      >
        <Bookmark fill={saved ? "var(--accent)" : "none"} />
      </button>
      {error && (
        <span role="alert" className="minor">
          Bookmark could not be saved.
        </span>
      )}
    </>
  );
}
export function Recent({
  mode = "recent",
}: {
  mode?: "recent" | "history" | "bookmarks";
}) {
  const [data, update] = useState<Data>();
  const [list, index] = useState(new Map<string, Entry>());
  const [limit, show] = useState(50);
  const [message, notify] = useState("");
  useEffect(() => {
    const saved = get();
    if (mode === "recent" && !saved.history.length) return;
    topics()
      .then((items) => {
        index(new Map(items.map((item) => [item.id, item])));
        update(saved);
      })
      .catch(() => notify("Could not load the topic list. Reload to retry."));
  }, [mode]);
  if (!data) return message ? <p role="alert">{message}</p> : null;
  const ids = mode === "recent" ? data.history.slice(0, 3) : data[mode];
  if (mode === "recent" && !ids.length) return null;
  return (
    <section>
      {mode === "recent" && <h2>Continue reading</h2>}
      {!ids.length && (
        <p>
          {mode === "history"
            ? "Visit a topic to start your history."
            : "Select the bookmark icon on a topic to save it here."}
        </p>
      )}
      {ids.slice(0, limit).map((id) => (
        <a key={id} href={href(id)} className="list-row">
          {list.get(id)?.title || id}
          {data.progress[id] !== undefined && (
            <small>{data.progress[id]}% viewed</small>
          )}
        </a>
      ))}
      {ids.length > limit && (
        <button className="btn" onClick={() => show(limit + 50)}>
          Show more topics
        </button>
      )}
      {mode === "history" && (
        <>
          <h2>Personal data</h2>
          <p>
            History, bookmarks and reading progress stay in this browser.
            Importing a file replaces these lists. Progress records how much of
            an article has appeared on screen.
          </p>
          <a
            className="btn"
            download="ml-reading.json"
            href={
              "data:application/json;charset=utf-8," +
              encodeURIComponent(JSON.stringify(data))
            }
          >
            Export JSON
          </a>
          <label className="block mt-4">
            Import JSON{" "}
            <input
              type="file"
              accept=".json"
              onChange={async (e) => {
                const file = e.target.files?.[0];
                if (!file) return;
                try {
                  if (file.size > 2_000_000) throw Error();
                  const parsed = parseReading(
                    JSON.parse(await file.text()),
                    (id) => list.has(id),
                  );
                  if (!save("reading", parsed)) throw Error();
                  update(parsed);
                  notify("Reading data imported.");
                } catch {
                  notify("Import failed. Check the file and topic IDs.");
                }
              }}
            />
          </label>
          <p role="status">{message}</p>
        </>
      )}
    </section>
  );
}
