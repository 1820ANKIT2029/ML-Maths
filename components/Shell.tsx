"use client";
import { usePathname } from "next/navigation";
import { useEffect, useState, useRef, useMemo } from "react";
import {
  BookOpen,
  Bookmark,
  History,
  ChevronRight,
  ChevronDown,
  ChevronsDownUp,
  Menu as Bars,
  Search,
  Sun,
  Moon,
  Network,
  BrainCircuit,
  Shapes,
  ChartNoAxesCombined,
  ChartScatter,
  Orbit,
  SquareRadical,
  Languages,
  ScanEye,
  Activity,
  Dices,
  Workflow,
  Layers,
  Boxes,
  MessagesSquare,
  Cpu,
  Server,
  FileText,
} from "lucide-react";
import { base, href, repo, resources, type Item, type Tool } from "@/lib/site";
import { read, save, descendants } from "@/lib/browser";
import dynamic from "next/dynamic";

const ResourceMenu = dynamic(() => import("./ResourceMenu"), {
  loading: () => (
    <button aria-busy="true">
      More <ChevronDown size={14} />
    </button>
  ),
});
const LibraryDialog = dynamic(() => import("./LibraryDialog"));
const Finder = dynamic(() => import("./Finder"));
const icons = [
  Shapes,
  SquareRadical,
  ChartNoAxesCombined,
  ChartScatter,
  Orbit,
  BrainCircuit,
  Languages,
  ScanEye,
  Activity,
  Network,
  Dices,
  Workflow,
  Layers,
  Boxes,
  MessagesSquare,
  Cpu,
  Server,
];
const primary = [
  ["Library", "/"],
  ["Formulas", "/formulas/"],
  ["Compare", "/compare/"],
] as const;
const extra = (Object.keys(resources) as Tool[]).filter(
  (k) => !["search", "formulas", "compare", "bookmarks", "history"].includes(k),
);
function Sidebar({
  roots,
  path,
  mobile = false,
}: {
  roots: Item[];
  path: string;
  mobile?: boolean;
}) {
  const [tree, setTree] = useState<Record<string, Item[]>>({});
  const [failed, setFailed] = useState<string[]>([]);
  const [open, setOpen] = useState<string[]>([]);
  const panel = useRef<HTMLElement>(null);
  const active = path.startsWith("/library/")
    ? path.slice(9, -1).replaceAll("/", ".")
    : "";
  useEffect(() => {
    const stored = read<unknown>("expanded", []);
    const ids = Array.isArray(stored)
      ? stored.filter(
          (x): x is string =>
            typeof x === "string" &&
            roots.some((r) => x === r.id || x.startsWith(r.id + ".")),
        )
      : [];
    const ancestors = active
      ? active.split(".").map((_, i) =>
          active
            .split(".")
            .slice(0, i + 1)
            .join("."),
        )
      : [];
    const timer = setTimeout(
      () => setOpen([...new Set([...ids, ...ancestors])]),
      0,
    );
    return () => clearTimeout(timer);
  }, [active, roots]);
  useEffect(() => {
    let live = true;
    const desktop = matchMedia("(min-width: 981px)");
    function loadBranches() {
      if (!mobile && !desktop.matches) return;
      for (const root of new Set(open.map((id) => id.split(".")[0]))) {
        if (tree[root] || failed.includes(root)) continue;
        descendants(root)
          .then((items) => {
            if (live) setTree((old) => ({ ...old, [root]: items }));
          })
          .catch(() => {
            if (live) setFailed((old) => [...old, root]);
          });
      }
    }
    loadBranches();
    desktop.addEventListener("change", loadBranches);
    return () => {
      live = false;
      desktop.removeEventListener("change", loadBranches);
    };
  }, [tree, open, failed, mobile]);
  useEffect(() => {
    const el = panel.current?.querySelector<HTMLElement>(
      '[aria-current="page"]',
    );
    if (el && panel.current)
      panel.current.scrollTop = Math.max(
        0,
        el.offsetTop - panel.current.clientHeight / 2,
      );
  }, [tree, active]);
  const groups = useMemo(() => {
    const map = new Map<string, Item[]>();
    for (const item of Object.values(tree).flat()) {
      if (!map.has(item.parent)) map.set(item.parent, []);
      map.get(item.parent)!.push(item);
    }
    return map;
  }, [tree]);
  function change(ids: string[]) {
    setOpen(ids);
    save("expanded", ids);
  }
  function branch(item: Item, level = 0): React.ReactNode {
    const { id, title, count } = item;
    const expanded = open.includes(id);
    const Icon = level
      ? count
        ? Layers
        : FileText
      : icons[item.number - 1] || Layers;
    return (
      <li key={id}>
        <div
          className="branch"
          data-active={id === active}
          style={{ paddingLeft: 10 + 10 * Math.min(5, level) }}
        >
          <a href={href(id)} aria-current={id === active ? "page" : undefined}>
            <Icon size={level ? 15 : 17} />
            <span>{title}</span>
          </a>
          {!!count && (
            <button
              aria-label={(expanded ? "Collapse " : "Expand ") + title}
              aria-expanded={expanded}
              onClick={() =>
                change(expanded ? open.filter((k) => k !== id) : [...open, id])
              }
            >
              <ChevronRight size={15} />
            </button>
          )}
        </div>
        {expanded && !!count && (
          <ul>
            {groups.get(id)?.map((child) => branch(child, level + 1)) ?? (
              <li className="minor px-3" role="status">
                {failed.includes(id.split(".")[0]) ? (
                  <button
                    onClick={() =>
                      setFailed(
                        failed.filter((key) => key !== id.split(".")[0]),
                      )
                    }
                  >
                    Retry loading topics
                  </button>
                ) : (
                  "Loading topics…"
                )}
              </li>
            )}
          </ul>
        )}
      </li>
    );
  }
  return (
    <nav className="side" ref={panel} aria-label="Library navigation">
      {[
        ["Overview", "/", BookOpen],
        ["Bookmarks", "/bookmarks/", Bookmark],
        ["Reading history", "/history/", History],
      ].map(([name, url, Icon]) => (
        <a
          key={String(name)}
          className="shortcut"
          href={base + String(url)}
          aria-current={path === url ? "page" : undefined}
        >
          <Icon size={17} />
          {String(name)}
        </a>
      ))}
      {mobile &&
        [
          ...primary.slice(1),
          ...extra.map((k) => [resources[k], "/" + k + "/"]),
        ].map(([name, url]) => (
          <a
            key={name}
            className="shortcut"
            href={base + url}
            aria-current={path === url ? "page" : undefined}
          >
            {name}
          </a>
        ))}
      <div className="topics-heading">
        Topics
        <button
          aria-label="Collapse all topics"
          title="Collapse all topics"
          onClick={() => change([])}
        >
          <ChevronsDownUp size={16} />
        </button>
      </div>
      <ul>{roots.map((i) => branch(i))}</ul>
    </nav>
  );
}
export default function Shell({ roots }: { roots: Item[] }) {
  const pathname = usePathname();
  const path = pathname.endsWith("/") ? pathname : pathname + "/";
  const [dialog, setDialog] = useState<"menu" | "search" | null>(null);
  const [menuReady, loadMenu] = useState(false);
  const menuActive = extra.some((k) => path === "/" + k + "/");
  const trigger = useRef<HTMLElement | null>(null);
  function showDialog(kind: "menu" | "search") {
    trigger.current =
      document.activeElement instanceof HTMLElement
        ? document.activeElement
        : null;
    setDialog(kind);
  }
  useEffect(() => {
    function hotkey(e: KeyboardEvent) {
      if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === "k") {
        e.preventDefault();
        if (!dialog) showDialog("search");
      }
    }
    window.addEventListener("keydown", hotkey);
    return () => window.removeEventListener("keydown", hotkey);
  }, [dialog]);
  return (
    <>
      <header className="top">
        <div className="top-inner">
          <button
            className="mobile icon"
            aria-label="Open menu"
            aria-haspopup="dialog"
            aria-expanded={dialog === "menu"}
            onClick={() => showDialog("menu")}
          >
            <Bars size={21} />
          </button>
          <a className="brand" href={base + "/"}>
            <svg
              width="33"
              height="34"
              viewBox="0 0 36 36"
              aria-hidden="true"
              fill="currentColor"
            >
              <path d="M1 10 18 1 35 10 18 19Z" />
              <path
                opacity=".78"
                d="M1 17.5 6 14.8 18 21.3 30 14.8 35 17.5 18 27Z"
              />
              <path opacity=".55" d="M1 25 6 22.3 18 29 30 22.3 35 25 18 35Z" />
            </svg>
            ML Reference
          </a>
          <nav className="links-top" aria-label="Main">
            {primary.map(([label, url]) => (
              <a
                key={url}
                data-active={
                  path === url || (url === "/" && path.startsWith("/library/"))
                }
                href={base + url}
              >
                {label}
              </a>
            ))}
            {menuReady ? (
              <ResourceMenu tools={extra} active={menuActive} />
            ) : (
              <button
                aria-haspopup="menu"
                aria-expanded={false}
                data-active={menuActive}
                onClick={() => loadMenu(true)}
                onKeyDown={(event) => {
                  if (event.key === "ArrowDown") {
                    event.preventDefault();
                    loadMenu(true);
                  }
                }}
              >
                More <ChevronDown size={14} />
              </button>
            )}
          </nav>
          <button
            aria-haspopup="dialog"
            aria-expanded={dialog === "search"}
            onClick={() => showDialog("search")}
            className="search-trigger"
            aria-label="Search library"
            aria-keyshortcuts="Control+k Meta+k"
          >
            <Search size={18} />
            <span>Search library…</span>
            <kbd>Ctrl K</kbd>
          </button>
          {dialog && (
            <LibraryDialog
              menu={dialog === "menu"}
              close={() => setDialog(null)}
              restoreFocus={() => trigger.current?.focus()}
            >
              {dialog === "menu" ? (
                <Sidebar roots={roots} path={path} mobile />
              ) : (
                <Finder />
              )}
            </LibraryDialog>
          )}
          <div className="actions">
            {repo && (
              <a
                className="icon github"
                href={repo}
                aria-label="GitHub repository"
              >
                <svg
                  width="20"
                  height="20"
                  viewBox="0 0 24 24"
                  fill="currentColor"
                  aria-hidden="true"
                >
                  <path d="M12 .5a12 12 0 0 0-3.8 23.4c.6.1.8-.3.8-.6V21c-3.4.7-4.1-1.4-4.1-1.4-.6-1.4-1.4-1.8-1.4-1.8-1.1-.7.1-.7.1-.7 1.2.1 1.9 1.3 1.9 1.3 1.1 1.9 2.9 1.3 3.6 1a2.6 2.6 0 0 1 .8-1.6c-2.7-.3-5.5-1.3-5.5-6A4.7 4.7 0 0 1 5.7 8.5a4.4 4.4 0 0 1 .1-3.2s1-.3 3.3 1.2a11.5 11.5 0 0 1 6 0c2.3-1.5 3.3-1.2 3.3-1.2.5 1.2.2 2.5.1 3.2a4.7 4.7 0 0 1 1.3 3.3c0 4.7-2.9 5.7-5.6 6a3 3 0 0 1 .8 2.3v3.2c0 .3.2.7.8.6A12 12 0 0 0 12 .5Z" />
                </svg>
              </a>
            )}
            <button
              aria-label="Toggle theme"
              className="icon theme"
              onClick={() => {
                const el = document.documentElement;
                el.dataset.theme =
                  el.dataset.theme === "dark" ? "light" : "dark";
                try {
                  localStorage.setItem("ml-theme", el.dataset.theme);
                } catch {
                  return;
                }
              }}
            >
              <Moon size={20} />
              <Sun size={20} />
            </button>
          </div>
        </div>
      </header>
      <aside className="desktop">
        <Sidebar roots={roots} path={path} />
      </aside>
    </>
  );
}
