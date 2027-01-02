import { Folders, BookOpen } from "lucide-react";
import { Surface } from "@/components/Surface";
import { Diagrams } from "@/components/Diagrams";
import { Categories } from "@/components/Categories";
import { base, href } from "@/lib/site";
import { roots, authored, items } from "@/lib/library";
import { Recent } from "@/components/Personal";
export default function Overview() {
  const updated = authored
    .map((a) => a.meta)
    .filter((m) => m.updated)
    .sort((a, b) => b.updated!.localeCompare(a.updated!))
    .slice(0, 5);
  return (
    <div className="overview">
      <section className="hero">
        <div>
          <h1>
            Machine Learning
            <br />
            Reference Library
          </h1>
          <p>
            A mathematics-first reference for machine learning theory,
            algorithms, and applications.
          </p>
          <div className="counts flex items-center">
            <Folders size={17} />
            {roots.length} categories <i />
            <BookOpen size={17} />
            {(items.length - roots.length).toLocaleString("en-US")} topics
          </div>
          <nav className="links study-nav" aria-label="Learning tools">
            <a className="roadmap-link" href={base + "/roadmap/"}>
              Learning roadmap
            </a>
            <a href={base + "/laboratory/"}>Laboratory</a>
            <a href={base + "/research/"}>Research Hub</a>
          </nav>
        </div>
        <Surface />
      </section>
      <Diagrams labels={roots.map((root) => root.title)} />
      <Categories items={roots} />
      <section className="below">
        <h2>Reference tools</h2>
        <div className="links">
          <a href={base + "/library/"}>Category index</a>
          <a href={href("core-mathematical-prerequisites")}>
            Core mathematical prerequisites
          </a>
          <a href={base + "/formulas/"}>Formula reference</a>
          <a href={base + "/compare/"}>Model comparison</a>
          <a href={base + "/bookmarks/"}>Revise bookmarks</a>
        </div>
        <Recent />
        <h2>Recently updated</h2>
        {updated.length ? (
          updated.map((m) => (
            <a key={m.id} href={href(m.id)}>
              {m.title} · {m.updated}
            </a>
          ))
        ) : (
          <p>No dated articles yet.</p>
        )}
        <h2>Library coverage</h2>
        <p>
          {authored.length.toLocaleString("en-US")} of{" "}
          {items.length.toLocaleString("en-US")} entries have article content,
          including category pages.
        </p>
      </section>
    </div>
  );
}
