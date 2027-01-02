import { base } from "@/lib/site";

export default function NotFound() {
  return (
    <div className="tool">
      <h1>Page not found</h1>
      <p>Check the link or look for the topic in the library.</p>
      <nav className="links" aria-label="Find a topic">
        <a href={base + "/search/"}>Search the library</a>
        <a href={base + "/library/"}>Browse categories</a>
        <a href={base + "/roadmap/"}>Learning roadmap</a>
      </nav>
    </div>
  );
}
