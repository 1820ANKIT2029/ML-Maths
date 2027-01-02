// Enhance only the paired framework convention. The original headings and code
// remain in document order for crawlers, printing and readers without JS.
export function enhanceImplementation(
  section: HTMLElement,
  signal: AbortSignal,
) {
  const frameworks: HTMLElement[] = [];
  let node = section.nextElementSibling;
  while (node && !node.matches("h2")) {
    if (node instanceof HTMLElement && node.matches("h3")) {
      if (
        !/^(NumPy|scikit-learn|PyTorch|TensorFlow(?:\/Keras)?|Keras)$/i.test(
          node.innerText.trim(),
        )
      )
        break;
      frameworks.push(node);
    }
    node = node.nextElementSibling;
  }
  if (frameworks.length < 2 || frameworks[0].id !== "numpy") return;

  const tabs = document.createElement("div");
  tabs.className = "framework-tabs";
  tabs.setAttribute("role", "tablist");
  tabs.setAttribute("aria-label", "Implementation framework");
  frameworks[0].before(tabs);
  const pairs = frameworks.map((heading) => {
    const button = document.createElement("button");
    const panel = document.createElement("div");
    button.id = "tab-" + heading.id;
    button.type = "button";
    button.textContent = heading.textContent;
    button.setAttribute("role", "tab");
    panel.id = "panel-" + heading.id;
    button.setAttribute("aria-controls", panel.id);
    tabs.append(button);
    panel.setAttribute("role", "tabpanel");
    panel.setAttribute("aria-labelledby", button.id);
    panel.tabIndex = 0;
    heading.before(panel);
    panel.append(heading);
    while (
      panel.nextElementSibling &&
      !panel.nextElementSibling.matches("h2,h3")
    )
      panel.append(panel.nextElementSibling);
    return { button, panel };
  });
  function activate(index: number) {
    pairs.forEach(({ button, panel }, i) => {
      button.tabIndex = i === index ? 0 : -1;
      button.setAttribute("aria-selected", String(i === index));
      panel.hidden = i !== index;
    });
    document.dispatchEvent(new Event("studysectionchange"));
  }
  pairs.forEach(({ button }, i) => {
    button.addEventListener("click", () => activate(i), { signal });
    button.addEventListener(
      "keydown",
      (event) => {
        const n = pairs.length;
        const keys: Record<string, number> = {
          Home: 0,
          End: n - 1,
          ArrowLeft: (i + n - 1) % n,
          ArrowRight: (i + 1) % n,
        };
        if (!Object.hasOwn(keys, event.key)) return;
        event.preventDefault();
        activate(keys[event.key]);
        pairs[keys[event.key]].button.focus();
      },
      { signal },
    );
  });
  const explanation = document.getElementById("from-the-equation-to-the-code");
  const details = document.createElement("details");
  if (explanation && explanation.parentElement === section.parentElement) {
    const summary = document.createElement("summary");
    explanation.before(details);
    details.append(summary);
    summary.append(explanation);
    while (
      details.nextElementSibling &&
      !details.nextElementSibling.matches("h2,h3")
    )
      details.append(details.nextElementSibling);
  }
  function reveal() {
    const target = document.querySelector(":target");
    if (!target) return;
    const index = pairs.findIndex(({ panel }) => panel.contains(target));
    if (index !== -1) activate(index);
    else if (details.contains(target)) details.open = true;
    else return;
    target.scrollIntoView({ block: "start" });
  }
  activate(0);
  reveal();
  window.addEventListener("hashchange", reveal, { signal });
  // A link to the current fragment does not fire hashchange after a tab switch.
  document.addEventListener(
    "click",
    (event) => {
      const link =
        event.target instanceof Element ? event.target.closest("a") : null;
      if (link?.hash && link.href === location.href) reveal();
    },
    { signal },
  );
  signal.addEventListener("abort", () => {
    tabs.remove();
    for (const { panel } of pairs) panel.replaceWith(...panel.childNodes);
    if (explanation && details.isConnected)
      details.replaceWith(
        explanation,
        ...Array.from(details.children).slice(1),
      );
  });
}
