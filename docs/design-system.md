# Design system

The overview pairs a restrained serif heading with a sampled SVG surface. The surface illustrates mathematical notation and carries no experimental claim. Numbered category tiles summarize the outline through exact descendant counts. The grid can switch to a compact list.

Use `app/globals.css` for color tokens, responsive behavior and reading styles. Tailwind v4 scans the app and components directories. Fonts are bundled locally. Inter covers controls, metadata and prose. Georgia or the system serif fallback covers page titles. KaTeX supplies its own glyphs.

| Token | Purpose |
| --- | --- |
| --paper, --soft | Reading surface and secondary backgrounds |
| --ink, --second, --muted | Headings, body text and secondary labels |
| --accent, --graph, --tint | Interactive states, diagrams and selected items |
| --rule | Separators and component boundaries |
| --top, --side, --pad | Sticky header, explorer width and reading gutters |

The default follows the system color preference. The header toggle stores a local override. Keep focus outlines visible and respect reduced motion. Use native links, buttons, labels and details. Radix manages dialog focus and menus. Controls must remain usable with keyboard navigation and without relying on color alone.

Topic pages use an independently scrolling tree and a sticky heading index. At 1150 pixels or less the heading index collapses into a keyboard-accessible disclosure above the article. At 980 pixels or less the explorer moves into a drawer. Category tiles become two columns at 740 pixels. Narrow screens stack the surface below the introduction. Check 360, 390, 820 and 1440 pixel widths when changing layout.

Keep normal prose in Markdown. Use the shared statement, equation and table patterns for specialized material. Make charts optional and accompany them with their source values.

The expanded browser matrix checks 320, 375, 425, 768, 1024, 1440 and 1920 CSS pixels in both themes. Keep wide equations, tables and code inside their own keyboard-accessible scrolling regions. Code labels and copy buttons stay on one line while long file names truncate. The light syntax palette darkens Shiki tokens for contrast. Match focus and selected states with borders or underlines as well as color.

Use Ctrl/Command + K for search, arrow keys and Enter for search results, and Escape to return to the triggering control. Framework tabs support Left, Right, Home and End. The revision control filters the contents rail, preserving full article text and link targets. The roadmap counts only completed and mastered levels and gives direct links to levels marked in progress or needing revision.
