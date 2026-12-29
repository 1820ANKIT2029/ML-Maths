export const macros: Record<string, string> = {
  "\\R": "\\mathbb{R}",
  "\\E": "\\mathbb{E}",
  "\\Var": "\\operatorname{Var}",
  "\\argmin": "\\operatorname*{arg\\,min}",
};
export const mathOptions = {
  macros,
  throwOnError: true,
  strict: "error" as const,
  trust: false,
};
