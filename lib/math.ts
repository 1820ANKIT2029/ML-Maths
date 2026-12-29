export const macros: Record<string, string> = {
  "\\R": "\\mathbb{R}",
  "\\E": "\\mathbb{E}",
  "\\Var": "\\operatorname{Var}",
  "\\argmin": "\\operatorname*{arg\\,min}",
};
export const mathOptions = {
  get macros() {
    return { ...macros };
  },
  throwOnError: true,
  strict: "error" as const,
  trust: false,
  maxExpand: 1000,
  maxSize: 50,
};
