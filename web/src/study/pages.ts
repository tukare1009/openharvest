// The study site's pages, in reading order.

export interface PageInfo {
  slug: string;
  nav: string;
  /** Number of the result, or null for the methods and limits pages. */
  result: number | null;
  /** The figure builder's name (results/<name>/). */
  name: string | null;
  cli: string | null;
}

export const PAGES: PageInfo[] = [
  { slug: "tax-alpha", nav: "Tax alpha", result: 1, name: "tax_alpha", cli: "tax-alpha" },
  { slug: "decay", nav: "Decay", result: 2, name: "decay", cli: "decay" },
  { slug: "name-cap", nav: "Name cap", result: 3, name: "name_cap", cli: "name-cap" },
  { slug: "onboarding", nav: "Onboarding", result: 4, name: "onboarding", cli: "onboarding" },
  { slug: "risk-models", nav: "Risk models", result: 5, name: "risk_accuracy", cli: "risk-accuracy" },
  { slug: "sensitivity", nav: "Sensitivity", result: 6, name: "sensitivity", cli: "sensitivity" },
  { slug: "methods", nav: "Methods", result: null, name: null, cli: null },
  { slug: "limits", nav: "Limits", result: null, name: null, cli: null },
];

export function page(slug: string): PageInfo {
  const p = PAGES.find((x) => x.slug === slug);
  if (!p) throw new Error(`no study page ${slug}`);
  return p;
}
