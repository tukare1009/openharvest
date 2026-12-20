// Keyboard shortcuts. One listener on the document; a screen registers the
// keys it handles and the help dialog lists them from the same table, so
// what is documented is what is bound.

import { useEffect } from "react";

export interface Shortcut {
  keys: string;
  does: string;
  run?: (event: KeyboardEvent) => void;
}

export const GLOBAL: Shortcut[] = [
  { keys: "1  to  6", does: "Go to Account, Lots, Harvest, Rebalance, Risk, Runs" },
  { keys: "r", does: "Choose a run" },
  { keys: "d", does: "Choose a day" },
  { keys: "t", does: "Switch between light and dark" },
  { keys: "?", does: "Show or hide this list" },
  { keys: "Esc", does: "Leave a field or close a panel" },
];

export const TABLE: Shortcut[] = [
  { keys: "/", does: "Filter the table" },
  { keys: "j  k  or  ↓  ↑", does: "Move one row" },
  { keys: "PgDn  PgUp  Home  End", does: "Move a page, or to the first or last row" },
  { keys: "←  →", does: "Choose a column" },
  { keys: "s", does: "Sort by the chosen column; Shift+s adds it as a second key" },
  { keys: "f", does: "Show or hide a filter for each column: text to match, or >100, <0, 10..20" },
  { keys: "Alt+←  Alt+→", does: "Narrow or widen the chosen column" },
  { keys: "Enter", does: "Open the row, or open and close a group" },
];

export const CHART: Shortcut[] = [
  { keys: "drag", does: "Zoom to the dragged range" },
  { keys: "Shift+drag", does: "Pan" },
  { keys: "+  −", does: "Zoom in or out (chart focused)" },
  { keys: "←  →", does: "Pan (chart focused)" },
  { keys: "0  or  double-click", does: "Show the whole run" },
];

/** True when the event comes from somewhere that takes typing. */
export function typing(event: KeyboardEvent): boolean {
  const el = event.target as HTMLElement | null;
  if (!el) return false;
  const tag = el.tagName;
  return tag === "INPUT" || tag === "SELECT" || tag === "TEXTAREA" || el.isContentEditable;
}

/** Bind single-key shortcuts for as long as the component is mounted. */
export function useKeys(map: Record<string, (event: KeyboardEvent) => void>, deps: unknown[]): void {
  useEffect(() => {
    const on = (event: KeyboardEvent) => {
      if (event.ctrlKey || event.metaKey || event.altKey || typing(event)) return;
      if (document.querySelector("dialog[open]") && event.key !== "?") return;
      const handler = map[event.key];
      if (handler) {
        handler(event);
        event.preventDefault();
      }
    };
    document.addEventListener("keydown", on);
    return () => document.removeEventListener("keydown", on);
    // The caller lists what its handlers read, as it would for an effect of its own.
  }, deps);
}

export function setTheme(next?: "light" | "dark"): void {
  const root = document.documentElement;
  const now = root.classList.contains("theme-dark") ? "dark" : "light";
  const to = next ?? (now === "dark" ? "light" : "dark");
  root.className = "theme-" + to;
  try {
    localStorage.setItem("theme", to);
  } catch {
    // Private mode: the choice lasts for this page.
  }
}
