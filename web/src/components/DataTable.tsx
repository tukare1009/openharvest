// The data table. Dense, virtualized, keyboard-driven.
//
// TanStack Table holds the column model and the table state (sort order,
// per-column filters, column sizes and resizing); TanStack Virtual draws
// only the rows on screen. The rows themselves are not TanStack row objects:
// payloads are columnar, so the row pipeline in rows.ts works on indices and
// the table is told the sorting, filtering and grouping are manual.

import {
  getCoreRowModel,
  useReactTable,
  type ColumnDef,
  type ColumnFiltersState,
  type ColumnSizingState,
  type SortingState,
} from "@tanstack/react-table";
import { useVirtualizer } from "@tanstack/react-virtual";
import {
  memo,
  useCallback,
  useEffect,
  useId,
  useLayoutEffect,
  useMemo,
  useRef,
  useState,
  type CSSProperties,
  type ReactNode,
  type RefObject,
} from "react";
import { int } from "../lib/format";
import { typing } from "../lib/keys";
import {
  filterRows,
  groupRows,
  orderGroups,
  layout,
  parseFilter,
  sortKeys,
  sortRows,
  type Group,
  type RowSource,
  type SortKey,
  type Test,
} from "./rows";

export interface Col extends RowSource {
  label: string;
  /** Unit or qualifier, on a second line of the header. */
  unit?: string;
  width: number;
  align?: "l" | "r";
  /** Class for the cell: "pos", "neg", "strong", "soft". */
  tone?: (i: number) => string;
  /**
   * An inline bar in place of text. `frac` is the share of the scale, from
   * −1 to 1: a bar grows right from the cell's left edge, or, with `diverge`,
   * left or right from a centre line. `clipped` marks a value beyond the
   * scale: the bar is full and broken near its end.
   */
  bar?: (i: number) => { frac: number; tone: string; clipped?: boolean } | null;
  diverge?: boolean;
  /** What the bar shows and how it is scaled, for its header's tooltip. */
  barNote?: string;
  /** The cell of a group's header row. */
  total?: (rows: Int32Array) => string;
  /** What the per-column filter accepts, as its placeholder. */
  hint?: string;
}

export interface TableProps {
  label: string;
  n: number;
  columns: Col[];
  /** Identity of the data: a new value means new rows. */
  version: unknown;
  sort: SortKey[];
  /** A filter owned by the screen (its search box and toggles), and a key that changes with it. */
  keep?: Test | null;
  keepKey?: string;
  groupBy?: string | null;
  empty: ReactNode;
  onOpen?: (row: number) => void;
  onActive?: (row: number | null) => void;
  onShown?: (rows: Int32Array) => void;
  picked?: ReadonlySet<number>;
  onPick?: (row: number) => void;
  /** The row the cursor should sit on (a row opened by its address). The cursor moves there when this changes. */
  cursor?: number | null;
  /** Extra single-key actions on the active row. */
  actions?: Record<string, (row: number) => void>;
  grid?: RefObject<HTMLDivElement | null>;
  /** Fixed height in px; without it the table fills its flex parent. */
  height?: number;
  /**
   * The screen's table: its keys work whenever no field has focus, without
   * the reader first clicking into the grid.
   */
  main?: boolean;
  /** Leave out the trailing columns that do not fit the frame, in place of a sideways scroll: for a table beside an open panel. */
  trim?: boolean;
}

/** The parts of a key event the table reads; React's and the document's both fit. */
interface KeyLike {
  key: string;
  altKey: boolean;
  ctrlKey: boolean;
  metaKey: boolean;
  shiftKey: boolean;
  target: EventTarget | null;
  preventDefault(): void;
  stopPropagation(): void;
}

const ROW = 25;
const HEAD = 45;
const FILTERS = 29;
const NONE: never[] = [];

export function DataTable(props: TableProps): ReactNode {
  const { n, version, keep, keepKey, groupBy, onActive, onShown } = props;
  const all = props.columns;
  // Grouped by a column whose cells would all read the same as the group's
  // header, that column is left out: the header already says it.
  const id = useId();
  const own = useRef<HTMLDivElement | null>(null);
  const grid = props.grid ?? own;
  const trim = props.trim ?? false;
  const [room, setRoom] = useState(0);
  useLayoutEffect(() => {
    const el = grid.current;
    if (!trim || !el) return;
    const measure = (): void => setRoom(el.clientWidth);
    measure();
    const watch = new ResizeObserver(measure);
    watch.observe(el);
    return () => watch.disconnect();
  }, [trim, grid]);
  const columns = useMemo(() => {
    const list = groupBy ? all.filter((c) => c.id !== groupBy || c.group !== undefined) : all;
    if (!trim || room === 0) return list;
    let used = 0;
    let fits = 0;
    for (const c of list) {
      used += c.width;
      if (used > room) break;
      fits++;
    }
    return list.slice(0, Math.max(2, fits));
  }, [all, groupBy, trim, room]);

  const [sorting, setSorting] = useState<SortingState>(props.sort);
  const [filters, setFilters] = useState<ColumnFiltersState>([]);
  const [sizing, setSizing] = useState<ColumnSizingState>({});
  const [showFilters, setShowFilters] = useState(false);
  const [open, setOpen] = useState<ReadonlySet<string>>(new Set());
  const [active, setActive] = useState(0);
  const [column, setColumn] = useState(0);
  // The column cursor is drawn once the reader has moved it; until then the sort mark is the only mark in the header.
  const [chose, setChose] = useState(false);

  const defs = useMemo<ColumnDef<never>[]>(
    () =>
      columns.map((c) => ({
        id: c.id,
        header: c.label,
        // Rows are not TanStack rows; the accessor only marks the column as one that sorts and filters.
        accessorFn: () => null,
        size: c.width,
        minSize: 36,
        maxSize: 640,
        sortDescFirst: c.type === "num",
        enableSorting: !c.bar,
        enableColumnFilter: !c.bar,
      })),
    [columns],
  );
  const table = useReactTable<never>({
    data: NONE,
    columns: defs,
    state: { sorting, columnFilters: filters, columnSizing: sizing },
    onSortingChange: setSorting,
    onColumnFiltersChange: setFilters,
    onColumnSizingChange: setSizing,
    manualSorting: true,
    manualFiltering: true,
    manualGrouping: true,
    enableSortingRemoval: false,
    enableMultiSort: true,
    columnResizeMode: "onChange",
    getCoreRowModel: getCoreRowModel(),
  });
  const headers = table.getHeaderGroups()[0]?.headers ?? [];
  const byId = useMemo(() => new Map(all.map((c) => [c.id, c])), [all]);

  // ----- the row pipeline -----

  const keyCache = useRef<{ version: unknown; keys: Map<string, Float64Array> }>({ version: null, keys: new Map() });
  const kept = useMemo(() => {
    const tests: Test[] = keep ? [keep] : [];
    for (const f of filters) {
      const col = byId.get(f.id);
      const test = col && parseFilter(String(f.value ?? ""), col);
      if (test) tests.push(test);
    }
    return filterRows(n, tests);
    // keepKey stands for keep (screens pass a fresh closure each render), and version for the data behind the columns.
  }, [n, version, keepKey, filters, byId]);

  const sorted = useMemo(() => {
    if (keyCache.current.version !== version) keyCache.current = { version, keys: new Map() };
    const keys = sorting.flatMap((s) => {
      const col = byId.get(s.id);
      if (!col) return [];
      let values = keyCache.current.keys.get(s.id);
      if (!values) {
        values = sortKeys(col, n);
        keyCache.current.keys.set(s.id, values);
      }
      return [{ values, desc: s.desc }];
    });
    return sortRows(kept.slice(), keys);
  }, [kept, sorting, byId, n, version]);

  const groups = useMemo<Group[] | null>(() => {
    const by = groupBy ? byId.get(groupBy) : null;
    if (!by) return null;
    const found = groupRows(sorted, by.group ?? by.text);
    // Groups follow the sort too: by the figure their header shows for the
    // sorted column, or, where it shows none, by their first row.
    const first = sorting[0];
    const col = first ? byId.get(first.id) : undefined;
    if (!first || !col || !col.total || col.type !== "num") return found;
    const figure = (rows: Int32Array): number | null => {
      let total = 0;
      let any = false;
      for (let k = 0; k < rows.length; k++) {
        const v = col.num?.(rows[k] as number);
        if (v === null || v === undefined || Number.isNaN(v)) continue;
        total += v;
        any = true;
      }
      return any ? total : null;
    };
    return orderGroups(found, figure, first.desc);
  }, [sorted, groupBy, byId, sorting]);

  const items = useMemo(() => layout(sorted, groups, (k) => open.has(k)), [sorted, groups, open]);

  useEffect(() => onShown?.(sorted), [sorted, onShown]);
  useEffect(() => setOpen(new Set()), [groupBy]);
  useEffect(() => setActive((a) => Math.max(0, Math.min(a, items.length - 1))), [items.length]);
  const activeItem = items.length ? (items[Math.min(active, items.length - 1)] ?? null) : null;
  useEffect(() => {
    onActive?.(activeItem !== null && activeItem >= 0 ? activeItem : null);
  }, [activeItem, onActive]);

  // ----- drawing -----

  const top = HEAD + (showFilters ? FILTERS : 0);
  const virtual = useVirtualizer({
    count: items.length,
    getScrollElement: () => grid.current,
    estimateSize: () => ROW,
    overscan: 10,
    scrollMargin: top,
    scrollPaddingStart: top,
  });

  const cursor = props.cursor ?? null;
  useEffect(() => {
    if (cursor === null) return;
    const at = items.indexOf(cursor);
    if (at >= 0) {
      setActive(at);
      virtual.scrollToIndex(at, { align: "auto" });
    }
    // The cursor follows the row asked for, not every change of the rows on screen.
  }, [cursor, items.length > 0]);

  const widths: Record<string, string> = {};
  headers.forEach((h, k) => (widths[`--c${k}`] = h.getSize() + "px"));
  const total = table.getTotalSize();

  const toggle = useCallback((key: string) => {
    setOpen((was) => {
      const next = new Set(was);
      if (next.has(key)) next.delete(key);
      else next.add(key);
      return next;
    });
  }, []);

  const move = (to: number) => {
    const next = Math.max(0, Math.min(items.length - 1, to));
    setActive(next);
    virtual.scrollToIndex(next, { align: "auto" });
  };

  const onKey = (event: KeyLike) => {
    const target = event.target as HTMLElement;
    if (target.tagName === "INPUT") {
      if (event.key === "Escape" || event.key === "Enter") {
        grid.current?.focus();
        event.preventDefault();
        event.stopPropagation();
      }
      return;
    }
    if (event.ctrlKey || event.metaKey) return;
    const page = Math.max(1, Math.floor(((grid.current?.clientHeight ?? 400) - top) / ROW) - 1);
    const header = headers[Math.min(column, headers.length - 1)];
    if (!header) return;
    let handled = true;
    if (event.altKey && (event.key === "ArrowLeft" || event.key === "ArrowRight")) {
      const size = header.getSize() + (event.key === "ArrowLeft" ? -16 : 16);
      setSizing((s) => ({ ...s, [header.id]: Math.max(36, Math.min(640, size)) }));
    } else if (event.altKey) {
      handled = false;
    } else if (event.key === "j" || event.key === "ArrowDown") move(active + 1);
    else if (event.key === "k" || event.key === "ArrowUp") move(active - 1);
    else if (event.key === "PageDown") move(active + page);
    else if (event.key === "PageUp") move(active - page);
    else if (event.key === "Home") move(0);
    else if (event.key === "End") move(items.length - 1);
    else if (event.key === "ArrowRight" || event.key === "ArrowLeft") {
      const step = event.key === "ArrowRight" ? 1 : -1;
      // The first press shows the cursor where it is; the next ones move it.
      if (chose) setColumn((c) => Math.max(0, Math.min(headers.length - 1, c + step)));
      setChose(true);
    }
    else if (event.key === "s" || event.key === "S") {
      if (header.column.getCanSort()) header.column.toggleSorting(undefined, event.shiftKey);
    } else if (event.key === "f") setShowFilters((v) => !v);
    else if (event.key === "Enter" || event.key === " ") {
      if (activeItem === null) handled = false;
      else if (activeItem < 0) toggle(groups?.[-activeItem - 1]?.key ?? "");
      else if (event.key === " " && props.onPick) props.onPick(activeItem);
      else if (event.key === "Enter" && props.onOpen) props.onOpen(activeItem);
      else handled = false;
    } else if (props.actions?.[event.key] && activeItem !== null && activeItem >= 0) {
      props.actions[event.key]?.(activeItem);
    } else handled = false;
    if (handled) event.preventDefault();
  };

  // The screen's table answers its keys from anywhere on the page that is
  // not a field, a chart, another table or an open dialog.
  const latest = useRef(onKey);
  latest.current = onKey;
  const main = props.main ?? false;
  useEffect(() => {
    if (!main) return;
    const on = (event: KeyboardEvent) => {
      const el = event.target as HTMLElement | null;
      const g = grid.current;
      if (event.defaultPrevented || !g || !el || g.contains(el) || typing(event)) return;
      if (document.querySelector("dialog[open]")) return;
      if (el.closest?.(".plot, [role=grid], [role=treegrid]")) return;
      // A focused button or link keeps the keys that press it.
      if ((event.key === "Enter" || event.key === " ") && el.closest?.("button, a, summary")) return;
      latest.current(event);
    };
    document.addEventListener("keydown", on);
    return () => document.removeEventListener("keydown", on);
  }, [main, grid]);

  // The first column that shows a group figure: the group's name spans the columns before it.
  const span = Math.max(1, columns.findIndex((c, k) => k > 0 && c.total));
  const spanWidth = headers.slice(0, span).reduce((w, h) => w + h.getSize(), 0);

  // A fixed height takes the table out of the flex layout, or it would grow to its content and draw every row.
  const style = { ...widths, ...(props.height ? { height: props.height, flex: "none" } : {}) } as CSSProperties;
  return (
    <div
      className={props.onPick ? "dt pickable" : "dt"}
      role={groups ? "treegrid" : "grid"}
      aria-label={props.label}
      aria-rowcount={items.length + 1}
      aria-colcount={columns.length}
      aria-activedescendant={items.length ? `${id}-r${Math.min(active, items.length - 1)}` : undefined}
      tabIndex={0}
      ref={grid}
      onKeyDown={onKey}
      style={style}
    >
      <div className="dt-head" role="rowgroup" style={{ width: total }}>
        <div className="dt-hrow" role="row" aria-rowindex={1}>
          {headers.map((h, k) => {
            const col = columns[k];
            if (!col) return null;
            const dir = h.column.getIsSorted();
            const order = sorting.length > 1 && dir ? sorting.findIndex((s) => s.id === h.id) + 1 : 0;
            return (
              <div
                key={h.id}
                role="columnheader"
                aria-colindex={k + 1}
                aria-label={col.bar ? `${col.label}, as a bar` : undefined}
                title={col.bar ? col.barNote : undefined}
                aria-sort={dir === "asc" ? "ascending" : dir === "desc" ? "descending" : col.bar ? undefined : "none"}
                className={`dt-th${align(col)}${chose && k === column ? " cur" : ""}${k === headers.length - 1 ? " last" : ""}`}
                style={{ width: `var(--c${k})` }}
              >
                {col.bar ? (
                  <span className="dt-pad" />
                ) : (
                  <button
                    type="button"
                    tabIndex={-1}
                    title={`Sort by ${col.label.toLowerCase()}${col.unit ? ", " + col.unit : ""}`}
                    onClick={(e) => {
                      setColumn(k);
                      h.column.toggleSorting(undefined, e.shiftKey);
                      grid.current?.focus();
                    }}
                  >
                    {col.label}
                    {dir ? <span className="dt-dir">{dir === "asc" ? "▲" : "▼"}</span> : null}
                    {order ? <sup>{order}</sup> : null}
                    <small>{col.unit ?? "\u00a0"}</small>
                  </button>
                )}
                <span
                  className={`dt-resize${h.column.getIsResizing() ? " on" : ""}`}
                  onMouseDown={h.getResizeHandler()}
                  onTouchStart={h.getResizeHandler()}
                  onDoubleClick={() => h.column.resetSize()}
                />
              </div>
            );
          })}
        </div>
        {showFilters ? (
          <div className="dt-frow" role="row">
            {headers.map((h, k) => {
              const col = columns[k];
              if (!col) return null;
              return (
                <div key={h.id} role="gridcell" className={align(col).trim()} style={{ width: `var(--c${k})`, textAlign: col.align === "l" || col.type === "text" ? "left" : "right" }}>
                  {col.bar ? null : (
                    <input
                      type="text"
                      aria-label={`Filter ${col.label.toLowerCase()}${col.unit ? ", " + col.unit : ""}`}
                      title={col.date ? "For example >2012-06-30, or 2012-01-01..2012-12-31" : col.type === "num" ? `For example ${col.hint ?? ">100"}, <0, 10..20, or text to match` : "Text to match"}
                      value={String(h.column.getFilterValue() ?? "")}
                      onChange={(e) => h.column.setFilterValue(e.target.value)}
                    />
                  )}
                </div>
              );
            })}
          </div>
        ) : null}
      </div>
      <div className="dt-body" role="rowgroup" style={{ height: items.length ? virtual.getTotalSize() : undefined, width: total }}>
        {items.length === 0 ? (
          <div role="row">
            <div role="gridcell" className="dt-empty" aria-colspan={columns.length}>
              {props.empty}
            </div>
          </div>
        ) : null}
        {virtual.getVirtualItems().map((v) => {
          const item = items[v.index];
          const y = v.start - top;
          if (item === undefined) return null;
          if (item < 0) {
            const g = groups?.[-item - 1];
            if (!g) return null;
            return (
              <GroupRow
                key={"g" + g.key}
                id={`${id}-r${v.index}`}
                index={v.index}
                y={y}
                group={g}
                open={open.has(g.key)}
                current={v.index === active}
                columns={columns}
                span={span}
                spanWidth={spanWidth}
                onClick={() => {
                  setActive(v.index);
                  toggle(g.key);
                }}
              />
            );
          }
          return (
            <Row
              key={item}
              id={`${id}-r${v.index}`}
              index={v.index}
              y={y}
              row={item}
              columns={columns}
              version={version}
              current={v.index === active}
              level={groups ? 2 : undefined}
              picked={props.picked?.has(item) ?? false}
              onSelect={setActive}
              onOpen={props.onOpen}
            />
          );
        })}
      </div>
    </div>
  );
}

function align(col: Col): string {
  if (col.bar) return " b";
  return col.align === "l" || (col.type === "text" && col.align !== "r") ? " l" : "";
}

interface RowProps {
  id: string;
  index: number;
  y: number;
  row: number;
  columns: Col[];
  version: unknown;
  current: boolean;
  level?: number;
  picked: boolean;
  onSelect: (index: number) => void;
  onOpen?: (row: number) => void;
}

const Row = memo(function Row({ id, index, y, row, columns, current, level, picked, onSelect, onOpen }: RowProps) {
  return (
    <div
      id={id}
      role="row"
      aria-rowindex={index + 2}
      aria-level={level}
      aria-selected={current}
      className={`dt-row${current ? " cur" : ""}${picked ? " picked" : ""}`}
      style={{ transform: `translateY(${y}px)` }}
      onClick={() => onSelect(index)}
      onDoubleClick={onOpen ? () => onOpen(row) : undefined}
    >
      {columns.map((c, k) => {
        const bar = c.bar?.(row);
        const extra = c.tone?.(row);
        return (
          <div key={c.id} role="gridcell" className={`dt-td${align(c)}${extra ? " " + extra : ""}${k === columns.length - 1 ? " last" : ""}`} style={{ width: `var(--c${k})` }}>
            {c.bar ? <Bar bar={bar ?? null} diverge={c.diverge ?? false} /> : c.text(row)}
          </div>
        );
      })}
    </div>
  );
});

/** A cell's bar: from the left edge, or from a centre line with losses to the left of it. */
function Bar({ bar, diverge }: { bar: { frac: number; tone: string; clipped?: boolean } | null; diverge: boolean }): ReactNode {
  if (!diverge) {
    if (!bar) return null;
    return <span className={`bar ${bar.tone}${bar.clipped ? " clipped" : ""}`} style={{ width: `${Math.max(2, Math.min(1, Math.abs(bar.frac)) * 100)}%` }} />;
  }
  const size = bar ? Math.max(2, Math.min(1, Math.abs(bar.frac)) * 50) : 0;
  return (
    <span className="dbar">
      {bar ? <span className={`bar ${bar.tone}${bar.frac < 0 ? " left" : " right"}${bar.clipped ? " clipped" : ""}`} style={{ width: `${size}%` }} /> : null}
    </span>
  );
}

interface GroupProps {
  id: string;
  index: number;
  y: number;
  group: Group;
  open: boolean;
  current: boolean;
  columns: Col[];
  span: number;
  spanWidth: number;
  onClick: () => void;
}

const GroupRow = memo(function GroupRow({ id, index, y, group, open, current, columns, span, spanWidth, onClick }: GroupProps) {
  return (
    <div
      id={id}
      role="row"
      aria-rowindex={index + 2}
      aria-level={1}
      aria-expanded={open}
      aria-selected={current}
      className={`dt-row grp${current ? " cur" : ""}`}
      style={{ transform: `translateY(${y}px)` }}
      onClick={onClick}
    >
      <div role="gridcell" className="dt-td l" aria-colspan={span} style={{ width: spanWidth }}>
        <span className="tw" aria-hidden="true">{open ? "▾" : "▸"}</span>
        {group.key || "(none)"} <span className="quiet">· {int(group.rows.length)}</span>
      </div>
      {columns.slice(span).map((c, k) => (
        <div key={c.id} role="gridcell" className={`dt-td${align(c)}`} style={{ width: `var(--c${k + span})` }}>
          {c.total ? c.total(group.rows) : ""}
        </div>
      ))}
    </div>
  );
});
