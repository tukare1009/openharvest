// Form controls. Native elements throughout: a select is a select, a checkbox
// a checkbox, so keyboard and screen-reader behaviour is the platform's.

import { useId, type ReactNode } from "react";

export interface Option<T extends string> {
  value: T;
  label: string;
}

export interface SegmentedProps<T extends string> {
  label: string;
  value: T;
  options: Option<T>[];
  onChange: (value: T) => void;
}

/** A small set of exclusive choices, all visible. */
export function Segmented<T extends string>({ label, value, options, onChange }: SegmentedProps<T>): ReactNode {
  return (
    <span className="seg" role="group" aria-label={label}>
      {options.map((o) => (
        <button key={o.value} type="button" aria-pressed={o.value === value} onClick={() => onChange(o.value)}>
          {o.label}
        </button>
      ))}
    </span>
  );
}

export interface CheckProps {
  label: string;
  checked: boolean;
  onChange: (checked: boolean) => void;
  disabled?: boolean;
}

export function Check({ label, checked, onChange, disabled }: CheckProps): ReactNode {
  return (
    <label className="check">
      <input type="checkbox" checked={checked} disabled={disabled} onChange={(e) => onChange(e.target.checked)} /> {label}
    </label>
  );
}

export interface PickProps<T extends string> {
  label: string;
  value: T;
  options: Option<T>[];
  onChange: (value: T) => void;
  disabled?: boolean;
}

/** A labelled select on one line, for a filter bar. */
export function Pick<T extends string>({ label, value, options, onChange, disabled }: PickProps<T>): ReactNode {
  return (
    <label className="inline">
      {label}
      <select value={value} disabled={disabled} onChange={(e) => onChange(e.target.value as T)}>
        {options.map((o) => (
          <option key={o.value} value={o.value}>
            {o.label}
          </option>
        ))}
      </select>
    </label>
  );
}

export interface FieldProps {
  label: string;
  value: string;
  onChange: (value: string) => void;
  /** Shown under the field, for the few settings whose number needs a sentence. */
  hint?: string;
  /** Set when the value cannot be used. A few words: it sits on the label's line, so nothing moves when it appears. */
  error?: string | null;
  placeholder?: string;
  disabled?: boolean;
  inputMode?: "decimal" | "numeric" | "text";
}

/** A labelled text field. Its error shares the label's line; its hint, if it has one, goes under it. */
export function Field({ label, value, onChange, hint, error, placeholder, disabled, inputMode = "decimal" }: FieldProps): ReactNode {
  const id = useId();
  const described = [error ? id + "e" : "", hint ? id + "h" : ""].filter(Boolean).join(" ");
  return (
    <label className="field">
      <span className="name">
        <span>{label}</span>
        {error ? (
          <span className="err" id={id + "e"}>
            {error}
          </span>
        ) : null}
      </span>
      <input
        type="text"
        inputMode={inputMode}
        value={value}
        placeholder={placeholder}
        disabled={disabled}
        aria-invalid={error ? true : undefined}
        aria-describedby={described || undefined}
        onChange={(e) => onChange(e.target.value)}
      />
      {hint ? (
        <span className="hint" id={id + "h"}>
          {hint}
        </span>
      ) : null}
    </label>
  );
}

export interface SearchProps {
  label: string;
  placeholder: string;
  value: string;
  onChange: (value: string) => void;
  /** Called on Escape and Enter: the screen puts focus back on its table. */
  onLeave?: () => void;
  size?: number;
}

/** The filter box of a table. The screen's "/" shortcut focuses it by its data attribute. */
export function Search({ label, placeholder, value, onChange, onLeave, size = 26 }: SearchProps): ReactNode {
  return (
    <input
      type="text"
      data-search
      aria-label={label}
      placeholder={placeholder}
      size={size}
      value={value}
      onChange={(e) => onChange(e.target.value)}
      onKeyDown={(e) => {
        if (e.key === "Escape" || e.key === "Enter") {
          e.preventDefault();
          if (e.key === "Escape" && value) onChange("");
          else onLeave?.();
        }
      }}
    />
  );
}

export function focusSearch(): void {
  document.querySelector<HTMLInputElement>("input[data-search]")?.focus();
}
