import { useCallback, useEffect, useState } from "react";

const STORAGE_KEY = "sparkdash.pearl.anonymize";
const EVENT_NAME = "sparkdash:pearl-anonymize";

function readStored(): boolean {
  try {
    return localStorage.getItem(STORAGE_KEY) === "1";
  } catch {
    return false;
  }
}

function writeStored(next: boolean): void {
  try {
    localStorage.setItem(STORAGE_KEY, next ? "1" : "0");
  } catch {
    // private browsing / storage unavailable
  }
  if (typeof window !== "undefined") {
    window.dispatchEvent(new CustomEvent<boolean>(EVENT_NAME, { detail: next }));
  }
}

/**
 * Shared anonymize toggle for Pearl Mining views.
 * Pressing 'p' (outside text inputs / modifiers) toggles hiding exact earnings & payout address.
 */
export function usePearlAnonymize(enableShortcut = true) {
  const [anonymize, setAnonymizeState] = useState<boolean>(readStored);

  const setAnonymize = useCallback((next: boolean | ((prev: boolean) => boolean)) => {
    setAnonymizeState((prev) => {
      const val = typeof next === "function" ? next(prev) : next;
      writeStored(val);
      return val;
    });
  }, []);

  const toggle = useCallback(() => {
    setAnonymize((v) => !v);
  }, [setAnonymize]);

  useEffect(() => {
    const onSync = (e: Event) => {
      const detail = (e as CustomEvent<boolean>).detail;
      if (typeof detail === "boolean") setAnonymizeState(detail);
    };
    window.addEventListener(EVENT_NAME, onSync);
    return () => window.removeEventListener(EVENT_NAME, onSync);
  }, []);

  useEffect(() => {
    if (!enableShortcut) return;
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.defaultPrevented || e.ctrlKey || e.metaKey || e.altKey) return;
      if (e.key.toLowerCase() !== "p") return;
      const target = e.target as HTMLElement | null;
      if (
        target &&
        (target.tagName === "INPUT" ||
          target.tagName === "TEXTAREA" ||
          target.tagName === "SELECT" ||
          target.isContentEditable)
      ) {
        return;
      }
      e.preventDefault();
      toggle();
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [enableShortcut, toggle]);

  return { anonymize, setAnonymize, toggle };
}
