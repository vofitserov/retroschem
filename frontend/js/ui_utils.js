/**
 * RetroSchem Shared UI Utilities
 *
 * Lightweight cross-page helpers shared by Storefront (`/`),
 * Simulator Workbench (`/workbench.html`), and Training Data Explorer (`/training.html`).
 */

const _toastTimers = new WeakMap();

/**
 * Display a transient status toast message on any RetroSchem page.
 * Resolves `#toast` or `#toastMsg` automatically unless `elementId` is specified.
 *
 * @param {string} msg
 * @param {number} [ms=3200]
 * @param {boolean|{isError?: boolean, elementId?: string}} [errorOrOpts=false]
 */
export function showToast(msg, ms = 3200, errorOrOpts = false) {
  const opts =
    typeof errorOrOpts === "object" && errorOrOpts !== null
      ? errorOrOpts
      : { isError: Boolean(errorOrOpts) };
  const el =
    (opts.elementId ? document.getElementById(opts.elementId) : null) ||
    document.getElementById("toast") ||
    document.getElementById("toastMsg");
  if (!el) return;

  el.textContent = String(msg ?? "");
  el.classList.toggle("toast-error", Boolean(opts.isError));
  el.hidden = false;

  const prev = _toastTimers.get(el);
  if (prev) clearTimeout(prev);
  _toastTimers.set(
    el,
    setTimeout(() => {
      el.hidden = true;
    }, ms)
  );
}
