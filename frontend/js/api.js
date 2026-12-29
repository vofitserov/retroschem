/**
 * RetroSchem Frontend HTTP API Client
 *
 * Thin, dependency-free ES module wrapping every `/api/*` endpoint grouped by
 * domain (`workbench`, `storefront`, `training`) with typed `ApiError`,
 * `AbortSignal` passthrough, and cached `/api/library` lookup.
 */

export class ApiError extends Error {
  constructor(status, message, body = null) {
    super(message);
    this.name = "ApiError";
    this.status = status;
    this.body = body;
  }
}

function buildQuery(params = {}) {
  const qs = new URLSearchParams();
  for (const [k, v] of Object.entries(params)) {
    if (v === null || v === undefined || v === "") continue;
    qs.set(k, String(v));
  }
  const s = qs.toString();
  return s ? `?${s}` : "";
}

async function requestJson(url, options = {}) {
  const res = await fetch(url, options);
  const text = await res.text();
  let data = null;
  try {
    data = text ? JSON.parse(text) : {};
  } catch {
    data = { detail: text };
  }
  if (!res.ok) {
    const msg =
      (data && typeof data === "object" && data.detail ? String(data.detail) : null) ||
      `HTTP ${res.status}`;
    throw new ApiError(res.status, msg, data);
  }
  return data;
}

async function requestText(url, options = {}) {
  const res = await fetch(url, options);
  const text = await res.text();
  if (!res.ok) {
    let msg = `HTTP ${res.status}`;
    try {
      const parsed = text ? JSON.parse(text) : null;
      if (parsed?.detail) msg = String(parsed.detail);
    } catch {
      if (text) msg = text;
    }
    throw new ApiError(res.status, msg, text);
  }
  return text;
}

function jsonPost(url, payload, { method = "POST", signal } = {}) {
  return requestJson(url, {
    method,
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
    signal,
  });
}

let _libraryPromise = null;

export const api = Object.freeze({
  health({ signal } = {}) {
    return requestJson("/api/health", { signal });
  },

  library({ refresh = false, signal } = {}) {
    if (refresh || !_libraryPromise) {
      _libraryPromise = requestJson("/api/library", { signal }).catch((err) => {
        _libraryPromise = null;
        throw err;
      });
    }
    return _libraryPromise;
  },

  workbench: Object.freeze({
    samples({ signal } = {}) {
      return requestJson("/api/samples", { signal });
    },

    sampleGifUrl(sampleId) {
      return `/api/samples/${encodeURIComponent(sampleId)}/gif`;
    },

    loadSample(sampleId, params = {}, { signal } = {}) {
      const qs = buildQuery(params);
      return requestJson(`/api/samples/${encodeURIComponent(sampleId)}/load${qs}`, {
        method: "POST",
        signal,
      });
    },

    extract(file, { options = {}, crop = null, signal } = {}) {
      const fd = new FormData();
      fd.append("file", file);
      for (const [k, v] of Object.entries(options)) {
        if (v !== null && v !== undefined) fd.append(k, String(v));
      }
      if (crop) {
        fd.append("crop_x", String(crop.x));
        fd.append("crop_y", String(crop.y));
        fd.append("crop_w", String(crop.w));
        fd.append("crop_h", String(crop.h));
      }
      return requestJson("/api/extract", { method: "POST", body: fd, signal });
    },

    validate(schematic, { signal } = {}) {
      return jsonPost("/api/validate", schematic, { signal });
    },

    autofix(schematic, { signal } = {}) {
      return jsonPost("/api/autofix", schematic, { signal });
    },

    simulate(payload, { signal } = {}) {
      return jsonPost("/api/simulate", payload, { signal });
    },

    exportAsc(payload, { signal } = {}) {
      return requestText("/api/export/asc", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
        signal,
      });
    },

    exportAsy(payload, { signal } = {}) {
      return jsonPost("/api/export/asy", payload, { signal });
    },

    exportCir(payload, { signal } = {}) {
      return requestText("/api/export/cir", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
        signal,
      });
    },

    importAsc({ ascText, title = "Imported LTspice Schematic" }, { signal } = {}) {
      return jsonPost("/api/import/asc", { asc_text: ascText, title }, { signal });
    },
  }),

  storefront: Object.freeze({
    stats({ limit = 25, signal } = {}) {
      return requestJson(`/api/store/stats${buildQuery({ limit })}`, { signal });
    },

    demoTiles({ signal } = {}) {
      return requestJson("/api/demo-tiles", { signal });
    },

    uploadJob(file, { crop = null, signal } = {}) {
      const fd = new FormData();
      fd.append("file", file);
      if (crop) {
        fd.append("crop_x", String(crop.x));
        fd.append("crop_y", String(crop.y));
        fd.append("crop_w", String(crop.w));
        fd.append("crop_h", String(crop.h));
      }
      return requestJson("/api/jobs/upload", { method: "POST", body: fd, signal });
    },

    runDemoTile(tileId, { signal } = {}) {
      return requestJson(`/api/jobs/demo/${encodeURIComponent(tileId)}`, {
        method: "POST",
        signal,
      });
    },

    async exportEdited(jobId, fmt, schematic, { token = null, signal } = {}) {
      const qs = buildQuery({ token });
      const res = await fetch(
        `/api/jobs/${encodeURIComponent(jobId)}/export/${encodeURIComponent(fmt)}${qs}`,
        {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(schematic),
          signal,
        }
      );
      if (!res.ok) {
        let msg = `HTTP ${res.status}`;
        try {
          const data = await res.json();
          if (data?.detail) msg = String(data.detail);
        } catch {
          // keep HTTP status
        }
        throw new ApiError(res.status, msg);
      }
      const disp = res.headers.get("content-disposition") || "";
      const match = disp.match(/filename="?([^";]+)"?/i);
      const filename = match ? match[1] : `schematic.${fmt}`;
      const blob = await res.blob();
      return { blob, filename };
    },

    getJob(jobId, { sessionId = null, token = null, includePreviews = false, signal } = {}) {
      const qs = buildQuery({
        session_id: sessionId,
        token,
        include_previews: includePreviews ? "true" : null,
      });
      return requestJson(`/api/jobs/${encodeURIComponent(jobId)}${qs}`, { signal });
    },

    createCheckout(jobId, { buyerEmail = null, signal } = {}) {
      const body = buyerEmail ? { buyer_email: buyerEmail } : {};
      return jsonPost(`/api/jobs/${encodeURIComponent(jobId)}/checkout`, body, { signal });
    },

    confirmCheckout(jobId, { orderId = null, buyerEmail = null, signal } = {}) {
      return jsonPost(
        `/api/jobs/${encodeURIComponent(jobId)}/checkout/confirm`,
        { order_id: orderId, buyer_email: buyerEmail },
        { signal }
      );
    },
  }),

  training: Object.freeze({
    summary({ origin = "real", signal } = {}) {
      return requestJson(`/api/training-data/summary${buildQuery({ origin })}`, { signal });
    },

    refreshCatalog({ signal } = {}) {
      return requestJson("/api/training-data/catalog/refresh", { method: "POST", signal });
    },

    listItems(filters = {}, { signal } = {}) {
      return requestJson(`/api/training-data/items${buildQuery(filters)}`, { signal });
    },

    getItem(itemId, { signal } = {}) {
      return requestJson(`/api/training-data/items/${encodeURIComponent(itemId)}`, { signal });
    },

    getItemLayers(itemId, { refresh = false, signal } = {}) {
      const qs = refresh ? "?refresh=true" : "";
      return requestJson(`/api/training-data/items/${encodeURIComponent(itemId)}/layers${qs}`, {
        signal,
      });
    },

    saveLabels(itemId, payload, { signal } = {}) {
      return jsonPost(`/api/training-data/items/${encodeURIComponent(itemId)}/labels`, payload, {
        method: "PUT",
        signal,
      });
    },

    revertLabels(itemId, { signal } = {}) {
      return requestJson(`/api/training-data/items/${encodeURIComponent(itemId)}/revert`, {
        method: "POST",
        signal,
      });
    },

    // --- R&D Studio: Storefront Uploads Inbox ---
    listUploads({ limit = 100, signal } = {}) {
      return requestJson(`/api/training-data/uploads${buildQuery({ limit })}`, { signal });
    },

    getUpload(jobId, { signal } = {}) {
      return requestJson(`/api/training-data/uploads/${encodeURIComponent(jobId)}`, { signal });
    },

    sliceUpload(jobId, { brand = "", model = "", sheetName = "", signal } = {}) {
      return jsonPost(
        `/api/training-data/uploads/${encodeURIComponent(jobId)}/slice`,
        { brand, model, sheet_name: sheetName },
        { signal }
      );
    },

    // --- R&D Studio: Full Schematic Sheet Ingestion & Auto-Tiling ---
    listSheets({ signal } = {}) {
      return requestJson("/api/training-data/sheets", { signal });
    },

    uploadSheet(file, { brand = "", model = "", sheetName = "", signal } = {}) {
      const fd = new FormData();
      fd.append("file", file);
      if (brand) fd.append("brand", brand);
      if (model) fd.append("model", model);
      if (sheetName) fd.append("sheet_name", sheetName);
      return requestJson("/api/training-data/sheets/upload", { method: "POST", body: fd, signal });
    },

    sheetImageUrl(sheetId) {
      return `/api/training-data/sheets/${encodeURIComponent(sheetId)}/image`;
    },

    // --- R&D Studio: Recognition Issue Flagger & Queue ---
    listIssues(filters = {}, { signal } = {}) {
      return requestJson(`/api/training-data/issues${buildQuery(filters)}`, { signal });
    },

    createIssue(payload, { signal } = {}) {
      return jsonPost("/api/training-data/issues", payload, { signal });
    },

    updateIssue(issueId, payload, { signal } = {}) {
      return jsonPost(`/api/training-data/issues/${encodeURIComponent(issueId)}`, payload, {
        method: "PATCH",
        signal,
      });
    },

    deleteIssue(issueId, { signal } = {}) {
      return requestJson(`/api/training-data/issues/${encodeURIComponent(issueId)}`, {
        method: "DELETE",
        signal,
      });
    },

    issueCropUrl(issueId) {
      return `/api/training-data/issues/${encodeURIComponent(issueId)}/crop`;
    },

    getIssueBrief(issueId, { signal } = {}) {
      return requestJson(`/api/training-data/issues/${encodeURIComponent(issueId)}/brief`, {
        signal,
      });
    },
  }),
});
