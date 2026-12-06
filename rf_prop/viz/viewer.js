// The offline signal viewer. Task w2-3. Embedded by uavrt_sim/viz/page.py into one HTML file
// together with plotly.js and the data; it makes no network request.
//
// Height references: volumes store power on levels of constant height above the ground below the
// drone. Above-the-tag and above-sea-level views interpolate each column linearly in dB between
// the two stored levels that bracket the wanted height, and are blank outside the stored band.
// This is the same arithmetic as uavrt_sim/viz/core.py column_interp; tests/test_viz_js.py runs
// both on the same columns.
"use strict";

// ---- pure functions (also run under node by the tests) -----------------------------------------

function columnInterp(zl, vl, z) {
  // zl: heights above sea level of the stored levels, increasing; vl: values at them.
  const H = zl.length;
  if (!(z >= zl[0] && z <= zl[H - 1])) return NaN;
  if (H === 1) return vl[0];
  let i = 0;
  while (i < H - 2 && zl[i + 1] <= z) i++;
  const f = (z - zl[i]) / (zl[i + 1] - zl[i]);
  return vl[i] + f * (vl[i + 1] - vl[i]);
}

function locate(arr, x) {
  // [index, fraction] of x in increasing arr, or null outside it.
  const n = arr.length;
  if (n === 1) return Math.abs(x - arr[0]) < 1e-9 ? [0, 0] : null;
  if (!(x >= arr[0] && x <= arr[n - 1])) return null;
  let lo = 0, hi = n - 1;
  while (hi - lo > 1) { const m = (lo + hi) >> 1; if (arr[m] <= x) lo = m; else hi = m; }
  return [lo, (x - arr[lo]) / (arr[hi] - arr[lo])];
}

function bilinear(get, a, b) {
  // Bilinear interpolation of get(i, j) at north position a = [i, fi], east position b = [j, fj].
  // NaN if any corner that carries weight is not finite.
  const [i, fi] = a, [j, fj] = b;
  const corners = [[(1 - fi) * (1 - fj), i, j], [(1 - fi) * fj, i, j + 1], [fi * (1 - fj), i + 1, j], [fi * fj, i + 1, j + 1]];
  let s = 0;
  for (const [w, ii, jj] of corners) {
    if (w === 0) continue;
    const v = get(ii, jj);
    if (!Number.isFinite(v)) return NaN;
    s += w * v;
  }
  return s;
}

function decodeF32(b64) {
  const bin = atob(b64);
  const u = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) u[i] = bin.charCodeAt(i);
  return new Float32Array(u.buffer);
}

if (typeof module !== "undefined") module.exports = { columnInterp, locate, bilinear };

// ---- the page ---------------------------------------------------------------------------------

if (typeof document !== "undefined") (function () {
  const D = JSON.parse(document.getElementById("uavrt-data").textContent);
  const $ = (id) => document.getElementById(id);
  const E = D.grid.east_m, N = D.grid.north_m, HAGL = D.grid.height_agl_m;
  const nE = E.length, nN = N.length, nH = HAGL.length, nT = D.tags.length;
  const files = D.files.map((f) => ({ ...f, power: decodeF32(f.power), ground: decodeF32(f.ground) }));
  const relief = decodeF32(D.relief);
  const dE = nE > 1 ? (E[nE - 1] - E[0]) / (nE - 1) : 50, dN = nN > 1 ? (N[nN - 1] - N[0]) / (nN - 1) : 50;
  const POWER_UNIT = "dBm at the receiver input";
  const AX_E = "east of the site reference point (m)", AX_N = "north of the site reference point (m)";
  const AX_Z = "height above sea level (m)";
  const PLOT_CONFIG = { displaylogo: false, responsive: true, toImageButtonOptions: { format: "png", scale: 2 } };
  const GROUND_COLOR = "#8c6d46", CLUTTER_COLOR = "rgba(27,120,55,0.55)", HEARD_COLOR = "#e66100";
  // Okabe and Ito, "Color Universal Design" (2008): eight colors told apart with common color
  // vision deficiencies. Used for lines that stand for categories (heights, flights).
  const OKABE_ITO = ["#0072B2", "#E69F00", "#009E73", "#CC79A7", "#56B4E9", "#D55E00", "#F0E442", "#000000"];

  const S = {
    field: "f0", tag: nT > 1 ? "max" : 0, ref: "agl", refTag: 0,
    hIdx: 0, hVal: { tag: 50, amsl: 0 },
    prange: D.ranges.power.slice(), dmax: D.ranges.diff || 3,
    thrOn: false, thr: Math.round((D.ranges.power[0] + D.ranges.power[1]) / 2),
    cross: { n: Math.floor(nN / 2), e: Math.floor(nE / 2) }, line: null,
    pulsesOn: true, pulseFlight: "all", pulseTag: "all", pulseColor: "signal",
    iso: [{ on: true, level: 0 }, { on: false, level: 0 }, { on: false, level: 0 }], exag: 3,
    section: 0, comps: {}, los: { d: 0, h: 0 }, tab: "maps",
  };
  // Start the "above the tag" slider at the first stored level above the tag, a height that
  // exists near every tag; and the sea-level slider in the middle of the band.
  const gmin = Math.min(...files[0].ground.filter(Number.isFinite)), gmax = Math.max(...files[0].ground.filter(Number.isFinite));
  S.hVal.amsl = Math.round((gmin + HAGL[0] + gmax + HAGL[nH - 1]) / 2 / 5) * 5;
  S.hVal.tag = Math.round(HAGL[Math.min(2, nH - 1)]);
  S.iso[0].level = Math.round(S.thr); S.iso[1].level = S.iso[0].level - 10; S.iso[2].level = S.iso[0].level + 10;
  // When the tag is first selected the cross goes through the first tag.
  if (nT > 0) {
    const a = locate(N, D.tags[0].north_m), b = locate(E, D.tags[0].east_m);
    if (a && b) S.cross = { n: a[0] + Math.round(a[1]), e: b[0] + Math.round(b[1]) };
  }

  // ---- data access ----
  const P = (f, t, h, n, e) => files[f].power[((t * nH + h) * nN + n) * nE + e];
  const G = (f, n, e) => files[f].ground[n * nE + e];
  const tagAmsl = (t) => D.tags[t].amsl_m;
  const isDiff = () => S.field === "diff";
  const filesNeeded = () => (S.field === "diff" ? [0, 1] : S.field === "f1" ? [1] : [0]);
  const tagsNeeded = () => (S.tag === "max" ? [...Array(nT).keys()] : [S.tag]);
  const scale = () => (isDiff() ? D.colorscales.diff : D.colorscales.power);
  const zr = () => (isDiff() ? [-S.dmax, S.dmax] : S.prange);
  const unit = () => (isDiff() ? "dB, second file minus first" : POWER_UNIT);
  const unitShort = () => (isDiff() ? "dB" : "dBm");

  function combine(perFilePerTag) {
    // perFilePerTag[fileIndexInNeeded][tagIndexInNeeded] = array; returns the field shown.
    const one = (arrs) => {
      if (arrs.length === 1) return arrs[0];
      const out = new Float64Array(arrs[0].length);
      for (let i = 0; i < out.length; i++) {
        let m = -Infinity, any = false;
        for (const a of arrs) if (Number.isFinite(a[i])) { any = true; if (a[i] > m) m = a[i]; }
        out[i] = any ? m : NaN;
      }
      return out;
    };
    const per = perFilePerTag.map(one);
    if (per.length === 1) return per[0];
    const out = new Float64Array(per[0].length);
    for (let i = 0; i < out.length; i++) out[i] = per[1][i] - per[0][i];
    return out;
  }

  function targetAmsl() {
    return S.ref === "amsl" ? S.hVal.amsl : tagAmsl(S.refTag) + S.hVal.tag;
  }

  function overheadPerTag(f, t) {
    const out = new Float64Array(nN * nE);
    if (S.ref === "agl") {
      for (let n = 0; n < nN; n++) for (let e = 0; e < nE; e++) out[n * nE + e] = P(f, t, S.hIdx, n, e);
      return out;
    }
    const z = targetAmsl(), zl = new Float64Array(nH), vl = new Float64Array(nH);
    for (let n = 0; n < nN; n++) for (let e = 0; e < nE; e++) {
      const g = G(f, n, e);
      for (let k = 0; k < nH; k++) { zl[k] = g + HAGL[k]; vl[k] = P(f, t, k, n, e); }
      out[n * nE + e] = columnInterp(zl, vl, z);
    }
    return out;
  }

  function overhead() {
    return combine(filesNeeded().map((f) => tagsNeeded().map((t) => overheadPerTag(f, t))));
  }

  const to2d = (flat, rows, cols) => {
    const out = [];
    for (let r = 0; r < rows; r++) {
      const row = new Array(cols);
      for (let c = 0; c < cols; c++) { const v = flat[r * cols + c]; row[c] = Number.isFinite(v) ? v : null; }
      out.push(row);
    }
    return out;
  };

  // ---- vertical slices ----
  function sliceColumns(f, t, pts) {
    // For each point {e, n} (meters): the ground and the stored levels' values, bilinear.
    return pts.map((p) => {
      const a = locate(N, p.n), b = locate(E, p.e);
      if (!a || !b) return null;
      const g = bilinear((i, j) => G(f, i, j), a, b);
      const vl = HAGL.map((_, k) => bilinear((i, j) => P(f, t, k, i, j), a, b));
      return { g, vl };
    });
  }

  function verticalSlice(pts) {
    const fs = filesNeeded(), ts = tagsNeeded();
    const grounds = fs.map((f) => sliceColumns(f, 0, pts).map((c) => (c ? c.g : NaN)));
    const allG = grounds.flat().filter(Number.isFinite);
    if (!allG.length) return null;
    const nz = 120, z0 = Math.min(...allG) + HAGL[0], z1 = Math.max(...allG) + HAGL[nH - 1];
    const zs = Array.from({ length: nz }, (_, i) => z0 + (z1 - z0) * i / (nz - 1));
    const per = fs.map((f) => ts.map((t) => {
      const cols = sliceColumns(f, t, pts);
      const out = new Float64Array(nz * pts.length);
      const zl = new Float64Array(nH);
      cols.forEach((c, p) => {
        if (!c) { for (let k = 0; k < nz; k++) out[k * pts.length + p] = NaN; return; }
        for (let k = 0; k < nH; k++) zl[k] = c.g + HAGL[k];
        for (let k = 0; k < nz; k++) out[k * pts.length + p] = columnInterp(zl, c.vl, zs[k]);
      });
      return out;
    }));
    return { zs, vals: combine(per), grounds };
  }

  function sliceShownHeight(groundAlong) {
    // The overhead map's height, drawn on a vertical slice.
    if (S.ref === "agl") return groundAlong.map((g) => (Number.isFinite(g) ? g + HAGL[S.hIdx] : null));
    const z = targetAmsl();
    return groundAlong.map(() => z);
  }

  function drawSlice(div, dist, pts, xTitle, title, tagsOnSlice) {
    const s = verticalSlice(pts);
    if (!s) { Plotly.react(div, [], { title: { text: title + ": outside the volume" } }, PLOT_CONFIG); return; }
    const [lo, hi] = zr();
    const traces = [{
      type: "heatmap", x: dist, y: s.zs, z: to2d(s.vals, s.zs.length, dist.length),
      colorscale: scale(), zmin: lo, zmax: hi, zsmooth: false,
      colorbar: { title: { text: unitShort(), side: "top" }, thickness: 10, len: 0.9 },
      hovertemplate: `%{x:.0f} m, %{y:.0f} m above sea level<br>%{z:.1f} ${unitShort()}<extra></extra>`,
    }];
    if (S.thrOn && !isDiff()) {
      traces.push({ type: "contour", x: dist, y: s.zs, z: to2d(s.vals, s.zs.length, dist.length), showscale: false,
        contours: { coloring: "none", start: S.thr, end: S.thr, size: 1 }, line: { color: HEARD_COLOR, width: 3 },
        hoverinfo: "skip", name: "heard edge" });
    }
    const g0 = s.grounds[0];
    traces.push({ type: "scatter", x: dist, y: g0.map((g) => (Number.isFinite(g) ? g : null)), mode: "lines",
      fill: "tozeroy", fillcolor: GROUND_COLOR, line: { color: "#3b2a14", width: 1 }, name: "ground",
      hovertemplate: "ground %{y:.1f} m<extra></extra>" });
    if (s.grounds.length > 1) traces.push({ type: "scatter", x: dist, y: s.grounds[1], mode: "lines",
      line: { color: "#000", width: 1, dash: "dot" }, name: "ground, second file", hoverinfo: "skip" });
    traces.push({ type: "scatter", x: dist, y: sliceShownHeight(g0), mode: "lines",
      line: { color: "#fff", width: 1.5, dash: "dash" }, name: "map height", hoverinfo: "skip" });
    if (tagsOnSlice.length) traces.push({ type: "scatter", mode: "markers+text", x: tagsOnSlice.map((t) => t.d),
      y: tagsOnSlice.map((t) => t.z), text: tagsOnSlice.map((t) => t.id), textposition: "top center",
      marker: { symbol: "star", size: 13, color: "#fff", line: { color: "#000", width: 1.5 } }, name: "tag", hoverinfo: "text" });
    const allG = g0.filter(Number.isFinite);
    const ymin = Math.min(...allG) - 0.08 * (s.zs[s.zs.length - 1] - Math.min(...allG));
    Plotly.react(div, traces, {
      title: { text: title, font: { size: 13 }, x: 0.08, y: 0.99, yanchor: "top" }, margin: { l: 60, r: 10, t: 30, b: 42 }, showlegend: false,
      xaxis: { title: { text: xTitle }, range: [dist[0], dist[dist.length - 1]], zeroline: false },
      yaxis: { title: { text: AX_Z }, range: [ymin, s.zs[s.zs.length - 1]] }, uirevision: title,
    }, PLOT_CONFIG);
  }

  function tagsNear(distOf) {
    // Tags within half a grid spacing of a slice; distOf(tag) gives [along, offset] in meters.
    const out = [];
    D.tags.forEach((t, i) => {
      const [d, off] = distOf(t);
      if (d !== null && Math.abs(off) <= 0.5 * Math.max(dE, dN)) out.push({ d, z: tagAmsl(i), id: t.id });
    });
    return out;
  }

  function drawSlices() {
    const nc = S.cross.n, ec = S.cross.e;
    drawSlice($("slice-ew"), E, E.map((e) => ({ e, n: N[nc] })), AX_E,
      `East-west slice at ${N[nc].toFixed(0)} m north`, tagsNear((t) => [t.east_m, t.north_m - N[nc]]));
    drawSlice($("slice-ns"), N, N.map((n) => ({ e: E[ec], n })), AX_N,
      `North-south slice at ${E[ec].toFixed(0)} m east`, tagsNear((t) => [t.north_m, t.east_m - E[ec]]));
    const div = $("slice-line");
    if (!S.line) {
      Plotly.react(div, [], { title: { text: "Slice along a drawn line: draw one on the map", font: { size: 13 }, x: 0.01 },
        margin: { l: 60, r: 10, t: 28, b: 42 }, xaxis: { visible: false }, yaxis: { visible: false } }, PLOT_CONFIG);
      return;
    }
    const { x0, y0, x1, y1 } = S.line, L = Math.hypot(x1 - x0, y1 - y0);
    const n = 160, dist = Array.from({ length: n }, (_, i) => (L * i) / (n - 1));
    const pts = dist.map((d) => ({ e: x0 + ((x1 - x0) * d) / L, n: y0 + ((y1 - y0) * d) / L }));
    const ux = (x1 - x0) / L, uy = (y1 - y0) / L;
    drawSlice(div, dist, pts, "distance along the drawn line from its first end (m)",
      `Slice along the drawn line, ${L.toFixed(0)} m`,
      tagsNear((t) => { const dx = t.east_m - x0, dy = t.north_m - y0, d = dx * ux + dy * uy;
        return d >= 0 && d <= L ? [d, -dx * uy + dy * ux] : [null, 0]; }));
  }

  // ---- overhead map ----
  function pulsesShown() {
    const p = D.pulses;
    if (!p || !S.pulsesOn) return [];
    const idx = [];
    for (let i = 0; i < p.east_m.length; i++) {
      if (S.pulseFlight !== "all" && p.flights[p.flight[i]] !== S.pulseFlight) continue;
      if (S.pulseTag !== "all" && p.tag_names[p.tag[i]] !== S.pulseTag) continue;
      if (S.pulseColor === "signal" ? !Number.isFinite(p.signal_dbm_per_hz[i]) : !Number.isFinite(p.snr_db[i])) continue;
      idx.push(i);
    }
    return idx;
  }

  function pulseValue(i) { return S.pulseColor === "signal" ? D.pulses.signal_dbm_per_hz[i] : D.pulses.snr_db[i]; }
  function pulseUnit() { return S.pulseColor === "signal" ? "measured signal density, dBm/Hz at the receiver input" : "measured SNR, dB"; }

  function pulseTraces(threeD) {
    const p = D.pulses, idx = pulsesShown();
    if (!idx.length) return [];
    const range = S.pulseColor === "signal" ? p.range_signal : p.range_snr;
    const traces = [];
    // The track: each flight's pulses in time order, drawn as a thin line.
    p.flights.forEach((fl, k) => {
      if (S.pulseFlight !== "all" && fl !== S.pulseFlight) return;
      const ii = idx.filter((i) => p.flight[i] === k);
      if (!ii.length) return;
      const tr = { x: ii.map((i) => p.east_m[i]), y: ii.map((i) => p.north_m[i]), mode: "lines", name: "track " + fl,
        line: { color: OKABE_ITO[k % OKABE_ITO.length], width: threeD ? 2 : 1 }, opacity: 0.6, hoverinfo: "skip", showlegend: false };
      if (threeD) { tr.type = "scatter3d"; tr.z = ii.map((i) => p.amsl_m[i]); } else tr.type = "scatter";
      traces.push(tr);
    });
    const tr = {
      x: idx.map((i) => p.east_m[i]), y: idx.map((i) => p.north_m[i]), mode: "markers", name: "pulses",
      text: idx.map((i) => `${p.flights[p.flight[i]]}, tag ${p.tag_names[p.tag[i]]}<br>${p.utc[i]}<br>` +
        `signal ${fmt(p.signal_dbm_per_hz[i])} dBm/Hz, SNR ${fmt(p.snr_db[i])} dB<br>drone ${fmt(p.amsl_m[i])} m above sea level`),
      hoverinfo: "text", showlegend: false,
      marker: { size: threeD ? 3 : 5, color: idx.map(pulseValue), colorscale: D.colorscales.measured, cmin: range[0], cmax: range[1],
        line: threeD ? undefined : { color: "#000", width: 0.4 },
        colorbar: threeD ? { title: { text: pulseUnit(), side: "right" }, x: 1.0, len: 0.45, y: 0.25, thickness: 12 }
          : { title: { text: pulseUnit(), side: "bottom", font: { size: 11 } }, orientation: "h", x: 0.5, xanchor: "center", y: -0.16, yanchor: "top", len: 0.7, thickness: 10 } },
    };
    if (threeD) { tr.type = "scatter3d"; tr.z = idx.map((i) => p.amsl_m[i]); } else tr.type = "scatter";
    traces.push(tr);
    return traces;
  }

  const fmt = (v) => (Number.isFinite(v) ? v.toFixed(1) : "none");

  function drawMap() {
    const vals = overhead();
    const z = to2d(vals, nN, nE);
    const [lo, hi] = zr();
    const rmin = Math.min(...relief.filter(Number.isFinite)), rmax = Math.max(...relief.filter(Number.isFinite));
    const traces = [
      { type: "heatmap", x: E, y: N, z: to2d(relief, nN, nE), colorscale: "Greys", reversescale: true,
        zmin: rmin - 0.15 * (rmax - rmin), zmax: rmax, showscale: false, hoverinfo: "skip", name: "relief" },
      { type: "contour", x: E, y: N, z: to2d(files[0].ground, nN, nE), showscale: false, hoverinfo: "skip",
        contours: { coloring: "none", showlabels: true, labelfont: { size: 9, color: "#444" } },
        line: { color: "rgba(60,40,20,0.45)", width: 0.8 }, ncontours: 12, name: "ground contours" },
    ];
    const hover = `east %{x:.0f} m, north %{y:.0f} m<br>%{customdata:.1f} ${unitShort()}<extra></extra>`;
    if (S.thrOn && !isDiff()) {
      const heard = to2d(Array.from(vals, (v) => (v >= S.thr ? 1 : NaN)), nN, nE);
      traces.push({ type: "heatmap", x: E, y: N, z: heard, customdata: z, colorscale: [[0, HEARD_COLOR], [1, HEARD_COLOR]],
        zmin: 0, zmax: 1, opacity: 0.55, showscale: false, hovertemplate: hover, name: "heard" });
      traces.push({ type: "contour", x: E, y: N, z, showscale: false, hoverinfo: "skip",
        contours: { coloring: "none", start: S.thr, end: S.thr, size: 1 }, line: { color: "#000", width: 2 }, name: "heard edge" });
    } else {
      traces.push({ type: "heatmap", x: E, y: N, z, customdata: z, colorscale: scale(), zmin: lo, zmax: hi, opacity: 0.78,
        hovertemplate: hover, name: "power",
        colorbar: { title: { text: unit(), side: "right" }, thickness: 14, len: 0.9 } });
    }
    // Slice positions.
    traces.push({ type: "scatter", x: [E[0], E[nE - 1], null, E[S.cross.e], E[S.cross.e]],
      y: [N[S.cross.n], N[S.cross.n], null, N[0], N[nN - 1]], mode: "lines",
      line: { color: "#fff", width: 1.5, dash: "dash" }, hoverinfo: "skip", showlegend: false });
    traces.push(...pulseTraces(false));
    traces.push({ type: "scatter", mode: "markers+text", x: D.tags.map((t) => t.east_m), y: D.tags.map((t) => t.north_m),
      text: D.tags.map((t) => t.id), textposition: "top right", textfont: { color: "#000", size: 13 },
      marker: { symbol: "star", size: 16, color: "#fff", line: { color: "#000", width: 1.5 } },
      hovertext: D.tags.map((t) => `tag ${t.id}: ${t.east_m.toFixed(0)} m east, ${t.north_m.toFixed(0)} m north, ${t.amsl_m.toFixed(1)} m above sea level`),
      hoverinfo: "text", showlegend: false });
    const shapes = S.line ? [{ type: "line", x0: S.line.x0, y0: S.line.y0, x1: S.line.x1, y1: S.line.y1,
      line: { color: "#d00", width: 3 }, editable: true }] : [];
    Plotly.react($("map"), traces, {
      title: { text: mapTitle(), font: { size: 13 }, x: 0.01, y: 0.98, yanchor: "top" },
      margin: { l: 70, r: 10, t: 52, b: pulsesShown().length ? 120 : 50 },
      xaxis: { title: { text: AX_E }, range: [E[0] - dE / 2, E[nE - 1] + dE / 2], constrain: "domain" },
      yaxis: { title: { text: AX_N }, range: [N[0] - dN / 2, N[nN - 1] + dN / 2], scaleanchor: "x", scaleratio: 1, constrain: "domain" },
      shapes, newshape: { line: { color: "#d00", width: 3 } }, dragmode: S.dragmode || "zoom", uirevision: "map", showlegend: false,
    }, { ...PLOT_CONFIG, modeBarButtonsToAdd: ["drawline", "eraseshape"] });
    $("cross-out").textContent = `Slices through ${E[S.cross.e].toFixed(0)} m east, ${N[S.cross.n].toFixed(0)} m north.`;
  }

  function heightText() {
    if (S.ref === "agl") return `${HAGL[S.hIdx]} m above the ground below the drone`;
    if (S.ref === "amsl") return `${S.hVal.amsl} m above sea level`;
    return `${S.hVal.tag} m above tag ${D.tags[S.refTag].id} (${(tagAmsl(S.refTag) + S.hVal.tag).toFixed(0)} m above sea level)`;
  }

  function fieldText() {
    const tag = S.tag === "max" ? "strongest of all tags" : `tag ${D.tags[S.tag].id}`;
    if (isDiff()) return `Difference, ${files[1].label} minus ${files[0].label}, ${tag}`;
    return `Received power, ${tag}` + (files.length > 1 ? `, ${files[S.field === "f1" ? 1 : 0].label}` : "");
  }

  function mapTitle() { return `${fieldText()}<br>${heightText()}`; }

  // ---- 3D ----
  let threeKey = null;
  function draw3d() {
    const key = JSON.stringify([S.field, S.tag, S.iso, S.exag, S.thrOn, S.thr, S.prange, S.dmax, S.pulsesOn, S.pulseFlight, S.pulseTag, S.pulseColor]);
    if (key === threeKey) return;
    threeKey = key;
    $("three-status").textContent = "computing...";
    setTimeout(() => {
      const t0 = performance.now();
      const stride = Math.max(1, Math.ceil(Math.max(nN, nE) / 90));
      const ii = [], jj = [];
      for (let n = 0; n < nN; n += stride) ii.push(n);
      for (let e = 0; e < nE; e += stride) jj.push(e);
      const fs = filesNeeded(), ts = tagsNeeded();
      const allG = files[0].ground.filter(Number.isFinite);
      const z0 = Math.min(...allG) + HAGL[0], z1 = Math.max(...allG) + HAGL[nH - 1];
      const nz = 48, zs = Array.from({ length: nz }, (_, k) => z0 + (z1 - z0) * k / (nz - 1));
      const npts = ii.length * jj.length * nz;
      const per = fs.map((f) => ts.map((t) => {
        const out = new Float64Array(npts), zl = new Float64Array(nH), vl = new Float64Array(nH);
        let q = 0;
        for (const e of jj) for (const n of ii) {
          const g = G(f, n, e);
          for (let k = 0; k < nH; k++) { zl[k] = g + HAGL[k]; vl[k] = P(f, t, k, n, e); }
          for (let k = 0; k < nz; k++) out[q++] = columnInterp(zl, vl, zs[k]);
        }
        return out;
      }));
      const vals = combine(per);
      // Outside the computed band (and below ground) there is no value. For power it is filled with
      // one far below every level, so a region of strong signal that reaches the band's edge is
      // closed off there instead of left open. For a difference it is filled with 0 dB (no
      // difference), so only regions that really differ are closed off at the edge.
      const FILL = isDiff() ? 0 : -999;
      const x = new Float32Array(npts), y = new Float32Array(npts), z = new Float32Array(npts), v = new Float32Array(npts);
      let q = 0;
      for (const e of jj) for (const n of ii) for (let k = 0; k < nz; k++) {
        x[q] = E[e]; y[q] = N[n]; z[q] = zs[k]; v[q] = Number.isFinite(vals[q]) ? vals[q] : FILL; q++;
      }
      const [lo, hi] = zr();
      const colorAt = (level) => {
        const sc = scale(), u = Math.min(1, Math.max(0, (level - lo) / (hi - lo)));
        for (let k = 1; k < sc.length; k++) if (u <= sc[k][0]) return sc[k][1];
        return sc[sc.length - 1][1];
      };
      const traces = [{
        type: "surface", x: jj.map((e) => E[e]), y: ii.map((n) => N[n]),
        z: ii.map((n) => jj.map((e) => { const g = G(0, n, e); return Number.isFinite(g) ? g : null; })),
        surfacecolor: ii.map((n) => jj.map((e) => relief[n * nE + e])), colorscale: "Greys", reversescale: true,
        showscale: false, name: "ground", hovertemplate: "ground %{z:.1f} m above sea level<extra></extra>",
        lighting: { ambient: 0.8, diffuse: 0.4 },
      }];
      S.iso.forEach((s, k) => {
        if (!s.on || !Number.isFinite(s.level)) return;
        const c = colorAt(s.level);
        traces.push({ type: "isosurface", x, y, z, value: v, isomin: s.level, isomax: s.level, surface: { count: 1 },
          caps: { x: { show: false }, y: { show: false }, z: { show: false } }, colorscale: [[0, c], [1, c]], showscale: false,
          opacity: 0.5, name: `${s.level} ${unitShort()}`, showlegend: true, hovertemplate: `${s.level} ${unitShort()}<extra></extra>` });
      });
      if (S.thrOn && !isDiff()) traces.push({ type: "isosurface", x, y, z, value: v, isomin: S.thr, isomax: 1000,
        surface: { count: 1 }, caps: { x: { show: true }, y: { show: true }, z: { show: true } },
        colorscale: [[0, HEARD_COLOR], [1, HEARD_COLOR]], showscale: false, opacity: 0.3,
        name: `heard (at least ${S.thr} dBm)`, showlegend: true, hoverinfo: "skip" });
      traces.push({ type: "scatter3d", mode: "markers+text", x: D.tags.map((t) => t.east_m), y: D.tags.map((t) => t.north_m),
        z: D.tags.map((_, i) => tagAmsl(i)), text: D.tags.map((t) => t.id), name: "tags",
        marker: { symbol: "diamond", size: 6, color: "#fff", line: { color: "#000", width: 2 } }, showlegend: false });
      traces.push(...pulseTraces(true));
      const xr = E[nE - 1] - E[0] || 1, yr = N[nN - 1] - N[0] || 1, zrng = z1 - Math.min(...allG);
      Plotly.react($("three"), traces, {
        title: { text: `${fieldText()}: surfaces of equal ${isDiff() ? "difference" : "power"}`, font: { size: 14 }, x: 0.01 },
        margin: { l: 0, r: 0, t: 34, b: 0 }, legend: { x: 0.01, y: 0.95 }, uirevision: "three",
        scene: {
          xaxis: { title: { text: "east (m)" } }, yaxis: { title: { text: "north (m)" } }, zaxis: { title: { text: AX_Z } },
          camera: { eye: { x: -1.0, y: -1.25, z: 0.8 } },
          aspectmode: "manual", aspectratio: { x: 1, y: yr / xr, z: Math.max(0.05, (zrng * S.exag) / xr) },
        },
      }, PLOT_CONFIG);
      $("three-status").textContent = `${npts.toLocaleString()} points, ${((performance.now() - t0) / 1000).toFixed(1)} s`;
    }, 20);
    $("three-note").textContent = `Heights above sea level, vertical scale exaggerated ${S.exag} times. ` +
      `Surfaces are computed on a regular grid of heights above sea level, interpolated within each column's computed band ` +
      `(${HAGL[0]} to ${HAGL[nH - 1]} m above the ground), and closed off where they reach its edges: nothing is extrapolated.`;
  }

  // ---- cross-sections ----
  function drawSection() {
    const sec = D.sections[S.section];
    if (!sec) return;
    if (!sec._power) {
      sec._power = decodeF32(sec.power);
      sec._comps = {};
      for (const [k, b] of Object.entries(sec.components)) sec._comps[k] = decodeF32(b);
    }
    const A = sec.along_m, nA = A.length, Hs = sec.height_agl_m;
    const row = (arr, k) => Array.from(arr.subarray(k * nA, (k + 1) * nA), (v) => (Number.isFinite(v) ? v : null));
    const panels = [{ key: "power", title: "received power at the receiver input", axis_title: "dBm", w: 3 }];
    const compInfo = {
      near_loss_db: ["loss", "near model loss", "solid"], far_loss_db: ["loss", "far model loss", "dash"],
      blend_weight: ["weight", "weight on the far model", "solid"], rx_gain_direct_dbi: ["gain", "gain toward the tag", "solid"],
    };
    const panelInfo = {
      loss: ["path loss: near model solid, far model dashed", "dB"], weight: ["weight on the far model in the blend, 0 to 1", "weight"],
      gain: ["receiving antenna gain toward the tag", "dBi"],
    };
    const wanted = Object.keys(compInfo).filter((k) => sec._comps[k] && S.comps[k]);
    const groups = [...new Set(wanted.map((k) => compInfo[k][0]))];
    groups.forEach((g) => panels.push({ key: g, title: panelInfo[g][0], axis_title: panelInfo[g][1], w: 1.6 }));
    panels.push({ key: "terrain", title: "terrain, clutter and the straight line from the tag to the drone", axis_title: "m above sea level", w: 2.6 });
    const totalW = panels.reduce((s, p) => s + p.w, 0), gap = 0.06;
    let top = 1;
    const layout = { margin: { l: 70, r: 30, t: 40, b: 150 }, showlegend: true,
      legend: { orientation: "h", x: 0, y: -0.2, yanchor: "top" },
      title: { text: `Cross-section ${sec.label}: tag ${sec.tag_id}`, font: { size: 14 }, x: 0.01 }, uirevision: sec.label, annotations: [] };
    panels.forEach((p, i) => {
      const h = (p.w / totalW) * (1 - gap * (panels.length - 1));
      const ax = i === 0 ? "" : String(i + 1);
      layout["yaxis" + ax] = { domain: [top - h, top], title: { text: p.axis_title, font: { size: 11 } }, anchor: "x" };
      layout.annotations.push({ xref: "paper", yref: "paper", x: 0, y: top, yanchor: "bottom", xanchor: "left", showarrow: false,
        text: p.title, font: { size: 12, color: "#333" } });
      p.axis = "y" + ax;
      top -= h + gap;
    });
    layout.xaxis = { title: { text: "distance along the section from its start (m)" }, anchor: panels[panels.length - 1].axis, range: [A[0], A[nA - 1]] };
    const traces = [];
    const color = (k) => OKABE_ITO[k % OKABE_ITO.length];
    Hs.forEach((h, k) => {
      traces.push({ type: "scatter", mode: "lines", x: A, y: row(sec._power, k), yaxis: panels[0].axis, name: `${h} m above ground`,
        legendgroup: "h" + k, line: { color: color(k), width: 2, dash: k >= 8 ? "dot" : "solid" },
        hovertemplate: `${h} m above ground, %{x:.0f} m: %{y:.1f} dBm<extra></extra>` });
      for (const c of wanted) {
        const p = panels.find((pp) => pp.key === compInfo[c][0]);
        traces.push({ type: "scatter", mode: "lines", x: A, y: row(sec._comps[c], k), yaxis: p.axis, legendgroup: "h" + k,
          showlegend: false, line: { color: color(k), width: 1.5, dash: compInfo[c][2] },
          hovertemplate: `${compInfo[c][1]}, ${h} m above ground, %{x:.0f} m: %{y:.2f}<extra></extra>` });
      }
    });
    const tp = panels[panels.length - 1].axis;
    const gnd = sec.ground_amsl_m, top_ = gnd.map((g, i) => g + sec.clutter_height_m[i]);
    traces.push({ type: "scatter", mode: "lines", x: A, y: gnd, yaxis: tp, fill: "tozeroy", fillcolor: GROUND_COLOR,
      line: { color: "#3b2a14", width: 1 }, name: "ground", hovertemplate: "ground %{y:.1f} m<extra></extra>" });
    traces.push({ type: "scatter", mode: "lines", x: A, y: top_, yaxis: tp, fill: "tonexty", fillcolor: CLUTTER_COLOR,
      line: { color: "rgba(27,120,55,0.9)", width: 1 }, name: "clutter (trees, buildings)", hovertemplate: "ground plus clutter %{y:.1f} m<extra></extra>" });
    const hk = Math.max(0, Hs.indexOf(S.los.h));
    traces.push({ type: "scatter", mode: "lines", x: A, y: gnd.map((g) => g + Hs[hk]), yaxis: tp,
      line: { color: color(hk), width: 1.5, dash: "dot" }, name: `drone path at ${Hs[hk]} m above ground`, hoverinfo: "skip" });
    // Straight line from the tag to the drone at the chosen point.
    const d = Math.min(A[nA - 1], Math.max(A[0], S.los.d));
    const gAt = (x) => { const l = locate(A, x); return l ? gnd[l[0]] + l[1] * ((gnd[l[0] + 1] ?? gnd[l[0]]) - gnd[l[0]]) : NaN; };
    const ta = sec.tag_along_m, tz = gAt(ta) + sec.tag_height_agl_m, dz = gAt(d) + Hs[hk];
    let blocked = null;
    for (let i = 0; i < nA; i++) {
      const lo = Math.min(ta, d), hi = Math.max(ta, d);
      if (A[i] <= lo || A[i] >= hi) continue;
      const zl = tz + ((dz - tz) * (A[i] - ta)) / (d - ta);
      if (top_[i] > zl) { blocked = { x: A[i], what: gnd[i] > zl ? "terrain" : "clutter" }; break; }
    }
    traces.push({ type: "scatter", mode: "lines+markers", x: [ta, d], y: [tz, dz], yaxis: tp, name: "straight line, tag to drone",
      line: { color: "#d00", width: 2 }, marker: { size: [9, 7], symbol: ["star", "circle"], color: "#d00" }, hoverinfo: "skip" });
    layout.annotations.push({ xref: "x", yref: tp, x: d, y: dz, xanchor: d > (A[0] + A[nA - 1]) / 2 ? "right" : "left", text: blocked ? `blocked by ${blocked.what} at ${blocked.x.toFixed(0)} m` : "clear line of sight",
      showarrow: true, arrowhead: 0, ax: 0, ay: -26, font: { size: 11, color: "#d00" }, bgcolor: "rgba(255,255,255,0.8)" });
    const gmn = Math.min(...gnd), gmx = Math.max(...top_, ...gnd.map((g) => g + Hs[Hs.length - 1]));
    layout["yaxis" + tp.slice(1)].range = [gmn - 0.1 * (gmx - gmn), gmx + 0.05 * (gmx - gmn)];
    const gd = $("section-plot");
    Plotly.react(gd, traces, layout, PLOT_CONFIG);
    $("section-note").textContent = sec.notes.join(" ");
    if (!gd._uavrtHooked) {
      // Clicking a curve picks the drone's position for the line of sight.
      gd._uavrtHooked = true;
      gd.on("plotly_click", (ev) => {
        const p = ev.points && ev.points[0];
        if (!p) return;
        const cur = D.sections[S.section];
        const k = p.data.legendgroup ? +p.data.legendgroup.slice(1) : -1;
        S.los.d = p.x;
        if (k >= 0) { S.los.h = cur.height_agl_m[k]; $("los-h").value = String(S.los.h); }
        $("los-d").value = Math.round(p.x);
        drawSection();
      });
    }
  }

  // ---- about ----
  function drawAbout() {
    const box = $("about");
    box.textContent = "";
    const add = (tag, text, cls) => { const el = document.createElement(tag); if (text !== undefined) el.textContent = text; if (cls) el.className = cls; box.appendChild(el); return el; };
    const entries = [...files.map((f, i) => ({ head: (files.length > 1 ? (i ? "Second volume: " : "First volume: ") : "Volume: ") + f.label, f })),
      ...D.sections.map((s) => ({ head: "Section: " + s.label, f: s }))];
    for (const { head, f } of entries) {
      add("h2", head);
      if (f.synthetic) add("p", "SYNTHETIC: made-up values for testing the viewer, not a simulation.", "synthetic");
      const tb = add("table");
      for (const [k, v] of Object.entries(f.attrs)) {
        if (k === "scenario_yaml" || k === "site_yaml") continue;
        const tr = document.createElement("tr");
        const a = document.createElement("td"); a.textContent = k;
        const b = document.createElement("td"); b.textContent = v;
        tr.append(a, b); tb.appendChild(tr);
      }
      add("h2", "Scenario file text");
      add("pre", f.attrs.scenario_yaml || "(none)");
      add("h2", "Site file text");
      add("pre", f.attrs.site_yaml || "(none)");
    }
    if (D.pulses) { add("h2", "Measured pulses"); add("p", D.pulses.summary); }
    add("h2", "How this page was made");
    add("p", D.page_notes);
  }

  // ---- controls ----
  function setupControls() {
    $("title").textContent = D.title;
    if (files.some((f) => f.synthetic) || D.sections.some((s) => s.synthetic)) $("synthetic-banner").hidden = false;
    const fsel = $("field");
    if (files.length > 1) {
      fsel.add(new Option(`Power, first file (${files[0].label})`, "f0"));
      fsel.add(new Option(`Power, second file (${files[1].label})`, "f1"));
      fsel.add(new Option("Difference, second minus first", "diff"));
      S.field = "diff"; fsel.value = "diff";
      S.iso.forEach((s, k) => { s.level = [-3, 3, 0][k]; });
      S.iso[1].on = true;
    } else $("field-row").hidden = true;
    const tsel = $("tag");
    if (nT > 1) tsel.add(new Option("strongest of all tags", "max"));
    D.tags.forEach((t, i) => tsel.add(new Option(t.id, String(i))));
    tsel.value = String(S.tag);
    const rsel = $("reftag");
    D.tags.forEach((t, i) => rsel.add(new Option(t.id, String(i))));
    const slider = $("height");
    function syncHeight() {
      if (S.ref === "agl") { slider.min = 0; slider.max = nH - 1; slider.step = 1; slider.value = S.hIdx; }
      else {
        const lo = S.ref === "amsl" ? Math.floor(gmin + HAGL[0]) : Math.floor(gmin + HAGL[0] - tagAmsl(S.refTag));
        const hi = S.ref === "amsl" ? Math.ceil(gmax + HAGL[nH - 1]) : Math.ceil(gmax + HAGL[nH - 1] - tagAmsl(S.refTag));
        slider.min = lo; slider.max = hi; slider.step = 1;
        S.hVal[S.ref] = Math.min(hi, Math.max(lo, S.hVal[S.ref])); slider.value = S.hVal[S.ref];
      }
      $("height-out").textContent = heightText();
      $("reftag-row").hidden = S.ref !== "tag";
      $("height-note").textContent = S.ref === "agl" ? "The heights the volume was computed at."
        : "Interpolated within each column's computed band; blank where the height falls outside it.";
    }
    const syncRanges = () => {
      $("range-power").hidden = isDiff(); $("range-diff").hidden = !isDiff();
      $("thr-section").style.opacity = isDiff() ? 0.45 : 1; $("thr-on").disabled = isDiff();
      $("iso-unit").textContent = unitShort();
    };
    $("cmin").value = S.prange[0]; $("cmax").value = S.prange[1]; $("dmax").value = S.dmax; $("thr").value = S.thr;
    S.iso.forEach((s, k) => { $("iso" + k).value = s.level; $(`iso${k}-on`).checked = s.on; });
    const redraw = () => { syncHeight(); syncRanges(); drawMap(); drawSlices(); if (S.tab === "three") draw3d(); };
    fsel.onchange = () => {
      S.field = fsel.value;
      if (isDiff()) S.iso.forEach((s, k) => { s.level = [-3, 3, 0][k]; $("iso" + k).value = s.level; });
      else S.iso.forEach((s, k) => { s.level = S.thr + [0, -10, 10][k]; $("iso" + k).value = s.level; });
      redraw();
    };
    tsel.onchange = () => { S.tag = tsel.value === "max" ? "max" : +tsel.value; if (S.tag !== "max") { S.refTag = S.tag; rsel.value = String(S.tag); } redraw(); };
    $("ref").onchange = () => { S.ref = $("ref").value; redraw(); };
    rsel.onchange = () => { S.refTag = +rsel.value; redraw(); };
    slider.oninput = () => { if (S.ref === "agl") S.hIdx = +slider.value; else S.hVal[S.ref] = +slider.value; redraw(); };
    const num = (id, f) => { $(id).onchange = () => { const v = parseFloat($(id).value); if (Number.isFinite(v)) { f(v); redraw(); } }; };
    num("cmin", (v) => (S.prange[0] = v)); num("cmax", (v) => (S.prange[1] = v)); num("dmax", (v) => (S.dmax = Math.abs(v) || 1));
    num("thr", (v) => (S.thr = v));
    $("thr-on").onchange = () => { S.thrOn = $("thr-on").checked; redraw(); };
    S.iso.forEach((s, k) => {
      $("iso" + k).onchange = () => { const v = parseFloat($("iso" + k).value); if (Number.isFinite(v)) { s.level = v; draw3d(); } };
      $(`iso${k}-on`).onchange = () => { s.on = $(`iso${k}-on`).checked; draw3d(); };
    });
    $("exag").onchange = () => { S.exag = +$("exag").value; draw3d(); };
    // pulses
    if (D.pulses) {
      $("pulse-section").hidden = false;
      const pf = $("pulse-flight"), pt = $("pulse-tag"), pc = $("pulse-color");
      pf.add(new Option("all flights", "all")); D.pulses.flights.forEach((f) => pf.add(new Option(f, f)));
      pt.add(new Option("all tags", "all")); D.pulses.tag_names.forEach((t) => pt.add(new Option(t, t)));
      if (D.pulses.has_signal) pc.add(new Option("signal density (dBm/Hz)", "signal"));
      pc.add(new Option("signal to noise ratio (dB)", "snr"));
      S.pulseColor = D.pulses.has_signal ? "signal" : "snr";
      pf.onchange = () => { S.pulseFlight = pf.value; redraw(); };
      pt.onchange = () => { S.pulseTag = pt.value; redraw(); };
      pc.onchange = () => { S.pulseColor = pc.value; redraw(); };
      $("pulses-on").onchange = () => { S.pulsesOn = $("pulses-on").checked; redraw(); };
      $("pulse-note").textContent = D.pulses.summary;
    }
    // sections
    const ssel = $("section");
    if (!D.sections.length) {
      $("section-toolbar").hidden = true;
      $("section-note").textContent = "No section files were given. Pass them with --section when building this page.";
    } else {
      D.sections.forEach((s, i) => ssel.add(new Option(s.label, String(i))));
      const setupSection = () => {
        const sec = D.sections[S.section];
        const box = $("component-boxes"); box.textContent = "";
        const names = { near_loss_db: "near model loss", far_loss_db: "far model loss", blend_weight: "blend weight", rx_gain_direct_dbi: "antenna gain" };
        for (const [k, name] of Object.entries(names)) {
          const lab = document.createElement("label"); lab.className = "check";
          const cb = document.createElement("input"); cb.type = "checkbox";
          cb.disabled = !(k in sec.components); cb.checked = !!S.comps[k] && !cb.disabled;
          cb.onchange = () => { S.comps[k] = cb.checked; drawSection(); };
          lab.append(cb, document.createTextNode(" " + name + (cb.disabled ? " (not in file)" : "")));
          box.appendChild(lab);
        }
        const hs = $("los-h"); hs.textContent = "";
        sec.height_agl_m.forEach((h) => hs.add(new Option(`${h} m above ground`, String(h))));
        S.los = { d: sec.along_m[sec.along_m.length - 1], h: sec.height_agl_m[0] };
        hs.value = String(S.los.h); $("los-d").value = Math.round(S.los.d);
      };
      setupSection();
      ssel.onchange = () => { S.section = +ssel.value; setupSection(); drawSection(); };
      $("los-h").onchange = () => { S.los.h = +$("los-h").value; drawSection(); };
      $("los-d").onchange = () => { const v = parseFloat($("los-d").value); if (Number.isFinite(v)) { S.los.d = v; drawSection(); } };
    }
    // tabs
    document.querySelectorAll("#tabs button").forEach((b) => {
      b.onclick = () => {
        document.querySelectorAll("#tabs button").forEach((x) => x.classList.toggle("active", x === b));
        S.tab = b.dataset.tab;
        for (const t of ["maps", "three", "sections", "about"]) $("tab-" + t).hidden = t !== S.tab;
        if (S.tab === "maps") { Plotly.Plots.resize($("map")); for (const id of ["slice-ew", "slice-ns", "slice-line"]) Plotly.Plots.resize($(id)); }
        if (S.tab === "three") { draw3d(); Plotly.Plots.resize($("three")); }
        if (S.tab === "sections") { drawSection(); Plotly.Plots.resize($("section-plot")); }
      };
    });
    $("draw-line").onclick = () => { S.dragmode = "drawline"; Plotly.relayout($("map"), { dragmode: "drawline" }); };
    $("clear-line").onclick = () => { S.line = null; S.dragmode = "zoom"; drawMap(); drawSlices(); };
    syncHeight(); syncRanges();
  }

  function hookMap() {
    const gd = $("map");
    gd.on("plotly_click", (ev) => {
      if (!ev.points || !ev.points.length || S.dragmode === "drawline") return;
      const p = ev.points[0];
      const a = locate(N, p.y), b = locate(E, p.x);
      if (!a || !b) return;
      S.cross = { n: a[0] + Math.round(a[1]), e: b[0] + Math.round(b[1]) };
      drawMap(); drawSlices();
    });
    gd.on("plotly_relayout", (ev) => {
      if (ev && "dragmode" in ev) S.dragmode = ev.dragmode;
      const shapes = (gd.layout.shapes || []).filter((s) => s.type === "line");
      const before = JSON.stringify(S.line);
      if (!shapes.length) S.line = null;
      else { const s = shapes[shapes.length - 1]; S.line = { x0: +s.x0, y0: +s.y0, x1: +s.x1, y1: +s.y1 }; }
      if (JSON.stringify(S.line) === before && shapes.length <= 1) return;
      if (S.line && Math.hypot(S.line.x1 - S.line.x0, S.line.y1 - S.line.y0) < 1) S.line = null;
      S.dragmode = "zoom";
      drawMap(); drawSlices();
    });
  }

  setupControls();
  drawMap();
  drawSlices();
  hookMap();
  drawAbout();
  window.uavrtViewer = { S, overhead, verticalSlice, columnInterp, redraw: () => { drawMap(); drawSlices(); } };
})();
