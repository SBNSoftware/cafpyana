#!/usr/bin/env python3
"""Interactive data / MC chi2 explorer: one self-contained HTML page (no
network) from the per-bin numbers plot_data_mc.py writes (chi2_bins.json).

For each stage and variable: the stacked prediction with its band and the
on-beam data; click a bin (or drag over several) to drop it from or return
it to the chi2. Panels below: data / prediction, each bin's pull and its
share of the chi2 (d_i (C^-1 d)_i, summing to the chi2; negative where a
bin's correlations pull the other way) with the chi2 change from dropping
it. The covariance terms (MC statistics, flux + xsec, detector placeholder)
can be switched off one by one, and "shape only" scales the prediction to
the data over the kept bins (the covariance propagated through the
scaling, one degree of freedom fewer). A table ranks every plot by its
p-value with the bins kept.

usage: python chi2_explorer.py data_mc_plots/chi2_bins.json [-o chi2_explorer.html]
(plot_data_mc.py writes both files)
"""

import argparse
import json
import os

import numpy as np


def entry(name, label, stage, title, edges, data, groups, mcstat, cov_fx, cov_det, logy=False):
    """One plot's numbers. groups: [(label, colour, counts per bin)], stacked in this order (the last on top);
    mcstat: MC + off-beam statistical variance per bin; cov_fx / cov_det: flux + xsec / detector covariance;
    logy: log y axis for the distribution."""
    f = lambda a: np.round(np.asarray(a, float), 6).tolist()
    return dict(name=name, label=label, stage=stage, title=title, edges=f(edges), data=f(data),
                groups=[dict(label=l, color=c, counts=f(n)) for l, c, n in groups],
                mcstat=f(mcstat), cov_fx=f(cov_fx), cov_det=f(cov_det), logy=bool(logy))


def write_html(entries, path):
    open(path, "w").write(PAGE.replace("/*DATA*/null", json.dumps(entries)))


PAGE = r"""<!DOCTYPE html>
<html><head><meta charset="utf-8"><title>data / MC chi2 explorer</title>
<style>
body { font: 14px/1.4 system-ui, sans-serif; margin: 16px 24px; color: #1f1f1e; background: #fcfcfb; }
h1 { font-size: 18px; margin: 0 0 8px; }
.controls { display: flex; flex-wrap: wrap; gap: 14px; align-items: center; margin: 8px 0; }
select, button { font: inherit; padding: 3px 8px; }
#readout { font-size: 16px; margin: 6px 0; font-variant-numeric: tabular-nums; }
#readout b { font-size: 18px; }
.muted { color: #6b6a66; }
svg text { font: 12px system-ui, sans-serif; fill: #1f1f1e; }
table { border-collapse: collapse; margin-top: 10px; font-variant-numeric: tabular-nums; }
th, td { padding: 3px 10px; text-align: right; border-bottom: 1px solid #e4e3df; }
th:first-child, td:first-child { text-align: left; }
tr.sel { background: #e8f0fb; } tbody tr { cursor: pointer; } tbody tr:hover { background: #f1f0ec; }
.legend span { display: inline-block; margin-right: 12px; } .sw { display: inline-block; width: 11px; height: 11px; margin-right: 4px; vertical-align: -1px; }
</style></head><body>
<h1>data / MC χ² explorer</h1>
<div class="muted">Click a bin (or drag across several) to drop it from the χ²; click again to return it. Bins with no prediction are never counted.</div>
<div class="controls">
  <label>plot <select id="sel"></select></label>
  <label><input type="checkbox" id="c_mcstat" checked> MC stat.</label>
  <label><input type="checkbox" id="c_fx" checked> flux + xsec</label>
  <label><input type="checkbox" id="c_det" checked> detector (3%)</label>
  <label><input type="checkbox" id="c_shape"> shape only</label>
  <button id="b_worst">drop the bin with the largest χ² drop</button>
  <button id="b_reset">keep all bins</button>
</div>
<div id="readout"></div>
<svg id="fig" width="1100" height="640"></svg>
<div class="legend" id="legend"></div>
<div class="muted">Bottom panel: bars, each bin's share of the χ² (d<sub>i</sub>·(C⁻¹d)<sub>i</sub>, summing to the χ²; blue where negative); dashes, the χ² drop from dropping the bin;
numbers above, the bin's pull (d<sub>i</sub> / √C<sub>ii</sub>). Hover a bin for its numbers.</div>
<h1 style="margin-top:14px">all plots (bins kept as set above, other plots: all bins)</h1>
<table id="tab"><thead><tr><th>plot</th><th>χ²</th><th>ndf</th><th>χ²/ndf</th><th>p</th><th>data / pred.</th><th>largest share (bin)</th></tr></thead><tbody></tbody></table>
<script>
const E = /*DATA*/null;
const drop = E.map(() => new Set());
let cur = 0;
const $ = id => document.getElementById(id);
const opt = () => ({ mcstat: $("c_mcstat").checked, fx: $("c_fx").checked, det: $("c_det").checked, shape: $("c_shape").checked });

// ---- numerics
function cholSolve(A, b) {   // A symmetric positive definite (n x n arrays); null if not
  const n = b.length, L = A.map(r => r.slice());
  for (let j = 0; j < n; j++) {
    let s = L[j][j]; for (let k = 0; k < j; k++) s -= L[j][k] * L[j][k];
    if (!(s > 0)) return null; L[j][j] = Math.sqrt(s);
    for (let i = j + 1; i < n; i++) { let t = L[i][j]; for (let k = 0; k < j; k++) t -= L[i][k] * L[j][k]; L[i][j] = t / L[j][j]; }
  }
  const y = b.slice();
  for (let i = 0; i < n; i++) { for (let k = 0; k < i; k++) y[i] -= L[i][k] * y[k]; y[i] /= L[i][i]; }
  for (let i = n - 1; i >= 0; i--) { for (let k = i + 1; k < n; k++) y[i] -= L[k][i] * y[k]; y[i] /= L[i][i]; }
  return y;
}
function lnGamma(z) { const g = [76.18009172947146, -86.50532032941677, 24.01409824083091, -1.231739572450155, 0.1208650973866179e-2, -0.5395239384953e-5];
  let x = z, y = z, t = x + 5.5; t -= (x + 0.5) * Math.log(t); let s = 1.000000000190015; for (const c of g) s += c / ++y; return -t + Math.log(2.5066282746310005 * s / x); }
function gammq(a, x) {   // upper regularised incomplete gamma Q(a, x)
  if (x <= 0) return 1;
  if (x < a + 1) { let ap = a, sum = 1 / a, del = sum; for (let n = 0; n < 500; n++) { ap++; del *= x / ap; sum += del; if (Math.abs(del) < Math.abs(sum) * 1e-14) break; }
    return 1 - sum * Math.exp(-x + a * Math.log(x) - lnGamma(a)); }
  let b = x + 1 - a, c = 1e300, d = 1 / b, h = d;
  for (let i = 1; i < 500; i++) { const an = -i * (i - a); b += 2; d = an * d + b; if (Math.abs(d) < 1e-300) d = 1e-300; c = b + an / c; if (Math.abs(c) < 1e-300) c = 1e-300; d = 1 / d; const del = d * c; h *= del; if (Math.abs(del - 1) < 1e-14) break; }
  return Math.exp(-x + a * Math.log(x) - lnGamma(a)) * h;
}
const pval = (chi2, ndf) => ndf > 0 ? gammq(ndf / 2, chi2 / 2) : NaN;

// ---- chi2 of entry e over the kept bins
function pred(e) { return e.data.map((_, i) => e.groups.reduce((s, g) => s + g.counts[i], 0)); }
function chi2(e, dropped, o) {
  const p = pred(e), idx = [];
  for (let i = 0; i < p.length; i++) if (p[i] > 0 && !dropped.has(i)) idx.push(i);
  const n = idx.length; if (!n) return { chi2: 0, ndf: 0, idx, contrib: [], k: 1, p, cpred: [] };
  const P = idx.reduce((s, i) => s + p[i], 0), N = idx.reduce((s, i) => s + e.data[i], 0);
  const Cp = idx.map(i => idx.map(j => (o.mcstat && i === j ? e.mcstat[i] : 0) + (o.fx ? e.cov_fx[i][j] : 0) + (o.det ? e.cov_det[i][j] : 0)));
  let C, d, k = 1;
  if (o.shape && n > 1) {   // p' = p N / P: dp'_i/dp_j = (N / P)(delta_ij - p_i / P)
    k = N / P;
    const A = idx.map((i, a) => idx.map((j, b) => k * ((a === b ? 1 : 0) - p[i] / P)));
    const AC = A.map(r => idx.map((_, b) => r.reduce((s, v, c) => s + v * Cp[c][b], 0)));
    C = AC.map(r => idx.map((_, b) => r.reduce((s, v, c) => s + v * A[b][c], 0)));
  } else C = Cp.map(r => r.slice());
  for (let a = 0; a < n; a++) C[a][a] += Math.max(e.data[idx[a]], 0) + 1e-9;   // data statistics
  d = idx.map(i => e.data[i] - k * p[i]);
  const y = cholSolve(C, d); if (!y) return { chi2: NaN, ndf: n, idx, contrib: [], k, p, cpred: Cp };
  const contrib = d.map((v, a) => v * y[a]);
  return { chi2: contrib.reduce((s, v) => s + v, 0), ndf: o.shape && n > 1 ? n - 1 : n, idx, contrib, k, p, cpred: Cp, C, d };
}
function removalGain(e, o) {   // chi2 drop from dropping each kept bin
  const base = chi2(e, drop[E.indexOf(e)], o), g = {};
  for (const i of base.idx) { const s = new Set(drop[E.indexOf(e)]); s.add(i); g[i] = base.chi2 - chi2(e, s, o).chi2; }
  return g;
}
const fmt = (v, n = 1) => !isFinite(v) ? "–" : Math.abs(v) >= 1e4 ? v.toExponential(2) : v.toFixed(n);
const fmtp = p => !isFinite(p) ? "–" : p < 1e-4 ? p.toExponential(1) : p.toPrecision(2);

// ---- drawing
const NS = "http://www.w3.org/2000/svg";
function el(tag, attrs, parent, text) { const x = document.createElementNS(NS, tag); for (const k in attrs) x.setAttribute(k, attrs[k]); if (text !== undefined) x.textContent = text; parent.appendChild(x); return x; }
function niceTicks(lo, hi, n = 6) { const span = hi - lo || 1, step0 = span / n, mag = Math.pow(10, Math.floor(Math.log10(step0)));
  const step = [1, 2, 5, 10].map(m => m * mag).find(s => s >= step0); const t = []; for (let v = Math.ceil(lo / step) * step; v <= hi + 1e-9 * span; v += step) t.push(+v.toPrecision(10)); return t; }
let dragFrom = null;
function draw() {
  const e = E[cur], o = opt(), r = chi2(e, drop[cur], o), gain = removalGain(e, o);
  const svg = $("fig"); svg.innerHTML = "";
  const L = 80, R = 1080, X = v => L + (v - e.edges[0]) / (e.edges[e.edges.length - 1] - e.edges[0]) * (R - L);
  const nb = e.data.length, k = r.k, p = r.p;
  const band = p.map((_, i) => Math.sqrt((o.mcstat ? e.mcstat[i] : 0) + (o.fx ? e.cov_fx[i][i] : 0) + (o.det ? e.cov_det[i][i] : 0)) * k);
  const panels = [{ y0: 20, y1: 330 }, { y0: 350, y1: 440 }, { y0: 460, y1: 590 }];
  // main panel
  const top = Math.max(...p.map((v, i) => v * k + band[i]), ...e.data.map(v => v + Math.sqrt(v)), 1e-9);
  const pos = [...p.map(v => v * k), ...e.data].filter(v => v > 0);
  const ymin = e.logy ? Math.pow(10, Math.floor(Math.log10((pos.length ? Math.min(...pos) : 1) / 2))) : 0, ymax = e.logy ? 3 * top : 1.15 * top;
  const Y = e.logy ? v => panels[0].y1 - (Math.log10(Math.max(v, ymin)) - Math.log10(ymin)) / (Math.log10(ymax) - Math.log10(ymin)) * (panels[0].y1 - panels[0].y0)
                   : v => panels[0].y1 - v / ymax * (panels[0].y1 - panels[0].y0);
  for (let i = 0; i < nb; i++) {
    let base = 0;
    for (const g of e.groups) { const v = g.counts[i] * k; if (v > 0) el("rect", { x: X(e.edges[i]), y: Y(base + v), width: X(e.edges[i + 1]) - X(e.edges[i]), height: Y(base) - Y(base + v), fill: g.color, stroke: "#fff", "stroke-width": 0.5 }, svg); base += v; }
    if (p[i] > 0) el("rect", { x: X(e.edges[i]), y: Y(p[i] * k + band[i]), width: X(e.edges[i + 1]) - X(e.edges[i]), height: Y(Math.max(p[i] * k - band[i], 0)) - Y(p[i] * k + band[i]), fill: "url(#hatch)", stroke: "none" }, svg);
    const cx = (X(e.edges[i]) + X(e.edges[i + 1])) / 2, s = Math.sqrt(e.data[i]);
    if (e.logy && !(e.data[i] > 0)) continue;   // no point for an empty bin on the log axis
    el("line", { x1: cx, x2: cx, y1: Y(e.data[i] + s), y2: Y(Math.max(e.data[i] - s, 0)), stroke: "#000", "stroke-width": 1.5 }, svg);
    el("circle", { cx, cy: Y(e.data[i]), r: 3.5, fill: "#000" }, svg);
  }
  const defs = el("defs", {}, svg), pat = el("pattern", { id: "hatch", width: 6, height: 6, patternUnits: "userSpaceOnUse", patternTransform: "rotate(45)" }, defs);
  el("line", { x1: 0, y1: 0, x2: 0, y2: 6, stroke: "#3d3c39", "stroke-width": 1.2 }, pat);
  // ratio panel
  const Yr = v => panels[1].y1 - Math.min(Math.max(v, 0), 2) / 2 * (panels[1].y1 - panels[1].y0);
  el("line", { x1: L, x2: R, y1: Yr(1), y2: Yr(1), stroke: "#000" }, svg);
  for (let i = 0; i < nb; i++) if (p[i] > 0) {
    const q = p[i] * k, rel = band[i] / q, x0 = X(e.edges[i]), x1 = X(e.edges[i + 1]), cx = (x0 + x1) / 2;
    el("rect", { x: x0, y: Yr(1 + rel), width: x1 - x0, height: Yr(1 - rel) - Yr(1 + rel), fill: "#c9c8c3", opacity: 0.6 }, svg);
    el("line", { x1: cx, x2: cx, y1: Yr((e.data[i] + Math.sqrt(e.data[i])) / q), y2: Yr((e.data[i] - Math.sqrt(e.data[i])) / q), stroke: "#000" }, svg);
    el("circle", { cx, cy: Yr(e.data[i] / q), r: 3, fill: "#000" }, svg);
  }
  // chi2 share panel
  const share = {}, pull = {}; r.idx.forEach((i, a) => { share[i] = r.contrib[a]; pull[i] = r.d[a] / Math.sqrt(r.C[a][a]); });
  const vals = [...Object.values(share), ...Object.values(gain), 0];
  const lo = Math.min(...vals), hi = Math.max(...vals, 1e-9), Yc = v => panels[2].y1 - (v - lo) / (hi - lo) * (panels[2].y1 - panels[2].y0);
  el("line", { x1: L, x2: R, y1: Yc(0), y2: Yc(0), stroke: "#000" }, svg);
  for (const i of r.idx) {
    const x0 = X(e.edges[i]), x1 = X(e.edges[i + 1]), w = x1 - x0;
    el("rect", { x: x0 + 0.15 * w, y: Math.min(Yc(share[i]), Yc(0)), width: 0.7 * w, height: Math.abs(Yc(share[i]) - Yc(0)), fill: share[i] >= 0 ? "#eb6834" : "#2a78d6" }, svg);
    el("line", { x1: x0 + 0.05 * w, x2: x1 - 0.05 * w, y1: Yc(gain[i]), y2: Yc(gain[i]), stroke: "#1f1f1e", "stroke-width": 2.5 }, svg);
    if (w > 34) el("text", { x: (x0 + x1) / 2, y: panels[2].y0 - 3, "text-anchor": "middle", fill: "#6b6a66" }, svg, (pull[i] >= 0 ? "+" : "") + pull[i].toFixed(1) + "σ");
  }
  // dropped bins, axes, labels, click areas
  for (let i = 0; i < nb; i++) {
    const x0 = X(e.edges[i]), x1 = X(e.edges[i + 1]);
    if (drop[cur].has(i) || !(p[i] > 0)) el("rect", { x: x0, y: panels[0].y0, width: x1 - x0, height: panels[2].y1 - panels[0].y0, fill: "#8a8986", opacity: drop[cur].has(i) ? 0.35 : 0.12 }, svg);
    const hit = el("rect", { x: x0, y: panels[0].y0, width: x1 - x0, height: panels[2].y1 - panels[0].y0, fill: "transparent", style: "cursor:pointer" }, svg);
    const tip = "bin [" + fmt(e.edges[i], 3) + ", " + fmt(e.edges[i + 1], 3) + "): data " + e.data[i] + ", pred. " + fmt(p[i] * k, 1) + " ± " + fmt(band[i], 1) +
      (i in share ? "; χ² share " + fmt(share[i], 2) + ", drop → χ² −" + fmt(gain[i], 2) + ", pull " + fmt(pull[i], 2) + "σ" : drop[cur].has(i) ? " (dropped)" : " (no prediction)");
    el("title", {}, hit, tip);
    hit.addEventListener("mousedown", () => { dragFrom = i; });
    hit.addEventListener("mouseup", () => { if (dragFrom === null) return; const a = Math.min(dragFrom, i), b = Math.max(dragFrom, i);
      const on = !drop[cur].has(dragFrom); for (let j = a; j <= b; j++) on ? drop[cur].add(j) : drop[cur].delete(j); dragFrom = null; update(); });
  }
  for (const pn of panels) el("rect", { x: L, y: pn.y0, width: R - L, height: pn.y1 - pn.y0, fill: "none", stroke: "#000", "stroke-width": 1.5 }, svg);
  for (const t of niceTicks(e.edges[0], e.edges[e.edges.length - 1], 10)) { el("line", { x1: X(t), x2: X(t), y1: panels[2].y1, y2: panels[2].y1 + 5, stroke: "#000" }, svg); el("text", { x: X(t), y: panels[2].y1 + 18, "text-anchor": "middle" }, svg, t); }
  const yt = e.logy ? Array.from({ length: Math.floor(Math.log10(ymax)) - Math.log10(ymin) + 1 }, (_, j) => ymin * Math.pow(10, j)) : niceTicks(0, ymax, 5);
  for (const t of yt) { el("line", { x1: L - 5, x2: L, y1: Y(t), y2: Y(t), stroke: "#000" }, svg); el("text", { x: L - 8, y: Y(t) + 4, "text-anchor": "end" }, svg, e.logy ? (t >= 1 && t < 1e4 ? String(t) : t.toExponential(0)) : fmt(t, t < 10 ? 1 : 0)); }
  for (const t of [0.5, 1, 1.5]) el("text", { x: L - 8, y: Yr(t) + 4, "text-anchor": "end" }, svg, t);
  for (const t of niceTicks(lo, hi, 3)) el("text", { x: L - 8, y: Yc(t) + 4, "text-anchor": "end" }, svg, fmt(t, 1));
  el("text", { x: (L + R) / 2, y: 625, "text-anchor": "middle" }, svg, e.label);
  el("text", { x: 14, y: (panels[0].y0 + panels[0].y1) / 2, transform: "rotate(-90 14 " + (panels[0].y0 + panels[0].y1) / 2 + ")", "text-anchor": "middle" }, svg, o.shape ? "candidates / bin (pred. scaled to data)" : "candidates / bin");
  el("text", { x: 14, y: 395, transform: "rotate(-90 14 395)", "text-anchor": "middle" }, svg, "data / pred.");
  el("text", { x: 14, y: 525, transform: "rotate(-90 14 525)", "text-anchor": "middle" }, svg, "χ² share");
  // readout and legend
  const N = r.idx.reduce((s, i) => s + e.data[i], 0), P = r.idx.reduce((s, i) => s + p[i], 0);
  $("readout").innerHTML = e.title + " · " + e.name + " — <b>χ²/ndf " + fmt(r.chi2) + " / " + r.ndf + "</b>, <b>p = " + fmtp(pval(r.chi2, r.ndf)) + "</b>" +
    "&nbsp;&nbsp; data / pred. over the kept bins " + fmt(N / P, 3) + "&nbsp;&nbsp;<span class='muted'>(" + r.idx.length + " bins kept" + (drop[cur].size ? ", " + drop[cur].size + " dropped" : "") + ")</span>";
  $("legend").innerHTML = [...e.groups].reverse().map(g => "<span><i class='sw' style='background:" + g.color + "'></i>" + g.label + "</span>").join("") + "<span><i class='sw' style='background:#000;border-radius:6px'></i>on-beam data</span>";
}
function table() {
  const o = opt(), tb = document.querySelector("#tab tbody"); tb.innerHTML = "";
  const rows = E.map((e, j) => { const r = chi2(e, drop[j], o), p = pred(e); let best = -1, bv = -Infinity;
    r.idx.forEach((i, a) => { if (r.contrib[a] > bv) { bv = r.contrib[a]; best = i; } });
    const N = r.idx.reduce((s, i) => s + e.data[i], 0), P = r.idx.reduce((s, i) => s + p[i], 0);
    return { j, e, r, pv: pval(r.chi2, r.ndf), ratio: N / P, best, bv }; });
  rows.sort((a, b) => (a.pv - b.pv) || (b.r.chi2 / b.r.ndf - a.r.chi2 / a.r.ndf));
  for (const x of rows) {
    const tr = el("tr", {}, tb); tr.innerHTML = "<td>" + x.e.stage + " " + x.e.name + "</td><td>" + fmt(x.r.chi2) + "</td><td>" + x.r.ndf + "</td><td>" + fmt(x.r.chi2 / x.r.ndf, 2) +
      "</td><td>" + fmtp(x.pv) + "</td><td>" + fmt(x.ratio, 3) + "</td><td>" + (x.best >= 0 ? fmt(100 * x.bv / x.r.chi2, 0) + "% ([" + fmt(x.e.edges[x.best], 3) + ", " + fmt(x.e.edges[x.best + 1], 3) + "))" : "–") + "</td>";
    if (x.j === cur) tr.className = "sel";
    tr.addEventListener("click", () => { cur = x.j; $("sel").value = cur; update(); });
  }
}
function update() { draw(); table(); }
E.forEach((e, j) => { const o = document.createElement("option"); o.value = j; o.textContent = e.stage + " · " + e.name; $("sel").appendChild(o); });
$("sel").addEventListener("change", ev => { cur = +ev.target.value; update(); });
for (const id of ["c_mcstat", "c_fx", "c_det", "c_shape"]) $(id).addEventListener("change", update);
$("b_reset").addEventListener("click", () => { drop[cur].clear(); update(); });
$("b_worst").addEventListener("click", () => { const g = removalGain(E[cur], opt()); let bi = -1, bv = -Infinity; for (const i in g) if (g[i] > bv) { bv = g[i]; bi = +i; } if (bi >= 0) { drop[cur].add(bi); update(); } });
document.addEventListener("mouseup", () => { dragFrom = null; });
update();
</script></body></html>
"""


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("json", help="chi2_bins.json from plot_data_mc.py")
    ap.add_argument("-o", "--out", help="output page (default: chi2_explorer.html next to the json)")
    args = ap.parse_args()
    out = args.out or os.path.join(os.path.dirname(os.path.abspath(args.json)), "chi2_explorer.html")
    write_html(json.load(open(args.json)), out)
    print("wrote %s" % out)


if __name__ == "__main__":
    main()
