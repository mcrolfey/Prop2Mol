/* Prop2Mol local UI.
 *
 * Hand-rolled SVG rather than a charting library, for the same reason the CLI
 * has a hand-rolled ASCII plotter: the project has exactly one dependency and
 * pulling in a chart bundle to draw a few hundred line segments would be the
 * largest thing in it.
 *
 * The plot is a filter-specification chart, not a generic line chart. Both
 * kinds of requirement live on one axis: a block window says "transmittance
 * must be BELOW this", a pass window says "must be ABOVE this". So each
 * requirement is drawn as a shaded forbidden region, and a curve that strays
 * into one is visibly failing. The y axis is logarithmic because OD 4 is
 * 0.01% transmission, which on a linear axis is indistinguishable from zero.
 *
 * The hatched bands are the point of the whole exercise. Outside a measured
 * curve's range, epsilon is ASSUMED to be zero, which draws as perfect
 * transparency -- identical on screen to a wavelength that was measured and
 * found transparent, and meaning something completely different. The hatching
 * is what keeps a clean-looking chart from laundering an absence of data.
 */

"use strict";

const SVG_NS = "http://www.w3.org/2000/svg";

const state = {
  payload: null,
  selected: null, // {group: "candidates"|"mixtures", index: n}
  concOverride: null, // mol/L, or null to use the candidate's own optimum
};

/* Decades of concentration the slider spans below the spec's ceiling. Matches
 * the range the server scans when it solves for the optimum, so the slider
 * cannot wander somewhere the ranking never considered. */
const CONC_DECADES = 8;
const SLIDER_STEPS = 400;

/* Recompute a candidate at a different loading, in the browser.
 *
 * Legitimate only because Beer-Lambert is linear in concentration: A = eps*c*l,
 * so absorbance at any loading is the absorbance already computed times a
 * constant. Crucially the worst point in each window does not move either --
 * scaling by a positive constant cannot change which wavelength is the
 * extremum -- so there is nothing to re-search, only to rescale. Both
 * properties are pinned by tests in TestConcentrationScaling; if either
 * stopped holding, this function would quietly start lying.
 */
function rescale(result, conc) {
  const factor = conc / result.conc_M;
  const windows = result.windows.map((win) => {
    let achieved;
    if (win.kind === "absorb") {
      achieved = win.achieved * factor;
    } else {
      // Transmittance is not linear, but the absorbance behind it is.
      const od = -Math.log10(Math.max(win.achieved, 1e-300));
      achieved = Math.pow(10, -od * factor);
    }
    const satisfaction = win.required > 0
      ? Math.min(1, achieved / win.required)
      : 1;
    const met = satisfaction >= 1 - 1e-9;
    return Object.assign({}, win, {
      achieved,
      satisfaction,
      met,
      certified: met && win.coverage >= 1 - 1e-9,
      unearned_credit: win.kind === "transmit" && win.coverage < 1 - 1e-9,
    });
  });

  // Weighted geometric mean, the same aggregation the server uses: a
  // violated window must not be averaged away by a satisfied one.
  let logSum = 0;
  let totalWeight = 0;
  for (const win of windows) {
    const weight = win.weight || 1;
    logSum += weight * Math.log(Math.max(win.satisfaction, 1e-6));
    totalWeight += weight;
  }
  const score = totalWeight > 0 ? Math.exp(logSum / totalWeight) : 0;

  const curve = result.curve ? {
    wavelength_nm: result.curve.wavelength_nm,
    absorbance: result.curve.absorbance.map((a) => a * factor),
  } : null;

  return { conc, factor, windows, score, curve };
}

/* The candidate as currently shown: at its optimum, or at the override. */
function currentView() {
  const sel = selectedSeries();
  if (!sel) return null;
  if (state.concOverride === null) {
    return {
      conc: sel.conc_M,
      factor: 1,
      windows: sel.windows,
      score: sel.score,
      curve: sel.curve || null,
      isOptimum: true,
    };
  }
  return Object.assign(rescale(sel, state.concOverride), { isOptimum: false });
}

function el(id) {
  return document.getElementById(id);
}

function svg(tag, attrs, text) {
  const node = document.createElementNS(SVG_NS, tag);
  for (const key in attrs) {
    if (attrs[key] !== null && attrs[key] !== undefined) {
      node.setAttribute(key, String(attrs[key]));
    }
  }
  if (text !== undefined) node.textContent = text;
  return node;
}

function tag(name, className, text) {
  const node = document.createElement(name);
  if (className) node.className = className;
  if (text !== undefined) node.textContent = text;
  return node;
}

function clear(node) {
  while (node.firstChild) node.removeChild(node.firstChild);
}

function show(id) { el(id).classList.remove("hidden"); }
function hide(id) { el(id).classList.add("hidden"); }

/* ------------------------------------------------------------------ plot */

const PLOT = {
  w: 960, h: 430,
  left: 66, right: 54, top: 16, bottom: 46,
};

function odAxisMax(payload) {
  // Scaled to the REQUIREMENTS, not to the curves. A dye at its optimal
  // loading can hit OD 8 in the middle of a block window, and letting that
  // set the axis squashes every requirement line into the top fifth of the
  // chart -- exactly the region the user needs to read. A curve that runs off
  // the bottom is clipped, which costs nothing: "deeper than the axis" and
  // "much deeper than the axis" are the same answer.
  let needed = 4;
  for (const win of payload.spec.absorb) {
    needed = Math.max(needed, win.min_od + 1.5);
  }
  for (const win of payload.spec.transmit) {
    needed = Math.max(
      needed,
      -Math.log10(Math.max(win.min_transmittance, 1e-9)) + 1.5
    );
  }
  return Math.min(Math.ceil(needed), 7);
}

function drawPlot() {
  const holder = el("plot-holder");
  clear(holder);
  const payload = state.payload;
  if (!payload || !payload.spec) return;

  const series = allSeries();
  const sel = selectedSeries();
  const lo = payload.spec.grid_lo_nm;
  const hi = payload.spec.grid_hi_nm;
  const odMax = odAxisMax(payload);

  const plotW = PLOT.w - PLOT.left - PLOT.right;
  const plotH = PLOT.h - PLOT.top - PLOT.bottom;
  const x = (nm) => PLOT.left + ((nm - lo) / (hi - lo)) * plotW;
  const y = (od) => PLOT.top + (Math.min(Math.max(od, 0), odMax) / odMax) * plotH;

  const root = svg("svg", {
    viewBox: `0 0 ${PLOT.w} ${PLOT.h}`,
    role: "img",
    "aria-label": "Transmittance against wavelength, with spec windows",
  });

  const defs = svg("defs");
  const hatch = svg("pattern", {
    id: "unmeasured",
    width: 7, height: 7,
    patternTransform: "rotate(45)",
    patternUnits: "userSpaceOnUse",
  });
  hatch.appendChild(svg("rect", { width: 7, height: 7, fill: "#1b242d" }));
  hatch.appendChild(
    svg("line", { x1: 0, y1: 0, x2: 0, y2: 7, stroke: "#3c4a56", "stroke-width": 2.4 })
  );
  defs.appendChild(hatch);
  root.appendChild(defs);

  // Plot frame.
  root.appendChild(svg("rect", {
    x: PLOT.left, y: PLOT.top, width: plotW, height: plotH,
    fill: "#131a21", stroke: "#2b3741",
  }));

  // Unmeasured regions for the selected candidate, drawn under everything so
  // the curve and the requirement lines stay legible on top.
  if (sel) {
    const spans = sel.measured_spans || [];
    const gaps = [];
    if (spans.length === 0) {
      gaps.push([lo, hi]);
    } else {
      let cursor = lo;
      for (const [slo, shi] of spans) {
        if (slo > cursor) gaps.push([cursor, Math.min(slo, hi)]);
        cursor = Math.max(cursor, shi);
      }
      if (cursor < hi) gaps.push([cursor, hi]);
    }
    for (const [glo, ghi] of gaps) {
      if (ghi <= glo) continue;
      root.appendChild(svg("rect", {
        x: x(glo), y: PLOT.top,
        width: Math.max(x(ghi) - x(glo), 0), height: plotH,
        fill: "url(#unmeasured)",
      }));
    }
    if (gaps.length) {
      const first = gaps[0];
      root.appendChild(svg("text", {
        x: Math.min(x(first[0]) + 6, PLOT.left + plotW - 180),
        y: PLOT.top + 14,
        fill: "#7b8894", "font-size": 10.5,
      }, "not measured: ε assumed 0"));
    }
  }

  // Horizontal gridlines: one per decade of transmittance.
  for (let od = 0; od <= odMax; od += 1) {
    const yy = y(od);
    root.appendChild(svg("line", {
      x1: PLOT.left, y1: yy, x2: PLOT.left + plotW, y2: yy,
      stroke: "#243038", "stroke-width": od === 0 ? 1.4 : 1,
    }));
    const pct = Math.pow(10, -od) * 100;
    const label = pct >= 0.01 ? `${Number(pct.toPrecision(3))}%` : `1e-${od - 2}%`;
    root.appendChild(svg("text", {
      x: PLOT.left - 8, y: yy + 3.5,
      fill: "#8795a2", "font-size": 11, "text-anchor": "end",
    }, label));
    root.appendChild(svg("text", {
      x: PLOT.left + plotW + 8, y: yy + 3.5,
      fill: "#5f6d79", "font-size": 10.5,
    }, `OD ${od}`));
  }

  // Wavelength ticks every 100 nm.
  const firstTick = Math.ceil(lo / 100) * 100;
  for (let nm = firstTick; nm <= hi; nm += 100) {
    root.appendChild(svg("line", {
      x1: x(nm), y1: PLOT.top, x2: x(nm), y2: PLOT.top + plotH,
      stroke: "#1f2a32",
    }));
    root.appendChild(svg("text", {
      x: x(nm), y: PLOT.top + plotH + 16,
      fill: "#8795a2", "font-size": 11, "text-anchor": "middle",
    }, String(nm)));
  }
  root.appendChild(svg("text", {
    x: PLOT.left + plotW / 2, y: PLOT.h - 8,
    fill: "#6b7a88", "font-size": 11.5, "text-anchor": "middle",
  }, "wavelength (nm)"));

  // Forbidden regions. A block window forbids being ABOVE its OD; a pass
  // window forbids being BELOW its transmittance.
  for (const win of payload.spec.absorb) {
    const bound = y(win.min_od);
    root.appendChild(svg("rect", {
      x: x(win.lo_nm), y: PLOT.top,
      width: Math.max(x(win.hi_nm) - x(win.lo_nm), 1),
      height: Math.max(bound - PLOT.top, 0),
      fill: "rgba(224,95,138,0.17)",
    }));
    root.appendChild(svg("line", {
      x1: x(win.lo_nm), y1: bound, x2: x(win.hi_nm), y2: bound,
      stroke: "#e05f8a", "stroke-width": 2,
    }));
    root.appendChild(svg("text", {
      x: x(win.lo_nm) + 4, y: bound - 5,
      fill: "#e8899f", "font-size": 10.5,
    }, `block ≥ OD ${win.min_od}`));
  }
  for (const win of payload.spec.transmit) {
    const od = -Math.log10(Math.max(win.min_transmittance, 1e-9));
    const bound = y(od);
    root.appendChild(svg("rect", {
      x: x(win.lo_nm), y: bound,
      width: Math.max(x(win.hi_nm) - x(win.lo_nm), 1),
      height: Math.max(PLOT.top + plotH - bound, 0),
      fill: "rgba(95,176,224,0.15)",
    }));
    root.appendChild(svg("line", {
      x1: x(win.lo_nm), y1: bound, x2: x(win.hi_nm), y2: bound,
      stroke: "#5fb0e0", "stroke-width": 2,
    }));
    root.appendChild(svg("text", {
      x: x(win.lo_nm) + 4, y: bound + 13,
      fill: "#8fc8ec", "font-size": 10.5,
    }, `pass ≥ ${Math.round(win.min_transmittance * 100)}%`));
  }

  // Unselected curves, faint, for context.
  for (const s of series) {
    if (!s.curve || s === sel) continue;
    root.appendChild(curvePath(s.curve, x, y, "#46545f", 1, 0.75));
  }
  // Selected curve on top, at whatever loading is currently shown.
  const view = currentView();
  if (sel && view && view.curve) {
    const tone = sel.provenance && sel.provenance.tone === "measured"
      ? "#4fc3a1" : "#d9a84e";

    // When the loading is overridden, keep the optimum on screen as a dotted
    // ghost. The slider is only interesting as a comparison: without the
    // reference you cannot see what the override cost or bought.
    if (!view.isOptimum && sel.curve) {
      root.appendChild(curvePath(sel.curve, x, y, tone, 1.2, 0.45, "4 3"));
    }
    root.appendChild(curvePath(view.curve, x, y, tone, 2.1, 1));

    // Worst point per window: where the requirement is nearest to failing.
    for (const win of view.windows) {
      const od = win.kind === "absorb"
        ? win.achieved
        : -Math.log10(Math.max(win.achieved, 1e-9));
      const cx = x(win.worst_nm);
      const cy = y(od);
      root.appendChild(svg("circle", {
        cx, cy, r: 4,
        fill: win.met ? "#131a21" : "#e05f5f",
        stroke: win.met ? tone : "#e05f5f",
        "stroke-width": 1.8,
      }));
    }
  }

  holder.appendChild(root);

  const legend = el("plot-legend");
  clear(legend);
  const items = [
    ["sw-absorb", "forbidden: block window not deep enough"],
    ["sw-transmit", "forbidden: pass window too dark"],
    ["sw-unmeasured", "no measured data — ε assumed zero"],
    ["sw-curve", "selected candidate (click a card to change)"],
  ];
  for (const [cls, text] of items) {
    const span = tag("span", null);
    span.appendChild(tag("span", "swatch " + cls));
    span.appendChild(document.createTextNode(text));
    legend.appendChild(span);
  }
  const marker = tag("span", null,
    "● open circle = worst point in a window, filled red = failing there");
  legend.appendChild(marker);
}

/* ------------------------------------------------- concentration slider */

function concBounds() {
  const sel = selectedSeries();
  if (!sel) return null;
  // Ceiling comes from the spec, so the slider cannot propose a loading the
  // ranking itself would have refused as beyond dye solubility.
  const ceiling = sel.max_conc_M || state.payload.spec.max_conc_M;
  return { hi: Math.log10(ceiling), lo: Math.log10(ceiling) - CONC_DECADES };
}

function sliderToConc(position) {
  const bounds = concBounds();
  if (!bounds) return null;
  const span = bounds.hi - bounds.lo;
  return Math.pow(10, bounds.lo + (position / SLIDER_STEPS) * span);
}

function concToSlider(conc) {
  const bounds = concBounds();
  if (!bounds) return 0;
  const span = bounds.hi - bounds.lo;
  const fraction = (Math.log10(conc) - bounds.lo) / span;
  return Math.round(Math.min(1, Math.max(0, fraction)) * SLIDER_STEPS);
}

function arrow(now, before, higherIsBetter) {
  if (Math.abs(now - before) < 1e-9) return "flat";
  const better = higherIsBetter ? now > before : now < before;
  return better ? "up" : "down";
}

function renderConcControl() {
  const sel = selectedSeries();
  const control = el("conc-control");
  if (!sel || !sel.curve) {
    control.classList.add("hidden");
    return;
  }
  control.classList.remove("hidden");

  const view = currentView();
  const slider = el("conc-slider");
  slider.max = String(SLIDER_STEPS);
  slider.value = String(concToSlider(view.conc));

  const value = el("conc-value");
  value.textContent = view.isOptimum
    ? `${formatConc(view.conc)} (its optimum)`
    : `${formatConc(view.conc)} — ${formatFactor(view.factor)} the optimum`;
  value.className = "conc-value" + (view.isOptimum ? "" : " overridden");

  const effect = el("conc-effect");
  clear(effect);
  const row = tag("div", "effect");

  const scoreSpan = tag("span");
  scoreSpan.appendChild(tag("span", "label", "score "));
  scoreSpan.appendChild(tag("span",
    view.isOptimum ? "flat" : arrow(view.score, sel.score, true),
    view.score.toFixed(3)));
  if (!view.isOptimum) {
    scoreSpan.appendChild(tag("span", "label", ` (optimum ${sel.score.toFixed(3)})`));
  }
  row.appendChild(scoreSpan);

  for (let i = 0; i < view.windows.length; i += 1) {
    const win = view.windows[i];
    const base = sel.windows[i];
    const span = tag("span");
    if (win.kind === "absorb") {
      span.appendChild(tag("span", "label",
        `block ${win.lo_nm}-${win.hi_nm} `));
      span.appendChild(tag("span",
        view.isOptimum ? "flat" : arrow(win.achieved, base.achieved, true),
        `OD ${win.achieved.toFixed(2)}`));
    } else {
      span.appendChild(tag("span", "label",
        `pass ${win.lo_nm}-${win.hi_nm} `));
      span.appendChild(tag("span",
        view.isOptimum ? "flat" : arrow(win.achieved, base.achieved, true),
        `T ${(100 * win.achieved).toFixed(1)}%`));
    }
    span.appendChild(tag("span", win.met ? "label" : "down",
      win.met ? " ok" : " FAILS"));
    row.appendChild(span);
  }
  effect.appendChild(row);
}

function formatFactor(factor) {
  if (factor >= 1) return `${factor.toPrecision(3).replace(/\.?0+$/, "")}×`;
  return `1/${(1 / factor).toPrecision(3).replace(/\.?0+$/, "")} of`;
}

function curvePath(curve, x, y, stroke, width, opacity, dash) {
  const parts = [];
  const wl = curve.wavelength_nm;
  const od = curve.absorbance;
  for (let i = 0; i < wl.length; i += 1) {
    parts.push(`${i === 0 ? "M" : "L"}${x(wl[i]).toFixed(1)},${y(od[i]).toFixed(1)}`);
  }
  return svg("path", {
    d: parts.join(" "),
    fill: "none",
    stroke,
    "stroke-width": width,
    "stroke-opacity": opacity,
    "stroke-linejoin": "round",
    "stroke-dasharray": dash || null,
  });
}

function allSeries() {
  const payload = state.payload;
  if (!payload) return [];
  return [].concat(payload.candidates || [], payload.mixtures || []);
}

function selectedSeries() {
  const payload = state.payload;
  if (!payload || !state.selected) return null;
  const list = payload[state.selected.group] || [];
  return list[state.selected.index] || null;
}

/* ------------------------------------------------------------- rendering */

function chip(text, tone) {
  return tag("span", "chip " + (tone || "partial"), text);
}

function windowRows(result) {
  const box = tag("div", "windows");
  for (const win of result.windows) {
    const row = tag("div", "wrow");
    let cls = "fail";
    let mark = "FAIL";
    if (win.certified) { cls = "ok"; mark = "OK"; }
    else if (win.met && win.unearned_credit) { cls = "weak"; mark = "WEAK"; }
    else if (win.met) { cls = "okq"; mark = "OK?"; }
    row.appendChild(tag("span", "wmark " + cls, mark));

    const detail = win.kind === "absorb"
      ? `block ${win.lo_nm}-${win.hi_nm} nm: OD ${win.achieved.toFixed(2)} of ${win.required} needed, worst at ${Math.round(win.worst_nm)} nm`
      : `pass ${win.lo_nm}-${win.hi_nm} nm: T ${(100 * win.achieved).toFixed(1)}% of ${Math.round(100 * win.required)}% needed, worst at ${Math.round(win.worst_nm)} nm`;
    row.appendChild(tag("span", "wtext", detail));

    if (win.coverage < 0.9999) {
      const note = win.unearned_credit
        ? `${Math.round(100 * win.coverage)}% measured — credited for unmeasured region`
        : `${Math.round(100 * win.coverage)}% measured`;
      row.appendChild(tag("span", "wcov", note));
    }
    box.appendChild(row);
  }
  return box;
}

function noteList(notes) {
  const list = tag("ul", "notes");
  for (const note of notes) {
    const alarm = /^(WARNING|CAVEAT|MIXED)/.test(note) || /NO citable source/.test(note);
    list.appendChild(tag("li", alarm ? "alarm" : null, note));
  }
  return list;
}

function resultCard(result, index, group) {
  const card = tag("div", "card");
  if (state.selected && state.selected.group === group
      && state.selected.index === index) {
    card.classList.add("selected");
  }
  card.addEventListener("click", () => {
    state.selected = { group, index };
    // Each candidate has its own optimum, so an override carried over from
    // the previous one would be meaningless here.
    state.concOverride = null;
    renderResults();
    renderConcControl();
    drawPlot();
  });

  const head = tag("div", "card-head");
  head.appendChild(tag("span", "rank", `${index + 1}.`));
  head.appendChild(tag("span", "cname", result.name));
  head.appendChild(chip(result.verdict.label, result.verdict.tone));
  head.appendChild(chip(result.provenance.label, result.provenance.tone));
  head.appendChild(tag("span", "cscore",
    `score ${result.score.toFixed(3)} · ${formatConc(result.conc_M)} · ${(10 * result.path_cm).toFixed(3).replace(/\.?0+$/, "")} mm`));
  card.appendChild(head);

  let detail = result.provenance.detail;
  if (result.provenance.limiting_component) {
    detail += ` (weakest component: ${result.provenance.limiting_component})`;
  }
  card.appendChild(tag("div", "prov-detail", detail));

  card.appendChild(windowRows(result));

  if (result.molecule) {
    const meta = tag("div", "molmeta");
    const bits = [];
    if (result.molecule.mol_class) bits.push(result.molecule.mol_class);
    if (result.molecule.solvent) bits.push(`in ${result.molecule.solvent}`);
    if (result.molecule.cas) bits.push(`CAS ${result.molecule.cas}`);
    if (result.molecule.smiles) bits.push(result.molecule.smiles);
    meta.appendChild(document.createTextNode(bits.join("  ·  ")));
    if (result.molecule.doi) {
      meta.appendChild(document.createTextNode("  ·  "));
      const link = tag("a", null, result.molecule.doi);
      link.href = "https://doi.org/" + result.molecule.doi;
      link.target = "_blank";
      link.rel = "noopener noreferrer";
      meta.appendChild(link);
    }
    card.appendChild(meta);
  }

  card.appendChild(noteList(result.notes));
  return card;
}

function formatConc(conc) {
  if (!conc) return "0 M";
  if (conc >= 1e-3) return `${conc.toPrecision(3)} M`;
  if (conc >= 1e-6) return `${(conc * 1e6).toPrecision(3)} µM`;
  return `${conc.toExponential(2)} M`;
}

function banner(kind, title, text) {
  const box = tag("div", "banner " + kind);
  if (title) box.appendChild(tag("h3", null, title));
  if (text) box.appendChild(tag("pre", null, text));
  return box;
}

function renderResults() {
  const payload = state.payload;
  const host = el("candidates");
  clear(host);
  if (!payload || !payload.candidates.length) {
    hide("results-panel");
  } else {
    show("results-panel");
    payload.candidates.forEach((result, i) => {
      host.appendChild(resultCard(result, i, "candidates"));
    });
  }

  const biasHost = el("bias-warning");
  clear(biasHost);
  if (payload && payload.bias_warning) {
    biasHost.appendChild(banner("warn", "Ranking bias", payload.bias_warning));
  }

  const mixHost = el("mixtures");
  clear(mixHost);
  if (payload && payload.mixtures.length) {
    show("mixtures-panel");
    payload.mixtures.forEach((result, i) => {
      mixHost.appendChild(resultCard(result, i, "mixtures"));
    });
  } else {
    hide("mixtures-panel");
  }

  const desHost = el("designs");
  clear(desHost);
  if (payload && payload.designs.length) {
    show("designs-panel");
    payload.designs.forEach((design, i) => {
      const card = tag("div", "card");
      const head = tag("div", "card-head");
      head.appendChild(tag("span", "rank", `${i + 1}.`));
      head.appendChild(tag("span", "cname", design.label));
      head.appendChild(chip("hypothesis — not synthesised", "unsourced"));
      if (design.fragile) head.appendChild(chip("fragile to error bar", "proxy"));
      head.appendChild(tag("span", "cscore",
        `worst case ${design.worst_case_score.toFixed(3)} · nominal ${design.nominal_score.toFixed(3)}`));
      card.appendChild(head);
      card.appendChild(tag("div", "prov-detail",
        `predicted λmax ${design.lambda_max_nm} ± ${design.uncertainty_nm} nm` +
        (design.mol_class ? ` · ${design.mol_class}` : "")));
      if (design.rationale) {
        card.appendChild(tag("div", "prov-detail", "why: " + design.rationale));
      }
      if (design.smiles_sketch) {
        card.appendChild(tag("div", "molmeta", design.smiles_sketch));
      }
      if (design.risks && design.risks.length) {
        card.appendChild(noteList(design.risks));
      }
      desHost.appendChild(card);
    });
  } else {
    hide("designs-panel");
  }
}

function renderSpec(payload) {
  show("spec-panel");
  el("spec-text").textContent = payload.spec.describe;
  const host = el("spec-warnings");
  clear(host);
  for (const warning of payload.spec.warnings || []) {
    host.appendChild(banner("warn", null, warning));
  }
}

function renderFeasibility(payload) {
  show("feasibility-panel");
  const host = el("feasibility-body");
  clear(host);
  const report = payload.feasibility;

  if (!report.issues.length) {
    host.appendChild(banner("info", "No objection", report.describe));
  }
  for (const issue of report.issues) {
    const box = tag("div", "issue " + issue.severity);
    box.appendChild(tag("span", "sev", issue.severity));
    box.appendChild(document.createTextNode(issue.message));
    if (issue.suggestion) {
      box.appendChild(tag("div", "suggestion", "→ " + issue.suggestion));
    }
    host.appendChild(box);
  }
  // Only a physics refusal belongs under the physics heading. A coverage
  // refusal gets its own panel; see renderCoverage.
  if (payload.stopped && payload.stop_kind !== "no_data") {
    host.appendChild(banner("stop", "Stopped before searching",
      payload.stop_reason));
  }
}

function renderCoverage(payload) {
  if (payload.stop_kind !== "no_data") {
    hide("coverage-panel");
    return;
  }
  show("coverage-panel");
  const host = el("coverage-body");
  clear(host);
  host.appendChild(banner("stop", "Stopped: no data in this window",
    payload.stop_reason));
}

function renderPayload(payload) {
  state.payload = payload;
  state.concOverride = null;
  state.selected = (payload.candidates && payload.candidates.length)
    ? { group: "candidates", index: 0 }
    : (payload.mixtures && payload.mixtures.length
        ? { group: "mixtures", index: 0 } : null);

  renderSpec(payload);
  renderFeasibility(payload);
  renderCoverage(payload);
  renderResults();

  if (selectedSeries()) {
    show("plot-panel");
    renderConcControl();
    drawPlot();
  } else {
    hide("plot-panel");
  }

  const status = el("status");
  clear(status);
  if (payload.searched) {
    const scope = payload.sourced_only
      ? " with sourced spectra (measured-only filter on)"
      : "";
    status.appendChild(tag("p", "note-dim",
      `Searched ${payload.searched} known chromophores${scope}.`));
    show("status");
  } else {
    hide("status");
  }
}

/* ------------------------------------------------------------- requests */

async function runDesign() {
  const request = el("request").value.trim();
  if (!request) return;
  const button = el("run");
  button.disabled = true;
  button.textContent = "Working…";
  const status = el("status");
  clear(status);
  status.appendChild(tag("p", "spinner",
    "Scoring every molecule at 65 concentrations per window…"));
  show("status");

  try {
    const response = await fetch("/api/design", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        request,
        sourced_only: el("sourced-only").checked,
        generate: el("generate").checked,
        force: el("force").checked,
      }),
    });
    const payload = await response.json();
    if (payload.parse_error) {
      clear(status);
      status.appendChild(banner("stop", "Could not read that request",
        payload.parse_error));
      show("status");
      hide("spec-panel"); hide("feasibility-panel"); hide("plot-panel");
      hide("results-panel"); hide("mixtures-panel"); hide("designs-panel");
      return;
    }
    if (payload.error) {
      clear(status);
      status.appendChild(banner("stop", "Request refused", payload.error));
      show("status");
      return;
    }
    renderPayload(payload);
  } catch (err) {
    clear(status);
    status.appendChild(banner("stop", "The server did not answer",
      String(err)));
    show("status");
  } finally {
    button.disabled = false;
    button.textContent = "Design";
  }
}

async function loadExamples() {
  try {
    const response = await fetch("/api/examples");
    const data = await response.json();
    const host = el("examples");
    clear(host);
    for (const example of data.examples) {
      const button = tag("button", "example", example.label);
      button.title = example.why;
      button.addEventListener("click", () => {
        el("request").value = example.request;
        el("force").checked = false;
        runDesign();
      });
      host.appendChild(button);
    }
  } catch (err) {
    /* The page is still usable without the example chips. */
  }
}

async function toggleLibrary() {
  const panel = el("library-panel");
  if (!panel.classList.contains("hidden")) {
    panel.classList.add("hidden");
    return;
  }
  const host = el("library-body");
  clear(host);
  host.appendChild(tag("p", "spinner", "Loading…"));
  panel.classList.remove("hidden");
  try {
    const response = await fetch("/api/library");
    const data = await response.json();
    clear(host);
    host.appendChild(tag("p", "note-dim",
      `${data.count} molecules, ${data.with_curves} driven by a measured curve. ` +
      "Sorted by data quality, best first."));
    if (data.coverage_gaps && data.coverage_gaps.length) {
      host.appendChild(banner("info", "The library is blind here",
        data.coverage_gaps.map((g) => `${g[0]}-${g[1]} nm`).join(", ") +
        "\nNo band centre falls in these ranges, so an empty result there " +
        "means the library cannot see, not that no molecule exists."));
    }
    const table = tag("table");
    const head = tag("tr");
    for (const name of ["molecule", "class", "data", "λmax / nm",
      "ε / M⁻¹cm⁻¹", "measured range", "source"]) {
      head.appendChild(tag("th", null, name));
    }
    table.appendChild(head);
    for (const row of data.molecules) {
      const tr = tag("tr");
      tr.appendChild(tag("td", null, row.name));
      tr.appendChild(tag("td", null, row.mol_class));
      const cell = tag("td");
      cell.appendChild(chip(row.provenance_label, row.tone));
      tr.appendChild(cell);
      tr.appendChild(tag("td", "num",
        row.lambda_max_nm ? row.lambda_max_nm.toFixed(1) : "—"));
      tr.appendChild(tag("td", "num",
        row.epsilon_max ? Math.round(row.epsilon_max).toLocaleString() : "—"));
      tr.appendChild(tag("td", "num", row.measured_span
        ? `${row.measured_span[0]}–${row.measured_span[1]}` : "—"));
      tr.appendChild(tag("td", null, row.citation || "—"));
      table.appendChild(tr);
    }
    host.appendChild(table);
  } catch (err) {
    clear(host);
    host.appendChild(banner("stop", "Could not load the library", String(err)));
  }
}

el("run").addEventListener("click", runDesign);
el("show-library").addEventListener("click", toggleLibrary);
el("conc-slider").addEventListener("input", (event) => {
  const conc = sliderToConc(Number(event.target.value));
  if (conc === null) return;
  state.concOverride = conc;
  renderConcControl();
  drawPlot();
});
el("conc-reset").addEventListener("click", () => {
  state.concOverride = null;
  renderConcControl();
  drawPlot();
});
el("request").addEventListener("keydown", (event) => {
  if (event.key === "Enter" && (event.ctrlKey || event.metaKey)) runDesign();
});
window.addEventListener("resize", () => {
  if (state.payload) drawPlot();
});
loadExamples();
