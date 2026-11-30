/* Pri-Dict dashboard. All API strings are inserted with textContent (never innerHTML). */
(function () {
  "use strict";
  const $ = (id) => document.getElementById(id);
  const SVGNS = "http://www.w3.org/2000/svg";
  let lastHistory = null;

  // ---------- helpers
  const setText = (id, v) => { $(id).textContent = v; };
  const pct = (x, d = 1) => (x == null ? "n/a" : (x * 100).toFixed(d) + "%");
  const num = (x, d = 2) => (x == null ? "n/a" : Number(x).toFixed(d));
  const signed = (x, d = 2, suffix = "%") => (x == null ? "n/a" : (x > 0 ? "+" : "") + Number(x).toFixed(d) + suffix);
  const inr = (x) => (x == null ? "n/a" : Number(x).toLocaleString("en-IN", { minimumFractionDigits: 2, maximumFractionDigits: 2 }));
  function el(tag, attrs, text) {
    const e = document.createElement(tag);
    if (attrs) for (const k in attrs) e.setAttribute(k, attrs[k]);
    if (text != null) e.textContent = text;
    return e;
  }
  function clear(node) { while (node.firstChild) node.removeChild(node.firstChild); }
  function tone(node, value) { node.classList.remove("pos", "neg"); if (value > 0) node.classList.add("pos"); else if (value < 0) node.classList.add("neg"); }
  const S = (tag, attrs) => { const e = document.createElementNS(SVGNS, tag); for (const k in attrs) e.setAttribute(k, attrs[k]); return e; };

  /** Local calendar date as YYYY-MM-DD (never shifted by a UTC conversion). */
  function todayISO() {
    const d = new Date();
    return [d.getFullYear(), String(d.getMonth() + 1).padStart(2, "0"), String(d.getDate()).padStart(2, "0")].join("-");
  }
  /** The next n weekday dates after an ISO date. Exchange holidays are not modelled. */
  function nextTradingDays(isoDate, n) {
    const out = [];
    const d = new Date(isoDate + "T00:00:00Z");
    if (isNaN(d.getTime())) return out;
    let guard = 0;
    while (out.length < n && guard++ < 60) {
      d.setUTCDate(d.getUTCDate() + 1);
      const w = d.getUTCDay();
      if (w !== 0 && w !== 6) out.push(d.toISOString().slice(0, 10));
    }
    return out;
  }
  const mmdd = (iso) => (iso || "").slice(5);

  async function api(path) {
    const r = await fetch(path);
    let body = null;
    try { body = await r.json(); } catch (e) { /* non-JSON */ }
    if (!r.ok) throw new Error((body && body.error) || ("Request failed (" + r.status + ")"));
    return body;
  }

  function banner(kind, strong, text) {
    const b = el("div", { class: "banner " + kind });
    if (strong) b.appendChild(el("strong", null, strong + " "));
    b.appendChild(document.createTextNode(text));
    $("banners").appendChild(b);
  }

  // ---------- init
  async function init() {
    try {
      const [{ stocks }, health] = await Promise.all([api("/api/stocks"), api("/api/health").catch((e) => ({ status: "degraded", error: e.message }))]);
      const sel = $("stockSelect");
      stocks.forEach((s) => sel.appendChild(el("option", { value: s.ticker }, s.name + " (" + s.ticker.replace(".NS", "") + ") · " + s.sector)));
      if (health.status !== "ok") {
        setStatus("Model not ready: " + (health.error || "unknown error"), true);
        $("go").disabled = true;
      }
      loadModelInfo();
    } catch (e) { setStatus("Could not reach the backend: " + e.message, true); }
  }

  function setStatus(msg, isErr) { const s = $("status"); s.textContent = msg; s.className = "status" + (isErr ? " error" : ""); }

  async function loadModelInfo() {
    try {
      const info = await api("/api/model/info");
      const m = info.metrics.test, v = info.metrics.validation, meta = info.meta;
      const box = $("modelBody"); clear(box);
      box.appendChild(el("p", { class: "note big" }, info.verdict.text));
      const t = el("table", { class: "metrics-table" });
      const rows = [
        ["", "Validation", "Test (held out)"],
        ["Period (historical backtest)", v.date_range.join(" → "), m.date_range.join(" → ")],
        ["Accuracy", pct(v.classification.accuracy), pct(m.classification.accuracy)],
        ["Always-majority baseline", pct(v.classification.baseline_majority_accuracy), pct(m.classification.baseline_majority_accuracy)],
        ["ROC AUC (0.5 = coin flip)", num(v.classification.roc_auc, 3), num(m.classification.roc_auc, 3)],
        ["Return MAE vs zero forecast", num(v.regression.mae_pct, 2) + "% vs " + num(v.regression.mae_zero_forecast_pct, 2) + "%", num(m.regression.mae_pct, 2) + "% vs " + num(m.regression.mae_zero_forecast_pct, 2) + "%"],
      ];
      rows.forEach((r, i) => { const tr = el("tr"); r.forEach((c) => tr.appendChild(el(i === 0 ? "th" : "td", null, c))); t.appendChild(tr); });
      box.appendChild(t);
      box.appendChild(el("p", { class: "note" },
        "Models: " + meta.models.classifier + "; " + meta.models.regressor + ". Trained " + meta.trained_utc + " UTC on " +
        meta.tickers.length + " NSE stocks, " + meta.data_range.join(" → ") + " (" + meta.data_source + ")."));
      if (info.version_warning) banner("warn", "Version note:", info.version_warning);
      $("aboutModel").hidden = false;
    } catch (e) { /* non-critical */ }
  }

  // ---------- main flow
  $("controls").addEventListener("submit", async (ev) => {
    ev.preventDefault();
    const typed = $("tickerInput").value.trim();
    const ticker = typed || $("stockSelect").value;
    const asOf = $("asOf").value;
    if (!ticker) return;
    const qs = asOf ? "?as_of=" + encodeURIComponent(asOf) : "";
    const enc = encodeURIComponent(ticker);

    $("go").disabled = true;
    setStatus("Analyzing " + ticker.toUpperCase() + "…");
    clear($("banners"));
    $("results").style.opacity = ".5";

    // sentiment loads independently so a slow news feed never blocks the result
    const sentP = api("/api/sentiment/" + enc).catch((e) => ({ available: false, note: e.message }));
    try {
      const [res, hist] = await Promise.all([
        api("/api/predict/" + enc + qs),
        api("/api/history/" + enc + (asOf ? qs + "&days=250" : "?days=250")),
      ]);
      render(res, hist);
      setStatus("");
      sentP.then(renderSentiment);
    } catch (e) {
      setStatus(e.message, true);
      $("results").hidden = true;
    } finally {
      $("go").disabled = false;
      $("results").style.opacity = "";
    }
  });

  function render(r, hist) {
    const p = r.prediction, k = r.risk, ind = r.indicators, d = r.data;
    $("results").hidden = false;

    // banners (the model-skill verdict lives in the model-evaluation section, not in a banner)
    if (d.warning) banner(d.backtest ? "info" : "warn", d.backtest ? "Backtest:" : "Data notice:", d.warning);
    if (!r.in_training_universe) banner("info", "New ticker:", "This stock was not in the training set. The model uses scale-free features so it can score it, but it has never seen this stock.");
    setText("disclaimer", r.disclaimer);

    // ---- AI forecast headline section
    renderForecast(r, hist);

    // decision
    setText("decisionFor", r.name + " · as of " + p.as_of);
    const b = $("badge");
    b.className = "badge " + p.action;
    b.textContent = (p.action === "BUY" ? "▲ " : p.action === "SELL" ? "▼ " : "■ ") + p.action;
    setText("strength", p.strength === "no clear edge" ? "no clear edge" : p.strength + " signal");
    setText("hz", p.horizon_days); setText("hz2", p.horizon_days);
    $("marker").style.left = (p.prob_up * 100).toFixed(1) + "%";
    setText("pUp", pct(p.prob_up));
    setText("conf", pct(p.confidence) + (p.prob_up >= 0.5 ? " up" : " down"));
    setText("agree", "All models agree");

    // price-forecast card
    setText("last", "₹" + inr(p.last_close));
    setText("expRet", signed(p.expected_return_pct, 2)); tone($("expRet"), p.expected_return_pct);
    setText("predPx", "₹" + inr(p.predicted_price));
    setText("err", "±" + num(p.typical_error_pct, 2) + "%");

    // risk
    const rp = $("riskPill"); rp.className = "pill " + k.level; rp.textContent = k.level + " risk";
    setText("vol", num(k.annualised_volatility_pct, 1) + "%");
    setText("var1", num(k.var_1d_95_pct, 2) + "% / " + num(k.cvar_1d_95_pct, 2) + "%");
    setText("var21", num(k.mc_var_21d_95_pct, 1) + "% / " + num(k.mc_cvar_21d_95_pct, 1) + "%");
    setText("mdd", num(k.max_drawdown_1y_pct, 1) + "%");

    // market state
    const gp = $("regimePill"); gp.className = "pill " + ind.regime; gp.textContent = ind.regime + " regime";
    setText("rsi", num(ind.rsi_14, 1));
    setText("macd", signed(ind.macd_hist_pct, 3));
    setText("rets", signed(ind.ret_5d_pct, 1) + " / " + signed(ind.ret_21d_pct, 1));
    setText("bb", num(ind.bb_position, 2));

    // realized outcome (backtest only)
    const rc = $("cardRealized");
    if (r.realized) {
      rc.hidden = false;
      const box = $("realizedBody"); clear(box);
      const dl = el("dl", { class: "kv" });
      [["Move to " + r.realized.horizon_end, signed(r.realized.return_pct, 2)],
       ["Price then", "₹" + inr(r.realized.price)],
       ["Direction call", r.realized.predicted_direction_correct ? "correct" : "wrong"]].forEach(([a, v]) => {
        dl.appendChild(el("dt", null, a)); dl.appendChild(el("dd", null, v));
      });
      box.appendChild(dl);
      box.appendChild(el("p", { class: "note" }, "Hindsight check for one date only; a single outcome says nothing about skill (see the model metrics below)."));
    } else { rc.hidden = true; }

    // historical evidence from the held-out test period -> model-evaluation section only
    const ev = p.historical_evidence;
    setText("evidence", ev.n_signals
      ? "After " + ev.action + " signals in the held-out test period (" + ev.period + "; n=" + ev.n_signals + " overlapping stock-days), the stock was up " +
        num(ev.pct_up_after_signal, 1) + "% of the time (all days: " + num(ev.base_rate_pct_up, 1) + "%), with a mean " + p.horizon_days + "-day return of " + signed(ev.mean_fwd_return_pct, 2) + "."
      : "No " + ev.action + " signals occurred in the test period.");
    $("evidenceBox").hidden = false;

    // drivers
    const dv = $("drivers"); clear(dv);
    [["Pushing towards UP", p.drivers.pushing_up], ["Pushing towards DOWN", p.drivers.pushing_down]].forEach(([title, items]) => {
      dv.appendChild(el("p", { class: "note" }, title));
      const ul = el("ul", { class: "drivers-list" });
      if (!items.length) ul.appendChild(el("li", null, "none"));
      items.forEach((it) => { const li = el("li"); li.appendChild(el("span", null, it.feature)); li.appendChild(el("b", null, signed(it.contribution, 2, ""))); ul.appendChild(li); });
      dv.appendChild(ul);
    });
    dv.appendChild(el("p", { class: "note" }, p.drivers.method));

    // historical chart
    setText("chartFor", r.ticker);
    setText("histNote",
      "Observed historical data up to " + p.as_of + " — price, moving averages and the Bollinger band. " +
      "This chart is a record of what already happened; it is NOT the future prediction. " +
      "The prediction is in the AI Forecast section above.");
    lastHistory = hist;
    drawChart(hist);
    $("tableWrap").hidden = true; $("chartWrap").hidden = false; setText("toggleTable", "Show table");
    renderSentiment({ available: null });
  }

  // ---------- AI forecast section
  function renderForecast(r, hist) {
    const p = r.prediction, d = r.data;
    const hz = p.horizon_days;
    const fcDates = nextTradingDays(p.as_of, hz);
    const endDate = fcDates.length ? fcDates[fcDates.length - 1] : "n/a";

    setText("forecastFor", r.name + " · " + r.ticker);
    const fb = $("fcBadge");
    fb.className = "badge sm " + p.action;
    fb.textContent = (p.action === "BUY" ? "▲ " : p.action === "SELL" ? "▼ " : "■ ") + p.action;

    // state plainly which market date the analysis stands on
    let note = "Latest available market data: " + d.as_of;
    if (d.backtest) {
      note += " — backtest mode: the model only saw data up to this date, so the forecast window below is the "
            + hz + " trading days after it.";
    } else if (d.as_of !== todayISO()) {
      note += " — this is the newest trading day in the data source (" + d.source + "), not today's date ("
            + todayISO() + "). The forecast refers to the " + hz + " trading days after " + d.as_of + ".";
    } else {
      note += " (today). The forecast refers to the next " + hz + " trading days.";
    }
    setText("fcDataNote", note);

    setText("fcAsOf", d.as_of);
    setText("fcLast", "₹" + inr(p.last_close));
    setText("fcPeriod", hz + " trading days (" + (fcDates[0] || "n/a") + " → " + endDate + ")");
    setText("fcEndDate", endDate);
    setText("fcRet", signed(p.expected_return_pct, 2)); tone($("fcRet"), p.expected_return_pct);
    setText("fcPrice", "₹" + inr(p.predicted_price)); tone($("fcPrice"), p.expected_return_pct);
    setText("fcProbUp", pct(p.prob_up));
    const dec = $("fcDecision");
    dec.textContent = p.action + (p.strength === "no clear edge" ? " · no clear edge" : " · " + p.strength + " signal");
    dec.className = "fc-value act-" + p.action;

    setText("fcDates", fcDates.length
      ? "Forecast trading days: " + fcDates.join(", ") + ". The forecast endpoint is " + endDate +
        " (weekends excluded; exchange holidays are not modelled, so the actual 5th trading session may fall slightly later)."
      : "Forecast dates unavailable.");

    setText("fcMethod",
      "This is a single " + hz + "-trading-day endpoint forecast: one predicted return from " + d.as_of + " to " + endDate +
      ". It is NOT " + hz + " independent daily predictions. The dashed line is only a straight visual path to that endpoint, " +
      "not a day-by-day price path. Typical model error is ±" + num(p.typical_error_pct, 2) + "%, drawn as the shaded cone.");

    drawForecastChart(hist, p, fcDates);
  }

  /** Historical actuals (solid) + a dashed path to the single horizon endpoint. */
  function drawForecastChart(h, p, fcDates) {
    const svg = $("fcChart"); clear(svg);
    const W = 900, H = 300, m = { l: 62, r: 92, t: 16, b: 34 };
    const hz = p.horizon_days;
    const TAIL = 60;

    // historical slice (the run-up to the latest actual bar)
    const from = Math.max(0, h.dates.length - TAIL);
    const dates = h.dates.slice(from);
    const close = h.close.slice(from);
    const nh = dates.length;
    if (nh < 2) return;

    const lastPx = p.last_close, endPx = p.predicted_price;
    const err = (p.typical_error_pct || 0) / 100;
    const hiEnd = endPx * (1 + err), loEnd = endPx * (1 - err);

    const vals = close.filter((v) => v != null).concat([lastPx, endPx, hiEnd, loEnd]);
    let lo = Math.min.apply(null, vals), hi = Math.max.apply(null, vals);
    if (hi === lo) { hi += 1; lo -= 1; }
    const padY = (hi - lo) * 0.08; lo -= padY; hi += padY;

    // the forecast window takes a generous 32% of the plot width so its dates stay readable
    const plotW = W - m.l - m.r, histW = plotW * 0.68, fcW = plotW * 0.32;
    const xh = (i) => m.l + (i / (nh - 1)) * histW;
    const xf = (j) => m.l + histW + ((j + 1) / hz) * fcW;   // j = 0..hz-1
    const y = (v) => m.t + (1 - (v - lo) / (hi - lo)) * (H - m.t - m.b);
    const xLast = xh(nh - 1), xEnd = xf(hz - 1);

    // grid + y labels
    for (let g = 0; g <= 4; g++) {
      const v = lo + ((hi - lo) * g) / 4, yy = y(v);
      svg.appendChild(S("line", { x1: m.l, x2: W - m.r, y1: yy, y2: yy, stroke: "var(--grid)", "stroke-width": 1 }));
      const t = S("text", { x: m.l - 8, y: yy + 4, "text-anchor": "end" });
      t.textContent = Math.round(v).toLocaleString("en-IN"); svg.appendChild(t);
    }

    // forecast zone shading + the boundary at the latest actual bar
    svg.appendChild(S("rect", { x: xLast, y: m.t, width: (W - m.r) - xLast, height: H - m.t - m.b, fill: "var(--fc-zone)" }));
    svg.appendChild(S("line", { x1: xLast, x2: xLast, y1: m.t, y2: H - m.b, stroke: "var(--text-3)", "stroke-width": 1, "stroke-dasharray": "2 3" }));

    // x labels: a few historical dates, then every forecast trading day
    for (let g = 0; g < 4; g++) {
      const i = Math.round((g / 3) * (nh - 1));
      const t = S("text", { x: xh(i), y: H - 18, "text-anchor": g === 0 ? "start" : g === 3 ? "end" : "middle" });
      t.textContent = dates[i]; svg.appendChild(t);
    }
    (fcDates || []).forEach((ds, j) => {
      const t = S("text", { x: xf(j), y: H - 18, "text-anchor": "middle", class: j === hz - 1 ? "fc-end-label" : "fc-day-label" });
      t.textContent = mmdd(ds); svg.appendChild(t);
    });
    const hl = S("text", { x: m.l, y: H - 4, "text-anchor": "start", class: "zone-label" });
    hl.textContent = "← Historical (actual)"; svg.appendChild(hl);
    const fl = S("text", { x: W - m.r, y: H - 4, "text-anchor": "end", class: "zone-label" });
    fl.textContent = "Forecast: " + hz + "-trading-day endpoint →"; svg.appendChild(fl);

    // typical-error cone, widening from the last actual close to the endpoint
    svg.appendChild(S("polygon", {
      points: [[xLast, y(lastPx)], [xEnd, y(hiEnd)], [xEnd, y(loEnd)]]
        .map((q) => q[0].toFixed(1) + "," + q[1].toFixed(1)).join(" "),
      fill: "var(--fc-cone)",
    }));

    // historical actual price (solid)
    let dAttr = "", pen = false;
    for (let i = 0; i < nh; i++) {
      const v = close[i];
      if (v == null) { pen = false; continue; }
      dAttr += (pen ? "L" : "M") + xh(i).toFixed(1) + " " + y(v).toFixed(1) + " "; pen = true;
    }
    svg.appendChild(S("path", { d: dAttr, fill: "none", stroke: "var(--series-1)", "stroke-width": 2.2, "stroke-linejoin": "round", "stroke-linecap": "round" }));

    // forecast path (dashed, visually distinct) -> a single endpoint
    svg.appendChild(S("path", {
      d: "M" + xLast.toFixed(1) + " " + y(lastPx).toFixed(1) + " L" + xEnd.toFixed(1) + " " + y(endPx).toFixed(1),
      fill: "none", stroke: "var(--series-2)", "stroke-width": 2.6, "stroke-dasharray": "8 6", "stroke-linecap": "round",
    }));

    // latest actual marker + label
    svg.appendChild(S("circle", { cx: xLast, cy: y(lastPx), r: 5, fill: "var(--series-1)", stroke: "var(--surface)", "stroke-width": 2 }));
    const la = S("text", { x: xLast - 9, y: y(lastPx) - 11, "text-anchor": "end", class: "pt-label" });
    la.textContent = "Latest actual " + p.as_of + " · ₹" + inr(lastPx); svg.appendChild(la);

    // forecast endpoint marker + label
    svg.appendChild(S("circle", { cx: xEnd, cy: y(endPx), r: 5.5, fill: "var(--surface)", stroke: "var(--series-2)", "stroke-width": 2.6 }));
    const ea = S("text", { x: xEnd + 9, y: y(endPx) - 4, "text-anchor": "start", class: "pt-label fc" });
    ea.textContent = "₹" + inr(endPx); svg.appendChild(ea);
    const eb = S("text", { x: xEnd + 9, y: y(endPx) + 11, "text-anchor": "start", class: "pt-label fc" });
    eb.textContent = signed(p.expected_return_pct, 2); svg.appendChild(eb);

    // legend
    const lg = $("fcLegend"); clear(lg);
    const key = (cls, label, styler) => {
      const s = el("span"); const i = el("i", cls ? { class: cls } : null);
      if (styler) styler(i);
      s.appendChild(i); s.appendChild(document.createTextNode(label)); lg.appendChild(s);
    };
    key(null, "Historical actual close", (i) => { i.style.borderTopColor = "var(--series-1)"; });
    key("dash", "Forecast path to the " + hz + "-trading-day endpoint (not daily predictions)", (i) => { i.style.borderTopColor = "var(--series-2)"; });
    key("cone", "Typical model error ±" + num(p.typical_error_pct, 2) + "%");
  }

  function renderSentiment(s) {
    const box = $("sentBody"); clear(box);
    if (s.available === null) { box.appendChild(el("p", { class: "note" }, "Loading…")); return; }
    if (!s.available) {
      box.appendChild(el("p", { class: "note big" }, "Not available"));
      box.appendChild(el("p", { class: "note" }, s.note || "No headlines."));
      return;
    }
    const row = el("div", { class: "badge-row" });
    const pill = el("span", { class: "pill " + (s.label === "Positive" ? "LOW" : s.label === "Negative" ? "HIGH" : "MEDIUM") }, s.label);
    row.appendChild(pill); row.appendChild(el("span", { class: "strength" }, "score " + signed(s.score, 2, "") + " from " + s.n_headlines + " headlines"));
    box.appendChild(row);
    (s.headlines || []).slice(0, 5).forEach((h) => {
      const line = el("div", { class: "headline" });
      line.appendChild(el("span", null, h.headline)); line.appendChild(el("b", null, signed(h.score, 2, "")));
      box.appendChild(line);
    });
    box.appendChild(el("p", { class: "note" }, s.note + " Method: " + s.backend + "."));
  }

  // ---------- historical chart (inline SVG: no external libraries)
  function drawChart(h) {
    const svg = $("chart"); clear(svg);
    const W = 900, H = 320, m = { l: 56, r: 12, t: 10, b: 26 };
    const n = h.dates.length;
    const vals = [];
    ["close", "sma20", "sma50", "bb_upper", "bb_lower"].forEach((k) => h[k].forEach((v) => { if (v != null) vals.push(v); }));
    let lo = Math.min.apply(null, vals), hi = Math.max.apply(null, vals);
    const padY = (hi - lo) * 0.06; lo -= padY; hi += padY;
    const x = (i) => m.l + (i / (n - 1)) * (W - m.l - m.r);
    const y = (v) => m.t + (1 - (v - lo) / (hi - lo)) * (H - m.t - m.b);

    // grid + y labels (recessive)
    for (let g = 0; g <= 4; g++) {
      const v = lo + ((hi - lo) * g) / 4, yy = y(v);
      svg.appendChild(S("line", { x1: m.l, x2: W - m.r, y1: yy, y2: yy, stroke: "var(--grid)", "stroke-width": 1 }));
      const t = S("text", { x: m.l - 8, y: yy + 4, "text-anchor": "end" }); t.textContent = Math.round(v).toLocaleString("en-IN"); svg.appendChild(t);
    }
    for (let g = 0; g < 5; g++) {
      const i = Math.round((g / 4) * (n - 1));
      const t = S("text", { x: x(i), y: H - 6, "text-anchor": g === 0 ? "start" : g === 4 ? "end" : "middle" });
      t.textContent = h.dates[i]; svg.appendChild(t);
    }
    // Bollinger band
    const up = [], dn = [];
    for (let i = 0; i < n; i++) if (h.bb_upper[i] != null && h.bb_lower[i] != null) { up.push([x(i), y(h.bb_upper[i])]); dn.push([x(i), y(h.bb_lower[i])]); }
    if (up.length > 1) svg.appendChild(S("polygon", { points: up.concat(dn.reverse()).map((q) => q[0].toFixed(1) + "," + q[1].toFixed(1)).join(" "), fill: "var(--band)" }));

    const line = (key, color, w) => {
      let d = "", pen = false;
      for (let i = 0; i < n; i++) {
        const v = h[key][i];
        if (v == null) { pen = false; continue; }
        d += (pen ? "L" : "M") + x(i).toFixed(1) + " " + y(v).toFixed(1) + " "; pen = true;
      }
      svg.appendChild(S("path", { d: d, fill: "none", stroke: color, "stroke-width": w, "stroke-linejoin": "round", "stroke-linecap": "round" }));
    };
    line("sma50", "var(--series-3)", 1.6);
    line("sma20", "var(--series-2)", 1.6);
    line("close", "var(--series-1)", 2);

    // latest observed bar (2px surface ring)
    svg.appendChild(S("circle", { cx: x(n - 1), cy: y(h.close[n - 1]), r: 4.5, fill: "var(--series-1)", stroke: "var(--surface)", "stroke-width": 2 }));

    // legend (line keys mirror the marks)
    const lg = $("legend"); clear(lg);
    [["Close (actual)", "var(--series-1)"], ["SMA 20", "var(--series-2)"], ["SMA 50", "var(--series-3)"]].forEach(([name, c]) => {
      const s = el("span"); const i = el("i"); i.style.borderTopColor = c; s.appendChild(i); s.appendChild(document.createTextNode(name)); lg.appendChild(s);
    });
    const sb = el("span"); sb.appendChild(el("i", { class: "band" })); sb.appendChild(document.createTextNode("Bollinger band (20, 2σ)")); lg.appendChild(sb);

    // crosshair + one tooltip with every series
    const cross = S("line", { y1: m.t, y2: H - m.b, stroke: "var(--text-3)", "stroke-width": 1, "stroke-dasharray": "3 3", visibility: "hidden" });
    svg.appendChild(cross);
    const hit = S("rect", { x: m.l, y: m.t, width: W - m.l - m.r, height: H - m.t - m.b, fill: "transparent" });
    svg.appendChild(hit);
    const tip = $("tip");
    const showAt = (clientX) => {
      const rect = svg.getBoundingClientRect();
      const px = ((clientX - rect.left) / rect.width) * W;
      const i = Math.max(0, Math.min(n - 1, Math.round(((px - m.l) / (W - m.l - m.r)) * (n - 1))));
      cross.setAttribute("x1", x(i)); cross.setAttribute("x2", x(i)); cross.setAttribute("visibility", "visible");
      clear(tip);
      tip.appendChild(el("div", { class: "d" }, h.dates[i]));
      [["Close", "close", "var(--series-1)"], ["SMA 20", "sma20", "var(--series-2)"], ["SMA 50", "sma50", "var(--series-3)"],
       ["Band high", "bb_upper", "var(--text-3)"], ["Band low", "bb_lower", "var(--text-3)"]].forEach(([nm, key, c]) => {
        const row = el("div", { class: "r" });
        const left = el("span"); const k = el("span", { class: "k" }); k.style.borderTopColor = c; left.appendChild(k); left.appendChild(document.createTextNode(nm));
        row.appendChild(left); row.appendChild(el("b", null, h[key][i] == null ? "n/a" : inr(h[key][i])));
        tip.appendChild(row);
      });
      tip.hidden = false;
      const wrap = $("chartWrap").getBoundingClientRect();
      const left = Math.min(Math.max(0, (x(i) / W) * rect.width + 12), wrap.width - tip.offsetWidth - 4);
      tip.style.left = left + "px"; tip.style.top = "8px";
    };
    hit.addEventListener("pointermove", (e) => showAt(e.clientX));
    hit.addEventListener("pointerleave", () => { cross.setAttribute("visibility", "hidden"); tip.hidden = true; });
  }

  $("toggleTable").addEventListener("click", () => {
    const tw = $("tableWrap"), showing = !tw.hidden;
    if (showing) { tw.hidden = true; $("chartWrap").hidden = false; setText("toggleTable", "Show table"); return; }
    if (!lastHistory) return;
    clear(tw);
    const t = el("table", { class: "data" });
    const head = el("tr"); ["Date", "Close", "SMA 20", "SMA 50", "Band low", "Band high"].forEach((c) => head.appendChild(el("th", null, c))); t.appendChild(head);
    const h = lastHistory;
    for (let i = h.dates.length - 1; i >= Math.max(0, h.dates.length - 40); i--) {
      const tr = el("tr");
      tr.appendChild(el("td", null, h.dates[i]));
      ["close", "sma20", "sma50", "bb_lower", "bb_upper"].forEach((k) => tr.appendChild(el("td", null, h[k][i] == null ? "n/a" : inr(h[k][i]))));
      t.appendChild(tr);
    }
    tw.appendChild(t); tw.hidden = false; $("chartWrap").hidden = true; setText("toggleTable", "Show chart");
  });

  init();
})();
