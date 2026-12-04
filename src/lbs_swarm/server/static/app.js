const COLORS = ["#0f172a", "#38bdf8", "#f43f5e", "#22c55e", "#f59e0b", "#a855f7"];
const AGENT_COLORS = ["#38bdf8", "#60a5fa", "#a78bfa", "#34d399", "#fbbf24", "#fb7185"];
const AGENT_COLORS_4 = ["#38bdf8", "#a78bfa", "#34d399", "#fb7185"];

const state = {
  tab: "mini_arc",
  maskAgentId: null,
  modelsMeta: null,
  fullResult: null,
  maskedResult: null,
  activeStepIdx: 0,
  playTimer: null,
};

const $ = (id) => document.getElementById(id);

async function fetchModels() {
  const res = await fetch("/v1/swarm/models");
  const data = await res.json();
  state.modelsMeta = data.models;
  $("device-pill").textContent = `Device: ${data.device.toUpperCase()}`;
  updateCkptPill(data.models);
  return data;
}

function updateCkptPill(modelsMeta) {
  const key = state.tab === "benchmarks" ? "mini_arc" : state.tab;
  const m = modelsMeta && modelsMeta[key];
  if (!m) return;
  const tag = m.dynamic_routing ? "v3.0 Dynamic" : "v2.2";
  $("ckpt-pill").textContent = `${m.checkpoint} · ${(m.num_params / 1000).toFixed(0)}K params (d=${m.d_model}, ${tag})`;
  rebuildFaultButtons(m.agents || ["Explorer", "Formalizer", "Spatialist", "Critic"]);
}

function rebuildFaultButtons(agentNames) {
  const wrap = $("fault-buttons");
  wrap.innerHTML = "";
  const allBtn = document.createElement("button");
  allBtn.className = `fault-btn ${state.maskAgentId === null ? "active" : ""}`;
  allBtn.dataset.agent = "";
  allBtn.textContent = `All ${agentNames.length} Active`;
  wrap.appendChild(allBtn);

  agentNames.forEach((name, idx) => {
    const b = document.createElement("button");
    b.className = `fault-btn ${state.maskAgentId === idx ? "active" : ""}`;
    b.dataset.agent = String(idx);
    b.textContent = `Silence ${name}`;
    wrap.appendChild(b);
  });

  wrap.querySelectorAll(".fault-btn").forEach((btn) => {
    btn.addEventListener("click", async () => {
      wrap.querySelectorAll(".fault-btn").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      state.maskAgentId = btn.dataset.agent === "" ? null : parseInt(btn.dataset.agent, 10);
      await runDeliberation();
    });
  });

  // Update chart legend to match 4-agent or 6-agent palette
  const palette = agentNames.length === 4 ? AGENT_COLORS_4 : AGENT_COLORS;
  $("agent-legend").innerHTML = agentNames
    .map((n, i) => `<span class="leg"><i style="background:${palette[i % palette.length]}"></i>${n}</span>`)
    .join("");
}

function renderPixelGrid(grid, sizeClass = "lg", gtGrid = null, prevGrid = null) {
  const wrap = document.createElement("div");
  wrap.className = `pixel-grid ${sizeClass}`;
  for (let r = 0; r < grid.length; r++) {
    for (let c = 0; c < grid[r].length; c++) {
      const cell = document.createElement("div");
      const val = grid[r][c];
      cell.className = "cell";
      cell.style.background = COLORS[val % COLORS.length];
      if (gtGrid && gtGrid[r][c] !== val) cell.classList.add("wrong");
      if (prevGrid && prevGrid[r][c] !== val) cell.classList.add("changed");
      cell.title = `(${r},${c}) = ${val}`;
      wrap.appendChild(cell);
    }
  }
  return wrap;
}

function getDisplayedResult() {
  return state.maskedResult || state.fullResult;
}

function renderCurrentStep() {
  const res = getDisplayedResult();
  if (!res || !res.trace || res.trace.length === 0) return;

  const idx = Math.min(state.activeStepIdx, res.trace.length - 1);
  const snap = res.trace[idx];
  const prevSnap = idx > 0 ? res.trace[idx - 1] : null;
  $("step-indicator").textContent = `Step ${snap.step} / ${res.trace.length}`;
  $("step-scrubber").max = res.trace.length - 1;
  $("step-scrubber").value = idx;

  if (res.task === "mini_arc") {
    renderMiniARCStage(res, snap, prevSnap);
    $("router-block").classList.add("hidden");
  } else if (res.task === "logic") {
    renderLogicStage(res, snap);
    $("router-block").classList.add("hidden");
  } else {
    renderCodeBugStage(res, snap);
    renderRouterPanel(res);
  }
  renderBidChart(res.trace, idx);
  renderConvChart(res.trace, idx);
  renderCounterfactualSummary();
}

function renderMiniARCStage(res, snap, prevSnap) {
  $("mini-arc-stage").classList.remove("hidden");
  $("logic-stage").classList.add("hidden");
  $("code-bug-stage").classList.add("hidden");
  $("stage-title").textContent = `Mini-ARC 6×6 Blackboard Evolution — Rules: ${res.rules.join(" → ")}`;

  const badges = $("stage-badges");
  badges.innerHTML = "";
  const accPct = (res.cell_acc * 100).toFixed(1);
  badges.innerHTML += `<span class="badge ${res.cell_acc >= 0.85 ? "good" : "warn"}">Cell Acc: ${accPct}%</span>`;
  badges.innerHTML += `<span class="badge ${res.exact_match ? "good" : ""}">Exact Match: ${res.exact_match ? "YES ✓" : "NO"}</span>`;
  if (res.masked_agent) {
    badges.innerHTML += `<span class="badge bad">Silenced: ${res.masked_agent}</span>`;
  }

  const root = $("mini-arc-stage");
  root.innerHTML = "";

  const demoTitle = document.createElement("div");
  demoTitle.className = "arc-section-title";
  demoTitle.textContent = "In-Context Demonstration Pairs";
  root.appendChild(demoTitle);

  const demosRow = document.createElement("div");
  demosRow.className = "arc-demos-row";
  res.demos.forEach((d, i) => {
    const pair = document.createElement("div");
    pair.className = "arc-pair";
    pair.appendChild(renderPixelGrid(d.input, "sm"));
    const arr = document.createElement("span");
    arr.className = "arc-arrow";
    arr.textContent = "→";
    pair.appendChild(arr);
    pair.appendChild(renderPixelGrid(d.output, "sm"));
    demosRow.appendChild(pair);
  });
  root.appendChild(demosRow);

  const qTitle = document.createElement("div");
  qTitle.className = "arc-section-title";
  qTitle.textContent = "Query Input · Swarm Blackboard Prediction (Red Outline = Diff vs GT, Gold Glow = Updated This Step) · Ground Truth";
  root.appendChild(qTitle);

  const qRow = document.createElement("div");
  qRow.className = "arc-query-row";

  const addBox = (label, gridEl) => {
    const box = document.createElement("div");
    box.className = "arc-box";
    const lbl = document.createElement("div");
    lbl.className = "arc-box-label";
    lbl.textContent = label;
    box.appendChild(gridEl);
    box.appendChild(lbl);
    qRow.appendChild(box);
  };

  addBox("Query Input", renderPixelGrid(res.query_input, "lg"));
  addBox(
    `Blackboard Step ${snap.step}`,
    renderPixelGrid(
      snap.intermediate_prediction,
      "lg",
      res.ground_truth,
      prevSnap ? prevSnap.intermediate_prediction : null
    )
  );
  if (state.maskedResult && state.fullResult) {
    const fullSnap = state.fullResult.trace[Math.min(state.activeStepIdx, state.fullResult.trace.length - 1)];
    addBox("Baseline (All 4 Active)", renderPixelGrid(fullSnap.intermediate_prediction, "lg", res.ground_truth));
  }
  addBox("Ground Truth", renderPixelGrid(res.ground_truth, "lg"));
  root.appendChild(qRow);
}

function renderLogicStage(res, snap) {
  $("mini-arc-stage").classList.add("hidden");
  $("logic-stage").classList.remove("hidden");
  $("code-bug-stage").classList.add("hidden");
  $("stage-title").textContent = `Multi-Hop Logic Deliberation — Hop Depth: ${res.hop_depth}`;

  const badges = $("stage-badges");
  badges.innerHTML = "";
  badges.innerHTML += `<span class="badge">Ground Truth: ${res.ground_truth}</span>`;
  badges.innerHTML += `<span class="badge ${res.is_correct ? "good" : "bad"}">Pred: ${res.final_prediction.label} ${res.is_correct ? "✓" : "✗"}</span>`;
  if (res.masked_agent) {
    badges.innerHTML += `<span class="badge bad">Silenced: ${res.masked_agent}</span>`;
  }

  const root = $("logic-stage");
  root.innerHTML = "";

  const rTitle = document.createElement("div");
  rTitle.className = "arc-section-title";
  rTitle.textContent = "Shuffled Symbolic Rules & Query";
  root.appendChild(rTitle);

  const rulesWrap = document.createElement("div");
  rulesWrap.className = "rules-wrap";
  res.rules_readable.forEach((r) => {
    const chip = document.createElement("span");
    chip.className = `rule-chip ${r.type}`;
    chip.textContent = r.text;
    rulesWrap.appendChild(chip);
  });
  root.appendChild(rulesWrap);

  const pTitle = document.createElement("div");
  pTitle.className = "arc-section-title";
  pTitle.textContent = `Blackboard Truth Distribution at Step ${snap.step}`;
  root.appendChild(pTitle);

  const probPanel = document.createElement("div");
  probPanel.className = "prob-panel";
  const probs = snap.intermediate_prediction.probs;
  const barColors = { FALSE: "#f59e0b", TRUE: "#34d399", CONTRADICTION: "#fb7185" };

  ["FALSE", "TRUE", "CONTRADICTION"].forEach((lbl) => {
    const p = probs[lbl] || 0;
    const row = document.createElement("div");
    row.className = "prob-row";
    row.innerHTML = `
      <span>${lbl}${lbl === res.ground_truth ? " ★" : ""}</span>
      <div class="prob-track"><div class="prob-fill" style="width:${(p * 100).toFixed(1)}%;background:${barColors[lbl]}"></div></div>
      <strong>${(p * 100).toFixed(1)}%</strong>
    `;
    probPanel.appendChild(row);
  });
  root.appendChild(probPanel);
}

function renderCodeBugStage(res, snap) {
  $("mini-arc-stage").classList.add("hidden");
  $("logic-stage").classList.add("hidden");
  $("code-bug-stage").classList.remove("hidden");
  $("stage-title").textContent = `v3.0 Real Python Bug Localization — Category: ${res.bug_category}`;

  const pred = snap.intermediate_prediction;
  const stepCorrect = pred.pred_line === res.ground_truth_line;
  const badges = $("stage-badges");
  badges.innerHTML = "";
  badges.innerHTML += `<span class="badge">GT: ${res.ground_truth_label}</span>`;
  badges.innerHTML += `<span class="badge ${stepCorrect ? "good" : "bad"}">Step ${snap.step} Pred: ${pred.pred_label} ${stepCorrect ? "✓" : "✗"}</span>`;
  if (res.masked_agent) {
    badges.innerHTML += `<span class="badge bad">Silenced: ${res.masked_agent}</span>`;
  }

  const root = $("code-bug-stage");
  root.innerHTML = "";

  const tTitle = document.createElement("div");
  tTitle.className = "arc-section-title";
  tTitle.textContent = "Concrete Unit-Test Execution Traces (Real Python Interpreter)";
  root.appendChild(tTitle);

  const tcWrap = document.createElement("div");
  tcWrap.className = "test-cases-grid";
  res.test_cases.forEach((tc, i) => {
    const pill = document.createElement("div");
    pill.className = `test-pill ${tc.passed ? "pass" : "fail"}`;
    pill.textContent = `Test ${i + 1}: solve(${tc.x}, ${tc.y}) → got ${tc.actual} (exp ${tc.expected}) ${tc.passed ? "✓" : "✗"}`;
    tcWrap.appendChild(pill);
  });
  root.appendChild(tcWrap);

  const cTitle = document.createElement("div");
  cTitle.className = "arc-section-title";
  cTitle.textContent = "Executable Python Source (Blue = Correct Localization, Green = GT Line, Red = False Localization)";
  root.appendChild(cTitle);

  const ed = document.createElement("div");
  ed.className = "code-editor";
  ed.innerHTML = `
    <div class="code-line hdr"><span class="ln-num"></span><span>def solve(x, y):</span><span class="ln-prob">Prob</span></div>
    <div class="code-line hdr"><span class="ln-num"></span><span>    a, b, res = 0, 0, 0</span><span class="ln-prob"></span></div>
  `;

  res.code_lines.forEach((lineStr, idx) => {
    const p = pred.line_probs[idx] || 0;
    const isGt = idx === res.ground_truth_line;
    const isPred = idx === pred.pred_line;
    let cls = "code-line";
    if (isGt && isPred) cls += " pred-hit";
    else if (isGt) cls += " gt-line";
    else if (isPred) cls += " pred-wrong";
    const row = document.createElement("div");
    row.className = cls;
    row.innerHTML = `
      <span class="ln-num">L${idx}</span>
      <span>    ${lineStr}${isGt ? "  # ← GT BUG" : ""}</span>
      <span class="ln-prob">${(p * 100).toFixed(1)}%</span>
    `;
    ed.appendChild(row);
  });

  // NO_BUG row (class 12)
  const nbProb = pred.line_probs[12] || 0;
  const isNbGt = res.ground_truth_line === 12;
  const isNbPred = pred.pred_line === 12;
  let nbCls = "code-line";
  if (isNbGt && isNbPred) nbCls += " pred-hit";
  else if (isNbGt) nbCls += " gt-line";
  else if (isNbPred) nbCls += " pred-wrong";
  const nbRow = document.createElement("div");
  nbRow.className = nbCls;
  nbRow.innerHTML = `
    <span class="ln-num">OK</span>
    <span># [NO_BUG — All tests pass]</span>
    <span class="ln-prob">${(nbProb * 100).toFixed(1)}%</span>
  `;
  ed.appendChild(nbRow);
  root.appendChild(ed);
}

function renderRouterPanel(res) {
  const block = $("router-block");
  if (!res.router_probs || Object.keys(res.router_probs).length === 0) {
    block.classList.add("hidden");
    return;
  }
  block.classList.remove("hidden");
  const activeSet = new Set(res.active_team || []);
  $("router-badges").innerHTML = Object.entries(res.router_probs)
    .map(([name, prob]) => {
      const active = activeSet.has(name);
      return `<div class="router-chip ${active ? "active" : "benched"}"><span>${active ? "● " : "○ "}${name}</span><strong>${(prob * 100).toFixed(1)}%</strong></div>`;
    })
    .join("");
}

function renderBidChart(trace, activeIdx) {
  const svg = $("bid-chart");
  const W = 420, H = 175, padL = 34, padR = 16, padT = 14, padB = 26;
  const plotW = W - padL - padR, plotH = H - padT - padB;
  const n = trace.length;
  let html = "";

  [0, 0.25, 0.5, 0.75, 1.0].forEach((v) => {
    const y = padT + plotH * (1 - v);
    html += `<line x1="${padL}" y1="${y}" x2="${W - padR}" y2="${y}" stroke="#1e293b" stroke-width="1"/>`;
    html += `<text x="${padL - 6}" y="${y + 4}" text-anchor="end" fill="#64748b" font-size="10">${(v * 100).toFixed(0)}%</text>`;
  });

  const xOf = (i) => padL + (n === 1 ? plotW / 2 : (i / (n - 1)) * plotW);
  const activeX = xOf(activeIdx);
  html += `<line x1="${activeX}" y1="${padT}" x2="${activeX}" y2="${H - padB}" stroke="#fbbf24" stroke-dasharray="3 3" stroke-width="1.5"/>`;

  const kAgents = trace[0].bid_weights.length;
  const palette = kAgents === 4 ? AGENT_COLORS_4 : AGENT_COLORS;
  for (let a = 0; a < kAgents; a++) {
    const col = palette[a % palette.length];
    const pts = trace.map((s, i) => `${xOf(i)},${padT + plotH * (1 - s.bid_weights[a])}`).join(" ");
    html += `<polyline fill="none" stroke="${col}" stroke-width="2.4" points="${pts}"/>`;
    trace.forEach((s, i) => {
      const cx = xOf(i), cy = padT + plotH * (1 - s.bid_weights[a]);
      html += `<circle cx="${cx}" cy="${cy}" r="${i === activeIdx ? 4.5 : 2.8}" fill="${col}"/>`;
    });
  }

  trace.forEach((s, i) => {
    html += `<text x="${xOf(i)}" y="${H - 8}" text-anchor="middle" fill="#94a3b8" font-size="10">T=${s.step}</text>`;
  });
  svg.innerHTML = html;
}

function renderConvChart(trace, activeIdx) {
  const svg = $("conv-chart");
  const W = 420, H = 140, padL = 38, padR = 16, padT = 14, padB = 24;
  const plotW = W - padL - padR, plotH = H - padT - padB;
  const n = trace.length;
  const maxConv = Math.max(0.25, ...trace.map((s) => s.convergence_delta));
  const xOf = (i) => padL + (n === 1 ? plotW / 2 : (i / (n - 1)) * plotW);

  let html = "";
  [0, 0.5, 1.0].forEach((frac) => {
    const y = padT + plotH * (1 - frac);
    html += `<line x1="${padL}" y1="${y}" x2="${W - padR}" y2="${y}" stroke="#1e293b" stroke-width="1"/>`;
    html += `<text x="${padL - 6}" y="${y + 4}" text-anchor="end" fill="#64748b" font-size="10">${(maxConv * frac).toFixed(2)}</text>`;
  });

  const convPts = trace.map((s, i) => `${xOf(i)},${padT + plotH * (1 - s.convergence_delta / maxConv)}`).join(" ");
  html += `<polyline fill="none" stroke="#38bdf8" stroke-width="2.4" points="${convPts}"/>`;

  const activeX = xOf(activeIdx);
  html += `<line x1="${activeX}" y1="${padT}" x2="${activeX}" y2="${H - padB}" stroke="#fbbf24" stroke-dasharray="3 3" stroke-width="1.5"/>`;

  const snap = trace[activeIdx];
  html += `<text x="${W - padR}" y="${padT + 10}" text-anchor="end" fill="#94a3b8" font-size="10">CosSim(ΔBᵢ, ΔBⱼ) = ${snap.mean_pairwise_cos_sim.toFixed(3)}</text>`;
  trace.forEach((s, i) => {
    html += `<text x="${xOf(i)}" y="${H - 7}" text-anchor="middle" fill="#94a3b8" font-size="10">T=${s.step}</text>`;
  });
  svg.innerHTML = html;
}

function renderCounterfactualSummary() {
  const box = $("cf-summary");
  if (!state.maskedResult || !state.fullResult) {
    box.classList.add("hidden");
    return;
  }
  box.classList.remove("hidden");
  const full = state.fullResult;
  const masked = state.maskedResult;
  if (full.task === "mini_arc") {
    const delta = ((full.cell_acc - masked.cell_acc) * 100).toFixed(1);
    box.innerHTML = `
      <strong>Counterfactual Impact of Silencing ${masked.masked_agent}:</strong><br/>
      All Active: <strong>${(full.cell_acc * 100).toFixed(1)}%</strong> cell acc →
      Without ${masked.masked_agent}: <strong>${(masked.cell_acc * 100).toFixed(1)}%</strong>
      (Marginal Utility Δ = <strong>${delta >= 0 ? "+" : ""}${delta}%</strong>)
    `;
  } else if (full.task === "logic") {
    const pFull = full.final_prediction.probs[full.ground_truth] || 0;
    const pMask = masked.final_prediction.probs[full.ground_truth] || 0;
    const delta = ((pFull - pMask) * 100).toFixed(1);
    box.innerHTML = `
      <strong>Counterfactual Impact of Silencing ${masked.masked_agent}:</strong><br/>
      All Active: <strong>${full.final_prediction.label}</strong> (GT prob ${(pFull * 100).toFixed(1)}%) →
      Without ${masked.masked_agent}: <strong>${masked.final_prediction.label}</strong> (GT prob ${(pMask * 100).toFixed(1)}%, Δ = <strong>${delta >= 0 ? "+" : ""}${delta}%</strong>)
    `;
  } else {
    const pFull = full.final_prediction.line_probs[full.ground_truth_line] || 0;
    const pMask = masked.final_prediction.line_probs[full.ground_truth_line] || 0;
    const delta = ((pFull - pMask) * 100).toFixed(1);
    box.innerHTML = `
      <strong>Counterfactual Impact of Silencing ${masked.masked_agent}:</strong><br/>
      Full Dynamic Team: <strong>${full.final_prediction.pred_label}</strong> (GT prob ${(pFull * 100).toFixed(1)}%) →
      Without ${masked.masked_agent}: <strong>${masked.final_prediction.pred_label}</strong> (GT prob ${(pMask * 100).toFixed(1)}%, Δ = <strong>${delta >= 0 ? "+" : ""}${delta}%</strong>)
    `;
  }
}

async function runDeliberation() {
  stopPlayback();
  const numSteps = parseInt($("steps-slider").value, 10);
  const seed = parseInt($("seed-input").value, 10) || 42;
  const earlyStop = $("early-stop-chk").checked;

  let endpoint, payloadBase;
  if (state.tab === "mini_arc") {
    endpoint = "/v1/swarm/mini_arc/solve";
    payloadBase = {
      ood: $("arc-ood-select").value === "true",
      num_steps: numSteps,
      early_stop: earlyStop,
      seed,
    };
  } else if (state.tab === "logic") {
    endpoint = "/v1/swarm/logic/solve";
    const [minH, maxH] = $("logic-hop-select").value.split(",").map(Number);
    payloadBase = {
      min_hops: minH,
      max_hops: maxH,
      num_steps: numSteps,
      early_stop: earlyStop,
      seed,
    };
  } else {
    endpoint = "/v1/swarm/code_bug/solve";
    const catVal = $("code-cat-select").value;
    payloadBase = {
      ood: $("code-ood-select").value === "true",
      category: catVal === "" ? null : catVal,
      num_steps: numSteps,
      early_stop: earlyStop,
      seed,
    };
  }

  const rFull = await fetch(endpoint, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ ...payloadBase, mask_agent_id: null }),
  });
  state.fullResult = await rFull.json();

  if (state.maskAgentId !== null) {
    const rMask = await fetch(endpoint, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ ...payloadBase, mask_agent_id: state.maskAgentId }),
    });
    state.maskedResult = await rMask.json();
  } else {
    state.maskedResult = null;
  }

  const res = getDisplayedResult();
  state.activeStepIdx = res.trace.length - 1;
  renderCurrentStep();
}

async function loadBenchmarks() {
  const res = await fetch("/v1/swarm/benchmarks");
  const data = await res.json();
  const root = $("benchmarks-content");
  const keys = Object.keys(data.reports || {});
  if (keys.length === 0) {
    root.innerHTML = "<p>No ablation JSON reports found in results/ yet.</p>";
    return;
  }
  root.innerHTML = "";
  keys.reverse().forEach((name) => {
    const rep = data.reports[name];
    const taskType = rep.config.task;
    const div = document.createElement("div");
    div.className = "bench-suite";
    const rows = rep.results
      .map((r) => {
        let idStr, oodStr, metricKey;
        if (taskType === "logic") {
          metricKey = "acc";
          idStr = `${(r.id_metrics.acc * 100).toFixed(2)}% (${r.id_metrics.loss.toFixed(3)})`;
          oodStr = `${(r.ood_metrics.acc * 100).toFixed(2)}% (${r.ood_metrics.loss.toFixed(3)})`;
        } else if (taskType === "code_bug") {
          metricKey = "top1_acc";
          idStr = `Top1 ${(r.id_metrics.top1_acc * 100).toFixed(2)}% / Top2 ${(r.id_metrics.top2_acc * 100).toFixed(1)}%`;
          oodStr = `Top1 ${(r.ood_metrics.top1_acc * 100).toFixed(2)}% / Top2 ${(r.ood_metrics.top2_acc * 100).toFixed(1)}%`;
        } else if (taskType === "ai2_arc") {
          metricKey = "acc";
          idStr = `ARC-Easy ${(r.id_metrics.acc * 100).toFixed(2)}%`;
          oodStr = `ARC-Challenge ${(r.ood_metrics.acc * 100).toFixed(2)}%`;
        } else {
          metricKey = "cell_acc";
          idStr = `${(r.id_metrics.cell_acc * 100).toFixed(2)}% / EM ${(r.id_metrics.exact_match * 100).toFixed(1)}% (${r.id_metrics.loss.toFixed(3)})`;
          oodStr = `${(r.ood_metrics.cell_acc * 100).toFixed(2)}% / EM ${(r.ood_metrics.exact_match * 100).toFixed(1)}% (${r.ood_metrics.loss.toFixed(3)})`;
        }
        const scaleStr = r.ood_scaling_curve
          ? Object.entries(r.ood_scaling_curve)
              .map(([k, v]) => `T=${k}:${((v[metricKey] ?? v.acc ?? 0) * 100).toFixed(1)}%`)
              .join(" · ")
          : "—";
        const isHighlight =
          r.model_name.startsWith("M5") ||
          r.model_name.startsWith("M4") ||
          r.model_name.startsWith("V3");
        return `
          <tr class="${isHighlight ? "highlight" : ""}">
            <td>${r.model_name}</td>
            <td>${r.num_params.toLocaleString()}</td>
            <td>${r.train_seconds.toFixed(1)}s</td>
            <td>${idStr}</td>
            <td>${oodStr}</td>
            <td>${scaleStr}</td>
          </tr>
        `;
      })
      .join("");

    div.innerHTML = `
      <h3>${name} (${rep.config.data.train_samples} train samples · ${rep.config.training.epochs} epochs · d=${rep.config.model.d_model})</h3>
      <table>
        <thead>
          <tr><th>Model</th><th>Params</th><th>Time</th><th>ID Metric (Loss)</th><th>OOD Metric (Loss)</th><th>Test-Time Scaling (OOD)</th></tr>
        </thead>
        <tbody>${rows}</tbody>
      </table>
    `;
    root.appendChild(div);
  });
}

function stopPlayback() {
  if (state.playTimer) {
    clearInterval(state.playTimer);
    state.playTimer = null;
    $("play-btn").textContent = "▶ Play Steps";
  }
}

function togglePlayback() {
  if (state.playTimer) {
    stopPlayback();
    return;
  }
  const res = getDisplayedResult();
  if (!res) return;
  state.activeStepIdx = 0;
  renderCurrentStep();
  $("play-btn").textContent = "⏸ Pause";
  state.playTimer = setInterval(() => {
    if (state.activeStepIdx < res.trace.length - 1) {
      state.activeStepIdx += 1;
      renderCurrentStep();
    } else {
      stopPlayback();
    }
  }, 650);
}

// Event Wiring
document.querySelectorAll(".tab").forEach((btn) => {
  btn.addEventListener("click", async () => {
    document.querySelectorAll(".tab").forEach((b) => b.classList.remove("active"));
    btn.classList.add("active");
    state.tab = btn.dataset.tab;
    stopPlayback();

    if (state.tab === "benchmarks") {
      $("workspace-view").classList.add("hidden");
      $("benchmarks-view").classList.remove("hidden");
      await loadBenchmarks();
    } else {
      $("benchmarks-view").classList.add("hidden");
      $("workspace-view").classList.remove("hidden");
      $("arc-ood-group").classList.toggle("hidden", state.tab !== "mini_arc");
      $("logic-hop-group").classList.toggle("hidden", state.tab !== "logic");
      $("code-cat-group").classList.toggle("hidden", state.tab !== "code_bug");
      state.maskAgentId = null;
      const meta = await fetchModels();
      updateCkptPill(meta.models);
      await runDeliberation();
    }
  });
});

$("steps-slider").addEventListener("input", (e) => {
  $("steps-val").textContent = e.target.value;
});
$("step-scrubber").addEventListener("input", (e) => {
  stopPlayback();
  state.activeStepIdx = parseInt(e.target.value, 10);
  renderCurrentStep();
});
$("play-btn").addEventListener("click", togglePlayback);
$("run-btn").addEventListener("click", runDeliberation);
$("rand-seed-btn").addEventListener("click", () => {
  $("seed-input").value = Math.floor(Math.random() * 10000);
  runDeliberation();
});
$("reload-btn").addEventListener("click", async () => {
  const res = await fetch("/v1/swarm/reload", { method: "POST" });
  const data = await res.json();
  updateCkptPill(data.models);
  await runDeliberation();
});
$("refresh-bench-btn").addEventListener("click", loadBenchmarks);

// Init
(async () => {
  await fetchModels();
  await runDeliberation();
})();
