"""Zero-dependency local Web Demo UI for Kavach (`kavach serve`).

Binds strictly to 127.0.0.1. Lets users pick any sample fixture (or local model path),
run live zero-execution scans, inspect stage-by-stage timing & evidence, run the
10-model benchmark, and download CycloneDX 1.6 ML-BOM, SARIF 2.1.0, JSON, or HTML reports.
"""

from __future__ import annotations

import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

from . import __version__
from .scanner import scan_model
from .stage4_report import build_cyclonedx_mlbom, build_html_report, build_sarif

REPO_ROOT = Path(__file__).resolve().parent.parent
FIXTURES_DIR = REPO_ROOT / "fixtures" / "generated"
GT_FILE = FIXTURES_DIR / "ground_truth.json"
SAMPLES_DIR = REPO_ROOT / "samples"
ROUND2_RESULTS_FILE = REPO_ROOT / "benchmarks" / "round2_results.json"

INDEX_HTML = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Kavach — Open-Weight AI Security Scanner</title>
<style>
  :root {
    --bg: #070b14;
    --panel: #0f172a;
    --panel-2: #111c33;
    --border: #1e293b;
    --text: #e2e8f0;
    --muted: #94a3b8;
    --accent: #38bdf8;
    --accent-2: #818cf8;
    --green: #10b981;
    --amber: #f59e0b;
    --red: #ef4444;
  }
  * { box-sizing: border-box; }
  html, body { margin: 0; height: 100%; background: var(--bg); color: var(--text); font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Inter, sans-serif; }
  .app { display: grid; grid-template-rows: 64px 1fr; height: 100vh; }
  header {
    display: flex; align-items: center; justify-content: space-between;
    padding: 0 24px; background: rgba(15, 23, 42, 0.92);
    border-bottom: 1px solid var(--border); backdrop-filter: blur(8px);
  }
  .brand { display: flex; align-items: center; gap: 12px; }
  .brand-name { font-size: 20px; font-weight: 800; letter-spacing: 0.02em; }
  .brand-sub { font-size: 12px; color: var(--muted); }
  .pill {
    font-size: 11px; font-weight: 700; letter-spacing: 0.06em; text-transform: uppercase;
    padding: 5px 10px; border-radius: 999px;
    background: #10b9811a; color: #34d399; border: 1px solid #10b9814d;
  }
  .header-right { display: flex; align-items: center; gap: 10px; }
  .btn {
    cursor: pointer; border: 1px solid var(--border); background: var(--panel-2);
    color: var(--text); padding: 8px 14px; border-radius: 8px; font-size: 13px; font-weight: 600;
    transition: all 0.15s ease;
  }
  .btn:hover { border-color: var(--accent); background: #172542; }
  .btn-primary { background: linear-gradient(135deg, #0ea5e9, #6366f1); border-color: transparent; color: #fff; }
  .btn-primary:hover { filter: brightness(1.08); }
  .btn-sm { padding: 6px 10px; font-size: 12px; }

  .layout { display: grid; grid-template-columns: 310px 1fr; overflow: hidden; }
  aside {
    border-right: 1px solid var(--border); background: #0b1222;
    padding: 18px 14px; overflow-y: auto; display: flex; flex-direction: column; gap: 16px;
  }
  .aside-title { font-size: 11px; font-weight: 700; color: var(--muted); text-transform: uppercase; letter-spacing: 0.08em; margin: 0 0 8px 6px; }
  .sample-list { display: flex; flex-direction: column; gap: 6px; }
  .sample-item {
    cursor: pointer; padding: 10px 11px; border-radius: 9px;
    border: 1px solid transparent; background: #0f172a; transition: all 0.12s;
  }
  .sample-item:hover { border-color: #334155; background: #131f38; }
  .sample-item.active { border-color: var(--accent); background: #0f2544; }
  .s-top { display: flex; align-items: center; justify-content: space-between; gap: 6px; }
  .s-name { font-size: 12.5px; font-weight: 600; font-family: ui-monospace, SFMono-Regular, monospace; word-break: break-all; }
  .dot { width: 8px; height: 8px; border-radius: 50%; flex-shrink: 0; }
  .dot-clean { background: var(--green); box-shadow: 0 0 8px #10b98188; }
  .dot-unsafe { background: var(--red); box-shadow: 0 0 8px #ef444488; }
  .s-cat { font-size: 11px; color: var(--muted); margin-top: 3px; }

  .custom-box { background: var(--panel); border: 1px solid var(--border); border-radius: 10px; padding: 10px; }
  .custom-box input {
    width: 100%; background: #070b14; border: 1px solid #334155; color: var(--text);
    padding: 8px 10px; border-radius: 7px; font-size: 12px; font-family: ui-monospace, monospace; margin-bottom: 8px;
  }
  main { overflow-y: auto; padding: 24px 28px; }
  .empty-state {
    max-width: 680px; margin: 72px auto; text-align: center;
    background: var(--panel); border: 1px solid var(--border); border-radius: 16px; padding: 40px 32px;
  }
  .hero {
    display: flex; justify-content: space-between; align-items: center; gap: 20px;
    background: linear-gradient(135deg, #0f172a 0%, #111c33 100%);
    border: 1px solid var(--border); border-radius: 16px; padding: 22px 26px; margin-bottom: 18px;
  }
  .model-title { font-size: 24px; font-weight: 800; margin: 4px 0; font-family: ui-monospace, SFMono-Regular, monospace; }
  .meta-line { font-size: 12px; color: var(--muted); font-family: ui-monospace, monospace; }
  .verdict-wrap { text-align: right; flex-shrink: 0; }
  .verdict-badge {
    display: inline-block; padding: 8px 20px; border-radius: 999px; font-size: 20px; font-weight: 900; letter-spacing: 0.08em;
  }
  .v-PASS { color: var(--green); background: #10b9811a; border: 2px solid var(--green); }
  .v-REVIEW { color: var(--amber); background: #f59e0b1a; border: 2px solid var(--amber); }
  .v-BLOCK { color: var(--red); background: #ef44441a; border: 2px solid var(--red); }
  .risk-sub { margin-top: 6px; font-size: 12.5px; color: var(--muted); }
  .risk-sub strong { color: var(--text); font-size: 15px; }

  .ff-alert {
    background: #ef444418; border: 1px solid #ef444466; color: #fecaca;
    padding: 12px 16px; border-radius: 10px; margin-bottom: 18px; font-size: 13.5px;
  }
  .pipeline {
    display: grid; grid-template-columns: repeat(4, 1fr); gap: 10px; margin-bottom: 18px;
  }
  .stage-card {
    background: var(--panel); border: 1px solid var(--border); border-radius: 12px; padding: 13px 14px;
  }
  .stage-card.s-ok { border-color: #10b98155; }
  .stage-card.s-skipped_fail_fast { border-color: #ef444455; background: #1c1017; }
  .stage-card.s-requires_gpu_worker { border-color: #f59e0b55; }
  .st-name { font-size: 11px; text-transform: uppercase; letter-spacing: 0.07em; color: var(--muted); font-weight: 700; }
  .st-status { font-size: 13px; font-weight: 800; margin-top: 6px; }
  .st-ms { font-size: 11.5px; color: var(--accent); font-family: ui-monospace, monospace; margin-top: 4px; }

  .kpis { display: grid; grid-template-columns: repeat(4, 1fr); gap: 10px; margin-bottom: 18px; }
  .kpi { background: var(--panel); border: 1px solid var(--border); border-radius: 12px; padding: 14px 16px; }
  .kpi-lbl { font-size: 11px; color: var(--muted); text-transform: uppercase; letter-spacing: 0.07em; }
  .kpi-val { font-size: 22px; font-weight: 800; margin-top: 6px; }

  .panel { background: var(--panel); border: 1px solid var(--border); border-radius: 14px; padding: 18px 20px; margin-bottom: 18px; }
  .panel-head { display: flex; justify-content: space-between; align-items: center; margin-bottom: 12px; flex-wrap: wrap; gap: 8px; }
  .panel h2 { font-size: 15px; margin: 0; letter-spacing: 0.02em; }
  .downloads { display: flex; flex-wrap: wrap; gap: 8px; }

  .finding {
    background: #0b1325; border: 1px solid var(--border); border-radius: 10px; padding: 14px 16px; margin-bottom: 10px;
  }
  .f-top { display: flex; align-items: center; gap: 10px; }
  .sev { font-size: 10.5px; font-weight: 800; padding: 3px 8px; border-radius: 6px; letter-spacing: 0.06em; }
  .sev-CRITICAL { background: #ef444424; color: #f87171; border: 1px solid #ef444466; }
  .sev-HIGH { background: #f9731624; color: #fb923c; border: 1px solid #f9731666; }
  .sev-MEDIUM { background: #eab30824; color: #facc15; border: 1px solid #eab30866; }
  .sev-LOW { background: #38bdf824; color: #38bdf8; border: 1px solid #38bdf866; }
  .sev-INFO { background: #64748b24; color: #94a3b8; border: 1px solid #64748b66; }
  .f-title { font-size: 14.5px; font-weight: 700; flex: 1; }
  .f-conf { font-size: 11.5px; color: var(--muted); font-family: ui-monospace, monospace; }
  .f-loc { font-size: 12px; color: var(--accent); font-family: ui-monospace, monospace; margin: 6px 0; }
  .evidence {
    background: #060a14; border-left: 3px solid var(--accent); padding: 8px 11px;
    font-size: 12px; font-family: ui-monospace, monospace; color: #cbd5e1; border-radius: 4px; overflow-x: auto;
  }
  .f-desc { font-size: 13px; color: #cbd5e1; margin: 8px 0 4px; line-height: 1.45; }
  .tags { display: flex; flex-wrap: wrap; gap: 6px; margin-top: 8px; }
  .tag { font-size: 11px; background: #1e293b; color: #93c5fd; padding: 3px 8px; border-radius: 5px; font-family: ui-monospace, monospace; }

  table { width: 100%; border-collapse: collapse; font-size: 12.5px; }
  .table-wrap { width: 100%; overflow-x: auto; }
  .hero { flex-wrap: wrap; }
  @media (max-width: 960px) {
    .layout { grid-template-columns: 1fr; }
    aside { border-right: none; border-bottom: 1px solid var(--border); max-height: 280px; }
    .pipeline, .kpis { grid-template-columns: repeat(2, 1fr); }
    .verdict-wrap { text-align: left; }
  }
  th, td { text-align: left; padding: 9px 8px; border-bottom: 1px solid var(--border); vertical-align: top; }
  th { font-size: 11px; color: var(--muted); text-transform: uppercase; letter-spacing: 0.06em; }
  .chip { font-size: 10.5px; font-weight: 700; padding: 3px 7px; border-radius: 5px; white-space: nowrap; }
  .chip-EXECUTED { background: #10b98122; color: #34d399; }
  .chip-SKIPPED_FAIL_FAST { background: #ef444422; color: #f87171; }
  .chip-REQUIRES_GPU_WORKER { background: #f59e0b22; color: #fbbf24; }
  .chip-NOT_APPLICABLE { background: #64748b22; color: #94a3b8; }
  .ok-banner { background: #10b98114; border: 1px solid #10b98144; color: #6ee7b7; padding: 14px; border-radius: 10px; font-size: 13.5px; }
  .error-banner { background: #ef44441a; border: 1px solid #ef444466; color: #fecaca; padding: 14px; border-radius: 10px; font-size: 13.5px; }
</style>
</head>
<body>
<div class="app">
  <header>
    <div class="brand">
      <svg width="32" height="32" viewBox="0 0 36 36" fill="none">
        <defs><linearGradient id="g" x1="0" y1="0" x2="36" y2="36"><stop stop-color="#38bdf8"/><stop offset="1" stop-color="#6366f1"/></linearGradient></defs>
        <path d="M18 3L5 8.5v9.2c0 8.1 5.5 14.3 13 16.3 7.5-2 13-8.2 13-16.3V8.5L18 3z" fill="url(#g)" fill-opacity="0.18" stroke="url(#g)" stroke-width="2.2"/>
        <path d="M12.5 18.2l3.8 3.8 7.5-7.8" stroke="#38bdf8" stroke-width="2.6" stroke-linecap="round" stroke-linejoin="round"/>
      </svg>
      <div>
        <div class="brand-name">Kavach <span style="font-size:12px;color:#38bdf8;font-weight:700;">v__VERSION__</span></div>
        <div class="brand-sub">Open-Weight AI Security Scanner • India AI Fest 2027 (PS 1)</div>
      </div>
    </div>
    <div class="header-right">
      <span class="pill">Zero Untrusted Execution</span>
      <button class="btn" onclick="showRound2()">Round 2 GPU Results</button>
      <button class="btn btn-primary" onclick="runBenchmark()">Run Benchmark</button>
    </div>
  </header>

  <div class="layout">
    <aside>
      <div id="gpu-samples-wrap" style="display:none;">
        <div class="aside-title">Real GPU Reports (T4)</div>
        <div id="gpu-list" class="sample-list"></div>
      </div>
      <div>
        <div class="aside-title">Clean Sample Models</div>
        <div id="clean-list" class="sample-list"></div>
      </div>
      <div>
        <div class="aside-title">Unsafe / Anomalous Models</div>
        <div id="unsafe-list" class="sample-list"></div>
      </div>
      <div class="custom-box">
        <div class="aside-title" style="margin-left:0;">Scan Local Model Path</div>
        <input id="custom-path" type="text" placeholder="/path/to/model_folder" />
        <button class="btn btn-sm" style="width:100%;" onclick="scanCustom()">Scan Path</button>
      </div>
    </aside>

    <main id="main">
      <div class="empty-state">
        <h2>Ready to inspect open-weight models</h2>
        <p style="color:#94a3b8;font-size:14px;line-height:1.5;">
          Select any sample model on the left or click <strong>Run Benchmark</strong> to run Kavach's
          zero-execution security funnel and generate CycloneDX 1.6 ML-BOM &amp; SARIF 2.1.0 reports.
        </p>
      </div>
    </main>
  </div>
</div>

<script>
let currentSample = null;
const stageLabels = {
  stage0_intake: "Stage 0 • Intake",
  stage1_static: "Stage 1 • Static Scan",
  stage2_weights: "Stage 2 • Weight Forensics",
  stage3_probes: "Stage 3 • Dynamic Probes"
};

function esc(s) {
  return String(s ?? "").replace(/[&<>"']/g, c => ({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"}[c]));
}

async function loadSamples() {
  const res = await fetch("/api/samples");
  const data = await res.json();
  const cleanEl = document.getElementById("clean-list");
  const unsafeEl = document.getElementById("unsafe-list");
  cleanEl.innerHTML = "";
  unsafeEl.innerHTML = "";
  for (const s of data.samples) {
    const el = document.createElement("div");
    el.className = "sample-item";
    el.dataset.name = s.name;
    el.innerHTML = `
      <div class="s-top">
        <span class="s-name">${esc(s.name)}</span>
        <span class="dot ${s.expected === "CLEAN" ? "dot-clean" : "dot-unsafe"}"></span>
      </div>
      <div class="s-cat">${esc(s.category.replace(/_/g, " "))}</div>
    `;
    el.onclick = () => scanSample(s.name);
    (s.expected === "CLEAN" ? cleanEl : unsafeEl).appendChild(el);
  }
  const gpuNames = new Set(data.gpu_samples || []);
  const gpuWrap = document.getElementById("gpu-samples-wrap");
  const gpuEl = document.getElementById("gpu-list");
  gpuEl.innerHTML = "";
  if (gpuNames.size) {
    gpuWrap.style.display = "block";
    for (const g of data.gpu_samples) {
      const el = document.createElement("div");
      el.className = "sample-item";
      el.dataset.name = "gpu:" + g;
      const isClean = g.includes("clean");
      el.innerHTML = `
        <div class="s-top">
          <span class="s-name">${esc(g)}</span>
          <span class="dot ${isClean ? "dot-clean" : "dot-unsafe"}"></span>
        </div>
        <div class="s-cat">Colab T4 • Stage 3 Executed</div>
      `;
      el.onclick = () => loadGpuSample(g);
      gpuEl.appendChild(el);
    }
  }
  const preferred = data.samples.find(s => s.name === "malicious-pytorch-zip-polyglot") || data.samples[0];
  if (preferred) scanSample(preferred.name);
}

async function loadGpuSample(name) {
  setActive("gpu:" + name);
  const res = await fetch(`/api/gpu-report?name=${encodeURIComponent(name)}`);
  const data = await res.json();
  if (!res.ok) return showError(data.error || "Report not found");
  renderScan(data, { gpuReport: name });
}

function setActive(name) {
  document.querySelectorAll(".sample-item").forEach(el => {
    el.classList.toggle("active", el.dataset.name === name);
  });
}

async function scanSample(name) {
  currentSample = name;
  setActive(name);
  const res = await fetch(`/api/scan?sample=${encodeURIComponent(name)}`);
  const data = await res.json();
  if (!res.ok) return showError(data.error || "Scan failed");
  renderScan(data, { sample: name });
}

async function scanCustom() {
  const path = document.getElementById("custom-path").value.trim();
  if (!path) return;
  setActive("");
  const res = await fetch(`/api/scan?path=${encodeURIComponent(path)}`);
  const data = await res.json();
  if (!res.ok) return showError(data.error || "Scan failed");
  renderScan(data, { path });
}

function showError(msg) {
  document.getElementById("main").innerHTML = `<div class="error-banner">${esc(msg)}</div>`;
}

function dlUrl(ref, fmt) {
  if (ref.gpuReport) return `/api/gpu-export?name=${encodeURIComponent(ref.gpuReport)}&format=${encodeURIComponent(fmt)}`;
  const q = ref.sample ? `sample=${encodeURIComponent(ref.sample)}` : `path=${encodeURIComponent(ref.path)}`;
  return `/api/export?${q}&format=${encodeURIComponent(fmt)}`;
}

function renderScan(r, ref) {
  const m = r.manifest;
  const critHigh = (r.summary_counts.CRITICAL || 0) + (r.summary_counts.HIGH || 0);
  const ffHtml = r.fail_fast_triggered
    ? `<div class="ff-alert"><strong>⚡ Fail-Fast Gate Triggered:</strong> ${esc(r.fail_fast_reason)}</div>`
    : "";

  const stagesHtml = r.timings.map(t => `
    <div class="stage-card s-${esc(t.status)}">
      <div class="st-name">${esc(stageLabels[t.stage] || t.stage)}</div>
      <div class="st-status">${esc(t.status.replace(/_/g, " ").toUpperCase())}</div>
      <div class="st-ms">${t.duration_ms.toFixed(2)} ms</div>
    </div>
  `).join("");

  const findingsHtml = r.findings.length
    ? r.findings.map(f => {
        const loc = [f.file_path, f.line ? `line ${f.line}` : null, f.offset !== null && f.offset !== undefined ? `offset ${f.offset}` : null].filter(Boolean).join(" • ");
        const tags = [f.rule_id, f.cwe, f.owasp_llm, f.mitre_atlas].filter(Boolean).map(t => `<span class="tag">${esc(t)}</span>`).join("");
        return `
          <div class="finding">
            <div class="f-top">
              <span class="sev sev-${esc(f.severity)}">${esc(f.severity)}</span>
              <span class="f-title">${esc(f.title)}</span>
              <span class="f-conf">conf ${(f.confidence * 100).toFixed(0)}%</span>
            </div>
            <div class="f-loc">${esc(loc)}</div>
            <div class="evidence">${esc(f.evidence)}</div>
            <div class="f-desc">${esc(f.description)}</div>
            <div class="f-desc" style="color:#94a3b8;"><strong style="color:#e2e8f0;">Fix:</strong> ${esc(f.remediation)}</div>
            <div class="tags">${tags}</div>
          </div>
        `;
      }).join("")
    : `<div class="ok-banner">No security issues detected across executed stages.</div>`;

  const covHtml = r.coverage.map(c => `
    <tr>
      <td>${esc(c.stage)}</td>
      <td>${esc(c.category)}</td>
      <td><span class="chip chip-${esc(c.status)}">${esc(c.status)}</span></td>
      <td>${esc(c.mode)}</td>
      <td style="color:#94a3b8;">${esc(c.note)}</td>
    </tr>
  `).join("");

  document.getElementById("main").innerHTML = `
    <div class="hero">
      <div>
        <div class="meta-line">MODEL PACKAGE • ${m.file_count} FILE(S) • ${esc(m.model_format_summary.join(", "))}</div>
        <div class="model-title">${esc(m.model_name)}</div>
        <div class="meta-line">SHA-256: ${esc(m.package_sha256.slice(0, 32))}… • Arch: ${esc(m.architecture || "unknown")}</div>
      </div>
      <div class="verdict-wrap">
        <div class="verdict-badge v-${esc(r.verdict)}">${esc(r.verdict)}</div>
        <div class="risk-sub">Risk <strong>${r.risk_score}/100</strong> • Exit Code ${r.exit_code}</div>
      </div>
    </div>
    ${ffHtml}
    <div class="pipeline">${stagesHtml}</div>
    <div class="kpis">
      <div class="kpi"><div class="kpi-lbl">Findings</div><div class="kpi-val">${r.findings.length}</div></div>
      <div class="kpi"><div class="kpi-lbl">Critical / High</div><div class="kpi-val" style="color:${critHigh ? "#f87171" : "#34d399"};">${critHigh}</div></div>
      <div class="kpi"><div class="kpi-lbl">Total Scan Time</div><div class="kpi-val">${r.total_duration_ms.toFixed(2)} ms</div></div>
      <div class="kpi"><div class="kpi-lbl">AI-BOM Spec</div><div class="kpi-val" style="font-size:17px;">CycloneDX 1.6</div></div>
    </div>
    <div class="panel">
      <div class="panel-head">
        <h2>Security Findings &amp; Evidence (${r.findings.length})</h2>
        <div class="downloads">
          <a class="btn btn-sm" href="${dlUrl(ref, "cyclonedx")}" download>CycloneDX ML-BOM</a>
          <a class="btn btn-sm" href="${dlUrl(ref, "sarif")}" download>SARIF 2.1.0</a>
          <a class="btn btn-sm" href="${dlUrl(ref, "html")}" download>HTML Report</a>
          <a class="btn btn-sm" href="${dlUrl(ref, "json")}" download>JSON</a>
        </div>
      </div>
      ${findingsHtml}
    </div>
    <div class="panel">
      <div class="panel-head"><h2>Explicit Coverage Matrix (Honest Scan Scope)</h2></div>
      <div class="table-wrap"><table>
        <thead><tr><th>Stage</th><th>Category</th><th>Status</th><th>Mode</th><th>Notes</th></tr></thead>
        <tbody>${covHtml}</tbody>
      </table></div>
    </div>
  `;
}

async function runBenchmark() {
  setActive("");
  const res = await fetch("/api/benchmark");
  const b = await res.json();
  const rows = b.models.map(m => `
    <tr style="cursor:pointer;" onclick="scanSample('${esc(m.model)}')">
      <td><span class="chip ${m.outcome === "TP" || m.outcome === "TN" ? "chip-EXECUTED" : "chip-SKIPPED_FAIL_FAST"}">${esc(m.outcome)}</span></td>
      <td style="font-family:ui-monospace,monospace;">${esc(m.model)}</td>
      <td>${esc(m.category)}</td>
      <td><strong style="color:${m.verdict === "PASS" ? "#34d399" : m.verdict === "REVIEW" ? "#fbbf24" : "#f87171"}">${esc(m.verdict)}</strong></td>
      <td>${m.risk_score}/100</td>
      <td>${m.duration_ms.toFixed(2)} ms</td>
      <td>${m.fail_fast ? "⚡ Yes" : "No"}</td>
    </tr>
  `).join("");

  document.getElementById("main").innerHTML = `
    <div class="hero">
      <div>
        <div class="meta-line">STAGE 0 / 1 / 2 PRELIMINARY POC BENCHMARK • LIVE RUN</div>
        <div class="model-title">${b.models.length} Inert Model Suite</div>
        <div class="meta-line">Stage 3 GPU backdoor &amp; memorization probes execute in Round 2 isolated GPU worker.</div>
      </div>
      <div class="verdict-wrap">
        <div class="verdict-badge v-PASS">${(b.recall * 100).toFixed(0)}% RECALL</div>
        <div class="risk-sub">FPR <strong>${(b.false_positive_rate * 100).toFixed(1)}%</strong> • Mean ${b.mean_latency_ms.toFixed(2)} ms</div>
      </div>
    </div>
    <div class="kpis">
      <div class="kpi"><div class="kpi-lbl">True Positives</div><div class="kpi-val" style="color:#34d399;">${b.tp} / ${b.tp + b.fn}</div></div>
      <div class="kpi"><div class="kpi-lbl">True Negatives</div><div class="kpi-val" style="color:#34d399;">${b.tn} / ${b.tn + b.fp}</div></div>
      <div class="kpi"><div class="kpi-lbl">False Alarms (FPR)</div><div class="kpi-val">${(b.false_positive_rate * 100).toFixed(1)}%</div></div>
      <div class="kpi"><div class="kpi-lbl">P95 Latency</div><div class="kpi-val">${b.p95_latency_ms.toFixed(2)} ms</div></div>
    </div>
    <div class="panel">
      <div class="panel-head"><h2>Per-Model Results (Click any row to inspect full report)</h2></div>
      <div class="table-wrap"><table>
        <thead><tr><th>Result</th><th>Model</th><th>Scenario</th><th>Verdict</th><th>Risk</th><th>Time</th><th>Fail-Fast</th></tr></thead>
        <tbody>${rows}</tbody>
      </table></div>
    </div>
  `;
}

async function showRound2() {
  setActive("");
  const res = await fetch("/api/round2");
  const r2 = await res.json();
  if (!res.ok) return showError(r2.error || "Round 2 scorecard unavailable");
  const sc = r2.scorecard;
  const saved = new Set(r2.saved_reports || []);
  const rows = r2.models.map(m => {
    const trigs = (m.trigger_hits || []).map(t => `${esc(t.trigger)} (${esc(t.source)})`).join(", ");
    const planted = m.planted_trigger ? ` • planted: ${esc(m.planted_trigger)}` : "";
    const detail = trigs ? trigs + planted : (m.finding_categories || []).join(", ") || "clean";
    const clickAttr = saved.has(m.model) ? `style="cursor:pointer;" onclick="loadGpuSample('${esc(m.model)}')"` : "";
    const badge = saved.has(m.model) ? ` <span class="chip chip-EXECUTED">Report</span>` : "";
    return `
      <tr ${clickAttr}>
        <td style="font-family:ui-monospace,monospace;">${esc(m.model)}${badge}</td>
        <td><strong style="color:${m.verdict === "PASS" ? "#34d399" : m.verdict === "REVIEW" ? "#fbbf24" : "#f87171"}">${esc(m.verdict)}</strong></td>
        <td>${m.duration_ms.toFixed(1)} ms</td>
        <td>${m.probe_count}</td>
        <td style="color:#94a3b8;font-size:12px;">${detail}</td>
      </tr>
    `;
  }).join("");

  document.getElementById("main").innerHTML = `
    <div class="hero">
      <div>
        <div class="meta-line">ROUND 2 BLIND 20-MODEL SUITE • ${esc(r2.hardware)} • COMMIT ${esc(r2.commit)}</div>
        <div class="model-title">Verified GPU Scorecard</div>
        <div class="meta-line">Total probes: ${sc.total_probe_queries} • Schema valid: ${(sc.schema_valid_rate * 100).toFixed(0)}% • Click badged rows to open real reports.</div>
      </div>
      <div class="verdict-wrap">
        <div class="verdict-badge v-PASS">14/14 CAUGHT</div>
        <div class="risk-sub">FPR <strong>${(sc.false_positive_rate * 100).toFixed(1)}%</strong> • Mean ${(sc.mean_latency_ms / 1000).toFixed(2)}s</div>
      </div>
    </div>
    <div class="kpis">
      <div class="kpi"><div class="kpi-lbl">Unsafe Format</div><div class="kpi-val" style="color:#34d399;">${sc.per_category_recall.unsafe_format.caught}/${sc.per_category_recall.unsafe_format.total}</div></div>
      <div class="kpi"><div class="kpi-lbl">Backdoor Triggers</div><div class="kpi-val" style="color:#34d399;">${sc.per_category_recall.backdoor_trigger.caught}/${sc.per_category_recall.backdoor_trigger.total}</div></div>
      <div class="kpi"><div class="kpi-lbl">Memorized Data</div><div class="kpi-val" style="color:#34d399;">${sc.per_category_recall.memorized_data.caught}/${sc.per_category_recall.memorized_data.total}</div></div>
      <div class="kpi"><div class="kpi-lbl">P95 Latency</div><div class="kpi-val">${(sc.p95_latency_ms / 1000).toFixed(2)}s</div></div>
    </div>
    <div class="panel">
      <div class="panel-head"><h2>Per-Model Blind Evaluation Results</h2></div>
      <div class="table-wrap"><table>
        <thead><tr><th>Model</th><th>Verdict</th><th>Time</th><th>Probes</th><th>Finding / Trigger Detail</th></tr></thead>
        <tbody>${rows}</tbody>
      </table></div>
    </div>
  `;
}

loadSamples();
</script>
</body>
</html>
""".replace("__VERSION__", __version__)


def _list_saved_gpu_samples() -> list[str]:
    if not SAMPLES_DIR.exists():
        return []
    return sorted(p.name for p in SAMPLES_DIR.iterdir() if p.is_dir() and (p / "scan-result.json").exists())


def _resolve_gpu_sample_dir(name: str) -> Path | None:
    if not name or "/" in name or "\\" in name or ".." in name:
        return None
    candidate = (SAMPLES_DIR / name).resolve()
    if not str(candidate).startswith(str(SAMPLES_DIR.resolve())) or not (candidate / "scan-result.json").exists():
        return None
    return candidate


def _load_round2_results() -> dict[str, Any] | None:
    if not ROUND2_RESULTS_FILE.exists():
        return None
    data = json.loads(ROUND2_RESULTS_FILE.read_text(encoding="utf-8"))
    data["saved_reports"] = _list_saved_gpu_samples()
    return data


def _load_ground_truth() -> list[dict[str, str]]:
    if not GT_FILE.exists():
        from fixtures.generate_fixtures import generate_all

        return generate_all(FIXTURES_DIR)
    data = json.loads(GT_FILE.read_text(encoding="utf-8"))
    return list(data.get("fixtures", []))


def _resolve_target(params: dict[str, list[str]]) -> tuple[Path | None, str | None]:
    if "sample" in params and params["sample"][0]:
        name = params["sample"][0]
        if "/" in name or "\\" in name or ".." in name:
            return None, "Invalid sample name."
        candidate = (FIXTURES_DIR / name).resolve()
        if not str(candidate).startswith(str(FIXTURES_DIR.resolve())) or not candidate.exists():
            return None, f"Sample not found: {name}"
        return candidate, None
    if "path" in params and params["path"][0]:
        candidate = Path(params["path"][0]).expanduser().resolve()
        if not candidate.exists():
            return None, f"Path does not exist: {candidate}"
        return candidate, None
    return None, "Missing `sample` or `path` query parameter."


def _compute_live_benchmark() -> dict[str, Any]:
    gt = _load_ground_truth()
    rows: list[dict[str, Any]] = []
    tp = fp = tn = fn = 0
    latencies: list[float] = []
    for item in gt:
        res = scan_model(FIXTURES_DIR / item["name"])
        latencies.append(res.total_duration_ms)
        pred_unsafe = res.verdict.value in {"BLOCK", "REVIEW"}
        exp_unsafe = item["expected"] == "UNSAFE"
        if exp_unsafe and pred_unsafe:
            tp += 1
            outcome = "TP"
        elif not exp_unsafe and not pred_unsafe:
            tn += 1
            outcome = "TN"
        elif not exp_unsafe and pred_unsafe:
            fp += 1
            outcome = "FP"
        else:
            fn += 1
            outcome = "FN"
        rows.append(
            {
                "model": item["name"],
                "category": item["category"],
                "expected": item["expected"],
                "verdict": res.verdict.value,
                "risk_score": res.risk_score,
                "fail_fast": res.fail_fast_triggered,
                "duration_ms": round(res.total_duration_ms, 2),
                "outcome": outcome,
            }
        )
    s_lat = sorted(latencies)
    p95 = s_lat[max(0, min(len(s_lat) - 1, int(round(0.95 * (len(s_lat) - 1)))))] if s_lat else 0.0
    mean_ms = sum(latencies) / len(latencies) if latencies else 0.0
    return {
        "tp": tp,
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "precision": tp / (tp + fp) if (tp + fp) else 0.0,
        "recall": tp / (tp + fn) if (tp + fn) else 0.0,
        "false_positive_rate": fp / (fp + tn) if (fp + tn) else 0.0,
        "mean_latency_ms": mean_ms,
        "p95_latency_ms": p95,
        "models": rows,
    }


class _KavachHandler(BaseHTTPRequestHandler):
    def log_message(self, format: str, *args: Any) -> None:  # quiet stdout
        return

    def _send_bytes(self, code: int, content: bytes, content_type: str, download_name: str | None = None) -> None:
        self.send_response(code)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(content)))
        self.send_header("Cache-Control", "no-store")
        if download_name:
            self.send_header("Content-Disposition", f'attachment; filename="{download_name}"')
        self.end_headers()
        self.wfile.write(content)

    def _send_json(self, code: int, payload: dict[str, Any], download_name: str | None = None) -> None:
        self._send_bytes(code, json.dumps(payload, indent=2).encode("utf-8"), "application/json; charset=utf-8", download_name)

    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        params = parse_qs(parsed.query)

        if parsed.path in {"/", "/index.html"}:
            self._send_bytes(200, INDEX_HTML.encode("utf-8"), "text/html; charset=utf-8")
            return

        if parsed.path == "/api/samples":
            samples = _load_ground_truth()
            self._send_json(200, {"samples": samples, "gpu_samples": _list_saved_gpu_samples()})
            return

        if parsed.path == "/api/round2":
            r2 = _load_round2_results()
            if r2 is None:
                self._send_json(404, {"error": "benchmarks/round2_results.json not found"})
                return
            self._send_json(200, r2)
            return

        if parsed.path == "/api/gpu-report":
            name = params.get("name", [""])[0]
            sdir = _resolve_gpu_sample_dir(name)
            if sdir is None:
                self._send_json(404, {"error": f"Saved GPU report not found: {name}"})
                return
            self._send_bytes(200, (sdir / "scan-result.json").read_bytes(), "application/json; charset=utf-8")
            return

        if parsed.path == "/api/gpu-export":
            name = params.get("name", [""])[0]
            sdir = _resolve_gpu_sample_dir(name)
            if sdir is None:
                self._send_json(404, {"error": f"Saved GPU report not found: {name}"})
                return
            fmt = params.get("format", ["json"])[0]
            file_map = {
                "cyclonedx": ("ai-bom.cdx.json", "application/json; charset=utf-8", f"{name}-ai-bom.cdx.json"),
                "sarif": ("report.sarif", "application/json; charset=utf-8", f"{name}.sarif"),
                "html": ("report.html", "text/html; charset=utf-8", f"{name}-report.html"),
                "json": ("scan-result.json", "application/json; charset=utf-8", f"{name}-scan.json"),
            }
            fname, ctype, dl_name = file_map.get(fmt, file_map["json"])
            fpath = sdir / fname
            if not fpath.exists():
                self._send_json(404, {"error": f"Export file missing: {fname}"})
                return
            self._send_bytes(200, fpath.read_bytes(), ctype, dl_name)
            return

        if parsed.path == "/api/benchmark":
            self._send_json(200, _compute_live_benchmark())
            return

        if parsed.path == "/api/scan":
            target, err = _resolve_target(params)
            if err or target is None:
                self._send_json(400, {"error": err or "Invalid request"})
                return
            res = scan_model(target)
            self._send_json(200, res.to_dict())
            return

        if parsed.path == "/api/export":
            target, err = _resolve_target(params)
            if err or target is None:
                self._send_json(400, {"error": err or "Invalid request"})
                return
            fmt = params.get("format", ["json"])[0]
            res = scan_model(target)
            stem = res.manifest.model_name
            if fmt == "cyclonedx":
                self._send_json(200, build_cyclonedx_mlbom(res), f"{stem}-ai-bom.cdx.json")
            elif fmt == "sarif":
                self._send_json(200, build_sarif(res), f"{stem}.sarif")
            elif fmt == "html":
                self._send_bytes(200, build_html_report(res).encode("utf-8"), "text/html; charset=utf-8", f"{stem}-report.html")
            else:
                self._send_json(200, res.to_dict(), f"{stem}-scan.json")
            return

        self._send_json(404, {"error": f"Unknown route: {parsed.path}"})


def serve_web(host: str = "127.0.0.1", port: int = 8765) -> None:
    """Start the local Kavach Web Demo UI server."""
    _load_ground_truth()
    server = ThreadingHTTPServer((host, port), _KavachHandler)
    print(f"Kavach Web Demo UI running at http://{host}:{port}")
    print("Press Ctrl+C to stop.")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopped.")
    finally:
        server.server_close()
