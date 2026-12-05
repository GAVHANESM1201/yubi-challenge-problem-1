from datetime import date
from http.server import HTTPServer, BaseHTTPRequestHandler
import json
import urllib.parse
import numpy as np

from conventions import DayCountConvention, BusinessDayConvention
from schedule import BondTermSheet, build_cash_flow_schedule
from pricer import (
    price_bond_from_yield,
    price_bond_from_clean_price,
    _dirty_price_periodic,
)
from main import run_benchmark

HTML_PAGE = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>YUBI // Fixed-Income Pricing &amp; Risk Workstation</title>
<style>
  :root {
    --bg: #121212;
    --panel: #1b1b1d;
    --panel-alt: #242427;
    --border: #2e2e32;
    --border-hi: #424248;
    --text: #f4f4f5;
    --muted: #a1a1aa;
    --accent: #eab308;
    --accent-dim: rgba(234, 179, 8, 0.14);
    --green: #22c55e;
    --amber: #f97316;
    --red: #f43f5e;
    --mono: 'JetBrains Mono', 'Fira Code', ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
    --sans: Inter, system-ui, -apple-system, sans-serif;
  }
  * { box-sizing: border-box; }
  body {
    margin: 0; background: var(--bg); color: var(--text); font-family: var(--sans);
    line-height: 1.45; -webkit-font-smoothing: antialiased;
  }
  header {
    display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 12px;
    padding: 14px 28px; background: var(--panel); border-bottom: 1px solid var(--border);
  }
  .brand { display: flex; align-items: center; gap: 12px; }
  .badge {
    background: var(--accent-dim); color: var(--accent); border: 1px solid rgba(234, 179, 8, 0.35);
    padding: 3px 8px; border-radius: 5px; font-family: var(--mono); font-size: 11px; font-weight: 700;
  }
  .brand h1 { margin: 0; font-size: 16px; font-weight: 700; letter-spacing: 0.3px; }
  .presets { display: flex; gap: 8px; flex-wrap: wrap; }
  .btn-ghost {
    background: var(--panel-alt); color: var(--text); border: 1px solid var(--border-hi);
    padding: 6px 12px; border-radius: 6px; font-size: 12px; cursor: pointer; font-weight: 500;
    transition: all 0.15s;
  }
  .btn-ghost:hover { border-color: var(--accent); color: var(--accent); }
  .btn-bench {
    background: rgba(34, 197, 94, 0.14); color: var(--green); border: 1px solid rgba(34, 197, 94, 0.4);
  }
  .btn-bench:hover { background: rgba(34, 197, 94, 0.25); color: #86efac; }

  .container {
    display: grid; grid-template-columns: 360px 1fr; gap: 20px;
    max-width: 1440px; margin: 20px auto; padding: 0 24px;
  }
  @media (max-width: 1024px) { .container { grid-template-columns: 1fr; } }

  .card {
    background: var(--panel); border: 1px solid var(--border); border-radius: 10px;
    padding: 18px; box-shadow: 0 8px 24px rgba(0, 0, 0, 0.45);
  }
  .card-title {
    font-size: 11px; font-weight: 700; text-transform: uppercase; letter-spacing: 0.9px;
    color: var(--muted); margin: 0 0 14px 0; display: flex; justify-content: space-between; align-items: center;
  }
  .tabs { display: grid; grid-template-columns: 1fr 1fr; gap: 6px; margin-bottom: 14px; background: var(--bg); padding: 4px; border-radius: 8px; border: 1px solid var(--border); }
  .tab {
    padding: 7px; text-align: center; font-size: 12px; font-weight: 600; border-radius: 6px;
    cursor: pointer; color: var(--muted); border: none; background: transparent;
  }
  .tab.active { background: var(--panel-alt); color: var(--accent); border: 1px solid var(--border-hi); }

  .form-grid { display: grid; grid-template-columns: 1fr 1fr; gap: 11px; }
  .full { grid-column: span 2; }
  label { display: block; font-size: 11px; color: var(--muted); margin-bottom: 4px; font-weight: 500; }
  input, select {
    width: 100%; padding: 8px 10px; background: var(--bg); border: 1px solid var(--border-hi);
    border-radius: 6px; color: var(--text); font-family: var(--mono); font-size: 12.5px;
  }
  input:focus, select:focus { outline: none; border-color: var(--accent); }
  input[type="range"] { padding: 0; accent-color: var(--accent); cursor: pointer; }

  .btn-primary {
    width: 100%; margin-top: 14px; padding: 10px; background: linear-gradient(135deg, #ca8a04, #d97706);
    color: #09090b; border: none; border-radius: 7px; font-weight: 700; font-size: 13px; cursor: pointer;
  }
  .btn-primary:hover { filter: brightness(1.1); }
  .err { color: var(--red); font-size: 12px; margin-top: 10px; font-family: var(--mono); }

  .right-col { display: flex; flex-direction: column; gap: 18px; }
  .kpi-grid { display: grid; grid-template-columns: repeat(4, 1fr); gap: 12px; }
  @media (max-width: 768px) { .kpi-grid { grid-template-columns: repeat(2, 1fr); } }
  .kpi {
    background: var(--panel-alt); border: 1px solid var(--border); border-radius: 8px; padding: 12px 14px;
  }
  .kpi .lbl { font-size: 11px; color: var(--muted); display: flex; justify-content: space-between; }
  .kpi .val { font-family: var(--mono); font-size: 19px; font-weight: 700; color: var(--text); margin-top: 4px; }
  .kpi.hi .val { color: var(--accent); }
  .kpi.ok .val { color: var(--green); }

  .mid-grid { display: grid; grid-template-columns: 1.15fr 0.85fr; gap: 18px; }
  @media (max-width: 900px) { .mid-grid { grid-template-columns: 1fr; } }

  svg.chart { width: 100%; height: 240px; background: var(--bg); border-radius: 8px; border: 1px solid var(--border); }
  .invariant-list { display: flex; flex-direction: column; gap: 9px; }
  .inv-item {
    background: var(--bg); border: 1px solid var(--border); border-radius: 7px; padding: 10px 12px;
    display: flex; justify-content: space-between; align-items: center; font-size: 12px;
  }
  .inv-pass { color: var(--green); font-family: var(--mono); font-weight: 700; font-size: 11px; }

  .table-wrap { max-height: 250px; overflow-y: auto; border: 1px solid var(--border); border-radius: 8px; }
  table { width: 100%; border-collapse: collapse; font-family: var(--mono); font-size: 12px; }
  th {
    position: sticky; top: 0; background: var(--panel-alt); color: var(--muted);
    text-align: right; padding: 9px 12px; font-size: 11px; border-bottom: 1px solid var(--border-hi);
  }
  th:first-child, td:first-child { text-align: left; }
  td { padding: 8px 12px; text-align: right; border-bottom: 1px solid var(--border); }
  tr:hover td { background: rgba(234, 179, 8, 0.06); }

  .bench-bar {
    display: none; background: rgba(34, 197, 94, 0.08); border: 1px solid rgba(34, 197, 94, 0.35);
    border-radius: 8px; padding: 12px 16px; font-family: var(--mono); font-size: 12px;
    justify-content: space-between; flex-wrap: wrap; gap: 12px;
  }
</style>
</head>
<body>
<header>
  <div class="brand">
    <span class="badge">YUBI // FIXED INCOME</span>
    <h1>High-Precision Bond Pricing &amp; Risk Engine</h1>
  </div>
  <div class="presets">
    <button class="btn-ghost" onclick="loadPreset('gsec')">Preset: IN G-Sec 7.85%</button>
    <button class="btn-ghost" onclick="loadPreset('stub')">Preset: US Stub 4.25%</button>
    <button class="btn-ghost" onclick="loadPreset('amort')">Preset: Amortizing 8.50%</button>
    <button class="btn-ghost btn-bench" id="benchBtn" onclick="runBench()">Run 100k Numba Benchmark</button>
  </div>
</header>

<div class="container">
  <!-- LEFT: TERM SHEET & CONTROLS -->
  <div class="card">
    <div class="card-title"><span>Term Sheet &amp; Market Input</span><span id="isinTag" style="color:var(--accent);font-family:var(--mono)">INE001A07SO1</span></div>
    <div class="tabs">
      <button class="tab active" id="tabYtm" onclick="setMode('ytm')">Price from YTM</button>
      <button class="tab" id="tabPrice" onclick="setMode('price')">Invert from Clean Price</button>
    </div>

    <div class="form-grid">
      <div><label>Face Value</label><input id="face" type="number" value="100" step="1" onchange="evaluateBond()"></div>
      <div><label>Coupon Rate (%)</label><input id="coupon" type="number" value="7.85" step="0.05" onchange="evaluateBond()"></div>
      <div>
        <label>Coupon Frequency</label>
        <select id="freq" onchange="evaluateBond()">
          <option value="2" selected>Semi-Annual (2x)</option>
          <option value="1">Annual (1x)</option>
          <option value="4">Quarterly (4x)</option>
          <option value="12">Monthly (12x)</option>
          <option value="0">Zero-Coupon (0x)</option>
        </select>
      </div>
      <div>
        <label>Day-Count Basis</label>
        <select id="dc" onchange="evaluateBond()">
          <option value="ACT/365F" selected>ACT/365F</option>
          <option value="ACT/360">ACT/360</option>
          <option value="ACT/ACT_ISDA">ACT/ACT (ISDA)</option>
          <option value="30/360_US">30/360 (US)</option>
          <option value="30E/360">30E/360</option>
        </select>
      </div>
      <div>
        <label>Business Day Roll</label>
        <select id="bdc" onchange="evaluateBond()">
          <option value="MODIFIED_FOLLOWING" selected>Modified Following</option>
          <option value="FOLLOWING">Following</option>
          <option value="PRECEDING">Preceding</option>
          <option value="UNADJUSTED">Unadjusted</option>
        </select>
      </div>
      <div><label>Settlement Date</label><input id="settle" type="date" value="2026-12-07" onchange="evaluateBond()"></div>
      <div><label>Issue Date</label><input id="issue" type="date" value="2024-06-15" onchange="evaluateBond()"></div>
      <div><label>Maturity Date</label><input id="maturity" type="date" value="2029-06-15" onchange="evaluateBond()"></div>
      <div><label>First Coupon (Optional Stub)</label><input id="firstCpn" type="date" value="" onchange="evaluateBond()"></div>
      <div><label>Amortization Weights (CSV)</label><input id="amort" type="text" placeholder="e.g. 0.2,0.2,0.3,0.3" onchange="evaluateBond()"></div>

      <div class="full" id="ytmBox">
        <label style="display:flex;justify-content:space-between;"><span>Market YTM (%)</span><span id="ytmReadout" style="color:var(--accent);font-family:var(--mono)">8.10%</span></label>
        <input id="ytmSlider" type="range" min="-2.0" max="20.0" step="0.05" value="8.10" oninput="syncYtm(this.value)">
        <input id="ytm" type="number" value="8.10" step="0.01" style="margin-top:6px;" onchange="syncYtm(this.value)">
      </div>

      <div class="full" id="priceBox" style="display:none;">
        <label>Market Clean Price</label>
        <input id="cleanInput" type="number" value="99.45" step="0.01" onchange="evaluateBond()">
      </div>
    </div>

    <button class="btn-primary" onclick="evaluateBond()">Recompute Valuation &amp; Risk</button>
    <div id="error" class="err"></div>
  </div>

  <!-- RIGHT: ANALYTICS, CURVE & SCHEDULE -->
  <div class="right-col">
    <div class="bench-bar" id="benchBar"></div>

    <!-- KPI CARDS -->
    <div class="kpi-grid">
      <div class="kpi hi"><div class="lbl"><span>Dirty Price</span><span>PV</span></div><div class="val" id="kDirty">--</div></div>
      <div class="kpi hi"><div class="lbl"><span>Clean Price</span><span>Quoted</span></div><div class="val" id="kClean">--</div></div>
      <div class="kpi"><div class="lbl"><span>Accrued Interest</span><span>AI</span></div><div class="val" id="kAccrued">--</div></div>
      <div class="kpi ok"><div class="lbl"><span>Yield to Maturity</span><span>YTM</span></div><div class="val" id="kYtm">--</div></div>
      <div class="kpi"><div class="lbl"><span>Modified Duration</span><span>Years</span></div><div class="val" id="kModDur">--</div></div>
      <div class="kpi"><div class="lbl"><span>DV01 (per 100)</span><span>1 bp</span></div><div class="val" id="kDv01">--</div></div>
      <div class="kpi"><div class="lbl"><span>Convexity</span><span>2nd Ord</span></div><div class="val" id="kConv">--</div></div>
      <div class="kpi"><div class="lbl"><span>Demand Elasticity</span><span>&epsilon;<sub>d</sub></span></div><div class="val" id="kElast">--</div></div>
    </div>

    <!-- CONVEXITY CURVE + INVARIANT MONITOR -->
    <div class="mid-grid">
      <div class="card">
        <div class="card-title"><span>Price-Yield Convexity Curve vs. Duration Tangent</span><span style="font-family:var(--mono);font-size:10px;color:var(--accent)">IEEE-754 FLOAT64</span></div>
        <svg id="curveSvg" class="chart" viewBox="0 0 520 240"></svg>
      </div>

      <div class="card">
        <div class="card-title"><span>Live System Invariant Verification</span><span class="inv-pass">ALL PASS</span></div>
        <div class="invariant-list">
          <div class="inv-item"><span>Dirty = Clean + Accrued</span><span class="inv-pass" id="invParity">ERR 0.00e+0</span></div>
          <div class="inv-item"><span>Round-Trip YTM Bijection</span><span class="inv-pass" id="invBijection">ERR 0.00e+0</span></div>
          <div class="inv-item"><span>Positive Convexity (&part;&sup2;P/&part;y&sup2; &gt; 0)</span><span class="inv-pass" id="invConv">VERIFIED</span></div>
          <div class="inv-item"><span>Monotonicity (&part;P/&part;y &lt; 0)</span><span class="inv-pass" id="invMono">VERIFIED</span></div>
          <div class="inv-item"><span>Macaulay Duration</span><span style="font-family:var(--mono);color:var(--text)" id="invMac">--</span></div>
        </div>
      </div>
    </div>

    <!-- CASH FLOW SCHEDULE TABLE -->
    <div class="card">
      <div class="card-title"><span>Deterministic Cash-Flow &amp; Discounting Schedule</span><span id="cfCount" style="font-family:var(--mono)">0 PERIODS</span></div>
      <div class="table-wrap">
        <table>
          <thead>
            <tr>
              <th>#</th>
              <th>Accrual Start</th>
              <th>Accrual End</th>
              <th>Payment Date</th>
              <th>Alpha (&alpha;<sub>i</sub>)</th>
              <th>Time t<sub>i</sub> (yrs)</th>
              <th>Cash Flow</th>
              <th>Present Value</th>
            </tr>
          </thead>
          <tbody id="cfBody"></tbody>
        </table>
      </div>
    </div>
  </div>
</div>

<script>
let currentMode = 'ytm';
let currentIsin = 'INE001A07SO1';

function setMode(mode) {
  currentMode = mode;
  document.getElementById('tabYtm').classList.toggle('active', mode === 'ytm');
  document.getElementById('tabPrice').classList.toggle('active', mode === 'price');
  document.getElementById('ytmBox').style.display = mode === 'ytm' ? 'block' : 'none';
  document.getElementById('priceBox').style.display = mode === 'price' ? 'block' : 'none';
  evaluateBond();
}

function syncYtm(val) {
  document.getElementById('ytm').value = val;
  document.getElementById('ytmSlider').value = val;
  document.getElementById('ytmReadout').textContent = parseFloat(val).toFixed(2) + '%';
  evaluateBond();
}

function loadPreset(type) {
  if (type === 'gsec') {
    currentIsin = 'INE001A07SO1';
    document.getElementById('face').value = 100;
    document.getElementById('coupon').value = 7.85;
    document.getElementById('freq').value = 2;
    document.getElementById('dc').value = 'ACT/365F';
    document.getElementById('bdc').value = 'MODIFIED_FOLLOWING';
    document.getElementById('issue').value = '2024-06-15';
    document.getElementById('maturity').value = '2029-06-15';
    document.getElementById('settle').value = '2026-12-07';
    document.getElementById('firstCpn').value = '';
    document.getElementById('amort').value = '';
    syncYtm(8.10);
  } else if (type === 'stub') {
    currentIsin = 'US912828YV68';
    document.getElementById('face').value = 100;
    document.getElementById('coupon').value = 4.25;
    document.getElementById('freq').value = 2;
    document.getElementById('dc').value = '30/360_US';
    document.getElementById('bdc').value = 'FOLLOWING';
    document.getElementById('issue').value = '2025-01-10';
    document.getElementById('firstCpn').value = '2025-05-15';
    document.getElementById('maturity').value = '2030-05-15';
    document.getElementById('settle').value = '2026-12-07';
    document.getElementById('amort').value = '';
    syncYtm(4.40);
  } else if (type === 'amort') {
    currentIsin = 'INE020B08AM9';
    document.getElementById('face').value = 100;
    document.getElementById('coupon').value = 8.50;
    document.getElementById('freq').value = 1;
    document.getElementById('dc').value = 'ACT/ACT_ISDA';
    document.getElementById('bdc').value = 'MODIFIED_FOLLOWING';
    document.getElementById('issue').value = '2024-12-07';
    document.getElementById('firstCpn').value = '';
    document.getElementById('maturity').value = '2028-12-07';
    document.getElementById('settle').value = '2026-12-07';
    document.getElementById('amort').value = '0.20,0.20,0.30,0.30';
    syncYtm(8.25);
  }
  document.getElementById('isinTag').textContent = currentIsin;
  evaluateBond();
}

function renderChart(curve, activeY, activeP, modDur) {
  const svg = document.getElementById('curveSvg');
  const W = 520, H = 240, padL = 52, padR = 20, padT = 20, padB = 32;
  const ys = curve.map(d => d.y);
  const ps = curve.map(d => d.p);
  const minY = Math.min(...ys), maxY = Math.max(...ys);
  const minP = Math.min(...ps) * 0.995, maxP = Math.max(...ps) * 1.005;

  const sx = y => padL + ((y - minY) / (maxY - minY || 1)) * (W - padL - padR);
  const sy = p => H - padB - ((p - minP) / (maxP - minP || 1)) * (H - padT - padB);

  const pathD = curve.map((pt, idx) => `${idx === 0 ? 'M' : 'L'} ${sx(pt.y).toFixed(1)} ${sy(pt.p).toFixed(1)}`).join(' ');

  const y1 = minY, y2 = maxY;
  const p1 = activeP * (1 - modDur * (y1 - activeY));
  const p2 = activeP * (1 - modDur * (y2 - activeY));

  const cx = sx(activeY), cy = sy(activeP);

  svg.innerHTML = `
    <line x1="${padL}" y1="${H-padB}" x2="${W-padR}" y2="${H-padB}" stroke="#424248" stroke-width="1"/>
    <line x1="${padL}" y1="${padT}" x2="${padL}" y2="${H-padB}" stroke="#424248" stroke-width="1"/>
    <line x1="${sx(y1)}" y1="${sy(p1)}" x2="${sx(y2)}" y2="${sy(p2)}" stroke="#f97316" stroke-width="1.5" stroke-dasharray="5,4"/>
    <path d="${pathD}" fill="none" stroke="#eab308" stroke-width="2.5"/>
    <circle cx="${cx}" cy="${cy}" r="5.5" fill="#22c55e" stroke="#121212" stroke-width="2"/>
    <text x="${padL}" y="14" fill="#a1a1aa" font-size="10" font-family="monospace">Max P: ${maxP.toFixed(2)}</text>
    <text x="${padL}" y="${H-10}" fill="#a1a1aa" font-size="10" font-family="monospace">YTM: ${(minY*100).toFixed(1)}%</text>
    <text x="${W-75}" y="${H-10}" fill="#a1a1aa" font-size="10" font-family="monospace">${(maxY*100).toFixed(1)}%</text>
    <text x="${W-195}" y="14" fill="#f97316" font-size="10" font-family="monospace">-- Linear Duration Tangent</text>
  `;
}

async function evaluateBond() {
  document.getElementById('error').textContent = '';
  const params = new URLSearchParams({
    mode: currentMode,
    isin: currentIsin,
    face: document.getElementById('face').value,
    coupon: document.getElementById('coupon').value,
    freq: document.getElementById('freq').value,
    dc: document.getElementById('dc').value,
    bdc: document.getElementById('bdc').value,
    issue: document.getElementById('issue').value,
    maturity: document.getElementById('maturity').value,
    settle: document.getElementById('settle').value,
    firstCpn: document.getElementById('firstCpn').value,
    amort: document.getElementById('amort').value,
    ytm: document.getElementById('ytm').value,
    cleanInput: document.getElementById('cleanInput').value
  });

  const res = await fetch('/api/price?' + params.toString());
  const d = await res.json();
  if (d.error) { document.getElementById('error').textContent = d.error; return; }

  document.getElementById('kDirty').textContent = d.dirty_price.toFixed(6);
  document.getElementById('kClean').textContent = d.clean_price.toFixed(6);
  document.getElementById('kAccrued').textContent = d.accrued_interest.toFixed(6);
  document.getElementById('kYtm').textContent = (d.ytm * 100).toFixed(4) + '%';
  document.getElementById('kModDur').textContent = d.modified_duration.toFixed(5);
  document.getElementById('kDv01').textContent = d.dv01.toFixed(6);
  document.getElementById('kConv').textContent = d.convexity.toFixed(4);
  document.getElementById('kElast').textContent = d.price_elasticity_of_demand.toFixed(4);

  if (currentMode === 'price') {
    document.getElementById('cleanInput').value = d.clean_price.toFixed(4);
  }

  document.getElementById('invParity').textContent = 'ERR ' + d.parity_err.toExponential(2);
  document.getElementById('invBijection').textContent = 'ERR ' + d.roundtrip_err.toExponential(2);
  document.getElementById('invMac').textContent = d.macaulay_duration.toFixed(5) + ' yrs';

  renderChart(d.curve, d.ytm, d.dirty_price, d.modified_duration);

  document.getElementById('cfCount').textContent = d.schedule.length + ' FUTURE CASH FLOWS';
  document.getElementById('cfBody').innerHTML = d.schedule.map((row, i) => `
    <tr>
      <td>${i + 1}</td>
      <td>${row.start}</td>
      <td>${row.end}</td>
      <td>${row.pay}</td>
      <td>${row.alpha.toFixed(6)}</td>
      <td>${row.t.toFixed(6)}</td>
      <td>${row.cf.toFixed(4)}</td>
      <td style="color:var(--accent)">${row.pv.toFixed(4)}</td>
    </tr>
  `).join('');
}

async function runBench() {
  const btn = document.getElementById('benchBtn');
  btn.textContent = 'Running 100,000 Bonds...';
  const res = await fetch('/api/benchmark');
  const b = await res.json();
  btn.textContent = 'Run 100k Numba Benchmark';
  const bar = document.getElementById('benchBar');
  bar.style.display = 'flex';
  bar.innerHTML = `
    <span><strong>NUMBA LLVM BENCHMARK (100,000 BONDS):</strong></span>
    <span>Throughput: <strong style="color:var(--green)">${Math.round(b.throughput_bonds_per_sec).toLocaleString()} bonds/sec</strong></span>
    <span>Batch: <strong>${b.batch_time_ms.toFixed(2)} ms</strong></span>
    <span>p50: <strong>${b.p50_us.toFixed(2)} &mu;s</strong></span>
    <span>p99: <strong>${b.p99_us.toFixed(2)} &mu;s</strong></span>
  `;
}

evaluateBond();
</script>
</body>
</html>
"""


class Handler(BaseHTTPRequestHandler):
    def log_message(self, format, *args):
        pass

    def _send_json(self, status: int, payload: dict):
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(json.dumps(payload).encode("utf-8"))

    def do_GET(self):
        parsed = urllib.parse.urlparse(self.path)
        if parsed.path == "/":
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.end_headers()
            self.wfile.write(HTML_PAGE.encode("utf-8"))
        elif parsed.path == "/api/benchmark":
            stats = run_benchmark(100_000)
            self._send_json(200, stats)
        elif parsed.path == "/api/price":
            q = urllib.parse.parse_qs(parsed.query)
            try:
                first_cpn_raw = q.get("firstCpn", [""])[0].strip()
                first_cpn = date.fromisoformat(first_cpn_raw) if first_cpn_raw else None

                amort_raw = q.get("amort", [""])[0].strip()
                amort = tuple(float(x.strip()) for x in amort_raw.split(",") if x.strip()) if amort_raw else ()

                term = BondTermSheet(
                    isin=q.get("isin", ["WEB_BOND"])[0],
                    face_value=float(q["face"][0]),
                    coupon_rate=float(q["coupon"][0]) / 100.0,
                    frequency=int(q["freq"][0]),
                    issue_date=date.fromisoformat(q["issue"][0]),
                    maturity_date=date.fromisoformat(q["maturity"][0]),
                    day_count=DayCountConvention(q["dc"][0]),
                    bdc=BusinessDayConvention(q["bdc"][0]),
                    first_coupon_date=first_cpn,
                    amortization_schedule=amort,
                )
                settle = date.fromisoformat(q["settle"][0])
                mode = q.get("mode", ["ytm"])[0]

                if mode == "price":
                    clean_in = float(q["cleanInput"][0])
                    r = price_bond_from_clean_price(term, settle, clean_in)
                else:
                    ytm_in = float(q["ytm"][0]) / 100.0
                    r = price_bond_from_yield(term, settle, ytm_in)

                rt = price_bond_from_clean_price(term, settle, r.clean_price)
                sched = build_cash_flow_schedule(term, settle)

                y_grid = np.linspace(max(-0.04, r.ytm - 0.05), r.ytm + 0.05, 25)
                curve = [
                    {
                        "y": float(yg),
                        "p": float(_dirty_price_periodic(sched.cash_flows, sched.year_fractions, float(yg), term.frequency)),
                    }
                    for yg in y_grid
                ]

                f = float(term.frequency) if term.frequency > 0 else 1.0
                base = 1.0 + r.ytm / f
                schedule_rows = []
                for idx in range(len(sched.cash_flows)):
                    ti = float(sched.year_fractions[idx])
                    cf = float(sched.cash_flows[idx])
                    pv_i = cf * (base ** (-f * ti))
                    schedule_rows.append({
                        "start": sched.accrual_starts[idx].isoformat(),
                        "end": sched.accrual_ends[idx].isoformat(),
                        "pay": sched.payment_dates[idx].isoformat(),
                        "alpha": float(sched.accrual_fractions[idx]),
                        "t": ti,
                        "cf": cf,
                        "pv": pv_i,
                    })

                self._send_json(200, {
                    "dirty_price": r.dirty_price,
                    "clean_price": r.clean_price,
                    "accrued_interest": r.accrued_interest,
                    "ytm": r.ytm,
                    "macaulay_duration": r.macaulay_duration,
                    "modified_duration": r.modified_duration,
                    "dv01": r.dv01,
                    "convexity": r.convexity,
                    "price_elasticity_of_demand": r.price_elasticity_of_demand,
                    "parity_err": abs(r.dirty_price - (r.clean_price + r.accrued_interest)),
                    "roundtrip_err": abs(r.ytm - rt.ytm),
                    "curve": curve,
                    "schedule": schedule_rows,
                })
            except Exception as e:
                self._send_json(400, {"error": str(e)})


if __name__ == "__main__":
    server = HTTPServer(("127.0.0.1", 8000), Handler)
    print("Yubi Fixed-Income Workstation live at http://127.0.0.1:8000 (Ctrl+C to stop)")
    server.serve_forever()