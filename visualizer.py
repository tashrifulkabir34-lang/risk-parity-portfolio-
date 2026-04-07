"""
visualizer.py
-------------
Generates a self-contained HTML tearsheet for the Risk Parity project.

Charts produced
---------------
1. Cumulative NAV comparison (RP vs 60/40 vs EW)
2. Drawdown comparison
3. Risk Parity weight allocation over time
4. Risk contributions (%) at final rebalance
5. Rolling 12-month Sharpe comparison
6. Asset correlation heatmap (full sample)
7. Turnover analysis
8. Return distribution comparison

All data is embedded as JSON so the file is fully portable.

PEP 8 compliant | fully documented | error-checked
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _series_to_json(s: pd.Series) -> dict:
    return {
        "dates": [str(d.date()) for d in s.index],
        "values": [round(float(v), 6) for v in s.values],
    }


def _df_to_json(df: pd.DataFrame) -> dict:
    return {
        "dates": [str(d.date()) for d in df.index],
        "columns": list(df.columns),
        "data": [[round(float(v), 6) for v in row] for row in df.values],
    }


def _rolling_sharpe(nav: pd.Series, window: int = 252, rf_daily: float = 0.05 / 252) -> pd.Series:
    rets = nav.pct_change().dropna()
    excess = rets - rf_daily
    roll = excess.rolling(window)
    return (roll.mean() / roll.std() * np.sqrt(252)).dropna()


def _drawdown_series(nav: pd.Series) -> pd.Series:
    return nav / nav.cummax() - 1


# ---------------------------------------------------------------------------
# Main tearsheet builder
# ---------------------------------------------------------------------------


def build_tearsheet(
    results: list,             # list[BacktestResult]
    returns_full: pd.DataFrame,
    output_path: str = "outputs/risk_parity_tearsheet.html",
    oos_start: str = "2020-01-01",
) -> Path:
    """Generate the self-contained HTML tearsheet.

    Parameters
    ----------
    results : list[BacktestResult]
        Ordered list; results[0] must be the risk-parity strategy.
    returns_full : pd.DataFrame
        Full daily return series (in-sample + out-of-sample).
    output_path : str
        Relative or absolute path for the output HTML file.
    oos_start : str
        ISO date marking the start of the OOS window (shown as a shaded
        region on the NAV chart).

    Returns
    -------
    Path
        Absolute path to the generated file.
    """
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    # ---- Serialise NAVs --------------------------------------------------
    nav_data = {r.name: _series_to_json(r.nav) for r in results}

    # ---- Drawdowns -------------------------------------------------------
    dd_data = {r.name: _series_to_json(_drawdown_series(r.nav)) for r in results}

    # ---- RP weights over time --------------------------------------------
    rp = results[0]
    weights_data = _df_to_json(rp.weights) if not rp.weights.empty else {}

    # ---- Risk contributions (latest rebalance) ---------------------------
    if not rp.risk_contribs.empty:
        last_rc = rp.risk_contribs.iloc[-1]
        rc_labels = list(last_rc.index)
        rc_values = [round(float(v) * 100, 2) for v in last_rc.values]
    else:
        rc_labels, rc_values = [], []

    # ---- Rolling Sharpe --------------------------------------------------
    roll_sharpe = {}
    for r in results:
        rs = _rolling_sharpe(r.nav)
        if not rs.empty:
            roll_sharpe[r.name] = _series_to_json(rs)

    # ---- Correlation heatmap --------------------------------------------
    corr = returns_full.corr()
    corr_data = {
        "labels": list(corr.columns),
        "matrix": [[round(float(v), 3) for v in row] for row in corr.values],
    }

    # ---- Turnover --------------------------------------------------------
    turnover_data = _series_to_json(rp.turnover * 100) if not rp.turnover.empty else {}

    # ---- Metrics table ---------------------------------------------------
    metrics_json = {r.name: r.metrics for r in results}

    # ---- Return distributions --------------------------------------------
    dist_data = {}
    for r in results:
        rets = r.nav.pct_change().dropna() * 100
        dist_data[r.name] = {
            "values": [round(float(v), 4) for v in rets.values],
            "dates": [str(d.date()) for d in rets.index],
        }

    # ---- All ticker names -----------------------------------------------
    tickers_desc = {
        "SPY": "US Equities (S&P 500)",
        "EFA": "Developed Intl Equities",
        "EEM": "Emerging Market Equities",
        "TLT": "US Long-Term Bonds (20yr+)",
        "IEF": "US Intermediate Bonds (7-10yr)",
        "GLD": "Gold",
        "GSG": "Broad Commodities",
        "TIP": "US TIPS",
    }

    data_blob = json.dumps(
        {
            "nav": nav_data,
            "drawdown": dd_data,
            "weights": weights_data,
            "rc_labels": rc_labels,
            "rc_values": rc_values,
            "roll_sharpe": roll_sharpe,
            "corr": corr_data,
            "turnover": turnover_data,
            "metrics": metrics_json,
            "dist": dist_data,
            "oos_start": oos_start,
            "tickers_desc": tickers_desc,
        },
        separators=(",", ":"),
    )

    html = _build_html(data_blob)
    out.write_text(html, encoding="utf-8")
    logger.info("Tearsheet written to: %s", out.resolve())
    return out.resolve()


# ---------------------------------------------------------------------------
# HTML template
# ---------------------------------------------------------------------------


def _build_html(data_blob: str) -> str:  # noqa: C901
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8"/>
<meta name="viewport" content="width=device-width,initial-scale=1.0"/>
<title>Risk Parity Portfolio — Tearsheet</title>
<script src="https://cdnjs.cloudflare.com/ajax/libs/Chart.js/4.4.1/chart.umd.min.js"></script>
<style>
  :root {{
    --bg: #0d1117;
    --card: #161b22;
    --border: #30363d;
    --accent: #58a6ff;
    --accent2: #f78166;
    --accent3: #56d364;
    --accent4: #d2a8ff;
    --text: #c9d1d9;
    --muted: #8b949e;
    --rp-color: #58a6ff;
    --bench-color: #f78166;
    --ew-color: #56d364;
  }}
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  body {{ background: var(--bg); color: var(--text); font-family: 'SF Mono', 'Cascadia Code', monospace; }}
  header {{
    background: linear-gradient(135deg, #0d1117 0%, #1c2128 100%);
    border-bottom: 1px solid var(--border);
    padding: 32px 48px;
  }}
  header h1 {{ font-size: 2rem; color: #fff; letter-spacing: -0.5px; }}
  header p {{ color: var(--muted); margin-top: 6px; font-size: 0.85rem; }}
  .badge {{
    display: inline-block; background: var(--accent); color: #000;
    font-size: 0.7rem; font-weight: 700; padding: 2px 8px;
    border-radius: 20px; margin-left: 12px; vertical-align: middle;
  }}
  .container {{ max-width: 1400px; margin: 0 auto; padding: 32px 24px; }}
  .grid-2 {{ display: grid; grid-template-columns: 1fr 1fr; gap: 20px; margin-bottom: 20px; }}
  .grid-3 {{ display: grid; grid-template-columns: 1fr 1fr 1fr; gap: 20px; margin-bottom: 20px; }}
  .grid-1 {{ margin-bottom: 20px; }}
  .card {{
    background: var(--card); border: 1px solid var(--border);
    border-radius: 10px; padding: 20px;
  }}
  .card h3 {{ font-size: 0.78rem; text-transform: uppercase; letter-spacing: 1px; color: var(--muted); margin-bottom: 16px; }}
  canvas {{ width: 100% !important; max-height: 300px; }}
  .metrics-grid {{ display: grid; grid-template-columns: repeat(3,1fr); gap: 16px; margin-bottom: 20px; }}
  .metric-card {{
    background: var(--card); border: 1px solid var(--border);
    border-radius: 10px; padding: 16px 20px;
  }}
  .metric-card .label {{ font-size: 0.72rem; color: var(--muted); text-transform: uppercase; letter-spacing: 0.8px; }}
  .metric-card .val {{ font-size: 1.5rem; font-weight: 700; color: #fff; margin-top: 4px; }}
  .metric-card .sub {{ font-size: 0.72rem; color: var(--muted); margin-top: 2px; }}
  .metric-card.highlight {{ border-color: var(--accent); }}
  .section-title {{
    font-size: 0.7rem; text-transform: uppercase; letter-spacing: 1.5px;
    color: var(--muted); margin-bottom: 16px; padding-bottom: 8px;
    border-bottom: 1px solid var(--border);
  }}
  table {{ width: 100%; border-collapse: collapse; font-size: 0.8rem; }}
  th {{ color: var(--muted); font-weight: 600; text-align: left; padding: 8px 12px; border-bottom: 1px solid var(--border); }}
  td {{ padding: 8px 12px; border-bottom: 1px solid #21262d; }}
  tr:last-child td {{ border-bottom: none; }}
  .tag {{ background: #21262d; border-radius: 4px; padding: 2px 6px; font-size: 0.7rem; }}
  footer {{ text-align: center; padding: 24px; color: var(--muted); font-size: 0.72rem; border-top: 1px solid var(--border); }}
  .oos-label {{
    display:inline-block; background:#f78166; color:#000;
    font-size:0.65rem; padding:1px 6px; border-radius:3px;
    font-weight:700; margin-left:8px; vertical-align:middle;
  }}
</style>
</head>
<body>

<header>
  <h1>Risk Parity Portfolio <span class="badge">PRODUCTION</span></h1>
  <p>Multi-asset risk parity vs 60/40 and equal-weight benchmarks &nbsp;|&nbsp;
     Walk-forward backtest &nbsp;|&nbsp;
     github.com/tashrifulkabir34-lang
  </p>
</header>

<div class="container">

  <!-- Key metrics -->
  <p class="section-title" style="margin-top:8px">Performance Summary</p>
  <div id="metricsBlock"></div>

  <!-- NAV chart -->
  <div class="grid-1">
    <div class="card">
      <h3>Cumulative NAV — Full Period <span class="oos-label">OOS →</span></h3>
      <canvas id="navChart"></canvas>
    </div>
  </div>

  <!-- Drawdown + Rolling Sharpe -->
  <div class="grid-2">
    <div class="card">
      <h3>Drawdown</h3>
      <canvas id="ddChart"></canvas>
    </div>
    <div class="card">
      <h3>Rolling 12-Month Sharpe</h3>
      <canvas id="sharpeChart"></canvas>
    </div>
  </div>

  <!-- Weights + Risk Contrib -->
  <div class="grid-2">
    <div class="card">
      <h3>Risk Parity — Weight Allocation Over Time</h3>
      <canvas id="weightsChart"></canvas>
    </div>
    <div class="card">
      <h3>Risk Parity — % Risk Contribution (Latest)</h3>
      <canvas id="rcChart"></canvas>
    </div>
  </div>

  <!-- Correlation + Turnover -->
  <div class="grid-2">
    <div class="card">
      <h3>Asset Correlation Heatmap</h3>
      <canvas id="corrChart" style="max-height:320px"></canvas>
    </div>
    <div class="card">
      <h3>Risk Parity — One-Way Turnover (%)</h3>
      <canvas id="turnoverChart"></canvas>
    </div>
  </div>

  <!-- Return distribution -->
  <div class="grid-1">
    <div class="card">
      <h3>Daily Return Distribution</h3>
      <canvas id="distChart"></canvas>
    </div>
  </div>

  <!-- Full metrics table -->
  <div class="card" style="margin-bottom:20px">
    <h3>Full Metrics Table</h3>
    <div id="metricsTable"></div>
  </div>

</div>

<footer>
  Risk Parity Portfolio &bull; tashrifulkabir34-lang &bull;
  Built with Python · Riskfolio-Lib · scipy · numpy &bull;
  Not financial advice
</footer>

<script>
const RAW = {data_blob};

const COLORS = {{
  "Risk Parity":      "#58a6ff",
  "60/40 Benchmark":  "#f78166",
  "Equal Weight":     "#56d364",
}};

const ASSET_COLORS = [
  "#58a6ff","#f78166","#56d364","#d2a8ff",
  "#ffa657","#79c0ff","#ff7b72","#3fb950"
];

Chart.defaults.color = "#8b949e";
Chart.defaults.borderColor = "#30363d";
Chart.defaults.font.family = "'SF Mono','Cascadia Code',monospace";
Chart.defaults.font.size = 11;

function parseDate(s) {{ return new Date(s); }}

// ---- NAV Chart --------------------------------------------------------
(function() {{
  const ctx = document.getElementById("navChart").getContext("2d");
  const datasets = Object.entries(RAW.nav).map(([name, d]) => ({{
    label: name,
    data: d.dates.map((dt,i) => ({{x: dt, y: d.values[i]}})),
    borderColor: COLORS[name],
    borderWidth: name === "Risk Parity" ? 2.5 : 1.5,
    pointRadius: 0,
    tension: 0.3,
    fill: false,
  }}));

  new Chart(ctx, {{
    type: "line",
    data: {{ datasets }},
    options: {{
      responsive: true, maintainAspectRatio: true,
      parsing: false,
      scales: {{
        x: {{ type:"time", time:{{ unit:"year" }}, grid:{{color:"#21262d"}} }},
        y: {{ grid:{{color:"#21262d"}}, ticks:{{callback: v => v.toFixed(2)}} }}
      }},
      plugins: {{
        legend: {{ position:"top" }},
        annotation: {{ annotations: {{
          oos: {{
            type:"line", xMin: RAW.oos_start, xMax: RAW.oos_start,
            borderColor:"#f78166", borderWidth:1.5,
            borderDash:[5,5],
            label:{{ content:"OOS start", display:true, color:"#f78166", font:{{size:10}} }}
          }}
        }} }}
      }}
    }}
  }});
}})();

// ---- Drawdown Chart ---------------------------------------------------
(function() {{
  const ctx = document.getElementById("ddChart").getContext("2d");
  const datasets = Object.entries(RAW.drawdown).map(([name,d]) => ({{
    label: name,
    data: d.dates.map((dt,i) => ({{x:dt, y:d.values[i]*100}})),
    borderColor: COLORS[name], borderWidth:1.5,
    pointRadius:0, fill:true,
    backgroundColor: COLORS[name]+"18",
    tension:0.2,
  }}));
  new Chart(ctx, {{
    type:"line", data:{{datasets}},
    options:{{
      responsive:true, maintainAspectRatio:true, parsing:false,
      scales:{{
        x:{{type:"time",time:{{unit:"year"}},grid:{{color:"#21262d"}}}},
        y:{{grid:{{color:"#21262d"}},ticks:{{callback:v=>v.toFixed(1)+"%"}}}}
      }},
      plugins:{{legend:{{position:"top"}}}}
    }}
  }});
}})();

// ---- Rolling Sharpe ---------------------------------------------------
(function() {{
  const ctx = document.getElementById("sharpeChart").getContext("2d");
  const datasets = Object.entries(RAW.roll_sharpe).map(([name,d]) => ({{
    label:name,
    data:d.dates.map((dt,i)=>({{x:dt,y:d.values[i]}})),
    borderColor:COLORS[name],borderWidth:1.5,pointRadius:0,fill:false,tension:0.3,
  }}));
  new Chart(ctx,{{
    type:"line",data:{{datasets}},
    options:{{
      responsive:true,maintainAspectRatio:true,parsing:false,
      scales:{{
        x:{{type:"time",time:{{unit:"year"}},grid:{{color:"#21262d"}}}},
        y:{{grid:{{color:"#21262d"}},ticks:{{callback:v=>v.toFixed(2)}}}}
      }},
      plugins:{{legend:{{position:"top"}}}}
    }}
  }});
}})();

// ---- Stacked Weight Chart ---------------------------------------------
(function() {{
  if(!RAW.weights || !RAW.weights.dates) return;
  const cols = RAW.weights.columns;
  const ctx = document.getElementById("weightsChart").getContext("2d");
  const datasets = cols.map((col,ci) => ({{
    label:col,
    data: RAW.weights.dates.map((dt,ri)=>({{x:dt,y:RAW.weights.data[ri][ci]*100}})),
    borderColor:ASSET_COLORS[ci%8],
    backgroundColor:ASSET_COLORS[ci%8]+"99",
    fill:"stack",borderWidth:1,pointRadius:0,tension:0.3,
  }}));
  new Chart(ctx,{{
    type:"line",data:{{datasets}},
    options:{{
      responsive:true,maintainAspectRatio:true,parsing:false,
      scales:{{
        x:{{type:"time",time:{{unit:"year"}},grid:{{color:"#21262d"}}}},
        y:{{grid:{{color:"#21262d"}},stacked:true,ticks:{{callback:v=>v.toFixed(0)+"%"}},max:100}}
      }},
      plugins:{{legend:{{position:"top"}}}}
    }}
  }});
}})();

// ---- Risk Contribution Bar --------------------------------------------
(function() {{
  const ctx = document.getElementById("rcChart").getContext("2d");
  new Chart(ctx,{{
    type:"bar",
    data:{{
      labels:RAW.rc_labels,
      datasets:[{{
        label:"Risk Contribution (%)",
        data:RAW.rc_values,
        backgroundColor:ASSET_COLORS.slice(0,RAW.rc_labels.length),
        borderRadius:4,
      }}]
    }},
    options:{{
      indexAxis:"y",responsive:true,maintainAspectRatio:true,
      scales:{{
        x:{{grid:{{color:"#21262d"}},ticks:{{callback:v=>v.toFixed(1)+"%"}}}},
        y:{{grid:{{color:"#21262d"}}}}
      }},
      plugins:{{legend:{{display:false}}}}
    }}
  }});
}})();

// ---- Correlation Heatmap (scatter) ------------------------------------
(function() {{
  const corr = RAW.corr;
  const labels = corr.labels;
  const n = labels.length;
  const ctx = document.getElementById("corrChart").getContext("2d");

  // Build scatter dataset (one point per cell)
  const pts = [];
  corr.matrix.forEach((row,i) => {{
    row.forEach((val,j) => {{ pts.push({{x:j,y:i,v:val}}); }});
  }});

  function corrColor(v) {{
    if(v >= 0) {{
      const t = Math.min(1,v); const b = Math.round((1-t)*0x16+t*0x58);
      return `rgba(88,166,255,${{0.15+t*0.85}})`;
    }} else {{
      const t = Math.min(1,-v);
      return `rgba(247,129,102,${{0.15+t*0.85}})`;
    }}
  }}

  new Chart(ctx,{{
    type:"scatter",
    data:{{datasets:[{{
      data:pts,
      pointStyle:"rect",
      backgroundColor:pts.map(p=>corrColor(p.v)),
      pointRadius:22,
      borderWidth:0,
    }}]}},
    options:{{
      responsive:true,maintainAspectRatio:false,
      scales:{{
        x:{{min:-0.5,max:n-0.5,ticks:{{callback:(_,i)=>labels[i]||""}},grid:{{color:"#21262d"}}}},
        y:{{min:-0.5,max:n-0.5,ticks:{{callback:(_,i)=>labels[i]||""}},grid:{{color:"#21262d"}}}}
      }},
      plugins:{{legend:{{display:false}},
        tooltip:{{callbacks:{{label:ctx=>labels[ctx.raw.y]+" / "+labels[ctx.raw.x]+": "+ctx.raw.v.toFixed(3)}}}}
      }}
    }}
  }});
}})();

// ---- Turnover ---------------------------------------------------------
(function() {{
  if(!RAW.turnover || !RAW.turnover.dates) return;
  const ctx = document.getElementById("turnoverChart").getContext("2d");
  new Chart(ctx,{{
    type:"bar",
    data:{{
      labels:RAW.turnover.dates,
      datasets:[{{
        label:"One-Way Turnover (%)",
        data:RAW.turnover.values,
        backgroundColor:"#58a6ff66",borderColor:"#58a6ff",borderWidth:1,borderRadius:3,
      }}]
    }},
    options:{{
      responsive:true,maintainAspectRatio:true,
      scales:{{
        x:{{grid:{{color:"#21262d"}},ticks:{{maxTicksLimit:12}}}},
        y:{{grid:{{color:"#21262d"}},ticks:{{callback:v=>v.toFixed(1)+"%"}}}}
      }},
      plugins:{{legend:{{display:false}}}}
    }}
  }});
}})();

// ---- Distribution Chart -----------------------------------------------
(function() {{
  const ctx = document.getElementById("distChart").getContext("2d");
  function histogram(values, bins=60) {{
    const mn=Math.min(...values), mx=Math.max(...values);
    const step=(mx-mn)/bins;
    const counts=new Array(bins).fill(0);
    const edges=Array.from({{length:bins}},(_,i)=>mn+i*step);
    values.forEach(v=>{{
      let bi=Math.floor((v-mn)/step);
      if(bi>=bins)bi=bins-1;
      counts[bi]++;
    }});
    return {{edges,counts}};
  }}
  const datasets=Object.entries(RAW.dist).map(([name,d])=>{{
    const h=histogram(d.values);
    return {{
      label:name,
      data:h.edges.map((e,i)=>({{x:e,y:h.counts[i]}})),
      borderColor:COLORS[name],backgroundColor:COLORS[name]+"40",
      fill:true,borderWidth:1.5,pointRadius:0,tension:0.4,type:"line",
    }};
  }});
  new Chart(ctx,{{
    data:{{datasets}},
    options:{{
      responsive:true,maintainAspectRatio:true,parsing:false,
      scales:{{
        x:{{grid:{{color:"#21262d"}},ticks:{{callback:v=>v.toFixed(1)+"%"}}}},
        y:{{grid:{{color:"#21262d"}},title:{{display:true,text:"Frequency"}}}}
      }},
      plugins:{{legend:{{position:"top"}}}}
    }}
  }});
}})();

// ---- Metrics block ----------------------------------------------------
(function() {{
  const strats = Object.keys(RAW.metrics);
  const rp = RAW.metrics["Risk Parity"] || {{}};

  // Top KPI cards (RP only)
  const kpis = [
    ["CAGR", rp["CAGR"], "Compounded Annual Growth Rate"],
    ["Sharpe", rp["Sharpe Ratio"], "Annualised Sharpe Ratio"],
    ["Max Drawdown", rp["Max Drawdown"], "Peak-to-Trough"],
    ["Volatility", rp["Volatility (Ann.)"], "Annualised Std Dev"],
    ["Sortino", rp["Sortino Ratio"], "Downside-adjusted return"],
    ["CVaR 95%", rp["CVaR (95%, Daily)"], "Expected Shortfall"],
  ];

  const kpiHtml = kpis.map(([k,v,sub]) =>
    `<div class="metric-card ${{k==="CAGR"||k==="Sharpe"?"highlight":""}}">
       <div class="label">${{k}}</div>
       <div class="val">${{v||"—"}}</div>
       <div class="sub">${{sub}}</div>
     </div>`
  ).join("");

  document.getElementById("metricsBlock").innerHTML =
    `<div class="metrics-grid" style="margin-bottom:20px">${{kpiHtml}}</div>`;

  // Full table
  const allKeys = Object.keys(rp);
  const rows = allKeys.map(k =>
    `<tr><td>${{k}}</td>` +
    strats.map(s=>`<td>${{RAW.metrics[s]?.[k]||"—"}}</td>`).join("") +
    `</tr>`
  ).join("");

  document.getElementById("metricsTable").innerHTML =
    `<table>
       <thead><tr><th>Metric</th>${{strats.map(s=>`<th>${{s}}</th>`).join("")}}</tr></thead>
       <tbody>${{rows}}</tbody>
     </table>`;
}})();
</script>
</body>
</html>"""
