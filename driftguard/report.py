"""Render an HTML monitoring dashboard with charts and tables."""

from __future__ import annotations

import base64
import io
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
from jinja2 import Template  # noqa: E402

from .data import SCENARIOS  # noqa: E402
from .detectors import PSI_ALERT, PSI_WARNING  # noqa: E402
from .mitigation import StrategyResult  # noqa: E402

COLORS = {"static": "#9aa5b1", "periodic": "#3b82f6", "drift_triggered": "#10b981", "weighted": "#f59e0b"}
LABELS = {"static": "Static (never retrain)", "periodic": "Periodic (every 3 months)",
          "drift_triggered": "Drift triggered", "weighted": "Drift triggered, recency weighted"}


def _png(fig) -> str:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=130, bbox_inches="tight")
    plt.close(fig)
    return base64.b64encode(buf.getvalue()).decode()


def _style(ax, title: str, ylabel: str):
    ax.set_title(title, loc="left", fontsize=11, fontweight="bold")
    ax.set_xlabel("Month in production")
    ax.set_ylabel(ylabel)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", alpha=0.25)


def psi_heatmap(results: dict[str, StrategyResult]) -> str:
    frame = pd.concat([r.as_frame() for r in results["static"].reports])
    pivot = frame.pivot(index="feature", columns="month", values="psi")
    fig, ax = plt.subplots(figsize=(8, 3.2))
    im = ax.imshow(pivot.values, aspect="auto", cmap="RdYlGn_r", vmin=0, vmax=0.5)
    ax.set_yticks(range(len(pivot.index)), pivot.index)
    ax.set_xticks(range(len(pivot.columns)), pivot.columns)
    for (i, j), v in pd.DataFrame(pivot.values).stack().items():
        ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=7,
                color="white" if v > 0.3 else "#111")
    fig.colorbar(im, ax=ax, label="PSI")
    ax.set_title("Population Stability Index by feature (static model)", loc="left", fontsize=11, fontweight="bold")
    ax.set_xlabel("Month in production")
    return _png(fig)


def auc_chart(results: dict[str, StrategyResult], drift_start: int) -> str:
    fig, ax = plt.subplots(figsize=(8, 3.4))
    for name, res in results.items():
        ax.plot(range(len(res.aucs)), res.aucs, marker="o", ms=4, lw=2, color=COLORS[name], label=LABELS[name])
        for mth in res.retrain_months:
            ax.scatter(mth, res.aucs[mth], s=90, facecolors="none", edgecolors=COLORS[name], lw=1.6)
    if drift_start < len(results["static"].aucs):
        ax.axvspan(drift_start - 0.5, len(results["static"].aucs) - 0.5, color="#fee2e2", alpha=0.5, label="Drift period")
    _style(ax, "Model AUC per month (circles mark retraining)", "ROC AUC")
    ax.legend(fontsize=8, frameon=False, loc="lower left")
    return _png(fig)


def max_psi_chart(results: dict[str, StrategyResult]) -> str:
    reports = results["static"].reports
    fig, ax = plt.subplots(figsize=(8, 2.8))
    vals = [r.max_psi for r in reports]
    colors = ["#ef4444" if v >= PSI_ALERT else "#f59e0b" if v >= PSI_WARNING else "#10b981" for v in vals]
    ax.bar(range(len(vals)), vals, color=colors)
    ax.axhline(PSI_ALERT, color="#ef4444", ls="--", lw=1)
    ax.axhline(PSI_WARNING, color="#f59e0b", ls="--", lw=1)
    _style(ax, "Highest feature PSI each month (dashed lines: warning 0.10, alert 0.25)", "max PSI")
    return _png(fig)


TEMPLATE = Template("""<!DOCTYPE html><html><head><meta charset="utf-8"><title>DriftGuard: {{ scenario.name }}</title>
<style>
body{font-family:Inter,Segoe UI,Arial,sans-serif;margin:0;background:#f5f7fa;color:#1f2933}
header{background:#0f172a;color:#fff;padding:22px 36px}
header h1{margin:0;font-size:22px} header p{margin:6px 0 0;color:#cbd5e1;font-size:14px}
nav{background:#1e293b;padding:8px 36px} nav a{color:#93c5fd;margin-right:18px;font-size:13px;text-decoration:none}
nav a.on{color:#fff;font-weight:600}
main{padding:24px 36px;max-width:1100px}
.cards{display:grid;grid-template-columns:repeat(4,1fr);gap:14px;margin-bottom:18px}
.card{background:#fff;border-radius:10px;padding:14px 16px;box-shadow:0 1px 3px rgba(0,0,0,.08)}
.card .k{font-size:12px;color:#64748b;text-transform:uppercase;letter-spacing:.5px}
.card .v{font-size:24px;font-weight:700;margin-top:4px}
.panel{background:#fff;border-radius:10px;padding:16px;margin-bottom:16px;box-shadow:0 1px 3px rgba(0,0,0,.08)}
.panel img{max-width:100%}
table{border-collapse:collapse;width:100%;font-size:13px}
th,td{padding:7px 10px;border-bottom:1px solid #e5e7eb;text-align:left}
th{background:#f8fafc;color:#475569}
.ok{color:#059669;font-weight:600}.warning{color:#d97706;font-weight:600}.alert{color:#dc2626;font-weight:600}
.best{background:#ecfdf5}
</style></head><body>
<header><h1>DriftGuard monitoring dashboard</h1><p>Scenario: <b>{{ scenario.name }}</b>. {{ scenario.description }}</p></header>
<nav>{% for s in all_scenarios %}<a href="{{ s }}.html" class="{{ 'on' if s == scenario.name else '' }}">{{ s }}</a>{% endfor %}</nav>
<main>
<div class="cards">
<div class="card"><div class="k">Months monitored</div><div class="v">{{ months }}</div></div>
<div class="card"><div class="k">Data drift alarms</div><div class="v">{{ data_alarms }}</div></div>
<div class="card"><div class="k">Worst static AUC</div><div class="v">{{ "%.3f"|format(worst_auc) }}</div></div>
<div class="card"><div class="k">Best strategy</div><div class="v" style="font-size:17px">{{ best_label }}</div></div>
</div>
<div class="panel"><img src="data:image/png;base64,{{ auc_png }}"></div>
<div class="panel"><img src="data:image/png;base64,{{ maxpsi_png }}"></div>
<div class="panel"><img src="data:image/png;base64,{{ heat_png }}"></div>
<div class="panel"><h3>Mitigation strategies compared</h3><table>
<tr><th>Strategy</th><th>Mean AUC</th><th>Mean AUC after drift starts</th><th>Retrains</th><th>Retrained in months</th></tr>
{% for r in table %}<tr class="{{ 'best' if r.best else '' }}"><td>{{ r.label }}</td><td>{{ "%.3f"|format(r.mean) }}</td><td>{{ "%.3f"|format(r.after) }}</td><td>{{ r.retrains }}</td><td>{{ r.months }}</td></tr>{% endfor %}
</table></div>
<div class="panel"><h3>Feature drift in the final month</h3><table>
<tr><th>Feature</th><th>Type</th><th>PSI</th><th>Jensen Shannon</th><th>Test</th><th>p value</th><th>Status</th></tr>
{% for f in last %}<tr><td>{{ f.feature }}</td><td>{{ f.kind }}</td><td>{{ "%.3f"|format(f.psi) }}</td><td>{{ "%.3f"|format(f.js) }}</td><td>{{ f.test }}</td><td>{{ "%.2g"|format(f.p_value) }}</td><td class="{{ f.severity }}">{{ f.severity }}</td></tr>{% endfor %}
</table></div>
</main></body></html>""")


def render(scenario: str, results: dict[str, StrategyResult], out_dir: Path) -> Path:
    sc = SCENARIOS[scenario]
    static = results["static"]
    start = min(sc.drift_start, len(static.aucs))
    rows = []
    for name, res in results.items():
        after = res.aucs[start:] or res.aucs
        rows.append({"name": name, "label": LABELS[name], "mean": res.mean_auc, "after": sum(after) / len(after),
                     "retrains": res.retrains, "months": ", ".join(map(str, res.retrain_months)) or "none"})
    best = max(rows, key=lambda r: (round(r["after"], 3), -r["retrains"]))
    for r in rows:
        r["best"] = r is best
    html = TEMPLATE.render(
        scenario=sc, all_scenarios=list(SCENARIOS), months=len(static.aucs),
        data_alarms=sum(r.data_alarm for r in static.reports), worst_auc=min(static.aucs),
        best_label=best["label"], auc_png=auc_chart(results, sc.drift_start),
        maxpsi_png=max_psi_chart(results), heat_png=psi_heatmap(results), table=rows,
        last=sorted(static.reports[-1].features, key=lambda f: -f.psi),
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{scenario}.html"
    path.write_text(html, encoding="utf-8")
    return path
