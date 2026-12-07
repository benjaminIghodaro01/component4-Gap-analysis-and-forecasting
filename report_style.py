import re
import subprocess
import sys
from datetime import datetime
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib import font_manager
import logging

logging.getLogger('matplotlib.font_manager').setLevel(logging.ERROR)

PALETTE = {
    "coral": "#f07a4a",
    "brown": "#2b1d16",
    "amber": "#f2b263",
    "sage": "#8fb585",
    "sand": "#e3c29f",
    "muted": "#7d6a5e",
    "grid": "#ece3dc",
    "cream": "#f5e6dc",
}
SERIES = [PALETTE["coral"], PALETTE["brown"], PALETTE["amber"], PALETTE["sage"], PALETTE["sand"], PALETTE["muted"]]


def setup_style():
    names = {f.name for f in font_manager.fontManager.ttflist}
    family = next((n for n in ("Poppins", "Segoe UI", "Helvetica", "DejaVu Sans") if n in names), "DejaVu Sans")
    plt.rcParams.update({
        "font.family": [family, "DejaVu Sans"],
        "font.size": 10,
        "axes.edgecolor": PALETTE["grid"],
        "axes.labelcolor": PALETTE["brown"],
        "axes.titlecolor": PALETTE["brown"],
        "axes.titlesize": 12,
        "axes.titleweight": "medium",
        "axes.titlelocation": "left",
        "axes.titlepad": 12,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.color": PALETTE["grid"],
        "grid.linewidth": 0.8,
        "xtick.color": PALETTE["muted"],
        "ytick.color": PALETTE["muted"],
        "legend.frameon": False,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "axes.prop_cycle": matplotlib.cycler(color=SERIES),
        "savefig.dpi": 300,
    })


class Reporter:
    def __init__(self, root, component):
        setup_style()
        self.root = Path(root)
        self.component = component
        self.dir = self.root / "reports"
        self.dir.mkdir(exist_ok=True)
        for old in list(self.dir.glob("*.png")) + list(self.dir.glob("*.csv")):
            old.unlink()
        self.index = []
        self.n = 0

    def figure(self, w=8, h=4.6, **kw):
        return plt.subplots(figsize=(w, h), **kw)

    def save(self, fig, name, title, description, sample=False, note=None):
        self.n += 1
        fname = f"{self.n:02d}_{name}.png"
        footer = []
        if sample:
            footer.append("Sample or placeholder data: shows the method, not a finding.")
        if note:
            footer.append(note)
        if footer:
            box = fig.get_tightbbox(fig.canvas.get_renderer())
            fig.text(0.01, box.y0 / fig.get_figheight() - 0.03, "  ".join(footer), fontsize=8, color=PALETTE["coral"] if sample else PALETTE["muted"],
                     ha="left", va="top")
        fig.savefig(self.dir / fname, bbox_inches="tight", facecolor="white")
        plt.close(fig)
        self.index.append({"file": fname, "type": "figure", "title": title, "description": description,
                           "data": "sample/placeholder" if sample else "real"})

    def table(self, df, name, title, description, sample=False):
        fname = f"{name}.csv"
        df.to_csv(self.dir / fname, index=False)
        self.index.append({"file": fname, "type": "table", "title": title, "description": description,
                           "data": "sample/placeholder" if sample else "real"})

    def tests(self):
        result = subprocess.run([sys.executable, "-m", "pytest", "-rA", "-p", "no:cacheprovider", "--color=no"],
                                cwd=self.root, capture_output=True, text=True)
        out = result.stdout + result.stderr
        (self.dir / "test_results.txt").write_text(out, encoding="utf-8")
        counts = {k: 0 for k in ("passed", "failed", "skipped", "error")}
        tail = out.strip().splitlines()[-1] if out.strip() else ""
        for n, k in re.findall(r"(\d+) (passed|failed|skipped|error)", tail):
            counts[k] = int(n)
        rows = [{"test": m.group(2), "result": m.group(1)} for m in re.finditer(r"^(PASSED|FAILED|SKIPPED|ERROR) (\S+)", out, re.M)]
        pd.DataFrame(rows).to_csv(self.dir / "test_cases.csv", index=False)
        summary = pd.DataFrame([{"component": self.component, "run_at": datetime.now().strftime("%Y-%m-%d %H:%M"), **counts}])
        summary.to_csv(self.dir / "test_summary.csv", index=False)
        self.index.append({"file": "test_results.txt", "type": "tests", "title": "Full pytest output",
                           "description": "Every test with its result", "data": "real"})
        self.index.append({"file": "test_cases.csv", "type": "tests", "title": "Test cases", "description": "One row per test", "data": "real"})
        self.index.append({"file": "test_summary.csv", "type": "tests", "title": "Test summary",
                           "description": "Passed, failed and skipped counts", "data": "real"})
        return counts

    def finish(self):
        pd.DataFrame(self.index).to_csv(self.dir / "reports_index.csv", index=False)
        figs = sum(1 for r in self.index if r["type"] == "figure")
        print(f"Wrote {figs} figures and {len(self.index) - figs} tables or test files to {self.dir}")


def pct_axis(ax, axis="x", digits=0):
    fmt = matplotlib.ticker.PercentFormatter(1.0, decimals=digits)
    (ax.xaxis if axis == "x" else ax.yaxis).set_major_formatter(fmt)


def hbar(ax, labels, values, colour=None, fmt="{:.1%}", invert=True):
    colour = colour or PALETTE["coral"]
    bars = ax.barh(range(len(values)), values, color=colour, height=0.62)
    ax.set_yticks(range(len(values)))
    ax.set_yticklabels(labels)
    if invert:
        ax.invert_yaxis()
    ax.grid(axis="y", visible=False)
    span = max([abs(v) for v in values] or [1])
    for b, v in zip(bars, values):
        x = b.get_width()
        ax.text(x + span * 0.01 if v >= 0 else x - span * 0.01, b.get_y() + b.get_height() / 2, fmt.format(v),
                va="center", ha="left" if v >= 0 else "right", fontsize=8, color=PALETTE["brown"])
    return bars
