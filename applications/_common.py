"""Helpers shared by the application scripts: output folders, saved reports and figures."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
plt.rcParams.update({"figure.dpi": 110, "savefig.dpi": 160, "font.size": 9, "axes.titlesize": 10,
                     "savefig.bbox": "tight"})


class Output:
    """Collects the text reports and figures of one application in ``applications/output/<name>``."""

    def __init__(self, name: str):
        self.dir = ROOT / "output" / name
        self.dir.mkdir(parents=True, exist_ok=True)
        self.log = open(self.dir / "console_output.txt", "w")
        import datetime

        import tangara

        mode = "FAST (quick check, not for conclusions)" if fast_mode() else "FULL"
        now = datetime.datetime.now().isoformat(timespec="seconds")
        self.meta = {"application": name, "mode": mode, "tangara": tangara.__version__, "run_at": now}
        self.results = {"meta": self.meta}
        self.header = f"[{name} | mode {mode} | tangara {tangara.__version__} | {now}]"
        self.say(self.header)

    def say(self, *objs):
        """Print to the console and to console_output.txt."""
        text = " ".join(str(o) for o in objs)
        print(text)
        self.log.write(text + "\n")
        self.log.flush()

    def report(self, name: str, obj):
        """Save a result's formatted report as <name>.txt and echo it."""
        text = str(obj)
        (self.dir / f"{name}.txt").write_text(self.header + "\n" + text + "\n")
        self.say(text)
        return text

    def fig(self, name: str, fig=None):
        fig = fig or plt.gcf()
        if hasattr(fig, "figure") and not hasattr(fig, "savefig"):
            fig = fig.figure
        fig.savefig(self.dir / f"{name}.pdf")
        fig.savefig(self.dir / f"{name}.png")
        plt.close(fig)

    def save(self, **kw):
        self.results.update(kw)
        with open(self.dir / "results.json", "w") as f:
            json.dump(self.results, f, indent=1, default=_json_default)


def _json_default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (np.bool_,)):
        return bool(o)
    return str(o)


def fast_mode() -> bool:
    return "--fast" in sys.argv
