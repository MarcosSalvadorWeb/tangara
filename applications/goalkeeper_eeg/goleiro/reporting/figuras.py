"""Figuras do projeto, com as paletas do tangara (aves do Brasil para dados, institucional para títulos)."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.patches import Circle, Polygon  # noqa: E402
from scipy.interpolate import RBFInterpolator  # noqa: E402
from sklearn.metrics import roc_curve  # noqa: E402

from tangara import palettes as pal  # noqa: E402

from .. import config as C  # noqa: E402

AVES = pal.AVES
INST = pal.INSTITUCIONAL
COR_DIR = {"Esquerda": AVES[0], "Meio": AVES[2], "Direita": AVES[1]}
COR_REG = {"Frontal": AVES[0], "Central": AVES[2], "Temporal": AVES[3], "Parietal": AVES[4], "Occipital": AVES[6]}
SEQ = pal.bird_cmap("saira")
DIV = pal.bird_cmap("arara_guara")

plt.rcParams.update({
    "figure.dpi": 110, "savefig.dpi": 200, "savefig.bbox": "tight", "font.size": 9,
    "axes.titlesize": 10, "axes.labelsize": 9, "axes.spines.top": False, "axes.spines.right": False,
    "axes.titleweight": "bold", "axes.titlecolor": INST["deep_teal"], "axes.prop_cycle": plt.cycler(color=AVES),
    "font.family": "DejaVu Sans", "legend.frameon": False,
})

# posições 2D aproximadas no sistema 10-20 (nariz para cima, esquerda do sujeito à esquerda)
POS = {
    "Fp1": (-0.12, 0.38), "Fp2": (0.12, 0.38), "Fz": (0, 0.2), "F3": (-0.16, 0.22), "F4": (0.16, 0.22),
    "F7": (-0.32, 0.25), "F8": (0.32, 0.25), "FC1": (-0.09, 0.1), "FC2": (0.09, 0.1), "FC5": (-0.27, 0.12),
    "FC6": (0.27, 0.12), "FT9": (-0.42, 0.15), "FT10": (0.42, 0.15), "Cz": (0, 0), "C3": (-0.2, 0),
    "C4": (0.2, 0), "T7": (-0.38, 0), "T8": (0.38, 0), "CP1": (-0.09, -0.1), "CP2": (0.09, -0.1),
    "CP5": (-0.27, -0.12), "CP6": (0.27, -0.12), "TP9": (-0.42, -0.15), "TP10": (0.42, -0.15),
    "Pz": (0, -0.2), "P3": (-0.16, -0.22), "P4": (0.16, -0.22), "P7": (-0.32, -0.25), "P8": (0.32, -0.25),
    "O1": (-0.12, -0.38), "Oz": (0, -0.4), "O2": (0.12, -0.38),
}
R_CABECA = 0.46


def salvar(fig, nome: str, *pastas: Path):
    """Salva PNG na pasta de resultados e PDF na pasta de figuras do artigo."""
    for p in pastas:
        p.mkdir(parents=True, exist_ok=True)
        fig.savefig(p / f"{nome}.png")
    C.FIGS_ARTIGO.mkdir(parents=True, exist_ok=True)
    fig.savefig(C.FIGS_ARTIGO / f"{nome}.pdf")
    plt.close(fig)


def cabeca(ax, lw=1.0):
    ax.add_patch(Circle((0, 0), R_CABECA, fill=False, lw=lw, color="#444"))
    ax.add_patch(Polygon([[-0.05, R_CABECA - 0.005], [0, R_CABECA + 0.06], [0.05, R_CABECA - 0.005]],
                         closed=False, fill=False, lw=lw, color="#444"))
    for s in (-1, 1):
        ax.add_patch(Polygon([[s * R_CABECA, 0.06], [s * (R_CABECA + 0.03), 0.04], [s * (R_CABECA + 0.03), -0.04],
                              [s * R_CABECA, -0.06]], closed=False, fill=False, lw=lw, color="#444"))
    ax.set_xlim(-0.56, 0.56)
    ax.set_ylim(-0.52, 0.56)
    ax.set_aspect("equal")
    ax.axis("off")


def topomapa(ax, valores: pd.Series, cmap=SEQ, vmin=None, vmax=None, rotulos=True, destaque=None):
    nomes = [e for e in valores.index if e in POS]
    xy = np.array([POS[e] for e in nomes])
    v = valores[nomes].to_numpy(float)
    g = np.linspace(-R_CABECA, R_CABECA, 160)
    GX, GY = np.meshgrid(g, g)
    pts = np.column_stack([GX.ravel(), GY.ravel()])
    Z = RBFInterpolator(xy, v, kernel="thin_plate_spline", smoothing=0.002)(pts).reshape(GX.shape)
    Z[np.hypot(GX, GY) > R_CABECA] = np.nan
    vmin = np.nanmin(v) if vmin is None else vmin
    vmax = np.nanmax(v) if vmax is None else vmax
    im = ax.imshow(Z, extent=(-R_CABECA, R_CABECA, -R_CABECA, R_CABECA), origin="lower", cmap=cmap,
                   vmin=vmin, vmax=vmax, interpolation="bilinear")
    ax.contour(GX, GY, Z, levels=6, colors="k", linewidths=0.3, alpha=0.4)
    ax.scatter(xy[:, 0], xy[:, 1], s=7, c="k", zorder=3)
    if rotulos:
        for e, (x, y) in zip(nomes, xy):
            bold = destaque is not None and e in destaque
            ax.text(x, y + 0.022, e, ha="center", va="bottom", fontsize=5.5 if not bold else 6.5,
                    fontweight="bold" if bold else "normal", color="k")
    cabeca(ax)
    return im


def roc_voluntario(vol, y, P, arquivo):
    fig, ax = plt.subplots(figsize=(3.6, 3.4))
    for j, nome in enumerate(["Esquerda", "Meio", "Direita"]):
        fpr, tpr, _ = roc_curve(y == j, P[:, j])
        ax.plot(fpr, tpr, color=COR_DIR[nome], lw=1.4, label=nome)
    ax.plot([0, 1], [0, 1], ls="--", color="#999", lw=0.8)
    ax.set_xlabel("Taxa de falsos positivos")
    ax.set_ylabel("Taxa de verdadeiros positivos")
    ax.set_title(f"ROC OvR — {vol}")
    ax.legend(loc="lower right", fontsize=7)
    fig.savefig(arquivo)
    plt.close(fig)
