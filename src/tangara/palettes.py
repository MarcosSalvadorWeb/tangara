"""Colour palettes inspired by Brazilian birds.

The idea follows *fishualize* (Schiettekatte, Brandl & Casey), which builds colour
scales from reef fishes, and the bird-based *feathers*, *Manu*, *tanagR* and
*birdcolors* packages for R. Here every colour comes from a bird of Brazil.

Two kinds of palette are provided.

**The categorical palette** ``"aves"`` (default for every plot of the package): one
colour per bird, eight slots in a fixed order. The order and the lightness of each slot
were checked with a colour-vision-deficiency validator (OKLab distance between
neighbouring slots >= 8 under protanopia and deuteranopia, >= 15 for normal vision,
OKLCH lightness 0.43-0.78 and chroma >= 0.10). A darker-surface version is in
``"aves_escuro"``.

=====  ==================  ===========================================
slot   bird                colour
=====  ==================  ===========================================
1      arara-azul          hyacinth blue of the plumage
2      tucano-toco         orange of the bill
3      saíra-sete-cores    turquoise of the head
4      canário-da-terra    yellow of the plumage
5      colhereiro          pink of the wings
6      papagaio-verdadeiro green of the body
7      beija-flor-violeta  violet of the ear patch
8      guará               scarlet of the plumage
=====  ==================  ===========================================

**Species palettes** (five colours each, ordered dark to light so they interpolate
well): ``"arara_azul"``, ``"tucano_toco"``, ``"saira_sete_cores"``, ``"guara"``,
``"sabia_laranjeira"``, ``"colhereiro"``, ``"beija_flor"``, ``"papagaio"``,
``"tie_sangue"``, ``"canario"``. Use them for continuous scales,
``bird_cmap("guara")``, or for a few categories when the look matters more than
strict separability.

**Sequential and diverging scales** for magnitudes (edge frequencies, Jaccard
matrices) and signs (associations): ``bird_cmap("arara")`` (one hue, light to dark) and
``bird_cmap("arara_guara")`` (blue - neutral grey - scarlet). Sequential scales: ``"arara"``
(blue), ``"tie"`` (red of the tiê-sangue), ``"saira"`` (turquoise), ``"sabia"`` (rufous).

Examples
--------
>>> import tangara as tg
>>> tg.bird_palette()                       # the 8 categorical colours
>>> tg.bird_palette("saira_sete_cores", 7)  # 7 colours interpolated from the species palette
>>> tg.use_birds("tucano_toco")             # matplotlib colour cycle for every new axis
>>> tg.show_birds()                         # figure with every palette
"""

from __future__ import annotations

from typing import Dict, List, Optional

import numpy as np

# --------------------------------------------------------------------------- categorical
AVES: List[str] = ["#306FD6", "#EF7A1B", "#00A58D", "#DEA001", "#E8759E", "#2C993C", "#7A52D9", "#E3384A"]
AVES_ESCURO: List[str] = ["#3D80E8", "#EA701D", "#00A68C", "#C98C00", "#E3558F", "#2FAE45", "#9A83EF", "#EC505E"]
AVES_NOMES: List[str] = ["arara-azul", "tucano-toco", "saíra-sete-cores", "canário-da-terra", "colhereiro",
                         "papagaio-verdadeiro", "beija-flor-violeta", "guará"]

# --------------------------------------------------------------------------- species (dark -> light)
SPECIES: Dict[str, List[str]] = {
    "arara_azul": ["#0B1F5C", "#1E3B8B", "#306FD6", "#7BA7F0", "#F6D643"],
    "tucano_toco": ["#141414", "#C3410D", "#EF7A1B", "#FBBF23", "#FFF7D6"],
    "saira_sete_cores": ["#0F3A43", "#206FB2", "#00A58D", "#7BC242", "#F5A623"],
    "guara": ["#4D0A13", "#B3232D", "#E3384A", "#EE8F97", "#FDF1F1"],
    "sabia_laranjeira": ["#3F3A34", "#7D6B57", "#A7693A", "#DA822B", "#F4C28D"],
    "colhereiro": ["#6D1A36", "#B0255E", "#E8759E", "#F6B8CF", "#FDEAF0"],
    "beija_flor": ["#2B124C", "#5B2A86", "#7A52D9", "#2C993C", "#A7E3B0"],
    # adjusted: the blue of the forehead moved to second place so that lightness grows monotonically
    "papagaio": ["#0C3D1F", "#206FB2", "#2C993C", "#8BC24A", "#F3C100"],
    "tie_sangue": ["#1C0004", "#5C0011", "#B1001D", "#E3384A", "#FFB2B8"],
    "canario": ["#594500", "#A07800", "#DEA001", "#F9CE4B", "#FFF1B8"],
}

SPECIES_INFO: Dict[str, str] = {
    "arara_azul": "arara-azul-grande (Anodorhynchus hyacinthinus): azul-jacinto e o anel amarelo do olho",
    "tucano_toco": "tucano-toco (Ramphastos toco): o preto do corpo e o laranja do bico",
    "saira_sete_cores": "saíra-sete-cores (Tangara seledon): azul, turquesa, verde e a nuca laranja",
    "guara": "guará (Eudocimus ruber): do vinho ao escarlate e ao rosa",
    "sabia_laranjeira": "sabiá-laranjeira (Turdus rufiventris): oliva do dorso e laranja do ventre",
    "colhereiro": "colhereiro (Platalea ajaja): os rosas das asas",
    "beija_flor": "beija-flor-violeta (Colibri serrirostris): violeta e verde iridescentes",
    "papagaio": "papagaio-verdadeiro (Amazona aestiva): verde, amarelo e o azul da fronte",
    "tie_sangue": "tiê-sangue (Ramphocelus bresilius): vermelho-sangue",
    "canario": "canário-da-terra (Sicalis flaveola): amarelos",
}

# --------------------------------------------------------------------------- sequential / diverging
SEQUENTIAL: Dict[str, List[str]] = {
    "arara": ["#F3F6FF", "#CADBF7", "#90B3ED", "#4F85DB", "#306FD6", "#1E4EA3", "#14336C"],
    "tie": ["#FDF1F1", "#F8C9CE", "#EE8F97", "#E3384A", "#B3232D", "#821220", "#4D0A13"],
    "saira": ["#F0F9F6", "#BFE9DF", "#7ED1BF", "#00A58D", "#008071", "#005A4E", "#003731"],
    "sabia": ["#FBF2E9", "#F1D6B8", "#E4AD77", "#DA822B", "#A9601C", "#6E3F13", "#3D230C"],
}
# adjusted: the dark ends were matched in lightness (OKLab L ~ 0.33) so that both sides weigh the same
DIVERGING: Dict[str, List[str]] = {
    "arara_guara": ["#14336C", "#306FD6", "#90B3ED", "#EFEFEF", "#F28C97", "#E3384A", "#6A0E1A"],
    "saira_sabia": ["#003731", "#00A58D", "#7ED1BF", "#EFEFEF", "#E4AD77", "#DA822B", "#4E2C0D"],
}

#: institutional colours of the package (titles, boxes, site and reports); not meant for data
INSTITUCIONAL: Dict[str, str] = {"deep_teal": "#004B46", "forest": "#225C45", "golden_ochre": "#CC942D",
                                 "muted_coral": "#CD686F", "warm_ivory": "#F8F7F2"}

#: the active categorical palette, used by every plot of the package (mutated in place by :func:`use_birds`)
ACTIVE: List[str] = list(AVES)
_ACTIVE_SCALES = {"sequential": "arara", "diverging": "arara_guara"}


def _interp(colors: List[str], n: int) -> List[str]:
    from matplotlib.colors import LinearSegmentedColormap, to_hex

    cm = LinearSegmentedColormap.from_list("tmp", colors)
    return [to_hex(cm(x)) for x in np.linspace(0, 1, n)]


def bird_palettes(kind: Optional[str] = None) -> Dict[str, List[str]]:
    """All palettes by name (``kind``: ``"categorical"``, ``"species"``, ``"sequential"``, ``"diverging"``)."""
    groups = {"categorical": {"aves": AVES, "aves_escuro": AVES_ESCURO}, "species": SPECIES,
              "sequential": SEQUENTIAL, "diverging": DIVERGING,
              "institutional": {"institucional": list(INSTITUCIONAL.values())}}
    if kind is not None:
        if kind not in groups:
            raise ValueError(f"kind must be one of {sorted(groups)}")
        return {k: list(v) for k, v in groups[kind].items()}
    return {k: list(v) for g in groups.values() for k, v in g.items()}


def bird_palette(name: str = "aves", n: Optional[int] = None, reverse: bool = False) -> List[str]:
    """Colours of a palette as hex strings.

    Parameters
    ----------
    name : palette name (see :func:`bird_palettes`); default ``"aves"`` (categorical)
    n : number of colours. For the categorical palette, the first ``n`` slots (at most 8:
        a 9th series should be grouped as "other" or shown in small multiples, never a new hue).
        For species, sequential and diverging palettes, ``n`` colours interpolated along the scale.
    reverse : reverse the order
    """
    pals = bird_palettes()
    if name not in pals:
        raise ValueError(f"unknown palette {name!r}; choose from {sorted(pals)}")
    cols = pals[name]
    if n is not None:
        n = int(n)
        if name in ("aves", "aves_escuro"):
            if n > len(cols):
                raise ValueError(f"the categorical palette has {len(cols)} colours; group the extra categories "
                                 "as 'other' or use small multiples")
            cols = cols[:n]
        elif n != len(cols):
            cols = _interp(cols, n)
    return cols[::-1] if reverse else list(cols)


def bird_cmap(name: str = "arara", reverse: bool = False):
    """A matplotlib colormap from a species, sequential or diverging palette."""
    from matplotlib.colors import LinearSegmentedColormap

    cols = bird_palette(name)
    if reverse:
        cols = cols[::-1]
    return LinearSegmentedColormap.from_list(f"tangara_{name}{'_r' if reverse else ''}", cols)


def sequential_cmap():
    """Colormap used for magnitudes (Jaccard, frequencies) in the package plots."""
    return bird_cmap(_ACTIVE_SCALES["sequential"])


def diverging_cmap():
    """Colormap used for signed quantities (associations, differences) in the package plots."""
    return bird_cmap(_ACTIVE_SCALES["diverging"])


def use_birds(name: str = "aves", sequential: Optional[str] = None, diverging: Optional[str] = None,
              matplotlib_cycle: bool = True) -> List[str]:
    """Make a palette the default of the package plots (and of matplotlib's colour cycle).

    ``name`` is the categorical palette (``"aves"``, ``"aves_escuro"`` or a species palette,
    whose five colours are then used in order). ``sequential`` / ``diverging`` choose the
    scales used for heat maps.
    """
    cols = bird_palette(name)
    ACTIVE[:] = cols
    if sequential is not None:
        if sequential not in SEQUENTIAL and sequential not in SPECIES:
            raise ValueError(f"sequential must be one of {sorted(SEQUENTIAL) + sorted(SPECIES)}")
        _ACTIVE_SCALES["sequential"] = sequential
    if diverging is not None:
        if diverging not in DIVERGING:
            raise ValueError(f"diverging must be one of {sorted(DIVERGING)}")
        _ACTIVE_SCALES["diverging"] = diverging
    if matplotlib_cycle:
        try:
            import matplotlib as mpl
            from cycler import cycler

            mpl.rcParams["axes.prop_cycle"] = cycler(color=cols)
        except ImportError:  # pragma: no cover
            pass
    return cols


def show_birds(kind: Optional[str] = None):
    """Figure with the palettes (one row each), like ``fishualize()``."""
    import matplotlib.pyplot as plt

    pals = bird_palettes(kind)
    fig, ax = plt.subplots(figsize=(8.5, 0.42 * len(pals) + 0.6))
    for r, (name, cols) in enumerate(pals.items()):
        y = len(pals) - 1 - r
        show = cols if len(cols) <= 8 else _interp(cols, 8)
        w = 5.0 / len(show)
        for k, c in enumerate(show):
            ax.add_patch(plt.Rectangle((k * w, y + 0.12), w * 0.94, 0.76, color=c, lw=0))
        label = name
        ax.text(-0.15, y + 0.5, label, ha="right", va="center", fontsize=9, color="#191919")
    ax.set_xlim(-2.6, 5.1)
    ax.set_ylim(-0.1, len(pals) + 0.05)
    ax.axis("off")
    ax.set_title("tangara: paletas de aves do Brasil", loc="left", fontsize=11, color="#191919")
    fig.tight_layout()
    return fig
