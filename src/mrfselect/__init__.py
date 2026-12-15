"""Compatibility shim: ``mrfselect`` was renamed to :mod:`tangara` in version 0.5.

``import mrfselect`` keeps working and returns the :mod:`tangara` package, so old
scripts run unchanged. New code should use ``import tangara as tg``.
"""

import importlib
import sys
import warnings

import tangara as _tangara

warnings.warn(
    "'mrfselect' was renamed to 'tangara' in version 0.5; use 'import tangara as tg'.",
    FutureWarning,
    stacklevel=2,
)

for _name in list(sys.modules):
    if _name == "tangara" or _name.startswith("tangara."):
        sys.modules["mrfselect" + _name[len("tangara"):]] = sys.modules[_name]

import pkgutil  # noqa: E402

# every submodule of tangara, so that ``import mrfselect.x`` returns the same module object as ``tangara.x``
for _info in pkgutil.walk_packages(_tangara.__path__, "tangara."):
    try:
        _mod = importlib.import_module(_info.name)
    except Exception:  # pragma: no cover - optional extras missing
        continue
    sys.modules["mrfselect" + _info.name[len("tangara"):]] = _mod

sys.modules["mrfselect"] = _tangara
