"""dtfelib: load DTFE / PS-DTFE outputs (FieldSet, PointPlane), query a live tessellation (Estimator), and what the
figure scripts share (config, cli, figures, settings, and lamina, which runs the compiled analysis: the analysis itself is
./lamina's)."""

from . import _legacy_env
_legacy_env.sync()      # LAMINA_* and their old DTFE_* names agree before any module reads them

# The loaders and the live-tessellation client load on first use (PEP 562): a figure script that imports
# dtfelib.config, .cli, .figures or .lamina pulls in no analysis code (tests/py_plot_imports_test.py).
_LAZY = {"FieldSet": "io", "FIELDS": "io", "STREAM_TOL": "io", "SnapshotMeta": "io", "PointPlane": "io",
         "Estimator": "estimator", "PointFields": "estimator", "find_binary": "estimator"}

__all__ = ["FieldSet", "FIELDS", "STREAM_TOL", "SnapshotMeta", "PointPlane", "Estimator", "PointFields", "find_binary"]


def __getattr__(name):
    if name in _LAZY:
        import importlib
        value = getattr(importlib.import_module(f".{_LAZY[name]}", __name__), name)
        globals()[name] = value
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
