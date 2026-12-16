"""dtfelib: load DTFE / PS-DTFE outputs (FieldSet, PointPlane), query a live tessellation (Estimator), and the
analysis behind the figure scripts. The command-line helpers the scripts share are in dtfelib.cli."""

from . import _legacy_env
_legacy_env.sync()      # LAMINA_* and their old DTFE_* names agree before any module reads them

from .io import FieldSet, FIELDS, STREAM_TOL, SnapshotMeta, PointPlane
try:
    from . import pointeval  # noqa: F401  (figure rendering for --sample-points)
except ModuleNotFoundError as _e:   # the loaders and the Estimator need only numpy (+h5py);
    if not (_e.name or "").startswith("matplotlib"):   # only the figures need matplotlib
        raise
from .estimator import Estimator, PointFields, find_binary

__all__ = ["FieldSet", "FIELDS", "STREAM_TOL", "SnapshotMeta", "PointPlane", "Estimator", "PointFields", "find_binary"]
