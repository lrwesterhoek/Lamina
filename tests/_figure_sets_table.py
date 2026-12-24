"""The launcher's figure sets (runspec.FIGURE_SETS, VOID_HALO_OPTS and the void scripts' defaults the Plots job
compares with) in the form of the JSON table that lamina's C++ reads (src/analysis/figure_sets.json), which is edited by
hand: what of it reaches a run is the reference's (tests/py_lamina_plot_job_test.py), its texts are its own."""
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
TABLE = REPO / "src" / "analysis" / "figure_sets.json"
CONSTANTS = ("POINTEVAL_DERIV_SMOOTH", "SIZE_SMOOTH_CELLS", "SIZE_FUNCTION_RV", "FIXED_R_SMOOTH_CELLS",
             "FATE_REF_SNAP", "CONV_FACTORS", "CONV_MATCH_SIGMA", "CONV_RV_RANGE", "ENV_FACTOR", "ENV_CRITERIA",
             "SKELETON_NULL_DRAWS", "CROSSBOX_SMOOTH_MPC", "CROSSBOX_SIMS")


def _opt(o):
    return {"key": o.key, "label": o.label, "kind": o.kind, "default": o.default, "choices": list(o.choices),
            "help": o.help, "limits": list(o.limits), "row": o.row}


def table(rs) -> dict:
    """The table from a loaded runspec module."""
    return {"constants": {k: (list(v) if isinstance(v, tuple) else v) for k in CONSTANTS for v in [getattr(rs, k)]},
            "sets": [{"key": f.key, "title": f.title, "script": f.script, "per": f.per, "about": f.about,
                      "output": f.output, "common": f.common, "opts": [_opt(o) for o in f.opts]}
                     for f in rs.FIGURE_SETS],
            "void_halo_opts": [_opt(o) for o in rs.VOID_HALO_OPTS]}


def structure(t) -> dict:
    """The table without its texts and its order on the screen."""
    opts = lambda xs: dict(sorted((o["key"], {k: o[k] for k in ("kind", "default", "choices", "limits")}) for o in xs))      # noqa: E731
    sets = {s["key"]: {**{k: s[k] for k in ("script", "per", "output", "common")}, "opts": opts(s["opts"])} for s in t["sets"]}
    return {"constants": t["constants"], "sets": dict(sorted(sets.items())), "void_halo_opts": opts(t["void_halo_opts"])}
