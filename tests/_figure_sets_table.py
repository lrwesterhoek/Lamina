"""The launcher's figure sets (runspec.FIGURE_SETS, VOID_HALO_OPTS and the void scripts' defaults the Plots job
compares with) as the JSON table lamina's C++ reads (src/analysis/figure_sets.json). While the Python launcher
lives, runspec.py is the source: tests/py_lamina_plot_job_test.py checks the two are equal, and
    python3 tests/_figure_sets_table.py --write
writes the JSON again after a change to the Python table."""
import json
import sys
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


def text(rs) -> str:
    return json.dumps(table(rs), indent=1, ensure_ascii=False) + "\n"


if __name__ == "__main__":
    if sys.argv[1:] != ["--write"]:
        raise SystemExit(__doc__)
    from _harness import setup
    tmp = setup("figure_sets_", paths=("python", "tests/reference/gui", "tests"))
    import runspec
    import _reference_patches              # the table as the app has it: with what it does otherwise on purpose
    _reference_patches.apply(tmp)
    TABLE.write_text(text(runspec), encoding="utf-8")
    print(f"wrote {TABLE}")
