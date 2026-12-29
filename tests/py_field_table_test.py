#!/usr/bin/env python3
"""The field table (src/field_table.h) is the one list of the grid files an output holds; everything else reads it:
  * python/dtfelib/field_table.json is exactly 'lamina field-table --json' (regenerate it with that command after a
    change to the table);
  * dtfelib.io's tables (FIELDS, MEAN_FIELD_FILES, EXTRA_FIELDS, _VELOCITY_SCALE_EXP) are views of it;
  * the rows are consistent (one file per suffix, the extras' words are the options, u-units carry km/s);
  * Explore (src/analysis/explore/explore_data.cc) takes its labels, units, 2D components and colour hints from it, and its
    menu lists every run, auxiliary and extra field.
The binaries' side: input_output.cc holds the table's components to the writer's counts at compile time, and
tests/output_plan_check.sh holds its files and sizes to real runs.
Usage:  python3 tests/py_field_table_test.py      (exit 0 = pass; needs ./lamina or $LAMINA_BIN)"""

import json
import os
import re
import subprocess
import sys
from pathlib import Path

from _harness import REPO, Skip, check, setup, summary

setup("field_table_", paths=("python",), mpl_agg=False)
JSON = REPO / "python" / "dtfelib" / "field_table.json"


def lamina():
    p = Path(os.environ.get("LAMINA_BIN") or REPO / "lamina")
    if not p.is_file():
        raise Skip(f"{p} is not built (make lamina)")
    return str(p)


def t_json_is_lamina_s():
    out = subprocess.run([lamina(), "field-table", "--json"], capture_output=True, check=True).stdout
    assert out == JSON.read_bytes(), \
        f"{JSON.relative_to(REPO)} differs from the table: run ./lamina field-table --json > {JSON.relative_to(REPO)}"
    text = subprocess.run([lamina(), "field-table"], capture_output=True, text=True, check=True).stdout
    assert all(r["name"] in text for r in json.loads(out)["fields"]), "the text table leaves out a row"


def t_io_views():
    from dtfelib import io
    rows = json.loads(JSON.read_text(encoding="utf-8"))["fields"]
    grid = [r for r in rows if r["group"] == "grid"]
    assert list(io.FIELDS) == [r["name"] for r in grid]
    assert io.FIELDS["density"] == ("den", 1, False) and io.FIELDS["dispersion_tensor"] == ("velDispTensor", 6, True)
    assert io.MEAN_FIELD_FILES == {"divergence": "DivMean", "shear": "ShearMean", "vorticity": "VortMean",
                                   "gradient": "GradMean"}, io.MEAN_FIELD_FILES
    assert list(io.EXTRA_FIELDS) == [r["name"] for r in rows if r["group"] == "extra"]
    assert io.EXTRA_FIELDS["potential"] == ("phi", 1, True) and io.EXTRA_FIELDS["qcriterion"] == ("velQ", 1, False)
    assert io.FIELD_TABLE["extra_options"]["helmholtz"] == ["velocity_curl_free", "velocity_rotational"]
    coarse = lambda mode: [r["suffix"] for r in rows if r["coarse"] == mode]                    # noqa: E731
    assert io.FIELD_TABLE["coarse_levels"] == [512, 256] and coarse("or") == ["hidden_streams", "caustic", "causticClass"]
    assert coarse("mass") == ["velDisp", "velDispTensor"]
    assert io._VELOCITY_SCALE_EXP["velocity"] == 0.5 and io._VELOCITY_SCALE_EXP["dispersion"] == 1.0
    assert "potential" not in io._VELOCITY_SCALE_EXP and "density" not in io._VELOCITY_SCALE_EXP
    assert all(isinstance(v, float) for v in io._VELOCITY_SCALE_EXP.values())


def t_rows_consistent():
    t = json.loads(JSON.read_text(encoding="utf-8"))
    rows = t["fields"]
    run = [r["suffix"] for r in rows if r["group"] in ("grid", "aux")]
    after = [r["suffix"] for r in rows if r["group"] in ("mean", "extra")]
    assert len(set(run)) == len(run) and len(set(after)) == len(after), "two rows share a file"
    assert not set(run) & set(after), "a run grid and a mean-field grid share a file"
    for r in rows:
        assert r["group"] in ("grid", "aux", "mean", "extra") and r["coarse"] in ("mean", "or", "mass", "gas-mass", ""), r
        assert 1 <= r["ncomp2d"] <= r["ncomp"] <= 9, r
        if r["velocity_exp"] is not None:
            assert "km/s" in r["unit"], f"{r['name']}: stored in u-units but no km/s in its unit"
        if r["group"] == "mean":
            twin = next(g for g in rows if g["group"] == "grid" and g["name"] == r["name"])
            assert (r["ncomp"], r["velocity_exp"], r["unit"]) == (twin["ncomp"], twin["velocity_exp"], twin["unit"]), r
            assert r["suffix"] == twin["suffix"] + "Mean", r
    extras = {r["name"]: r["word"] for r in rows if r["group"] == "extra"}
    assert sorted(n for names in t["extra_options"].values() for n in names) == sorted(extras)
    assert all(extras[n] == opt for opt, names in t["extra_options"].items() for n in names)


def t_explore_reads_table():
    src = (REPO / "src" / "analysis" / "explore" / "explore_data.cc").read_text(encoding="utf-8")
    for name in ("kLabels", "kUnits", "kNcomp2d", "kLogDefault", "kDiverging"):
        m = re.search(r"\b" + name + r"\s*=\s*\{", src)
        assert not m, f"explore_data.cc writes out {name} again: take it from src/field_table.h"
    assert "fieldtable::kRows" in src and "kMenu[]" in src
    menu = re.findall(r'"(\w+)"', re.search(r"kMenu\[\]\s*=\s*\{(.*?)\};", src, re.S).group(1))
    names = {r["name"] for r in json.loads(JSON.read_text(encoding="utf-8"))["fields"] if r["group"] != "mean"}
    assert set(menu) == names, f"Explore's menu and the table differ: {sorted(set(menu) ^ names)}"


def main():
    print("the field table (src/field_table.h)")
    check("python/dtfelib/field_table.json is 'lamina field-table --json'", t_json_is_lamina_s, required=True)
    check("dtfelib.io's tables are views of the field table", t_io_views)
    check("the rows are consistent", t_rows_consistent)
    check("Explore takes its labels, units, components and colour hints from the table; its menu lists every row",
          t_explore_reads_table)
    return summary()


if __name__ == "__main__":
    sys.exit(main())
