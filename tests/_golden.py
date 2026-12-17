"""Golden outputs: what a command printed and its exit status, recorded once and compared on every run.

The batch drivers' contract (tests/py_lamina_run_test.py, tests/py_lamina_pipeline_test.py) was checked by running the
bash drivers beside 'lamina run' and comparing; once the bash steps were retired (the scripts are thin wrappers of
'lamina run'), what they printed became these golden files, recorded while both drivers still printed the same bytes.
A change to what lamina run prints is then a change of its golden file: run the suite with LAMINA_GOLDEN_UPDATE=1,
which writes what this lamina prints, and review the file's diff before keeping it.

The temporary folder, the repository and the Python interpreter are written as <TMP>, <REPO> and <PYTHON>, and the
16-hex-digit hash a scratch checkpoint's name carries (of its absolute path) as <FNV>, and the revision '--version'
prints as <REVISION>, so a recording holds on any machine, in any folder and at any commit."""

import difflib
import json
import os
import re
from pathlib import Path


class Golden:
    def __init__(self, path, subs):
        self.path = Path(path)
        self.update = os.environ.get("LAMINA_GOLDEN_UPDATE") == "1"
        # the longest literal first, so a folder inside another is written as its own token
        self.subs = sorted(((str(lit), tok) for lit, tok in subs if str(lit)), key=lambda s: -len(s[0]))
        self.want = {} if self.update or not self.path.is_file() else json.loads(self.path.read_text("utf-8"))
        self.got = {}

    def norm(self, text):
        for lit, tok in self.subs:
            text = text.replace(lit, tok)
        text = re.sub(r"\.[0-9a-f]{16}\.runlog", ".<FNV>.runlog", text)
        # '--version': git describe of the checkout (a tag, a hash, '-dirty'), or 'unknown' outside one
        return re.sub(r"\A(?:[\w.]+-\d+-g)?(?:[0-9a-f]{7,40}(?:-dirty)?|unknown)\n\Z", "<REVISION>\n", text)

    def compare(self, key, rc, out):
        """Check (rc, out) against the recording under 'key' (raises AssertionError with a diff); with
        LAMINA_GOLDEN_UPDATE=1 record it instead."""
        if key in self.got:
            raise AssertionError(f"two cases share the golden key {key!r}")
        rec = [rc, self.norm(out)]
        self.got[key] = rec
        if self.update:
            return
        want = self.want.get(key)
        if want is None:
            raise AssertionError(f"no golden output for {key!r} in {self.path.name} (LAMINA_GOLDEN_UPDATE=1 records it)")
        if rec != want:
            diff = "\n".join(difflib.unified_diff(want[1].splitlines(), rec[1].splitlines(), "golden", "now",
                                                  lineterm=""))
            raise AssertionError(f"exit {rc}, golden {want[0]}\n{diff}")

    def save(self):
        """With LAMINA_GOLDEN_UPDATE=1: write what was recorded (only when every case ran). Returns a note or ''."""
        if not self.update:
            unused = sorted(set(self.want) - set(self.got))
            return f"{len(unused)} golden case(s) not run: {unused[:3]}" if unused else ""
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(dict(sorted(self.got.items())), indent=1, ensure_ascii=False) + "\n", "utf-8")
        return f"recorded {len(self.got)} case(s) in {self.path}"
