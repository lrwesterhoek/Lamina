#!/usr/bin/env python3
"""Finish a macOS app bundle after macdeployqt, so it loads nothing from outside itself and the system.

Usage: scripts/bundle_fixup.py [--rpath] <App.app> [<library dir> ...]

macdeployqt copies Qt and the libraries it can find, but misses ones that a copied library loads through @rpath or
@loader_path (Homebrew's boost program_options loads libboost_container that way), and copies plugins the app never
uses (svg icons, pdf, the virtual keyboard), whose own libraries it then cannot find either. This script:
  1. removes those plugins;
  2. copies every library a binary of the bundle loads from outside it (not /usr/lib, not /System) into
     Contents/Frameworks, found where the reference points, else in the given library dirs, and points the reference
     at the copy (@executable_path/../Frameworks/...), again for the copies' own references;
  3. gives the copies ids inside the bundle and drops rpaths outside it, then removes the frameworks and libraries
     nothing in the bundle loads any more;
  4. exits 1, naming them, when a reference still points outside the bundle.
--rpath (the installer's bundle, scripts/package/macos_pkg.sh, whose programs DTFE, PS-DTFE and lamina live in
Contents/Resources/lamina): the copies are referenced as @rpath/<name> instead of @executable_path/../Frameworks/,
and every executable of the bundle gets an rpath to Contents/Frameworks relative to itself (@loader_path/...), so a
program started from anywhere in the bundle finds them.
The caller signs the bundle again afterwards (install_name_tool breaks the signatures)."""
import os
import shutil
import subprocess
import sys
from pathlib import Path

UNUSED_PLUGINS = ("libqsvgicon", "libqsvg", "libqpdf", "libqtvirtualkeyboard", "libqtvkb")
SYSTEM = ("/usr/lib/", "/System/")


def macho(p: Path) -> bool:
    try:
        with open(p, "rb") as f:
            return f.read(4) in (b"\xcf\xfa\xed\xfe", b"\xce\xfa\xed\xfe", b"\xca\xfe\xba\xbe", b"\xbe\xba\xfe\xca")
    except OSError:
        return False


def binaries(app: Path):
    out = []
    for p in sorted(app.rglob("*")):
        if p.is_file() and not p.is_symlink() and macho(p):
            out.append(p)
    return out


def deps(p: Path):
    r = subprocess.run(["otool", "-L", str(p)], capture_output=True, text=True, check=True)
    lines = r.stdout.splitlines()[1:]
    out = [ln.strip().split(" (compatibility")[0] for ln in lines if ln.strip() and not ln.rstrip().endswith(":")]
    own = subprocess.run(["otool", "-D", str(p)], capture_output=True, text=True).stdout.splitlines()[1:]
    return [d for d in out if d not in own]


def rpaths(p: Path):
    r = subprocess.run(["otool", "-l", str(p)], capture_output=True, text=True, check=True).stdout.splitlines()
    out = []
    for i, ln in enumerate(r):
        if ln.strip() == "cmd LC_RPATH":
            for k in range(i + 1, min(i + 4, len(r))):
                s = r[k].strip()
                if s.startswith("path "):
                    out.append(s[5:].split(" (offset")[0])
    return out


def in_bundle(ref: str, app: Path, fw: Path) -> bool:
    """A reference the bundle itself satisfies."""
    for pre in ("@executable_path/../Frameworks/", "@rpath/", "@loader_path/../Frameworks/"):
        if ref.startswith(pre):
            return (fw / ref[len(pre):]).exists()
    return ref.startswith(str(app))


def resolve(ref: str, origin: Path, origin_rpaths, dirs):
    """Where a reference of a binary that came from 'origin' (its path before it was copied) points on this Mac."""
    name = ref.split("/", 1)[1] if ref.startswith("@") else ref
    tries = []
    if ref.startswith("@loader_path/"):
        tries.append(origin.parent / name)
    elif ref.startswith("@rpath/"):
        for rp in origin_rpaths:
            rp = rp.replace("@loader_path", str(origin.parent))
            if not rp.startswith("@"):
                tries.append(Path(rp) / name)
        tries.append(origin.parent / name)
    elif not ref.startswith("@"):
        tries.append(Path(ref))
    tries += [Path(d) / Path(name).name for d in dirs]
    for t in tries:
        if t.is_file():
            return t.resolve()
    return None


def is_executable(p: Path) -> bool:
    r = subprocess.run(["otool", "-hv", str(p)], capture_output=True, text=True)
    return " EXECUTE " in r.stdout


def main():
    args = sys.argv[1:]
    use_rpath = "--rpath" in args
    args = [a for a in args if a != "--rpath"]
    if not args:
        print(__doc__)
        return 2
    app = Path(args[0]).resolve()
    dirs = args[1:]
    ref_pre = "@rpath/" if use_rpath else "@executable_path/../Frameworks/"
    fw = app / "Contents" / "Frameworks"
    fw.mkdir(parents=True, exist_ok=True)
    exe_dir = app / "Contents" / "MacOS"
    # 1. plugins the app does not use
    plugins = app / "Contents" / "PlugIns"
    for p in sorted(plugins.rglob("*")) if plugins.is_dir() else []:
        if p.is_file() and p.name.startswith(UNUSED_PLUGINS):
            p.unlink()
            print(f"removed unused plugin {p.relative_to(app)}")
    # 2. copy what is loaded from outside, until nothing new is
    origin = {}                                 # a copy in the bundle -> where it came from
    copied = {}                                 # and back: a library's real file -> its copy
    changed = True
    while changed:
        changed = False
        for b in binaries(app):
            src = origin.get(b, b)
            src_rp = rpaths(src) if src.exists() else []
            for ref in deps(b):
                if ref.startswith(SYSTEM) or in_bundle(ref, app, fw):
                    continue
                if ref.startswith("@executable_path/") and (exe_dir / ref[len("@executable_path/"):]).exists():
                    continue
                found = resolve(ref, src, src_rp, dirs)
                if found is None:
                    continue                            # (named at the end, if its binary is still there)
                # the copy is named as the reference names it (libhdf5.320.dylib, not the file the link points at,
                # libhdf5.320.1.0.dylib), which is the name macdeployqt gives its copies: one library, one copy. Two
                # copies of one library are two instances of it in a process (HDF5's ids from one are unknown to
                # the other: PS-DTFE then finds no attributes in any snapshot)
                dest = copied.get(found) or fw / Path(ref).name
                if not dest.exists():
                    shutil.copy2(found, dest)
                    os.chmod(dest, 0o755)
                    subprocess.run(["install_name_tool", "-id", f"{ref_pre}{dest.name}",
                                    str(dest)], check=True, capture_output=True)
                    origin[dest] = found
                    copied[found] = dest
                    print(f"copied {found} -> Contents/Frameworks/{dest.name}")
                subprocess.run(["install_name_tool", "-change", ref, f"{ref_pre}{dest.name}",
                                str(b)], check=True, capture_output=True)
                changed = True
    # 2b. ids and rpaths that still name places outside the bundle (harmless to dyld, but they leak build paths)
    for b in binaries(app):
        if str(b).startswith(str(fw)):
            own = subprocess.run(["otool", "-D", str(b)], capture_output=True, text=True).stdout.splitlines()[1:]
            if own and own[0].startswith("/") and not own[0].startswith(str(app)):
                subprocess.run(["install_name_tool", "-id", "@rpath/" + str(b.relative_to(fw)), str(b)],
                               check=True, capture_output=True)
        for rp in rpaths(b):
            if rp.startswith("/") and not rp.startswith(str(app)):
                subprocess.run(["install_name_tool", "-delete_rpath", rp, str(b)], capture_output=True)
    # 2c. --rpath: every executable finds Contents/Frameworks from where it is, and what macdeployqt wrote as
    # @executable_path/../Frameworks/ (right only for Contents/MacOS) becomes @rpath/ too: a library both sides load
    # is then found from Contents/Resources/lamina's programs as well
    if use_rpath:
        exe_pre = "@executable_path/../Frameworks/"
        for b in binaries(app):
            for ref in deps(b):
                if ref.startswith(exe_pre):
                    subprocess.run(["install_name_tool", "-change", ref, "@rpath/" + ref[len(exe_pre):], str(b)],
                                   check=True, capture_output=True)
            own = subprocess.run(["otool", "-D", str(b)], capture_output=True, text=True).stdout.splitlines()[1:]
            if own and own[0].startswith(exe_pre):
                subprocess.run(["install_name_tool", "-id", "@rpath/" + own[0][len(exe_pre):], str(b)],
                               check=True, capture_output=True)
        for b in binaries(app):
            if str(b).startswith(str(fw)) or not is_executable(b):
                continue
            want = "@loader_path/" + os.path.relpath(fw, b.parent)
            if want not in rpaths(b):
                subprocess.run(["install_name_tool", "-add_rpath", want, str(b)], check=True, capture_output=True)
    # 3. drop what nothing loads (the unused plugins' frameworks)
    def key(ref):
        for pre in ("@executable_path/../Frameworks/", "@rpath/", "@loader_path/../Frameworks/"):
            if ref.startswith(pre):
                return ref[len(pre):].split("/")[0]
        return None
    roots = [b for b in binaries(app) if not str(b).startswith(str(fw))]
    used, todo = set(), list(roots)
    while todo:
        b = todo.pop()
        for ref in deps(b):
            k = key(ref)
            if k and k not in used and (fw / k).exists():
                used.add(k)
                todo += [x for x in binaries(fw / k)] if (fw / k).is_dir() else [fw / k]
    for item in sorted(fw.iterdir()):
        if item.name not in used:
            shutil.rmtree(item) if item.is_dir() and not item.is_symlink() else item.unlink()
            print(f"removed unused {item.name}")
    # 4. anything still outside, or not found?
    left = []
    for b in binaries(app):
        for ref in deps(b):
            if ref.startswith(SYSTEM) or in_bundle(ref, app, fw):
                continue
            if ref.startswith("@executable_path/") and (exe_dir / ref[len("@executable_path/"):]).exists():
                continue
            left.append(f"{ref} (loaded by {b.relative_to(app)})")
    if left:
        print("the bundle still loads from outside itself:\n  " + "\n  ".join(sorted(set(left))), file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
