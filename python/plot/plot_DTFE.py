"""The grid maps (dtfelib.fieldmaps) of several snapshots."""

import _bootstrap  # noqa: F401  (puts python/ on sys.path)
import sys

from dtfelib import fieldmaps
from dtfelib import figures as style
from dtfelib.cli import make_parser

SNAPSHOTS = [99]                # without --snap and --snaps
MAPS = ["density", "velocity", "divergence", "shear"]       # without --maps

style.apply()


def main():
    parser = make_parser("Slice maps of the grids' fields, several snapshots.")
    parser.set_defaults(method="dtfe", snap=None)
    parser.add_argument("--snaps", type=int, nargs="+", default=None,
                        help="the snapshots (default: --snap, else 99)")
    fieldmaps.add_map_args(parser, MAPS)
    args = parser.parse_args()
    snapshots = args.snaps or ([args.snap] if args.snap is not None else SNAPSHOTS)
    failed = []
    for snap in snapshots:
        try:
            if fieldmaps.draw_snapshot(args, snap, args.maps or MAPS, args.force) < 0:
                failed.append(snap)
        except Exception as e:                      # one bad snapshot must not stop the others
            print(f"  snapshot {snap:03d}: {e}")
            failed.append(snap)
    print(f"\nCompleted: {len(snapshots) - len(failed)}/{len(snapshots)} snapshots processed")
    if failed:
        print(f"Failed: {', '.join(f'{s:03d}' for s in failed)}")
    if len(failed) == len(snapshots):
        sys.exit(1)


if __name__ == "__main__":
    main()
