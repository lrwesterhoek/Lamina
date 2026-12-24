"""The grid maps of one snapshot (dtfelib.fieldmaps), and without --maps its hi-res slice maps too."""

import _bootstrap  # noqa: F401  (puts python/ on sys.path)
import sys
from pathlib import Path

from dtfelib import config, fieldmaps, pointeval
from dtfelib import figures as style
from dtfelib.cli import NoDataRoot, make_parser, require_data_root, snapdir

MAPS = ["density", "streams", "dispersion", "dispersion_tensor", "speed"]       # without --maps

style.apply()


def main():
    parser = make_parser("Slice maps of the grids' fields.")
    fieldmaps.add_map_args(parser, MAPS)
    parser.add_argument("--pointeval-only", action="store_true",
                        help="only the hi-res slice maps")
    args = parser.parse_args()
    try:
        args.data_root = require_data_root(args.data_root)
    except NoDataRoot as e:
        parser.error(str(e))
    if args.maps is None and args.method != "dtfe":
        prefix = (args.prefix or "ps_output").rstrip(".") + "."
        pointeval.render_fields(pointeval.Output(snapdir(args), "ps", prefix),
                                Path(config.LOCAL_FIGURES_ROOT) / "fields" / args.sim / f"snap{args.snap:03d}", force=args.force)
    if not args.pointeval_only and fieldmaps.draw_snapshot(args, args.snap, args.maps or MAPS, args.force) < 0:
        sys.exit(1)


if __name__ == "__main__":
    main()
