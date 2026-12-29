#include "explore_3d_make.h"

#include <algorithm>
#include <cmath>

#include <QColor>
#include <QImage>

#include "../analysis/explore/explore_contours.h"
#include "../analysis/explore/explore_data.h"
#include "../analysis/explore/explore_slice.h"
#include "../analysis/explore/explore_view.h"
#include "../analysis/base/grid.h"

namespace lamina::app {

namespace ex = lamina::explore;
namespace ct = lamina::explore::contours;
namespace vol = lamina::explore::vol;
namespace ps = lamina::explore::presets;

std::shared_ptr<Result3D> read_planes(const Request3D& q) {
    auto r = std::make_shared<Result3D>();
    r->req = q;
    const ex::OutputSet& o = *q.c.out;
    const int64_t n = o.n;
    const auto L = o.lo(), len = o.length();
    const view3d::V3 origin{L[0], L[1], L[2]}, cell{len[0] / n, len[1] / n, len[2] / n};
    const auto w = view3d::cell_window(q.lo, q.hi, origin, cell, n);
    r->lo = w.lo, r->hi = w.hi;
    const double sigma = o.smooth_cells(q.c.smooth_mpc);
    auto& raw = r->raw;
    std::vector<double> all;
    for (int a = 0; a < 3; a++) {
        if (!q.shown[size_t(a)]) continue;
        const std::string key = q.values_key + "|" + kAxes[a] + std::to_string(q.index[size_t(a)]);
        if (const auto& had = q.had[size_t(a)]; had && had->key == key) {
            raw[size_t(a)] = had;
            all.insert(all.end(), had->vals.begin(), had->vals.end());
            continue;
        }
        const auto plane = ex::map_plane(o, q.c.field, a, q.index[size_t(a)], q.c.component, q.c.gradient, sigma,
                                         q.c.smooth3d);
        const auto ra = view3d::rest_axes(a);
        const auto& I0 = w.idx[size_t(ra[0])];
        const auto& I1 = w.idx[size_t(ra[1])];
        const int s = view3d::stride_for(int64_t(I0.size()), int64_t(I1.size()));
        RawPlane3D rw;
        rw.key = key;
        rw.s = s;
        rw.w = int64_t(I0.size()) / s, rw.h = int64_t(I1.size()) / s;
        rw.vals.resize(size_t(rw.w * rw.h));
        for (int64_t c = 0; c < rw.w; c++)
            for (int64_t j = 0; j < rw.h; j++)
                rw.vals[size_t(c * rw.h + j)] = plane.v[size_t(I0[size_t(c * s)] * plane.n1 + I1[size_t(j * s)])];
        all.insert(all.end(), rw.vals.begin(), rw.vals.end());
        raw[size_t(a)] = std::make_shared<const RawPlane3D>(std::move(rw));
    }
    r->vrange = q.c.fixed ? *q.c.fixed
                          : ex::value_range(all.empty() ? std::vector<double>{0.0} : all, q.c.log, q.c.clip,
                                            100.0 - q.c.clip, q.c.symmetric);
    for (int a = 0; a < 3; a++) {
        if (!raw[size_t(a)]) continue;
        const RawPlane3D& rw = *raw[size_t(a)];
        const auto ra = view3d::rest_axes(a);
        std::vector<double> img(size_t(rw.w * rw.h));    // columns along r0, rows r1 downward
        for (int64_t row = 0; row < rw.h; row++)
            for (int64_t c = 0; c < rw.w; c++) img[size_t(row * rw.w + c)] = rw.vals[size_t(c * rw.h + (rw.h - 1 - row))];
        const auto col = ex::colorize(img, q.c.cmap, q.c.log, q.c.clip, 100.0 - q.c.clip, q.c.symmetric, r->vrange);
        r->nodata += col.nodata;
        auto pl = std::make_shared<Plane3D>();
        pl->img = QImage(col.rgb.data(), int(rw.w), int(rw.h), int(rw.w * 3), QImage::Format_RGB888).copy();
        pl->values = rw.vals;
        pl->vw = int(rw.w), pl->vh = int(rw.h), pl->stride = int(rw.s);
        pl->lo2 = {w.lo[size_t(ra[0])], w.lo[size_t(ra[1])]};
        pl->hi2 = {pl->lo2[0] + double(rw.w * rw.s) * cell[size_t(ra[0])], pl->lo2[1] + double(rw.h * rw.s) * cell[size_t(ra[1])]};
        pl->pos = view3d::plane_position(q.index[size_t(a)], origin[size_t(a)], cell[size_t(a)], w.lo[size_t(a)],
                                         w.hi[size_t(a)], len[size_t(a)]);
        if (q.c.contours) {                  // the map's lines on this plane, in its texture's pixels
            ct::TraceOptions t;
            t.target = std::max<int64_t>(rw.w, rw.h);
            t.diverging = q.c.symmetric;
            t.labels = false;
            t.periodic = o.wraps() && rw.s == 1 && rw.w == n && rw.h == n;
            const auto m = ct::map_lines(rw.vals, rw.w, rw.h, q.c.field, r->vrange.first, r->vrange.second, q.c.log,
                                         q.c.cmap, false, q.c.contour_detail, t);
            if (m) {
                const auto il = ct::image_lines(*m);
                const auto solid = ct::solid_colours(m->levels, r->vrange.first, r->vrange.second, q.c.cmap);
                for (size_t k = 0; k < il.size(); k++) {
                    Plane3D::Level L;
                    L.colour = QColor::fromRgbF(float(solid[k][0]), float(solid[k][1]), float(solid[k][2]));
                    L.width = m->styles[k].width;
                    L.dashed = m->styles[k].dashed;
                    for (const auto& ln : il[k]) {
                        std::vector<view3d::V2> pts;
                        for (const auto& p : ln.pts) pts.push_back({p[0], p[1]});
                        if (ln.closed && !pts.empty()) pts.push_back(pts.front());
                        if (pts.size() > 1) L.polylines.push_back(std::move(pts));
                    }
                    pl->lines.push_back(std::move(L));
                }
                if (!r->marks_of) r->marks_of = m->levels, r->mark_rgb = solid;
            }
        }
        r->planes[size_t(a)] = pl;
    }
    return r;
}

std::shared_ptr<Result3D> volume_result(const Request3D& q, std::shared_ptr<const vol::Prepared> p) {
    auto r = std::make_shared<Result3D>();
    r->req = q;
    r->lo = p->lo, r->hi = p->hi;
    r->prep = std::move(p);
    return r;
}

std::shared_ptr<Result3D> preset_result(const Request3D& q, std::shared_ptr<const ps::Built> b) {
    auto r = volume_result(q, b->volume);
    r->req.c.log = b->volume->log;
    r->built = std::move(b);
    return r;
}

bool fitted(const Request3D& q) { return !ex::named_colours(q.c.cmap); }

std::shared_ptr<const vol::Prepared> kept_volume(const Request3D& q) {
    return vol::prepared_hit(q.c.out, q.c.field, q.c.component, q.lo, q.hi, q.detail, q.c.log, q.c.gradient, fitted(q));
}

std::shared_ptr<const vol::Prepared> first_volume(const Request3D& q, vol::Progress* progress) {
    const double need = vol::read_bytes(q.c.out, q.c.field, q.c.component, q.lo, q.hi, q.detail, q.c.gradient);
    if (need < q.first_from) return nullptr;
    for (auto d = std::rbegin(vol::kDetails); d != std::rend(vol::kDetails); ++d) {
        Request3D other = q;
        other.detail = *d;
        if (auto p = *d != q.detail ? kept_volume(other) : nullptr) return p;
    }
    const int detail = std::min(q.detail, vol::kDefaultDetail);
    std::shared_ptr<const ex::OutputSet> from = q.c.out;       // (at the lower detail its own average may read a coarse copy)
    if (const double low = vol::read_bytes(from, q.c.field, q.c.component, q.lo, q.hi, detail, q.c.gradient);
        !std::isfinite(low) || 3 * low > need)                 // (not finite: computed from the velocity)
        from = vol::first_look(q.c.out, q.c.field, q.c.gradient, q.first_levels);
    // (a copy as large as what the volume itself reads: no help; not finite: computed from the copy's small velocity grid)
    if (!from) return nullptr;
    if (const double less = from == q.c.out ? 0 : vol::read_bytes(from, q.c.field, q.c.component, q.lo, q.hi, detail, q.c.gradient);
        std::isfinite(less) && 2 * less > need) return nullptr;
    auto avg = vol::average_window(from, q.c.field, q.c.component, q.lo, q.hi, detail, progress, q.c.gradient);
    avg.cells = vol::window_shape(*q.c.out, q.lo, q.hi, int(q.c.out->n));       // (the asked grid's, also of a copy)
    return vol::prepare(avg, q.c.log, progress, fitted(q));
}

}  // namespace lamina::app
