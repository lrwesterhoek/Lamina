#include "figure_page.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <optional>
#include <stdexcept>

#include "figure_io.h"

namespace lamina::app::save::drawing {

namespace fs = std::filesystem;
namespace json = boost::json;

void check_pixels(double w_in, double h_in, double dpi) {
    const double w = w_in * dpi, h = h_in * dpi;
    if (std::max(w, h) > kMaxSidePx) {
        char b[256];
        std::snprintf(b, sizeof b, "too large: %.0f \xC3\x97 %.0f pixels, at most %d a side; choose a smaller width or dpi", w, h, int(kMaxSidePx));
        throw TooLargeError(b);
    }
}

void pixels_vector(const QImage& img, const std::string& fmt, const std::string& out,
                   const std::function<void(QPainter&, const QRectF&, bool)>& over) {
    // (the page: (W + 1e-3) x (H + 1e-3) pixels at 100 dpi, so that no pixel is lost to rounding; the
    // picture, figimage's, at its bottom-left corner)
    const double k = 72 / kFullDpi;
    const QRectF page(0, 0, (img.width() + 1e-3) * k, (img.height() + 1e-3) * k);
    const QRectF pic(0, page.height() - img.height() * k, img.width() * k, img.height() * k);
    auto body = [&](QPainter& g, bool pdf) {
        if (!g.isActive()) throw std::runtime_error("cannot write " + out);
        g.setRenderHint(QPainter::Antialiasing);
        g.setRenderHint(QPainter::LosslessImageRendering);
        g.drawImage(pic, img);
        if (over) over(g, page, pdf);
        g.end();
    };
    if (fmt == "pdf") {
        write_pdf(out, page.size(), [&](QPainter& g) { body(g, true); });
    } else {
        write_svg(out, page.size(), [&](QPainter& g) { body(g, false); });
    }
}

FigurePage::FigurePage(const std::string& folder, const json::object& b, const json::object& opts, const std::string& fmt)
    : folder_(folder), b_(b), o_(opts), fmt_(fmt), unit_(str(o_, "unit", "mpc")), s_(num(o_, "font_scale", 1.0)), dpi_(num(o_, "dpi", 200)),
      serif_(flag(o_, "serif", false)), bare_(str(o_, "margins") == "none") {}

void FigurePage::fit_width() {
    const double w = num(o_, "width", 0);
    if (!(w > 0)) return;
    const double target = str(o_, "width_unit", "in") == "in" ? w : w / dpi_;
    target_in_ = target;
    double Wi = W_ / 72, Hi = H_ / 72;
    check_pixels(target, Hi * target / Wi, dpi_);
    if (bare_) {
        const double eps = 1e-3 / dpi_;
        set_size((target + eps) * 72, (Hi * target / Wi + eps) * 72);
        return;
    }
    fitted_ = true;
    layout();                                    // (a long title wraps in the width there is)
    const double pad = str(o_, "margins") == "pad" ? num(o_, "pad", 0.1) : 0.1;
    std::vector<std::pair<double, std::pair<double, double>>> rounds;
    std::optional<std::pair<double, double>> last;
    bool done = false;
    for (int r = 0; r < 8; r++) {
        check_pixels(W_ / 72, H_ / 72, dpi_);
        spread();
        const double have = tight().width() / 72 + 2 * pad;
        Wi = W_ / 72;
        Hi = H_ / 72;
        rounds.push_back({have, {Wi, Hi}});
        if (std::abs(have - target) * dpi_ < 0.5) {
            done = true;
            break;
        }
        double slope = 1.0;
        if (last && std::abs(Wi - last->first) > 1e-9) {
            const double s = (have - last->second) / (Wi - last->first);
            if (s >= 0.1 && s <= 2.0) slope = s;
        }
        last = std::make_pair(Wi, have);
        const double f = std::max(0.1, (Wi + (target - have) / slope) / Wi);
        set_size(Wi * f * 72, Hi * f * 72);
    }
    if (!done) {
        std::optional<std::pair<double, std::pair<double, double>>> pick;
        for (const auto& r : rounds)
            if (r.first <= target + 0.5 / dpi_ && (!pick || r.first > pick->first)) pick = r;
        if (!pick) pick = *std::min_element(rounds.begin(), rounds.end());
        set_size(pick->second.first * 72, pick->second.second * 72);
    }
    check_pixels(W_ / 72, H_ / 72, dpi_);
    spread();
}

void FigurePage::set_size(double w, double h) {
    W_ = w;
    H_ = h;
    layout();
}

double FigurePage::match_dpi() {
    const auto panels = across();
    double px = 0, best = 0;                     // the data pixels across the panel that needs the most dots an inch, and those
    auto need = [&] {
        px = best = 0;
        for (const auto& [n, axes] : panels)
            if (const double wide = axes->width() / 72; wide > 0 && n / wide > best) best = n / wide, px = n;
    };
    auto exact = [&] { return best > 0 && std::abs(px * (1.0 - kDpiMinF / best)) < 0.02; };
    auto scale = [&] {
        const double f = best / kDpiMinF;
        set_size(W_ * f, H_ * f);
        need();
    };
    need();
    // (a hair more: a borderless picture must not lose its last pixel to a rounding)
    if (best >= kDpiMinF || best <= 0) return std::clamp(best * (1.0 + 1e-6), kDpiMinF, kDpiMaxF);
    for (int r = 0; r < 8; r++) {
        scale();
        if (!spread()) break;
        need();
        if (exact()) break;
    }
    if (!exact()) scale();
    const double eps = 1e-3 / kDpiMinF * 72;
    set_size(W_ + eps, H_ + eps);
    return kDpiMinF;
}

double FigurePage::data_across(const json::object& p) const {
    const Npy n = read_npy((fs::path(folder_) / str(p, "values")).string());
    return n.shape.size() == 2 ? double(n.shape[1]) : 1.0;
}

QRectF FigurePage::crop(double dpi) const {
    if (bare_) return QRectF(0, 0, W_, H_);
    const double pad = (str(o_, "margins") == "pad" ? num(o_, "pad", 0.1) : 0.1) * 72;
    const QRectF all = tight().adjusted(-pad, -pad, pad, pad);
    if (!fitted_) return all;
    const double width = std::max(all.width(), target_in_ * 72) + 1e-3 / dpi * 72;
    return QRectF(all.center().x() - width / 2, all.top(), width, all.height());
}

}  // namespace lamina::app::save::drawing
