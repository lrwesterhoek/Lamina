#include "figure_draw.h"

#include <exception>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <stdexcept>
#include <string>

#include <QImage>

#include "explore_save.h"
#include "figure_grid.h"
#include "figure_io.h"
#include "figure_map.h"
#include "figure_text.h"

namespace lamina::app::save {

using namespace drawing;

namespace fs = std::filesystem;
namespace json = boost::json;

void prepare_native_fonts() { find_fonts(); }

bool save_png(const QImage& img, const std::string& path) {
    try {
        write_png(img, path, img.dotsPerMeterX() * 0.0254);
        return true;
    } catch (const std::exception&) {
        return false;
    }
}

NativeResult draw_native(const std::string& folder, const std::string& out, const json::object* figure) {
    NativeResult r;
    try {
        find_fonts();
        json::value bv;
        if (!figure) {
            std::ifstream f(fs::path(folder) / "figure.json", std::ios::binary);
            if (!f) throw std::runtime_error("cannot read the figure's data in " + folder);
            const std::string text((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
            boost::system::error_code ec;
            bv = json::parse(text, ec);
            if (ec || !bv.is_object()) throw std::runtime_error("unreadable figure data: " + ec.message());
        }
        const json::object& b = figure ? *figure : bv.as_object();
        const json::object opts = options(b.contains("options") ? b.at("options") : json::object());
        const std::string fmt = format_of(out, str(opts, "format", "png"));
        if (fmt == "tiff" && !tiff_ok()) throw std::runtime_error("this app cannot write TIFF: choose PNG or PDF");
        const bool grid = str(b, "kind") == "grid", pixels = writes_pixels(opts);
        if (grid && pixels) grid_pixels(folder, b, opts, fmt, out);
        else r.note = (grid ? grid_figure : pixels ? full_pixels : map_figure)(folder, b, opts, fmt, out);
        r.status = NativeResult::Status::written;
        r.text = out;
    } catch (const TooLargeError& e) {
        r.status = NativeResult::Status::too_large;
        r.text = e.what();
    } catch (const std::exception& e) {
        r.status = NativeResult::Status::failed;
        r.text = e.what();
    }
    return r;
}

}  // namespace lamina::app::save
