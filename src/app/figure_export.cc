// Export from the Figures tab (figure_export.h).
#include "figure_export.h"

#include "../posix_compat.h"

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cmath>
#include <filesystem>

#include <QImage>
#include <QImageReader>
#include <QPageSize>
#include <QPainter>
#include <QPdfWriter>

namespace lamina::app {

namespace fs = std::filesystem;

namespace {

std::string ending(const fs::path& p) {
    std::string e = p.extension().generic_string();
    std::transform(e.begin(), e.end(), e.begin(), [](unsigned char c) { return char(std::tolower(c)); });
    return e;
}

// the figure's own file with this ending, "" when it has none
std::string file_with(const std::string& figure, const std::string& e) {
    for (const std::string& f : figure_files(figure))
        if (ending(f) == e) return f;
    return "";
}

// a PDF of one page, the image on it at its own size
bool image_to_pdf(const std::string& image, const std::string& to) {
    QImageReader reader(QString::fromStdString(image));
    const QImage img = reader.read();
    if (img.isNull()) return false;
    const double per_inch = img.dotsPerMeterX() > 1000 ? img.dotsPerMeterX() * 0.0254 : 300.;   // (no real size stored: 300 dpi)
    QPdfWriter pdf(QString::fromStdString(to));
    pdf.setResolution(std::max(72, int(std::lround(per_inch))));
    pdf.setPageSize(QPageSize(QSizeF(img.width() / per_inch, img.height() / per_inch), QPageSize::Inch, QString(), QPageSize::ExactMatch));
    pdf.setPageMargins(QMarginsF(0, 0, 0, 0));
    QPainter p;
    if (!p.begin(&pdf)) return false;
    p.drawImage(QRect(0, 0, pdf.width(), pdf.height()), img);
    return p.end();
}

// one file, written beside its place first: a figure that was there stays whole when this fails
void make(const std::string& figure, const fs::path& to, bool replace, ExportResult& out) {
    std::error_code ec;
    if (!replace && fs::exists(to, ec)) {
        out.there.push_back(to.generic_string());
        return;
    }
    const std::string e = ending(to), own = file_with(figure, e);
    if (!own.empty() && fs::equivalent(own, to, ec)) {           // exported onto itself
        out.written.push_back(to.generic_string());
        return;
    }
    fs::create_directories(to.parent_path(), ec);
    const fs::path part = to.parent_path() / ("." + to.stem().generic_string() + ".part" + e);
    bool ok = false;
    if (!own.empty()) {
        ok = fs::copy_file(own, part, fs::copy_options::overwrite_existing, ec);
    } else if (e == ".pdf") {
        ok = image_to_pdf(figure, part.generic_string());
        out.images_in_pdf += ok;
    } else {
        const QImage img = QImageReader(QString::fromStdString(figure)).read();
        ok = !img.isNull() && img.save(QString::fromStdString(part.generic_string()));
    }
    ec.clear();
    ok = ok && lamina_rename(part.string().c_str(), to.string().c_str()) == 0;
    if (!ok) {
        std::error_code gone;
        fs::remove(part, gone);
        out.failed.push_back(to.generic_string());
        return;
    }
    out.written.push_back(to.generic_string());
}

}  // namespace

bool saved_together(const std::string& a, const std::string& b) {
    std::error_code ec;
    const auto s = fs::last_write_time(a, ec);
    if (ec) return false;
    const auto t = fs::last_write_time(b, ec);
    return !ec && (t > s ? t - s : s - t) <= std::chrono::minutes(2);
}

std::vector<std::string> figure_files(const std::string& path) {
    std::vector<std::string> out{path};
    for (const char* e : {".png", ".pdf"}) {
        const std::string other = fs::path(path).replace_extension(e).generic_string();
        if (other != path && saved_together(path, other)) out.push_back(other);
    }
    return out;
}

ExportResult export_figures(const std::vector<std::string>& figures, const std::string& folder, ExportFormat format, bool replace) {
    ExportResult out;
    if (figures.empty()) return out;
    fs::path common = fs::path(figures[0]).parent_path();
    for (const std::string& f : figures)
        while (common.has_relative_path()) {
            const fs::path rel = fs::path(f).parent_path().lexically_relative(common);
            if (!rel.empty() && *rel.begin() != "..") break;
            common = common.parent_path();
        }
    for (const std::string& f : figures) {
        const fs::path to = fs::path(folder) / fs::path(f).lexically_relative(common);
        std::vector<const char*> want;
        if (format != ExportFormat::pdf) want.push_back(".png");
        if (format != ExportFormat::png) want.push_back(".pdf");
        if (ending(f) == ".pdf" && file_with(f, ".png").empty()) {
            out.no_png += format != ExportFormat::pdf;
            want = {".pdf"};
        }
        for (const char* e : want) make(f, fs::path(to).replace_extension(e), replace, out);
    }
    return out;
}

ExportResult export_figure(const std::string& figure, const std::string& to, bool replace) {
    ExportResult out;
    fs::path p(to);
    if (ending(p) != ".pdf" && ending(p) != ".png") p += file_with(figure, ".png").empty() ? ".pdf" : ".png";
    if (ending(p) == ".png" && ending(figure) == ".pdf" && file_with(figure, ".png").empty()) {
        out.no_png = 1;
        p.replace_extension(".pdf");
    }
    make(figure, p, replace, out);
    return out;
}

}  // namespace lamina::app
