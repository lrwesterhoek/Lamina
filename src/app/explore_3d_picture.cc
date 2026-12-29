// The Explore tab's 3D page (explore_3d_ui.h): the picture saved.
#include "explore_3d_ui.h"

#include <algorithm>
#include <cmath>
#include <functional>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include <QImage>
#include <QLabel>
#include <QPainter>
#include <QWidget>

#include "../analysis/explore/view3d.h"
#include "explore_3d_make.h"
#include "explore_3d_shells.h"
#include "explore_colour_bar.h"
#include "explore_save.h"
#include "explore_tab.h"
#include "text.h"
#include "view3d_draw.h"
#include "view3d_ui.h"

namespace lamina::app {

namespace json = boost::json;

namespace {

constexpr int kSaveSide = 3000, kSaveMax = 8192;

}  // namespace

std::string View3DPanel::save_title(bool html) const { return shown_ && res_ ? title_words(res_->req.c, html, true) : ""; }

bool View3DPanel::has_bar() const { return !view_->colorbar->isHidden() && view_->colorbar->range(); }

void View3DPanel::with_picture(std::function<void(std::function<QImage()>)> to) {
    if (!shell_work_->newest) {
        to(picture(0));
        return;
    }
    // (as it was when it was asked for: from where it was seen, the void chosen; another range or volume: no picture)
    with_shells_.push_back([this, to = std::move(to), of = res_, look = v3_->transfer(), detail = res_->req.c.contour_detail,
                            contours = res_->req.c.contours, cam = v3_->cam,
                            selected = v3_->selected] {
        if (!shown_ || !res_ || res_ != of || v3_->transfer() != look || res_->req.c.contour_detail != detail ||
            res_->req.c.contours != contours) {
            to(nullptr);
            return;
        }
        const auto now = std::exchange(v3_->cam, cam);
        const auto chosen = std::exchange(v3_->selected, selected), under = std::exchange(v3_->hover_row, std::nullopt);
        const auto file = picture(0);
        v3_->cam = now, v3_->selected = chosen, v3_->hover_row = under;
        to(file);
    });
}

std::function<QImage()> View3DPanel::picture(int side) {
    if (side <= 0) side = kSaveSide;
    const double k = std::max(1.0, std::min<double>(side, kSaveMax) / std::max({v3_->width(), v3_->height(), 1}));
    std::vector<QImage> above, below;
    auto grab = [&](QWidget* w) {
        QImage img(int(std::lround(w->width() * k)), int(std::lround(w->height() * k)), QImage::Format_ARGB32_Premultiplied);
        img.setDevicePixelRatio(k);
        img.fill(view_->palette().window().color());
        w->render(&img);
        return img;
    };
    const json::object o = save::options(save_options ? save_options() : json::object());
    if (o.at("title").as_bool() && res_) {
        const std::string own = save::title_text(o, save_title(), "");
        std::string words;
        if (o.at("title_overlays").as_bool()) {
            if (shells_ || res_->marks_of) words += " · contours";
            if (v3_->voids() && !v3_->voids()->quiet && !v3_->voids()->centres.empty()) words += " · voids";
        }
        QLabel head;
        head.setFont(view_->title->font());
        head.setPalette(view_->title->palette());
        head.setWordWrap(true);
        head.setTextFormat(own.empty() ? Qt::RichText : Qt::PlainText);
        head.setText(qs((own.empty() ? save_title(true) : own) + words));
        head.resize(v3_->width(), head.heightForWidth(v3_->width()));
        above.push_back(grab(&head));
    }
    auto view = v3_->picture_of(k);
    if (o.at("colorbar").as_bool() && has_bar()) {
        view_->colorbar->show_label(o.at("colorbar_label").as_bool());
        below.push_back(grab(view_->colorbar));
        view_->colorbar->show_label(true);
    }
    return [view = std::move(view), above, below, back = view_->palette().window().color()] {
        std::vector<QImage> parts = above;
        parts.push_back(view());
        parts.insert(parts.end(), below.begin(), below.end());
        int W = 0, H = 0;
        for (auto& im : parts) {
            im.setDevicePixelRatio(1.0);
            W = std::max(W, im.width()), H += im.height();
        }
        QImage out(W, H, QImage::Format_ARGB32_Premultiplied);
        out.fill(back);
        QPainter p(&out);
        int y = 0;
        for (const auto& im : parts) {
            p.drawImage(0, y, im);
            y += im.height();
        }
        p.end();
        return out;
    };
}

void View3DPanel::save_png(const std::string& path, int side) {
    finish_shells();
    if (!picture(side)().save(qs(path))) throw std::runtime_error("cannot write " + path);
}

}  // namespace lamina::app
