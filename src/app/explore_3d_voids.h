// The Void menu of the 3D page and of the map's presets.
#pragma once

#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include <QAbstractListModel>
#include <QModelIndex>
#include <QString>
#include <QVariant>

#include "../analysis/explore/explore_voids.h"
#include "explore_3d_ui.h"

class QComboBox;

namespace lamina::app {

// the Void menu: lines of its own first, then the voids, the largest first. There may be 10^5 of them, and the menu follows
// every step of their Sizes: a line is worded when it is looked at, and they are sorted when one is
class VoidMenu : public QAbstractListModel {
public:
    using QAbstractListModel::QAbstractListModel;
    static constexpr int64_t kWhole = -1, kFind = -2;          // the data of its own lines, beside the voids' rows
    struct Line {
        QString text;
        std::optional<int64_t> data;             // none: only read
    };
    static QComboBox* combo();
    // the menu's lines, where they are others now; 'also': a void out of the Sizes' range. 'at': the line it then stands on
    void set(QComboBox* box, std::vector<Line> first, const VoidSource3D* of, std::optional<int64_t> also, const std::function<int()>& at);
    bool same(const std::vector<Line>& first, const VoidSource3D* of, std::optional<int64_t> also) const { return key(first, of, also) == key_; }
    int rowCount(const QModelIndex& in = {}) const override { return in.isValid() ? 0 : int(first_.size() + rows_.size()); }
    QVariant data(const QModelIndex& at, int role) const override;
    Qt::ItemFlags flags(const QModelIndex& at) const override;
    int place(int64_t k) const;

private:
    static std::string key(const std::vector<Line>& first, const VoidSource3D* of, std::optional<int64_t> also);
    std::string longest() const;
    double radius(int64_t k) const { return (ellipsoids_ ? cat_->drawn.r : explore::sphere_radii(*cat_, largest_))[size_t(k)]; }
    std::string line(int64_t k) const;
    void in_order() const;
    std::string key_ = "-";
    std::vector<Line> first_;
    std::shared_ptr<const explore::VoidCatalogue> cat_;
    mutable std::vector<int64_t> rows_;
    bool ellipsoids_ = true, largest_ = false;
    mutable bool sorted_ = false;
};

}  // namespace lamina::app
