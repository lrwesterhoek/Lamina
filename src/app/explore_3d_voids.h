// The Void menu of the 3D page.
#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include <QAbstractListModel>
#include <QModelIndex>
#include <QString>
#include <QVariant>

#include "../analysis/explore/explore_voids.h"
#include "explore_3d_ui.h"

namespace lamina::app {

// the Void menu: a line of its own first, then the voids, the largest first. There may be 10^5 of them, and the menu follows
// every step of their Sizes: a line is worded when it is looked at, and they are sorted when one is
class VoidMenu : public QAbstractListModel {
public:
    using QAbstractListModel::QAbstractListModel;
    void set(const QString& first, const VoidSource3D* of);
    int rowCount(const QModelIndex& in = {}) const override { return in.isValid() ? 0 : 1 + int(rows_.size()); }
    QVariant data(const QModelIndex& at, int role) const override;
    int place(int64_t k) const;
    std::string longest() const;

private:
    double radius(int64_t k) const { return (ellipsoids_ ? cat_->drawn.r : explore::sphere_radii(*cat_, largest_))[size_t(k)]; }
    std::string line(int64_t k) const;
    void in_order() const;
    QString first_;
    std::shared_ptr<const explore::VoidCatalogue> cat_;
    mutable std::vector<int64_t> rows_;
    bool ellipsoids_ = true, largest_ = false;
    mutable bool sorted_ = false;
};

}  // namespace lamina::app
