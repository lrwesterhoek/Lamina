// Save in the Explore tab (explore_save.h): what is on screen as a figure's data, the file's name and dialog.
#pragma once

#include <functional>
#include <string>

#include <QString>

#include <boost/json.hpp>

#include "explore_save.h"

class QFormLayout;
class QPushButton;
class QWidget;

namespace lamina::app {

class ExploreControls;

class ExploreSaver {
public:
    explicit ExploreSaver(ExploreControls& controls) : c_(controls) {}

    void build(QFormLayout* mf);
    QWidget* widget(const std::string& name) const;
    void save_tips();                             // the save buttons: what they do now
    bool can_save() const;
    bool busy() const;

    void save_image();                            // Save image…: what is on screen (map, figure grid, 3D), the file dialog
    bool open_save_options();                     // Save options…; false when cancelled
    void set_save_options(const boost::json::object& o, bool remember = true);
    const boost::json::object& save_options() const { return save_options_; }
    save::Context save_context() const;
    std::string save_stem() const;                // the file name (without suffix) a save offers
    // write the picture on screen to 'path': 'how' = '' (by the suffix: a figure, or .npy / .csv values), 'screen' (a
    // PNG as on screen), 'voids' (the voids' CSV). The file is made on another thread: done(ok, message) then
    void save_to(const std::string& path, const std::string& how, std::function<void(bool, const std::string&)> done);
    // the figure's data in 'folder', for --draw-figure (tests): throws on nothing to save
    void write_bundle(const std::string& folder, const boost::json::object& opts) const;

    std::function<int(save::OptionsDialog&)> on_options_dialog;   // tests: drive the dialog in place of exec()
    // tests: the file dialog's answer (the path it opens on, its filters)
    std::function<QString(const QString& start, const QString& filters, QString* chosen)> on_file_dialog;

private:
    QString save_folder(bool* made) const;        // where the file dialog opens: the last folder saved in, else 'explore'
                                                  // under the figures root ('made': made for it now)
    QString ask_save_path(const QString& name, const QString& filters, QString* chosen);
    save::Bundle bundle(const boost::json::object& opts) const;       // what is on screen now, for a thread to write
    save::Bundle map_bundle(const boost::json::object& opts) const;
    save::Bundle grid_bundle(const boost::json::object& opts) const;
    std::string plain_title() const;              // the map's own title (no markup)

    ExploreControls& c_;
    boost::json::object save_options_;
    save::Drawer* drawer_ = nullptr;
    QPushButton *save_btn_ = nullptr, *save_opts_btn_ = nullptr;
    QString save_folder_;                         // the folder saved in last
};

}  // namespace lamina::app
