// The button "Missing…" beside a menu of presets: there where some of them are grey for want of files that Lamina can make.
// Its window lists, for each, what is missing with a tick, and puts what is ticked in the queue.
#pragma once
#include <functional>
#include <string>
#include <vector>

#include <QDialog>
#include <QPointer>
#include <QPushButton>

#include <boost/json.hpp>

#include "../analysis/jobs/preset_needs.h"
#include "looks.h"

namespace lamina::app {

class MissingPresets : public QPushButton {
public:
    struct Grey {                                          // a preset the output shown cannot have
        std::string name;
        std::vector<std::string> needs;                    // preset_needs.h's keys
        std::function<bool(const std::vector<std::string>&)> enough;       // it is grey no more once the output has these fields
    };
    // the output shown, those listed, and where the rest is
    struct Shown {
        explore::needs::Output out;
        std::vector<explore::needs::Output> all;
        explore::needs::Places at;
        std::string data_root;
    };
    // the queue: a job of a kind with its settings; the run of an output again with more fields ('caustics', words of FIELDS),
    // which asks first, as it replaces that output's grids (false: not queued)
    struct Queue {
        std::function<void(const std::string& kind, const boost::json::object& spec)> job;
        std::function<bool(const std::string& root, const std::vector<std::string>& more)> again;
    };
    MissingPresets(const std::string& menu, std::function<Shown()> shown, std::function<Queue()> queue);

    // after the menu's items were listed; what they lack is looked for on a thread, and the button is there once it is known
    void set(std::vector<Grey> grey);
    bool looking() const { return !looks_.idle(); }
    void forget() { of_.reset(); }                         // the files are looked at again at the next set()
    boost::json::value dump() const;                       // what is on offer; null where the button is not there
    QDialog* window() const { return window_; }

private:
    struct Item {
        std::string preset;
        explore::needs::Missing what;
    };
    void found(const std::vector<std::vector<explore::needs::Missing>>& lacks);
    void open();
    void make(const std::vector<explore::needs::Missing>& what);
    std::function<Shown()> shown_;
    std::function<Queue()> queue_;
    Looks looks_;
    bool open_ = false;                                    // the button was pressed before that was known
    std::vector<Item> items_;
    explore::needs::Output of_;                            // what items_ are of
    std::vector<Grey> grey_;
    std::string ics_;
    QPointer<QDialog> window_;
};

}  // namespace lamina::app
