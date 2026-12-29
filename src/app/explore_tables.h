// The void tables a preset reads (analysis/voids/void_tables.h): the ones not kept yet are made by 'lamina void-tree' and
// 'lamina basins' in a helper process, one at a time, in the order they were asked for.
#pragma once
#include <QObject>
#include <QStringList>

#include <functional>
#include <map>
#include <memory>
#include <set>
#include <string>
#include <vector>

#include "../analysis/explore/explore_data.h"
#include "../analysis/voids/void_tables.h"

class QProcess;
class QWidget;

namespace lamina::app {

class VoidTables : public QObject {
public:
    using Output = std::shared_ptr<const explore::OutputSet>;
    struct Asked {
        std::string file;              // read it with tables::read_tree / read_fates (any thread; kept in memory)
        bool coming = false;           // being made, or waiting for its turn: the listeners are called then
        std::string why;               // what is being done, else why there is none ('' when the file is there)
        bool ready() const { return !coming && why.empty(); }
    };
    VoidTables(QWidget* owner, std::string lamina);
    ~VoidTables() override;

    // sigma: Mpc; cells: the most cells a side of the basins' grid in it (0: without). fates: of needs::run_of's outputs
    Asked tree(const Output& o, double sigma, int cells = 0);
    Asked fates(const std::vector<Output>& o, double sigma, int cells = 0);
    bool busy() const { return proc_ || asking_ || !queue_.empty(); }
    void stop();                       // a heavy job starts, or nobody waits any more: what is running or waiting ends
    void forget(const std::string& file);      // nobody waits for this one any more (who does after all is told, and asks again)
    void stop_for_job();               // a heavy job starts: stop(), and what was wanted is not made until again()
    void again() { failed_.clear(); }  // those that failed or were not started may be asked for again

    void listen(std::function<void()> f) { listeners_.push_back(std::move(f)); }     // called when one is there, or failed
    std::function<bool(const std::string&, const std::string&)> confirm_heavy;   // (title, text; default a dialog)

private:
    struct Job {
        std::string file, what, sim, root;
        QStringList args;
        double need_gb = 0;
    };
    Asked ask(Job j);
    void next();
    void start(const std::string& why);
    void done(int code);
    void wait_gone();
    static void half_gone(const std::string& table);
    void tell();
    QWidget* owner_;
    std::string lamina_;
    std::vector<Job> queue_;
    Job now_;
    QProcess* proc_ = nullptr;
    std::set<QProcess*> ending_;                       // told to stop, not gone yet
    bool asking_ = false;                              // whether to make now_ is being asked
    std::map<std::string, std::string> failed_;        // file -> why
    std::vector<std::function<void()>> listeners_;
};

}  // namespace lamina::app
