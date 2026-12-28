// What a window asks of the disk and of the programs running, asked in a thread: a disk that sleeps or a folder with
// thousands of files never holds the window. Each question gives what is to be done with its answer, on the window's thread.
#pragma once
#include <any>
#include <deque>
#include <functional>
#include <map>
#include <memory>
#include <optional>
#include <set>
#include <string>
#include <utility>
#include <vector>

#include <QObject>

namespace lamina::app {

// One question at a time, in the order asked. HDF5 is for the window's thread only: a header that is not remembered yet
// (RememberedOnly) is read there, one per turn of its event loop, and the question asked again.
class Looks : public QObject {
public:
    using Then = std::function<void()>;
    using Look = std::function<Then()>;      // (run in the thread: it holds copies, and touches no widget)
    explicit Looks(QObject* parent = nullptr);
    ~Looks() override;
    // key: a question asked again before its answer came takes the place of the earlier one ('': each is answered).
    // partly: an answer that still lacks headers is used until the whole one comes
    void ask(const std::string& key, Look look, bool partly = false);
    bool asked(const std::string& key) const;       // ... and not answered yet
    void drop(const std::string& key);              // nobody waits for its answer any more
    bool idle() const { return !now_ && waiting_.empty(); }
    inline static bool at_once = false;             // every question answered before ask() returns: the windows that a test reads

private:
    struct Item {
        std::string key;
        Look look;
        bool partly = false, dropped = false;
        int rounds = 0;
    };
    struct Found {
        Then then;
        std::vector<std::function<void()>> reads;
    };
    struct Post;                                    // where the thread hands its answer in, until this object has gone
    void next();
    void run();
    void found(const std::shared_ptr<Found>& f);
    void read_one();
    std::shared_ptr<Post> post_;
    std::shared_ptr<Item> now_;
    std::deque<std::shared_ptr<Item>> waiting_;
    std::deque<std::function<void()>> reads_;
};

// What the disk last said, per question, for the lists of a window: a list is filled from it at once, and a thread asks
// again. A question holds everything its answer hangs on: two that differ are never the same words
class DiskAnswers {
public:
    // a list is about to be filled: the questions that it asks from here on are the ones it shows
    void begin(const std::string& list);
    // the answer last had; none yet: nullopt. It is asked for again where the list did not show it just before
    template <class T>
    std::optional<T> of(const std::string& list, const std::string& question, std::function<T()> ask) {
        if (Looks::at_once) return ask();
        Entry& e = all_[question];
        shown_[list].insert(question);
        if (!before_[list].count(question)) e.due = true;
        if (!e.ask) {
            e.ask = [ask = std::move(ask)] { return std::any(ask()); };
            e.same = [](const std::any& a, const std::any& b) { return std::any_cast<const T&>(a) == std::any_cast<const T&>(b); };
        }
        if (!e.answer.has_value()) return std::nullopt;
        return std::any_cast<const T&>(e.answer);
    }
    using Questions = std::vector<std::pair<std::string, std::function<std::any()>>>;
    using Answers = std::vector<std::pair<std::string, std::any>>;
    // what these lists show, to be asked in a thread: all of it, or what is due
    Questions questions(const std::vector<std::string>& lists, bool all);
    static Answers answers(const Questions& q);     // in the thread (a folder that went meanwhile: no answer)
    std::set<std::string> take(const Answers& a);   // the lists that would show something else now

private:
    struct Entry {
        std::any answer;
        std::function<std::any()> ask;
        bool (*same)(const std::any&, const std::any&) = nullptr;
        bool due = false;
    };
    std::map<std::string, Entry> all_;
    std::map<std::string, std::set<std::string>> shown_, before_;
};

}  // namespace lamina::app
