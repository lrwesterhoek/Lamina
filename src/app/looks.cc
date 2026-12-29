#include "looks.h"

#include <algorithm>
#include <mutex>
#include <thread>
#include <utility>

#include <QMetaObject>
#include <QTimer>

#include "../analysis/base/util.h"

namespace lamina::app {

struct Looks::Post {
    std::mutex lock;
    Looks* to = nullptr;
};

Looks::Looks(QObject* parent) : QObject(parent), post_(std::make_shared<Post>()) { post_->to = this; }

Looks::~Looks() {
    const std::lock_guard<std::mutex> l(post_->lock);
    post_->to = nullptr;
}

void Looks::ask(const std::string& key, Look look, bool partly) {
    if (at_once) {
        if (const Then then = look()) then();
        return;
    }
    if (!key.empty()) drop(key);
    waiting_.push_back(std::make_shared<Item>(Item{key, std::move(look), partly}));
    next();
}

void Looks::drop(const std::string& key) {
    std::erase_if(waiting_, [&](const auto& w) { return w->key == key; });
    if (now_ && now_->key == key) now_->dropped = true;
}

bool Looks::asked(const std::string& key) const {
    return (now_ && now_->key == key) || std::any_of(waiting_.begin(), waiting_.end(), [&](const auto& w) { return w->key == key; });
}

void Looks::next() {
    if (now_ || waiting_.empty()) return;
    now_ = waiting_.front();
    waiting_.pop_front();
    run();
}

void Looks::run() {
    std::thread([post = post_, item = now_] {
        auto f = std::make_shared<Found>();
        {
            const RememberedOnly known;
            try {
                f->then = item->look();
            } catch (const std::exception&) {          // (a folder that went while it was read: no answer)
            }
            f->reads = known.missed_reads();
        }
        const std::lock_guard<std::mutex> l(post->lock);
        if (Looks* to = post->to) QMetaObject::invokeMethod(to, [to, f] { to->found(f); }, Qt::QueuedConnection);
    }).detach();
}

void Looks::found(const std::shared_ptr<Found>& f) {
    const std::shared_ptr<Item> item = now_;
    // (what cannot be remembered is read here: LAMINA_NO_VALUE_MEMORY, a file name with a tab)
    constexpr int kRounds = 6;
    const bool lacks = !f->reads.empty(), again = lacks && !item->dropped && ++item->rounds < kRounds;
    if (again) {
        reads_.assign(f->reads.begin(), f->reads.end());
        if (item->partly && f->then) f->then();
        return read_one();
    }
    now_.reset();
    if (!item->dropped) {
        if (lacks) try {
                f->then = item->look();
            } catch (const std::exception&) {
            }
        if (f->then) f->then();
    }
    next();
}

void Looks::read_one() {
    QTimer::singleShot(0, this, [this] {
        if (now_->dropped) {
            reads_.clear();
            now_.reset();
            return next();
        }
        if (reads_.empty()) return run();
        const auto read = std::move(reads_.front());
        reads_.pop_front();
        try {
            read();
        } catch (const std::exception&) {
        }
        read_one();
    });
}

void DiskAnswers::begin(const std::string& list) { before_[list] = std::exchange(shown_[list], {}); }

DiskAnswers::Questions DiskAnswers::questions(const std::vector<std::string>& lists, bool all) {
    std::set<std::string> keys;
    for (const auto& l : lists)
        if (const auto it = shown_.find(l); it != shown_.end()) keys.insert(it->second.begin(), it->second.end());
    Questions out;
    for (const auto& k : keys)
        if (Entry& e = all_.at(k); all || e.due) out.emplace_back(k, e.ask), e.due = false;
    return out;
}

DiskAnswers::Answers DiskAnswers::answers(const Questions& q) {
    Answers out;
    for (const auto& [question, ask] : q) try {
            out.emplace_back(question, ask());
        } catch (const std::exception&) {
        }
    return out;
}

std::set<std::string> DiskAnswers::take(const Answers& a) {
    std::set<std::string> changed;
    for (const auto& [question, answer] : a) {
        Entry& e = all_[question];
        if (e.answer.has_value() && e.same(e.answer, answer)) continue;
        e.answer = answer;
        for (const auto& kv : shown_)
            if (kv.second.count(question)) changed.insert(kv.first);
    }
    return changed;
}

}  // namespace lamina::app
