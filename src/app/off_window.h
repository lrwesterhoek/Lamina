// Work away from the window's thread whose answer comes back to it: for a Worker (worker.h), and for one read.
#pragma once
#include <QCoreApplication>
#include <QMetaObject>
#include <QPointer>

#include <exception>
#include <functional>
#include <thread>
#include <type_traits>
#include <utility>

namespace lamina::app {

// a Worker's way back: calls on the thread of 'context', none once that is gone
inline std::function<void(std::function<void()>)> back_to(QObject* context) {
    return [context](std::function<void()> call) { QMetaObject::invokeMethod(context, std::move(call), Qt::QueuedConnection); };
}

// read() on a thread of its own, then done(owner, what it gave) on the window's thread while 'owner' is still there. A read
// that throws gave the empty value
template <class Owner, class Read, class Done>
void off_window(Owner* owner, Read read, Done done) {
    std::thread([self = QPointer<Owner>(owner), read = std::move(read), done = std::move(done)]() mutable {
        std::decay_t<decltype(read())> got{};
        try {
            got = read();
        } catch (const std::exception&) {
        }
        QMetaObject::invokeMethod(qApp, [self, done = std::move(done), got = std::move(got)]() mutable {
            if (self) done(*self, std::move(got));
        }, Qt::QueuedConnection);
    }).detach();
}

}  // namespace lamina::app
