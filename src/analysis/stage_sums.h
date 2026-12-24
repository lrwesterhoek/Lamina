// The seconds of stages that come back many times (a snapshot's particles read, a halo's shapes), summed by name and
// printed once: with LAMINA_TIMING=1, "timing <stage> <s>" to stderr as StageClock's marks, in the order first met.
#pragma once
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <string>
#include <utility>
#include <vector>

namespace lamina {

class StageSums {
public:
    StageSums() {
        const char* e = std::getenv("LAMINA_TIMING");
        const std::string v = e ? e : "";
        on_ = !v.empty() && v != "0" && v != "false" && v != "no" && v != "off";
    }
    ~StageSums() { print(); }
    StageSums(const StageSums&) = delete;
    StageSums& operator=(const StageSums&) = delete;

    // the seconds from its start to its end, added to a stage
    class Span {
    public:
        Span(StageSums& s, const char* what) : s_(s), what_(what), t0_(s.on_ ? now() : 0.0) {}
        ~Span() { end(); }
        void end() {
            if (what_ && s_.on_) s_.add(what_, now() - t0_);
            what_ = nullptr;
        }
        Span(const Span&) = delete;
        Span& operator=(const Span&) = delete;

    private:
        StageSums& s_;
        const char* what_;
        double t0_;
    };

    void add(const std::string& what, double seconds) {
        if (!on_) return;
        const std::lock_guard<std::mutex> lock(m_);
        for (auto& [name, sum] : sums_)
            if (name == what) {
                sum += seconds;
                return;
            }
        sums_.emplace_back(what, seconds);
    }
    void print() {
        const std::lock_guard<std::mutex> lock(m_);
        for (const auto& [name, sum] : sums_) std::fprintf(stderr, "timing %s %.3f\n", name.c_str(), sum);
        sums_.clear();
    }

private:
    static double now() {
        return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
    }
    bool on_ = false;
    std::mutex m_;
    std::vector<std::pair<std::string, double>> sums_;
};

}  // namespace lamina
