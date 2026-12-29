// A Gaussian over a periodic or open cube of n^3 cells, through a grid of half the cells a side.
//
// A wide Gaussian is two or three narrower ones, one after the other: a first one that takes the cube to every other
// cell a side, one on those cells (an eighth of them), and a last one back to a cell of the full grid, which is done only
// for the planes asked for. Two samples a Gaussian's width are enough for that: with Gaussians every cell's share in a
// smoothed value is off by the same small fraction, whatever the cells hold (a void beside a cluster keeps its digits),
// 2 exp(-pi^2 v / 2) a step and axis, v the variance in cells of the step's part of the way: below 1e-6 of a value from a
// width of 3.7 cells, 1e-5 at 3.3. The full way takes 10 times the arithmetic, and the memory of the whole cube.
#pragma once
#include <cstdint>
#include <functional>
#include <memory>
#include <vector>

namespace lamina::explore {

class HalfSmoothed {
public:
    // a cube and a width (in cells) this way is made for
    static bool fits(int64_t n, double sigma);
    // the peak bytes of make() on so many threads and what it leaves
    static double need(int64_t n, int threads);
    static int64_t kept_bytes(int64_t n) { return n / 2 * (n / 2) * (n / 2) * int64_t(sizeof(float)); }
    // 'layer' gives the n x n values of the cells' x-layer i, on many threads: a pointer to them where they are, or put
    // in 'own' ('raw': room for a file's bytes). Null when a value is no finite number. 'factor': times every value
    using Layer = std::function<const float*(int64_t i, std::vector<float>& own, std::vector<char>& raw)>;
    static std::shared_ptr<const HalfSmoothed> make(int64_t n, double sigma, bool wrap, double factor, const Layer& layer);
    // the smoothed n x n plane 'index' normal to 'axis', rows = the first remaining axis
    void plane(int axis, int64_t index, std::vector<double>& out) const;

private:
    int64_t n_ = 0;
    bool wrap_ = true;
    std::vector<float> back_;                     // the last Gaussian's weights: 1/2, 3/2, 5/2 .. cells away
    std::unique_ptr<float[]> v_;                  // (n / 2)^3 values, at the corners between 2 x 2 x 2 cells
};

}  // namespace lamina::explore
