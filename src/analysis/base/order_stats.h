// The k-th smallest of very many values without ordering them, or even holding them: counted by the top 16 bits of the
// value, which rise with it, then the one range the k-th lies in taken out.
#pragma once
#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <vector>

namespace lamina {

// get(i, x) for i < n: whether there is a value i, and the value in x (T float or double; none negative). It is called
// on several threads, once to count and once more in each at().
template <class T, class Get>
class OrderStatistics {
public:
    OrderStatistics(int64_t n, const Get& get) : n_(n), get_(get), count_(size_t(1) << 16, 0) {
#pragma omp parallel
        {
            std::vector<int64_t> own(count_.size(), 0);
            T x;
#pragma omp for schedule(static)
            for (int64_t i = 0; i < n_; i++)
                if (get_(i, x)) own[top(x)]++;
#pragma omp critical(lamina_order_statistics)
            for (size_t b = 0; b < own.size(); b++) count_[b] += own[b];
        }
        for (const int64_t c : count_) size_ += c;
    }
    int64_t size() const { return size_; }

    // for each k: the k-th smallest (from 0; k < size()) and the one after it (the last: itself again)
    std::vector<std::array<double, 2>> at(const std::vector<int64_t>& ks) const {
        std::vector<int> slot(count_.size(), -1);       // the ranges they lie in, taken out together
        std::vector<std::vector<T>> in;
        std::vector<std::array<size_t, 2>> range;
        std::vector<std::array<int64_t, 2>> place;
        for (const int64_t k : ks) {
            range.push_back({}), place.push_back({});
            for (size_t t = 0; t < 2; t++) {
                int64_t left = std::min(k + int64_t(t), size_ - 1);
                size_t b = 0;
                while (count_[b] <= left) left -= count_[b++];
                if (slot[b] < 0) slot[b] = int(in.size()), in.emplace_back(), in.back().reserve(size_t(count_[b]));
                range.back()[t] = size_t(slot[b]), place.back()[t] = left;
            }
        }
#pragma omp parallel
        {
            std::vector<std::vector<T>> own(in.size());
            T x;
#pragma omp for schedule(static)
            for (int64_t i = 0; i < n_; i++)
                if (get_(i, x) && slot[top(x)] >= 0) own[size_t(slot[top(x)])].push_back(x);
#pragma omp critical(lamina_order_statistics)
            for (size_t s = 0; s < in.size(); s++) in[s].insert(in[s].end(), own[s].begin(), own[s].end());
        }
        std::vector<std::array<double, 2>> out(ks.size());
        for (size_t q = 0; q < ks.size(); q++)
            for (size_t t = 0; t < 2; t++) {
                std::vector<T>& v = in[range[q][t]];
                std::nth_element(v.begin(), v.begin() + place[q][t], v.end());
                out[q][t] = double(v[size_t(place[q][t])]);
            }
        return out;
    }

private:
    static size_t top(T x) {
        if constexpr (sizeof(T) == 4) {
            uint32_t u;
            std::memcpy(&u, &x, 4);
            return size_t(u >> 16);
        } else {
            uint64_t u;
            std::memcpy(&u, &x, 8);
            return size_t(u >> 48);
        }
    }
    int64_t n_, size_ = 0;
    const Get& get_;
    std::vector<int64_t> count_;
};

}  // namespace lamina
