#include "figstats.h"

#include <algorithm>
#include <cmath>
#include <limits>

#include "npstats.h"
#include "numpy_ops.h"

namespace lamina::figstats {

namespace {
constexpr double kNaN = std::numeric_limits<double>::quiet_NaN();
}

std::vector<int64_t> histogram(const std::vector<double>& x, const std::vector<double>& edges) {
    const size_t nb = edges.size() > 1 ? edges.size() - 1 : 0;
    std::vector<int64_t> c(nb, 0);
    if (!nb) return c;
    const double lo = edges.front(), hi = edges.back();
    for (double v : x) {
        if (!(v >= lo && v <= hi)) continue;
        // the bin whose left edge is the last one <= v (the right edge closes the last bin)
        size_t i = size_t(std::upper_bound(edges.begin(), edges.end(), v) - edges.begin());
        i = i == 0 ? 0 : i - 1;
        if (i >= nb) i = nb - 1;
        c[i]++;
    }
    return c;
}

std::vector<double> histogram_density(const std::vector<int64_t>& counts, const std::vector<double>& edges) {
    double tot = 0;
    for (int64_t k : counts) tot += double(k);
    std::vector<double> d(counts.size(), kNaN);
    if (!(tot > 0)) return d;
    // numpy's order: n / db / n.sum()
    for (size_t i = 0; i < counts.size(); i++) d[i] = double(counts[i]) / (edges[i + 1] - edges[i]) / tot;
    return d;
}

Kde::Kde(const std::vector<std::vector<double>>& data) {
    d_ = int(data.size());
    n_ = d_ ? data[0].size() : 0;
    data_ = data;
    if (d_ < 1 || d_ > 2 || n_ < size_t(d_) + 1) return;
    const double nd = double(n_), wt = 1.0 / nd;
    // np.cov(dataset, aweights = 1/n): weighted mean, fact = w_sum - w_sum2 / w_sum
    std::vector<double> wv(n_, wt);
    const double w_sum = pairwise_sum<double>(wv.data(), int64_t(n_));
    double w2 = 0;
    {
        std::vector<double> sq(n_, wt * wt);
        w2 = pairwise_sum<double>(sq.data(), int64_t(n_));
    }
    const double fact = w_sum - w2 / w_sum;
    std::vector<double> mean(static_cast<size_t>(d_));
    for (int a = 0; a < d_; a++) {
        std::vector<double> t(n_);
        for (size_t i = 0; i < n_; i++) t[i] = data[size_t(a)][i] * wt;
        mean[size_t(a)] = pairwise_sum<double>(t.data(), int64_t(n_)) / w_sum;
    }
    double c[4] = {0, 0, 0, 0};
    for (int a = 0; a < d_; a++)
        for (int b = 0; b < d_; b++) {
            double s = 0;
            for (size_t i = 0; i < n_; i++)
                s += (data[size_t(a)][i] - mean[size_t(a)]) * ((data[size_t(b)][i] - mean[size_t(b)]) * wt);
            c[a * 2 + b] = s / fact;
        }
    const double neff = 1.0 / w2;
    const double factor = std::pow(neff, -1.0 / double(d_ + 4));
    for (double& v : c) v *= factor * factor;
    cov_ = {c[0], c[1], c[2], c[3]};
    // the lower Cholesky factor L (cov = L L^T) and its inverse
    double l00 = 0, l10 = 0, l11 = 0;
    if (d_ == 1) {
        if (!(c[0] > 0)) return;
        l00 = std::sqrt(c[0]);
        linv_ = {1.0 / l00, 0, 0, 0};
        norm_ = std::pow(2.0 * M_PI, -0.5) / l00;
    } else {
        if (!(c[0] > 0)) return;
        l00 = std::sqrt(c[0]);
        l10 = c[2] / l00;
        const double r = c[3] - l10 * l10;
        if (!(r > 0)) return;
        l11 = std::sqrt(r);
        linv_ = {1.0 / l00, 0, -l10 / (l00 * l11), 1.0 / l11};
        norm_ = std::pow(2.0 * M_PI, -1.0) / (l00 * l11);
    }
    w_.resize(n_ * size_t(d_));
    for (size_t i = 0; i < n_; i++) {
        if (d_ == 1) w_[i] = data[0][i] * linv_[0];
        else {
            const double x = data[0][i], y = data[1][i];
            w_[i * 2] = x / l00;
            w_[i * 2 + 1] = (y - l10 * w_[i * 2]) / l11;
        }
    }
    ok_ = true;
}

std::vector<double> Kde::operator()(const std::vector<std::vector<double>>& pts) const {
    const size_t m = pts.empty() ? 0 : pts[0].size();
    std::vector<double> out(m, kNaN);
    if (!ok_ || int(pts.size()) != d_) return out;
    const double wt = 1.0 / double(n_);
    const double l00 = 1.0 / linv_[0];
    double l10 = 0, l11 = 1;
    if (d_ == 2) {
        l11 = 1.0 / linv_[3];
        l10 = -linv_[2] * l00 * l11;
    }
#pragma omp parallel for schedule(static)
    for (int64_t j = 0; j < int64_t(m); j++) {
        double p0 = 0, p1 = 0;
        if (d_ == 1) p0 = pts[0][size_t(j)] * linv_[0];
        else {
            p0 = pts[0][size_t(j)] / l00;
            p1 = (pts[1][size_t(j)] - l10 * p0) / l11;
        }
        double s = 0;
        for (size_t i = 0; i < n_; i++) {
            double arg;
            if (d_ == 1) {
                const double r = w_[i] - p0;
                arg = r * r;
            } else {
                const double r0 = w_[i * 2] - p0, r1 = w_[i * 2 + 1] - p1;
                arg = r0 * r0 + r1 * r1;
            }
            s += wt * (std::exp(-arg / 2.0) * norm_);
        }
        out[size_t(j)] = s;
    }
    return out;
}

std::vector<double> Kde::at_samples() const { return (*this)(data_); }

std::vector<double> sample_hdr_levels(const std::vector<double>& dens, const std::vector<double>& fractions) {
    std::vector<double> v;
    for (double x : dens)
        if (std::isfinite(x)) v.push_back(x);
    if (v.empty()) return std::vector<double>(fractions.size(), kNaN);
    std::vector<double> q;
    for (double f : fractions) q.push_back(100.0 * (1.0 - f));
    return np_percentiles(v, q);
}

std::vector<double> grid_hdr_levels(const std::vector<double>& pdf, const std::vector<double>& fractions) {
    std::vector<double> z;
    for (double x : pdf)
        if (std::isfinite(x)) z.push_back(x);
    std::sort(z.begin(), z.end(), std::greater<double>());
    const double tot = z.empty() ? 0.0 : pairwise_sum<double>(z.data(), int64_t(z.size()));
    if (z.empty() || !(tot > 0)) return std::vector<double>(fractions.size(), kNaN);
    std::vector<double> mass(z.size());
    double acc = 0;
    for (size_t i = 0; i < z.size(); i++) mass[i] = (acc += z[i]) / tot;
    std::vector<double> out;
    for (double f : fractions) {
        const size_t k = size_t(std::lower_bound(mass.begin(), mass.end(), f) - mass.begin());
        out.push_back(z[std::min(k, z.size() - 1)]);
    }
    return out;
}

namespace {

double gauss(double x, const double* p) { return p[0] * std::exp(-(x - p[1]) * (x - p[1]) / (2.0 * p[2] * p[2])); }

// the 3 x 3 system M d = b by Gaussian elimination with partial pivoting; false when singular
bool solve3(double M[9], double b[3], double d[3]) {
    int idx[3] = {0, 1, 2};
    for (int c = 0; c < 3; c++) {
        int piv = c;
        for (int r = c + 1; r < 3; r++)
            if (std::fabs(M[r * 3 + c]) > std::fabs(M[piv * 3 + c])) piv = r;
        if (!(std::fabs(M[piv * 3 + c]) > 0)) return false;
        if (piv != c) {
            for (int k = 0; k < 3; k++) std::swap(M[c * 3 + k], M[piv * 3 + k]);
            std::swap(b[c], b[piv]);
        }
        for (int r = c + 1; r < 3; r++) {
            const double f = M[r * 3 + c] / M[c * 3 + c];
            for (int k = c; k < 3; k++) M[r * 3 + k] -= f * M[c * 3 + k];
            b[r] -= f * b[c];
        }
    }
    (void)idx;
    for (int r = 2; r >= 0; r--) {
        double s = b[r];
        for (int k = r + 1; k < 3; k++) s -= M[r * 3 + k] * d[k];
        d[r] = s / M[r * 3 + r];
    }
    return std::isfinite(d[0]) && std::isfinite(d[1]) && std::isfinite(d[2]);
}

}  // namespace

GaussFit fit_gaussian(const std::vector<double>& xs, const std::vector<double>& ys) {
    GaussFit out;
    std::vector<double> x, y;
    for (size_t i = 0; i < xs.size() && i < ys.size(); i++)
        if (std::isfinite(xs[i]) && std::isfinite(ys[i]) && ys[i] >= 0) {
            x.push_back(xs[i]);
            y.push_back(ys[i]);
        }
    if (x.size() < 3) return out;
    size_t top = size_t(std::max_element(y.begin(), y.end()) - y.begin());
    if (!(y[top] > 0)) return out;
    double p[3] = {y[top], x[top], 1.0};
    const double start[3] = {p[0], p[1], p[2]};
    const size_t n = x.size();
    auto cost_of = [&](const double* q) {
        double s = 0;
        for (size_t i = 0; i < n; i++) {
            const double r = gauss(x[i], q) - y[i];
            s += r * r;
        }
        return s;
    };
    double cost = cost_of(p), lam = 1e-3;
    bool converged = false;
    for (int it = 0; it < 2000 && !converged; it++) {
        double A[9] = {0}, g[3] = {0};
        for (size_t i = 0; i < n; i++) {
            const double dx = x[i] - p[1], s2 = p[2] * p[2];
            const double e = std::exp(-dx * dx / (2.0 * s2));
            const double J[3] = {e, p[0] * e * dx / s2, p[0] * e * dx * dx / (s2 * p[2])};
            const double r = p[0] * e - y[i];
            for (int a = 0; a < 3; a++) {
                g[a] += J[a] * r;
                for (int b = 0; b < 3; b++) A[a * 3 + b] += J[a] * J[b];
            }
        }
        bool moved = false;
        while (lam < 1e20) {
            double M[9], b[3] = {-g[0], -g[1], -g[2]}, d[3];
            for (int k = 0; k < 9; k++) M[k] = A[k];
            for (int a = 0; a < 3; a++) M[a * 4] += lam * std::max(A[a * 4], 1e-300);
            if (!solve3(M, b, d)) {
                lam *= 4;
                continue;
            }
            const double q[3] = {p[0] + d[0], p[1] + d[1], p[2] + d[2]};
            const double c = cost_of(q);
            if (std::isfinite(c) && c <= cost) {
                double step = 0;
                for (int a = 0; a < 3; a++) step = std::max(step, std::fabs(d[a]) / (std::fabs(p[a]) + 1e-12));
                const double drop = cost - c;
                for (int a = 0; a < 3; a++) p[a] = q[a];
                cost = c;
                lam = std::max(lam / 3.0, 1e-15);
                moved = true;
                // to the least-squares minimum itself (curve_fit's default tolerances stop within ~1e-4 of it)
                if (step <= 1e-13 || drop <= 1e-16 * std::max(c, 1e-300)) converged = true;
                break;
            }
            lam *= 4;
        }
        if (!moved) converged = true;
    }
    if (!(std::isfinite(p[0]) && std::isfinite(p[1]) && std::isfinite(p[2]))) {
        out.a = start[0], out.mu = start[1], out.sigma = start[2];
        return out;
    }
    out.a = p[0], out.mu = p[1], out.sigma = std::fabs(p[2]);    // sigma and -sigma are the same curve
    out.ok = true;
    return out;
}

Moments finite_moments(const std::vector<double>& v) {
    std::vector<double> f;
    for (double x : v)
        if (std::isfinite(x)) f.push_back(x);
    Moments m;
    m.n = int64_t(f.size());
    if (f.empty()) {
        m.mean = m.std = kNaN;
        return m;
    }
    m.mean = np_mean(f.data(), int64_t(f.size()));
    m.std = np_std(f, 0);
    return m;
}

}  // namespace lamina::figstats
