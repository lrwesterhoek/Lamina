// The statistics the figure scripts used to take with numpy, scipy and matplotlib before they drew (the scripts now
// only draw lamina's tables): histograms with numpy's bin rule, scipy's Gaussian KDE (Scott's bandwidth), the levels
// whose contours enclose given fractions of a sample or of a gridded pdf, and a least-squares Gaussian fit.
#pragma once
#include <array>
#include <cstdint>
#include <vector>

namespace lamina::figstats {

// np.histogram(x, bins=edges) for increasing edges: bin i holds edges[i] <= x < edges[i + 1], the last bin also its
// right edge; values outside [edges.front(), edges.back()] and NaN are left out.
std::vector<int64_t> histogram(const std::vector<double>& x, const std::vector<double>& edges);
// np.histogram(..., density=True): counts / (sum of counts * bin width); NaN everywhere when no value falls in.
std::vector<double> histogram_density(const std::vector<int64_t>& counts, const std::vector<double>& edges);
// The same over all finite values of x, those outside the edges too: the share of them per unit width (0 without any).
std::vector<double> histogram_share(const std::vector<double>& x, const std::vector<double>& edges);

// scipy.stats.gaussian_kde(data, bw_method='scott') of d = 1 or 2 variables (data[v][i]: variable v of sample i):
// the sample covariance (ddof 1) times n^(-2/(d+4)) as the kernel's covariance.
class Kde {
public:
    explicit Kde(const std::vector<std::vector<double>>& data);
    int dim() const { return d_; }
    size_t size() const { return n_; }
    bool ok() const { return ok_; }      // false: fewer than d + 1 samples or a singular covariance
    // the density at the points pts[v][j] (one value per j)
    std::vector<double> operator()(const std::vector<std::vector<double>>& pts) const;
    // the density at each sample itself
    std::vector<double> at_samples() const;
    std::array<double, 4> covariance() const { return cov_; }

private:
    int d_ = 1;
    size_t n_ = 0;
    bool ok_ = false;
    std::vector<std::vector<double>> data_;
    std::vector<double> w_;               // the samples whitened by the kernel's Cholesky factor (n x d)
    std::array<double, 4> cov_{}, linv_{};
    double norm_ = 0;
};

// figures.sample_hdr_levels: per fraction f the value of the density at the samples that a fraction f of them lies
// above (np.quantile(v, 1 - f) of the finite values); NaN without any.
std::vector<double> sample_hdr_levels(const std::vector<double>& density_at_samples, const std::vector<double>& fractions);
// figures.grid_hdr_levels: per fraction f the level of a gridded pdf whose upper set holds f of its mass.
std::vector<double> grid_hdr_levels(const std::vector<double>& pdf, const std::vector<double>& fractions);

// A x exp(-(x - mu)^2 / 2 sigma^2) fitted to (x, y) by least squares from A = max y, mu at that max, sigma = 1
// (plot_PDF_CDF's curve_fit, run to the minimum: curve_fit's default tolerances stopped up to ~1e-4 short of it). Only
// the finite points with y >= 0; ok false (A, mu, sigma = 0, 0, 1) with fewer than 3 or an all-zero y, and the start
// values when the fit does not converge. sigma >= 0.
struct GaussFit {
    double a = 0, mu = 0, sigma = 1;
    bool ok = false;
};
GaussFit fit_gaussian(const std::vector<double>& x, const std::vector<double>& y);

// The mean and the standard deviation (ddof 0) of the finite values (NaN, NaN without any); 'n' their count.
struct Moments {
    double mean = 0, std = 0;
    int64_t n = 0;
};
Moments finite_moments(const std::vector<double>& v);

}  // namespace lamina::figstats
