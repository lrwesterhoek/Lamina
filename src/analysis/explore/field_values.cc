// What the maps show of a field's stored values: see field_values.h.
#include "field_values.h"

#include <cmath>
#include <cstddef>
#include <optional>


namespace lamina::explore {

std::vector<double> component_values(const OutputSet& o, const std::string& name, const std::vector<double>& arr_in,
                                     int64_t cells, const std::string& component_in) {
    if (name == "caustic_class" && is_class_part(component_in)) {
        std::vector<double> out(static_cast<size_t>(cells));
#pragma omp parallel for schedule(static) if (cells >= 65536)
        for (int64_t i = 0; i < cells; i++) out[size_t(i)] = class_part(arr_in[size_t(i)], component_in);
        return out;
    }
    const int nc = o.ncomp(name);
    std::vector<double> curl;                // (a copy only where the values change: the curl's)
    const std::vector<double>& arr = is_curl_field(name) ? (curl = arr_in) : arr_in;
    if (is_curl_field(name)) {          // [W_xy, W_xz, W_yz] = [-w_z, w_y, -w_x] / 2 -> the curl w
        std::vector<double>& arr = curl;
        if (nc == 1) {
            for (double& v : arr) v = -2.0 * v;
        } else {
#pragma omp parallel for schedule(static) if (cells >= 65536)
            for (int64_t i = 0; i < cells; i++) {
                double* p = &arr[size_t(i * nc)];
                const double w0 = p[0], w1 = p[1], w2 = p[2];
                p[0] = 2.0 * -w2;
                p[1] = 2.0 * w1;
                p[2] = 2.0 * -w0;
            }
        }
    }
    std::vector<double> out(static_cast<size_t>(cells));
    if (nc > 1) {
        const ComponentRule rule = component_rule(name, nc, o.dim, component_in);
        if (rule.kind == ComponentRule::Kind::norm) {
#pragma omp parallel for schedule(static) if (cells >= 65536)
            for (int64_t i = 0; i < cells; i++) {
                double acc = 0.0;
                for (int c = 0; c < nc; c++) {
                    const double x = arr[size_t(i * nc + c)];
                    acc += x * x;
                }
                out[size_t(i)] = std::sqrt(acc);
            }
        } else if (rule.kind == ComponentRule::Kind::magnitude) {
#pragma omp parallel for schedule(static) if (cells >= 65536)
            for (int64_t i = 0; i < cells; i++) out[size_t(i)] = shear_magnitude(&arr[size_t(i * nc)], nc);
        } else if (rule.kind == ComponentRule::Kind::trace) {
            const int d = rule.at;
#pragma omp parallel for schedule(static) if (cells >= 65536)
            for (int64_t i = 0; i < cells; i++) {
                double s = 0.0;                 // Python's sum(): 0 + the first, then the rest
                for (int c = 0; c < d; c++) s += arr[size_t(i * nc + c * d + c)];
                out[size_t(i)] = s;
            }
        } else {
            const int idx = rule.at;
#pragma omp parallel for schedule(static) if (cells >= 65536)
            for (int64_t i = 0; i < cells; i++) out[size_t(i)] = arr[size_t(i * nc + idx)];
        }
    } else {
        out = arr;
        out.resize(size_t(cells));
    }
    const double f = o.velocity_factor(name);
    if (f != 1.0) {                      // (times one: the same value)
#pragma omp parallel for schedule(static) if (cells >= 65536)
        for (int64_t i = 0; i < cells; i++) out[size_t(i)] *= f;
    }
    return out;
}

bool fold_exact(const OutputSet& o) {
    if (!o.has("streams")) return false;
    const auto s = o.sidecar();
    if (!s) return true;
    const json::value* p = s->if_contains("periodic");
    if (!p) return true;
    if (p->is_bool()) return p->as_bool();
    if (p->is_null()) return false;
    if (p->is_number()) return p->to_number<double>() != 0.0;
    if (p->is_string()) return !p->as_string().empty();
    return true;
}

std::string weight_of(const OutputSet& o, const std::string& name) {
    const std::string by = name == "velocity" || name == "velocity_rho"                ? "density"
                         : name == "gas_temperature" || name == "gas_metallicity" ? "gas_density" : "";
    return !by.empty() && o.has(by) ? by : "";
}


std::vector<std::string> preview_names(const OutputSet& o, const std::string& name) {
    std::vector<std::string> out;
    if (name == "caustic" && fold_exact(o)) {
        for (const char* nm : {"caustic_class", "streams", "hidden_streams"})
            if (o.has(nm)) out.emplace_back(nm);
    } else if (o.has(name)) {
        out.push_back(name);
    }
    return out;
}

}  // namespace lamina::explore
