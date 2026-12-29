// A field computed from a whole periodic velocity grid (the divergence, shear, vorticity or gradient of the mean flow):
// its value in every cell, by the same spectral derivatives as the planes derivative_planes.cc computes one by one. One
// pass costs about as much as a colour range's planes and gives every plane of the map.
#pragma once

#include <atomic>
#include <cstdint>
#include <functional>
#include <vector>

namespace lamina {

struct DerivedField {
    struct Term {
        int a, b;             // the derivative of the velocity's component a along axis b
        double coef;
    };
    // the field's components, each a sum of terms in this order, rounded to float32, then times its scale
    std::vector<std::vector<Term>> comps;
    std::vector<double> scale;
    // the one component, the root of their squares' sum, their sum, the shear tensor's magnitude (shear_magnitude)
    enum class Value { single, norm, sum, magnitude } value = Value::single;
    // values kept for every cell of a part of the box while it is computed (the derivatives along x)
    int x_terms() const;
};

// 'out' (n^3 values) from 'vel' (n^3 x 3, C order) in a cubic box of side 'box'. It keeps at most about 'most' bytes
// beside them (a part of the box in z at a time; more parts cost time). 'go_on' is asked now and then from the
// caller's thread, 'stop' (a flag raised by any thread) before every line of cells. False: stopped, or a velocity that
// is not a finite number was met ('finite' says which): 'out' is then not to be used.
bool derived_cube(const float* vel, int64_t n, double box, const DerivedField& field, int64_t most, float* out,
                  const std::function<bool()>& go_on, bool* finite = nullptr, const std::atomic<bool>* stop = nullptr);
// parts the box is computed in with that much memory
int64_t derived_cube_parts(int64_t n, const DerivedField& field, int64_t most);

}  // namespace lamina
