// lamina columns: the column copy of a slice stack's fields, so planes through the stack along its other two axes read
// fast (Explore's x- and y-planes of a z-stack). A stack is stored slice by slice, (slices, nv, nu): a plane at fixed u
// touches every disk page of the field's file. The copy '<file>.cols' holds the field in (nu, slices, nv) order, so
// that plane is one contiguous read. It is as big as the field's file. For a stack still being written it copies the
// slices written so far, and the readers ignore it once more slices are written (run it again then).
#include <chrono>
#include <cstdio>
#include <filesystem>
#include <iostream>

#include "../base/cli.h"

#include "../grids/pointstack.h"
#include "../runs/run_times.h"
#include "tools.h"
#include "../../gb_units.h"

namespace fs = std::filesystem;

namespace lamina {

int run_columns(int argc, char** argv) {
    std::string stack;
    std::vector<std::string> fields;
    double memory = 2.0;
    bool force = false, check = false;
    po::options_description opts("lamina columns <stack folder> [options]\n\n"
                                 "A second copy of a stack's fields, for fast slices along its other two axes. It is as large "
                                 "as the fields it copies.\n\n"
                                 "Options");
    opts.add_options()("help,h", "this help")
        ("fields", po::value(&fields)->multitoken(), "the fields to copy (default: all the stack holds)")
        ("memory", po::value(&memory), "GB of slices held at a time (default 2)")
        ("force", po::bool_switch(&force), "write a copy again even when it is current")
        ("check", po::bool_switch(&check), "only say which fields have a current copy, and the space");
    po::options_description hidden;
    hidden.add_options()("stack", po::value(&stack));
    po::positional_options_description pos;
    pos.add("stack", 1);
    po::options_description all;
    all.add(opts).add(hidden);
    po::variables_map vm;
    if (!cli_parse("columns", argc, argv, all, pos, vm)) return 2;
    if (vm.count("help") || stack.empty()) {
        std::cout << opts << std::endl;
        return vm.count("help") ? 0 : 2;
    }
    try {
        PointStack st(stack);
        std::vector<std::string> names = fields.empty() ? st.fields : fields;
        std::string unknown;
        for (const auto& n : names)
            if (std::find(st.fields.begin(), st.fields.end(), n) == st.fields.end()) unknown += (unknown.empty() ? "" : ", ") + n;
        if (!unknown.empty()) {
            std::string held;
            for (size_t i = 0; i < st.fields.size(); i++) held += (i ? ", " : "") + st.fields[i];
            std::cerr << "the stack has no " << unknown << "; it holds " << held << std::endl;
            return 2;
        }
        int64_t written = 0;
        for (auto b : st.done()) written += b;
        double need = 0;
        for (const auto& n : names)
            if (force || !st.columns_ready(n)) need += double(stack_field_bytes(n, st.slices, st.nv, st.nu));
        const double free = disk_free_bytes(st.path);
        std::cout << st.describe() << "\n" << written << " of " << st.slices << " slices written" << std::endl;
        for (const auto& n : names) {
            std::cout << "  " << n << ": " << (st.columns_ready(n) ? "current column copy" : "no current column copy") << ", "
                      << gb::disk(double(stack_field_bytes(n, st.slices, st.nv, st.nu))) << std::endl;
        }
        std::cout << "to write: " << gb::disk(need) << "; free on the disk: " << gb::disk(free) << std::endl;
        if (check || need == 0) return 0;
        if (need > free - 5e9) {
            std::cerr << "not enough free space (keeping 5 GB free); copy fewer fields with --fields" << std::endl;
            return 1;
        }
        if (written < st.slices)
            std::cout << "note: only " << written << " of " << st.slices
                      << " slices are written; run this again when the stack is finished" << std::endl;
        const auto t0 = std::chrono::steady_clock::now();
        auto last = std::chrono::steady_clock::time_point{};
        const auto took = write_columns(st.path, names, memory * gb::kMemory, [&](const std::string& msg) {
            const auto now = std::chrono::steady_clock::now();
            if (std::chrono::duration<double>(now - last).count() > 10) {
                last = now;
                std::cout << msg << std::endl;
            }
        }, force);
        for (const auto& [n, s] : took) {
            char b[128];
            std::snprintf(b, sizeof b, "  %s: %.0f s", n.c_str(), s);
            std::cout << b << std::endl;
        }
        char b[64];
        times::Timing t;
        t.seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        std::snprintf(b, sizeof b, "done in %.0f s", t.seconds);
        std::cout << b << std::endl;
        t.kind = "column copy", t.engine = "CPU", t.fields = names, t.peak_gb = times::own_peak_gb();
        t.cells = double(st.slices) * double(st.nv) * double(st.nu);
        times::record(t);
    } catch (const std::exception& e) {
        std::cerr << "lamina columns: " << e.what() << std::endl;
        return 1;
    }
    return 0;
}

}  // namespace lamina
