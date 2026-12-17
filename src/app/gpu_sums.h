// The mean-field velocity derivatives' passes on the GPU (Qt's RHI compute: Metal on macOS, Vulkan on Linux): the
// sums over the velocity grid's lines that every derivative plane, colour range and plane made ahead needs
// (explore::GradientSums, explore_slice.h). The grid is sent to the GPU in slabs of x-layers and kept there while it
// fits the GPU's share of memory (then a pass reads nothing more); a grid that does not fit goes up slab by slab in
// each pass, and the CPU does the work where there is no GPU (an offscreen Qt platform, no compute, LAMINA_RHI=none,
// LAMINA_NO_GPU_SUMS=1). The sums run in float32 with compensated (Kahan) running sums; the CPU's are doubles in a
// fixed order, so a plane agrees with the CPU's to about 1e-6 of its largest value.
#pragma once

#include <string>

namespace lamina::app {

// on the GUI thread once the application exists: makes Explore's passes ask the GPU (its device is made on its own
// thread at the first pass). Nothing when the build has no RHI.
void start_gpu_sums();
// before the application goes (while Qt is still there): the GPU's thread drops the work queued, stops its job at the
// next slab, lets its device go and ends; later passes are the CPU's. Called again, or without start_gpu_sums, nothing
void stop_gpu_sums();
// "Metal (Apple M1 Max), velocity kept: 12.9 GB of 16.0 GB", or why the CPU does the sums
std::string gpu_sums_status();
// lamina-app --gpu-check FILE.json: {output: a ps_output folder, planes: [[axis, index], ...], kept_gb (optional: the
// GPU's share, 0 = slab by slab)}: each plane's mean-field gradient by the CPU and by the GPU (first pass: the grid
// sent; then again: kept); prints JSON {backend, planes: [{axis, index, max_rel, cpu_ms, gpu_ms, again_ms}]}
int gpu_sums_check(const std::string& path);

}  // namespace lamina::app
