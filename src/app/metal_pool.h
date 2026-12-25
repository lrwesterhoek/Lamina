// macOS: what Metal hands out during a call is let go at the call's end.
#pragma once

#ifdef __APPLE__
extern "C" void* objc_autoreleasePoolPush(void);
extern "C" void objc_autoreleasePoolPop(void*);
#endif

namespace lamina::app {

/* Metal's pass descriptors are autoreleased and hold the pass's textures: without a pool of its own a frame's textures (1.5 GB for
   a preset's picture of 6000 pixels) stay until the event loop comes round, on a thread without one until the thread ends. */
struct [[maybe_unused]] MetalPool {
#ifdef __APPLE__
    void* pool = objc_autoreleasePoolPush();
    ~MetalPool() { objc_autoreleasePoolPop(pool); }
#endif
    MetalPool() = default;
    MetalPool(const MetalPool&) = delete;
    MetalPool& operator=(const MetalPool&) = delete;
};

}  // namespace lamina::app
