#pragma once
// One host entry per exercise and four separately named device entries.
// The Python runner always calls on the current stream, keeping both buffers alive.
#ifdef LC_HOST_TEST
#ifdef _WIN32
#define LC_EXPORT extern "C" __declspec(dllexport)
#else
#define LC_EXPORT extern "C"
#endif
#define LC_CALL(kernel, ...) do { \
    AscendC::model_blocks = blocks; \
    for (uint32_t b = 0; b < blocks; ++b) { \
        AscendC::model_id = b; \
        kernel(__VA_ARGS__); \
    } \
} while (0)
#else
#define LC_EXPORT extern "C" __attribute__((visibility("default")))
#define LC_CALL(kernel, ...) kernel<<<blocks, nullptr, stream>>>(__VA_ARGS__)
#endif
