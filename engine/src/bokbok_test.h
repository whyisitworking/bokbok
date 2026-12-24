/* Hooks for the golden tests, on top of bokbok.h. Not part of the public API: they may change at any time. In the
 * Rust library, only the feature `probes` brings them. */
#ifndef BOKBOK_TEST_H
#define BOKBOK_TEST_H

#include "../include/bokbok.h"

#ifdef __cplusplus
extern "C" {
#endif

/* Use this sine noise (N(0,1), [S][9] row major, S = 600 * sum(durations)) for the next bb_synthesize only.
 * If its length does not match, bb_synthesize fails. The data is copied. */
BB_API int bb_set_noise(bb_ctx* c, const float* sine_noise, int64_t n);
/* Called at every stage boundary with the stage tensor in the reference (PyTorch) layout. No function may be called on
 * c from the callback. */
typedef void (*bb_dump_fn)(void* user, const char* stage, const float* data, int ndim, const int64_t* shape);
BB_API int bb_set_dump(bb_ctx* c, bb_dump_fn fn, void* user);

#ifdef __cplusplus
}
#endif
#endif /* BOKBOK_TEST_H */
