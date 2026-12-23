/* Hooks for the golden tests, on top of kitten_tts.h. Not part of the public API: they may change at any time. In the
 * Rust library, only the feature `probes` brings them. */
#ifndef KITTEN_TTS_TEST_H
#define KITTEN_TTS_TEST_H

#include "../include/kitten_tts.h"

#ifdef __cplusplus
extern "C" {
#endif

/* Use this sine noise (N(0,1), [S][9] row major, S = 600 * sum(durations)) for the next kt_synthesize only.
 * If its length does not match, kt_synthesize fails. The data is copied. */
KT_API int kt_set_noise(kt_ctx* c, const float* sine_noise, int64_t n);
/* Called at every stage boundary with the stage tensor in the reference (PyTorch) layout. No function may be called on
 * c from the callback. */
typedef void (*kt_dump_fn)(void* user, const char* stage, const float* data, int ndim, const int64_t* shape);
KT_API int kt_set_dump(kt_ctx* c, kt_dump_fn fn, void* user);

#ifdef __cplusplus
}
#endif
#endif /* KITTEN_TTS_TEST_H */
