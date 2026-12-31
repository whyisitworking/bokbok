/* Chatterbox Nano by Resemble AI: English speech with more expression than the models of bokbok.h, for more computing.
 * Only in libraries built with the feature `chatterbox`.
 *
 *     bb_chatterbox* tts = bb_chatterbox_open("models/chatterbox_nano", 0);
 *     if (!tts || bb_chatterbox_start(tts, "Hello there.", NULL) < 0) ... bb_last_error() ...
 *     const float* samples; int64_t n;
 *     while (bb_chatterbox_next(tts, &samples, &n) > 0) play(samples, n);
 *     bb_chatterbox_free(tts);
 *
 * Errors, threads and the lifetime of what the functions return are as in bokbok.h: functions that return an int give -1
 * after an error, and 0 otherwise unless they say something else. */
#ifndef BOKBOK_CHATTERBOX_H
#define BOKBOK_CHATTERBOX_H

#include "bokbok.h"

#ifdef __cplusplus
extern "C" {
#endif

/* How often the network that shapes the sound runs. More steps take longer. */
#define BB_CHATTERBOX_FAST 0     /* once: some sounds come out rough */
#define BB_CHATTERBOX_BALANCED 1 /* twice (the default) */
#define BB_CHATTERBOX_ORIGINAL 2 /* twice, and computes the voice anew for every piece, as the original does */

typedef struct bb_chatterbox bb_chatterbox;

/* 1 if this CPU has what the model needs (ARMv8.2 with half precision and dot products), else 0. */
BB_API int bb_chatterbox_is_supported(void);
/* Opens <model>.ktw and <model>.cbv. n_threads: 0 for the default. NULL after an error. */
BB_API bb_chatterbox* bb_chatterbox_open(const char* model, int n_threads);
BB_API void bb_chatterbox_free(bb_chatterbox* t); /* NULL is fine */

/* ---- settings ----
 * Each ends the current text: bb_chatterbox_next then returns 0. */
BB_API int bb_chatterbox_set_method(bb_chatterbox* t, int method);
/* Perth, a mark by Resemble AI that is hard to hear, and by which software can tell that the speech is not a person's.
 * On by default; 0 switches it off. */
BB_API int bb_chatterbox_set_watermark(bb_chatterbox* t, int on);
/* Where to keep what is computed of a voice, so that it is there at once the next time. An existing folder of the app's
 * own. NULL, the default, keeps nothing. */
BB_API int bb_chatterbox_set_cache_folder(bb_chatterbox* t, const char* folder);
/* BB_ACCELERATOR_*. The CPU is the default. Returns the one that is in use now, or -1. With the kind
 * BB_ERROR_ACCELERATOR, the GPU cannot be used; speaking then fails until you set another, or allow the CPU to take over
 * with bb_chatterbox_set_cpu_fallback. */
BB_API int bb_chatterbox_set_accelerator(bb_chatterbox* t, int accelerator);
/* Whether the CPU does what the GPU was asked to do and cannot, also in the middle of a text: 1, or 0, the default, as the
 * CPU can be several times slower. Set it before the accelerator, and set that again after a change. This does not end
 * the current text. Returns 0, or -1. */
BB_API int bb_chatterbox_set_cpu_fallback(bb_chatterbox* t, int allowed);
BB_API int bb_chatterbox_get_accelerator(const bb_chatterbox* t);
/* Why the GPU was wanted and is not in use; NULL if there is no problem. It can also fail in the middle of a text. Valid until the next call with t that is not one of the getters. */
BB_API const char* bb_chatterbox_accelerator_problem(const bb_chatterbox* t);

/* ---- voices ---- the first is the default */
BB_API int bb_chatterbox_voice_count(const bb_chatterbox* t);
BB_API const char* bb_chatterbox_voice_name(const bb_chatterbox* t, int i);
/* Computes what is needed of a voice, NULL for the default, so that the first text does not wait for it.
 * Another voice than that of the current text ends it, as the settings do. */
BB_API int bb_chatterbox_prepare(bb_chatterbox* t, const char* voice);

/* ---- speech ---- */
/* Begins a text, which replaces the current one. voice: NULL for the default. There are no mixes. A text without anything
 * but white space is silent. After an error, the current text goes on, unless preparing another
 * voice had begun. */
BB_API int bb_chatterbox_start(bb_chatterbox* t, const char* utf8_text, const char* voice);
/* As bb_tts_next: the next piece, 24 kHz mono, but up to 41 s long. It is that long only when the model loses its way.
 * The GPU takes up to 28 s, the voice's own recording of up to 10 s included. Without bb_chatterbox_set_cpu_fallback, a
 * longer piece is an error of the kind BB_ERROR_ACCELERATOR, as is a lack of memory; the GPU can still speak other texts.
 * Returns 1, 0 at the end of the text, or -1, which also ends it. */
BB_API int bb_chatterbox_next(bb_chatterbox* t, const float** samples, int64_t* n_samples);
/* As bb_tts_words. The words are as they were written, and their times are estimates: in our test, the word shown was
 * the one heard 88.5% of the time. */
BB_API const bb_word* bb_chatterbox_words(const bb_chatterbox* t, int* n_words);

#ifdef __cplusplus
}
#endif
#endif /* BOKBOK_CHATTERBOX_H */
