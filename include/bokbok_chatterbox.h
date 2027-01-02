/* Chatterbox Nano and Turbo by Resemble AI: English speech with more expression than the models of
 * bokbok.h, for more computing. Only in libraries built with the feature `chatterbox`.
 *
 *     bb_chatterbox* tts = bb_chatterbox_open("models/chatterbox_nano", 0);
 *     if (!tts || bb_chatterbox_start(tts, "Hello there.", NULL) < 0) ... bb_last_error() ...
 *     const float* samples; int64_t n;
 *     while (bb_chatterbox_next(tts, &samples, &n) > 0) play(samples, n);
 *     bb_chatterbox_free(tts);
 *
 * models/chatterbox_turbo is the larger model, Turbo: its language part does 3.4 times the work, so it is slower.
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
#define BB_CHATTERBOX_BALANCED 1 /* twice, with what it has computed of the voice once */
#define BB_CHATTERBOX_ORIGINAL 2 /* twice, and computes the voice anew for every piece, as the original does */
#define BB_CHATTERBOX_AUTO 3     /* BALANCED for the model's own voices and ORIGINAL for added ones: this is the default */

typedef struct bb_chatterbox bb_chatterbox;

/* 1 if this CPU has what the model needs (ARMv8.2 with half precision and dot products), else 0. */
BB_API int bb_chatterbox_is_supported(void);
/* Opens <model>.ktw and <model>.cbv. n_threads: 0 for the default. NULL after an error. */
BB_API bb_chatterbox* bb_chatterbox_open(const char* model, int n_threads);
BB_API void bb_chatterbox_free(bb_chatterbox* t); /* NULL is fine */

/* How freely the model chooses. The defaults are the original's: 0.8, 0.95, 1000 and 1.2. Far from them, it can stumble,
 * repeat itself or lose its way. */
typedef struct bb_chatterbox_sampling {
    float temperature;        /* 0.01 to 100: higher is livelier and less certain */
    float top_p;              /* above 0, up to 1: chooses among the likeliest sounds that together have this probability */
    int top_k;                /* at least 1: chooses among so many of the likeliest sounds */
    float repetition_penalty; /* 0.01 to 100: above 1, what was said before becomes less likely */
} bb_chatterbox_sampling;

/* From the next bb_chatterbox_start on. sampling: NULL for the defaults. After an error, all is as before. */
BB_API int bb_chatterbox_set_sampling(bb_chatterbox* t, const bb_chatterbox_sampling* sampling);
/* From the next bb_chatterbox_start on. Another seed is another way to say the same. The default is 0. */
BB_API int bb_chatterbox_set_seed(bb_chatterbox* t, uint64_t seed);

/* ---- settings that end the current text, except for the accelerator ----
 * bb_chatterbox_next then returns 0. */
BB_API int bb_chatterbox_set_method(bb_chatterbox* t, int method);
/* Perth, a mark by Resemble AI that is hard to hear, and by which software can tell that the speech is not a person's.
 * On by default; 0 switches it off. */
BB_API int bb_chatterbox_set_watermark(bb_chatterbox* t, int on);
/* Where to keep what is computed of a voice, so that it is there at once the next time. An existing folder of the app's
 * own. NULL, the default, keeps nothing. */
BB_API int bb_chatterbox_set_cache_folder(bb_chatterbox* t, const char* folder);
/* BB_ACCELERATOR_*. The CPU is the default. Returns the one that is in use now, or -1. With the kind
 * BB_ERROR_ACCELERATOR, the GPU cannot be used; speaking then fails until you set another, or allow the CPU to take over
 * with bb_chatterbox_set_cpu_fallback. This does not end the current text: the next piece is the first with it. */
BB_API int bb_chatterbox_set_accelerator(bb_chatterbox* t, int accelerator);
/* Whether the CPU does what the GPU was asked to do and cannot, also in the middle of a text: 1, or 0, the default, as the
 * CPU can be several times slower. Set it before the accelerator, and set that again after a change. This does not end
 * the current text. Returns 0, or -1. */
BB_API int bb_chatterbox_set_cpu_fallback(bb_chatterbox* t, int allowed);
BB_API int bb_chatterbox_get_accelerator(const bb_chatterbox* t);
/* Why the GPU was wanted and is not in use; NULL if there is no problem. It can also fail in the middle of a text. Valid until the next call with t that is not one of the getters. */
BB_API const char* bb_chatterbox_accelerator_problem(const bb_chatterbox* t);

/* ---- voices ---- the first is the default. The model's own come first, then the added ones */
BB_API int bb_chatterbox_voice_count(const bb_chatterbox* t);
BB_API const char* bb_chatterbox_voice_name(const bb_chatterbox* t, int i);
/* Computes what is needed of a voice, NULL for the default, so that the first text does not wait for it.
 * Another voice than that of the current text ends it, as the settings do. */
BB_API int bb_chatterbox_prepare(bb_chatterbox* t, const char* voice);
/* Adds the voice of a file (.cbv) with only one, which is read at once and not needed any more. One that was added before
 * under the same name is replaced, which ends the text that it speaks. The names of the model's own voices are taken. The names that
 * bb_chatterbox_voice_name gave are no longer valid. */
BB_API int bb_chatterbox_add_voice(bb_chatterbox* t, const char* path);
/* Forgets an added voice, and deletes what the cache folder has of it, from both models. Ends the text
 * that it speaks. The names that bb_chatterbox_voice_name gave are no longer valid. */
BB_API int bb_chatterbox_remove_voice(bb_chatterbox* t, const char* name);
/* Makes a voice file (.cbv) from a recording. ONLY CLONE YOUR OWN VOICE, OR ONE WHOSE SPEAKER AGREED. Whoever has the file
 * can speak with that voice: keep it where only the app can read it.
 * weights: chatterbox_nano_clone.ktw, for both models, which nothing else needs. samples: mono, -1 to 1, 8,000 to
 * 192,000 a second, more than 5 seconds of one person without music or echo; 10 to 15 are best. name: up to 64 bytes.
 * path: the file to write. It appears only when it is complete, and replaces one that was there. n_threads: 0 for the
 * default. Needs no bb_chatterbox, and frees its memory at the end. If the recording is of no use, the kind of the error
 * is BB_ERROR_RECORDING, and the message says why. */
BB_API int bb_chatterbox_make_voice(const char* weights, const float* samples, int64_t n_samples, int sample_rate,
                                    const char* name, const char* path, int n_threads);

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
