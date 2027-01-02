/* Bokbok: on-device text to speech with KittenTTS 2 (pico / nano / mini) and Kokoro. The C ABI.
 *
 * Functions that can fail return NULL / a negative number and leave a message in bb_last_error(), which is
 * per calling thread: read it on the same thread, right after the failing call. NULL handles are accepted
 * everywhere (they fail or do nothing).
 *
 * For tokens of your own there is bokbok_lowlevel.h.
 */
#ifndef BOKBOK_H
#define BOKBOK_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#if defined(_WIN32)
#define BB_API __declspec(dllexport)
#else
#define BB_API __attribute__((visibility("default")))
#endif

#define BB_SAMPLE_RATE 24000
/* The speeds that bb_tts_start accepts. 1 is normal; below the least, the voices no longer pronounce clearly. */
#define BB_SPEED_MIN 0.7f
#define BB_SPEED_MAX 4.0f

/* Last error message of this thread ("" if none). It is for people to read, and its wording may change. */
BB_API const char* bb_last_error(void);
/* What kind of error that was, for programs. Look at it only after a function has reported a
 * failure: some neither set nor clear it. Later versions may add kinds: treat one that you do not know like
 * BB_ERROR_OTHER. */
BB_API int bb_last_error_kind(void);
#define BB_ERROR_NONE 0          /* no error recorded */
#define BB_ERROR_OTHER 1         /* anything else, such as a bad argument or a lack of memory */
#define BB_ERROR_FILE 2          /* the system could not open or read a file; its contents may be good */
#define BB_ERROR_DAMAGED_FILE 3  /* a file is damaged, or not of the right kind */
#define BB_ERROR_UNKNOWN_VOICE 4 /* the model has no voice of this name, or the mix is wrong */
#define BB_ERROR_SPEED 5         /* the speed is out of range */
#define BB_ERROR_TOO_LONG 6      /* more than BB_MAX_FRAMES in one bb_synthesize (bokbok_lowlevel.h) */
#define BB_ERROR_RECORDING 7     /* no voice can be made from the recording (bokbok_chatterbox.h) */
#define BB_ERROR_ACCELERATOR 8   /* the GPU cannot do the work, and the CPU was not allowed to take over */

/* ---- precision ----
 * No mode is refused: what the CPU has no instructions for runs in a more exact one. On Apple's CPUs (Accelerate) every
 * mode runs as FP32, which is fastest there. With ALBERT on a GPU, BB_PRECISION_FAST is in effect whatever the CPU can
 * do; texts too short for the GPU still use the best that the CPU supports. */
#define BB_PRECISION_FP32 0         /* everything fp32 (default; matches PyTorch in the `exact` tier) */
#define BB_PRECISION_FP16_VOCODER 1 /* vocoder resblock convs in fp16 with fp32 accumulation flushes */
#define BB_PRECISION_FAST 2         /* fastest available: fp16 vocoder (FEAT_FP16) + int8 ALBERT (FEAT_I8MM);
                                       durations may differ by +-1 frame */

/* ---- accelerator ---- */
#define BB_ACCELERATOR_CPU 0 /* the default */
#define BB_ACCELERATOR_GPU 1 /* the decoder and the vocoder's convolutions on the GPU, in fp16 and fp32 whatever the
                                precision mode.
                                Vulkan (feature `vulkan`, for Android): with BB_PRECISION_FAST also ALBERT, except
                                for short texts. Needs Vulkan 1.1, fp16 arithmetic, subgroups and
                                texel buffers large enough for 20 s of speech (longer pieces do not fit:
                                bb_tts_next splits them, unless the CPU may take over).
                                Metal (feature `metal`, for Macs, iPhones and iPads): with BB_PRECISION_FAST also ALBERT, for
                                texts of any length. Needs iOS 26 or macOS 26 and a GPU with Metal 4
                                (A14, M1 or later). Fails while an iPhone app is in the background.
                                Keeps the working memory of up to 30 s of speech (with Vulkan about 170 MB for
                                nano, more for mini and Kokoro) until the engine is freed or switched to the CPU. */

/* ---- text to speech ----
 *
 *     bb_tts* tts = bb_tts_open("models/nano", 2);
 *     if (!tts || bb_tts_start(tts, "Hello there.", "eleanor", 1.0f) < 0) ... bb_last_error() ...
 *     const float* samples; int64_t n;
 *     while (bb_tts_next(tts, &samples, &n) > 0) play(samples, n);
 *     bb_tts_free(tts);
 *
 * Use a bb_tts from one thread at a time, and not from the one that plays: every bb_tts_next computes. */
typedef struct bb_tts bb_tts;
/* model "dir/nano" opens dir/nano.ktw, dir/nano_en.ktv and dir/en_frontend.ktf. n_threads <= 0 picks the
 * default (2); on phones, use as many as there are fast cores. NULL on error. */
BB_API bb_tts* bb_tts_open(const char* model, int n_threads);
BB_API void bb_tts_free(bb_tts* t);
/* A BB_PRECISION_* mode. Returns the mode in effect, which depends on the hardware, or -1. Ends the
 * current text. */
BB_API int bb_tts_set_precision(bb_tts* t, int mode);
/* What does the heaviest part of the work: a BB_ACCELERATOR_*. Returns the one in use from now on, or -1. With the kind
 * BB_ERROR_ACCELERATOR, the GPU cannot be used; every bb_tts_next then fails until you set another, or allow the CPU to
 * take over with bb_tts_set_cpu_fallback. The current text goes on. Preparing the GPU takes a few tenths of a second, so
 * do it early. */
BB_API int bb_tts_set_accelerator(bb_tts* t, int accelerator);
/* Whether the CPU does what the GPU was asked to do and cannot: 1, or 0, the default, as the CPU can be several times
 * slower. Set it before the accelerator, and set that again after a change. With 1, bb_tts_set_accelerator returns
 * BB_ACCELERATOR_CPU if the GPU cannot be used, and bb_last_error() says why; and if the GPU fails on the way, the
 * speech goes on. Without it, bb_tts_next then returns -1 with the kind BB_ERROR_ACCELERATOR. Returns 0, or -1. */
BB_API int bb_tts_set_cpu_fallback(bb_tts* t, int allowed);
/* The one in use, or -1. Turns into BB_ACCELERATOR_CPU if the GPU fails on the way and the CPU may take over. A GPU
 * that hangs, or is kept busy by others, has failed after about 10 s and a tenth of the piece's duration. To try the GPU
 * again, set it again. */
BB_API int bb_tts_get_accelerator(const bb_tts* t);
/* The voices. The first is the default. The name is NULL if i is out of range. */
BB_API int bb_tts_voice_count(const bb_tts* t);
BB_API const char* bb_tts_voice_name(const bb_tts* t, int i);
/* Begins a text (UTF-8, any length), replacing the current one. voice: a name, or NULL for the default, or
 * a mix: "otis+eleanor" in equal parts, or "otis:70+eleanor:30" with a proportion from 0.001 to 1000 for each. speed:
 * BB_SPEED_MIN to BB_SPEED_MAX. Returns 0, or -1, for example if there is no such voice; then the current text goes
 * on. */
BB_API int bb_tts_start(bb_tts* t, const char* utf8_text, const char* voice, float speed);
/* Speaks the next piece: 24 kHz mono in [-1, 1], to be played right after the one before. Usually up to 20 s,
 * and never more than 31 s.
 * Returns 1, 0 at the end of the text, or -1, which also ends it. The kind BB_ERROR_DAMAGED_FILE then means that the
 * model made no valid sound: some damage shows only here, and not in bb_tts_open. Other damage only makes it sound wrong: whoever
 * downloads the files should compare their checksums. The samples stay valid until the
 * next call of bb_tts_next or bb_tts_free. To stop early, just stop calling. */
BB_API int bb_tts_next(bb_tts* t, const float** samples, int64_t* n_samples);
/* The words in the piece that bb_tts_next returned last, in order, for captions and highlighting. What
 * makes no sound, like a dash, is not among them. A word too long for one piece is in each that has a part of it. */
typedef struct bb_word {
    const char* text;             /* as it is spoken, with its punctuation: "$5" makes "five" and "dollars" */
    int64_t text_start, text_end; /* the bytes of the text given to bb_tts_start that it stands for (if that was valid
                                     UTF-8); words that were written as one, like those of "$5", all have the same, and so do
                                     all words of a longer stretch that is spelled out, like "3 + 4 = 7" */
    int64_t start, end;           /* when it is heard, in samples since the start of the whole text */
} bb_word;
/* Valid as long as the samples are. NULL for a NULL t; n_words may be NULL. */
BB_API const bb_word* bb_tts_words(const bb_tts* t, int* n_words);

#ifdef __cplusplus
}
#endif
#endif /* BOKBOK_H */
