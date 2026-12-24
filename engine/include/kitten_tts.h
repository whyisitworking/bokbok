/* Kitten TTS 2 (pico / nano / mini) and Kokoro native engine: C ABI.
 *
 * kt_tts turns text into speech. Behind it, a kt_frontend turns text into phoneme tokens and a kt_ctx runs the
 * network on them. One kt_ctx is single-threaded from the caller's side: use one context per thread that calls
 * kt_synthesize. Contexts can share one kt_model.
 *
 * Functions that can fail return NULL / a negative number and leave a message in kt_last_error(), which is
 * per calling thread: read it on the same thread, right after the failing call. NULL handles are accepted
 * everywhere (they fail or do nothing). A kt_model must outlive every kt_ctx made from it.
 */
#ifndef KITTEN_TTS_H
#define KITTEN_TTS_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#if defined(_WIN32)
#define KT_API __declspec(dllexport)
#else
#define KT_API __attribute__((visibility("default")))
#endif

#define KT_SAMPLE_RATE 24000
#define KT_STYLE_DIM 256
#define KT_MAX_FRAMES 3000 /* 75 s of audio per call; about 300 MB of scratch at the limit (nano), or 900 (mini, Kokoro) */

typedef struct kt_model kt_model;
typedef struct kt_ctx kt_ctx;
typedef struct kt_voices kt_voices;

/* Last error message of this thread ("" if none). It is for people to read, and its wording may change. */
KT_API const char* kt_last_error(void);
/* What kind of error that was, for programs (Rust library only). Look at it only after a function has reported a
 * failure: some neither set nor clear it. Later versions may add kinds: treat one that you do not know like
 * KT_ERROR_OTHER. */
KT_API int kt_last_error_kind(void);
#define KT_ERROR_NONE 0          /* no error recorded */
#define KT_ERROR_OTHER 1         /* anything else, such as a bad argument or a lack of memory */
#define KT_ERROR_FILE 2          /* the system could not open or read a file; its contents may be good */
#define KT_ERROR_DAMAGED_FILE 3  /* a file is damaged, or not of the right kind */
#define KT_ERROR_UNKNOWN_VOICE 4 /* the model has no voice of this name, or the mix is wrong */
#define KT_ERROR_SPEED 5         /* the speed is out of range */
#define KT_ERROR_TOO_LONG 6      /* more than KT_MAX_FRAMES in one kt_synthesize: use shorter chunks */

/* ---- text to speech: all that most apps need (Rust library only) ----
 *
 *     kt_tts* tts = kt_tts_open("models/nano", 2);
 *     if (!tts || kt_tts_start(tts, "Hello there.", "eleanor", 1.0f) < 0) ... kt_last_error() ...
 *     const float* samples; int64_t n;
 *     while (kt_tts_next(tts, &samples, &n) > 0) play(samples, n);
 *     kt_tts_free(tts);
 *
 * Use a kt_tts from one thread at a time, and not from the one that plays: every kt_tts_next computes. */
typedef struct kt_tts kt_tts;
/* model "dir/nano" opens dir/nano.ktw, dir/nano_en.ktv and dir/en_frontend.ktf. n_threads <= 0 picks the
 * default (2); on phones, use as many as there are fast cores. NULL on error. */
KT_API kt_tts* kt_tts_open(const char* model, int n_threads);
KT_API void kt_tts_free(kt_tts* t);
/* A KT_PRECISION_* mode, see below. Returns the mode in effect, which depends on the hardware, or -1. Ends the
 * current text. */
KT_API int kt_tts_set_precision(kt_tts* t, int mode);
/* What does the heaviest part of the work: a KT_ACCELERATOR_*, see below. Returns the one in use from now on, or -1
 * for bad arguments. If that is KT_ACCELERATOR_CPU though you asked for another, kt_last_error() says why. The
 * current text goes on. Preparing the GPU takes a few tenths of a second, so do it early. */
KT_API int kt_tts_set_accelerator(kt_tts* t, int accelerator);
/* The one in use, or -1. Turns into KT_ACCELERATOR_CPU if the GPU fails on the way; the speech goes on. A
 * GPU that hangs, or is kept busy by others, is given up after about 10 s and a tenth of the piece's duration;
 * then the CPU does the piece. To try the GPU again, set it again. */
KT_API int kt_tts_get_accelerator(const kt_tts* t);
/* The voices. The first is the default. The name is NULL if i is out of range. */
KT_API int kt_tts_voice_count(const kt_tts* t);
KT_API const char* kt_tts_voice_name(const kt_tts* t, int i);
/* Begins a text (UTF-8, any length), replacing the current one. voice: a name, or NULL for the default, or
 * a mix: "otis+eleanor" in equal parts, or "otis:70+eleanor:30" with a proportion from 0.001 to 1000 for each. speed:
 * 0.7 to 4, 1 is normal; below that, the voices no longer pronounce clearly. Returns 0, or -1, for example if there is
 * no such voice; then the current text goes on. */
KT_API int kt_tts_start(kt_tts* t, const char* utf8_text, const char* voice, float speed);
/* Speaks the next piece: 24 kHz mono in [-1, 1], to be played right after the one before. Usually up to 20 s,
 * and never more than 31 s.
 * Returns 1, 0 at the end of the text, or -1, which also ends it. The kind KT_ERROR_DAMAGED_FILE then means that the
 * model made no valid sound: some damage shows only here, and not in kt_tts_open. Other damage only makes it sound wrong: whoever
 * downloads the files should compare their checksums. The samples stay valid until the
 * next call of kt_tts_next or kt_tts_free. To stop early, just stop calling. */
KT_API int kt_tts_next(kt_tts* t, const float** samples, int64_t* n_samples);
/* The words in the piece that kt_tts_next returned last, in order, for captions and highlighting. What
 * makes no sound, like a dash, is not among them. A word too long for one piece is in each that has a part of it. */
typedef struct kt_word {
    const char* text;             /* as it is spoken, with its punctuation: "$5" makes "five" and "dollars" */
    int64_t text_start, text_end; /* the bytes of the text given to kt_tts_start that it stands for (if that was valid
                                     UTF-8); words that were written as one, like those of "$5", all have the same, and so do
                                     all words of a longer stretch that is spelled out, like "3 + 4 = 7" */
    int64_t start, end;           /* when it is heard, in samples since the start of the whole text */
} kt_word;
/* Valid as long as the samples are. NULL for a NULL t; n_words may be NULL. */
KT_API const kt_word* kt_tts_words(const kt_tts* t, int* n_words);

/* ==== The parts behind it, for more control ==== */

/* ---- model ---- */
/* Data files are mapped, not read: do not modify one while it is loaded. To update it, write a new file and
 * rename it over the old one. */
KT_API kt_model* kt_model_load(const char* ktw_path);
KT_API void kt_model_free(kt_model* m);

/* ---- context ---- */
/* n_threads <= 0 picks a default (4); at most 64. On phones, the number of fast cores is usually best. */
KT_API kt_ctx* kt_ctx_new(kt_model* m, int n_threads);
KT_API void kt_ctx_free(kt_ctx* c);
/* Pin the context's worker threads to the given CPU ids, worker i to cpus[i % n] (Android/Linux; a no-op
 * returning 0 elsewhere). The thread that calls kt_synthesize also does work and is never pinned by the
 * engine: pin it yourself if wanted. Returns 0, or -1 if the OS refused (e.g. a CPU outside the app's set). */
KT_API int kt_ctx_pin(kt_ctx* c, const int* cpus, int n);

/* Run the network on one chunk of tokens ([0] + ids + [10, 0], or + [0] for Kokoro; 2..512 tokens; speed in [0.1, 10]).
 * One call may produce at most KT_MAX_FRAMES duration frames (40 per second of audio): chunk text by
 * sentence, as the Python package does.
 * style: 256 floats (the voice pack row for this token count; see kt_voices_style).
 * Returns the number of samples (= 600 * sum(durations)), or -1 on error.
 * The raw waveform and durations stay valid until the next call on this context. If no sample is finite, the model
 * file is damaged; kt_tts_next checks that itself. */
KT_API int64_t kt_synthesize(kt_ctx* c, const int32_t* tokens, int n_tokens, const float* style, float speed);
KT_API const float* kt_wav(const kt_ctx* c, int64_t* n_samples);

/* Several chunks (e.g. the sentences of a paragraph). With 6+ threads they are pipelined: while the vocoder
 * renders chunk i, the text and prosody networks already run on chunk i+1, on a separate share of the
 * context's threads (1.78x on a Snapdragon 8 Elite at 8 threads). With fewer threads the chunks run one at a
 * time on the whole pool, which is faster there. With the GPU they always overlap, from the second chunk on, on
 * the whole pool. KT_PIPELINE=0|1 overrides the choice. on_audio is
 * called on the calling thread for each chunk, in order, as soon as its audio is ready; inside it, kt_wav and
 * kt_durations return that chunk; no other function may be called on c there, and the callback must not throw.
 * Return nonzero from on_audio to continue, 0 to stop. The result equals
 * calling kt_synthesize chunk by chunk with the same seed. Returns the number of chunks delivered, or -1. */
typedef int (*kt_audio_fn)(void* user, int chunk);
KT_API int kt_synthesize_batch(kt_ctx* c, int n_chunks, const int32_t* const* tokens, const int* n_tokens,
                               const float* const* styles, float speed, kt_audio_fn on_audio, void* user);
KT_API const int32_t* kt_durations(const kt_ctx* c, int* n_tokens);

/* Host post-processing of one chunk, identical to the Python package: clip to [-1, 1], trim the pad
 * frames (the first one too unless keep_start), 5 ms fades. Writes at most n samples to out and returns
 * the length. out may equal wav. For KittenTTS only: Kokoro speaks into its padding, so play its kt_wav whole. */
KT_API int64_t kt_postprocess(const float* wav, int64_t n, const int32_t* durations, int n_tokens,
                              int keep_start, float* out);

/* Peak scratch memory of the last kt_synthesize, in bytes, the GPU's included (weights are not counted). */
KT_API size_t kt_peak_scratch_bytes(const kt_ctx* c);
/* With KT_PROFILE set in the environment: per-stage times (ms) of the last kt_synthesize, as
 * "stage=ms;stage=ms;...". Empty otherwise. Valid until the next call on this context. */
KT_API const char* kt_profile(const kt_ctx* c);
/* Release cached scratch memory back to the system. */
KT_API void kt_ctx_trim(kt_ctx* c);

/* ---- precision ---- */
#define KT_PRECISION_FP32 0         /* everything fp32 (default; matches PyTorch in the `exact` tier) */
#define KT_PRECISION_FP16_VOCODER 1 /* vocoder resblock convs in fp16 with fp32 accumulation flushes */
#define KT_PRECISION_FAST 2         /* fastest available: fp16 vocoder (FEAT_FP16) + int8 ALBERT (FEAT_I8MM);
                                       durations may differ by +-1 frame */
/* No mode is refused: what the CPU has no instructions for runs in fp32 instead (see kt_ctx_get_precision). */
/* Like its kt_tts_* namesake: returns the mode in effect (see kt_ctx_get_precision), or -1 for bad arguments.
 * The environment variable KT_PRECISION=fp16|fast sets the mode for new contexts. */
KT_API int kt_ctx_set_precision(kt_ctx* c, int mode);
/* The mode actually in effect: KT_PRECISION_FAST may become FP16_VOCODER or FP32 on CPUs without I8MM/FP16,
 * and on Apple (Accelerate) every mode runs as FP32, which is fastest there. With ALBERT on a GPU, it is
 * KT_PRECISION_FAST whatever the CPU can do; texts too short for the GPU still use the best the CPU supports. */
KT_API int kt_ctx_get_precision(const kt_ctx* c);
/* ---- accelerator (Rust library only) ---- */
#define KT_ACCELERATOR_CPU 0 /* the default */
#define KT_ACCELERATOR_GPU 1 /* the decoder and the vocoder's convolutions on the GPU, in fp16 and fp32 whatever the
                                precision mode.
                                Vulkan (feature `vulkan`, for Android): with KT_PRECISION_FAST also ALBERT, except
                                for short texts. Needs Vulkan 1.1, fp16 arithmetic, subgroups and
                                texel buffers large enough for 20 s of speech (longer pieces that do not fit run on
                                the CPU).
                                Metal (feature `metal`, for Macs): with KT_PRECISION_FAST also ALBERT, for
                                texts of any length. Needs macOS 26 and a GPU with Metal 4.
                                Keeps the working memory of up to 30 s of speech (with Vulkan about 170 MB for
                                nano, more for mini and Kokoro) until the engine is freed, switched to the CPU or,
                                for a kt_ctx, trimmed. */
/* Both like their kt_tts_* namesakes. KT_ACCELERATOR=gpu sets it for new contexts, which then fail if there is no
 * GPU to use. */
KT_API int kt_ctx_set_accelerator(kt_ctx* c, int accelerator);
KT_API int kt_ctx_get_accelerator(const kt_ctx* c);
/* 1 if this CPU has fp16 arithmetic / int8 matrix multiply. */
KT_API int kt_fp16_supported(void);
KT_API int kt_i8mm_supported(void);

/* ---- randomness ---- */
/* Seed of the decoder's noise for the next kt_synthesize calls (default 0; each call advances it). */
KT_API void kt_set_seed(kt_ctx* c, uint64_t seed);

/* ---- English text front end ----
 * Text -> phoneme token chunks, exactly as KittenTTS' Python front end for its models (tts_norm, misaki
 * with spaCy's tagger, CMUdict and the BART fallback, 350-phoneme chunks). Data: en_frontend.ktf.
 * A kt_frontend is not thread-safe: use one per thread. */
typedef struct kt_frontend kt_frontend;
KT_API kt_frontend* kt_frontend_load(const char* ktf_path);
KT_API void kt_frontend_free(kt_frontend* f);
/* Read for this model from now on (Rust library only). Needed for Kokoro, which reads like its own Python package:
 * without tts_norm, line by line. m is not kept. Returns 0, or -1 for NULL. */
KT_API int kt_frontend_set_model(kt_frontend* f, const kt_model* m);
/* Run on NUL-terminated UTF-8 text of at most 10,000 code points (about 10 minutes of speech; split longer
 * text by paragraph). Returns the number of chunks (0 for text with nothing to say), or -1. Runs of more
 * than 80 characters without whitespace, links apart, are (but for Kokoro) broken with a space every 80 characters. Results stay valid
 * until the next call on f. On Android, convert Java strings to UTF-8 in Java/Kotlin
 * (getBytes(UTF_8)), not with JNI GetStringUTFChars, whose "modified UTF-8" mangles emoji. */
KT_API int kt_frontend_run(kt_frontend* f, const char* utf8_text);
/* Token ids of chunk i, with start and end tokens, ready for kt_synthesize. */
KT_API const int32_t* kt_frontend_tokens(const kt_frontend* f, int chunk, int* n_tokens);
/* The phonemes of chunk i, and the normalised text (for Kokoro, the text without links), as UTF-8 (for display and debugging). */
KT_API const char* kt_frontend_phonemes(const kt_frontend* f, int chunk);
KT_API const char* kt_frontend_text(const kt_frontend* f);

/* ---- voices ---- */
KT_API kt_voices* kt_voices_load(const char* ktv_path);
KT_API void kt_voices_free(kt_voices* v);
KT_API int kt_voices_count(const kt_voices* v);
/* NULL if i is out of range. */
KT_API const char* kt_voices_name(const kt_voices* v, int i);
/* Copies the style row for a chunk of n_tokens tokens into out[256]. name can be a mix. Returns 0, or -1 if no such voice. */
KT_API int kt_voices_style(const kt_voices* v, const char* name, int n_tokens, float* out);

#ifdef __cplusplus
}
#endif
#endif /* KITTEN_TTS_H */
