/* Bokbok: the parts behind bokbok.h, for phoneme tokens of your own.
 *
 * A bb_ctx runs the network of a bb_model on tokens. It is single-threaded from the caller's side: use one context per
 * thread that calls bb_synthesize. Contexts can share one bb_model, which must outlive them all. Errors work as in
 * bokbok.h.
 *
 * The Swift package's library does not have these functions.
 */
#ifndef BOKBOK_LOWLEVEL_H
#define BOKBOK_LOWLEVEL_H

#include "bokbok.h"

#ifdef __cplusplus
extern "C" {
#endif

#define BB_STYLE_DIM 256
#define BB_MAX_FRAMES 3000 /* 75 s of audio per call; about 300 MB of scratch at the limit (nano), or 900 (mini, Kokoro) */

typedef struct bb_model bb_model;
typedef struct bb_ctx bb_ctx;
typedef struct bb_voices bb_voices;

/* ---- model ---- */
/* Data files are mapped, not read: do not modify one while it is loaded. To update it, write a new file and
 * rename it over the old one. */
BB_API bb_model* bb_model_load(const char* ktw_path);
BB_API void bb_model_free(bb_model* m);

/* ---- context ---- */
/* n_threads <= 0 picks the default (2); at most 64. On phones, the number of fast cores is usually best. */
BB_API bb_ctx* bb_ctx_new(bb_model* m, int n_threads);
BB_API void bb_ctx_free(bb_ctx* c);

/* Run the network on one chunk of tokens ([0] + ids + [10, 0], or + [0] for Kokoro; 2..512 tokens; speed in [0.1, 10]).
 * One call may produce at most BB_MAX_FRAMES duration frames (40 per second of audio): chunk text by
 * sentence, as the Python package does.
 * style: 256 floats (the voice pack row for this token count; see bb_voices_style).
 * Returns the number of samples (= 600 * sum(durations)), or -1 on error.
 * The raw waveform and durations stay valid until the next call on this context. If no sample is finite, the model
 * file is damaged; bb_tts_next checks that itself. */
BB_API int64_t bb_synthesize(bb_ctx* c, const int32_t* tokens, int n_tokens, const float* style, float speed);
BB_API const float* bb_wav(const bb_ctx* c, int64_t* n_samples);

/* Several chunks (e.g. the sentences of a paragraph). With 6+ threads they are pipelined: while the vocoder
 * renders chunk i, the text and prosody networks already run on chunk i+1, on a separate share of the
 * context's threads (1.78x on a Snapdragon 8 Elite at 8 threads). With fewer threads the chunks run one at a
 * time on the whole pool, which is faster there. With the GPU they always overlap, from the second chunk on, on
 * the whole pool. BB_PIPELINE=0|1 overrides the choice. on_audio is
 * called on the calling thread for each chunk, in order, as soon as its audio is ready; inside it, bb_wav and
 * bb_durations return that chunk; no other function may be called on c there, and the callback must not throw.
 * Return nonzero from on_audio to continue, 0 to stop. The result equals
 * calling bb_synthesize chunk by chunk with the same seed. Returns the number of chunks delivered, or -1. */
typedef int (*bb_audio_fn)(void* user, int chunk);
BB_API int bb_synthesize_batch(bb_ctx* c, int n_chunks, const int32_t* const* tokens, const int* n_tokens,
                               const float* const* styles, float speed, bb_audio_fn on_audio, void* user);
BB_API const int32_t* bb_durations(const bb_ctx* c, int* n_tokens);

/* Host post-processing of one chunk, identical to the Python package: clip to [-1, 1], trim the pad
 * frames (the first one too unless keep_start), 5 ms fades. Writes at most n samples to out and returns
 * the length. out may equal wav. For KittenTTS only: Kokoro speaks into its padding, so play its bb_wav whole. */
BB_API int64_t bb_postprocess(const float* wav, int64_t n, const int32_t* durations, int n_tokens,
                              int keep_start, float* out);

/* Peak scratch memory of the last bb_synthesize, in bytes, the GPU's included (weights are not counted). */
BB_API size_t bb_peak_scratch_bytes(const bb_ctx* c);

/* A BB_PRECISION_* mode. Returns the one in effect, which depends on the hardware, or -1 for bad arguments. The
 * environment variables BB_PRECISION=fp16|fast and BB_ACCELERATOR=gpu choose for new contexts; the second makes
 * bb_ctx_new fail if there is no GPU to use, and bb_synthesize if the GPU fails later. */
BB_API int bb_ctx_set_precision(bb_ctx* c, int mode);
/* 1 if this CPU has fp16 arithmetic / int8 matrix multiply. */
BB_API int bb_fp16_supported(void);
BB_API int bb_i8mm_supported(void);

/* ---- randomness ---- */
/* Seed of the decoder's noise for the next bb_synthesize calls (default 0; each call advances it). */
BB_API void bb_set_seed(bb_ctx* c, uint64_t seed);

/* ---- voices ---- */
BB_API bb_voices* bb_voices_load(const char* ktv_path);
BB_API void bb_voices_free(bb_voices* v);
/* The first is the default. NULL if i is out of range. */
BB_API const char* bb_voices_name(const bb_voices* v, int i);
/* Copies the style row for a chunk of n_tokens tokens into out[256]. name can be a mix. Returns 0, or -1 if no such voice. */
BB_API int bb_voices_style(const bb_voices* v, const char* name, int n_tokens, float* out);

#ifdef __cplusplus
}
#endif
#endif /* BOKBOK_LOWLEVEL_H */
