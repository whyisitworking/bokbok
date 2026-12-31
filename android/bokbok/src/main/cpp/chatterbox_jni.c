/* The native half of ChatterboxNative.kt. */
#include <stdlib.h>
#include "bokbok_chatterbox.h"
#include "bokbok_jni.h"

#define JNI(type, name) JNIEXPORT type JNICALL Java_io_github_whyisitworking_bokbok_ChatterboxNative_##name

/* The numbers that Kotlin repeats. If one of these fails, change it there and here. */
_Static_assert(BB_CHATTERBOX_FAST == 0, "ChatterboxNative.kt has another number for ChatterboxMethod.FAST");
_Static_assert(BB_CHATTERBOX_BALANCED == 1, "ChatterboxNative.kt has another number for ChatterboxMethod.BALANCED");
_Static_assert(BB_CHATTERBOX_ORIGINAL == 2, "ChatterboxNative.kt has another number for ChatterboxMethod.ORIGINAL");
_Static_assert(BB_CHATTERBOX_AUTO == 3, "ChatterboxNative.kt has another number for no ChatterboxMethod");

JNI(jboolean, isSupported)(UNUSED JNIEnv *env, UNUSED jobject self) { return bb_chatterbox_is_supported() == 1; }

JNI(jlong, open)(JNIEnv *env, UNUSED jobject self, jbyteArray model) {
    char *path = copy(env, model);
    if (!path) return 0;
    bb_chatterbox *tts = bb_chatterbox_open(path, 0);
    free(path);
    return (jlong)tts;
}

JNI(void, free)(UNUSED JNIEnv *env, UNUSED jobject self, jlong tts) { bb_chatterbox_free((bb_chatterbox *)tts); }

JNI(jbyteArray, voiceName)(JNIEnv *env, UNUSED jobject self, jlong tts, jint i) {
    return bytes(env, bb_chatterbox_voice_name((bb_chatterbox *)tts, i));
}

JNI(jint, setMethod)(UNUSED JNIEnv *env, UNUSED jobject self, jlong tts, jint method) {
    return bb_chatterbox_set_method((bb_chatterbox *)tts, method);
}

JNI(jint, setWatermark)(UNUSED JNIEnv *env, UNUSED jobject self, jlong tts, jboolean on) {
    return bb_chatterbox_set_watermark((bb_chatterbox *)tts, on);
}

JNI(jint, setCacheFolder)(JNIEnv *env, UNUSED jobject self, jlong tts, jbyteArray folder) {
    char *path = copy(env, folder);
    if (!path) return -1;
    int result = bb_chatterbox_set_cache_folder((bb_chatterbox *)tts, path);
    free(path);
    return result;
}

JNI(jint, setAccelerator)(UNUSED JNIEnv *env, UNUSED jobject self, jlong tts, jint accelerator) {
    return bb_chatterbox_set_accelerator((bb_chatterbox *)tts, accelerator);
}

JNI(jint, setCpuFallback)(UNUSED JNIEnv *env, UNUSED jobject self, jlong tts, jboolean allowed) {
    return bb_chatterbox_set_cpu_fallback((bb_chatterbox *)tts, allowed);
}

JNI(jint, getAccelerator)(UNUSED JNIEnv *env, UNUSED jobject self, jlong tts) {
    return bb_chatterbox_get_accelerator((bb_chatterbox *)tts);
}

JNI(jbyteArray, acceleratorProblem)(JNIEnv *env, UNUSED jobject self, jlong tts) {
    return bytes(env, bb_chatterbox_accelerator_problem((bb_chatterbox *)tts));
}

JNI(jint, prepareDefaultVoice)(UNUSED JNIEnv *env, UNUSED jobject self, jlong tts) {
    return bb_chatterbox_prepare((bb_chatterbox *)tts, NULL);
}

JNI(jint, addVoice)(JNIEnv *env, UNUSED jobject self, jlong tts, jbyteArray file) {
    char *path = copy(env, file);
    if (!path) return -1;
    int result = bb_chatterbox_add_voice((bb_chatterbox *)tts, path);
    free(path);
    return result;
}

JNI(jint, removeVoice)(JNIEnv *env, UNUSED jobject self, jlong tts, jbyteArray voice) {
    char *name = copy(env, voice);
    if (!name) return -1;
    int result = bb_chatterbox_remove_voice((bb_chatterbox *)tts, name);
    free(name);
    return result;
}

JNI(jint, start)(JNIEnv *env, UNUSED jobject self, jlong tts, jbyteArray utf8, jbyteArray voice, jfloat temperature,
                 jfloat top_p, jint top_k, jfloat repetition_penalty, jlong seed) {
    const bb_chatterbox_sampling sampling = {temperature, top_p, top_k, repetition_penalty};
    if (bb_chatterbox_set_sampling((bb_chatterbox *)tts, &sampling) < 0) return -1;
    if (bb_chatterbox_set_seed((bb_chatterbox *)tts, (uint64_t)seed) < 0) return -1;
    int result = -1;
    char *text = copy(env, utf8);
    char *name = text && voice ? copy(env, voice) : NULL;
    if (text && (name || !voice)) result = bb_chatterbox_start((bb_chatterbox *)tts, text, name);
    free(name);
    free(text);
    return result;
}

JNI(jint, next)(JNIEnv *env, UNUSED jobject self, jlong tts, jobjectArray piece) {
    const float *samples;
    int64_t count;
    int status = bb_chatterbox_next((bb_chatterbox *)tts, &samples, &count);
    return give(env, piece, status, samples, count);
}

JNI(jbyteArray, wordTexts)(JNIEnv *env, UNUSED jobject self, jlong tts) {
    int count = 0;
    const bb_word *words = bb_chatterbox_words((bb_chatterbox *)tts, &count);
    return texts_of(env, words, count);
}

JNI(jlongArray, wordPlaces)(JNIEnv *env, UNUSED jobject self, jlong tts) {
    int count = 0;
    const bb_word *words = bb_chatterbox_words((bb_chatterbox *)tts, &count);
    return places_of(env, words, count);
}

JNI(jint, makeVoice)(JNIEnv *env, UNUSED jobject self, jbyteArray weights, jfloatArray samples, jint sample_rate,
                     jbyteArray voice, jbyteArray file) {
    int result = -1;
    char *model = copy(env, weights);
    char *name = model ? copy(env, voice) : NULL;
    char *path = name ? copy(env, file) : NULL;
    /* Not GetPrimitiveArrayCritical, which would hold up the garbage collector for as long as this takes. */
    jfloat *recording = path ? (*env)->GetFloatArrayElements(env, samples, NULL) : NULL;
    if (recording) {
        jsize count = (*env)->GetArrayLength(env, samples);
        result = bb_chatterbox_make_voice(model, recording, count, sample_rate, name, path, 0);
        (*env)->ReleaseFloatArrayElements(env, samples, recording, JNI_ABORT); /* nothing has changed in it */
    }
    free(path);
    free(name);
    free(model);
    return result;
}
