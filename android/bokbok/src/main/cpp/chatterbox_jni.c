/* The native half of ChatterboxNative.kt. */
#include <stdlib.h>
#include "bokbok_chatterbox.h"
#include "bokbok_jni.h"

#define JNI(type, name) JNIEXPORT type JNICALL Java_io_github_whyisitworking_bokbok_ChatterboxNative_##name

/* The numbers that Kotlin repeats. If one of these fails, change it there and here. */
_Static_assert(BB_CHATTERBOX_FAST == 0, "ChatterboxNative.kt has another number for ChatterboxMethod.FAST");
_Static_assert(BB_CHATTERBOX_BALANCED == 1, "ChatterboxNative.kt has another number for ChatterboxMethod.BALANCED");
_Static_assert(BB_CHATTERBOX_ORIGINAL == 2, "ChatterboxNative.kt has another number for ChatterboxMethod.ORIGINAL");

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

JNI(jint, start)(JNIEnv *env, UNUSED jobject self, jlong tts, jbyteArray utf8, jbyteArray voice) {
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
