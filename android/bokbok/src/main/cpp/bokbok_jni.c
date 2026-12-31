/* The native half of Native.kt. Text crosses as UTF-8 bytes, because JNI's own string functions garble emoji. */
#include <jni.h>
#include <stdlib.h>
#include <string.h>
#include "bokbok_jni.h"

#define JNI(type, name) JNIEXPORT type JNICALL Java_io_github_whyisitworking_bokbok_Native_##name

/* The numbers that Kotlin repeats, because it cannot read bokbok.h: at the end of Engine.kt, and
 * BokbokTts.SAMPLE_RATE. If one of these fails, change it there and here. */
_Static_assert(BB_ERROR_FILE == 2, "Engine.kt has another ERROR_FILE");
_Static_assert(BB_ERROR_DAMAGED_FILE == 3, "Engine.kt has another ERROR_DAMAGED_FILE");
_Static_assert(BB_ERROR_RECORDING == 7, "Engine.kt has another ERROR_RECORDING");
_Static_assert(BB_ERROR_ACCELERATOR == 8, "Engine.kt has another ERROR_ACCELERATOR");
_Static_assert(BB_PRECISION_FP32 == 0, "Engine.kt has another number for Precision.EXACT");
_Static_assert(BB_PRECISION_FP16_VOCODER == 1, "Engine.kt has another number for Precision.HALF_PRECISION");
_Static_assert(BB_PRECISION_FAST == 2, "Engine.kt has another number for Precision.FAST");
_Static_assert(BB_ACCELERATOR_CPU == 0, "Engine.kt has another number for Accelerator.CPU");
_Static_assert(BB_ACCELERATOR_GPU == 1, "Engine.kt has another number for Accelerator.GPU");
_Static_assert(BB_SPEED_MIN == 0.7f && BB_SPEED_MAX == 4.0f, "Engine.kt has other SPEEDS");
_Static_assert(BB_SAMPLE_RATE == 24000, "BokbokTts.kt has another SAMPLE_RATE");

char *copy(JNIEnv *env, jbyteArray utf8) {
    jsize length = (*env)->GetArrayLength(env, utf8);
    char *text = calloc((size_t)length + 1, 1);
    if (text) {
        (*env)->GetByteArrayRegion(env, utf8, 0, length, (jbyte *)text);
    } else {
        jclass type = (*env)->FindClass(env, "java/lang/OutOfMemoryError");
        if (type) (*env)->ThrowNew(env, type, "text too long");
    }
    return text;
}

jbyteArray bytes(JNIEnv *env, const char *text) {
    if (!text) return NULL;
    jsize length = (jsize)strlen(text);
    jbyteArray utf8 = (*env)->NewByteArray(env, length);
    if (utf8) (*env)->SetByteArrayRegion(env, utf8, 0, length, (const jbyte *)text);
    return utf8;
}

JNI(jbyteArray, lastError)(JNIEnv *env, UNUSED jobject self) { return bytes(env, bb_last_error()); }

JNI(jint, lastErrorKind)(UNUSED JNIEnv *env, UNUSED jobject self) { return bb_last_error_kind(); }

JNI(jlong, open)(JNIEnv *env, UNUSED jobject self, jbyteArray model, jint threads) {
    char *path = copy(env, model);
    if (!path) return 0;
    bb_tts *tts = bb_tts_open(path, threads);
    free(path);
    return (jlong)tts;
}

JNI(void, free)(UNUSED JNIEnv *env, UNUSED jobject self, jlong tts) { bb_tts_free((bb_tts *)tts); }

JNI(jbyteArray, voiceName)(JNIEnv *env, UNUSED jobject self, jlong tts, jint i) {
    return bytes(env, bb_tts_voice_name((bb_tts *)tts, i));
}

JNI(jint, setPrecision)(UNUSED JNIEnv *env, UNUSED jobject self, jlong tts, jint mode) {
    return bb_tts_set_precision((bb_tts *)tts, mode);
}

JNI(jint, setAccelerator)(UNUSED JNIEnv *env, UNUSED jobject self, jlong tts, jint accelerator) {
    return bb_tts_set_accelerator((bb_tts *)tts, accelerator);
}

JNI(jint, setCpuFallback)(UNUSED JNIEnv *env, UNUSED jobject self, jlong tts, jboolean allowed) {
    return bb_tts_set_cpu_fallback((bb_tts *)tts, allowed);
}

JNI(jint, getAccelerator)(UNUSED JNIEnv *env, UNUSED jobject self, jlong tts) {
    return bb_tts_get_accelerator((bb_tts *)tts);
}

JNI(jint, start)(JNIEnv *env, UNUSED jobject self, jlong tts, jbyteArray utf8, jbyteArray voice, jfloat speed) {
    int result = -1;
    char *text = copy(env, utf8);
    char *name = text && voice ? copy(env, voice) : NULL;
    if (text && (name || !voice)) result = bb_tts_start((bb_tts *)tts, text, name, speed);
    free(name);
    free(text);
    return result;
}

jint give(JNIEnv *env, jobjectArray piece, int status, const float *samples, int64_t count) {
    if (status <= 0) return status;
    jfloatArray copied = (*env)->NewFloatArray(env, (jsize)count);
    if (!copied) return -1; /* with an exception pending */
    (*env)->SetFloatArrayRegion(env, copied, 0, (jsize)count, samples);
    (*env)->SetObjectArrayElement(env, piece, 0, copied);
    return status;
}

JNI(jint, next)(JNIEnv *env, UNUSED jobject self, jlong tts, jobjectArray piece) {
    const float *samples;
    int64_t count;
    int status = bb_tts_next((bb_tts *)tts, &samples, &count);
    return give(env, piece, status, samples, count);
}

jbyteArray texts_of(JNIEnv *env, const bb_word *words, int count) {
    size_t length = 0;
    for (int i = 0; i < count; i++) length += strlen(words[i].text) + 1;
    jbyteArray texts = (*env)->NewByteArray(env, (jsize)length);
    if (!texts) return NULL;
    jsize at = 0;
    for (int i = 0; i < count; i++) {
        jsize size = (jsize)strlen(words[i].text) + 1;
        (*env)->SetByteArrayRegion(env, texts, at, size, (const jbyte *)words[i].text);
        at += size;
    }
    return texts;
}

jlongArray places_of(JNIEnv *env, const bb_word *words, int count) {
    jlongArray places = (*env)->NewLongArray(env, 4 * count);
    if (!places) return NULL;
    for (int i = 0; i < count; i++) {
        const jlong place[] = {words[i].text_start, words[i].text_end, words[i].start, words[i].end};
        (*env)->SetLongArrayRegion(env, places, 4 * i, 4, place);
    }
    return places;
}

JNI(jbyteArray, wordTexts)(JNIEnv *env, UNUSED jobject self, jlong tts) {
    int count = 0;
    const bb_word *words = bb_tts_words((bb_tts *)tts, &count);
    return texts_of(env, words, count);
}

JNI(jlongArray, wordPlaces)(JNIEnv *env, UNUSED jobject self, jlong tts) {
    int count = 0;
    const bb_word *words = bb_tts_words((bb_tts *)tts, &count);
    return places_of(env, words, count);
}
