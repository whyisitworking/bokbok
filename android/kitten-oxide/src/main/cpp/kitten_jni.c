/* The native half of Native.kt. Text crosses as UTF-8 bytes, because JNI's own string functions garble emoji. */
#include <jni.h>
#include <stdlib.h>
#include <string.h>
#include "kitten_tts.h"

#define JNI(type, name) JNIEXPORT type JNICALL Java_io_github_whyisitworking_kittenoxide_Native_##name
#define UNUSED __attribute__((unused))

/* A zero-terminated copy, or NULL with an exception pending. */
static char *copy(JNIEnv *env, jbyteArray utf8) {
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

/* Null for NULL, and with an exception pending. */
static jbyteArray bytes(JNIEnv *env, const char *text) {
    if (!text) return NULL;
    jsize length = (jsize)strlen(text);
    jbyteArray utf8 = (*env)->NewByteArray(env, length);
    if (utf8) (*env)->SetByteArrayRegion(env, utf8, 0, length, (const jbyte *)text);
    return utf8;
}

JNI(jbyteArray, lastError)(JNIEnv *env, UNUSED jobject self) { return bytes(env, kt_last_error()); }

JNI(jint, lastErrorKind)(UNUSED JNIEnv *env, UNUSED jobject self) { return kt_last_error_kind(); }

JNI(jlong, open)(JNIEnv *env, UNUSED jobject self, jbyteArray model, jint threads) {
    char *path = copy(env, model);
    if (!path) return 0;
    kt_tts *tts = kt_tts_open(path, threads);
    free(path);
    return (jlong)tts;
}

JNI(void, free)(UNUSED JNIEnv *env, UNUSED jobject self, jlong tts) { kt_tts_free((kt_tts *)tts); }

JNI(jbyteArray, voiceName)(JNIEnv *env, UNUSED jobject self, jlong tts, jint i) {
    return bytes(env, kt_tts_voice_name((kt_tts *)tts, i));
}

JNI(jint, setPrecision)(UNUSED JNIEnv *env, UNUSED jobject self, jlong tts, jint mode) {
    return kt_tts_set_precision((kt_tts *)tts, mode);
}

JNI(jint, setAccelerator)(UNUSED JNIEnv *env, UNUSED jobject self, jlong tts, jint accelerator) {
    return kt_tts_set_accelerator((kt_tts *)tts, accelerator);
}

JNI(jint, getAccelerator)(UNUSED JNIEnv *env, UNUSED jobject self, jlong tts) {
    return kt_tts_get_accelerator((kt_tts *)tts);
}

JNI(jint, start)(JNIEnv *env, UNUSED jobject self, jlong tts, jbyteArray utf8, jbyteArray voice, jfloat speed) {
    int result = -1;
    char *text = copy(env, utf8);
    char *name = text && voice ? copy(env, voice) : NULL;
    if (text && (name || !voice)) result = kt_tts_start((kt_tts *)tts, text, name, speed);
    free(name);
    free(text);
    return result;
}

JNI(jfloatArray, next)(JNIEnv *env, UNUSED jobject self, jlong tts) {
    const float *samples;
    int64_t count;
    if (kt_tts_next((kt_tts *)tts, &samples, &count) <= 0) return NULL;
    jfloatArray piece = (*env)->NewFloatArray(env, (jsize)count);
    if (piece) (*env)->SetFloatArrayRegion(env, piece, 0, (jsize)count, samples);
    return piece;
}

/* The words cross as two arrays and not as objects, so that no number of them needs more than one local reference. */

JNI(jbyteArray, wordTexts)(JNIEnv *env, UNUSED jobject self, jlong tts) {
    int count = 0;
    const kt_word *words = kt_tts_words((kt_tts *)tts, &count);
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

JNI(jlongArray, wordPlaces)(JNIEnv *env, UNUSED jobject self, jlong tts) {
    int count = 0;
    const kt_word *words = kt_tts_words((kt_tts *)tts, &count);
    jlongArray places = (*env)->NewLongArray(env, 4 * count);
    if (!places) return NULL;
    for (int i = 0; i < count; i++) {
        const jlong place[] = {words[i].text_start, words[i].text_end, words[i].start, words[i].end};
        (*env)->SetLongArrayRegion(env, places, 4 * i, 4, place);
    }
    return places;
}
