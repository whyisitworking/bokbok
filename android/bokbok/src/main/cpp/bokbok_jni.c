/* The native half of Native.kt. Text crosses as UTF-8 bytes, because JNI's own string functions garble emoji. */
#include <jni.h>
#include <stdlib.h>
#include <string.h>
#include "bokbok.h"

#define JNI(type, name) JNIEXPORT type JNICALL Java_io_github_whyisitworking_bokbok_Native_##name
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

/* The samples go into the first place of `piece`, so that the status can be returned. */
JNI(jint, next)(JNIEnv *env, UNUSED jobject self, jlong tts, jobjectArray piece) {
    const float *samples;
    int64_t count;
    int status = bb_tts_next((bb_tts *)tts, &samples, &count);
    if (status <= 0) return status;
    jfloatArray copied = (*env)->NewFloatArray(env, (jsize)count);
    if (!copied) return -1; /* with an exception pending */
    (*env)->SetFloatArrayRegion(env, copied, 0, (jsize)count, samples);
    (*env)->SetObjectArrayElement(env, piece, 0, copied);
    return status;
}

/* The words cross as two arrays and not as objects, so that no number of them needs more than one local reference. */

JNI(jbyteArray, wordTexts)(JNIEnv *env, UNUSED jobject self, jlong tts) {
    int count = 0;
    const bb_word *words = bb_tts_words((bb_tts *)tts, &count);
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
    const bb_word *words = bb_tts_words((bb_tts *)tts, &count);
    jlongArray places = (*env)->NewLongArray(env, 4 * count);
    if (!places) return NULL;
    for (int i = 0; i < count; i++) {
        const jlong place[] = {words[i].text_start, words[i].text_end, words[i].start, words[i].end};
        (*env)->SetLongArrayRegion(env, places, 4 * i, 4, place);
    }
    return places;
}
