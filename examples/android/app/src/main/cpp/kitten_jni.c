/* The native half of KittenTts.kt. Text crosses as UTF-8 bytes, because JNI's own string functions garble emoji. */
#include <jni.h>
#include <stdlib.h>
#include <string.h>
#include "kitten_tts.h"

#define JNI(type, name) JNIEXPORT type JNICALL Java_com_example_kittendemo_Native_##name
#define UNUSED __attribute__((unused))

/* Messages go through JNI's string functions, so the voice names given to the library should not contain emoji. */
static void throw_last_error(JNIEnv *env) {
    jclass type = (*env)->FindClass(env, "java/lang/IllegalStateException");
    if (type) (*env)->ThrowNew(env, type, kt_last_error());
}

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

JNI(jlong, open)(JNIEnv *env, UNUSED jobject self, jbyteArray model, jint threads) {
    char *path = copy(env, model);
    if (!path) return 0;
    kt_tts *tts = kt_tts_open(path, threads);
    free(path);
    if (!tts) throw_last_error(env);
    return (jlong)tts;
}

JNI(void, close)(UNUSED JNIEnv *env, UNUSED jobject self, jlong tts) { kt_tts_free((kt_tts *)tts); }

JNI(jobjectArray, voices)(JNIEnv *env, UNUSED jobject self, jlong tts) {
    int count = kt_tts_voice_count((kt_tts *)tts);
    jclass string = (*env)->FindClass(env, "java/lang/String");
    if (!string) return NULL;
    jobjectArray names = (*env)->NewObjectArray(env, count, string, NULL);
    for (int i = 0; names && i < count; i++) {
        jstring name = (*env)->NewStringUTF(env, kt_tts_voice_name((kt_tts *)tts, i));
        if (!name) return NULL;
        (*env)->SetObjectArrayElement(env, names, i, name);
        (*env)->DeleteLocalRef(env, name);
    }
    return names;
}

JNI(void, setFast)(JNIEnv *env, UNUSED jobject self, jlong tts, jboolean fast) {
    if (kt_tts_set_precision((kt_tts *)tts, fast ? KT_PRECISION_FAST : KT_PRECISION_FP32) < 0) throw_last_error(env);
}

/* Returns null, or why the GPU cannot be used. */
JNI(jstring, setGpu)(JNIEnv *env, UNUSED jobject self, jlong tts, jboolean gpu) {
    int wanted = gpu ? KT_ACCELERATOR_GPU : KT_ACCELERATOR_CPU;
    int in_use = kt_tts_set_accelerator((kt_tts *)tts, wanted);
    if (in_use < 0) throw_last_error(env);
    return in_use < 0 || in_use == wanted ? NULL : (*env)->NewStringUTF(env, kt_last_error());
}

JNI(jboolean, usesGpu)(UNUSED JNIEnv *env, UNUSED jobject self, jlong tts) {
    return kt_tts_get_accelerator((kt_tts *)tts) == KT_ACCELERATOR_GPU;
}

JNI(void, start)(JNIEnv *env, UNUSED jobject self, jlong tts, jbyteArray utf8, jbyteArray voice, jfloat speed) {
    char *text = copy(env, utf8);
    char *name = text ? copy(env, voice) : NULL;
    if (name && kt_tts_start((kt_tts *)tts, text, name, speed) < 0) throw_last_error(env);
    free(name);
    free(text);
}

/* The next piece, or null at the end. */
JNI(jfloatArray, next)(JNIEnv *env, UNUSED jobject self, jlong tts) {
    const float *samples;
    int64_t count;
    int result = kt_tts_next((kt_tts *)tts, &samples, &count);
    if (result < 0) throw_last_error(env);
    if (result <= 0) return NULL;
    jfloatArray piece = (*env)->NewFloatArray(env, (jsize)count);
    if (piece) (*env)->SetFloatArrayRegion(env, piece, 0, (jsize)count, samples);
    return piece;
}

JNI(jobjectArray, wordTexts)(JNIEnv *env, UNUSED jobject self, jlong tts) {
    int count = 0;
    const kt_word *words = kt_tts_words((kt_tts *)tts, &count);
    jclass bytes = (*env)->FindClass(env, "[B");
    if (!bytes) return NULL;
    jobjectArray texts = (*env)->NewObjectArray(env, count, bytes, NULL);
    for (int i = 0; texts && i < count; i++) {
        jsize length = (jsize)strlen(words[i].text);
        jbyteArray text = (*env)->NewByteArray(env, length);
        if (!text) return NULL;
        (*env)->SetByteArrayRegion(env, text, 0, length, (const jbyte *)words[i].text);
        (*env)->SetObjectArrayElement(env, texts, i, text);
        (*env)->DeleteLocalRef(env, text);
    }
    return texts;
}

JNI(jlongArray, wordNumbers)(JNIEnv *env, UNUSED jobject self, jlong tts) {
    int count = 0;
    const kt_word *words = kt_tts_words((kt_tts *)tts, &count);
    jlongArray numbers = (*env)->NewLongArray(env, 4 * count);
    for (int i = 0; numbers && i < count; i++) {
        jlong word[4] = {words[i].text_start, words[i].text_end, words[i].start, words[i].end};
        (*env)->SetLongArrayRegion(env, numbers, 4 * i, 4, word);
    }
    return numbers;
}
