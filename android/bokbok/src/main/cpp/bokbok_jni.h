/* What the two native halves share. */
#pragma once
#include <jni.h>
#include <stdint.h>
#include "bokbok.h"

#define UNUSED __attribute__((unused))

/* A zero-terminated copy, or NULL with an exception pending. */
char *copy(JNIEnv *env, jbyteArray utf8);

/* Null for NULL, and with an exception pending. */
jbyteArray bytes(JNIEnv *env, const char *text);

/* Puts the samples into the first place of `piece`, and returns the status. */
jint give(JNIEnv *env, jobjectArray piece, int status, const float *samples, int64_t count);

/* The words cross as two arrays and not as objects, so that no number of them needs more than one local reference. */
jbyteArray texts_of(JNIEnv *env, const bb_word *words, int count);
jlongArray places_of(JNIEnv *env, const bb_word *words, int count);
