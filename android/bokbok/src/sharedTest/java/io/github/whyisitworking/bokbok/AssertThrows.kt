package io.github.whyisitworking.bokbok

import org.junit.Assert.fail

/** Like the one of JUnit, for functions that suspend. The tests of both packages use it. */
internal suspend inline fun <reified E : Throwable> assertThrows(crossinline body: suspend () -> Unit): E {
    try {
        body()
    } catch (e: Throwable) {
        if (e is E) return e
        throw e
    }
    fail("${E::class.simpleName} expected")
    error("not reached")
}
