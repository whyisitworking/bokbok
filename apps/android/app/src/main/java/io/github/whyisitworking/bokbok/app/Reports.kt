package io.github.whyisitworking.bokbok.app

import java.io.IOException
import java.net.HttpURLConnection
import java.net.URL
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext

enum class ReportKind { WRONG_SOUND, HARMFUL, OTHER }

class Report(val kind: ReportKind, val words: String, val text: String?)

// A document of Google's Firestore. Its rules refuse anything longer. By hand: org.json is empty in JVM tests.
fun reportJson(report: Report, version: String): String = buildString {
    append("{\"fields\":{\"kind\":").appendValue(report.kind.name)
    append(",\"words\":").appendValue(report.words.take(5_000))
    append(",\"version\":").appendValue(version)
    if (report.text != null) append(",\"text\":").appendValue(report.text.take(20_000))
    append("}}")
}

private fun StringBuilder.appendValue(value: String): StringBuilder =
    append("{\"stringValue\":").appendQuoted(value).append('}')

private fun StringBuilder.appendQuoted(value: String): StringBuilder {
    append('"')
    for (c in value) {
        when {
            c == '"' || c == '\\' -> append('\\').append(c)
            c == '\n' -> append("\\n")
            c == '\r' -> append("\\r")
            c == '\t' -> append("\\t")
            c < ' ' -> append("\\u").append(c.code.toString(16).padStart(4, '0'))
            else -> append(c)
        }
    }
    return append('"')
}

/** False if it could not be sent. */
suspend fun sendReport(address: String, report: Report, version: String): Boolean = withContext(Dispatchers.IO) {
    if (address.isEmpty()) return@withContext false
    var connection: HttpURLConnection? = null
    try {
        val body = reportJson(report, version).encodeToByteArray()
        connection = URL(address).openConnection() as HttpURLConnection
        connection.requestMethod = "POST"
        connection.connectTimeout = 10_000
        connection.readTimeout = 10_000
        // A followed redirect loses the body and would still answer 200.
        connection.instanceFollowRedirects = false
        connection.setRequestProperty("Content-Type", "application/json")
        // Android's own value names the phone.
        connection.setRequestProperty("User-Agent", "Bokbok")
        connection.doOutput = true
        connection.setFixedLengthStreamingMode(body.size)
        connection.outputStream.use { it.write(body) }
        connection.responseCode in 200..299
    } catch (_: IOException) {
        false
    } finally {
        connection?.disconnect()
    }
}
