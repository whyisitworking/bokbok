package io.github.whyisitworking.bokbok.download

import io.github.whyisitworking.bokbok.BokbokException
import java.net.HttpURLConnection
import java.net.URL
import kotlin.time.Duration

/** The request for a file, from the byte [offset] on. Sends nothing yet. */
internal fun prepareConnection(file: ModelFile, source: String, offset: Long, timeout: Duration): HttpURLConnection {
    val connection = URL("${source.trimEnd('/')}/${file.name}").openConnection() as HttpURLConnection
    connection.connectTimeout = timeout.inWholeMilliseconds.toInt()
    connection.readTimeout = timeout.inWholeMilliseconds.toInt()
    connection.useCaches = false
    // Sizes and ranges are those of the plain file. Android would ask for gzip.
    connection.setRequestProperty("Accept-Encoding", "identity")
    // The system would keep the connection for a while. After a change of the network it may be dead.
    connection.setRequestProperty("Connection", "close")
    if (offset > 0) connection.setRequestProperty("Range", "bytes=$offset-")
    return connection
}

/**
 * Checks all that can be checked before there is a file. Returns where the answer begins, or null if the server has
 * nothing after [offset].
 */
internal fun checkAnswer(connection: HttpURLConnection, file: ModelFile, offset: Long): Long? {
    val status = connection.responseCode
    val start = when {
        status == 200 -> 0
        status == 206 && offset > 0 -> offset
        status == 416 && offset > 0 -> return null
        else -> throw BokbokException.Download("The server answered with status $status for ${file.name}.")
    }
    val range = connection.getHeaderField("Content-Range")
    if (status == 206 && range?.startsWith("bytes $offset-") != true) {
        throw BokbokException.Download("The server sent the wrong part of ${file.name}: $range.")
    }
    if (connection.contentType?.startsWith("text/html", ignoreCase = true) == true) {
        throw BokbokException.Download(
            "The server sent a web page instead of ${file.name}. Perhaps the network asks for a login.")
    }
    val length = connection.contentLengthLong
    if (length >= 0 && length != file.size - start) throw wrongLength(file)
    return start
}

internal fun wrongLength(file: ModelFile) =
    BokbokException.Download("The server sent something else than ${file.name}: its length differs.")
