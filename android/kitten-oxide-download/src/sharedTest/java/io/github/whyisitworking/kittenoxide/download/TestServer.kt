package io.github.whyisitworking.kittenoxide.download

import java.io.IOException
import java.io.InputStream
import java.net.InetAddress
import java.net.ServerSocket
import java.net.Socket
import java.net.SocketTimeoutException
import java.util.concurrent.CopyOnWriteArrayList
import java.util.concurrent.atomic.AtomicInteger
import kotlin.concurrent.thread

/**
 * A small HTTP server on this machine, for one test. It closes the connection after every answer, without saying so
 * before. Not the `HttpServer` of the JDK, which Android does not have.
 */
internal class TestServer(@Volatile var answer: (Request) -> Response) : AutoCloseable {
    /** The names of the [headers] are in lower case. */
    class Request(val path: String, val headers: Map<String, String>) {
        val name = path.substringAfterLast('/')
        val range = headers["range"]

        /** Where the range begins. */
        val offset = range?.removePrefix("bytes=")?.removeSuffix("-")?.toInt()
    }

    /**
     * @property tellsLength Whether to say how long the body is.
     * @property dropsAfter Breaks the connection after so many bytes of the body.
     * @property holdsAfter Waits for [release] after so many bytes of the body.
     */
    data class Response(
        val status: Int = 200, val headers: Map<String, String> = emptyMap(), val body: ByteArray = ByteArray(0),
        val tellsLength: Boolean = true, val dropsAfter: Int? = null, val holdsAfter: Int? = null,
    ) {
        companion object {
            /** The file, or the part of it that was asked for. */
            fun file(data: ByteArray, request: Request): Response {
                val offset = request.offset ?: return Response(body = data)
                val range = "bytes $offset-${data.size - 1}/${data.size}"
                return Response(206, mapOf("Content-Range" to range), data.copyOfRange(offset, data.size))
            }
        }
    }

    private val listener = ServerSocket(0, 50, InetAddress.getByName("127.0.0.1"))
    private val connections = CopyOnWriteArrayList<Socket>()
    private val releases = AtomicInteger()
    private val holding = AtomicInteger()
    private val hangUps = AtomicInteger()

    val requests = CopyOnWriteArrayList<Request>()

    /** How many answers wait for [release]. */
    val held get() = holding.get()

    /** How many callers have closed the connection while their answer was held. */
    val hungUp get() = hangUps.get()

    val url = url("127.0.0.1")
    fun url(host: String) = "http://$host:${listener.localPort}/models/"

    init {
        thread(isDaemon = true, name = "TestServer") {
            while (true) {
                val connection = try { listener.accept() } catch (_: IOException) { break }
                connections += connection
                thread(isDaemon = true, name = "TestServer connection") {
                    try {
                        connection.use(::serve)
                    } catch (_: IOException) {
                        // The caller has gone.
                    }
                    connections -= connection
                }
            }
        }
    }

    /** Sends the rest of the answers that are held. */
    fun release() {
        releases.incrementAndGet()
    }

    override fun close() {
        listener.close()
        connections.forEach { it.close() }
    }

    private fun serve(connection: Socket) {
        val input = connection.getInputStream()
        val (_, path) = readLine(input).split(" ").also { if (it.size < 2) return }
        val headers = generateSequence { readLine(input).ifEmpty { null } }.associate {
            it.substringBefore(':').lowercase() to it.substringAfter(':').trim()
        }
        val request = Request(path, headers)
        requests += request
        val response = answer(request)

        val head = buildString {
            append("HTTP/1.1 ${response.status} Test\r\n")
            if (response.tellsLength) append("Content-Length: ${response.body.size}\r\n")
            response.headers.forEach { (name, value) -> append("$name: $value\r\n") }
            append("\r\n")
        }
        val length = response.dropsAfter ?: response.body.size
        val first = minOf(response.holdsAfter ?: length, length)
        val output = connection.getOutputStream()
        output.write(head.toByteArray())
        output.write(response.body, 0, first)
        if (response.holdsAfter != null && !hold(connection)) return
        output.write(response.body, first, length - first)
    }

    /** Returns whether the caller is still there. */
    private fun hold(connection: Socket): Boolean {
        val before = releases.get()
        connection.soTimeout = 5
        holding.incrementAndGet()
        try {
            while (releases.get() == before) {
                try {
                    if (connection.getInputStream().read() < 0) throw IOException("closed")
                } catch (_: SocketTimeoutException) {
                }
            }
            return true
        } catch (_: IOException) {
            hangUps.incrementAndGet()
            return false
        } finally {
            holding.decrementAndGet()
        }
    }

    private fun readLine(input: InputStream): String =
        generateSequence { input.read().takeIf { it >= 0 && it != '\n'.code }?.toChar() }
            .joinToString("").removeSuffix("\r")
}
