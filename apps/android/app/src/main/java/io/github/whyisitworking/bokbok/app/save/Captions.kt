package io.github.whyisitworking.bokbok.app.save

import io.github.whyisitworking.bokbok.app.play.MadeSound
import io.github.whyisitworking.bokbok.app.voice.SAMPLE_RATE
import java.util.Locale
import kotlin.math.abs

private const val LINE = 42

private class Shown(val source: IntRange, val text: String, val start: Long, val end: Long, val lastOfSentence: Boolean)

/** An SRT file for the whole text, or an empty string if nothing is spoken. */
fun captions(text: String, sound: MadeSound): String {
    val groups = group(words(text, sound))
    return groups.mapIndexed { i, group ->
        val start = group.first().start
        val next = groups.getOrNull(i + 1)?.first()?.start ?: Long.MAX_VALUE
        val end = maxOf(group.last().end, minOf(start + SAMPLE_RATE, next))
        "${i + 1}\n${time(start)} --> ${time(end)}\n${lines(group.map { it.text })}\n"
    }.joinToString("\n")
}

/** All words, with their times in the whole file. */
private fun words(text: String, sound: MadeSound): List<Shown> {
    val all = mutableListOf<Shown>()
    var before = 0L
    for (sentence in 0 until sound.sentences) {
        val words = sound.words(sentence)
        words.forEachIndexed { i, word ->
            val last = all.lastOrNull()
            // Words with nothing between them in the text are written as one, so no space is put into them.
            val joined = last != null && word.source.first <= last.source.last + 1 &&
                (word.source == last.source || maxOf(last.source.last, word.source.last) - last.source.first < LINE)
            val source = if (joined) last.source.first..maxOf(last.source.last, word.source.last) else word.source
            val shown = Shown(
                source, cut(text.substring(source).trim()),
                if (joined) last.start else before + word.start, before + word.end, i == words.lastIndex,
            )
            if (joined) all[all.lastIndex] = shown else all += shown
        }
        before += sound.size(sentence)
    }
    return all
}

private fun cut(word: String) =
    if (word.length <= LINE) word else word.substring(0, if (word[LINE - 1].isHighSurrogate()) LINE - 1 else LINE)

/** The words of one caption after another. */
private fun group(words: List<Shown>): List<List<Shown>> {
    val groups = mutableListOf<List<Shown>>()
    var from = 0
    while (from < words.size) {
        var to = from + 1
        while (to < words.size && !endsSentence(words[to - 1]) && fits(words.subList(from, to + 1).map { it.text })) to++
        if (to < words.size && !endsSentence(words[to - 1])) {
            // Rather break after a comma, if that leaves enough to read.
            val comma = (to downTo from + 1).firstOrNull { words[it - 1].text.last() in ",;:" }
            if (comma != null && words.subList(from, comma).joinToString(" ") { it.text }.length >= LINE / 2) to = comma
        }
        groups += words.subList(from, to).toList()
        from = to
    }
    return groups
}

private fun endsSentence(word: Shown) =
    word.lastOfSentence && word.text.trimEnd { it in "\"'”’»)]}" }.lastOrNull()?.let { it in ".!?…" } == true

private fun fits(words: List<String>) = lines(words).split("\n").all { it.length <= LINE }

/** One line, or two whose lengths differ as little as possible. */
private fun lines(words: List<String>): String {
    val whole = words.joinToString(" ")
    if (whole.length <= LINE) return whole
    return (1 until words.size)
        .map { words.subList(0, it).joinToString(" ") to words.subList(it, words.size).joinToString(" ") }
        .filter { it.first.length <= LINE && it.second.length <= LINE }
        .minByOrNull { abs(it.first.length - it.second.length) }
        ?.let { "${it.first}\n${it.second}" } ?: whole
}

private fun time(samples: Long): String {
    val ms = samples * 1000 / SAMPLE_RATE
    return String.format(Locale.ROOT, "%02d:%02d:%02d,%03d", ms / 3_600_000, ms / 60_000 % 60, ms / 1000 % 60, ms % 1000)
}
