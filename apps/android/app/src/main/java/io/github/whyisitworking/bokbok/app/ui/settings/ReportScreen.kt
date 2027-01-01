package io.github.whyisitworking.bokbok.app.ui.settings

import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.padding
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberCoroutineScope
import androidx.compose.runtime.saveable.rememberSaveable
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.res.stringResource
import androidx.compose.ui.semantics.LiveRegionMode
import androidx.compose.ui.semantics.liveRegion
import androidx.compose.ui.semantics.semantics
import io.github.whyisitworking.bokbok.app.R
import io.github.whyisitworking.bokbok.app.Report
import io.github.whyisitworking.bokbok.app.ReportKind
import io.github.whyisitworking.bokbok.app.ui.BokbokTheme
import io.github.whyisitworking.bokbok.app.ui.Space
import io.github.whyisitworking.bokbok.app.ui.parts.MainButton
import io.github.whyisitworking.bokbok.app.ui.parts.NoticeCard
import io.github.whyisitworking.bokbok.app.ui.parts.Screen
import io.github.whyisitworking.bokbok.app.ui.parts.SwitchRow
import io.github.whyisitworking.bokbok.app.ui.parts.Tabs
import io.github.whyisitworking.bokbok.app.ui.parts.TextArea
import io.github.whyisitworking.bokbok.app.ui.recent.FixedScreen
import io.github.whyisitworking.bokbok.app.ui.recent.LightAndDark
import kotlinx.coroutines.launch

private enum class Sending { NOT_YET, NOW, SENT, FAILED }

@Composable
fun ReportScreen(playedText: String?, onSend: suspend (Report) -> Boolean, onBack: () -> Unit) {
    var kind by rememberSaveable { mutableStateOf(ReportKind.WRONG_SOUND) }
    var words by rememberSaveable { mutableStateOf("") }
    var addText by rememberSaveable { mutableStateOf(false) }
    var sending by remember { mutableStateOf(Sending.NOT_YET) }
    val scope = rememberCoroutineScope()
    ReportPage(
        kind, words, addText, playedText != null, sending,
        onKind = { kind = it },
        onWords = { words = it },
        onAddText = { addText = it },
        onSend = {
            // A second tap can arrive before the button is drawn as off.
            if (sending != Sending.NOW) {
                sending = Sending.NOW
                val report = Report(kind, words, playedText.takeIf { addText })
                scope.launch { sending = if (onSend(report)) Sending.SENT else Sending.FAILED }
            }
        },
        onBack = onBack,
    )
}

@Composable
private fun ReportPage(
    kind: ReportKind,
    words: String,
    addText: Boolean,
    hasText: Boolean,
    sending: Sending,
    onKind: (ReportKind) -> Unit,
    onWords: (String) -> Unit,
    onAddText: (Boolean) -> Unit,
    onSend: () -> Unit,
    onBack: () -> Unit,
) {
    val title = stringResource(R.string.report)
    if (sending == Sending.SENT) {
        FixedScreen(title, onBack) {
            Column(
                Modifier.weight(1f).fillMaxWidth().padding(horizontal = Space.l),
                verticalArrangement = Arrangement.Center,
                horizontalAlignment = Alignment.Start,
            ) {
                Text(
                    stringResource(R.string.report_sent),
                    Modifier.semantics { liveRegion = LiveRegionMode.Polite },
                    style = MaterialTheme.typography.titleLarge,
                )
            }
        }
        return
    }
    Screen(
        title,
        onBack,
        bottom = {
            if (sending == Sending.FAILED) NoticeCard(stringResource(R.string.report_failed))
            MainButton(
                stringResource(R.string.send),
                onSend,
                R.drawable.ic_send,
                enabled = words.isNotBlank() && sending != Sending.NOW,
                modifier = Modifier.fillMaxWidth(),
            )
        },
        content = {
            Tabs(
                ReportKind.entries,
                kind,
                { tab ->
                    stringResource(
                        when (tab) {
                            ReportKind.WRONG_SOUND -> R.string.report_wrong
                            ReportKind.HARMFUL -> R.string.report_harmful
                            ReportKind.OTHER -> R.string.report_other
                        },
                    )
                },
                onKind,
            )
            TextArea(stringResource(R.string.what_happened), words, onWords)
            SwitchRow(
                stringResource(R.string.add_text),
                stringResource(R.string.add_text_line),
                addText && hasText,
                onAddText,
                enabled = hasText,
            )
        },
    )
}

@Composable
private fun ReportPreview(words: String, hasText: Boolean, sending: Sending) = BokbokTheme {
    ReportPage(ReportKind.WRONG_SOUND, words, false, hasText, sending, {}, {}, {}, {}, {})
}

@LightAndDark
@Composable
private fun EmptyReportPreview() = ReportPreview("", false, Sending.NOT_YET)

@LightAndDark
@Composable
private fun WrittenReportPreview() = ReportPreview("It says “lead” like the metal.", true, Sending.NOT_YET)

@LightAndDark
@Composable
private fun SendingReportPreview() = ReportPreview("It says “lead” like the metal.", true, Sending.NOW)

@LightAndDark
@Composable
private fun FailedReportPreview() = ReportPreview("It says “lead” like the metal.", true, Sending.FAILED)

@LightAndDark
@Composable
private fun SentReportPreview() = ReportPreview("", true, Sending.SENT)
