package io.github.whyisitworking.bokbok.app.ui.page

import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.PaddingValues
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.heightIn
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.sizeIn
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.material3.Button
import androidx.compose.material3.ButtonDefaults
import androidx.compose.material3.Icon
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.alpha
import androidx.compose.ui.platform.LocalResources
import androidx.compose.ui.platform.LocalWindowInfo
import androidx.compose.ui.platform.testTag
import androidx.compose.ui.res.painterResource
import androidx.compose.ui.res.stringResource
import androidx.compose.ui.semantics.LiveRegionMode
import androidx.compose.ui.semantics.Role
import androidx.compose.ui.semantics.clearAndSetSemantics
import androidx.compose.ui.semantics.contentDescription
import androidx.compose.ui.semantics.liveRegion
import androidx.compose.ui.semantics.semantics
import androidx.compose.ui.semantics.stateDescription
import androidx.compose.ui.text.style.TextOverflow
import io.github.whyisitworking.bokbok.app.R
import io.github.whyisitworking.bokbok.app.page.PageState
import io.github.whyisitworking.bokbok.app.play.Cause
import io.github.whyisitworking.bokbok.app.play.Phase
import io.github.whyisitworking.bokbok.app.play.PlayerState
import io.github.whyisitworking.bokbok.app.play.Sleep
import io.github.whyisitworking.bokbok.app.ui.DIMMED
import io.github.whyisitworking.bokbok.app.ui.Size
import io.github.whyisitworking.bokbok.app.ui.Space
import io.github.whyisitworking.bokbok.app.ui.parts.IconAction
import io.github.whyisitworking.bokbok.app.ui.parts.PlaceBar
import io.github.whyisitworking.bokbok.app.ui.parts.RoundAction
import io.github.whyisitworking.bokbok.app.ui.parts.clock
import io.github.whyisitworking.bokbok.app.ui.parts.computing
import io.github.whyisitworking.bokbok.app.ui.parts.inWords
import io.github.whyisitworking.bokbok.app.ui.parts.shrunkToFit
import io.github.whyisitworking.bokbok.app.ui.parts.speedText
import kotlin.time.Duration.Companion.seconds

private const val JUMP_SECONDS = 10

/**
 * The bar with its times, the voice, and the buttons. Every control has one place in every state.
 * [onAsked] is told of each play and jump, so that the text follows the voice again.
 */
@Composable
internal fun PlayerBlock(
    page: PageState, player: PlayerState, sleep: Sleep, actions: PageActions, onPencil: () -> Unit, onAsked: () -> Unit,
) {
    val free = !player.isLocked
    val usable = free && page.text.isNotBlank()
    Column(
        Modifier.fillMaxWidth().padding(start = Space.l, end = Space.l, bottom = Space.xl),
        verticalArrangement = Arrangement.spacedBy(Space.s),
    ) {
        Column(Modifier.heightIn(min = Size.barBlock)) {
            PlaceBar(
                fraction = player.fraction,
                spoken = stringResource(R.string.place_spoken, clock(player.played), clock(player.total)),
                enabled = usable,
                onJump = { onAsked(); actions.jumpToFraction(it) },
                onStep = { onAsked(); actions.jumpBy(it * JUMP_SECONDS) },
                modifier = Modifier.testTag("bar"),
            )
            Times(page, player)
        }
        Row(
            Modifier.fillMaxWidth().heightIn(min = Size.target),
            horizontalArrangement = Arrangement.spacedBy(Space.s),
            verticalAlignment = Alignment.CenterVertically,
        ) {
            Box(Modifier.weight(1f)) { VoiceButton(page.voice.title, free, actions.voice) }
            if (page.item?.isBook == true) {
                SleepButton(sleep, usable, actions.sleep)
            } else if (!page.isEditing) {
                IconAction(R.drawable.ic_edit, stringResource(R.string.edit_text), onPencil, enabled = usable, atEnd = true)
            }
        }
        val narrow = LocalWindowInfo.current.containerDpSize.width < Size.narrow
        Row(
            Modifier.fillMaxWidth(),
            horizontalArrangement = Arrangement.spacedBy(if (narrow) Space.xs else Space.l),
            verticalAlignment = Alignment.CenterVertically,
        ) {
            Box(Modifier.weight(1f), contentAlignment = Alignment.CenterStart) {
                // A model without a speed speaks at 1.0, whatever was chosen for another one.
                val hasSpeed = page.voice.model.hasSpeed
                SpeedButton(if (hasSpeed) page.speed else 1f, usable && hasSpeed, actions.speed)
            }
            IconAction(
                R.drawable.ic_replay_10, stringResource(R.string.back_10), { onAsked(); actions.jumpBy(-JUMP_SECONDS) },
                enabled = usable, modifier = Modifier.testTag("back10"),
            )
            val running = player.phase.isRunning
            RoundAction(
                if (running) R.drawable.ic_pause else R.drawable.ic_play_arrow,
                stringResource(if (running) R.string.pause else R.string.play),
                // Pausing leaves the text where the person has scrolled to.
                { if (!running) onAsked(); actions.playOrPause() },
                enabled = usable, modifier = Modifier.testTag("play"),
            )
            IconAction(
                R.drawable.ic_forward_10, stringResource(R.string.forward_10), { onAsked(); actions.jumpBy(JUMP_SECONDS) },
                enabled = usable, modifier = Modifier.testTag("forward10"),
            )
            Box(Modifier.weight(1f), contentAlignment = Alignment.CenterEnd) {
                IconAction(
                    R.drawable.ic_download, stringResource(R.string.save_audio), actions.save,
                    enabled = usable, atEnd = true, modifier = Modifier.testTag("save"),
                )
            }
        }
    }
}

/** The time played and the total time, or one message in place of the first. */
@Composable
private fun Times(page: PageState, player: PlayerState) {
    val resources = LocalResources.current
    val cause = player.cause
    val madeIn = player.madeIn.takeIf { page.tellsSpeed }
    val message = when {
        player.phase == Phase.GETTING_READY -> stringResource(R.string.getting_ready)
        cause != null -> stringResource(cause.words)
        madeIn != null -> stringResource(R.string.made_in, inWords(resources, madeIn.speech), computing(madeIn.computing))
        else -> null
    }
    val toldSpeed = madeIn != null && player.phase != Phase.GETTING_READY && cause == null
    val style = MaterialTheme.typography.labelMedium
    val quiet = MaterialTheme.colorScheme.onSurfaceVariant
    Box(Modifier.fillMaxWidth()) {
        // All messages lie here unseen: if one needs two lines, the block is that high in every state.
        val unseen = Modifier.alpha(0f).clearAndSetSemantics {}
        Row(unseen) {
            Box(Modifier.weight(1f)) {
                Text(stringResource(R.string.getting_ready), style = style)
                Cause.entries.forEach { Text(stringResource(it.words), style = style) }
            }
            Text(clock(36_000.seconds), style = style)
        }
        Text(
            stringResource(R.string.made_in, inWords(resources, 59.seconds), computing(999.seconds)),
            unseen, style = style,
        )
        Row(Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.spacedBy(Space.s)) {
            Box(Modifier.weight(1f)) {
                // Always there, so that the screen reader says each new message. The running times are not said.
                Text(
                    message.orEmpty(),
                    Modifier.semantics { liveRegion = LiveRegionMode.Polite },
                    color = MaterialTheme.colorScheme.onSurface,
                    style = style,
                )
                if (message == null) Text(clock(player.played), color = quiet, style = style)
            }
            if (!toldSpeed) Text(clock(player.total), color = quiet, style = style)
        }
    }
}

private val Cause.words
    get() = when (this) {
        Cause.CALL -> R.string.paused_call
        Cause.OTHER_SOUND -> R.string.paused_other
        Cause.HEADPHONES -> R.string.paused_headphones
        Cause.FULL -> R.string.paused_full
        Cause.FAILED -> R.string.paused_failed
    }

/** Not SmallButton: it has an arrow, and its words are cut before they reach the right side. */
@Composable
private fun VoiceButton(title: String, enabled: Boolean, onClick: () -> Unit) {
    val name = stringResource(R.string.voice_button, title)
    Button(
        onClick = onClick,
        modifier = Modifier.testTag("voice").heightIn(min = Size.smallButton).semantics { contentDescription = name },
        enabled = enabled,
        shape = CircleShape,
        colors = ButtonDefaults.buttonColors(
            containerColor = MaterialTheme.colorScheme.surfaceContainer,
            contentColor = MaterialTheme.colorScheme.onSurface,
        ),
        contentPadding = PaddingValues(start = Space.l, top = Space.s, end = Space.m, bottom = Space.s),
    ) {
        Text(
            title,
            Modifier.weight(1f, fill = false).clearAndSetSemantics {},
            style = MaterialTheme.typography.labelLarge,
            maxLines = 1,
            overflow = TextOverflow.Ellipsis,
        )
        Icon(painterResource(R.drawable.ic_arrow_drop_down), null, Modifier.padding(start = Space.s).size(Size.smallIcon))
    }
}

@Composable
private fun SleepButton(sleep: Sleep, enabled: Boolean, onClick: () -> Unit) {
    val name = stringResource(R.string.sleep_timer)
    val left = when (sleep) {
        Sleep.Off -> null
        is Sleep.Minutes -> stringResource(R.string.sleep_left, sleep.left)
        Sleep.EndOfChapter -> stringResource(R.string.sleep_chapter_short)
    }
    if (left == null) {
        IconAction(R.drawable.ic_bedtime, name, onClick, enabled = enabled, atEnd = true)
        return
    }
    val spoken = if (sleep is Sleep.Minutes) stringResource(R.string.sleep_left_spoken, sleep.left) else name
    Row(
        Modifier
            .heightIn(min = Size.target)
            .alpha(if (enabled) 1f else DIMMED)
            .clickable(enabled = enabled, role = Role.Button, onClick = onClick)
            .semantics {
                contentDescription = spoken
                if (sleep == Sleep.EndOfChapter) stateDescription = left
            },
        horizontalArrangement = Arrangement.spacedBy(Space.s),
        verticalAlignment = Alignment.CenterVertically,
    ) {
        Icon(painterResource(R.drawable.ic_bedtime), null, Modifier.size(Size.icon))
        Text(left, Modifier.clearAndSetSemantics {}, style = MaterialTheme.typography.labelLarge)
    }
}

@Composable
private fun SpeedButton(speed: Float, enabled: Boolean, onClick: () -> Unit) {
    val value = stringResource(R.string.speed_value, speedText(speed))
    val name = stringResource(R.string.speed_button, value)
    Box(
        Modifier
            .testTag("speed")
            .sizeIn(minWidth = Size.target, minHeight = Size.target)
            .alpha(if (enabled) 1f else DIMMED)
            .clickable(enabled = enabled, role = Role.Button, onClick = onClick)
            .semantics { contentDescription = name },
        contentAlignment = Alignment.CenterStart,
    ) {
        val style = MaterialTheme.typography.titleMedium
        Text(
            value,
            Modifier.shrunkToFit().clearAndSetSemantics {},
            style = style,
            maxLines = 1,
            softWrap = false,
        )
    }
}
