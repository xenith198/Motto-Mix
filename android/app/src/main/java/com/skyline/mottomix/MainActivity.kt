package com.skyline.mottomix

import android.os.Bundle
import android.os.SystemClock
import androidx.activity.ComponentActivity
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.compose.setContent
import androidx.activity.result.contract.ActivityResultContracts
import androidx.activity.viewModels
import androidx.compose.foundation.*
import androidx.compose.foundation.layout.*
import androidx.compose.runtime.*
import androidx.compose.runtime.saveable.rememberSaveable
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.graphics.asImageBitmap
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.drawscope.Stroke
import androidx.compose.ui.layout.ContentScale
import androidx.compose.ui.semantics.Role
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import androidx.compose.ui.platform.LocalView
import androidx.compose.ui.res.stringResource
import kotlinx.coroutines.delay
import ui.feice.mochi.basic.*
import ui.feice.mochi.effect.overscroll.ProvideMochiOverscroll
import ui.feice.mochi.icons.MochiLucideIcon
import ui.feice.mochi.icons.MochiIconStyle
import ui.feice.mochi.navigation.MochiLargeTitleScaffold
import ui.feice.mochi.navigation.MochiNavHost
import ui.feice.mochi.navigation.rememberMochiNavigator
import ui.feice.mochi.theme.*
import ui.feice.mochi.utils.mochiEnableEdgeToEdge

class MainActivity : ComponentActivity() {
    private val studio by viewModels<Studio>()
    override fun onStart() {
        super.onStart()
        studio.visibility(true)
    }
    override fun onStop() {
        studio.visibility(false)
        super.onStop()
    }
    override fun onCreate(savedInstanceState: Bundle?) {
        mochiEnableEdgeToEdge()
        super.onCreate(savedInstanceState)
        setContent {
            val colors = remember { ThemeController(ColorSchemeMode.MonetSystem) }
            MochiTheme(controller = colors) {
                ProvideMochiOverscroll {
                    val nav = rememberMochiNavigator("mix")
                    MochiNavHost(nav, Modifier.fillMaxSize()) { StudioScreen(studio) }
                }
            }
        }
    }
}

@Composable
private fun StudioScreen(studio: Studio) {
    var slot by rememberSaveable { mutableIntStateOf(0) }
    val picker = rememberLauncherForActivityResult(ActivityResultContracts.OpenDocument()) {
        if (it != null) studio.pick(slot, it)
    }
    val modelPicker = rememberLauncherForActivityResult(ActivityResultContracts.OpenDocument()) {
        if (it != null) studio.importBreeze(it)
    }
    val view = LocalView.current
    DisposableEffect(studio.busy, studio.playing) {
        view.keepScreenOn = studio.busy || studio.playing
        onDispose { view.keepScreenOn = false }
    }
    val colors = MochiTheme.colorScheme
    val type = MochiTheme.textStyles
    val ready = studio.tracks.all { it != null }
    val activeCover by remember(studio) {
        derivedStateOf {
            val handoff = studio.result?.info?.getLong("handoffFrame")
            when {
                studio.duration == 0L -> -1
                !studio.missed && handoff != null && studio.position >= handoff -> 1
                else -> 0
            }
        }
    }
    MochiLargeTitleScaffold(
        title = stringResource(R.string.app_name),
        actions = {
            MochiBarIconButton(onClick = studio::swap, enabled = !studio.busy && studio.tracks.any { it != null }) {
                MochiLucideIcon("arrow-left-right", contentDescription = "交换歌曲顺序")
            }
        },
    ) {
        Column(Modifier.align(Alignment.CenterHorizontally).widthIn(max = 540.dp)
            .fillMaxWidth().padding(horizontal = 16.dp, vertical = 20.dp),
            horizontalAlignment = Alignment.CenterHorizontally) {
            Row(horizontalArrangement = Arrangement.spacedBy(14.dp)) {
                studio.tracks.forEachIndexed { index, song ->
                    Cover(Modifier.weight(1f), index, song, !studio.busy, index == activeCover) {
                        slot = index
                        picker.launch(arrayOf("audio/*"))
                    }
                }
            }
            Spacer(Modifier.height(24.dp))
            if (studio.duration > 0L) {
                Transport(studio)
            } else if (!studio.busy) {
                MochiButton(onClick = studio::generate, enabled = ready) { Text("播放并分析") }
                Spacer(Modifier.height(12.dp))
                Text(if (ready) "在前曲后半段和后曲前半段寻找切入点" else "请选择两首至少 45 秒的立体声歌曲",
                    color = colors.onSurfaceVariant, style = type.bodyMedium)
            }
            if (studio.busy) Progress(studio)
            if (studio.message.isNotEmpty()) {
                Spacer(Modifier.height(20.dp))
                Text(studio.message, color = if (studio.saved) colors.primary else colors.error, style = type.bodyMedium)
            }
            Spacer(Modifier.height(28.dp))
            Row(Modifier.fillMaxWidth(), verticalAlignment = Alignment.CenterVertically) {
                Column(Modifier.weight(1f)) {
                    Text("Breeze 人声分离", style = type.titleMedium)
                    val hint = when {
                        studio.breeze -> "分块处理，准备时间较长"
                        studio.hasBreeze -> "当前使用立体声 DSP"
                        else -> "首次开启时，请选择已获授权的 mss-model.onnx"
                    }
                    Text(hint, color = colors.onSurfaceVariant, style = type.bodyMedium)
                }
                MochiSwitch(checked = studio.breeze, onCheckedChange = { enabled ->
                    if (enabled && !studio.hasBreeze) modelPicker.launch(arrayOf("*/*"))
                    else studio.setMode(enabled)
                }, enabled = !studio.busy && !studio.playing)
            }
        }
    }
}

@Composable
private fun Cover(
    modifier: Modifier, index: Int, song: Track?, enabled: Boolean, active: Boolean, choose: () -> Unit
) {
    val colors = MochiTheme.colorScheme
    val type = MochiTheme.textStyles
    val first = index == 0
    val base = if (first) colors.primaryContainer else colors.tertiaryContainer
    val ink = if (first) colors.onPrimaryContainer else colors.onTertiaryContainer
    val role = if (first) "前曲" else "后曲"
    Column(modifier.clickable(enabled = enabled, role = Role.Button, onClickLabel = "选择$role", onClick = choose)) {
        val shape = MochiTheme.shapes.largeIncreased
        val outline = if (active) Modifier.border(2.dp, colors.primary, shape) else Modifier
        Box(Modifier.fillMaxWidth().aspectRatio(1f).then(outline).clip(shape).background(base),
            contentAlignment = Alignment.Center) {
            if (song?.art != null) {
                Image(song.art.asImageBitmap(), "${song.title} 的专辑封面", Modifier.fillMaxSize(),
                    contentScale = ContentScale.Crop)
            } else {
                Canvas(Modifier.fillMaxSize()) {
                    val r = size.width
                    val c = Offset(r * (if (first) .32f else .68f), r * .72f)
                    drawCircle(ink.copy(alpha = .08f), .61f * r, c)
                    repeat(19) { k ->
                        drawCircle(ink.copy(alpha = .15f), r * (.19f + k * .021f), c, style = Stroke(r * .004f))
                    }
                    drawCircle(ink, r * .165f, c)
                    drawCircle(base, r * .027f, c)
                }
                MochiLucideIcon(if (song == null) "plus" else "music",
                    modifier = Modifier.align(if (first) Alignment.TopEnd else Alignment.TopStart).padding(16.dp),
                    size = 28.dp, tint = ink)
            }
        }
        Spacer(Modifier.height(14.dp))
        Text(if (active) "$role  当前曲目" else role, style = type.labelMedium, color = colors.primary)
        Spacer(Modifier.height(4.dp))
        Text(song?.title ?: "选择歌曲", style = type.titleMedium, maxLines = 1, overflow = TextOverflow.Ellipsis)
        Text(song?.artist ?: if (song != null) "本地音频" else if (first) "先播放" else "接下来播放",
            color = colors.onSurfaceVariant, style = type.bodyMedium, maxLines = 1, overflow = TextOverflow.Ellipsis)
    }
}

@Composable
private fun Progress(studio: Studio) {
    val start = studio.started
    var elapsed by remember(start) { mutableLongStateOf(0L) }
    LaunchedEffect(start) {
        while (start > 0L) { elapsed = SystemClock.elapsedRealtime() - start; delay(150) }
    }
    Text(studio.stage, style = MochiTheme.textStyles.titleMedium)
    if (start > 0) {
        Spacer(Modifier.height(8.dp))
        Text("%.1f 秒".format(elapsed / 1000.0), style = MochiTheme.textStyles.bodyLarge)
        MochiButton(onClick = studio::cancel, style = MochiButtonStyle.Text) { Text("取消分析和播放") }
    }
}

private fun clock(frame: Long): String {
    val seconds = frame.coerceAtLeast(0) / RATE
    return "%d:%02d".format(seconds / 60, seconds % 60)
}

@Composable
private fun Transport(studio: Studio) {
    val colors = MochiTheme.colorScheme
    val styles = MochiTheme.textStyles
    val clip = studio.result
    val route = remember(clip) { clip?.let { Route.from(it.info) } }
    val cue = studio.cue
    val total = studio.duration.coerceAtLeast(1L)
    var drag by remember { mutableStateOf<Float?>(null) }
    val fraction = drag ?: (studio.position.toFloat() / total).coerceIn(0f, 1f)
    val now = (fraction * total).toLong()
    val label = when {
        studio.missed -> "已过切入点，可跳回试听"
        route != null && now >= route.handoff -> studio.tracks[1]?.title.orEmpty()
        route != null && now >= cue -> "正在转场"
        else -> studio.tracks[0]?.title.orEmpty()
    }
    Text(label, style = styles.titleMedium, maxLines = 1, overflow = TextOverflow.Ellipsis)
    Spacer(Modifier.height(8.dp))
    Box(Modifier.fillMaxWidth(), contentAlignment = Alignment.Center) {
        MochiSlider(value = fraction, onValueChange = { drag = it },
            onValueChangeFinished = {
                drag?.let { studio.seek((it * total).toLong()) }
                drag = null
            })
        if (cue >= 0) Canvas(Modifier.matchParentSize()) {
            val pad = 12.dp.toPx()
            fun x(frame: Long) = pad + (size.width - pad * 2) * frame.toFloat() / total
            val y = 3.dp.toPx()
            if (route != null) {
                drawLine(colors.primary.copy(alpha = .5f), Offset(x(cue), y),
                    Offset(x(route.handoff), y), 3.dp.toPx())
                drawCircle(colors.tertiary, 3.dp.toPx(), Offset(x(route.handoff), y))
            }
            drawCircle(colors.primary, 4.dp.toPx(), Offset(x(cue), y))
        }
    }
    Row(Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.SpaceBetween) {
        Text(clock(now), color = colors.onSurfaceVariant, style = styles.labelMedium)
        if (cue >= 0) Text("切入 " + clock(cue), color = colors.primary, style = styles.labelMedium)
        Text(clock(total), color = colors.onSurfaceVariant, style = styles.labelMedium)
    }
    Spacer(Modifier.height(12.dp))
    Row(verticalAlignment = Alignment.CenterVertically, horizontalArrangement = Arrangement.spacedBy(24.dp)) {
        MochiIconButton(onClick = { studio.seek(0) }) {
            MochiLucideIcon("rotate-ccw", contentDescription = "回到前曲开头")
        }
        MochiHeroIconButton(onClick = studio::toggle) {
            MochiLucideIcon(if (studio.playing) "pause" else "play", size = 28.dp,
                style = MochiIconStyle.Filled, contentDescription = if (studio.playing) "暂停" else "播放")
        }
        MochiIconButton(onClick = studio::save, enabled = !studio.busy && !studio.saved && clip != null) {
            MochiLucideIcon(if (studio.saved) "check" else "download", contentDescription = "仅保存转场片段")
        }
    }
    Spacer(Modifier.height(18.dp))
    if (clip == null || route == null) return
    MochiButton(onClick = studio::jump) { Text("跳至切入点  " + clock(cue)) }
    Spacer(Modifier.height(14.dp))
    val data = clip.info
    val mode = when (data.getString("mode")) {
        "vocal_sweep" -> "人声扫频"
        "sweep" -> "动态扫频"
        "vocal" -> "人声保护"
        "outro_bridge" -> "尾奏过渡"
        else -> "分频混音"
    }
    Text("%.1f → %.1f BPM    %d 拍".format(data.getDouble("bpmA"), data.getDouble("bpmB"), data.getInt("beats")),
        style = styles.titleMedium)
    Text("%s    %s 接管    耗时 %.1f 秒".format(mode, clock(route.handoff), clip.elapsed / 1000.0),
        color = colors.onSurfaceVariant, style = styles.bodyMedium)
}
