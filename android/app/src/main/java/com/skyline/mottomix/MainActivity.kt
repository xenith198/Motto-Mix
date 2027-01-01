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
import androidx.compose.ui.layout.ContentScale
import androidx.compose.ui.semantics.Role
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import androidx.compose.ui.platform.LocalView
import androidx.compose.ui.res.stringResource
import kotlinx.collections.immutable.persistentListOf
import kotlinx.coroutines.delay
import ui.feice.mochi.basic.*
import ui.feice.mochi.effect.overscroll.ProvideMochiOverscroll
import ui.feice.mochi.icons.MochiLucideIcon
import ui.feice.mochi.icons.MochiIconStyle
import ui.feice.mochi.effect.glow.mochiPressIndication
import ui.feice.mochi.ios.Ios
import ui.feice.mochi.list.MochiListRow
import ui.feice.mochi.list.MochiListSection
import ui.feice.mochi.navigation.MochiLargeTitleScaffold
import ui.feice.mochi.navigation.MochiNavHost
import ui.feice.mochi.navigation.rememberMochiNavigator
import ui.feice.mochi.theme.*
import ui.feice.mochi.utils.mochiEnableEdgeToEdge

class MainActivity : ComponentActivity() {
    private val studio by viewModels<Studio>()
    private val library by viewModels<Library>()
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
            MochiTheme(look = MochiLooks.Ios) {
                ProvideMochiOverscroll { Demo(studio, library) }
            }
        }
    }
}

@Composable
private fun Demo(studio: Studio, library: Library) {
    val nav = rememberMochiNavigator("mix")
    var slot by rememberSaveable { mutableIntStateOf(0) }
    var showAll by rememberSaveable { mutableStateOf(false) }
    val exportReport = rememberLauncherForActivityResult(ActivityResultContracts.CreateDocument("text/plain")) {
        if (it != null) studio.saveReport(it)
    }
    val picker = rememberLauncherForActivityResult(ActivityResultContracts.OpenDocument()) {
        if (it != null) {
            nav.popTo(0)
            studio.pick(slot, it) { song -> library.rememberSingle(song) }
        }
    }
    val view = LocalView.current
    DisposableEffect(studio.busy, studio.playing) {
        view.keepScreenOn = studio.busy || studio.playing
        onDispose { view.keepScreenOn = false }
    }
    MochiNavHost(nav, Modifier.fillMaxSize()) { route ->
        when (route) {
            "mix" -> StudioScreen(studio, choose = { index ->
                slot = index
                showAll = false
                nav.push("library")
            }, report = { nav.push("report") })
            "report" -> ReportScreen(studio.report) { exportReport.launch("Motto-Mix-混音分析.txt") }
            else -> SongBrowser(library, nav, route, slot, showAll, { showAll = it },
                single = { picker.launch(arrayOf("*/*")) },
                pick = { file ->
                    nav.popTo(0)
                    studio.pick(slot, file.uri) { library.rememberFile(file) }
                })
        }
    }
}

@Composable
private fun StudioScreen(studio: Studio, choose: (Int) -> Unit, report: () -> Unit) {
    val modelPicker = rememberLauncherForActivityResult(ActivityResultContracts.OpenDocument()) {
        if (it != null) studio.importBreeze(it)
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
            MochiBarIconButton(onClick = studio::swap, navId = "swap", enabled = !studio.busy && studio.tracks.any { it != null }) {
                MochiLucideIcon("arrow-left-right", contentDescription = "交换歌曲顺序")
            }
        },
    ) {
        Row(Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.spacedBy(MochiDefaults.PageHorizontalPadding)) {
            studio.tracks.forEachIndexed { index, song ->
                Cover(Modifier.weight(1f), index, song, !studio.busy, index == activeCover) { choose(index) }
            }
        }
        Column(Modifier.fillMaxWidth(), horizontalAlignment = Alignment.CenterHorizontally) {
            if (studio.duration > 0L) {
                Transport(studio)
            } else if (!studio.busy) {
                MochiHeroIconButton(onClick = studio::generate, enabled = ready) {
                    MochiLucideIcon("play", size = 28.dp, style = MochiIconStyle.Filled, contentDescription = "播放并分析")
                }
                Spacer(Modifier.height(12.dp))
                Text(if (ready) "播放并分析两首歌的混音切点" else "轻点封面，选择两首至少 45 秒的立体声歌曲",
                    color = colors.onSurfaceVariant, style = type.footnote)
            }
            if (studio.busy) Progress(studio)
            if (studio.cached.isNotEmpty()) {
                Spacer(Modifier.height(8.dp))
                Text(studio.cached, color = colors.onSurfaceVariant, style = type.footnote)
            }
            if (studio.message.isNotEmpty()) {
                Spacer(Modifier.height(12.dp))
                Text(studio.message, color = if (studio.saved) colors.primary else colors.error, style = type.subhead)
            }
        }
        if (studio.report.isNotBlank()) {
            MochiListSection {
                MochiListRow(if (studio.result == null) "查看无法混音的原因" else "混音分析报告",
                    onClick = report, chevron = true, leading = { MochiLucideIcon("file-text") })
                MochiListRow("重新分析", subtitle = "从前曲开头播放，重新选择混音切点",
                    onClick = studio::generate, enabled = ready && !studio.busy,
                    leading = { MochiLucideIcon("refresh-cw") })
            }
        }
        val editable = !studio.busy && !studio.playing
        Column(Modifier.fillMaxWidth()) {
            MochiSegmentedControl(
                selectedIndex = if (studio.bestCue) 1 else 0,
                onSelect = { studio.selectBestCue(it == 1) },
                items = remember { persistentListOf("末尾优先", "最佳切点优先") },
                modifier = Modifier.fillMaxWidth(),
                enabled = editable,
            )
            Spacer(Modifier.height(8.dp))
            Text(if (studio.bestCue) "按乐句匹配程度选点，可能提前结束前曲"
                 else "优先保留前曲，末尾不合适时可提前混音",
                modifier = Modifier.padding(horizontal = MochiDefaults.PageHorizontalPadding),
                color = colors.onSurfaceVariant, style = type.footnote)
        }
        MochiListSection {
            val hint = when {
                studio.breeze -> "分块处理，准备时间较长"
                studio.hasBreeze -> "当前使用立体声分析"
                else -> "首次开启时，请选择已获授权的 mss-model.onnx"
            }
            MochiListRow("Breeze 人声分离", subtitle = hint, trailing = {
                MochiSwitch(checked = studio.breeze, onCheckedChange = { enabled ->
                    if (enabled && !studio.hasBreeze) modelPicker.launch(arrayOf("*/*"))
                    else studio.setMode(enabled)
                }, enabled = editable)
            })
            MochiListRow("本机音频和文件夹", enabled = !studio.busy, chevron = true,
                onClick = { choose(if (studio.tracks[0] == null) 0 else 1) })
        }
    }
}

@Composable
private fun Cover(
    modifier: Modifier, index: Int, song: Track?, enabled: Boolean, active: Boolean, choose: () -> Unit
) {
    val colors = MochiTheme.colorScheme
    val type = MochiTheme.textStyles
    val role = if (index == 0) "前曲" else "后曲"
    val shape = MochiTheme.shapes.largeIncreased
    Column(modifier.clickable(interactionSource = null, indication = mochiPressIndication(shape),
        enabled = enabled, role = Role.Button, onClickLabel = "选择$role", onClick = choose)) {
        Box(Modifier.fillMaxWidth().aspectRatio(1f).clip(shape).background(MochiDefaults.groupedContainer()),
            contentAlignment = Alignment.Center) {
            if (song?.art != null) {
                Image(song.art.asImageBitmap(), null, Modifier.fillMaxSize(), contentScale = ContentScale.Crop)
            } else {
                MochiLucideIcon(if (song == null) "plus" else "music", size = 36.dp,
                    tint = if (song == null) colors.primary else colors.onSurfaceVariant)
            }
        }
        Spacer(Modifier.height(12.dp))
        Text(if (active) "$role  当前曲目" else role, style = type.footnote,
            color = if (active) colors.primary else colors.onSurfaceVariant)
        Spacer(Modifier.height(4.dp))
        Text(song?.title ?: "选择歌曲", style = type.navTitle, maxLines = 1, overflow = TextOverflow.Ellipsis)
        if (song != null) Text(song.artist ?: "本地音频", color = colors.onSurfaceVariant,
            style = type.subhead, maxLines = 1, overflow = TextOverflow.Ellipsis)
    }
}

@Composable
private fun Progress(studio: Studio) {
    val start = studio.started
    var elapsed by remember(start) { mutableLongStateOf(0L) }
    LaunchedEffect(start) {
        while (start > 0L) { elapsed = SystemClock.elapsedRealtime() - start; delay(150) }
    }
    Text(studio.stage, style = MochiTheme.textStyles.navTitle)
    if (start > 0) {
        Spacer(Modifier.height(8.dp))
        Text("%.1f 秒".format(elapsed / 1000.0), style = MochiTheme.textStyles.body)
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
        route != null && now >= cue -> "正在混音"
        else -> studio.tracks[0]?.title.orEmpty()
    }
    Text(label, style = styles.navTitle, maxLines = 1, overflow = TextOverflow.Ellipsis)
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
        Text(clock(now), color = colors.onSurfaceVariant, style = styles.footnote)
        if (cue >= 0) Text("切入 " + clock(cue), color = colors.primary, style = styles.footnote)
        Text(clock(total), color = colors.onSurfaceVariant, style = styles.footnote)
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
            MochiLucideIcon(if (studio.saved) "check" else "download", contentDescription = "仅保存混音片段")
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
        "outro_bridge" -> "尾奏混音"
        "resonance" -> "器乐余音"
        "rhythm_bridge" -> "节奏混音"
        "quiet_intro" -> "轻前奏混音"
        "percussion_intro" -> "鼓点先入"
        "drum_carry" -> "鼓点延续"
        else -> "分频混音"
    }
    val timing = if (data.getString("mode") == "resonance") {
        "原速混音    %.1f 秒".format(data.getDouble("phraseSeconds"))
    } else {
        "%.1f → %.1f BPM    %d 拍".format(data.getDouble("bpmA"), data.getDouble("bpmB"), data.getInt("beats"))
    }
    Text(timing, style = styles.navTitle)
    Text("%s    %s 接管    耗时 %.1f 秒".format(mode, clock(route.handoff), clip.elapsed / 1000.0),
        color = colors.onSurfaceVariant, style = styles.subhead)
}
