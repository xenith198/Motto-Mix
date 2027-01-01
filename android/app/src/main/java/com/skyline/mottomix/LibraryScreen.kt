package com.skyline.mottomix

import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.foundation.horizontalScroll
import androidx.compose.foundation.layout.*
import androidx.compose.foundation.lazy.rememberLazyListState
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.text.selection.SelectionContainer
import androidx.compose.runtime.*
import androidx.compose.runtime.saveable.rememberSaveable
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.platform.LocalFocusManager
import androidx.compose.ui.unit.dp
import kotlinx.collections.immutable.persistentListOf
import kotlinx.coroutines.delay
import ui.feice.mochi.basic.*
import ui.feice.mochi.effect.mask.mochiScrollFadeMask
import ui.feice.mochi.icons.MochiLucideIcon
import ui.feice.mochi.list.*
import ui.feice.mochi.navigation.*
import ui.feice.mochi.theme.MochiTheme

@Composable
internal fun SongBrowser(
    library: Library, nav: MochiNavigator, route: String, slot: Int,
    showAll: Boolean, changeFilter: (Boolean) -> Unit, single: () -> Unit, pick: (SongFile) -> Unit,
) {
    val label = if (slot == 0) "选择前曲" else "选择后曲"
    if (route == "library") {
        LibraryHome(library, nav, label, single, pick)
        return
    }
    val folder = remember(route) { if (route == "device") null else FolderPath.fromRoute(route) }
    var query by rememberSaveable { mutableStateOf("") }
    val term = query.trim()
    val recursive = folder != null && term.isNotEmpty()
    var refresh by remember { mutableIntStateOf(0) }
    var listing by remember(route, recursive, refresh) { mutableStateOf<Listing?>(null) }
    val active = nav.current == route
    // Each page owns its results. Leaving cancels a pending scan, including a recursive search.
    LaunchedEffect(route, recursive, refresh, active) {
        if (active && listing == null) {
            if (recursive) delay(200)
            listing = library.browse(folder, recursive)
        }
    }
    val permission = rememberLauncherForActivityResult(ActivityResultContracts.RequestPermission()) {
        if (it) refresh++ else listing = Listing(notice = "未授权本机音频。仍可添加文件夹或选择文件。")
    }
    val files = remember(listing, term, showAll) {
        listing?.files.orEmpty().filter { (showAll || it.audio) && it.matches(term) }
    }
    val folders = remember(listing, term) {
        listing?.folders.orEmpty().filter { it.current.name.contains(term, ignoreCase = true) }
    }
    val focus = LocalFocusManager.current
    val state = rememberLazyListState()
    var previousTerm by rememberSaveable { mutableStateOf(term) }
    LaunchedEffect(term) {
        if (previousTerm != term) state.scrollToItem(0)
        previousTerm = term
    }
    MochiLazyCompactTitleScaffold(
        title = folder?.current?.name ?: "本机音频",
        subtitle = label,
        listState = state,
        navigationIcon = { MochiBackButton() },
        actions = {
            MochiBarIconButton(navId = "refresh", onClick = {
                if (folder == null && !library.canReadAudio()) permission.launch(audioPermission)
                else refresh++
            }) { MochiLucideIcon("refresh-cw", contentDescription = "刷新当前目录") }
        },
        searchBar = {
            MochiSearchBar(query, { query = it },
                placeholder = if (folder == null) "搜索歌曲或路径" else "搜索当前目录和子文件夹",
                onSearch = { focus.clearFocus() })
        },
    ) {
        if (folder != null) {
            item("path") {
                Column {
                    FolderTrail(folder, nav)
                    Spacer(Modifier.height(8.dp))
                    MochiListSection {
                        MochiListRow("显示所有文件", subtitle = "包含未被识别为音频的缓存文件",
                            trailing = { MochiSwitch(showAll, changeFilter) })
                    }
                }
            }
        }
        val result = listing
        if (result == null) {
            mochiListSection("loading") {
                row { MochiListRow(if (recursive) "正在搜索子文件夹" else "正在读取文件", loading = true) }
            }
        } else {
            if (result.notice.isNotBlank()) item("notice") { Notice(result.notice) }
            if (folder != null && folders.isNotEmpty()) {
                mochiListSection("folders", header = "文件夹  " + folders.size) {
                    rows(folders, key = { it.current.id }) { child ->
                        MochiListRow(child.current.name,
                            subtitle = if (recursive) child.location else null,
                            leading = { FolderIcon() }, chevron = true,
                            onClick = {
                                focus.clearFocus()
                                // A deep search hit must still return through each intermediate directory.
                                for (depth in folder.trail.size + 1..child.trail.size) {
                                    nav.push(child.copy(trail = child.trail.take(depth)).route())
                                }
                            })
                    }
                }
            }
            if (files.isNotEmpty()) {
                val header = if (showAll && folder != null) "文件" else "歌曲"
                mochiListSection("files", header = "$header  " + files.size) {
                    rows(files, key = { it.uri.toString() }) { file ->
                        SongRow(file, showPath = folder == null || recursive, pick)
                    }
                }
            } else if (folders.isEmpty() && result.notice.isEmpty()) {
                item("empty") {
                    MochiListSectionFooter(when {
                        term.isNotEmpty() -> "没有匹配的文件夹或文件"
                        result.files.isNotEmpty() -> "没有识别到音频，可开启显示所有文件"
                        folder == null -> "没有找到本机音频"
                        else -> "这个文件夹是空的"
                    })
                }
            }
        }
    }
}

@Composable
private fun FolderTrail(folder: FolderPath, nav: MochiNavigator) {
    val scroll = rememberScrollState()
    LaunchedEffect(scroll.maxValue) { scroll.scrollTo(scroll.maxValue) }
    Row(Modifier.fillMaxWidth().mochiScrollFadeMask(scroll, vertical = false).horizontalScroll(scroll),
        verticalAlignment = Alignment.CenterVertically) {
        MochiButton(style = MochiButtonStyle.Text, onClick = { nav.popTo(1) }) { Text("位置") }
        folder.trail.forEachIndexed { index, node ->
            MochiLucideIcon("chevron-right", size = 16.dp, tint = MochiTheme.colorScheme.onSurfaceVariant)
            if (index == folder.trail.lastIndex) {
                Text(node.name, Modifier.padding(horizontal = 12.dp), style = MochiTheme.textStyles.navTitle)
            } else {
                MochiButton(style = MochiButtonStyle.Text, onClick = { nav.popTo(index + 2) }) {
                    Text(node.name)
                }
            }
        }
    }
}

@Composable
private fun LibraryHome(
    library: Library, nav: MochiNavigator, label: String, single: () -> Unit, pick: (SongFile) -> Unit,
) {
    LaunchedEffect(Unit) { library.roots() }
    var removing by remember { mutableStateOf<FolderPath?>(null) }
    MochiConfirmationDialog(
        visible = removing != null,
        onDismissRequest = { removing = null },
        title = "移除文件夹授权？",
        message = removing?.rootLabel,
        actions = persistentListOf(
            MochiDialogAction("移除", MochiDialogActionRole.Destructive) { removing?.let(library::remove) },
            MochiDialogAction("取消", MochiDialogActionRole.Cancel),
        ),
    )
    val permission = rememberLauncherForActivityResult(ActivityResultContracts.RequestPermission()) {
        if (it) nav.push("device")
        else library.notice = "未授权本机音频。仍可添加文件夹或选择文件。"
    }
    val tree = rememberLauncherForActivityResult(ActivityResultContracts.OpenDocumentTree()) { uri ->
        if (uri != null) library.add(uri)?.let { nav.push(it.route()) }
    }
    var query by rememberSaveable { mutableStateOf("") }
    val term = query.trim()
    val roots = library.folders.filter { it.current.name.contains(term, true) || it.rootLabel.contains(term, true) }
    val recent = library.recentFiles.filter { it.matches(term) }
    MochiLazyCompactTitleScaffold(
        title = label,
        navigationIcon = { MochiBackButton() },
        actions = {
            MochiBarIconButton(navId = "add-folder", onClick = { tree.launch(null) }) {
                MochiLucideIcon("folder-plus", contentDescription = "添加文件夹")
            }
        },
        searchBar = { MochiSearchBar(query, { query = it }, placeholder = "搜索已添加的文件夹和最近选择") },
    ) {
        if (library.notice.isNotBlank()) item("notice") { Notice(library.notice) }
        if (term.isEmpty()) {
            mochiListSection("locations", header = "位置") {
                row {
                    MochiListRow("本机音频", leading = { MochiLucideIcon("music") }, chevron = true,
                        onClick = {
                            if (library.canReadAudio()) nav.push("device") else permission.launch(audioPermission)
                        })
                }
                row {
                    MochiListRow("从系统文件中选择", leading = { MochiLucideIcon("file") },
                        chevron = true, onClick = single)
                }
            }
        }
        if (roots.isNotEmpty() || term.isEmpty()) {
            mochiListSection("grants", header = "我的文件夹",
                footer = if (roots.isEmpty()) "添加音乐或缓存目录，下次可直接浏览子文件夹。"
                    else "移除仅撤销读取权限，原文件会保留。") {
                rows(roots, key = { it.tree.toString() }) { root ->
                    MochiListRow(root.current.name, subtitle = root.rootLabel, leading = { FolderIcon() },
                        onClick = { nav.push(root.route()) },
                        trailing = {
                            MochiIconButton(onClick = { removing = root }, style = MochiButtonStyle.Text,
                                size = MochiButtonDefaults.IconSizeSmall) {
                                MochiLucideIcon("circle-minus", tint = MochiTheme.colorScheme.error,
                                    contentDescription = "移除授权 " + root.current.name)
                            }
                        })
                }
                if (roots.isEmpty()) row { MochiListButton("添加文件夹", { tree.launch(null) }) }
            }
        }
        if (recent.isNotEmpty()) {
            mochiListSection("recent", header = "最近选择") {
                rows(recent, key = { it.uri.toString() }) { file -> SongRow(file, true, pick) }
                if (term.isEmpty()) row { MochiListButton("清空记录", library::forgetRecent, destructive = true) }
            }
        } else if (term.isNotEmpty() && roots.isEmpty()) {
            item("empty") { MochiListSectionFooter("没有匹配的文件夹或最近选择") }
        }
    }
}

private fun SongFile.matches(term: String) =
    term.isEmpty() || name.contains(term, ignoreCase = true) || location.contains(term, ignoreCase = true)

@Composable
private fun SongRow(file: SongFile, showPath: Boolean, pick: (SongFile) -> Unit) {
    MochiListRow(file.name, subtitle = file.location.takeIf { showPath },
        leading = { MochiLucideIcon(if (file.audio) "music" else "file") },
        onClick = { pick(file) })
}

@Composable
private fun FolderIcon() {
    MochiLucideIcon("folder", tint = MochiTheme.colorScheme.primary)
}

@Composable
private fun Notice(message: String) {
    Text(message, color = MochiTheme.colorScheme.error, style = MochiTheme.textStyles.subhead)
}

@Composable
internal fun ReportScreen(report: String, save: () -> Unit) {
    MochiCompactTitleScaffold(
        title = "混音分析报告",
        navigationIcon = { MochiBackButton() },
        actions = { MochiBarButton("保存", onClick = save, enabled = report.isNotBlank(), navId = "save-report") },
    ) {
        SelectionContainer {
            Text(report.ifBlank { "重新分析后可查看报告" }, style = MochiTheme.textStyles.body)
        }
    }
}
