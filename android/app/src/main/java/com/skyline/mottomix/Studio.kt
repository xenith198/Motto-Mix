package com.skyline.mottomix

import android.app.Application
import android.content.ContentValues
import android.graphics.Bitmap
import android.media.MediaMetadataRetriever
import android.media.AudioManager
import android.media.AudioFocusRequest
import android.net.Uri
import android.os.Environment
import android.os.SystemClock
import android.provider.MediaStore
import android.provider.OpenableColumns
import androidx.compose.runtime.*
import androidx.lifecycle.AndroidViewModel
import androidx.lifecycle.viewModelScope
import java.io.File
import java.security.MessageDigest
import kotlinx.coroutines.*
import org.json.JSONObject

// A different process cannot have an active playback job in this single-process app.
private val playbackPrefix = "live-" + java.util.UUID.randomUUID() + "-"

internal const val BREEZE_FILE = "mss-model.onnx"
private const val BREEZE_SHA256 = "b21bff58ac453a3b7716828938aab135281bedf206627d422762f46a6cd9e87a"

data class Track(val uri: Uri, val title: String, val artist: String?, val art: Bitmap?)
data class Clip(val file: File, val info: JSONObject, val elapsed: Long)

class Studio(private val app: Application) : AndroidViewModel(app) {
    var tracks by mutableStateOf(listOf<Track?>(null, null))
        private set
    var result by mutableStateOf<Clip?>(null)
        private set
    var message by mutableStateOf("")
    var report by mutableStateOf("")
        private set
    var cached by mutableStateOf("")
        private set
    var stage by mutableStateOf("")
        private set
    var busy by mutableStateOf(false)
        private set
    var saved by mutableStateOf(false)
        private set
    var started by mutableLongStateOf(0L)
        private set
    @Volatile private var cancelled = false
    private val files = File(app.cacheDir, playbackPrefix + java.util.UUID.randomUUID()).apply { mkdirs() }
    init {
        viewModelScope.launch(Dispatchers.IO) {
            // Discard scratch audio orphaned by process death, without touching another open window.
            app.cacheDir.listFiles()?.filter {
                it.isDirectory && it.name.startsWith("live-") && !it.name.startsWith(playbackPrefix)
            }?.forEach { it.deleteRecursively() }
            // Retire only the old demo caches. Existing separator output stays usable.
            for (name in listOf("mix-analysis", "mix-pairs", "mix-pcm")) {
                val legacy = File(app.cacheDir, name)
                if (legacy.isDirectory) legacy.deleteRecursively()
            }
        }
    }
    private val appName = app.getString(R.string.app_name)
    private val modelFile = File(app.noBackupFilesDir, BREEZE_FILE)
    var hasBreeze by mutableStateOf(modelFile.isFile ||
        runCatching { app.assets.list("")?.contains(BREEZE_FILE) == true }.getOrDefault(false))
        private set
    var breeze by mutableStateOf(false)
        private set
    var bestCue by mutableStateOf(false)
        private set
    var cue by mutableLongStateOf(-1L)
        private set
    var duration by mutableLongStateOf(0L)
        private set
    var position by mutableLongStateOf(0L)
        private set
    var playing by mutableStateOf(false)
        private set
    var missed by mutableStateOf(false)
        private set
    var ended by mutableStateOf(false)
        private set
    private var output: Timeline? = null
    private var visible = false
    fun visibility(show: Boolean) {
        visible = show
        if (!show) pause()
    }
    private val audio = requireNotNull(app.getSystemService(AudioManager::class.java))
    private val focus = AudioFocusRequest.Builder(AudioManager.AUDIOFOCUS_GAIN)
        .setAudioAttributes(Timeline.attributes())
        .setOnAudioFocusChangeListener { change ->
            if (change < 0) viewModelScope.launch { pause() }
        }.build()

    private fun stopAudio() {
        output?.closed = true
        output = null
        playing = false
        ended = false
        missed = false
        position = 0L
        duration = 0L
        cue = -1L
        audio.abandonAudioFocusRequest(focus)
    }
    fun pause() {
        output?.playing = false
        playing = false
        audio.abandonAudioFocusRequest(focus)
    }
    private fun play() {
        val line = output ?: return
        if (audio.requestAudioFocus(focus) != AudioManager.AUDIOFOCUS_REQUEST_GRANTED) {
            message = "暂时无法取得音频焦点，请再次播放"
            return
        }
        if (ended) seek(0)
        playing = true
        line.playing = true
    }
    fun toggle() {
        if (playing) pause() else play()
    }
    fun seek(frame: Long) {
        val line = output ?: return
        val at = frame.coerceIn(0L, (duration - 1).coerceAtLeast(0))
        line.seek(at)
        position = at
        ended = false
        missed = false
    }
    fun jump() {
        if (cue < 0 || result == null) return
        seek(cue)
        play()
    }
    fun importBreeze(uri: Uri) {
        if (busy || playing || hasBreeze) return
        viewModelScope.launch {
            busy = true
            stage = "正在导入 Breeze"
            try {
                withContext(Dispatchers.IO) {
                    // Accept only the model whose tensor layout matches this adapter.
                    val bytes = requireNotNull(resolver.openInputStream(uri)).use { input ->
                        val data = ByteArray(4_882_818)
                        java.io.DataInputStream(input).readFully(data)
                        require(input.read() == -1)
                        data
                    }
                    val digest = MessageDigest.getInstance("SHA-256").digest(bytes)
                    require(digest.joinToString("") { "%02x".format(it) } == BREEZE_SHA256)
                    val temp = File.createTempFile("breeze-", ".tmp", app.noBackupFilesDir)
                    try {
                        temp.writeBytes(bytes)
                        check(temp.renameTo(modelFile))
                    } finally {
                        temp.delete()
                    }
                }
                hasBreeze = true
                reset()
                breeze = true
            } catch (e: CancellationException) {
                throw e
            } catch (_: Exception) {
                message = "导入失败，请选择兼容的 Breeze 模型 mss-model.onnx"
            } finally {
                busy = false
            }
        }
    }

    fun selectBestCue(next: Boolean) {
        if (busy || playing || bestCue == next) return
        reset()
        bestCue = next
    }

    fun setMode(next: Boolean) {
        if (busy || !hasBreeze || breeze == next) return
        reset()
        breeze = next
    }

    private fun openAudio(frames: Long) {
        if (cancelled) return
        duration = frames
        lateinit var line: Timeline
        line = Timeline(files) { at, finished, skipped ->
            viewModelScope.launch {
                if (line === output) {
                    position = at.coerceAtMost(duration)
                    missed = skipped
                    if (finished) {
                        ended = true
                        pause()
                    }
                }
            }
        }
        line.playing = false
        output = line
        if (visible) play()
        viewModelScope.launch(Dispatchers.IO) {
            try {
                line.run()
            } catch (e: Exception) {
                withContext(Dispatchers.Main) {
                    if (line === output) {
                        stopAudio()
                        message = "无法启动音频输出，请重新播放"
                    }
                }
            }
        }
    }
    private val resolver = app.contentResolver

    private fun reset() {
        stopAudio()
        listOf("a.f32","b.f32","join.f32","preview.flac").forEach { File(files, it).delete() }
        result = null
        cached = ""
        report = ""
        message = ""
        saved = false
    }
    fun swap() {
        if (busy) return
        reset()
        tracks = tracks.reversed()
    }
    fun pick(slot: Int, uri: Uri, selected: (Track) -> Unit = {}) {
        if (busy) return
        if (tracks[1-slot]?.uri == uri) {
            message = "两首歌相同，请换一首"
            return
        }
        viewModelScope.launch {
            busy = true
            stage = "正在读取歌曲"
            try {
                val song = withContext(Dispatchers.IO) { readSong(uri) }
                reset()
                tracks = tracks.toMutableList().apply { set(slot, song) }
                selected(song)
            } catch (_: Exception) {
                message = "无法读取歌曲，请检查文件是否存在，或重新授权本机音频和文件夹"
            } finally { busy = false }
        }
    }
    private fun readSong(uri: Uri): Track {
        requireNotNull(resolver.openAssetFileDescriptor(uri, "r")).close()
        val filename = resolver.query(uri, arrayOf(OpenableColumns.DISPLAY_NAME), null, null, null)?.use {
            if (it.moveToFirst()) it.getString(0)?.substringBeforeLast('.') else null
        } ?: "本地歌曲"
        val meta = MediaMetadataRetriever()
        var title = filename
        var artist: String? = null
        var embedded: ByteArray? = null
        try {
            meta.setDataSource(app, uri)
            title = meta.extractMetadata(MediaMetadataRetriever.METADATA_KEY_TITLE)
                ?.takeIf { it.isNotBlank() } ?: filename
            artist = meta.extractMetadata(MediaMetadataRetriever.METADATA_KEY_ARTIST)
            embedded = meta.embeddedPicture
        } catch (_: Exception) {
            // The document provider or a FLAC picture may still supply artwork.
        } finally { runCatching { meta.release() } }
        return Track(uri, title, artist, app.albumCover(uri, embedded))
    }

    fun cancel() {
        if (started != 0L) {
            cancelled = true
            stopAudio()
            stage = "正在停止"
        }
    }
    private fun checkActive() {
        if (cancelled) throw CancellationException()
    }

    fun generate() {
        if (busy || tracks.any { it == null }) return
        viewModelScope.launch {
            reset()
            busy = true
            cancelled = false
            stage = "正在准备音频"
            started = SystemClock.elapsedRealtime()
            val task = if (breeze) "分离" else "分析声像"
            val names = listOf("解码音频", "识别声像、节拍和人声", "前曲$task", "后曲$task", "匹配乐句和节拍", "准备混音", "写入片段")
            try {
                val json = withContext(Dispatchers.IO) {
                    tracks.forEachIndexed { i, song ->
                        val target = File(files, if (i == 0) "a" else "b")
                        requireNotNull(resolver.openInputStream(song!!.uri)).use { src ->
                            target.outputStream().use { dest ->
                                val bytes = ByteArray(262144)
                                while (true) {
                                    checkActive()
                                    val n = src.read(bytes)
                                    if (n < 0) break
                                    dest.write(bytes, 0, n)
                                }
                            }
                        }
                    }
                    Engine.mix(app, files, breeze, if (bestCue) "best" else "end",
                        ready = { frames -> viewModelScope.launch { openAudio(frames) } },
                        complete = { frames -> viewModelScope.launch {
                            output?.finalA = frames
                            duration = frames
                        } },
                        cue = { at -> viewModelScope.launch { if (!cancelled) cue = at } },
                    ) { part, progress ->
                        checkActive()
                        val text = when {
                            part !in 2..3 -> names[part]
                            progress == -1 -> if (part == 2) "已复用前曲伴奏" else "已复用后曲伴奏"
                            else -> "${names[part]}  $progress%"
                        }
                        if (stage != text) viewModelScope.launch { if (!cancelled) stage = text }
                    }
                }
                checkActive()
                val stems = json.optJSONArray("cacheHits")
                cached = if (stems == null) "" else {
                    val reused = (0 until stems.length()).mapNotNull { index ->
                        when (stems.optInt(index)) {
                            2 -> "前曲"
                            3 -> "后曲"
                            else -> null
                        }
                    }
                    if (reused.isEmpty()) "已重新分析两首歌"
                    else "已复用${reused.joinToString("和")}伴奏，已重新分析两首歌"
                }
                report = formatReport(json.optString("report", json.optString("error")))
                if (json.has("error")) message = json.getString("error")
                else {
                    val route = Route.from(json)
                    duration = route.total
                    output?.route = route
                    cue = json.getLong("cue")
                    result = Clip(File(files, "preview.flac"), json, SystemClock.elapsedRealtime() - started)
                }
            } catch (e: Throwable) {
                if (!cancelled) {
                    android.util.Log.e(appName, "Processing failed", e)
                    message = "处理失败（$stage），请检查音频文件和剩余空间"
                    report = formatReport("$message\n\n分析未完成，无法据此判断两首歌是否适配。请检查文件夹授权、文件完整性和可用空间。")
                }
            } finally {
                if (output?.finalA == 0L) stopAudio()
                if (result == null) {
                    cue = -1L
                    // A can still be playing after a rejection.
                    if (output == null) File(files, "a.f32").delete()
                    listOf("b.f32", "join.f32", "preview.flac").forEach { File(files, it).delete() }
                }
                listOf("a","b","a.pcm","b.pcm").forEach { File(files, it).delete() }
                busy = false
                started = 0
            }
        }
    }

    private fun formatReport(detail: String): String = buildString {
        appendLine(tracks.joinToString(" → ") { it?.title.orEmpty() })
        append(if (breeze) "Breeze 人声分离" else "立体声分析")
        appendLine(if (bestCue) "    最佳切点优先" else "    末尾优先")
        if (cached.isNotEmpty()) appendLine(cached)
        appendLine("本次耗时 %.1f 秒".format((SystemClock.elapsedRealtime() - started) / 1000.0))
        appendLine()
        append(detail)
    }

    fun saveReport(uri: Uri) {
        val text = report
        viewModelScope.launch {
            val savedReport = withContext(Dispatchers.IO) {
                runCatching {
                    requireNotNull(resolver.openOutputStream(uri, "wt")).bufferedWriter().use {
                        it.write("Motto-Mix 混音分析报告\n\n$text")
                    }
                }.isSuccess
            }
            android.widget.Toast.makeText(app, if (savedReport) "报告已保存" else "无法保存报告",
                android.widget.Toast.LENGTH_SHORT).show()
        }
    }

    fun save() {
        val clip = result ?: return
        if (busy || saved) return
        viewModelScope.launch {
            busy = true
            stage = "正在保存"
            try {
                withContext(Dispatchers.IO) {
                    val title = tracks.joinToString(" → ") { it!!.title.replace('/', '_').take(28) }
                    val values = ContentValues().apply {
                        put(MediaStore.Audio.Media.DISPLAY_NAME, "$title ($appName).flac")
                        put(MediaStore.Audio.Media.MIME_TYPE, "audio/flac")
                        put(MediaStore.Audio.Media.RELATIVE_PATH, Environment.DIRECTORY_MUSIC + "/$appName")
                        put(MediaStore.Audio.Media.IS_PENDING, 1)
                    }
                    val dest = requireNotNull(resolver.insert(MediaStore.Audio.Media.EXTERNAL_CONTENT_URI, values))
                    try {
                        requireNotNull(resolver.openOutputStream(dest)).use { out -> clip.file.inputStream().use { it.copyTo(out) } }
                        values.clear()
                        values.put(MediaStore.Audio.Media.IS_PENDING, 0)
                        check(resolver.update(dest, values, null, null) == 1)
                    } catch (e: Throwable) {
                        resolver.delete(dest, null, null)
                        throw e
                    }
                }
                saved = true
                message = "已保存至 Music/$appName"
            } catch (_: Exception) {
                message = "保存失败，请检查可用空间"
            } finally { busy = false }
        }
    }

    override fun onCleared() {
        cancelled = true
        stopAudio()
        files.deleteRecursively()
    }
}
