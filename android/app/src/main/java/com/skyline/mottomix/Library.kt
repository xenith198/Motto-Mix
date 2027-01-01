package com.skyline.mottomix

import android.Manifest
import android.app.Application
import android.content.ContentUris
import android.content.Intent
import android.content.pm.PackageManager
import android.net.Uri
import android.os.Build
import android.provider.DocumentsContract
import android.provider.DocumentsContract.Document
import android.provider.MediaStore
import androidx.compose.runtime.*
import androidx.lifecycle.AndroidViewModel
import kotlinx.coroutines.*
import org.json.JSONArray

internal val audioPermission: String
    get() = if (Build.VERSION.SDK_INT >= 33) Manifest.permission.READ_MEDIA_AUDIO
            else Manifest.permission.READ_EXTERNAL_STORAGE

internal data class SongFile(val uri: Uri, val name: String, val location: String, val audio: Boolean = true)
internal data class Directory(val id: String, val name: String)

// Document IDs are opaque. Keep the actual ancestry supplied by the provider, even in search results.
internal data class FolderPath(val tree: Uri, val trail: List<Directory>) {
    val current get() = trail.last()
    val location get() = trail.drop(1).fold(rootLabel) { path, node -> "$path/${node.name}" }
    val rootLabel: String get() {
        val id = trail.first().id
        return if (tree.authority == "com.android.externalstorage.documents") {
            val volume = id.substringBefore(':').let { if (it == "primary") "内部存储" else it }
            listOf(volume, id.substringAfter(':', "")).filter { it.isNotBlank() }.joinToString("/")
        } else tree.authority.orEmpty() + "/" + id
    }

    // Mochi restores routes as strings. JSON preserves slashes and punctuation in names and IDs.
    fun route(): String = JSONArray().put(tree.toString()).apply {
        trail.forEach { put(JSONArray().put(it.id).put(it.name)) }
    }.toString()

    companion object {
        fun root(uri: Uri, name: String) =
            FolderPath(uri, listOf(Directory(DocumentsContract.getTreeDocumentId(uri), name)))

        fun fromRoute(route: String): FolderPath {
            val data = JSONArray(route)
            return FolderPath(Uri.parse(data.getString(0)), (1 until data.length()).map { index ->
                val node = data.getJSONArray(index)
                Directory(node.getString(0), node.getString(1))
            })
        }
    }
}

internal data class Listing(
    val files: List<SongFile> = emptyList(),
    val folders: List<FolderPath> = emptyList(),
    val notice: String = "",
)

internal class Library(private val app: Application) : AndroidViewModel(app) {
    private val resolver = app.contentResolver
    private val prefs = app.getSharedPreferences("music-library", 0)
    private val readFlag = Intent.FLAG_GRANT_READ_URI_PERMISSION
    private val suffixes = setOf("flac", "wav", "wave", "mp3", "m4a", "aac", "ogg", "opus",
        "oga", "aif", "aiff", "alac", "wma", "ape", "mka", "ac3", "eac3", "mp4")
    var folders by mutableStateOf(listOf<FolderPath>())
        private set
    var recentFiles by mutableStateOf(listOf<SongFile>())
        private set
    var notice by mutableStateOf("")

    fun canReadAudio() = app.checkSelfPermission(audioPermission) == PackageManager.PERMISSION_GRANTED

    fun roots() {
        notice = ""
        folders = resolver.persistedUriPermissions.filter {
            it.isReadPermission && DocumentsContract.isTreeUri(it.uri)
        }.map {
            val id = DocumentsContract.getTreeDocumentId(it.uri)
            FolderPath.root(it.uri, prefs.getString(it.uri.toString(), null) ?: id)
        }.sortedBy { it.rootLabel.lowercase() }
        val recent = JSONArray(prefs.getString("recent", "[]") ?: "[]")
        recentFiles = (0 until recent.length()).map { i ->
            val f = recent.getJSONArray(i)
            SongFile(Uri.parse(f.getString(0)), f.getString(1), f.getString(2))
        }
    }

    fun rememberSingle(song: Track) {
        if (runCatching { resolver.takePersistableUriPermission(song.uri, readFlag) }.isSuccess) {
            rememberFile(SongFile(song.uri, song.title, song.artist ?: "系统文件"))
        }
    }

    private fun releaseSingle(value: String) {
        val uri = Uri.parse(value)
        if (!DocumentsContract.isTreeUri(uri) && resolver.persistedUriPermissions.any { it.uri == uri }) {
            runCatching { resolver.releasePersistableUriPermission(uri, readFlag) }
        }
    }

    fun rememberFile(file: SongFile) {
        val key = file.uri.toString()
        val recent = JSONArray(prefs.getString("recent", "[]") ?: "[]")
        val next = JSONArray().put(JSONArray().put(key).put(file.name).put(file.location))
        for (i in 0 until recent.length()) {
            val item = recent.getJSONArray(i)
            if (item.getString(0) != key) {
                if (next.length() < 24) next.put(item) else releaseSingle(item.getString(0))
            }
        }
        prefs.edit().putString("recent", next.toString()).apply()
    }

    fun forgetRecent() {
        recentFiles.forEach { releaseSingle(it.uri.toString()) }
        prefs.edit().remove("recent").apply()
        roots()
    }

    fun add(uri: Uri): FolderPath? {
        try {
            resolver.takePersistableUriPermission(uri, readFlag)
            val id = DocumentsContract.getTreeDocumentId(uri)
            val name = id.substringAfterLast('/').substringAfterLast(':').ifBlank { id }
            prefs.edit().putString(uri.toString(), name).apply()
            roots()
            return FolderPath.root(uri, name)
        } catch (_: Exception) {
            notice = "未能保留文件夹读取权限，请重新授权或选择单个文件"
            return null
        }
    }

    fun remove(folder: FolderPath) {
        try {
            resolver.releasePersistableUriPermission(folder.tree, readFlag)
            val recent = JSONArray(prefs.getString("recent", "[]") ?: "[]")
            val keep = JSONArray()
            for (i in 0 until recent.length()) {
                val item = recent.getJSONArray(i)
                if (!item.getString(0).startsWith(folder.tree.toString() + "/")) keep.put(item)
            }
            prefs.edit().remove(folder.tree.toString()).putString("recent", keep.toString()).apply()
            roots()
        } catch (_: Exception) {
            notice = "无法移除授权，请检查系统设置"
        }
    }

    suspend fun browse(folder: FolderPath?, recursive: Boolean): Listing = withContext(Dispatchers.IO) {
        try {
            val result = if (folder == null) Listing(files = deviceSongs()) else folderSongs(folder, recursive)
            result.copy(
                files = result.files.sortedBy { it.name.lowercase() },
                folders = result.folders.sortedBy { it.current.name.lowercase() },
            )
        } catch (e: CancellationException) {
            throw e
        } catch (_: Exception) {
            Listing(notice = if (folder == null) "无法读取本机音频，请检查音乐和音频权限"
                else "无法访问此文件夹，请检查存储设备或重新添加文件夹")
        }
    }

    private suspend fun deviceSongs(): List<SongFile> {
        val collection = MediaStore.Audio.Media.getContentUri(MediaStore.VOLUME_EXTERNAL)
        val fields = arrayOf(MediaStore.Audio.Media._ID, MediaStore.Audio.Media.DISPLAY_NAME,
            MediaStore.Audio.Media.RELATIVE_PATH, MediaStore.Audio.Media.ARTIST, MediaStore.Audio.Media.TITLE)
        val result = mutableListOf<SongFile>()
        requireNotNull(resolver.query(collection, fields, null, null, null)).use { c ->
            while (c.moveToNext()) {
                currentCoroutineContext().ensureActive()
                val uri = ContentUris.withAppendedId(collection, c.getLong(0))
                val detail = listOfNotNull(c.getString(3), c.getString(4), c.getString(2))
                    .filter { it != "<unknown>" }.joinToString("  ")
                result.add(SongFile(uri, c.getString(1) ?: "本地音频", detail))
            }
        }
        return result
    }

    private suspend fun folderSongs(folder: FolderPath, recursive: Boolean): Listing {
        val queue = ArrayDeque<FolderPath>()
        val visited = folder.trail.mapTo(hashSetOf()) { it.id }
        val directories = mutableListOf<FolderPath>()
        val result = mutableListOf<SongFile>()
        val fields = arrayOf(Document.COLUMN_DOCUMENT_ID, Document.COLUMN_DISPLAY_NAME, Document.COLUMN_MIME_TYPE)
        queue.add(folder)
        var skipped = 0
        while (queue.isNotEmpty()) {
            currentCoroutineContext().ensureActive()
            val parent = queue.removeFirst()
            val path = parent.location
            val id = parent.current.id
            val children = DocumentsContract.buildChildDocumentsUriUsingTree(folder.tree, id)
            try {
                requireNotNull(resolver.query(children, fields, null, null, null)).use { c ->
                    while (c.moveToNext()) {
                        currentCoroutineContext().ensureActive()
                        val child = c.getString(0) ?: continue
                        if (!visited.add(child)) continue
                        val name = c.getString(1) ?: child
                        val mime = c.getString(2).orEmpty()
                        if (mime == Document.MIME_TYPE_DIR) {
                            val sub = parent.copy(trail = parent.trail + Directory(child, name))
                            directories.add(sub)
                            if (recursive) queue.add(sub)
                        } else {
                            val uri = DocumentsContract.buildDocumentUriUsingTree(folder.tree, child)
                            val audio = mime.startsWith("audio/") ||
                                name.substringAfterLast('.', "").lowercase() in suffixes
                            result.add(SongFile(uri, name, path, audio))
                        }
                    }
                }
            } catch (e: CancellationException) {
                throw e
            } catch (e: Exception) {
                if (parent == folder) throw e
                skipped++
            }
        }
        return Listing(result, directories, if (skipped > 0) "有 $skipped 个子文件夹无法读取" else "")
    }
}
