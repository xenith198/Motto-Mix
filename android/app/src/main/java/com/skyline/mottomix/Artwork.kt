package com.skyline.mottomix

import android.content.Context
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.net.Uri
import android.provider.MediaStore
import android.util.Size
import java.io.ByteArrayInputStream
import java.io.DataInputStream

private const val COVER_SIZE = 900

private fun decodeCover(bytes: ByteArray, offset: Int = 0, length: Int = bytes.size): Bitmap? {
    val options = BitmapFactory.Options().apply { inJustDecodeBounds = true }
    BitmapFactory.decodeByteArray(bytes, offset, length, options)
    if (options.outWidth <= 0 || options.outHeight <= 0) return null
    options.inJustDecodeBounds = false
    while (maxOf(options.outWidth, options.outHeight) / options.inSampleSize > COVER_SIZE) {
        options.inSampleSize *= 2
    }
    return BitmapFactory.decodeByteArray(bytes, offset, length, options)
}

// Some Android extractors omit large FLAC pictures. Read only the metadata blocks.
private fun Context.flacCover(uri: Uri): Bitmap? {
    val source = contentResolver.openInputStream(uri) ?: return null
    DataInputStream(source.buffered()).use { input ->
        if (input.readInt() != 0x664c6143) return null
        var fallback: Bitmap? = null
        var remaining = 32 * 1024 * 1024
        while (remaining >= 4) {
            val header = input.readInt()
            val length = header and 0xffffff
            remaining -= 4 + length
            if (remaining < 0) break
            if (((header ushr 24) and 0x7f) == 6) {
                val block = ByteArray(length)
                input.readFully(block)
                val picture = DataInputStream(ByteArrayInputStream(block))
                val type = picture.readInt()
                // Skip MIME type, description and four image properties.
                repeat(2) {
                    val size = picture.readInt()
                    if (size < 0 || picture.skipBytes(size) != size) return fallback
                }
                if (picture.skipBytes(16) != 16) return fallback
                val size = picture.readInt()
                if (size in 1..picture.available() && (type == 3 || fallback == null)) {
                    val art = decodeCover(block, length - picture.available(), size)
                    if (type == 3 && art != null) return art
                    if (art != null) fallback = art
                }
            } else if (input.skipBytes(length) != length) break
            if (header < 0) break
        }
        return fallback
    }
}

internal fun Context.albumCover(uri: Uri, embedded: ByteArray?): Bitmap? {
    if (embedded != null) runCatching { decodeCover(embedded) }.getOrNull()?.let { return it }
    runCatching { flacCover(uri) }.getOrNull()?.let { return it }
    val size = Size(COVER_SIZE, COVER_SIZE)
    val media = runCatching { MediaStore.getMediaUri(this, uri) }.getOrNull()
    for (source in listOfNotNull(media, uri).distinct()) {
        runCatching { contentResolver.loadThumbnail(source, size, null) }.getOrNull()?.let { return it }
    }
    return null
}
