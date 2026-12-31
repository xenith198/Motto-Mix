package com.skyline.mottomix

import android.media.AudioAttributes
import android.media.AudioFormat
import android.media.AudioTrack
import android.os.Process
import java.io.File
import java.io.RandomAccessFile
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.util.concurrent.atomic.AtomicLong
import org.json.JSONObject

const val RATE = 44100L
private const val FRAME = 8L

data class Route(val start: Long, val length: Long, val resume: Long, val total: Long, val handoff: Long) {
    val end get() = start + length

    companion object {
        fun from(info: JSONObject): Route {
            val start = info.getLong("start")
            val n = info.getLong("joinFrames")
            val resume = info.getLong("resume")
            return Route(start, n, resume, start + n + info.getLong("bFrames") - resume,
                info.getLong("handoffFrame"))
        }
    }
}

/** One sample clock for the dry lead-in, processed PCM, and the incoming master. */
class Timeline(private val dir: File, private val status: (Long, Boolean, Boolean) -> Unit) {
    @Volatile var playing = true
    @Volatile var closed = false
    @Volatile var finalA = 0L
    @Volatile var route: Route? = null
    private val target = AtomicLong(-1)
    fun seek(frame: Long) { target.set(frame.coerceAtLeast(0)) }

    fun run() {
        val priority = Process.getThreadPriority(Process.myTid())
        try {
            Process.setThreadPriority(Process.THREAD_PRIORITY_AUDIO)
            pump()
        } finally {
            Process.setThreadPriority(priority)
        }
    }

    private fun pump() {
        val format = AudioFormat.Builder().setChannelMask(AudioFormat.CHANNEL_OUT_STEREO)
            .setEncoding(AudioFormat.ENCODING_PCM_FLOAT).setSampleRate(RATE.toInt()).build()
        val minSize = AudioTrack.getMinBufferSize(RATE.toInt(), AudioFormat.CHANNEL_OUT_STEREO,
            AudioFormat.ENCODING_PCM_FLOAT)
        val out = AudioTrack.Builder().setAudioAttributes(attributes()).setAudioFormat(format)
            .setBufferSizeInBytes(maxOf(minSize * 2, 65536)).setTransferMode(AudioTrack.MODE_STREAM).build()
        val opened = mutableMapOf<String, RandomAccessFile>()
        try {
            val bytes = ByteBuffer.allocateDirect(16384).order(ByteOrder.nativeOrder())
            val audio = FloatArray(4096)
            var cursor = 0L
            var base = 0L
            var active: Route? = null
            var lastReport = -RATE
            var missed = false
            while (!closed) {
                val seek = target.getAndSet(-1)
                if (seek >= 0) {
                    if (out.playState == AudioTrack.PLAYSTATE_PLAYING) out.pause()
                    out.flush()
                    cursor = seek
                    base = cursor
                    lastReport = -RATE
                    active = route
                    missed = false
                }
                val plan = route
                if (plan != null && active == null) {
                    if (cursor <= plan.start) active = plan else missed = true
                }
                val audible = base + (out.playbackHeadPosition.toLong() and 0xffffffffL)
                if (audible - lastReport >= RATE / 10) {
                    status(audible, false, missed)
                    lastReport = audible
                }
                if (!playing) {
                    if (out.playState == AudioTrack.PLAYSTATE_PLAYING) out.pause()
                    Thread.sleep(20)
                    continue
                }
                val endFrame = active?.total ?: finalA
                if (endFrame > 0 && cursor >= endFrame) {
                    if (audible >= cursor) {
                        playing = false
                        out.pause()
                        status(cursor, true, missed)
                    }
                    Thread.sleep(15)
                    continue
                }
                val name: String
                val frame: Long
                val stop: Long
                val live = active
                when {
                    live == null || cursor < live.start -> {
                        name = "a.f32"
                        frame = cursor
                        stop = live?.start ?: Long.MAX_VALUE
                    }
                    cursor < live.end -> {
                        name = "join.f32"
                        frame = cursor - live.start
                        stop = live.end
                    }
                    else -> {
                        name = "b.f32"
                        frame = live.resume + cursor - live.end
                        stop = live.total
                    }
                }
                val file = opened.getOrPut(name) { RandomAccessFile(File(dir, name), "r") }
                val available = file.length() / FRAME - frame
                if (available <= 0) {
                    if (name == "a.f32" && finalA == 0L) {
                        Thread.sleep(20)
                        continue
                    }
                    if (name == "a.f32" && active == null && cursor >= finalA) continue
                    error("Audio buffer unavailable")
                }
                val n = minOf(available, stop - cursor, 2048L).toInt()
                bytes.clear()
                bytes.limit(n * FRAME.toInt())
                file.channel.position(frame * FRAME)
                while (bytes.hasRemaining()) check(file.channel.read(bytes) > 0)
                bytes.flip()
                bytes.asFloatBuffer().get(audio, 0, n * 2)
                if (out.playState != AudioTrack.PLAYSTATE_PLAYING) out.play()
                val wrote = out.write(audio, 0, n * 2, AudioTrack.WRITE_BLOCKING)
                check(wrote > 0)
                cursor += wrote / 2
            }
        } finally {
            out.release()
            opened.values.forEach { it.close() }
        }
    }

    companion object {
        fun attributes(): AudioAttributes = AudioAttributes.Builder()
            .setUsage(AudioAttributes.USAGE_MEDIA).setContentType(AudioAttributes.CONTENT_TYPE_MUSIC).build()
    }
}
