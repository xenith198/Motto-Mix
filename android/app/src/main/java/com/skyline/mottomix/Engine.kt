package com.skyline.mottomix

import ai.onnxruntime.*
import android.content.Context
import android.media.*
import com.chaquo.python.Python
import com.chaquo.python.android.AndroidPlatform
import java.io.Closeable
import java.io.File
import java.nio.ByteBuffer
import java.nio.ByteOrder
import org.json.JSONObject

// Keep recurrent tensors on the native side. Only the STFT input and estimate cross Python.
class Engine(private val context: Context, private val update: (Int, Int) -> Unit) : Closeable {
    private val neural = lazy { Separator(context) }
    var onReady: (Long) -> Unit = {}
    var onComplete: (Long) -> Unit = {}
    var onCue: (Long) -> Unit = {}
    fun ready(frames: Long) = onReady(frames)
    fun completeA(frames: Long) = onComplete(frames)
    fun cue(frame: Long) = onCue(frame)
    fun reset() = neural.value.reset()
    fun infer(data: ByteArray) = neural.value.infer(data)
    override fun close() { if (neural.isInitialized()) neural.value.close() }

    private class Separator(context: Context) : Closeable {
        private val env = OrtEnvironment.getEnvironment()
        private val session = OrtSession.SessionOptions().use {
            it.setIntraOpNumThreads(2)
            it.setInterOpNumThreads(1)
            it.addConfigEntry("session.intra_op.allow_spinning", "0")
            val model = File(context.noBackupFilesDir, BREEZE_FILE)
            val stream = if (model.isFile) model.inputStream() else context.assets.open(BREEZE_FILE)
            stream.use { source ->
                env.createSession(source.readBytes(), it)
            }
        }
        private val inputs = linkedMapOf<String, OnnxTensor>()
        private val outputs = linkedMapOf<String, OnnxTensor>()
        private fun buffer(key: String, output: Boolean): ByteBuffer {
            val nodes = if (output) session.outputInfo else session.inputInfo
            val shape = (nodes.getValue(key).info as TensorInfo).shape
            val bytes = ByteBuffer.allocateDirect(4 * shape.reduce(Long::times).toInt()).order(ByteOrder.nativeOrder())
            val tensor = OnnxTensor.createTensor(env, bytes.asFloatBuffer(), shape)
            (if (output) outputs else inputs)[key] = tensor
            return bytes
        }
        private val spectrum = buffer("input_1", false)
        private val stems = buffer("Identity", true)
        private val states = (1..28).map { buffer("input_${it+1}", false) to buffer("Identity_$it", true) }
        private val result = ByteArray(stems.capacity())

        fun reset() {
            states.forEach { (input, _) ->
                input.clear()
                input.put(ByteArray(input.capacity()))
            }
        }
        fun infer(data: ByteArray): ByteArray {
            spectrum.clear()
            spectrum.put(data)
            session.run(inputs, outputs).close()
            states.forEach { (input, output) ->
                input.clear()
                output.clear()
                input.put(output)
            }
            stems.clear()
            stems.get(result)
            return result
        }
        override fun close() {
            inputs.values.forEach { it.close() }
            outputs.values.forEach { it.close() }
            session.close()
        }

    }
    fun progress(part: Int, percent: Int) = update(part, percent)
    fun decodeAudio(path: String, tail: Boolean, seconds: Int): Int = try {
        decodePcm(path, tail, seconds) { update(0, 0) }
    } catch (_: java.io.IOException) {
        0
    } catch (_: IllegalArgumentException) {
        0
    } catch (_: MediaCodec.CodecException) {
        0
    }

    companion object {
        @Synchronized fun start(context: Context) {
            if (!Python.isStarted()) Python.start(AndroidPlatform(context.applicationContext))
        }

        fun mix(
            context: Context, work: File, breeze: Boolean, priority: String, ready: (Long) -> Unit,
            complete: (Long) -> Unit, cue: (Long) -> Unit, update: (Int, Int) -> Unit
        ): JSONObject {
            start(context)
            val module = Python.getInstance().getModule("mobile")
            return Engine(context, update).use {
                it.onReady = ready
                it.onComplete = complete
                it.onCue = cue
                JSONObject(module.callAttr("mix", work.absolutePath, it, breeze, priority).toString())
            }
        }
    }
}

private fun decodePcm(path: String, tail: Boolean, seconds: Int, tick: () -> Unit): Int {
    val extractor = MediaExtractor()
    var decoder: MediaCodec? = null
    try {
        extractor.setDataSource(path)
        val index = (0 until extractor.trackCount).firstOrNull {
            extractor.getTrackFormat(it).getString(MediaFormat.KEY_MIME)?.startsWith("audio/") == true
        } ?: return 0
        val format = extractor.getTrackFormat(index)
        if (format.getInteger(MediaFormat.KEY_CHANNEL_COUNT) != 2) return -2
        var rate = format.getInteger(MediaFormat.KEY_SAMPLE_RATE)
        extractor.selectTrack(index)
        if (tail) {
            if (!format.containsKey(MediaFormat.KEY_DURATION)) return 0
            val from = format.getLong(MediaFormat.KEY_DURATION) - (seconds + 1) * 1000000L
            if (from > 0) extractor.seekTo(from, MediaExtractor.SEEK_TO_PREVIOUS_SYNC)
        }
        val codec = MediaCodec.createDecoderByType(format.getString(MediaFormat.KEY_MIME)!!)
        decoder = codec
        codec.configure(format, null, null, 0)
        codec.start()
        val info = MediaCodec.BufferInfo()
        var eos = false
        var total = 0
        var stalled = 0
        File("$path.pcm").outputStream().buffered().use { dest ->
            while (stalled++ < 500) {
                tick()
                if (!eos) {
                    val id = codec.dequeueInputBuffer(5000)
                    if (id >= 0) {
                        val size = extractor.readSampleData(codec.getInputBuffer(id)!!, 0)
                        eos = size < 0
                        codec.queueInputBuffer(id, 0, maxOf(0, size), maxOf(0L, extractor.sampleTime),
                            if (eos) MediaCodec.BUFFER_FLAG_END_OF_STREAM else 0)
                        if (!eos) extractor.advance()
                    }
                }
                val id = codec.dequeueOutputBuffer(info, 5000)
                if (id == MediaCodec.INFO_OUTPUT_FORMAT_CHANGED) {
                    val pcm = codec.outputFormat
                    if (pcm.getInteger(MediaFormat.KEY_CHANNEL_COUNT) != 2 ||
                        pcm.getInteger(MediaFormat.KEY_PCM_ENCODING, 2) != AudioFormat.ENCODING_PCM_16BIT) return 0
                    rate = pcm.getInteger(MediaFormat.KEY_SAMPLE_RATE)
                }
                if (id >= 0) {
                    stalled = 0
                    if (info.size > 0) {
                        val bytes = ByteArray(info.size)
                        codec.getOutputBuffer(id)!!.get(bytes)
                        dest.write(bytes)
                        total += bytes.size
                    }
                    codec.releaseOutputBuffer(id, false)
                    if (info.flags and MediaCodec.BUFFER_FLAG_END_OF_STREAM != 0 ||
                        (seconds > 0 && !tail && total >= rate * 4 * seconds)) return rate
                    if (seconds > 0 && total > rate * 4 * (seconds + 8)) return 0
                }
            }
        }
        return 0
    } finally {
        decoder?.release()
        extractor.release()
    }
}
