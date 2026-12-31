package com.skyline.mottomix

import androidx.test.platform.app.InstrumentationRegistry
import com.chaquo.python.Python
import org.junit.Test
import org.junit.Assert.assertEquals

class Smoke {
    @Test fun bridge() {
        val context = InstrumentationRegistry.getInstrumentation().targetContext
        Engine.start(context)
        Engine(context) { _, _ -> }.use { engine ->
            val result = Python.getInstance().getModule("verify").callAttr("smoke", context.cacheDir.path, engine)
            assertEquals("passed", result.toString())
        }
    }
}
