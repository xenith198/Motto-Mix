# Motto-Mix Android Demo

English | [简体中文](README.zh-CN.md)

This APK demonstrates how to run the [Motto-Mix automatic mixing model](../README.md) while the first track plays, mark the mix cue on the timeline, and jump to it for a preview. You can reuse the model and timeline logic in your own player.

## Build

The demo targets ARM64 devices running Android 10 or later. Build on x86_64 Linux with JDK 17, Python 3.10, Android SDK 36, and the Android NDK. Set `ANDROID_HOME` and `ANDROID_NDK_HOME` to the corresponding installation directories.

Run these commands from the repository root.

```sh
cd android
bash prepare.sh
./gradlew :app:assembleDebug
```

The debug APK is at `android/app/build/outputs/apk/debug/app-debug.apk`. Run `bash prepare.sh` again after editing the model in the repository root so the build includes your changes.

## Preview a mix

Select two stereo tracks at least 45 seconds long. Tap **播放并分析** to start playback and analysis. The model searches the second half of the first track and the first half of the second track for compatible phrases. The timeline marks the cue as soon as the model selects it. You can jump to the cue once the mix is ready. Exported clips go to `Music/Motto-Mix`.

The demo uses stereo signal processing by default. The public APK includes the Breeze switch and ships without weights. If you have a licensed copy of `mss-model.onnx`, turn on the switch and select it. The demo checks compatibility before saving a copy in private app storage. You can turn the switch off to return to stereo analysis. For a local build, you can also place authorized weights at `android/app/src/main/assets/mss-model.onnx` before building.

The supported file has SHA-256 digest `b21bff58ac453a3b7716828938aab135281bedf206627d422762f46a6cd9e87a`.

## Release build

The current version is `0.1.0-Preview` and the application ID is `com.skyline.mottomix`. After you select the tracks, the demo displays both album covers at the top and highlights the current track during playback.

Run `bash prepare.sh` followed by `./gradlew :app:assembleRelease`. Sign the unsigned APK in `app/build/outputs/apk/release/` with your release key. Review the [license terms](../README.md#license) before distributing the APK.
