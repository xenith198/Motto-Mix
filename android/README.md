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

## Local audio and folders

Tap a cover to choose a track. The device audio list requests music and audio access on Android 13 or later and read access to external storage on Android 10 to 12. You can instead grant read access to a folder or open one file with the system picker.

The demo uses the Mochi iOS theme and follows the system light or dark appearance. It remembers authorized folders. Open a folder to see its immediate subfolders and files. Tap any parent in the path to return there, or go back one level at a time. Searching includes subfolders and shows the path for each match. Show all files also lists items the system does not recognize as music. Removing a folder revokes its grant and leaves the original files intact. Recent picks are limited to 24 entries. Android restrictions still apply to private directories and protected caches.

## Preview a mix

Select two stereo tracks at least 45 seconds long. Tap **播放并分析** to start playback and analysis. The model searches the second half of the first track and the first half of the second track for compatible phrases. The timeline marks the cue as soon as the model selects it. You can jump to the cue once the mix is ready. Exported clips go to `Music/Motto-Mix`.

Before playback, choose **末尾优先** (prefer later exits, the default) or **最佳切点优先** (best musical fit anywhere in the two search windows). To compare priorities, pause playback, change the selection and start analysis again. Changing the priority clears the current preview.

The demo uses stereo signal processing by default. The public APK includes the Breeze switch and ships without weights. If you have a licensed copy of `mss-model.onnx`, turn on the switch and select it. The demo checks compatibility before saving a copy in private app storage. You can turn the switch off to return to stereo analysis. For a local build, you can also place authorized weights at `android/app/src/main/assets/mss-model.onnx` before building.

Each analysis decodes both songs and computes beats, vocal activity, harmony and cue candidates again. Reselecting the same file clears the current result. Tap **重新分析** to restart playback from the beginning and analyze the same pair again. Pausing and seeking keep the current playback session intact.

Only separated backing audio can be reused across jobs. The demo matches the exact audio samples and separation engine. Swapping tracks can require separating a different half. The 512 MiB backing cache evicts the least recently used entries first. On startup, the demo removes older caches of decoded songs, analysis and pair results. Playback files are temporary. Exported clips are unaffected.

The supported file has SHA-256 digest `b21bff58ac453a3b7716828938aab135281bedf206627d422762f46a6cd9e87a`.

## Mix reports

After analysis, open the report to see the source ranges, available beat estimates, selection counts and suggestions. You can save the report as a local text file. Each rejected candidate contributes only its first rejection reason. If file, beat or style checks stop the search, the report omits later checks. Both cue priorities use the same eligibility rules.

## Release build

The current version is `0.1.1` and the application ID is `com.skyline.mottomix`. After you select the tracks, the demo displays both album covers at the top and highlights the current track during playback.

Run `bash prepare.sh` followed by `./gradlew :app:assembleRelease`. Sign the unsigned APK in `app/build/outputs/apk/release/` with your release key. Review the [license terms](../README.md#license) before distributing the APK.
