# Motto-Mix Android Demo

[English](README.md) | 简体中文

这个 APK 演示如何在播放前曲时调用 [Motto-Mix 混音模型](../README.zh-CN.md)，显示切入点并跳转试听。接入自己的播放器时，可复用模型和时间轴逻辑。

## 构建

Demo 面向 Android 10 及以上的 ARM64 设备。构建环境为 x86_64 Linux，需要 JDK 17、Python 3.10、Android SDK 36 和 Android NDK。将 `ANDROID_HOME` 和 `ANDROID_NDK_HOME` 分别指向 SDK 和 NDK 的安装目录。

在仓库根目录执行以下命令。

```sh
cd android
bash prepare.sh
./gradlew :app:assembleDebug
```

安装包位于 `android/app/build/outputs/apk/debug/app-debug.apk`。修改仓库根目录的模型代码后，请重新运行 `bash prepare.sh` 将源码复制到构建目录。

## 试听

选择两首至少 45 秒的立体声歌曲，点击播放并分析。模型会在前曲后半段和后曲前半段寻找合适的乐句。切入点会先出现在进度条上，缓存就绪后可一键跳转。导出的混音片段保存在 `Music/Motto-Mix`。

默认使用立体声分析。公开版 APK 保留 Breeze 人声分离开关，权重需要自行提供。首次开启时，选择已获授权的 `mss-model.onnx`。Demo 会核对文件并保存到应用私有目录。关闭开关即可恢复立体声分析。本地构建时也可事先将已获授权的权重放入 `android/app/src/main/assets/mss-model.onnx`。

支持的模型文件 SHA-256 为 `b21bff58ac453a3b7716828938aab135281bedf206627d422762f46a6cd9e87a`。

## Release 构建

当前版本为 `0.1.0-Preview`，应用 ID 为 `com.skyline.mottomix`。选歌后，顶部并排显示前曲和后曲的专辑封面，播放时标出当前曲目。

运行 `bash prepare.sh` 后执行 `./gradlew :app:assembleRelease`。在 `app/build/outputs/apk/release/` 下取得未签名 APK，用自己的发布密钥签名。默认构建只包含立体声分析所需的模型源码。分发前请阅读[许可说明](../README.zh-CN.md#许可证)。
