set -euo pipefail
cd android
trap 'adb logcat -d | grep -E "AndroidRuntime|python.stderr|PyException|TestRunner|FATAL|Chaquopy" | tail -100 || true' EXIT
adb install app/build/outputs/apk/debug/*.apk
adb install app/build/outputs/apk/androidTest/debug/*.apk
adb shell am start -W -n com.skyline.mottomix/.MainActivity
sleep 6
adb shell uiautomator dump /sdcard/auto.xml
adb shell cat /sdcard/auto.xml >ui.xml
grep -q '选择歌曲' ui.xml
adb shell am instrument -w com.skyline.mottomix.test/androidx.test.runner.AndroidJUnitRunner | tee result.txt
grep -q 'OK (1 test)' result.txt
