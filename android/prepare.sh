#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
abi=${1:-arm64-v8a}
case "$abi" in
  arm64-v8a) arch=aarch64 ;;
  x86_64) arch=x86_64 ;;
  *) exit 1 ;;
esac
mkdir -p build app/build/engine app/build/jniLibs/"$abi"
cp ../{breeze,cue_rank,decision,dynamics,expression,foreground,melody,motto_mix,musical,phrases,pickup,planner,render,separation,spatial_dsp,stereo,stretch,sweep}.py app/build/engine/
if [ ! -e build/rubberband/single/RubberBandSingle.cpp ]; then
  mkdir -p build/rubberband
  curl -fsSL --retry 3 https://codeload.github.com/breakfastquay/rubberband/tar.gz/2be46b0dffb13273a67396c77bc9278736bb03d2 | tar xz --strip-components=1 -C build/rubberband
fi
mkdir -p app/build/mixAssets/licenses
cp ../LICENSE NOTICE GPL-3.0.txt app/build/mixAssets/licenses/
cp build/rubberband/COPYING app/build/mixAssets/licenses/RubberBand-COPYING
"$ANDROID_NDK_HOME/toolchains/llvm/prebuilt/linux-x86_64/bin/${arch}-linux-android29-clang++" \
 -std=c++17 -O3 -fPIC -shared -static-libstdc++ -Wl,-z,max-page-size=16384 -Wl,-soname,librubberband.so \
 build/rubberband/single/RubberBandSingle.cpp -o app/build/jniLibs/"$abi"/librubberband.so -llog
