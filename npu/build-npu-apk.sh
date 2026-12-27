#!/bin/bash
# Builds the debug APK with Whisper on the Qualcomm Hexagon NPU, see README.md.
# Not part of the regular builds: the QNN libraries are Qualcomm's, closed source.
#
#   ONNX Runtime   com.microsoft.onnxruntime:onnxruntime-android-qnn
#   QNN            com.qualcomm.qti:qnn-runtime, only what Hexagon v73 needs.
#                  The graph compiler (libQnnHtpPrepare.so, 85 MB) is left out,
#                  because the models are compiled already.
#
# Needs what the regular build needs. Downloads go to $WORK (/tmp/voice-input-npu).
# Output: app/build/outputs/apk/fdroid/debug/app-fdroid-debug.apk
set -euo pipefail

cd "$(dirname "$0")/.."
WORK=${WORK:-/tmp/voice-input-npu}
MAVEN=https://repo1.maven.org/maven2
ORT_VERSION=1.29.0
QNN_VERSION=2.50.0
ORT_SHA256=cc4cfd72a47703aee65d8e6ce7448fa7488e3fff6556f9d6d354ec1687347cfd
QNN_SHA256=b507656e4031d8aa6a7ab0fecf725b941096737ad7440ad7ea288f7c9cc9d743
QNN_LIBS="libQnnHtp.so libQnnHtpV73Stub.so libQnnHtpV73Skel.so libQnnSystem.so"

fetch() {  # fetch <path> <sha256> <file>
    [ -e "$3" ] || curl -sSfL "$MAVEN/$1" -o "$3"
    echo "$2  $3" | shasum -a 256 -c - >/dev/null
}

mkdir -p "$WORK/ort" "$WORK/jniLibs/arm64-v8a"
fetch "com/microsoft/onnxruntime/onnxruntime-android-qnn/$ORT_VERSION/onnxruntime-android-qnn-$ORT_VERSION.aar" \
    "$ORT_SHA256" "$WORK/ort-$ORT_VERSION.aar"
fetch "com/qualcomm/qti/qnn-runtime/$QNN_VERSION/qnn-runtime-$QNN_VERSION.aar" "$QNN_SHA256" "$WORK/qnn-$QNN_VERSION.aar"
unzip -qo "$WORK/ort-$ORT_VERSION.aar" 'headers/*' jni/arm64-v8a/libonnxruntime.so -d "$WORK/ort"
for lib in $QNN_LIBS; do unzip -qoj "$WORK/qnn-$QNN_VERSION.aar" "jni/arm64-v8a/$lib" -d "$WORK/jniLibs/arm64-v8a"; done

./gradlew :app:assembleFdroidDebug "-Pnpu.libraries=$WORK" "$@"
ls -l app/build/outputs/apk/fdroid/debug/app-fdroid-debug.apk
