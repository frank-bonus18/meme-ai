#!/usr/bin/env bash
# 手动打 APK：aapt2 编译资源 → javac → d8 → zipalign → apksigner。
# 不需要 Gradle / AndroidX，纯 framework API，离线可编。
#
# 依赖：JDK 17（默认 /home/user/jdk17）、Android SDK（默认 /home/user/android-sdk，
#       需要 build-tools/34.0.0 与 platforms/android-34）。
# 可用环境变量覆盖：ANDROID_SDK=... JDK17_HOME=...
set -euo pipefail

HERE="$(cd "$(dirname "$0")" && pwd)"
cd "$HERE"

ANDROID_SDK="${ANDROID_SDK:-/home/user/android-sdk}"
JDK="${JDK17_HOME:-/home/user/jdk17}"
BT="$ANDROID_SDK/build-tools/34.0.0"
PLATFORM="$ANDROID_SDK/platforms/android-34/android.jar"
export PATH="$JDK/bin:$PATH"
export JAVA_HOME="$JDK"

OUT=build
rm -rf "$OUT"
mkdir -p "$OUT/gen" "$OUT/classes" "$OUT/dex"

echo "[1/6] 编译资源"
"$BT/aapt2" compile --dir res -o "$OUT/res.zip"

echo "[2/6] 链接资源 + 生成 R.java（同时把 assets/ 打进包里；gguf 不压缩）"
"$BT/aapt2" link \
  -o "$OUT/app.unsigned.apk" \
  -I "$PLATFORM" \
  --manifest AndroidManifest.xml \
  -R "$OUT/res.zip" \
  --java "$OUT/gen" \
  -A assets \
  -0 gguf \
  --auto-add-overlay

echo "[3/6] 编译 Java"
find src "$OUT/gen" -name '*.java' > "$OUT/sources.txt"
javac -nowarn -source 8 -target 8 -XDignore.symbol.file -encoding UTF-8 \
  -bootclasspath "$PLATFORM" \
  -d "$OUT/classes" @"$OUT/sources.txt"

echo "[4/6] 转 dex"
find "$OUT/classes" -name '*.class' > "$OUT/classes.txt"
"$BT/d8" --lib "$PLATFORM" --min-api 23 --output "$OUT/dex" @"$OUT/classes.txt"

echo "[5/6] 合并 dex + native 库进 APK"
cp "$OUT/app.unsigned.apk" "$OUT/app.merged.apk"
(cd "$OUT/dex" && zip -q -X ../app.merged.apk classes.dex)
if [ -f lib/arm64-v8a/libmemeai.so ]; then
  zip -q -r -X "$OUT/app.merged.apk" lib   # 里面是 lib/arm64-v8a/libmemeai.so（llama.cpp + JNI）
else
  echo "⚠️  没有 lib/arm64-v8a/libmemeai.so，App 会退回本地匹配模式（不跑真模型）"
fi
if [ ! -f assets/models/qwen-meme-v3-q4km.gguf ]; then
  echo "⚠️  没有 assets/models/qwen-meme-v3-q4km.gguf，同上"
fi

echo "[6/6] 对齐 + 签名"
"$BT/zipalign" -f -p 4 "$OUT/app.merged.apk" "$OUT/app.aligned.apk"
if [ ! -f debug.keystore ]; then
  keytool -genkeypair -keystore debug.keystore -storepass android \
    -alias androiddebugkey -keypass android -keyalg RSA -keysize 2048 \
    -validity 10000 -dname "CN=Android Debug,O=Android,C=US" >/dev/null 2>&1
fi
"$BT/apksigner" sign \
  --ks debug.keystore --ks-pass pass:android --key-pass pass:android \
  --v1-signing-enabled true --v2-signing-enabled true \
  --out memeai.apk "$OUT/app.aligned.apk"

"$BT/apksigner" verify --print-certs memeai.apk | head -2
echo "✅ 产物：$HERE/memeai.apk （$(du -h memeai.apk | cut -f1)）"