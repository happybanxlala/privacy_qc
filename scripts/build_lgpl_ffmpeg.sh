#!/bin/sh
set -eu

FFMPEG_VERSION=8.1.2
FFMPEG_SHA256=464beb5e7bf0c311e68b45ae2f04e9cc2af88851abb4082231742a74d97b524c
PROJECT_ROOT=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
FFMPEG_PREFIX=${PRIVACY_QC_FFMPEG_PREFIX:-"$PROJECT_ROOT/.local/ffmpeg-$FFMPEG_VERSION"}
BUILD_ROOT=${PRIVACY_QC_BUILD_ROOT:-"$PROJECT_ROOT/.local/build"}
ARCHIVE="$BUILD_ROOT/ffmpeg-$FFMPEG_VERSION.tar.xz"
SOURCE_DIR="$BUILD_ROOT/ffmpeg-$FFMPEG_VERSION"

if [ -f "$FFMPEG_PREFIX/lib/libavcodec.62.dylib" ]; then
    printf '%s\n' "FFmpeg $FFMPEG_VERSION already exists at $FFMPEG_PREFIX"
    exit 0
fi

mkdir -p "$BUILD_ROOT"

if [ ! -f "$ARCHIVE" ]; then
    curl -L --fail --proto '=https' --tlsv1.2 \
        -o "$ARCHIVE" \
        "https://ffmpeg.org/releases/ffmpeg-$FFMPEG_VERSION.tar.xz"
fi

ACTUAL_SHA256=$(shasum -a 256 "$ARCHIVE" | awk '{print $1}')
if [ "$ACTUAL_SHA256" != "$FFMPEG_SHA256" ]; then
    printf '%s\n' "FFmpeg source checksum mismatch" >&2
    exit 1
fi

if [ ! -d "$SOURCE_DIR" ]; then
    tar -xf "$ARCHIVE" -C "$BUILD_ROOT"
fi

cd "$SOURCE_DIR"
./configure \
    --prefix="$FFMPEG_PREFIX" \
    --disable-static \
    --enable-shared \
    --disable-programs \
    --disable-doc \
    --disable-debug \
    --disable-autodetect \
    --disable-network \
    --disable-gpl \
    --disable-nonfree \
    --disable-x86asm \
    --enable-pic

make -j4
make install

printf '%s\n' "Built LGPL-only FFmpeg $FFMPEG_VERSION at $FFMPEG_PREFIX"
