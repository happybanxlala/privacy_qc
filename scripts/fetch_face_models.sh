#!/bin/sh
set -eu

PROJECT_ROOT=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
MODEL_DIR=${PRIVACY_QC_MODEL_DIR:-"$PROJECT_ROOT/.local/models"}

fetch_model() {
    filename=$1
    expected_sha256=$2
    url=$3
    destination="$MODEL_DIR/$filename"

    if [ -f "$destination" ]; then
        actual_sha256=$(shasum -a 256 "$destination" | awk '{print $1}')
        if [ "$actual_sha256" = "$expected_sha256" ]; then
            printf '%s\n' "$filename already exists with the reviewed checksum"
            return
        fi
        printf '%s\n' "$filename exists but its checksum is not approved" >&2
        exit 1
    fi

    temporary="$destination.part"
    curl -L --fail --proto '=https' --tlsv1.2 -o "$temporary" "$url"
    actual_sha256=$(shasum -a 256 "$temporary" | awk '{print $1}')
    if [ "$actual_sha256" != "$expected_sha256" ]; then
        printf '%s\n' "$filename checksum mismatch" >&2
        exit 1
    fi
    mv "$temporary" "$destination"
    printf '%s\n' "Fetched reviewed model: $destination"
}

mkdir -p "$MODEL_DIR"

fetch_model \
    face_detection_yunet_2023mar.onnx \
    8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4 \
    https://media.githubusercontent.com/media/opencv/opencv_zoo/4.10.0/models/face_detection_yunet/face_detection_yunet_2023mar.onnx

fetch_model \
    face_recognition_sface_2021dec.onnx \
    0ba9fbfa01b5270c96627c4ef784da859931e02f04419c829e83484087c34e79 \
    https://media.githubusercontent.com/media/opencv/opencv_zoo/4.10.0/models/face_recognition_sface/face_recognition_sface_2021dec.onnx
