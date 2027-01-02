#!/bin/sh
# Makes one short clip of every voice, which the app plays without having the model.
# usage: make-samples.sh MODELS CHECKOUT
#   MODELS is the folder with the models, CHECKOUT the root of a checkout with the library's code.
set -eu
[ $# = 2 ] || { echo "usage: make-samples.sh MODELS CHECKOUT" >&2; exit 1; }

sentence="This is how I sound when I read your text aloud."
models=$(cd "$1" && pwd)
code=$(cd "$2" && pwd)
samples="$(cd "$(dirname "$0")" && pwd)/app/src/main/assets/samples"
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT

cd "$code"
# chatterbox_probe is only built with "probes".
cargo build --release --features chatterbox,probes --bins
bin="${CARGO_TARGET_DIR:-target}/release"

encode() { # MODEL voice
    mkdir -p "$samples/$1"
    afconvert -f m4af -d aac -b 64000 "$work/out.wav" "$samples/$1/$2.m4a"
}

say() { # MODEL file voice...
    folder=$1 model=$2
    shift 2
    for voice; do
        "$bin/bokbok-say" "$models/$model" "$sentence" "$work/out.wav" --voice "$voice"
        encode "$folder" "$voice"
    done
}

say PICO pico eleanor edith otis frank
say NANO nano eleanor martha serena iris grace edith otis vincent max danny
say MINI mini eleanor martha serena iris grace edith diana otis vincent max danny
say KOKORO kokoro \
    af_heart af_alloy af_aoede af_bella af_jessica af_kore af_nicole af_nova af_river af_sarah af_sky \
    am_adam am_echo am_eric am_fenrir am_liam am_michael am_onyx am_puck am_santa \
    bf_alice bf_emma bf_isabella bf_lily bm_daniel bm_fable bm_george bm_lewis
"$bin/chatterbox_probe" "$models/chatterbox_nano" "$sentence" "$work/out.wav" --voice original --method balanced --watermark
encode CHATTERBOX original
"$bin/chatterbox_probe" "$models/chatterbox_turbo" "$sentence" "$work/out.wav" --voice original --method balanced --watermark
encode TURBO original
