#!/usr/bin/env bash
set -euo pipefail

cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."

download() {
    local url=$1 path=$2
    if [[ -s "$path" ]]; then
        printf 'Already downloaded: %s\n' "$path"
        return
    fi
    mkdir -p -- "$(dirname -- "$path")"
    curl --fail --location --retry 3 --continue-at - --output "$path.part" "$url"
    mv -- "$path.part" "$path"
}

data_dir=${2:-data}
case ${1:-freihand} in
    freihand)
        download 'https://lmb.informatik.uni-freiburg.de/data/freihand/FreiHAND_pub_v2_eval.zip' \
            "$data_dir/FreiHAND_pub_v2_eval.zip"
        ;;
    wholebody)
        download 'https://s3.amazonaws.com/images.cocodataset.org/zips/val2017.zip' \
            "$data_dir/val2017.zip"
        download 'https://drive.usercontent.google.com/download?id=1N6VgwKnj8DeyGXCvp1eYgNbRmw6jdfrb&export=download&confirm=t' \
            "$data_dir/coco_wholebody_val_v1.0.json"
        ;;
    *)
        printf 'Usage: bash scripts/download_eval_data.sh [freihand|wholebody] [data_dir]\n' >&2
        exit 2
        ;;
esac
