#!/usr/bin/env bash
set -euo pipefail

repo=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
mkdir -p -- "${1:?give a data directory outside the repository}"
data=$(cd "$1" && pwd)
case "$data/" in
    "$repo/"*) printf '%s\n' 'Training data belongs outside the repository' >&2; exit 1;;
esac

cp "$repo/src/ocr_training/screen.html" "$data/screen.html"
sed 's/\["JetBrainsMono Nerd Font", "Liberation Mono", "Adwaita Sans"\]/["Nimbus Roman", "C059", "Noto Serif"]/' "$data/screen.html" > "$data/serif-train.html"
sed 's/\["JetBrainsMono Nerd Font", "Liberation Mono", "Adwaita Sans"\]/["Nimbus Roman"]/' "$data/screen.html" > "$data/serif-seen.html"
sed 's/\["JetBrainsMono Nerd Font", "Liberation Mono", "Adwaita Sans"\]/["Liberation Serif"]/' "$data/screen.html" > "$data/holdout.html"

capture() {
    local page=$1 seed=$2 target=$3
    if [[ ! -f "$target/manifest.json" ]]; then
        if [[ -n ${training_fonts:-} && $target != "$data"/font-eval/* ]]; then
            FONTCONFIG_FILE="$training_fonts" bun "$repo/scripts/capture.ts" "$page" "$seed" "$target"
        else
            bun "$repo/scripts/capture.ts" "$page" "$seed" "$target"
        fi
    fi
}

if [[ ${2:-} == scale ]]; then
    training_fonts=$data/training-fonts.conf
    cat > "$training_fonts" <<'EOF'
<fontconfig>
  <include>/etc/fonts/fonts.conf</include>
  <selectfont><rejectfont><pattern>
    <patelt name="family"><string>Liberation Serif</string></patelt>
  </pattern></rejectfont></selectfont>
</fontconfig>
EOF
    export repo data training_fonts
    export -f capture
    {
        for seed in {3101..3140}; do
            while read -r template page; do
                capture_seed=$seed
                if [[ $template == refuse-test-reruns* ]]; then
                    capture_seed=$((seed + 100))
                fi
                printf '%s\0' "$repo/tests/web/pages/$page.html" "$capture_seed" "$data/train-captures/$template-$capture_seed"
            done < "$repo/src/ocr_training/scale-pages.txt"
        done
        for seed in {4101..4148}; do
            printf '%s\0' "$data/screen.html" "$seed" "$data/synthetic/diff-$seed"
        done
        for seed in 1 2; do
            for template in sticky-table review-diff progress-article refuse-chat-branches; do
                page=$template
                if [[ $template == refuse-chat-branches ]]; then
                    page=chat-transcript-b
                fi
                printf '%s\0' "$repo/tests/web/pages/$page.html" "$seed" "$data/validation/$template-$seed"
            done
        done
    } | xargs -0 -r -P "${3:?give the number of parallel captures}" -n 3 bash -c 'capture "$@"' capture
else
    for template in chat-transcript sticky-table review-diff long-form test-run; do
        for seed in 11 12 13 14; do
            capture "$repo/tests/web/pages/$template.html" "$seed" "$data/train-captures/$template-$seed"
        done
    done
fi

for seed in 17 23 29 71 125 189 245 311 503 691 1031 1279 18 24 30 72 126 190 246 312 504 692 1032 1280; do
    capture "$data/screen.html" "$seed" "$data/synthetic/screen-$seed"
done
for seed in 219 220 321 322 525 526 729 730 1125 1126 1515 1516; do
    capture "$data/serif-train.html" "$seed" "$data/synthetic/serif-train-$seed"
done
for seed in 385 386 973 974 2013 2951; do
    capture "$data/serif-seen.html" "$seed" "$data/font-seen/serif-$seed"
    capture "$data/holdout.html" "$seed" "$data/font-eval/serif-$seed"
done
