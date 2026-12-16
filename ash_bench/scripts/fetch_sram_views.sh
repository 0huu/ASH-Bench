#!/usr/bin/env bash
set -euo pipefail
# Real upstream OpenRAM views. This revision supplies TT only for this macro;
# prechecks may run, but full signoff must still reject absent SS/FF views.
ASH_WS="${ASH_WS:-/mnt/data/liumiaojin/ash_bench_workspace}"
revision=965df150c754fe2b3f93a0bd1f9883eb114279b2
repo="${ASH_WS}/pdk/sram_macros"
macro=sky130_sram_1kbyte_1rw1r_32x256_8
if [ ! -d "${repo}/.git" ]; then
    mkdir -p "$(dirname "${repo}")"
    git clone --filter=blob:none --no-checkout https://github.com/VLSIDA/sky130_sram_macros.git "${repo}"
elif [ -n "$(git -C "${repo}" status --porcelain)" ]; then
    echo "SRAM checkout has local changes; preserve them and resolve before fetching." >&2
    exit 1
fi
git -C "${repo}" cat-file -e "${revision}^{commit}" || git -C "${repo}" fetch --depth 1 origin "${revision}"
git -C "${repo}" sparse-checkout set "${macro}"
git -C "${repo}" checkout --detach "${revision}"
for ext in lef gds sp v; do test -s "${repo}/${macro}/${macro}.${ext}"; done
test -s "${repo}/${macro}/${macro}_TT_1p8V_25C.lib"
printf '%s\n' "SRAM_TT_VIEWS_READY ${revision}; SS/FF signoff corners still required."
