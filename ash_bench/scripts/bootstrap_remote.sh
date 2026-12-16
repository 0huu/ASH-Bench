#!/usr/bin/env bash
set -euo pipefail

# All environment state stays under ASH_WS; preserve the original server default.
export ASH_WS="${ASH_WS:-/mnt/data/liumiaojin/ash_bench_workspace}"
export MAMBA_ROOT_PREFIX="${ASH_WS}/envs/micromamba"
export PIP_CACHE_DIR="${ASH_WS}/caches/pip"
export XDG_CACHE_HOME="${ASH_WS}/caches/xdg"
export TMPDIR="${ASH_WS}/caches/tmp"
export PDK_ROOT="${ASH_WS}/pdk"

mkdir -p "${MAMBA_ROOT_PREFIX}" "${PIP_CACHE_DIR}" "${XDG_CACHE_HOME}" "${TMPDIR}" "${PDK_ROOT}" "${ASH_WS}/datasets" "${ASH_WS}/runs" "${ASH_WS}/bin"

MICROMAMBA_BIN="${ASH_WS}/bin/micromamba"
if [ ! -x "${MICROMAMBA_BIN}" ]; then
    echo "[1/5] Downloading standalone micromamba into ${MICROMAMBA_BIN}..."
    curl -fLs https://micro.mamba.pm/api/micromamba/linux-64/latest | tar -xvj -C "${ASH_WS}/bin" --strip-components=1 bin/micromamba
    chmod +x "${MICROMAMBA_BIN}"
fi

CORE_ENV="${MAMBA_ROOT_PREFIX}/envs/ash_core"
if [ ! -x "${CORE_ENV}/bin/verilator" ]; then
    echo "[2/5] Installing ash_core (Python 3.11, Clang/LLD RISC-V, Verilator, Icarus Verilog, Yosys, Magic, KLayout)..."
    "${MICROMAMBA_BIN}" create -y -p "${CORE_ENV}" \
        -c conda-forge \
        python=3.11 \
        pip \
        numpy \
        scipy \
        clang \
        clangxx \
        lld \
        llvm-tools \
        verilator \
        iverilog \
        yosys \
        magic \
        klayout \
        make \
        cmake \
        ninja \
        tcllib
fi

PNR_ENV="${MAMBA_ROOT_PREFIX}/envs/ash_pnr"
if [ "${ASH_INSTALL_PNR:-1}" = 1 ] && [ ! -x "${PNR_ENV}/bin/openroad" ]; then
    echo "[3/5] Installing ash_pnr (OpenROAD + OpenSTA, VLSI Netgen LVS, open_pdks.sky130a)..."
    "${MICROMAMBA_BIN}" create -y -p "${PNR_ENV}" \
        -c litex-hub \
        -c conda-forge \
        openroad \
        litex-hub::netgen \
        litex-hub::open_pdks.sky130a
fi

echo "[4/5] Installing PicoRV32 & LambdaPDK helper packages via PyPI..."
"${CORE_ENV}/bin/python" -m pip install -i https://pypi.org/simple \
    pythondata-cpu-picorv32 \
    lambdapdk

echo "[5/5] Verifying installed EDA & compiler toolchain..."
for tool in python clang ld.lld llvm-objcopy verilator iverilog vvp yosys magic klayout make; do
    test -x "${CORE_ENV}/bin/${tool}" || { echo "Missing core tool: ${tool}" >&2; exit 1; }
done
if [ "${ASH_INSTALL_PNR:-1}" = 1 ]; then
    for tool in openroad netgen; do
        test -x "${PNR_ENV}/bin/${tool}" || { echo "Missing PnR tool: ${tool}" >&2; exit 1; }
    done
    test -d "${PNR_ENV}/share/pdk/sky130A"
fi
echo "  verilator : $("${CORE_ENV}/bin/verilator" --version)"
echo "  iverilog  : $("${CORE_ENV}/bin/iverilog" -V | head -n 1)"
echo "  yosys     : $("${CORE_ENV}/bin/yosys" -V)"
echo "  clang     : $("${CORE_ENV}/bin/clang" --version | head -n 1)"
echo "  magic     : $("${CORE_ENV}/bin/magic" --version)"
echo "  klayout   : $("${CORE_ENV}/bin/klayout" -v)"
if [ "${ASH_INSTALL_PNR:-1}" = 1 ]; then
echo "  openroad  : $("${PNR_ENV}/bin/openroad" -version)"
echo "  netgen    : $("${PNR_ENV}/bin/netgen" -batch quit | head -n 2 || true)"
echo "  sky130a   : $(ls -d "${PNR_ENV}/share/pdk/sky130A" 2>/dev/null || find "${PNR_ENV}" -maxdepth 4 -name "sky130A" | head -n 1)"
fi
echo "BOOTSTRAP_COMPLETED"
