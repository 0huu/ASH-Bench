import os
import glob
import urllib.request
import time

print("=== OS Release ===")
if os.path.exists("/etc/os-release"):
    with open("/etc/os-release") as f:
        print(f.read().strip())

print("\n=== Existing Conda / Python / Compilers in /opt or /usr ===")
for pat in ["/opt/*/bin/conda", "/opt/*/bin/mamba", "/opt/*/bin/micromamba", "/root/*/bin/conda", "/usr/local/bin/*"]:
    matches = glob.glob(pat)
    if matches:
        print(pat, "->", matches[:10])

print("\n=== Env Proxy Vars ===")
for k, v in os.environ.items():
    if "proxy" in k.lower() or "mirror" in k.lower() or "conda" in k.lower() or "pip" in k.lower():
        print(f"{k}={v}")

print("\n=== Connectivity & Latency Probe ===")
urls = [
    ("tuna_conda", "https://mirrors.tuna.tsinghua.edu.cn/anaconda/cloud/conda-forge/linux-64/repodata.json.zst"),
    ("conda_forge", "https://conda.anaconda.org/conda-forge/linux-64/repodata.json.zst"),
    ("tuna_pypi", "https://pypi.tuna.tsinghua.edu.cn/simple/numpy/"),
    ("pypi_org", "https://pypi.org/simple/librelane/"),
    ("github", "https://github.com/YosysHQ/picorv32/raw/main/picorv32.v"),
    ("micro_mamba", "https://micro.mamba.pm/api/micromamba/linux-64/latest"),
]
for name, u in urls:
    t0 = time.time()
    try:
        req = urllib.request.Request(u, method="HEAD", headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=6) as resp:
            dt = time.time() - t0
            print(f"  [OK] {name}: status={resp.status} in {dt:.2f}s")
    except Exception as e:
        dt = time.time() - t0
        print(f"  [ERR] {name}: {type(e).__name__}: {e} ({dt:.2f}s)")
