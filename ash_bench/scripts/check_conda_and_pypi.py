import json
import urllib.request

def check_pypi(pkg):
    url = f"https://pypi.tuna.tsinghua.edu.cn/pypi/{pkg}/json"
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=8) as r:
            d = json.loads(r.read().decode())
            ver = d["info"]["version"]
            files = [f["filename"] for f in d["urls"]]
            sizes = [round(f["size"]/1e6, 2) for f in d["urls"]]
            print(f"[PyPI OK] {pkg}=={ver} files={list(zip(files[:3], sizes[:3]))}")
    except Exception as e:
        print(f"[PyPI MISS] {pkg}: {e}")

def check_anaconda_pkg(channel, pkg):
    url = f"https://api.anaconda.org/package/{channel}/{pkg}"
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=8) as r:
            d = json.loads(r.read().decode())
            linux_files = [f["attrs"].get("subdir") for f in d.get("files", []) if f.get("attrs", {}).get("subdir") in ("linux-64", "noarch")]
            print(f"[Anaconda OK] {channel}/{pkg}: latest={d.get('latest_version')} linux_builds={len(linux_files)}")
    except Exception as e:
        print(f"[Anaconda MISS] {channel}/{pkg}: {e}")

for p in ["librelane", "siliconcompiler", "lambdapdk", "ciel", "volare", "klayout"]:
    check_pypi(p)

for ch, p in [
    ("conda-forge", "yosys"),
    ("conda-forge", "verilator"),
    ("conda-forge", "iverilog"),
    ("conda-forge", "clang"),
    ("conda-forge", "lld"),
    ("conda-forge", "klayout"),
    ("conda-forge", "magic"),
    ("conda-forge", "netgen"),
    ("conda-forge", "openroad"),
    ("litex-hub", "openroad"),
    ("litex-hub", "magic"),
    ("litex-hub", "netgen"),
    ("litex-hub", "open_pdks.sky130a"),
]:
    check_anaconda_pkg(ch, p)
