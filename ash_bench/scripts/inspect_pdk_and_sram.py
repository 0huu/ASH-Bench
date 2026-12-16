from pathlib import Path
import json, urllib.request
import lambdapdk as lp

root = Path(lp.__file__).parent
print("LambdaPDK subdirs:", [str(p.relative_to(root)) for p in sorted(root.rglob("*")) if p.is_dir()][:30])
print("LambdaPDK lefs/libs:", [str(p.relative_to(root)) for p in sorted(root.rglob("*sram*"))][:30])

# Check litex-hub packages matching sram or sky130
req = urllib.request.Request("https://api.anaconda.org/ package/litex-hub/open_pdks.sky130a".replace(" ", ""), headers={"User-Agent": "Mozilla/5.0"})
# Search anaconda for sky130_sram
s_req = urllib.request.Request("https://api.anaconda.org/search?name=sram", headers={"User-Agent": "Mozilla/5.0"})
with urllib.request.urlopen(s_req, timeout=8) as r:
    items = json.loads(r.read().decode())
    print("Anaconda sram search:", [(x["owner"], x["name"]) for x in items[:20]])
