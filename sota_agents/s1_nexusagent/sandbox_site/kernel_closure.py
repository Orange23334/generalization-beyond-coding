import importlib.metadata as md, re
seen, stack = {}, ["ipykernel"]
while stack:
    n = stack.pop(); k = re.sub(r"[-_.]+", "-", n).lower()
    if k in seen: continue
    try: d = md.distribution(n)
    except md.PackageNotFoundError: continue
    seen[k] = d
    for r in d.requires or []:
        if "extra ==" in r: continue
        stack.append(re.match(r"[A-Za-z0-9_.\-]+", r).group(0))
for k in sorted(seen):
    if k in ("pip", "setuptools", "wheel"): continue
    print(f"{seen[k].metadata['Name']}=={seen[k].version}")
