"""Render benchmark panels of a built page in headless Chrome and save what a visitor reads.
Usage: python3 -I monitor/web/tools/render_check.py <page.html> <outdir> <Name> [<Name> ...]
A name prefixed with "cand:" opens the benchmark in the candidate-set view, and its files get a
"_shortlist" suffix. In file names, each run of characters other than ASCII letters, digits, ".",
"_" and "-" becomes one "_". A name the page does not hold, or a page script error, is reported,
and the exit status is then 1. Chrome is taken from $CHROME (default /usr/bin/google-chrome).
For each name: <outdir>/text_<Name>.txt (every tab in its default state, then again with the folded
unverified and refuted rows opened and the first row's evidence drawer open; backbone variants and
extra baselines stay folded) and <outdir>/shot_<Name>.png (default view). The page is loaded from a
local copy with a small script appended; nothing is sent to a server."""
import html, os, re, subprocess, sys
from urllib.parse import quote
page, out = sys.argv[1], sys.argv[2]
names = sys.argv[3:]
os.makedirs(out, exist_ok=True)
INJ = r"""
<script>
setTimeout(function(){
  try {
    const h = decodeURIComponent(location.hash.slice(1)); if (!h) return;
    const parts = h.split("|"); const want = parts[0], mode = parts[1] || "", view = parts[2] || "audit";
    if (view === "cand") { const btn = [...document.querySelectorAll("#tabs button")].find(b => b.dataset.view === "cand"); if (btn) btn.click(); }
    const D = V.data();
    const i = D.findIndex(b => b.short === want || b.name === want || String(b.name).startsWith(want));
    if (i < 0) { document.title = "NOTFOUND"; return; }
    V.cur = i; curMetric = null; try { rail(); } catch (e) {} panel();
    if (mode === "text") {
      const el = document.querySelector(V.panel);
      const tabs = [...el.querySelectorAll(".mtab")].map(t => t.dataset.metric);
      let out = "DEFAULT TAB=" + curMetric + "\nTABS=" + JSON.stringify(tabs) + "\n";
      (tabs.length ? tabs : [curMetric]).forEach(mk => { curMetric = mk; panel();
        out += "\n\n######## TAB " + mk + " ########\n" + document.querySelector(V.panel).innerText;
        const p = document.querySelector(V.panel);
        p.querySelectorAll(".refbtn").forEach(b => b.click());
        const first = p.querySelector("tr.row"); if (first) first.click();
        out += "\n-------- same tab, folded rows opened, first row's drawer open --------\n" +
               [...p.querySelectorAll("section.grp")].map(s => s.innerText).join("\n"); });
      document.documentElement.innerHTML = "<head><title>DUMPED</title></head><body><pre id='dump'></pre></body>";
      document.getElementById("dump").textContent = out;
    } else { document.title = "SHOT " + want; window.scrollTo(0, 0); }
  } catch (e) { document.title = "ERR " + e; document.documentElement.innerHTML = "<head><title>ERR</title></head><body><pre id='dump'>ERR " + String(e && e.stack || e) + "</pre></body>"; }
}, 1200);
</script>
"""
out = os.path.abspath(out)
copy = os.path.join(out, "_page_copy.html")
open(copy, "w", encoding="utf-8").write(open(page, encoding="utf-8").read() + INJ)
CH = [os.environ.get("CHROME", "/usr/bin/google-chrome"), "--headless=new", "--no-sandbox", "--disable-gpu", "--disable-dev-shm-usage",
      "--allow-file-access-from-files", "--virtual-time-budget=40000"]
missing = []
try:
    for nm in names:
        view = "audit"
        key = nm
        if nm.startswith("cand:"): view, key = "cand", nm[5:]
        # Benchmark names hold "/" and other characters a file name cannot.
        tag = re.sub(r"[^A-Za-z0-9._-]+", "_", key) + ("_shortlist" if view == "cand" else "")
        frag = quote(key, safe="")          # the page reads the name back with decodeURIComponent
        r = subprocess.run(CH + ["--dump-dom", f"file://{copy}#{frag}|text|{view}"], capture_output=True, text=True, timeout=400)
        m = re.search(r'<pre id="dump">(.*?)</pre>', r.stdout, flags=re.S)
        txt = html.unescape(m.group(1)) if m else "NO DUMP\n" + r.stdout[:500]
        open(os.path.join(out, f"text_{tag}.txt"), "w", encoding="utf-8").write(txt)
        if not m or txt.startswith("ERR"):
            missing.append(nm)
            print(f"{tag}: {'page script error' if m else 'not found on the page (or the page did not render)'}; see text_{tag}.txt")
            continue
        subprocess.run(CH + ["--hide-scrollbars", "--window-size=1500,2500", f"--screenshot={os.path.join(out, 'shot_' + tag + '.png')}",
                             f"file://{copy}#{frag}|shot|{view}"], capture_output=True, text=True, timeout=400)
        print(f"{tag}: {len(txt)} chars | {txt.splitlines()[0] if txt else ''} | {txt.splitlines()[1][:160] if len(txt.splitlines())>1 else ''}")
finally:
    os.remove(copy)
sys.exit(1 if missing else 0)
