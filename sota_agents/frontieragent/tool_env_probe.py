"""Record what the model's python3 can import inside the sandbox. Makes no model call.

    <tool venv>/bin/python3 tool_env_probe.py <out.json>

run.sh runs this with the interpreter of the tool overlay environment, the same binary FrontierAgent
puts first on the PATH of every model-written command, so the record shows what the agent's
`read_file` tool and the model's own shell commands see. Exit status 1 when pypdf or requests is
missing or differs from the versions FrontierAgent's uv.lock pins; run.sh then stops, because a run
without that stack measures a deployment gap (PDF reading fails) rather than the agent.
"""
import json, os, shutil, sys, sysconfig

OUT = sys.argv[1]
PINS = {"pypdf": "6.16.2", "requests": "2.34.2"}   # FrontierAgent uv.lock, --extra document-readers
rep = {
    "what": "the model's python3 inside this sandbox == upstream's /opt/tool-venv overlay, one directory over",
    "written_by": "sota_agents/frontieragent: prepare.sh builds the overlay, run.sh runs this probe",
    "FRONTIER_AGENT_TOOL_VENV": os.environ.get("FRONTIER_AGENT_TOOL_VENV", "(unset)"),
    "sys.executable": sys.executable,
    "sys.version": sys.version.split()[0],
    "purelib": sysconfig.get_paths()["purelib"],
}
try:
    rep["pyvenv_cfg"] = open(os.path.join(sys.prefix, "pyvenv.cfg"), encoding="utf-8").read().splitlines()
except OSError as exc:
    rep["pyvenv_cfg"] = f"unreadable: {exc}"
mods = {}
for name in ("pypdf", "requests", "docx", "pptx", "openpyxl", "numpy", "pandas", "fitz"):
    try:
        m = __import__(name)
        mods[name] = {"version": getattr(m, "__version__", "(no __version__)"),
                      "file": getattr(m, "__file__", None)}
    except Exception as exc:
        mods[name] = {"import_error": f"{type(exc).__name__}: {exc}"}
rep["imports"] = mods
rep["binaries_on_this_shells_PATH"] = {b: shutil.which(b)
                                       for b in ("python3", "pip", "pdftotext", "curl", "soffice", "bwrap")}
rep["upstream_pins_from_uv_lock"] = PINS
missing = [n for n, p in PINS.items() if mods[n].get("version") != p]
rep["matches_upstream_pins"] = not missing
rep["read_this_as"] = (
    "Upstream's Dockerfile bakes /opt/venv with --extra document-readers and bridges it into the "
    "tool user's writable overlay venv with a .pth; _build_tool_env() puts that overlay first on "
    "the model's PATH and read_file pipes its reader into that python3. The sandbox here runs a "
    "bare python:3.12-slim image, so prepare.sh rebuilds the same overlay per sandbox and "
    "run.sh points FRONTIER_AGENT_TOOL_VENV at it. A run directory without this file had no pypdf: "
    "read_file fails on PDFs and the agent installs a package mid-task. Costs and trajectories of "
    "such a run are not comparable to runs that carry this file.")
tmp = OUT + ".tmp"
with open(tmp, "w", encoding="utf-8") as fh:
    json.dump(rep, fh, indent=1)
os.replace(tmp, OUT)
print("[toolvenv] model python3 = %s | pypdf=%s requests=%s | uv.lock pins %s -> %s | %s" % (
    sys.executable,
    mods["pypdf"].get("version") or mods["pypdf"].get("import_error"),
    mods["requests"].get("version") or mods["requests"].get("import_error"),
    json.dumps(PINS), "MATCH" if not missing else "MISMATCH " + ",".join(missing), OUT))
sys.exit(0 if not missing else 1)
