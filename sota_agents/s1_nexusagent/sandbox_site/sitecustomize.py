"""S1-NexusAgent's tool layer inside the agent-infra sandbox (part of this recipe; not upstream).

Mounted read-only at /opt/s1-site/boot. The container's PYTHONPATH names ONLY this directory (run.sh sets it).

WHY NOT PYTHONPATH=/opt/s1:/opt/s1-site/py310 DIRECTLY. The container environment reaches every
Python process in the image: supervisord and the Jupyter kernel the agent's executor uses run on
/usr/bin/python3.10, but python-server (the sandbox API, via python_srv_wrapper.sh, which appends the
container PYTHONPATH) and jupyter-lab run on /opt/python3.12. The packages in /opt/s1-site/py310 are
cp310 builds (pip --target inside a container of the same image). Put on a 3.12 process's path they
would shadow its own pydantic, pyzmq and the rest with modules it cannot load, taking down the
sandbox API.

So this file adds the agent's package root (/opt/s1, which holds only workflow/) and the py310 site
directory in one case only: CPython 3.10, not running as root. That covers the kernel (gem) and
gem's shell `python3`. The entries go immediately before the interpreter's own site-packages, as a
site directory would, so stdlib is never shadowed and the tool layer's versions win over the image's.
The kernel's own stack (ipykernel, traitlets, tornado, pyzmq, ...) is pinned to the image's versions
when the layer is built, so the kernel runs the same code either way. Every process then chains to
the image's own sitecustomize (Ubuntu's apport hook), which this file would otherwise shadow.
"""
import os as _os
import sys as _sys

_S1_ROOT = "/opt/s1"
_S1_SITE = "/opt/s1-site/py%d%d" % _sys.version_info[:2]


def _s1_add_paths():
    if _sys.version_info[:2] != (3, 10) or _os.getuid() == 0:
        return
    if not (_os.path.isdir(_S1_SITE) and _os.path.isdir(_os.path.join(_S1_ROOT, "workflow"))):
        return
    import site
    before = list(_sys.path)
    site.addsitedir(_S1_SITE)                     # appends the dir and any .pth entries
    added = [p for p in _sys.path if p not in before]
    rest = [p for p in before if p != _S1_ROOT]
    pos = next((i for i, p in enumerate(rest) if p.rstrip("/").endswith(("site-packages", "dist-packages"))), len(rest))
    _sys.path[:] = rest[:pos] + [_S1_ROOT] + added + rest[pos:]


def _chain_image_sitecustomize():
    import importlib.machinery
    import importlib.util
    here = _os.path.dirname(_os.path.abspath(__file__))
    path = [p for p in _sys.path if _os.path.abspath(p or ".") != here]
    spec = importlib.machinery.PathFinder.find_spec("sitecustomize", path)
    if spec is None or not spec.origin or _os.path.abspath(spec.origin) == _os.path.abspath(__file__):
        return
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)


for _step in (_s1_add_paths, _chain_image_sitecustomize):
    try:
        _step()
    except Exception as _exc:  # never break interpreter start-up
        try:
            _sys.stderr.write("s1 sitecustomize: %s failed: %r\n" % (_step.__name__, _exc))
        except Exception:
            pass
