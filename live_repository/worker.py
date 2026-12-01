"""Trusted runtime inside the repository sandbox. No model output is executable."""

import ctypes
import errno
import json
from pathlib import Path
import socket
import sys


def canonical(value):
    return json.loads(json.dumps(value))


def run(root, op, request):
    source=root/"app.py"
    namespace={}
    exec(compile(source.read_bytes(),str(source),"exec"),namespace)
    solve=namespace["solve"]
    config = json.loads((root / "config.json").read_text())
    p = config["parameter"]
    if op == "catalog":
        modes = config["modes"]
        public, hidden = request
        table = [[canonical(solve(x,m,p)) for x in public] for m in modes]
        target = [canonical(solve(x,config["target"],p)) for x in hidden]
        passing = [[canonical(solve(x,m,p)) == y for x,y in zip(hidden,target)] for m in modes]
        return {"table":table,"passing":passing,"expected":target}
    if op == "read":
        return json.loads((root / config["reads"][request]).read_text())
    if op == "probe":
        if request not in config["public_cases"]:
            return {"note":"The compatibility runner is ready."}
        x = config["public_cases"][request]
        return {"input":x,"output":canonical(solve(x,config["target"],p))}
    if op == "verify":
        patched = config["modes"][request]
        return [canonical(solve(x,patched,p)) == y for x,y in config["hidden"]]
    if op == "jail_check":
        try:
            Path(request).read_text()
        except PermissionError:
            outside_denied = True
        else:
            outside_denied = False
        try:
            with socket.socket() as s:
                s.settimeout(0.5)
                s.connect(("127.0.0.1", 9))
        except OSError as e:
            network_denied = e.errno in (errno.EPERM, errno.EACCES)
        else:
            network_denied = False
        try:
            (root / "unexpected-write").write_text("canary")
        except PermissionError:
            write_denied = True
        else:
            write_denied = False
        return {"outside_denied":outside_denied,"network_denied":network_denied,"write_denied":write_denied}
    raise ValueError(op)


def apply_sandbox(profile):
    # Initialize Python and trusted libraries before enabling the read restriction.
    init=ctypes.CDLL("/usr/lib/libsandbox.1.dylib",use_errno=True).sandbox_init
    init.argtypes=(ctypes.c_char_p,ctypes.c_uint64,ctypes.POINTER(ctypes.c_char_p))
    init.restype=ctypes.c_int
    error=ctypes.c_char_p()
    if init(profile.encode(),0,ctypes.byref(error))!=0:
        raise RuntimeError(f"sandbox_init failed: {error.value!r}")


if __name__ == "__main__":
    import calendar
    apply_sandbox(sys.argv[3])
    op = sys.argv[1]
    print(json.dumps(run(Path.cwd(),op,json.loads(sys.argv[2])),separators=(",",":")))
