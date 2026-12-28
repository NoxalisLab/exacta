"""Compatibility entry point for the Exacta HTTP server.

Looks for exacta_server.py next to this file first, then at the path given by
QE_EXACTA_SERVER (a file, or a directory that contains exacta_server.py).
"""
import importlib.util
import os
import sys


def _load_main():
    if __package__:
        from .exacta_server import main
        return main
    here = os.path.dirname(os.path.abspath(__file__))
    tried = [os.path.join(here, "exacta_server.py")]
    extra = os.environ.get("QE_EXACTA_SERVER")
    if extra:
        tried.append(os.path.join(extra, "exacta_server.py") if os.path.isdir(extra) else extra)
    for path in tried:
        if os.path.isfile(path):
            sys.path.insert(0, os.path.dirname(path))
            spec = importlib.util.spec_from_file_location("exacta_server", path)
            module = importlib.util.module_from_spec(spec)
            sys.modules["exacta_server"] = module
            spec.loader.exec_module(module)
            return module.main
    hint = "" if extra else "; set QE_EXACTA_SERVER to the file or to its directory"
    sys.exit("qengine_server.py: exacta_server.py not found (looked in: %s)%s" % (", ".join(tried), hint))


if __name__ == "__main__":
    _load_main()()
