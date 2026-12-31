"""check_shapes.py LLVM_NM LIB_DIR..: fails when two of the shape builds define the same global name.

The linker takes the first definition from a static library and says nothing, so one shape would run another one's code.  The C++ runtime's
and the standard library's templates are the same code in every shape and are left out.
"""
import re
import subprocess
import sys
from pathlib import Path

# the C++ runtime's and the compiler's own names (type information, string literals, templates named _Upper as only the library may)
RUNTIME = re.compile(r'"|\?\?_[CR]|\?\?\$_[A-Z]|\?_OptionsStorage@|__(real|xmm|ymm|zmm|hip|local_stdio)|_GUID|_CT|_TI|_Avx2WmemEnabledWeakValue|'
                     r"(_scprintf|atomic_(signal|thread)_fence|fprintf|printf|snprintf|sprintf_s|sscanf|swscanf)$")
# a mangled C++ name: its own scopes end at the first @@ that a kind letter follows; what comes after are the types it takes
SCOPE = re.compile(r"@@(?=[Y3QAIEMUSKC])")
LIBRARY = re.compile(r"@(std|stdext|Concurrency)(@|$)")


def names(nm, folder):
    out = set()
    for lib in sorted(Path(folder).glob("strata*.lib")):
        text = subprocess.run([nm, "--defined-only", "--extern-only", str(lib)], capture_output=True, text=True).stdout
        out |= {m[1] for m in re.finditer(r"^[0-9a-f]+ [A-Z] (\S+)", text, re.M)}
    if not out:
        sys.exit(f"check_shapes: no symbols in {folder}")
    return out


def ours(name):
    if RUNTIME.match(name):
        return False
    scope = SCOPE.split(name, maxsplit=1)[0]
    if name.startswith("??$"):      # a template: its arguments stand before its scopes, so only the last scope counts
        scope = scope[scope.rfind("@"):]
    return not LIBRARY.search(scope)


def main():
    nm, dirs = sys.argv[1], sys.argv[2:]
    sets = [names(nm, d) for d in dirs]
    twice = {n for i, a in enumerate(sets) for b in sets[i + 1:] for n in a & b if ours(n)}
    if twice:
        sys.exit("check_shapes: two shapes define the same name:\n  " + "\n  ".join(sorted(twice)))
    print(f"check_shapes: {len(dirs)} shapes, no shared name")


if __name__ == "__main__":
    main()
