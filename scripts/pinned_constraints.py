"""Derive version-only solver constraints from exact single-wheel hash locks.
Hash validation remains mandatory in the separate locked installation and byte comparison.
"""
import re
import sys
from pathlib import Path
PIN = re.compile(r"([a-z0-9_.-]+)==([A-Za-z0-9_.+!-]+) --hash=sha256:([0-9a-f]{64})")
def constraints(text):
    entries = {}
    for line in text.splitlines():
        if not line.strip() or line.startswith("#"): continue
        match = PIN.fullmatch(line)
        if not match: raise ValueError("invalid exact lock entry")
        name, version, _ = match.groups()
        canonical=re.sub(r"[-_.]+","-",name.lower())
        if canonical in entries: raise ValueError("duplicate lock entry")
        entries[canonical]=version
    if not entries:raise ValueError("empty lock")
    return "".join(f"{key}=={value}\n" for key,value in sorted(entries.items()))
if __name__=="__main__":
    if len(sys.argv)!=2:raise SystemExit(2)
    try: print(constraints(Path(sys.argv[1]).read_text()),end="")
    except (OSError,UnicodeError,ValueError):raise SystemExit(2)
