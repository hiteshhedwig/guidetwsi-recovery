"""Make a portable project archive. Use an allowlist. Exclude drafts and caches."""
import hashlib
import re
from datetime import datetime
from zipfile import ZipFile, ZipInfo, ZIP_DEFLATED
from split import HERE

PARENT = HERE.parent
NAME = "GuideTWSI_recovery"
PARENT_FILES = ["inputs.py", "pilot.py", "requirements.txt", "PLAN.md", "PLAN.sha256", "results/frames.csv"]
EXTRA = ["README.md", "PROTOCOL.md", "SELECTION.md", "LOCK.md", "REPRODUCE.md",
         "history/common.py", "viewer.template.html", "GuideTWSI_explorer.html",
         "GuideTWSI_recovery.pdf", ".gitignore"]


def package():
    data = {path:(PARENT/path).read_bytes() for path in PARENT_FILES}
    paths = [HERE / x for x in EXTRA]
    for glob in ("*.py","*.sha256","*.csv","results/*.csv","results/*.png","results/*.json"):
        paths.extend(HERE.glob(glob))
    for path in paths:
        data["recovery/"+path.relative_to(HERE).as_posix()] = path.read_bytes()
    # Preserve the visual README at the project root and in the runnable folder.
    s = (HERE/"README.md").read_text()
    s = re.sub(r"\]\((?!https?://|#)([^)]+)\)",r"](recovery/\1)",s)
    s = s.replace("From this directory, run", "From the recovery directory, run")
    data["README.md"] = s.encode()
    data[".gitignore"] = b"cache/\n.venv/\n__pycache__/\n*.zip\n*.tmp\n"
    for k, content in data.items():
        assert "APPLICATION.md" not in k and "/cache/" not in k
        if k.endswith((".py",".md",".csv",".json",".html")):
            assert str(HERE.home()).encode() not in content, k
    lines = [hashlib.sha256(data[p]).hexdigest()+"  "+p for p in sorted(data)]
    data["SHA256SUMS"] = ("\n".join(lines)+"\n").encode()
    target = HERE/(NAME+".zip")
    with ZipFile(target,"w",compression=ZIP_DEFLATED,compresslevel=7) as z:
        for k, content in sorted(data.items()):
            item = ZipInfo(NAME+"/"+k, datetime.now().timetuple()[:6])
            item.external_attr = 0o100644 << 16
            z.writestr(item, content, compress_type=ZIP_DEFLATED, compresslevel=7)
    print(len(data),"files,",target.stat().st_size,"bytes")
    print(hashlib.sha256(target.read_bytes()).hexdigest(),target.name)


if __name__=="__main__":
    package()
