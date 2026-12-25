"""Independent out-of-domain challenge set. No labels for tactile paving are assumed."""
from concurrent.futures import ThreadPoolExecutor
import json
import csv
import time
import hashlib
import requests
from split import CACHE,HERE

REV="0a523b4727a3e9f6240c7a6e00e195295b5d3e48"
REPO="kauevestena/deep_pavements_dataset"
ROADS="cuilimeng/CrackForest-dataset"
ROADS_REV="ed57c2d96754e6c7d105805cd29aeeb3a799f267"
CLASSES=("asphalt","concrete","concrete plates","cobblestone","paving stones","sett")
MANIFEST=HERE/"pavements.csv"


def build():
    path=CACHE/"tree.json"
    if not path.exists():
        r=requests.get(f"https://api.github.com/repos/{REPO}/git/trees/{REV}?recursive=1",timeout=25)
        r.raise_for_status()
        path.write_bytes(r.content)
    tree=json.loads(path.read_bytes())
    assert tree["sha"]==REV
    rows=[]
    for label in CLASSES:
        sub=[p for p in tree["tree"] if p["path"].startswith("dataset/"+label+"/") and p["type"]=="blob"]
        ordered=sorted(sub,key=lambda p:hashlib.sha256(("daros2027/"+p["path"]).encode()).hexdigest())
        for k in ordered[:50]:
            rows.append(dict(idx=len(rows)+1,category=label,path=k["path"],blob=k["sha"]))
    with MANIFEST.open("w",newline="") as fp:
        w=csv.DictWriter(fp,fieldnames=list(rows[0]),lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def filename(row):
    sub="roads" if row["category"]=="cracks" else "pavements"
    return CACHE/sub/(str(row["idx"])+"."+row["path"].split(".")[-1])


def get(row):
    file=filename(row)
    repo,rev=(ROADS,ROADS_REV) if row["category"]=="cracks" else (REPO,REV)
    for i in range(5):
        try:
            if file.exists():
                data=file.read_bytes()
            else:
                r=requests.get(f"https://raw.githubusercontent.com/{repo}/{rev}/"+row["path"],timeout=25)
                r.raise_for_status()
                data=r.content
            if hashlib.sha1(f"blob {len(data)}\0".encode()+data).hexdigest()!=row["blob"]:
                raise ValueError("Git object ID mismatch")
            if not file.exists():file.write_bytes(data)
            return file
        except requests.RequestException:
            if i==4:raise
            time.sleep(i+1)


def records(path=MANIFEST):
    with path.open() as f:
        return list(csv.DictReader(f))


if __name__=="__main__":
    (CACHE/"pavements").mkdir(exist_ok=True,parents=True)
    (CACHE/"roads").mkdir(exist_ok=True,parents=True)
    if not MANIFEST.exists():build()
    with ThreadPoolExecutor(max_workers=6) as pool:
        for i,p in enumerate(pool.map(get,records()+records(HERE/"roads.csv")),1):
            if i%50==0:print(i,"files verified",flush=True)
    print(i,"verified in total")
