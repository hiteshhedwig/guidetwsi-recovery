"""Fetch only the official GuideTWSI checkpoint and real-world test pairs."""
import hashlib
import io
from pathlib import Path
import struct
import time
import zipfile
import zlib
from concurrent.futures import ThreadPoolExecutor
import requests

ROOT=Path(__file__).resolve().parent
CACHE=ROOT/"cache"
OUT=ROOT/"results"
REV="953197f0bbd43a51e521dbbc5cf2923207f25888"
WEIGHTS=CACHE/"yolo11n_tactile.pt"
MODEL_SHA="79f0bb39a354dd66d367bb5b97184df626c85f91568456e099e49a8cdbfcd878"
URL="https://api.kaggle.com/v1/datasets/download/guidedogrobot/guidetwsi"
CENTRAL=44646776841
ARCHIVE_SIZE=44652643836
INDEX_SHA="ed920df089159a7eeb680b2f0944e24ca268a562a602943074f779c090a94615"
N=2466


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def retrieve(p,start,end,sha=None,model=False):
    size=end-start
    def valid(path):
        return path.exists() and path.stat().st_size==size and (not sha or digest(path)==sha)
    if valid(p):
        return p
    tmp=p.with_suffix(".partial")
    for i in range(5):
        try:
            target=f"https://raw.githubusercontent.com/DARoSLab/GuideTWSI/{REV}/model_weights/{WEIGHTS.name}" if model else URL
            hdr={} if model else {"Range":f"bytes={start}-{end-1}"}
            with requests.get(target,headers=hdr,stream=True,timeout=(15,90)) as r:
                r.raise_for_status()
                if not model and (r.status_code!=206 or r.headers.get("Content-Range")!=f"bytes {start}-{end-1}/{ARCHIVE_SIZE}"):
                    raise ValueError("Unexpected archive version or response range")
                with tmp.open("wb") as fp:
                    for chunk in r.iter_content(65536):
                        if fp.tell()+len(chunk)>size:
                            raise ValueError("Unexpected download size")
                        fp.write(chunk)
            if not valid(tmp):
                raise ValueError("File size or digest mismatch")
            tmp.replace(p)
            return p
        except (requests.RequestException,ValueError) as error:
            if i==4:
                raise RuntimeError(f"Could not fetch {p.name}") from error
            time.sleep(2**i)


def groups():
    path=retrieve(CACHE/"index.bin",CENTRAL,ARCHIVE_SIZE,INDEX_SHA)
    b=bytearray(path.read_bytes())
    d=b.rindex(b"PK\x06\x06")
    struct.pack_into("<Q",b,d+48,0)
    struct.pack_into("<Q",b,b.rindex(b"PK\x06\x07")+8,d)
    with zipfile.ZipFile(io.BytesIO(b)) as z:
        for folder,ext in (("images","jpg"),("masks","png")):
            entries=[z.getinfo(f"GuideTWSI/RDome-2k/{folder}/NAVABLE_testset_{i:04d}.{ext}") for i in range(1,N+1)]
            for i in range(0,len(entries),48):
                yield folder,entries[i:i+48]


def unpack(group):
    name,items=group
    lo=items[0].header_offset
    hi=items[-1].header_offset+items[-1].compress_size+256
    assert 0<hi-lo<4000000
    path=CACHE/"chunks"/f"{lo}.bin"
    data=retrieve(path,lo,hi).read_bytes()
    for e in items:
        k=e.header_offset-lo
        assert data[k:k+4]==b"PK\x03\x04" and e.compress_type==8
        a,b=struct.unpack_from("<HH",data,k+26)
        assert data[k+30:k+30+a].decode()==e.filename
        at=k+30+a+b
        raw=zlib.decompress(data[at:at+e.compress_size],-15)
        if len(raw)!=e.file_size or zlib.crc32(raw)!=e.CRC:
            raise ValueError(f"Member mismatch, clear {path} and retry")
        (CACHE/name/Path(e.filename).name).write_bytes(raw)
    return len(items)


def main():
    for path in (CACHE/"chunks",CACHE/"images",CACHE/"masks",OUT):
        path.mkdir(exist_ok=True,parents=True)
    retrieve(WEIGHTS,0,5983780,MODEL_SHA,True)
    n=0
    with ThreadPoolExecutor(7) as pool:
        for j,count in enumerate(pool.map(unpack,groups()),1):
            n+=count
            if j%10==0:print(n,"members verified",flush=True)
    assert n==2*N
    print(N,"pairs verified")


if __name__=="__main__":
    main()
