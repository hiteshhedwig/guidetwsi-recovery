"""Verify the exported evidence using only the Python standard library."""
import argparse
import csv
import hashlib
import math
import statistics
from collections import Counter
from split import HERE, OUT, assign
from measurements import area, overlap, read, error
from report import full, SECONDARY as HALF


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def matches(k, v, actual):
    if v is None:
        assert actual=="", (k,v,actual)
    elif isinstance(v,str):
        assert actual==v,(k,v,actual)
    else:
        assert math.isclose(v,float(actual),abs_tol=1e-10,rel_tol=1e-10),(k,v,actual)


def check(local=False):
    assert __debug__, "Run with assertions enabled"
    for sums in ("split", "protocol", "selection", "lock"):
        for line in (HERE / (sums+".sha256")).read_text().splitlines():
            checksum, name = line.split()
            assert digest(HERE / name)==checksum, name
    with (HERE/"split.csv").open() as fp:
        frozen = list(csv.DictReader(fp))
    assert frozen==[{k:str(v) for k,v in r.items()} for r in assign()]
    pilot = HERE.parent / "results" / "frames.csv"
    ref = None
    if pilot.is_file():
        with pilot.open() as fp:
            ref = list(csv.DictReader(fp))
        assert len(ref)==2466
    drift = []
    ids = []
    for source in ("dev","validation","comparison","gap","pavements","roads"):
        rows = read(source)
        keys = {(r["frame"],r["kind"]) for r in rows}
        assert len(keys)==len(rows)
        arms = [k[:-5] for k in rows[0] if k.endswith("_area") and k!="gt_area"]
        if source in ("pavements","roads"):
            with (HERE/(source+".csv")).open() as f:
                manifest = list(csv.DictReader(f))
            assert len({r["blob"] for r in manifest})==len(rows)==len(manifest)
            assert [(r["idx"],r["category"]) for r in manifest]==[(r["frame"],r["category"]) for r in rows]
        for r in rows:
            assert r["split"]==source
            idx = int(r["frame"])
            if r["kind"] in ("frame","crop"):
                assert r["split"]==frozen[idx-1]["split"] and r["block"]==frozen[idx-1]["block"]
            if r["kind"]=="frame":
                ids.append(idx)
                assert int(r["gt_area"])>0
                if ref:
                    p = ref[idx-1]
                    assert r["frame"]==p["frame"]
                    for k in ("area","intersection","edge"):
                        if p["raw_"+k]!=r["base_"+k]:
                            drift.append((idx,k))
                            assert local,("Pilot mismatch",idx,k)
                    assert r["gt_area"]==p["gt_area"] and r["gt_edge"]==p["gt_edge"]
            elif r["kind"]=="crop":
                assert (r["frame"],"frame") in keys
                assert 0<=int(r["left"])<=320 and 0<=int(r["top"])<=180
                assert r["gt_area"]=="0"
            changed = not area(r,"base") and float(r["texture"])>=.12
            assert (float(r["texture"])==-1.0)==bool(area(r,"base"))
            for arm in arms:
                n = area(r,arm)
                assert 0<=n<=640*360
                assert 0<=int(r[arm+"_intersection"])<=min(n,int(r["gt_area"]))
                assert (n==0)==(int(r[arm+"_edge"])==-1)
                if area(r,"base"):
                    assert all(r[arm+k]==r["base"+k] for k in ("_area","_intersection","_edge"))
                if arm.startswith("checked_") or arm in ("gated","gated10"):
                    plain = arm.replace("checked_","").replace("gated","mirror")
                    expected = plain if changed else "base"
                    assert all(r[arm+k]==r[expected+k] for k in ("_area","_intersection","_edge"))
            if area(r,"base"):
                assert r["base_digest"]==r["gated_digest"]==r["gated10_digest"]
    assert sorted(ids)==list(range(1,2467))
    for name, rows in full().items():
        saved = read(name)
        assert len(rows)==len(saved)
        for a,b in zip(rows,saved):
            assert a.keys()==b.keys()
            for key, val in a.items():
                matches(key,val,b[key])
    cmp = read("comparison")
    times = read("latency_frames")
    assert len(times)%len(cmp)==0
    for j,r in enumerate(times):
        x = cmp[j%len(cmp)]
        assert x["frame"]==r["frame"] and x["kind"]==r["kind"]
        assert r["digest"]==times[j%len(cmp)]["digest"]
        if area(x,"base"):
            assert r["digest"]==x["base_digest"]
    for r in read("latency"):
        ts = [x for x in times if x["kind"]==r["kind"] and (r["path"]=="all" or x["path"]==r["path"])]
        ms = sorted([float(x["half_ms"])-float(x["base_ms"]) if r["arm"]=="difference"
                     else float(x[r["arm"]+"_ms"]) for x in ts])
        t = (len(ms)-1)*.95
        for key,value in (("n",len(ms)),("mean_ms",statistics.mean(ms)),
                          ("median_ms",statistics.median(ms)),
                          ("p95_ms",ms[math.floor(t)]*(1-t%1)+ms[math.ceil(t)]*(t%1))):
            matches(key,value,r[key])
    if (OUT/"cpu_check.csv").exists():
        cpu = read("cpu_check")
        assert len(cpu)==len(cmp)
        for ix,(a,b) in enumerate(zip(cmp,cpu)):
            assert (a["kind"],a["frame"])==(b["kind"],b["frame"])
            for key,expected in [("base",a["base_digest"]),(HALF,times[ix]["digest"])]:
                equal = expected==b[key+"_digest"]
                assert int(b[key+"_match"])==int(equal)
                if equal:
                    assert all(a[key+k]==b[key+k] for k in ("_area","_intersection","_edge"))
        print("CPU masks matching the reference run",
              sum(int(x[HALF+"_match"]) for x in cpu),"/",len(cpu))
    a = [r for r in cmp if r["kind"]=="frame"]
    p = [r for r in a if not area(r,"base")]
    g = [r for r in p if area(r,HALF) and overlap(r,HALF)>=.5]
    c = [r for r in cmp if r["kind"]=="crop"]
    print(f"{len(a)} frames. {len(g)} of {len(p)} empty predictions recovered at IoU >= 0.5.")
    for arm in ("base","low10","low05","small320","gated",HALF):
        avg = sum(overlap(r,arm) for r in a)/len(a)
        print(f"{arm:18} IoU {avg:.4%}    crop triggers {sum(bool(area(r,arm)) for r in c)}/{len(c)}")
    if drift:
        print("Arm differences from the archived pilot",len(set(i for i,k in drift)),"frames")
    print(f"{len(ids)} unique IDs, all arms, blocks, external checks and {len(times)} timing pairs verified.")


if __name__=="__main__":
    if not __debug__:
        raise SystemExit("Run with assertions enabled.")
    parser = argparse.ArgumentParser()
    parser.add_argument("--local",action="store_true",help="Report rather than reject differences from the archived GPU pilot after a fresh local rerun")
    check(parser.parse_args().local)
