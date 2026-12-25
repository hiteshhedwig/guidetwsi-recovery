"""Embed the verified diagnostic sample in a network-independent HTML page."""
import json
from split import HERE, CACHE
from measurements import read
from report import SECONDARY


def build():
    text = (CACHE/"examples.json").read_text()
    cases = json.loads(text)
    rows = [r for r in read("summary") if r["sample"]=="comparison"]
    run = next(r for r in rows if r["arm"]==SECONDARY)
    # This page describes the archived run. Do not silently reuse its copy
    # for changed predictions or an experiment on different data.
    assert [int(run[k]) for k in ("n","original_empty","useful","added","crop_added")]==[1059,149,46,46,3]
    assert len(cases)==155 and sum(x["kind"]=="frame" for x in cases)==149
    assert sum(x["kind"]=="frame" and x["passGate"] and x["rawIoU"]>=.5 for x in cases)==46
    assert "</script" not in text
    template = (HERE/"viewer.template.html").read_text()
    html = template.replace("__EVIDENCE__",text)
    (HERE/"GuideTWSI_explorer.html").write_text(html)


if __name__=="__main__":
    build()
