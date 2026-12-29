import argparse, hashlib, json, zipfile
from pathlib import Path
from collections import Counter
import ijson
import numpy as np

ROOT = Path(__file__).resolve().parent
MEDIA = ROOT.parent / "vision_data"

def sample(k,v,cut):
    if cut <= 0: return "no_cut"
    start=min((a["frame_ids"][0] for a in v.get("action_localisation", [])
               if a["label"]=="Shuffling objects" and a["frame_ids"][0]<cut),default=None)
    if start is None: return "no_shuffle"
    ids=next((q["answers"] for q in v.get("grounded_question", [])
              if "Track these similar or identical objects" in q["question"]),[])
    if len(set(ids))<3: return "under_three_or_unspecified"
    covers={o["id"]:o for o in v.get("object_tracking",[]) if o["id"] in ids}
    gold=[i for i,o in covers.items() if o["is_occluder"]]
    if len(covers)!=len(ids) or len(gold)!=1: return "ambiguous"
    views={}
    for i,o in covers.items():
        views[i]={f:b for f,b,m in zip(o["frame_ids"],o["bounding_boxes"],o["is_masked"])
                  if start-60<=f<cut and f%30==0 and not m and len(b)==4
                  and 0<=b[0]<b[2]<=1 and 0<=b[1]<b[3]<=1}
    ticks=sorted(set.intersection(*(set(j) for j in views.values())))
    first=max((f for f in ticks if f<=start),default=None)
    if first is None: return "no_start"
    ts=[t for t in ticks if t>=first]
    if len(ts)<2 or cut-ts[-1]>60: return "no_end"
    boxes=[]; orders=[]
    for t in ts:
        by_box={tuple(views[i][t]):i for i in covers}
        if len(by_box)!=len(covers): return "duplicate_box"
        ordered=sorted(by_box,key=lambda b:(b[0]+b[2],b[1]+b[3],*b))
        boxes.append(ordered); orders.append([by_box[b] for b in ordered])
    initial=orders[0].index(gold[0])
    obs=dict(ticks=ts, boxes=boxes, initial=initial)
    truth=dict(links=[[r.index(i) for i in l] for l,r in zip(orders,orders[1:])],
               end=orders[-1].index(gold[0]),moving=int(v["metadata"]["is_camera_moving"]),
               cut=cut, onset=start)
    assert ts[-1]<cut and ts[0]<=start
    return obs,truth

def load(split,typ):
    return json.loads((ROOT/split/(typ+".json")).read_text())

def write(split):
    out=ROOT/split; out.mkdir(exist_ok=True)
    if (out/"labels.json").exists(): raise FileExistsError("Already prepared")
    cuts=json.loads((MEDIA/f"cut_frame_mapping_{split}.json").read_text())
    tally=Counter(); obs={}; labels={}
    with zipfile.ZipFile(MEDIA/f"{split}_annotations.zip") as z:
        with z.open(f"all_{split}.json") as data:
            for k,v in ijson.kvitems(data,"",use_float=True):
                if not v["metadata"]["is_cup_game"]:continue
                pair=sample(k,v,cuts.get(k,-1))
                if isinstance(pair,str): tally[pair]+=1;continue
                obs[k], labels[k]=pair
    if split=="valid":
        assert not set(obs).intersection(load("train","obs"))
    order=sorted(obs,key=lambda k:hashlib.sha256(k.encode()).digest())
    tally["included"]=len(obs)
    print(split,dict(tally))
    for name,data in [("obs",obs),("labels",labels),("counts",tally)]:
        (out/(name+".json")).write_text(json.dumps(data,sort_keys=True)+"\n")
    (out/"ids.txt").write_text("".join(k+"\n" for k in order))

if __name__=="__main__":
    p=argparse.ArgumentParser(); p.add_argument("split",choices=["train","valid"])
    write(p.parse_args().split)
