import os,sys,zipfile,json,concurrent.futures,subprocess,hashlib
from pathlib import Path
import cv2 as cv,numpy as np,ijson
cv.setNumThreads(1)
BASE=Path(__file__).resolve().parent
OLD=BASE.parent/"vision_lab"
MEDIA=BASE.parent/"vision_data"
def js(p):return json.loads(p.read_text())

def sample(v,cut):
    if cut<=0 or not v["metadata"]["is_cup_game"]:return
    start=min((a["frame_ids"][0] for a in v.get("action_localisation", [])
       if a["label"]=="Shuffling objects" and a["frame_ids"][0]<cut),default=None)
    if start is None:return
    ids=next((q["answers"] for q in v.get("grounded_question", [])
       if "Track these similar or identical objects" in q["question"]),[])
    if len(ids)!=2 or len(set(ids))!=2:return
    covers={o["id"]:o for o in v["object_tracking"] if o["id"] in ids}
    gold=[i for i,o in covers.items() if o["is_occluder"]]
    if len(covers)!=2 or len(gold)!=1:return
    views={}
    for i,o in covers.items():
        views[i]={f:b for f,b,m in zip(o["frame_ids"],o["bounding_boxes"],o["is_masked"])
            if start-60<=f<cut and f%30==0 and not m and len(b)==4 and 0<=b[0]<b[2]<=1 and 0<=b[1]<b[3]<=1}
    ticks=sorted(set.intersection(*(set(v) for v in views.values())))
    first=max((t for t in ticks if t<=start),default=None)
    if first is None:return
    ts=[t for t in ticks if t>=first]
    if len(ts)<2 or cut-ts[-1]>60:return
    bs=[];orders=[]
    for t in ts:
        m={tuple(views[i][t]):i for i in ids}
        if len(m)!=2:return
        boxes=sorted(m,key=lambda b:(b[0]+b[2],b[1]+b[3],*b))
        orders.append([m[b] for b in boxes]);bs.append(boxes)
    obs=dict(ticks=ts,boxes=bs,initial=orders[0].index(gold[0]))
    score=dict(end=orders[-1].index(gold[0]),moving=v["metadata"]["is_camera_moving"],
            links=[[r.index(i) for i in l] for l,r in zip(orders,orders[1:])],cut=cut)
    return obs,score

def cohort(s):
    cuts=js(MEDIA/f"cut_frame_mapping_{s}.json");obs={};labels={}
    old=set((OLD/"valid/ids.txt").read_text().splitlines())|set((OLD/"train/ids.txt").read_text().splitlines())
    with zipfile.ZipFile(MEDIA/f"{s}_annotations.zip") as z:
        with z.open(f"all_{s}.json") as data:
            for k,v in ijson.kvitems(data,"",use_float=True):
                if k in old: continue
                pair=sample(v,cuts.get(k,-1))
                if pair:obs[k],labels[k]=pair
    assert not set(obs)&old
    ids=sorted(obs,key=lambda k:hashlib.sha256(k.encode()).digest())
    if s=="valid":assert not set(ids)&set(js(BASE/"train_obs.json"))
    for key,data in [("obs",obs),("labels",labels)]:
        with (BASE/f"{s}_{key}.json").open("x") as f:json.dump(data,f,sort_keys=True)
    (BASE/f"{s}_ids.txt").write_text("".join(k+"\n" for k in ids))
    print(s,len(ids),"eligible, overlap",len(old&set(ids)),flush=True)

def clip(path,first,last):
    assert (last-first)%3==0
    count=(last-first)//3+1
    cmd=["ffmpeg","-nostdin","-loglevel","error","-threads","1","-i",str(path),"-an",
         "-filter_threads","1","-vf",f"trim=start_frame={first}:end_frame={last+1},select=not(mod(n\\,3)),scale=320:180:flags=area",
         "-fps_mode","passthrough","-frames:v",str(count),"-threads","1","-f","rawvideo","-pix_fmt","bgr24","pipe:1"]
    data=subprocess.check_output(cmd)
    return np.frombuffer(data,np.uint8).reshape(count,180,320,3)

def cache(part):
    s="train" if part=="old" else part
    obs=js(OLD/"train/obs.json") if part=="old" else js(BASE/f"{s}_obs.json")
    training=s=="train"
    if training: labels=js(OLD/"train/labels.json") if part=="old" else js(BASE/"train_labels.json")
    folder=BASE/("dev" if training else "fresh");folder.mkdir(exist_ok=True)
    def make(k):
        dest=folder/(k+".npz")
        if dest.exists():return
        o=obs[k]; t=o["ticks"]
        path=(MEDIA if part=="old" else BASE/"media"/s)/(k+".mp4")
        frames=clip(path,t[0],t[-1])
        info=dict(frames=frames,boxes=np.array(o["boxes"][0]),initial=o["initial"])
        if training:info.update(end=labels[k]["end"],ref=np.array(o["boxes"]),ticks=(np.array(t)-t[0])//3,links=np.array(labels[k]["links"]))
        tmp=dest.with_suffix(".partial")
        with tmp.open("wb") as f:np.savez(f,**info)
        tmp.replace(dest)
        print(part,k,len(frames),flush=True)
    with concurrent.futures.ThreadPoolExecutor(2) as pool:
        list(pool.map(make,sorted(obs,key=lambda k:len(obs[k]["ticks"]))))
if __name__=="__main__":
    {"cohort":cohort,"cache":cache}[sys.argv[1]](sys.argv[2])
