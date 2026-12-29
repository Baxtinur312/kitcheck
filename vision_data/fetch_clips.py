from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed
import argparse
import copy
import hashlib
import io
import json
import re
import sys
import threading
import time
import urllib.request
import zipfile
import zlib

ROOT = Path(__file__).resolve().parent
BASE = "https://storage.googleapis.com/dm-perception-test/zip_data/"
CAP = 1_500_000_000
TIMEOUT = 75
MAX_CALL = 250_000_000
ATTEMPTS = 4


def retry(func):
    for attempt in range(ATTEMPTS):
        try:
            return func()
        except (OSError, TimeoutError, EOFError, zipfile.BadZipFile, zlib.error) as exc:
            if attempt == ATTEMPTS-1:
                raise
            print(f"Retry {attempt+1}: {exc}", file=sys.stderr, flush=True)
            time.sleep(2**attempt)


def get_size(url):
    with urllib.request.urlopen(urllib.request.Request(url, method="HEAD"), timeout=TIMEOUT) as r:
        return int(r.headers["Content-Length"])


class RangedZip(io.RawIOBase):
    def __init__(self, url):
        self.url = url
        self.total = retry(lambda: get_size(url))
        self.pos = 0
        self.buf = b""
        self.start = 0
        self.prefetch = 0
        self.transferred = 0

    def seekable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, offset, whence=0):
        self.pos = (0, self.pos, self.total)[whence] + offset
        return self.pos

    def _range(self, start, stop):
        expected = f"bytes {start}-{stop-1}/{self.total}"
        req = urllib.request.Request(self.url, headers={"Range":f"bytes={start}-{stop-1}"})
        with urllib.request.urlopen(req, timeout=TIMEOUT) as r:
            if r.status != 206 or r.headers.get("Content-Range") != expected:
                raise IOError((r.status, r.headers.get("Content-Range"), expected))
            payload = r.read(stop-start)
            if len(payload) != stop-start:
                raise IOError("Incomplete range")
            self.transferred += len(payload)
            return payload

    def read(self, size=-1):
        end = self.total if size < 0 else min(self.pos+size, self.total)
        if end <= self.pos:
            return b""
        if not (self.start <= self.pos and end <= self.start+len(self.buf)):
            start = self.pos
            stop = min(self.total, max(end, start + self.prefetch, start + 8192))
            if stop == self.total and stop-start < 524288:
                start = max(0, stop-524288)
            if not 0 < stop-start <= MAX_CALL:
                raise ValueError(f"Refusing range length {stop-start}")
            self.buf = retry(lambda: self._range(start, stop))
            self.start = start
        data = self.buf[self.pos-self.start:end-self.start]
        self.pos = end
        return data


def train_cups():
    with zipfile.ZipFile(ROOT/"train_annotations.zip") as ann:
        records = json.loads(ann.read("all_train.json"))
    cuts = json.loads((ROOT/"cut_frame_mapping_train.json").read_text())
    out = {}
    for vid, row in records.items():
        meta = row["metadata"]
        if meta["split"] != "train" or not meta["is_cup_game"]:
            continue
        cut = cuts.get(vid, -1)
        if not 0 <= cut < meta["num_frames"]:
            continue
        if not any(a["label"]=="Shuffling objects" for a in row["action_localisation"]):
            continue
        num = next(int(a["options"][a["answer_id"]]) for a in row["mc_question"]
                   if "How many such objects does the person use?" in a["question"])
        if num >= 3:
            out[vid] = {"covers":num, "moving":meta["is_camera_moving"], "cut":cut}
    return dict(sorted(out.items(), key=lambda item:(item[1]["moving"], int(item[0][6:]))))


def read_ids(path):
    raw = path.read_text(encoding="utf-8-sig").strip()
    if raw.startswith(("[", "{")):
        seq = list(json.loads(raw))
    else:
        seq = re.split(r"[\s,]+", re.sub(r"#.*", "", raw).strip())
    result = {}
    for entry in seq:
        match = re.fullmatch(r"(?:video_)?(\d+)(?:\.mp4)?", str(entry))
        if not match:
            raise ValueError(f"Invalid ID {entry!r}")
        result["video_"+match.group(1)] = {}
    return result


def check_file(path, info):
    crc = 0
    sha = hashlib.sha256()
    if path.stat().st_size != info.file_size:
        raise ValueError(f"Wrong existing size: {path.name}")
    with path.open("rb") as src:
        for block in iter(lambda:src.read(1048576), b""):
            crc = zlib.crc32(block,crc)
            sha.update(block)
    if crc != info.CRC:
        raise ValueError(f"Bad CRC: {path.name}")
    return sha.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=("train","valid"), required=True)
    parser.add_argument("--workers",type=int,choices=(1,2,3),default=3)
    parser.add_argument("--out",type=Path,default=ROOT)
    parser.add_argument("--cap-bytes",type=int,default=CAP,
                        help="Max total bytes of files under --out, including existing files")
    parser.add_argument("--dry-run",action="store_true",help="Fetch index only, do not fetch MP4s")
    parser.add_argument("--name",help="Basename of manifest without extension")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--ids",type=Path)
    group.add_argument("--train-cups",action="store_true")
    args = parser.parse_args()
    if args.train_cups and args.split != "train":
        parser.error("--train-cups is only supported for --split train")
    tag = args.name or ("train_cups" if args.train_cups else args.split+"_selection")
    if not re.fullmatch("[A-Za-z0-9_-]+",tag):
        parser.error("Invalid name")
    output = args.out.resolve()
    source = BASE+args.split+"_videos.zip"
    selected = train_cups() if args.train_cups else read_ids(args.ids)
    if not selected:
        parser.error("Empty selection")
    local = threading.local()
    handles = []
    def init():
        local.file = RangedZip(source)
        handles.append(local.file)
        local.zip = zipfile.ZipFile(local.file)

    init()
    index = {Path(e.filename).stem:e for e in local.zip.infolist() if e.filename.endswith(".mp4")}
    missing = set(selected)-set(index)
    if missing:
        raise ValueError(f"IDs unavailable in requested split: {sorted(missing)}")
    sizes = sum(index[k].file_size for k in selected)
    compressed = sum(index[k].compress_size for k in selected)
    new = sum(index[k].file_size for k in selected if not (output/(k+".mp4")).exists())
    existing = sum(p.stat().st_size for p in output.rglob("*") if p.is_file())
    print(f"{args.split} {len(selected)} clips, {compressed} compressed bytes, {sizes} MP4 bytes, "
          f"{new} new MP4 bytes, {existing} existing file bytes", flush=True)
    if args.dry_run:
        return
    if existing+new+1_000_000>args.cap_bytes:
        raise ValueError("Would exceed cap including manifest allowance")
    output.mkdir(exist_ok=True,parents=True)
    manifest = output/(tag+".json")
    (output/(tag+".txt")).write_text("".join(k+"\n" for k in selected))
    records = {"source":source,"split":args.split,"clips":{}}
    for k, meta in selected.items():
        z = index[k]
        records["clips"][k] = dict(meta, path=k+".mp4", member=z.filename, size=z.file_size,
                                   compressed=z.compress_size, crc32=f"{z.CRC:08x}")
    def save():
        temp = manifest.with_suffix(".pending")
        temp.write_text(json.dumps(records,indent=2)+"\n")
        temp.replace(manifest)
    save()

    def one(k):
        if not hasattr(local,"zip"):
            init()
        info = index[k]
        final = output/(k+".mp4")
        if not final.exists():
            local.file.prefetch = info.compress_size+512
            try:
                payload = local.zip.read(info.filename)
                if len(payload)!=info.file_size:
                    raise IOError("Unexpected member size")
                tmp = final.with_suffix(".mp4.part")
                tmp.write_bytes(payload)
                tmp.replace(final)
            finally:
                local.file.buf = b""
                local.file.prefetch = 0
        return check_file(final, info)
    bad = []
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(one, k):k for k in selected}
        for done in as_completed(futures):
            k = futures[done]
            try:
                records["clips"][k]["sha256"] = done.result()
                print("Verified",k,flush=True)
            except Exception as e:
                bad.append(k)
                print("ERROR",k,repr(e),file=sys.stderr,flush=True)
            save()
    print("HTTP range bytes received",sum(h.transferred for h in handles),flush=True)
    if bad:
        raise RuntimeError(f"Failed: {bad}")

if __name__ == "__main__":
    main()
