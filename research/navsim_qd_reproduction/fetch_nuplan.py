"""Extract only official nuPlan log databases referenced by an OpenScene cohort."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import io
import json
from pathlib import Path
import shutil
import time
import urllib.request
import zipfile


BUCKET = "https://motional-nuplan.s3.ap-northeast-1.amazonaws.com/public/nuplan-v1.1/"


class RemoteZip(io.RawIOBase):
    def __init__(self, url):
        self.url = url
        self.position = 0
        with urllib.request.urlopen(urllib.request.Request(url,method="HEAD"),timeout=30) as reply:
            self.size = int(reply.headers["Content-Length"])
        self.chunk = b""
        self.chunk_start = 0

    def seekable(self):
        return True

    def tell(self):
        return self.position

    def seek(self, offset, whence=0):
        self.position = (0,self.position,self.size)[whence]+offset
        return self.position

    def read(self, length=-1):
        end = self.size if length<0 else min(self.position+length,self.size)
        if end<=self.position:
            return b""
        if not (self.chunk_start<=self.position and end<=self.chunk_start+len(self.chunk)):
            start = self.position
            stop = min(self.size,max(end,start+4*1024**2))
            expected = f"bytes {start}-{stop-1}/{self.size}"
            url = f"{self.url}?range_start={start}"
            req = urllib.request.Request(url,headers={"Range":f"bytes={start}-{stop-1}"})
            for attempt in range(4):
                try:
                    with urllib.request.urlopen(req,timeout=60) as reply:
                        if reply.status!=206 or reply.headers.get("Content-Range")!=expected:
                            raise OSError(f"Unexpected data range at offset {start}")
                        data = reply.read()
                    if len(data)!=stop-start:
                        raise OSError(f"Truncated data range at offset {start}")
                    break
                except OSError:
                    if attempt==3:
                        raise
                    time.sleep(2**attempt)
            self.chunk_start,self.chunk = start,data
        part = self.chunk[self.position-self.chunk_start:end-self.chunk_start]
        self.position = end
        return part


def extract(shard):
    url, entries, dest = shard
    with zipfile.ZipFile(RemoteZip(url)) as archive:
        for directory in entries:
            entry = archive.getinfo(directory)
            path = dest/Path(directory).name
            if path.exists() and path.stat().st_size==entry.file_size:
                continue
            temporary = path.with_suffix(".db.partial")
            with archive.open(entry) as source,temporary.open("wb") as target:
                shutil.copyfileobj(source,target,1024**2)
            temporary.replace(path)
            print(f"Extracted {path.name}",flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cohort",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--splits",nargs="+",default=["test"])
    parser.add_argument("--workers",type=int,default=10)
    args = parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=True)
    required = set(json.loads(args.cohort.read_text()))
    chunks = []
    total = 0
    for split in args.splits:
        url = f"{BUCKET}nuplan-v1.1_{split}.zip"
        with zipfile.ZipFile(RemoteZip(url)) as archive:
            selected = {Path(x.filename).stem:x for x in archive.infolist()
                        if x.filename.endswith(".db") and Path(x.filename).stem in required}
        required -= set(selected)
        total += sum(x.compress_size for x in selected.values())
        positions = [x.filename for x in sorted(selected.values(),key=lambda x:x.header_offset)]
        chunks.extend((url,positions[i::args.workers],args.output)
                      for i in range(args.workers) if positions[i::args.workers])
    if required:
        raise ValueError(f"{len(required)} log databases unavailable: {sorted(required)[:10]}")
    print(f"Verified coverage for {sum(len(job[1]) for job in chunks)} databases ({total/1e9:.2f} GB compressed)",flush=True)
    with ThreadPoolExecutor(args.workers) as pool:
        list(pool.map(extract,chunks))


if __name__=="__main__":
    main()
