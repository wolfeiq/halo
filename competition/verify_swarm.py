"""Verify the frozen paired comparison from the two result archives, without model inference."""
import hashlib
import json
from pathlib import Path
from collections import Counter

ROOT=Path(__file__).resolve().parents[1]
NATIVE=ROOT/"swarm_telepathy/results/native-development-f01273d7"
ADAPTER="b1135bf7a43295011576848b482f0c855f3a40060010b6d7736bd699188aa86b"

def require(ok,detail):
    if not ok:raise ValueError(detail)

def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def verified():
    comparison=json.loads((NATIVE/"blind-original-qwen/comparison.json").read_bytes())
    policy=json.loads((NATIVE/"blind-cf0s3/final-system-lock.json").read_bytes())
    require(policy["model"]["adapters"]["shared"]["adapter_model.safetensors"]==ADAPTER,"Unexpected adapter")
    indexed={}
    for arm,stage in [("original","blind-original-qwen"),("trained","blind-cf0s3")]:
        p=NATIVE/stage/"results.json"
        require(digest(p)==comparison[arm+"_results_sha256"],"Result checksum mismatch")
        missions=json.loads(p.read_bytes())["missions"]
        indexed[arm]={(x["engine"],x["case_id"]):x for x in missions}
        require(len(missions)==len(indexed[arm])==72,"Incomplete or repeated missions")
    pairs=comparison["paired_missions"]
    require(len(pairs)==72 and len({p["case_id"] for p in pairs})==72,"Unpaired IDs")
    for pair in pairs:
        k=(pair["engine"],pair["case_id"])
        for arm,table in indexed.items():
            r=table[k]
            require(all(r[f]==pair[f] for f in ["dock","gate","deadline"]),("Mission mismatch",k))
            for f in ("dispatch","delivered","reason"):
                require(r[f]==pair[arm+"_"+f],("Result mismatch",arm,k,f))
            require(not r["delivered"] or (r["dispatch"]==r["dock"] and r["tick"]<=r["deadline"]),k)
    summary={}
    for engine in ("grid","gazebo","isaac","total"):
        subset=[r for r in pairs if engine=="total" or r["engine"]==engine]
        cells=Counter((r["original_delivered"],r["trained_delivered"]) for r in subset)
        base=cells[True,False]+cells[True,True]
        trained=cells[False,True]+cells[True,True]
        n=len(subset)
        item={"original":base,"trained":trained,"denominator":n,"trained_only":cells[False,True],
              "original_only":cells[True,False],"both":cells[True,True],"neither":cells[False,False],
              "original_dispatches":dict(Counter(r["original_dispatch"] for r in subset))}
        if engine!="total":
            require(n==24 and all(comparison["summary"][engine][k]==v for k,v in item.items()),engine)
        item["gain_pp"]=round(100*(trained-base)/n,3)
        summary[engine]=item
    return summary,pairs

if __name__=="__main__":
    for key,v in verified()[0].items():
        print(key,v)  # noqa: T201
