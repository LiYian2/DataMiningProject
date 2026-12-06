"""Advance one optional HAI round through the dedicated tsp queues."""
import json
import time
from pathlib import Path
from .hai_run import STUDY,job,MOD,OUT,R
from experiments.redesign20261118.secondary_control import checked_submit

def run():
    python=str(R.parents[1]/".venv/bin/python")
    for stage in ("prepare","fit","freeze-models","normal","calibrate","attack","evaluate"):
        candidates=list(STUDY) if stage in ("fit","normal","attack") else [None]
        names=[]
        for index,identity in enumerate(candidates):
            name=job(stage,identity)
            command=[python,"-B","-m",MOD,stage]+([identity] if identity else [])
            checked_submit(name, index%2 if identity else "cpu",command)
            names.append(name)
        print(f"{stage}: submitted or recovered {len(names)} tasks",flush=True)
        while True:
            statuses={}
            for n in names:
                p=R/"jobs"/n/"receipt.json"
                state=json.loads(p.read_text()) if p.exists() else {}
                if state.get("status")=="FAILED":raise RuntimeError(f"Failed {n}; inspect preserved job")
                statuses[n]=state.get("status")
            if all(v=="COMPLETED" for v in statuses.values()):break
            time.sleep(15)
        print(f"{stage}: completed",flush=True)
if __name__=="__main__":run()
