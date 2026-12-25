from pathlib import Path
import hashlib
import json
import modal
import os
import shutil
import subprocess
import time

app=modal.App("jaide-dense-dialogue")
volume=modal.Volume.from_name("jaide-1b-fineweb-ssi")
data=Path("/data/dense-dialogue")
source=Path(__file__).resolve().parents[1]/"src/hw/accel/rsf_dialogue.cu"
image=(modal.Image.from_registry("nvidia/cuda:12.8.1-devel-ubuntu24.04",add_python="3.11")
       .entrypoint([]).add_local_file(source,"/code/rsf_dialogue.cu"))
mounts={"/data":volume}
def digest(path):
    with open(path,"rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()

@app.function(image=image,cpu=4,memory=8192,volumes=mounts,timeout=600)
def build():
    code=Path("/code/rsf_dialogue.cu")
    subprocess.run(["nvcc","-O3","-std=c++17","-arch=sm_100","-Xptxas=-v",str(code),"-lcublas","-o","/root/rsf"],check=True)
    name="rsf-"+digest(code)[:16]
    shutil.copy2("/root/rsf",data/name)
    volume.commit()
    print(name,flush=True)

@app.function(image=image,gpu="B200:1",cpu=6,memory=49152,volumes=mounts,timeout=21600,scaledown_window=2)
def train(name: str,resume:bool):
    exe=data/("rsf-"+digest("/code/rsf_dialogue.cu")[:16])
    folder=data/name
    folder.mkdir(exist_ok=resume)
    ckpt=folder/"dense.ckpt"
    local=Path("/root/dense.ckpt")
    if resume:
        shutil.copyfile(ckpt,local)
    smi=subprocess.check_output(["nvidia-smi","--query-gpu=name,memory.total","--format=csv,noheader"],text=True)
    if len(smi.strip().splitlines())!=1 or "B200" not in smi:raise RuntimeError(smi)
    print(smi,flush=True)
    config=dict(sha256=digest("/code/rsf_dialogue.cu"),run=name,executable=exe.name,epochs=1,batch_cap=16384)
    (folder/"config.json").write_text(json.dumps(config))
    volume.commit()
    monitor=subprocess.Popen(["nvidia-smi","--query-gpu=timestamp,utilization.gpu,utilization.memory,memory.used,power.draw","--format=csv","-l","5","-f",str(folder/"gpu.csv")])
    try:
        with (folder/"train.log").open("a") as log:
            proc=subprocess.Popen([exe,"resume" if resume else "train","16384",local,data/"train.bin",data/"test.bin","3000"],stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True)
            for line in proc.stdout:
                print(line.strip(),flush=True)
                log.write(line)
                log.flush()
                if line.startswith("saved="):
                    temp=folder/"dense.incoming"
                    with local.open("rb") as src,temp.open("wb") as target:
                        with os.fdopen(os.dup(src.fileno()),"rb") as held:
                            shutil.copyfileobj(held,target,8<<20)
                    temp.replace(ckpt)
                    (folder/"progress.txt").write_text(line)
                    volume.commit()
            if proc.wait():raise RuntimeError(proc.returncode)
    finally:
        monitor.terminate()
        monitor.wait()
        volume.commit()
    subprocess.run([exe,"eval","8192",ckpt,data/"test.bin",folder/"pred.bin"],check=True)
    volume.commit()

@app.local_entrypoint()
def main(name:str="dense-01",run:bool=False,resume:bool=False):
    if run:train.remote(name,resume)
    else:build.remote()
