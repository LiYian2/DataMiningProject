"""Small checks of the new interventions using noise and normal tensors."""
import torch
import numpy as np
from experiments.redesign20261118 import model as m, inference
from .hai_data import Windows
from .hai_model import operators,network
from .hai_run import STUDY
def main():
    torch.set_num_threads(2)
    for kind,view,n in (("ci","B",29),("cd","B",29),("released","copy",32),
                        ("wide","wide",36),("revin_off","controller",32)):
        with operators(kind,n) as sample:
            net=network(kind,view,"frequency",2021,n,"cpu")
            x=torch.rand((2,256,n)); ids=[("fixture",i) for i in range(2)]
            noise=sample(2021,ids,[-1]*2,7,channel_ids=net.config.channel_ids)
            out=net(x,gumbel_noise=noise,dropout_seed=42)
            if kind=="revin_off":assert out.mean.abs().max()==0 and torch.all(out.stdev==1)
            if kind=="ci":assert torch.all(out.mask==torch.eye(n)) and out.dcl==0
            if kind=="cd":assert torch.all(out.mask==1) and out.dcl==0
            if kind=="released":assert not torch.equal(out.mask[:,0],out.mask[:,1])
            (m.reconstruction_loss(out,x)+.005*out.dcl).backward()
            assert all(torch.isfinite(p.grad).all() for p in net.parameters() if p.grad is not None)
            if kind=="ci":
                net.eval();y=x.clone();y[:,:,1:]+=7
                assert torch.equal(net(x,gumbel_noise=noise).prediction[:,:,0],net(y,gumbel_noise=noise).prediction[:,:,0])
            if kind=="wide":
                g=m.paired_gumbels(2021,ids,[-1]*2,7)
                assert torch.equal(noise[:,:32,:32],g)
            pred=inference.predict_windows(net,x.numpy(),ids,2021,draws=2)
            assert pred["energy"].shape==(2,256,15)
    obj=object.__new__(Windows);obj.record="train1";obj.split="fit";obj.same_run=True;obj.ranges=[(50,4050),(4200,7500)]
    for k in (50,1024,3000,4200,7200):
        d=obj.donor_start(k);assert abs(d-k)>=1024 and any(a<=d<=b-256 for a,b in obj.ranges)
    assert len(STUDY)==39
    print("PASS: optional HAI architecture, RNG, inference and donor checks")
if __name__=="__main__":main()
