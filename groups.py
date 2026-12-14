from tqdm import tqdm
import numpy as np
import torch
import torch.nn.functional as F

device = 'cuda'
def activation(m,x):
    return m.act_fn(m.gate_proj(x))*m.up_proj(x)
def mixed_groups(m,x,layer,groups=8):
    width=m.intermediate_size if hasattr(m,"intermediate_size") else m.up_proj.out_features
    if groups not in (8,16,24,64) or width % 8 or (groups != 24 and width % groups):
        raise ValueError(f"Invalid FFN width {width} for {groups} groups")
    shared=3*width//8
    count=groups*5//8
    size, remainder = divmod(width-shared,count)
    if size < 1:
        raise ValueError(f"FFN width {width} too small for {groups} groups")
    sizes = [size+1]*remainder + [size]*(count-remainder)
    norms=m.down_proj.weight.float().norm(dim=0)
    energy=torch.zeros_like(norms)
    for part in tqdm(x.split(512), desc="Neuron energy", unit="batch", leave=False):
        energy+=activation(m,part.to(device, dtype=m.up_proj.weight.dtype)).float().square().sum(0)
    ranking=(energy*norms.square()).argsort(descending=True)
    tail=ranking[shared:]
    counts=torch.zeros(len(tail),len(tail),device=device)
    for part in tqdm(x.split(1024), desc="Coactivation", unit="batch", leave=False):
        z=activation(m,part.to(device, dtype=m.up_proj.weight.dtype))[:,tail]
        impact=z.abs()*norms[tail].to(z.dtype)
        active=torch.zeros_like(z).scatter_(1,impact.topk(len(tail)//8,dim=1).indices,1)
        # Binary dot products of at most 1024 terms are exact in float16.
        counts+=(active.T@active).float()
    prob=counts.diag()/len(x)
    sd=(prob*(1-prob)).sqrt().clamp_min(.001)
    corr=(counts/len(x)-prob[:,None]*prob)/(sd[:,None]*sd)
    corr.fill_diagonal_(0)
    gen=torch.Generator(device=device).manual_seed(811+layer)
    labels=torch.repeat_interleave(torch.arange(count,device=device),torch.tensor(sizes,device=device))
    group=labels[torch.randperm(len(tail),device=device,generator=gen)]
    best=group
    best_value=-float("inf")
    for _ in tqdm(range(14), desc="Group assignment", leave=False):
        affinity=corr@F.one_hot(group,count).float()
        value=affinity.gather(1,group[:,None]).sum().item()
        if value>best_value:best,best_value=group,value
        assigned=np.full(len(tail),-1)
        space=sizes.copy()
        for ix in np.argsort(-affinity.cpu().numpy().ravel(),kind="stable"):
            n,g=divmod(int(ix),count)
            if assigned[n]<0 and space[g]:
                assigned[n]=g
                space[g]-=1
        group=torch.as_tensor(assigned,device=device,dtype=torch.long)
    order=[ranking[:shared].sort().values]+[tail[best==g].sort().values for g in range(count)]
    assert [len(ix) for ix in order]==[shared]+sizes and torch.cat(order).unique().numel()==width
    return order
def details(m,x,order):
    z=activation(m,x)
    if not hasattr(m, "_ordered_down"):
        m._ordered_down=m.down_proj.weight.index_select(1,torch.cat(order))
    shared=len(order[0])
    count=len(order)-1
    w=m._ordered_down
    common=z[:,order[0]]
    base=F.linear(common,w[:,:shared]).float()
    # Groups are sorted by size. Process each equal-sized run as one batch
    # without padding or copying the entire down projection a second time.
    all_optional=z.index_select(1,torch.cat(order[1:]))
    batches=[]
    start=0
    group=0
    while group < count:
        width = len(order[group+1])
        end=group+1
        while end < count and len(order[end+1]) == width:
            end += 1
        size=end-group
        weights=w[:,shared+start:shared+start+size*width].reshape(w.size(0),size,width).permute(1,2,0)
        acts=all_optional[:,start:start+size*width].reshape(len(x),size,width)
        batches.append(torch.bmm(acts.transpose(0,1),weights).transpose(0,1).float())
        start += size*width
        group=end
    parts=torch.cat(batches,dim=1)
    return common,m.down_proj(z).float(),base,parts
