import argparse
import csv
import ctypes as ct
import hashlib
import json
import math
import os
import random
import shutil
import tempfile
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path
import trimesh

HERE = Path(__file__).resolve().parent


import cupy as cp
import numpy as np
import torch
from torch.nn import functional as F

_coords=cp.RawKernel(r"""
extern "C" __global__ void coords(const float *p, float *out, int n, float dx, float dy, float dz) {
    int i=blockDim.x*blockIdx.x+threadIdx.x;
    if (i>=n) return;
    float inv=(i%3==0)?dx:((i%3==1)?dy:dz);
    out[i]=__fsub_rn(__fmul_rn(__fmul_rn(2.0f,p[i]),inv),1.0f);
}
""","coords")


def sample(field,shape,h,points):
    if hasattr(field, 'sample_voxels'):
        return field.sample_voxels(points)
    p=points.contiguous()
    out=torch.empty_like(p)
    with cp.cuda.Stream.from_external(torch.cuda.current_stream()):
        _coords(((p.numel()+255)//256,),(256,),(np.uint64(p.data_ptr()),np.uint64(out.data_ptr()),
                np.int32(p.numel()),*[np.float32(1/(n-1)) for n in shape]))
    grid=out.view(1,1,1,-1,3)
    return F.grid_sample(field.view(1,1,*shape[::-1]),grid,align_corners=True,
                         padding_mode="border").reshape(points.shape[:-1])/-h


samples = sample
from torch import nn


def spline(knots,x):
    x=x.clamp(0,1)*(len(knots)-1)
    i=x.long().clamp(max=len(knots)-2)
    return torch.lerp(knots[i],knots[i+1],x-i)


class ParallelHead(nn.Module):
    def __init__(self):
        super().__init__()
        self.leaf_budget=256
        self.direction=nn.Parameter(torch.zeros(1,1,33,33))
        self.pref=nn.Parameter(torch.zeros(257))
        self.readout=nn.Parameter(torch.zeros(257))
        self.register_buffer('offsets',torch.cartesian_prod(*[torch.arange(-1,2)]*3).float())
        self.local=nn.Sequential(nn.Linear(61,96),nn.SiLU(),nn.Linear(96,64),nn.SiLU(),nn.Linear(64,5))
        self.rank=nn.Sequential(nn.Linear(7,32),nn.SiLU(),nn.Linear(32,1))
        nn.init.zeros_(self.rank[-1].weight);nn.init.zeros_(self.rank[-1].bias)
        self.gap_head=nn.Sequential(nn.Linear(58,96),nn.SiLU(),nn.Linear(96,28))
        nn.init.zeros_(self.gap_head[-1].weight);nn.init.zeros_(self.gap_head[-1].bias)
        self.interaction=nn.Sequential(nn.Linear(7,32),nn.SiLU(),nn.Linear(32,2))
        nn.init.zeros_(self.interaction[-1].weight);nn.init.zeros_(self.interaction[-1].bias)
        nn.init.zeros_(self.local[-1].weight);nn.init.zeros_(self.local[-1].bias)

    def pair(self,c,p):
        delta=(c[:,None]-c[None]).abs().sort(dim=-1,descending=True).values
        a=delta[:,:,0].clamp_min(.00001)
        grid=(2*delta[:,:,1:]/a[:,:,None]-1)[None]
        emb=F.grid_sample(self.direction,grid,align_corners=True)[0,0]
        relative=(p[None]-p[:,None])/24+.5
        msg=emb*a*spline(self.pref,relative)
        return -(-msg).masked_fill(torch.eye(len(c),device=c.device,dtype=torch.bool),-1e8).amax(1)

    def rank_slots(self, f,shape,h,coarse):
        c=coarse[:,:3];r=coarse[:,3];wall=samples(f,shape,h,c)
        neighbors=torch.cdist(c,c).topk(5,largest=False).values[:,1:]
        features=torch.cat((r[:,None]/12,wall[:,None]/12,coarse[:,4:],neighbors/12),1)
        return self.rank(features).flatten()+.4*wall.clamp_min(0).log1p()+coarse[:,4]

    def positions(self,f,shape,h,coarse):
        ids=self.rank_slots(f,shape,h,coarse).topk(self.leaf_budget).indices
        coarse=coarse[ids]
        c=coarse[:,:3];r=coarse[:,3];confidence=coarse[:,4]
        p=r.clamp_min(.01).log2()
        for iteration in range(getattr(self,'rounds',7)):
            dist=torch.cdist(c,c)
            ids=(dist+torch.eye(len(c),device=c.device)*1e5).argmin(1)
            neighbors=dist.topk(13,largest=False).indices[:,1:]
            delta=c[:,None]-c[neighbors]
            rel=delta / (r[:,None,None]+r[neighbors,None]+.2)
            inputs=torch.cat((rel,rel.square().sum(2,keepdim=True),
                              (p[:,None]-p[neighbors])[:,:,None]/5,
                              confidence[neighbors,None],confidence[:,None,None].expand(-1,12,-1)),2)
            action=self.interaction(inputs.clamp(-5,5))
            proposal=(action[:,:,0:1].tanh()*delta*action[:,:,1:2].softmax(1)).sum(1)
            offsets=self.offsets[None]
            sf=samples(f,shape,h,c[:,None]+offsets*(r[:,None,None]*.5+1))
            wide=samples(f,shape,h,c[:,None]+offsets*(r[:,None,None]+3))
            x=torch.cat((sf/(r[:,None]+1),wide/(r[:,None]+3),(c-c[ids])/(r[:,None]+1),
                         p[:,None]/5,confidence[:,None],r[:,None]/32,p[ids,None]/5),1)
            move=self.local(x.clamp(-8,8))

            span=(r[:,None,None]*.65+1)
            probes=c[:,None]+offsets*span
            relative=probes[:,:,None]-c[neighbors][:,None]
            peer=(r[neighbors][:,None]-torch.linalg.vector_norm(relative,dim=-1)).amax(2)
            evidence=torch.cat((sf/(r[:,None]+1),peer/(r[:,None]+1),
                                p[:,None]/5,confidence[:,None],r[:,None]/32,
                                torch.full_like(confidence[:,None],iteration/6)),1)
            gap=self.gap_head(evidence.clamp(-8,8))
            relocate=(gap[:,:27].softmax(1)[:,:,None]*offsets).sum(1)*span[:,0]
            c=c+relocate+proposal+move[:,:3].tanh()*(r[:,None]+1)*.45
            p=p+move[:,3].tanh()*1.5+gap[:,27].tanh()*.5
            r=r*torch.exp(move[:,4].tanh()*.4)
        return c,r,p,confidence

    def forward(self,f,shape,h,coarse):
        c,r,p,_=self.positions(f,shape,h,coarse)
        near=self.pair(c,p)
        wall=samples(f,shape,h,c)
        scale=near.abs()+wall.abs()+1.e-8
        radius=scale*spline(self.readout,wall/scale)
        return torch.cat((c,radius.clamp_min(0)[:,None]),1)


class NeuralReadout(nn.Module):
    def __init__(self):
        super().__init__()
        self.network=nn.Sequential(nn.Linear(62,96),nn.SiLU(),nn.Linear(96,64),nn.SiLU(),nn.Linear(64,1))

    def features(self,c,r,p,confidence,wall,patch):
        distance=torch.cdist(c,c)+torch.eye(len(c),device=c.device)*1e5
        d,ids=distance.topk(12,largest=False)
        scale=(.5*r+.5*d[:,0]).clamp_min(.05)
        norm=scale[:,None]
        features=torch.cat((d/norm,wall[ids]/norm,(p[ids]-p[:,None])/5,r[ids]/norm,
                            (wall/scale)[:,None],(r/scale)[:,None],scale.log1p()[:,None],
                            p[:,None]/5,confidence[:,None],c.amax(1,keepdim=True)/140,
                            d.mean(1,keepdim=True)/16,patch/scale[:,None]),1)
        return features.clamp(-10,10),scale

    def forward(self,x,scale):
        return F.relu(self.network(x).flatten()+.35)*scale


def patch_samples(f,shape,h,c):
    axes=torch.eye(3,device=c.device)
    offsets=torch.cat((axes,-axes,axes[:1]*0))
    return samples(f,shape,h,c.round()[:,None]+offsets)


class PureHead(ParallelHead):
    def __init__(self):
        super().__init__()

        del self.direction,self.pref,self.readout
        self.regression=NeuralReadout()
    def forward(self,f,shape,h,base):
        c,r,p,confidence=self.positions(f,shape,h,base)
        x,s=self.regression.features(c,r,p,confidence,samples(f,shape,h,c),patch_samples(f,shape,h,c))
        return torch.cat((c,self.regression(x,s)[:,None]),1)


class Step(nn.Module):
    def __init__(self):
        super().__init__()
        self.edge=nn.Sequential(nn.Linear(9,32),nn.SiLU(),nn.Linear(32,12))
        self.site=nn.Sequential(nn.Linear(38,64),nn.SiLU(),nn.Linear(64,48),nn.SiLU(),nn.Linear(48,6))
        nn.init.zeros_(self.site[-1].weight);nn.init.zeros_(self.site[-1].bias)
        self.register_buffer("axes",torch.cat((torch.eye(3),-torch.eye(3))))

    def forward(self,f,shape,h,c,r,r0,iteration):
        scale=(r+.6).clamp_min(1)
        d=torch.cdist(c,c,compute_mode="donot_use_mm_for_euclid_dist")
        eye=torch.eye(len(c),device=c.device)*10000
        ids=(d-r[None,:]+eye).topk(12,largest=False).indices
        near=r[ids]
        dist=d.gather(1,ids)
        unit=(c[:,None]-c[ids])/(dist[:,:,None]+.01)
        wall=samples(f,shape,h,c)
        patch=samples(f,shape,h,c[:,None]+self.axes*(.55*scale[:,None,None]))
        reach=(r[:,None]+near+1)
        edge_in=torch.cat((unit, (dist/reach)[:,:,None],(near/reach)[:,:,None],
                           (wall[ids]/reach)[:,:,None],(wall[:,None]/reach)[:,:,None],
                           (dist/24)[:,:,None],(near/24)[:,:,None]),2)
        e=self.edge(edge_in.clamp(-6,6))
        repulse=(unit*e[:,:,:1].tanh()*e[:,:,1:2].softmax(1)).sum(1)
        spatial=torch.cat(((patch-wall[:,None])/scale[:,None],wall[:,None]/scale[:,None],
                           r[:,None]/24,r0[:,None]/24,(r-r0)[:,None]/scale[:,None],
                           c/144,torch.full_like(r[:,None],iteration/3)),1)
        out=self.site(torch.cat((spatial,e.amax(1),e.mean(1)),1).clamp(-8,8))
        gradient=(patch[:,:3]-patch[:,3:])/(scale[:,None]+1)
        move=out[:,:3].tanh()+repulse*out[:,3:4].tanh()+gradient*out[:,4:5].tanh()
        return c+move*scale[:,None]*.45, F.relu(r+out[:,5].tanh()*scale*.42)


class Refiner(nn.Module):
    def __init__(self):
        super().__init__()
        self.base=PureHead()
        self.base.rounds=3
        self.update=Step()

    def decode(self,f,shape,h,initial):
        c,r=initial[:,:3],initial[:,3]
        for i in range(3):
            c,r=self.update(f,shape,h,c,r,initial[:,3],i)
        return torch.cat((c,r[:,None]),1)

    def forward(self,f,shape,h,coarse):
        return self.decode(f,shape,h,self.base(f,shape,h,coarse))


class MarginalReadout(nn.Module):
    def __init__(self):
        super().__init__()
        self.edge = nn.Sequential(nn.Linear(8, 32), nn.SiLU(), nn.Linear(32, 16))
        self.node = nn.Sequential(nn.Linear(43, 64), nn.SiLU(), nn.Linear(64, 4))
        nn.init.zeros_(self.node[-1].weight)
        nn.init.zeros_(self.node[-1].bias)
        self.register_buffer("axes", torch.cat((torch.eye(3), -torch.eye(3))))

    def features(self, f, shape, h, b):
        c, r = b[:, :3], b[:, 3]
        scale = 1 + r
        wall = samples(f, shape, h, c)
        delta = (samples(f, shape, h, c[:, None] + self.axes * scale[:, None, None] * .45)
                 - wall[:, None]) / scale[:, None]
        dist = torch.cdist(c, c, compute_mode="donot_use_mm_for_euclid_dist")
        rank = dist - r[None, :] + 10000 * (torch.eye(len(c), device=c.device) + (r <= 0)[None, :])
        ids = rank.topk(12, largest=False).indices
        d, other = dist.gather(1, ids), r[ids]
        direction = (c[:, None] - c[ids]) / (.001 + d[:, :, None])
        x = torch.stack((d, other, wall[ids], r[:, None] + other - d, d-other), dim=2)
        edges = torch.cat((direction, x / scale[:, None, None]), dim=2)
        own = torch.cat((delta, c/144, (wall/scale)[:, None], r[:, None]/24), dim=1)
        return own.clamp(-8, 8), edges.clamp(-8, 8), direction

    def decode(self, b, features):
        own, edges, direction = features
        values = self.edge(edges)
        weights = values[:, :, 0].softmax(1) * values[:, :, 1].tanh()
        away = (direction * weights[:, :, None]).sum(1)
        action = self.node(torch.cat((own, values.amax(1), values.mean(1)), dim=1)).tanh()
        grad = own[:, :3] - own[:, 3:6]
        c, r = b[:, :3], b[:, 3]
        position = c + (1+r[:, None])*(away*action[:, :1] + grad*action[:, 1:2])
        radius = F.relu(r*(1+action[:, 2]) + action[:, 3])
        return torch.cat((position, radius[:, None]), dim=1)


class Predictor(nn.Module):
    def __init__(self):
        super().__init__()
        self.base = Refiner()
        self.readout = MarginalReadout()

    def forward(self, f, shape, h, coarse):
        b = self.base(f, shape, h, coarse)
        return self.readout.decode(b, self.readout.features(f, shape, h, b))


def encode_input(field,shape,h):
    sdf=F.interpolate(field.view(1,1,*shape[::-1]),(96,96,96),mode="trilinear",align_corners=True)
    return torch.cat(((sdf<0).half(),(sdf/(-24*h)).clamp(-1,1).half()),1)


class SlotEncoder(nn.Module):
    def __init__(self,k):
        super().__init__()
        self.features=nn.Sequential(nn.Conv3d(2,8,4,4),nn.SiLU(),
                                    nn.Conv3d(8,12,3,2,1),nn.SiLU(),
                                    nn.Conv3d(12,16,3,2,1),nn.SiLU())
        self.global_layer=nn.Sequential(nn.Linear(128,48),nn.SiLU(),nn.Linear(48,24))
        self.anchor=nn.Parameter(torch.zeros(k,5))
        self.slot=nn.Parameter(torch.randn(k,12)*.05)
        self.readout=nn.Sequential(nn.Linear(57,64),nn.SiLU(),nn.Linear(64,32),nn.SiLU(),nn.Linear(32,5))
        nn.init.zeros_(self.readout[-1].weight);nn.init.zeros_(self.readout[-1].bias)

    def forward(self,x):
        with torch.amp.autocast("cuda",dtype=torch.float16):
            feat=self.features(x)
            global_feat=self.global_layer(F.avg_pool3d(feat,3).flatten(1))
            base=self.anchor[None].expand(len(x),-1,-1)
            grid=(2*base[:,:,:3]-1)[:,:,None,None,:]
            local=F.grid_sample(feat,grid,align_corners=True,padding_mode="border")
            local=local[:,:,:,0,0].transpose(1,2)
            all_features=torch.cat((base,self.slot[None].expand(len(x),-1,-1),
                                    global_feat[:,None].expand(-1,len(self.slot),-1),local),2)
            output=base+self.readout(all_features).float()
        return torch.cat((output[:,:,:3].clamp(0,1),output[:,:,3:4].clamp_min(0),output[:,:,4:].clamp(0,1)),2)


class ContactCredit(nn.Module):
    def __init__(self):
        super().__init__()
        self.edge=nn.Sequential(nn.Linear(8,24),nn.SiLU(),nn.Linear(24,4))
        self.node=nn.Sequential(nn.Linear(12,32),nn.SiLU(),nn.Linear(32,5))
        nn.init.zeros_(self.node[-1].bias)
        nn.init.zeros_(self.node[-1].weight)
        self.register_buffer("axes",torch.cat((torch.eye(3),-torch.eye(3))))

    def forward(self,f,shape,h,b):
        initial=b[:,3]
        c,r=b[:,:3],initial
        active=initial>0
        for _ in range(3):
            scale=1+r
            probe=torch.cat((c[:,None],c[:,None]+self.axes*(scale[:,None,None]*.35)),1)
            patch=samples(f,shape,h,probe)
            wall=patch[:,0]
            gradient=(patch[:,1:4]-patch[:,4:])/(.70*scale[:,None])
            normal=F.normalize(gradient,dim=1,eps=.15)
            d=torch.cdist(c,c,compute_mode="donot_use_mm_for_euclid_dist")
            clearance,ids=(d-r[None,:]+10000*(torch.eye(len(c),device=c.device)+(~active)[None,:])).topk(8,largest=False)
            dist=d.gather(1,ids)
            other=r[ids]
            reach=1+r[:,None]+other
            direction=(c[:,None]-c[ids])/(.001+dist[:,:,None])
            align=(direction*normal[:,None]).sum(2)
            features=torch.stack(((r[:,None]-clearance)/reach,other/reach,
                    (r-wall)[:,None].expand_as(other)/reach,(other-wall[ids])/reach,
                    r[:,None].expand_as(other)/20,other/20,align,dist/reach),2)
            edge=self.edge(features.clamp(-6,6))
            w=edge[:,:,0].softmax(1)
            drift=(direction*(w*edge[:,:,1].tanh())[:,:,None]).sum(1)
            tangent=drift-(drift*normal).sum(1,keepdim=True)*normal
            state=torch.cat(((r/24)[:,None],(wall/scale)[:,None],(clearance[:,:2]/scale[:,None]).clamp(-5,5),
                    gradient.norm(dim=1,keepdim=True),((r-initial)/scale)[:,None],
                    edge.amax(1),edge[:,:,:2].mean(1)),1)
            a=self.node(state.clamp(-7,7)).tanh()
            move=drift*a[:,:1]+tangent*a[:,1:2]+normal*a[:,2:3]
            c=c+move*scale[:,None]*.6
            r=F.relu(r+r*a[:,3]*.35+a[:,4]*.5)*active
        return torch.cat((c,r[:,None]),1)


class ExclusiveCredit(nn.Module):
    def __init__(self):
        super().__init__()
        dirs=torch.cartesian_prod(*[torch.arange(-1,2)]*3).float()
        self.register_buffer("dirs",F.normalize(dirs[dirs.abs().sum(1)>0],dim=1))
        self.edge=nn.Sequential(nn.Linear(7,24),nn.SiLU(),nn.Linear(24,6))
        self.site=nn.Sequential(nn.Linear(18,32),nn.SiLU(),nn.Linear(32,5))
        nn.init.zeros_(self.site[-1].weight);nn.init.zeros_(self.site[-1].bias)
        self.strength=1.

    def prepare(self,f,shape,h,b):
        c,r=b[:,:3],b[:,3]
        scale=1+r
        d=torch.cdist(c,c,compute_mode="donot_use_mm_for_euclid_dist")
        room,ids=(d-r[None,:]+1e4*(torch.eye(len(b),device=b.device)+(r<=0)[None,:])).topk(8,largest=False)
        other=r[ids]
        probes=c[:,None]+r[:,None,None]*self.dirs
        signed=samples(f,shape,h,probes)/scale[:,None]
        wall=samples(f,shape,h,c)
        gain=other[:,None]-(probes[:,:,None]-c[ids][:,None]).norm(dim=3)
        hidden=gain.amax(2)/scale[:,None]
        normal=(self.dirs*signed[:,:,None]).mean(1)
        shadow=(self.dirs*hidden.sigmoid()[:,:,None]).mean(1)
        dirs=(c[:,None]-c[ids])/(d.gather(1,ids)[:,:,None]+.001)
        x=torch.stack(((r[:,None]-room)/(scale[:,None]+other),other/scale[:,None],
                       (wall[ids]-other)/(1+other),other/16,room/scale[:,None],
                       (dirs*normal[:,None]).sum(2),(dirs*shadow[:,None]).sum(2)),2)
        stat=torch.stack((r/20,wall/scale,room[:,0]/scale,hidden.amax(1),hidden.mean(1),
                          signed.amin(1),signed.mean(1),signed.amax(1),normal.norm(dim=1),
                          shadow.norm(dim=1),c.amax(1)/144,r.log1p()/3),1)
        return x.clamp(-6,6),stat.clamp(-6,6),dirs,normal,shadow

    def decode(self,b,features,alpha=1.):
        x,stat,dirs,normal,shadow=features
        edges=self.edge(x)
        action=self.site(torch.cat((stat,edges.amax(1)),1)).tanh()
        away=(dirs*(edges[:,:,0].softmax(1)*edges[:,:,1].tanh())[:,:,None]).sum(1)
        tangent=away-(away*F.normalize(normal,dim=1)).sum(1,keepdim=True)*F.normalize(normal,dim=1)
        c,r=b[:,:3],b[:,3]
        move=(away*action[:,:1]+tangent*action[:,1:2]+normal*action[:,2:3]+shadow*action[:,3:4])*.55
        center=c+(1+r[:,None])*alpha*move
        radius=r*torch.exp(.145*alpha*action[:,4])
        return torch.cat((center,radius[:,None]),1)

    def forward(self,f,shape,h,b):
        return self.decode(b,self.prepare(f,shape,h,b),self.strength)




import numpy as np
import warp as wp


@wp.func
def edge(a: wp.vec3d, b: wp.vec3d, y: wp.float64, z: wp.float64):
    return (b[1]-a[1])*(z-a[2]) - (b[2]-a[2])*(y-a[1])


@wp.func
def included(e: wp.float64, a: wp.vec3d, b: wp.vec3d):
    return e > 0.0 or (e == 0.0 and (b[2] > a[2] or (b[2] == a[2] and b[1] < a[1])))


@wp.kernel
def crossings(points: wp.array[wp.vec3], faces: wp.array[int], origin: wp.vec3i,
              size: wp.vec3i, h: wp.float64, counts: wp.array[int]):
    face = wp.tid()
    a = wp.vec3d(points[faces[3*face]]) / h
    b = wp.vec3d(points[faces[3*face+1]]) / h
    c = wp.vec3d(points[faces[3*face+2]]) / h
    area = edge(a,b,c[1],c[2])
    if area == 0.0:
        return
    if area < 0.0:
        tmp = b
        b = c
        c = tmp
        area = -area
    lo_y = wp.max(origin[1],int(wp.ceil(wp.min(a[1],wp.min(b[1],c[1])))))
    hi_y = wp.min(origin[1]+size[1]-1,int(wp.floor(wp.max(a[1],wp.max(b[1],c[1])))))
    lo_z = wp.max(origin[2],int(wp.ceil(wp.min(a[2],wp.min(b[2],c[2])))))
    hi_z = wp.min(origin[2]+size[2]-1,int(wp.floor(wp.max(a[2],wp.max(b[2],c[2])))))
    for z in range(lo_z, hi_z+1):
        for y in range(lo_y, hi_y+1):
            fy = wp.float64(y)
            fz = wp.float64(z)
            ea = edge(b,c,fy,fz)
            eb = edge(c,a,fy,fz)
            ec = edge(a,b,fy,fz)
            if included(ea,b,c) and included(eb,c,a) and included(ec,a,b):
                x = (ea*a[0]+eb*b[0]+ec*c[0])/area
                first = wp.max(0, int(wp.ceil(x))-origin[0])
                if first < size[0]:
                    wp.atomic_add(counts, first+size[0]*((y-origin[1])+size[1]*(z-origin[2])),1)


@wp.kernel
def fill_signs(size: wp.vec3i, counts: wp.array[int]):
    col = wp.tid()
    parity = int(0)
    for i in range(size[0]):
        pos = i+size[0]*col
        parity = (parity + counts[pos]) & 1
        counts[pos] = 1-2*parity


@wp.kernel
def seed_tiles(mesh: wp.uint64, tiles: wp.vec3i, origin: wp.vec3i, h: float, band: float,
               bounds: wp.array[float]):
    tid = wp.tid()
    tile = wp.vec3i(tid%tiles[0], (tid//tiles[0])%tiles[1], tid//(tiles[0]*tiles[1]))
    center = (wp.vec3(tile*4+origin)+wp.vec3(1.5))*h

    margin = 2.61*h
    q = wp.mesh_query_point_no_sign(mesh,center,band+margin)
    bound = float(-1.0)
    if q.result:
        nearest = wp.mesh_eval_position(mesh,q.face,q.u,q.v)
        bound = wp.min(band,wp.length(center-nearest)+margin)
    bounds[tid] = bound


@wp.kernel
def distances(mesh: wp.uint64, size: wp.vec3i, tiles: wp.vec3i, origin: wp.vec3i, h: float,
              band: float, bounds: wp.array[float], signs: wp.array[int], field: wp.array[float]):
    tid = wp.tid()
    i = tid%size[0]
    j = (tid//size[0])%size[1]
    k = tid//(size[0]*size[1])
    p = wp.vec3(wp.vec3i(i,j,k)+origin)*h
    bound = bounds[i//4+tiles[0]*(j//4+tiles[1]*(k//4))]
    value = band
    if bound > 0.0:
        q = wp.mesh_query_point_no_sign(mesh, p, bound)
        if q.result:
            nearest = wp.mesh_eval_position(mesh,q.face,q.u,q.v)
            value = wp.min(band,wp.length(nearest-p))
    field[tid] = float(signs[tid])*value



@wp.kernel
def tile_coords(dims:wp.vec3i,points:wp.array[wp.vec3i]):
    t=wp.tid()
    points[t]=wp.vec3i(t%dims[0],(t//dims[0])%dims[1],t//(dims[0]*dims[1]))*8

@wp.kernel
def write_field(mesh:wp.uint64,size:wp.vec3i,tiles:wp.vec3i,origin:wp.vec3i,h:float,band:float,
                bounds:wp.array[float],signs:wp.array[int],vol:wp.uint64):
    t=wp.tid()
    i=t%size[0]
    j=(t//size[0])%size[1]
    k=t//(size[0]*size[1])
    p=wp.vec3(wp.vec3i(i,j,k)+origin)*h
    bound=bounds[i//4+tiles[0]*(j//4+tiles[1]*(k//4))]
    value=band
    if bound>0.0:
        q=wp.mesh_query_point_no_sign(mesh,p,bound)
        if q.result:
            nearest=wp.mesh_eval_position(mesh,q.face,q.u,q.v)
            value=wp.min(band,wp.length(nearest-p))
    wp.volume_store_f(vol,i,j,k,float(signs[t])*value)

@wp.kernel
def unpack(vol:wp.uint64,size:wp.vec3i,out:wp.array[float]):
    t=wp.tid()
    out[t]=wp.volume_lookup_f(vol,t%size[0],(t//size[0])%size[1],t//(size[0]*size[1]))

def upload(mesh):
    return (wp.array(np.ascontiguousarray(mesh.vertices,dtype='f'),dtype=wp.vec3,device='cuda:0'),
            wp.array(np.ascontiguousarray(mesh.faces,dtype='i').ravel(),dtype=int,device='cuda:0'))

def generate(uploaded,o,h,shape,mark):
    dev='cuda:0'; v,f=uploaded;mesh=wp.Mesh(points=v,indices=f)
    size=wp.vec3i(*map(int,shape));start=wp.vec3i(*map(int,o));n=int(np.prod(shape))
    dims=tuple((d+7)//8 for d in shape);nt=int(np.prod(dims));pts=wp.empty(nt,dtype=wp.vec3i,device=dev)
    wp.launch(tile_coords,nt,inputs=[wp.vec3i(*dims),pts],device=dev)
    band=h*max(shape)
    vol=wp.Volume.allocate_by_tiles(pts,voxel_size=h,translation=tuple(float(a)*h for a in o),bg_value=float(band),device=dev)
    ts=tuple((d+3)//4 for d in shape); tiles=wp.vec3i(*ts)
    signs=wp.zeros(n,dtype=int,device=dev);bounds=wp.empty(int(np.prod(ts)),dtype=float,device=dev)
    flat=wp.empty(n,dtype=float,device=dev)
    if mark:mark('bvh_alloc')
    wp.launch(crossings,len(f)//3,inputs=[v,f,start,size,wp.float64(h),signs],device=dev)
    wp.launch(fill_signs,shape[1]*shape[2],inputs=[size,signs],device=dev)
    if mark:mark('voxel_sign')
    wp.launch(seed_tiles,len(bounds),inputs=[mesh.id,tiles,start,h,band,bounds],device=dev)
    wp.launch(write_field,n,inputs=[mesh.id,size,tiles,start,h,band,bounds,signs,vol.id],device=dev)
    if mark:mark('sdf')
    wp.launch(unpack,n,inputs=[vol.id,size,flat],device=dev)
    result=torch.from_dlpack(flat)
    if mark:mark('vdb_read')
    return result


class Pipeline:
    def __init__(self, directory, variant="compact_balanced_fused"):
        if not torch.cuda.is_available():
            raise RuntimeError("A CUDA-enabled PyTorch installation and an NVIDIA GPU are required.")
        def load(name):
            return torch.load(directory/name,map_location="cuda:0",weights_only=True)
        state=load("encoder.pt")
        self.encoder=SlotEncoder(len(state["anchor"])).cuda().eval()
        self.encoder.load_state_dict(state)
        self.head=Predictor().cuda().eval()
        self.head.load_state_dict(load("calibrated.pt"))
        self.contact=ContactCredit().cuda().eval()
        self.contact.load_state_dict(load("contact.pt"))
        self.exclusive=ExclusiveCredit().cuda().eval()
        state=load(variant+".pt")
        self.exclusive.load_state_dict(state["net"])
        self.exclusive.strength=state["alpha"]
        self.key=None


import cupy as cp
import numpy as np
import torch

_kernel=cp.RawKernel(r"""
__device__ float index_coord(float p, float inv, int n) {
    float g=__fsub_rn(__fmul_rn(__fmul_rn(2.f,p),inv),1.f);
    float x=((g+1.f)*0.5f)*(n-1);
    return fminf(float(n-1),fmaxf(0.f,x));
}
extern "C" __global__ void sample_field(const long long* header, const float* scale,
                                         const float* pos, float* out, int n) {
    int k=blockIdx.x*blockDim.x+threadIdx.x;
    if(k>=n) return;
    const float* f=reinterpret_cast<const float*>(header[0]);
    int nx=header[1],ny=header[2],nz=header[3];
    float x=index_coord(pos[3*k],scale[0],nx);
    float y=index_coord(pos[3*k+1],scale[1],ny);
    float z=index_coord(pos[3*k+2],scale[2],nz);
    int i=(int)x,j=(int)y,l=(int)z;
    float wx[2]={float(i+1)-x,x-i},wy[2]={float(j+1)-y,y-j},wz[2]={float(l+1)-z,z-l};
    float acc=0.f;
    #pragma unroll
    for(int dz=0;dz<2;dz++)
      #pragma unroll
      for(int dy=0;dy<2;dy++)
        #pragma unroll
        for(int dx=0;dx<2;dx++)
          if(i+dx<nx && j+dy<ny && l+dz<nz) {
            float weight=(wx[dx]*wy[dy])*wz[dz];
            acc=fmaf(f[i+dx+nx*(j+dy+ny*(l+dz))],weight,acc);
          }
    out[k]=acc*scale[3];
}
""","sample_field")

class Grid:
    def __init__(self,device):
        self.header=torch.empty(4,device=device,dtype=torch.int64)
        self.scale=torch.empty(4,device=device,dtype=torch.float32)

    def update(self,field,shape,h):
        self.header.copy_(torch.tensor((field.data_ptr(),*shape),dtype=torch.int64))
        inv=[1/(n-1) for n in shape]
        self.scale.copy_(torch.tensor([*inv,-1.0/h],dtype=torch.float32))

    def sample_voxels(self,points):
        p=points.contiguous()
        out=torch.empty(p.shape[:-1],device=p.device,dtype=p.dtype)
        n=out.numel()
        with cp.cuda.Stream.from_external(torch.cuda.current_stream()):
            _kernel(((n+255)//256,),(256,),(np.uint64(self.header.data_ptr()),np.uint64(self.scale.data_ptr()),
                np.uint64(p.data_ptr()),np.uint64(out.data_ptr()),np.int32(n)))
        return out

class FlexiblePipeline(Pipeline):
    def __init__(self,directory,execution="auto"):
        super().__init__(directory)
        self.execution=execution
        self.grid=Grid('cuda')
        self.graph=None
        self.seen_one=False
        self.dims=torch.empty(3,device='cuda')
        self.offset=torch.empty(3,device='cuda',dtype=torch.int32)
        self.spacing=torch.empty((),device='cuda')

    def predict_encoded(self,encoded):
        raw=self.encoder(encoded)[0]
        coarse=torch.cat((raw[:,:3]*self.dims,raw[:,3:4]*self.dims.max(),raw[:,4:]),1)
        # Sampling reads the live field address, grid dimensions and scale on device.
        balls=self.head(self.grid,None,None,coarse)
        balls=self.contact(self.grid,None,None,balls)
        balls=self.exclusive(self.grid,None,None,balls)
        return torch.cat((balls[:,:3]+self.offset,balls[:,3:]),1)*self.spacing

    def capture(self,encoded):
        self.encoded=encoded.clone()
        stream=torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            self.predict_encoded(self.encoded)
        torch.cuda.current_stream().wait_stream(stream)
        graph=torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph,stream=stream):
            self.output=self.predict_encoded(self.encoded)
        self.graph=graph

    @torch.inference_mode()
    def spheres(self,field,offset,spacing,shape):
        encoded=encode_input(field,shape,spacing)
        self.grid.update(field,shape,spacing)
        self.dims.copy_(torch.tensor([n-1 for n in shape],dtype=torch.float32))
        self.offset.copy_(torch.as_tensor(offset,dtype=torch.int32))
        self.spacing.fill_(float(spacing))
        use_graph=self.execution=='shared' or (self.execution=='auto' and self.seen_one)
        if use_graph:
            if self.graph is None:
                self.capture(encoded)
            else:
                self.encoded.copy_(encoded)
            self.graph.replay()
            result=self.output
        else:
            result=self.predict_encoded(encoded)
        self.seen_one=True

        balls=result.cpu().numpy()
        return np.ascontiguousarray(balls[balls[:,3]>0])



def trilinear(field,shape,h,p):
    grid=(p*p.new_tensor([2/(n-1) for n in shape])-1).reshape(1,1,1,-1,3)
    return F.grid_sample(field.view(1,1,*shape[::-1]),grid,align_corners=True,padding_mode="border").reshape(p.shape[:-1])/-h

def objective(b,b0,f,shape,h,solid,probes):
    c,r=b[:,:3],b[:,3]
    volume=(4*math.pi/3)*r.pow(3)
    volume0=(4*math.pi/3)*b0[:,3].pow(3).sum()
    denom=torch.maximum(b.new_tensor(float(max(solid,32))),volume0*.5)
    d=torch.cdist(c,c,compute_mode='donot_use_mm_for_euclid_dist').clamp_min(1e-4)
    ri,rj=r[:,None],r[None,:]
    depth=(ri+rj-d).clamp_min(0)
    partial=(math.pi/12)*depth.square()*(d*d+2*d*(ri+rj)-3*(ri-rj).square())/d
    lens=torch.where(d<=(ri-rj).abs(),(4*math.pi/3)*torch.minimum(ri,rj).pow(3),partial.clamp_min(0))
    redundant=lens.triu(1).sum()/denom
    sites=c[:,None]+r[:,None,None]*probes
    clearance=trilinear(f,shape,h,sites)
    leak=((-clearance/.28).sigmoid().mean(1)*volume).sum()/denom
    wall=trilinear(f,shape,h,c)
    exit_depth=(((r-wall).relu()/(1+r)).square()*volume).sum()/denom
    trust=((c-b0[:,:3]).square().sum(1)+(r-b0[:,3]).square())/(1+b0[:,3]).square()
    return -volume.sum()/denom+4*redundant+6*leak+.65*exit_depth+.15*trust.mean()

def optimizer(m):
    return torch.optim.AdamW([{'params':m.contact.parameters(),'lr':1.5e-5},{'params':m.exclusive.parameters(),'lr':8e-5}],weight_decay=1e-5)

def snapshot(m):
    return [p.detach().clone() for net in (m.contact,m.exclusive) for p in net.parameters()]

@torch.no_grad()
def blend(m,start,end,scale):
    for p,a,b in zip([p for net in (m.contact,m.exclusive) for p in net.parameters()],start,end):
        p.copy_(a.lerp(b,scale))


def stats(b,field,shape):
    dims=np.array(shape);b=np.asarray(b,dtype=float);b=b[b[:,3]>0]
    lo=np.zeros(3,dtype=int);hi=dims.copy()
    if len(b):
        lo=np.minimum(lo,np.floor((b[:,:3]-b[:,3:]).min(0)).astype(int))
        hi=np.maximum(hi,np.ceil((b[:,:3]+b[:,3:]).max(0)).astype(int)+1)
    grid=np.zeros(tuple((hi-lo)[::-1]),dtype=np.uint16)
    for ball in b:
        center=ball[:3]-lo;r=ball[3]
        start=np.ceil(center-r).astype(int);end=np.floor(center+r).astype(int)+1
        if np.any(end<=start):continue
        dx,dy,dz=[(np.arange(i,j)-p)**2 for i,j,p in zip(start,end,center)]
        grid[start[2]:end[2],start[1]:end[1],start[0]:end[0]]+=(dz[:,None,None]+dy[None,:,None]+dx[None,None,:])<=r*r
    truth=field.reshape(tuple(dims[::-1]))<0
    sliced=grid[tuple(slice(-lo[i],dims[i]-lo[i]) for i in (2,1,0))]
    solid=np.count_nonzero(truth);union=np.count_nonzero(grid)
    hits=np.count_nonzero((sliced>0)&truth);dup=np.count_nonzero(grid>1)
    return dict(leaves=len(b),interior_voxels=int(solid),union_voxels=int(union),hit_voxels=int(hits),repeat_voxels=int(dup),
        coverage=100*hits/solid if solid else None,leakage=100*(union-hits)/union if union else None,duplicate=100*dup/union if union else None)

def cpu_field(mesh, origin, spacing, shape, workers):
    device = "cpu"
    wp.load_module(device=device)
    points = wp.array(np.asarray(mesh.vertices, dtype="f"), dtype=wp.vec3, device=device)
    faces = wp.array(np.asarray(mesh.faces, dtype="i").ravel(), dtype=int, device=device)
    bvh = wp.Mesh(points=points, indices=faces)
    band = spacing * max(shape)

    def slab(bounds):
        start, stop = bounds
        dims = (shape[0], shape[1], stop - start)
        size = wp.vec3i(*map(int, dims))
        offset = wp.vec3i(int(origin[0]), int(origin[1]), int(origin[2])+start)
        tiles = tuple((n+3)//4 for n in dims)
        tile_dims = wp.vec3i(*map(int, tiles))
        n = int(np.prod(dims))
        signs = wp.zeros(n, dtype=int, device=device)
        limits = wp.empty(int(np.prod(tiles)), dtype=float, device=device)
        result = wp.empty(n, dtype=float, device=device)
        wp.launch(crossings, len(faces)//3, inputs=[points, faces, offset, size, wp.float64(spacing), signs], device=device)
        wp.launch(fill_signs, dims[1]*dims[2], inputs=[size, signs], device=device)
        wp.launch(seed_tiles, len(limits), inputs=[bvh.id, tile_dims, offset, spacing, band, limits], device=device)
        wp.launch(distances, n, inputs=[bvh.id, size, tile_dims, offset, spacing, band, limits, signs, result], device=device)
        return result.numpy().copy()

    edges = np.linspace(0, shape[2], min(workers,shape[2])+1, dtype=int).tolist()
    with ThreadPoolExecutor(max_workers=len(edges)-1) as pool:
        return np.concatenate(list(pool.map(slab, zip(edges, edges[1:]))))


def mesh_grid(path, record=None):
    mesh = trimesh.load(path, force="mesh", process=True)
    if not len(mesh.faces) or not np.isfinite(mesh.vertices).all() or mesh.extents.max() <= 0:
        raise ValueError(f"Invalid triangle mesh: {path}")
    if record and "origin" in record:
        return mesh, np.array(record["origin"], dtype="i"), float(record["voxel_size"]), tuple(record["shape"])
    spacing = float(mesh.extents.max()) * 1.1 / 140
    origin = np.floor(mesh.bounds[0]/spacing).astype("i")-8
    shape = np.ceil(mesh.bounds[1]/spacing).astype(int)+9-origin
    return mesh, origin, spacing, tuple(map(int,shape))


def voxelize(info, args):
    mesh, origin, spacing, shape = info
    if args.backend == "cpu":
        return cpu_field(mesh, origin, spacing, shape, args.workers)
    return generate(upload(mesh), origin, spacing, shape, None).cpu().numpy()


@contextmanager
def new_output(path):
    """Publish only a complete result and preserve previous runs."""
    path = path.resolve()
    if path.exists():
        raise FileExistsError(f"Choose a new output directory: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = Path(tempfile.mkdtemp(prefix=path.name+".", dir=path.parent))
    try:
        yield temp
        temp.rename(path)
    finally:
        if temp.exists():
            shutil.rmtree(temp)


def read_records(path):
    return [json.loads(line) for line in path.read_text("utf-8-sig").splitlines() if line.strip()]


def prepare(args):
    base = args.data.resolve()
    manifest = base/"manifest.jsonl"
    if manifest.is_file():
        records = read_records(manifest)
    else:
        records = []
        for split in ("train","test"):
            for p in sorted((base/split).rglob("*")):
                if p.is_file() and p.suffix.lower()==".obj":
                    records.append(dict(id=p.relative_to(base/split).with_suffix("").as_posix(),path=str(p.relative_to(base)),split=split))
    keys = [(r["split"],r["id"]) for r in records]
    if set(k[0] for k in keys)!={"train","test"} or len(set(keys))!=len(keys):
        raise ValueError("Expected unique model IDs in nonempty train and test splits.")
    used = {"train":set(), "test":set()}
    selected = []
    for split in ("train","test"):
        subset = [r for r in records if r["split"]==split]
        selected.extend(subset[:args.limit_per_split])
    with new_output(args.out) as out, (out/"index.jsonl").open("w",encoding="utf8") as index:
        for i,r in enumerate(selected):
            path = base/r["path"]
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            if r.get("sha256",digest)!=digest:
                raise ValueError(f"Mesh checksum mismatch: {path}")
            used[r["split"]].add(digest)
            info = mesh_grid(path,r)
            field = voxelize(info,args)
            if not np.isfinite(field).all():
                raise ValueError(f"Invalid distance field: {path}")
            filename = f"{i:05d}.npy"
            np.save(out/filename,field)
            rec = dict(id=r["id"], split=r["split"], parent=r.get("parent",r["id"]), file=filename,
                       obj=str(path.resolve()), sha256=digest, origin=info[1].tolist(),
                       voxel_size=info[2], shape=list(info[3]),backend=args.backend)
            index.write(json.dumps(rec,ensure_ascii=False)+"\n")
            if (i+1)%100==0: print("Prepared",i+1,flush=True)
        if used["train"] & used["test"]:
            raise ValueError("Identical OBJ content occurs in both splits.")


def cuda_field(directory, r):
    return torch.from_numpy(np.load(directory/r["file"],allow_pickle=False)).cuda()


@torch.no_grad()
def training_targets(pipe, field, r):
    shape, h = tuple(r["shape"]),r["voxel_size"]
    dims = field.new_tensor(shape)-1
    raw = pipe.encoder(encode_input(field,shape,h))[0]
    coarse = torch.cat((raw[:,:3]*dims, raw[:,3:4]*dims.max(), raw[:,4:]),1)
    base = pipe.head(field,shape,h,coarse)
    ref = pipe.exclusive(field,shape,h,pipe.contact(field,shape,h,base))
    return base,ref,int((field<0).sum())


def train(args):
    global samples
    samples = sample
    torch.manual_seed(95571)
    records = [r for r in read_records(args.data/"index.jsonl") if r["split"]=="train"]
    if not records: raise ValueError("No training records.")
    pipe = Pipeline(args.weights)
    pipe.head.base.base.leaf_budget = args.k
    pipe.encoder.requires_grad_(False)
    pipe.head.requires_grad_(False)
    pipe.contact.train()
    pipe.exclusive.train()
    opt = optimizer(pipe)
    initial = snapshot(pipe)
    probes = []
    for i in range(4):
        q = torch.quasirandom.SobolEngine(3,scramble=True,seed=931+i).draw(64).cuda()
        z=q[:,0]*2-1
        theta=q[:,1]*2*math.pi
        xy=(1-z*z).sqrt()
        probes.append(q[:,2:].pow(1/3)*torch.stack((xy*theta.cos(),xy*theta.sin(),z),1))
    with new_output(args.out) as out:
        with tempfile.TemporaryDirectory(dir=out) as scratch:
            targets = Path(scratch)
            for i,r in enumerate(records):
                f = cuda_field(args.data,r)
                b,ref,solid = training_targets(pipe,f,r)
                np.savez(targets/f"{i}.npz",base=b.cpu().numpy(),ref=ref.cpu().numpy(),solid=solid)
            samples = trilinear
            for epoch in range(1,args.epochs+1):
                order = list(range(len(records)))
                random.Random(95571+epoch).shuffle(order)
                total = 0.
                for pos,i in enumerate(order):
                    r = records[i]
                    f = cuda_field(args.data,r)
                    sh,h = tuple(r["shape"]),r["voxel_size"]
                    with np.load(targets/f"{i}.npz") as t:
                        b=torch.from_numpy(t["base"]).cuda()
                        ref=torch.from_numpy(t["ref"]).cuda()
                        pred=pipe.exclusive(f,sh,h,pipe.contact(f,sh,h,b))
                        loss=objective(pred,ref,f,sh,h,int(t["solid"]),probes[(pos+epoch)%4])
                    batch_size=min(8,len(order)-(pos//8)*8)
                    (loss/batch_size).backward()
                    total+=loss.item()
                    if (pos+1)%8==0 or pos+1==len(order):
                        params=list(pipe.contact.parameters())+list(pipe.exclusive.parameters())
                        torch.nn.utils.clip_grad_norm_(params,.5,error_if_nonfinite=True)
                        opt.step()
                        opt.zero_grad(set_to_none=True)
                print(f"Epoch {epoch}, mean objective {total/len(order):.6f}",flush=True)
            blend(pipe,initial,snapshot(pipe),args.blend)
            bias = calibrate(pipe,records,targets,args.data)
        for name in ("encoder.pt","calibrated.pt"):
            shutil.copyfile(args.weights/name,out/name)
        torch.save(pipe.contact.state_dict(),out/"contact.pt")
        torch.save(dict(net=pipe.exclusive.state_dict(),alpha=pipe.exclusive.strength),out/"compact_balanced_fused.pt")
        (out/"training.json").write_text(json.dumps(dict(k=args.k,epochs=args.epochs,blend=args.blend,
            training_instances=len(records),radius_bias=bias),indent=2))


@torch.no_grad()
def calibrate(pipe, records, targets, directory):
    groups = {}
    for i,r in enumerate(records): groups.setdefault(r["parent"],[]).append(i)
    shifts = [-.04,0.,.025,.05,.075,.10,.125,.15,.175,.20,.25]
    totals = np.zeros((len(shifts)+1,3))
    count=0
    for ids in groups.values():
        ids=sorted(ids,key=lambda i:hashlib.sha256(("radius-calibration-17:"+records[i]["id"]).encode()).digest())
        for i in ids[:2]:
            r=records[i]
            f=cuda_field(directory,r)
            sh,h=tuple(r["shape"]),r["voxel_size"]
            with np.load(targets/f"{i}.npz") as t:
                b=pipe.contact(f,sh,h,torch.from_numpy(t["base"]).cuda())
                ref=t["ref"]
            net=pipe.exclusive
            feat=net.prepare(f,sh,h,b)
            x,stat=feat[:2]
            logits=net.site(torch.cat((stat,net.edge(x).amax(1)),1))[:,4]
            centers=net.decode(b,feat,net.strength)[:,:3]
            field=f.cpu().numpy()
            for j,shift in enumerate([*shifts,None]):
                if shift is None: balls=ref
                else:
                    radii=b[:,3]*torch.exp(.145*net.strength*(logits+shift).tanh())
                    balls=torch.cat((centers,radii[:,None]),1).cpu().numpy()
                m=stats(balls,field,sh)
                totals[j]+=[m[key] or 0. for key in ("coverage","leakage","duplicate")]
            count+=1
    means=totals/count
    ref=means[-1]
    def cost(j):
        c,l,d=means[j]
        return max(0,ref[0]-c-.10,l-ref[1]-.15,d-ref[2]-.15),-(c-1.3*d-2*l),abs(shifts[j])
    bias=shifts[min(range(len(shifts)),key=cost)]
    pipe.exclusive.site[2].bias[4]+=bias
    return bias


def pack(dll, sdf, shape, origin, spacing, budget, workers=1):
    dims = np.asarray(shape, dtype=np.int32)
    offset = np.ascontiguousarray(origin, dtype=np.int32)
    field = np.ascontiguousarray(sdf, dtype=np.float32)
    if dims.shape != (3,) or offset.shape != (3,) or np.any(dims <= 0) or budget < 0:
        raise ValueError('Invalid grid dimensions, origin, or sphere budget')
    if field.size != int(np.prod(dims,dtype=np.int64)):
        raise ValueError('SDF length does not match grid dimensions')
    counts = np.empty(3, dtype=np.int32)
    times = np.empty(3, dtype=np.float64)
    balls = np.empty((budget, 4), dtype=np.float32)
    args = (field.ctypes.data, dims.ctypes.data, offset.ctypes.data, spacing, budget, workers,
            times.ctypes.data, counts.ctypes.data, balls.ctypes.data)
    tree = dll.ist_build_isa(*args, 2)
    if not tree:
        raise RuntimeError('IST construction failed')
    if counts[0] != counts[2] or not 0 <= counts[0] <= budget:
        dll.ist_free(tree)
        raise RuntimeError('IST returned inconsistent leaf counts')
    return tree, balls[:counts[0]], times

def tree_arrays(dll, tree, balls):
    n = dll.tree_count(tree)
    nodes = np.empty((n,4), 'f')
    children = np.empty((n,4), 'i')
    ranges = np.empty((n,2), 'i')
    ids = np.empty(len(balls), 'i')
    secondary = np.empty(len(balls), 'f')
    assigned = np.empty(len(balls), 'i')
    dll.tree_read(tree, nodes.ctypes.data, children.ctypes.data, ranges.ctypes.data, ids.ctypes.data)
    dll.secondary(tree, secondary.ctypes.data, assigned.ctypes.data)
    return dict(balls=balls, nodes=nodes, children=children, ranges=ranges, ids=ids,
                secondary=secondary, assigned=assigned)



class HostTree:
    def __init__(self):
        directory=HERE/"cpp"
        self.dll_path=os.add_dll_directory(str(directory))
        self.lib=ct.CDLL(str(directory/"review_fast.dll"))
        ptr=ct.c_void_p
        for name,params,result in [
            ("tree_make",[ptr,ct.c_int],ptr),("tree_count",[ptr],ct.c_int),
            ("tree_read",[ptr]*5,None),("tree_free",[ptr],None),
            ("cpu_greedy",[ptr,ct.c_int,ct.c_int,ct.c_int,ptr,ct.c_float,ct.c_int,ct.c_int,ptr],ct.c_int)]:
            function=getattr(self.lib,name)
            function.argtypes, function.restype=params,result

    def greedy(self,field,origin,h,shape,k):
        ptr=ct.c_void_p
        lib=ct.CDLL(str(HERE/"cpp/istbench_fast.dll"))
        for name,params,result in [
            ("ist_build_isa",[ptr,ptr,ptr,ct.c_float,ct.c_int,ct.c_int,ptr,ptr,ptr,ct.c_int],ptr),
            ("tree_count",[ptr],ct.c_int),("tree_read",[ptr]*5,None),("secondary",[ptr]*3,None),("ist_free",[ptr],None)]:
            fn=getattr(lib,name)
            fn.argtypes,fn.restype=params,result
        tree,balls,_=pack(lib,field,shape,origin,h,k)
        try: return tree_arrays(lib,tree,balls)
        finally: lib.ist_free(tree)

    def arrays(self,balls):
        if not np.isfinite(balls).all() or (balls[:,3]<=0).any():
            raise ValueError("Invalid leaf sphere")
        balls=np.ascontiguousarray(balls,dtype="f")
        if not len(balls):
            return dict(balls=balls,nodes=np.empty((0,4),"f"),children=np.empty((0,4),"i"),
                        ranges=np.empty((0,2),"i"),ids=np.empty(0,"i"))
        tree=self.lib.tree_make(balls.ctypes.data,len(balls))
        if not tree: raise RuntimeError("Could not build host hierarchy")
        try:
            n=self.lib.tree_count(tree)
            nodes=np.empty((n,4),"f")
            children=np.empty((n,4),"i")
            ranges=np.empty((n,2),"i")
            ids=np.empty(len(balls),"i")
            self.lib.tree_read(tree,*(a.ctypes.data for a in (nodes,children,ranges,ids)))
            return dict(balls=balls,nodes=nodes,children=children,ranges=ranges,ids=ids)
        finally:
            self.lib.tree_free(tree)


def load_predictor(args):
    mdl=FlexiblePipeline(args.weights)
    mdl.head.base.base.leaf_budget=args.k
    return mdl


def test(args):
    records=[r for r in read_records(args.data/"index.jsonl") if r["split"]=="test"]
    if not records: raise ValueError("No test records.")
    mdl=load_predictor(args)
    host=HostTree()
    metrics=[]
    with new_output(args.out) as out:
        for method in (["ml","ist"] if args.compare_ist else ["ml"]):
            (out/method).mkdir()
        for i,r in enumerate(records):
            field=np.load(args.data/r["file"])
            sh,h,o=tuple(r["shape"]),r["voxel_size"],np.array(r["origin"],dtype="i")
            methods={"ml":host.arrays(mdl.spheres(torch.from_numpy(field).cuda(),o,h,sh))}
            if args.compare_ist: methods["ist"]=host.greedy(field,o,h,sh,args.k)
            for method,arrays in methods.items():
                balls=arrays["balls"]
                relative=f"{method}/{i:05d}.npz"
                np.savez(out/relative,**arrays,obj=r["obj"],model=r["id"])
                grid=balls.astype(float)/h
                grid[:,:3]-=o
                m=stats(grid,field,sh)
                metrics.append(dict(model=r["id"],method=method,tree=relative,leaves=len(balls),
                                   **{k:m[k] for k in ("coverage","leakage","duplicate")}))
        with (out/"per_model.csv").open("w",encoding="utf-8-sig",newline="") as f:
            writer=csv.DictWriter(f,fieldnames=metrics[0].keys())
            writer.writeheader()
            writer.writerows(metrics)
        summary={}
        for method in methods:
            rows=[m for m in metrics if m["method"]==method]
            summary[method]={"models":len(rows)}
            for key in ("coverage","leakage","duplicate","leaves"):
                values=[r[key] for r in rows if r[key] is not None]
                summary[method][key]=float(np.mean(values)) if values else None
        (out/"summary.json").write_text(json.dumps(summary,indent=2))
        print(json.dumps(summary,indent=2))


def predict(args):
    if args.out.exists(): raise FileExistsError(args.out)
    info=mesh_grid(args.obj)
    field=voxelize(info,args)
    balls=load_predictor(args).spheres(torch.from_numpy(field).cuda(),*info[1:])
    args.out.parent.mkdir(parents=True,exist_ok=True)
    with args.out.open("xb") as stream:
        np.savez(stream,**HostTree().arrays(balls),obj=str(args.obj.resolve()),model=args.obj.stem)
    print(len(balls),"leaf spheres:",args.out)


def spheres(b,size,color,light):
 rgb=np.full((size,size,3),255,np.uint8);zbuf=np.full((size,size),-1e10)
 for x,y,z,r in b:
  x0=max(0,int(x-r));x1=min(size,int(x+r)+2);y0=max(0,int(y-r));y1=min(size,int(y+r)+2)
  if x1<=x0 or y1<=y0:continue
  yy,xx=np.ogrid[y0:y1,x0:x1];nx=(xx+.5-x)/r;ny=(yy+.5-y)/r;rr=1-nx*nx-ny*ny;nz=np.sqrt(np.maximum(0,rr));zz=z+r*nz
  cut=zbuf[y0:y1,x0:x1];mask=(rr>=0)&(zz>cut);cut[mask]=zz[mask]
  bright=.38+.62*np.maximum(0,nx*light[0]+ny*light[1]+nz*light[2])
  rgb[y0:y1,x0:x1][mask]=(bright[...,None]*color).round().astype('uint8')[mask]
 return rgb

def plot(args):
    from PIL import Image, ImageDraw, ImageFont
    with np.load(args.tree) as data:
        balls=data["balls"]
        path=args.obj or Path(str(data["obj"].item()))
    mesh=mesh_grid(path)[0]
    az,el=np.radians([args.azimuth,args.elevation])
    right=np.array([-np.sin(az),np.cos(az),0])
    front=np.array([np.cos(az)*np.cos(el),np.sin(az)*np.cos(el),np.sin(el)])
    proj=np.stack((right,-np.cross(front,right),front),axis=1)
    vertices=mesh.vertices@proj
    size=680
    scale=(size-60)/np.ptp(vertices[:,:2],axis=0).max()
    offset=np.r_[(size-(vertices[:,:2].max(0)+vertices[:,:2].min(0))*scale)/2,0]
    light=np.array([-.46,-.58,.72])
    panels=[("Input mesh",None)]
    if args.ist:
        with np.load(args.ist) as z: panels.append(("Greedy IST",z["balls"]))
    panels.append(("ML-IST",balls))
    canvas=Image.new("RGB",(size*len(panels),size+64),"white")
    font=ImageFont.truetype("arial.ttf",30)
    for j,(title,b) in enumerate(panels):
        if b is None:
            panel=Image.new("RGB",(size,size),"white")
            draw=ImageDraw.Draw(panel)
            tris=(vertices*scale+offset)[mesh.faces]
            normals=mesh.face_normals@proj
            shades=.42+.58*np.clip((normals*np.where(normals[:,2:]>=0,1,-1))@light,0,1)
            colors=(shades[:,None]*np.array([180,191,195])).astype(int).tolist()
            for idx in np.argsort(tris[:,:,2].mean(1)):
                draw.polygon(tuple(tris[idx,:,:2].ravel()),fill=tuple(colors[idx]))
        else:
            b=b.astype(float)
            b[:,:3]=(b[:,:3]@proj)*scale+offset
            b[:,3]*=scale
            panel=Image.fromarray(spheres(b,size,np.array([111,166,172]),light))
        canvas.paste(panel,(j*size,60))
        ImageDraw.Draw(canvas).text((size*(j+.5),32),title,fill="#23343a",font=font,anchor="mm")
    args.out.parent.mkdir(parents=True,exist_ok=True)
    canvas.save(args.out)

def positive(s):
    n=int(s)
    if n<1: raise argparse.ArgumentTypeError("Expected positive integer.")
    return n


def main():
    parser=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    subs=parser.add_subparsers(dest="command",required=True)
    for name,func in [("prepare",prepare),("train",train),("test",test),("predict",predict),("plot",plot)]:
        p=subs.add_parser(name)
        p.set_defaults(func=func)
        p.add_argument("--out",type=Path,required=True,help="Output directory, or file for predict/plot")
        if name in ("prepare","train","test"):
            p.add_argument("--data",type=Path,required=True,help="OBJ dataset for prepare; prepared directory for train/test")
        if name in ("prepare","predict"):
            p.add_argument("--backend",choices=("cpu","gpu"),default="gpu")
            p.add_argument("--workers",type=positive,default=min(8,os.cpu_count() or 1),help="CPU voxelization threads")
        if name in ("train","test","predict"):
            p.add_argument("--weights",type=Path,default=HERE/("initial_weights" if name=="train" else "weights"))
            p.add_argument("--k",type=int,choices=(64,128,256,512),default=256)
        if name=="prepare": p.add_argument("--limit-per-split",type=positive,help="Prepare only a prefix of each split for a smoke test")
        if name=="train":
            p.add_argument("--epochs",type=positive,default=2)
            p.add_argument("--blend",type=float,default=.25,help="Fraction of learned correction-parameter update retained")
        if name=="test": p.add_argument("--compare-ist",action="store_true")
        if name=="predict": p.add_argument("--obj",type=Path,required=True)
        if name=="plot":
            p.add_argument("--tree",type=Path,required=True,help="ML-IST NPZ from predict/test")
            p.add_argument("--ist",type=Path,help="Optional corresponding greedy IST NPZ")
            p.add_argument("--obj",type=Path,help="Override mesh location in the tree archive")
            p.add_argument("--azimuth",type=float,default=-60.)
            p.add_argument("--elevation",type=float,default=20.)
    args=parser.parse_args()
    if args.command=="train" and not 0<args.blend<=1: parser.error("--blend must be in (0, 1]")
    args.func(args)

if __name__=="__main__":
    main()

