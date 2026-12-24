"""Explicit FP32 FP8 conversion; keep Inductor outside the conversion."""
import torch
import triton
import triton.language as tl

@triton.jit
def _cast(X,S,Y,N:tl.constexpr,C:tl.constexpr,R:tl.constexpr,
          SX:tl.constexpr,SY:tl.constexpr,LIMIT:tl.constexpr,B:tl.constexpr):
    i=tl.program_id(0)*B+tl.arange(0,B)
    x=tl.load(X+(i//C)*SX+(i%C)*SY,i<N,other=0).to(tl.float32)
    s=tl.load(S).to(tl.float32)
    v=tl.div_rn(x,s)
    v=tl.minimum(tl.maximum(v,-LIMIT),LIMIT)
    tl.store(Y+i,v,i<N)

@triton.jit
def _dual(X,S,Y,T,R:tl.constexpr,C:tl.constexpr,SX:tl.constexpr,SY:tl.constexpr,
          LIMIT:tl.constexpr,B:tl.constexpr):
    r=tl.program_id(0)*B+tl.arange(0,B)
    c=tl.program_id(1)*B+tl.arange(0,B)
    mask=(r[:,None]<R)&(c[None,:]<C)
    x=tl.load(X+r[:,None]*SX+c[None,:]*SY,mask,other=0).to(tl.float32)
    v=tl.div_rn(x,tl.load(S).to(tl.float32))
    v=tl.minimum(tl.maximum(v,-LIMIT),LIMIT)
    q=v.to(Y.dtype.element_ty)
    tl.store(Y+r[:,None]*C+c[None,:],q,mask)
    tl.store(T+c[None,:]*R+r[:,None],q,mask)

def limit(dtype):
    return 57344.0 if dtype==torch.float8_e5m2 else 448.0

@torch.library.custom_op("fish_a51::cast",mutates_args=())
def cast(x:torch.Tensor,s:torch.Tensor,dtype:torch.dtype)->torch.Tensor:
    r,c=x.shape
    y=torch.empty((r,c),device=x.device,dtype=dtype)
    _cast[(triton.cdiv(r*c,1024),)](x,s,y,r*c,c,r,*x.stride(),limit(dtype),1024)
    return y

@cast.register_fake
def _(x,s,dtype):
    return torch.empty(x.shape,device=x.device,dtype=dtype)

@torch.library.custom_op("fish_a51::dual",mutates_args=())
def dual(x:torch.Tensor,s:torch.Tensor,dtype:torch.dtype)->tuple[torch.Tensor,torch.Tensor]:
    r,c=x.shape
    y=torch.empty((r,c),device=x.device,dtype=dtype)
    t=torch.empty((c,r),device=x.device,dtype=dtype)
    _dual[(triton.cdiv(r,32),triton.cdiv(c,32))](x,s,y,t,r,c,*x.stride(),limit(dtype),32)
    return y,t

@dual.register_fake
def _(x,s,dtype):
    return (torch.empty(x.shape,device=x.device,dtype=dtype),
            torch.empty((x.shape[1],x.shape[0]),device=x.device,dtype=dtype))
