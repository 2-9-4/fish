"""A5: FP8 operand reuse and convergence. Run with python -m fish.phase_a5."""
import torch
from torch import nn
import types
from .phase_a4 import configure_model as configure_a4

VARIANTS = ("bf16", "residual_bf16", "residual_fp8_full", "reuse",
            "weight_cache", "delayed", "e5m2", "all")

def scale_for(x, dtype):
    limit = 57344.0 if dtype == torch.float8_e5m2 else 448.0
    return (x.float().abs().amax() / limit).clamp_min(1e-12)

@torch.library.custom_op("fish_a5::quantize", mutates_args=())
def cast(x: torch.Tensor, scale: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    limit = 57344.0 if dtype == torch.float8_e5m2 else 448.0
    return (x.float() / scale).clamp(-limit, limit).to(dtype)

@cast.register_fake
def _(x, scale, dtype):
    return torch.empty_like(x, dtype=dtype)


from .a51_kernels import cast as fused_cast, dual as fused_dual


def mm(a, b, sa, sb):
    return torch._scaled_mm(a, b.T, scale_a=sa, scale_b=sb, out_dtype=torch.bfloat16)

class ReuseLinear(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, w, qw, qwt, sw, reuse, e5, fused, dual):
        dtype = torch.float8_e4m3fn
        a = x.to(torch.bfloat16).reshape(-1, x.shape[-1])
        sa = scale_for(a, dtype)
        convert = fused_cast if fused else cast
        if dual:
            qa, qat = fused_dual(a, sa, dtype)
        else:
            qa = convert(a, sa, dtype)
            qat = qa
        ctx.fused = fused
        ctx.dual = dual
        ctx.save_for_backward(a, qa, sa, w, qwt, sw, qat)
        ctx.shape = x.shape
        ctx.reuse = reuse
        ctx.e5 = e5
        return mm(qa, qw, sa, sw).reshape(*x.shape[:-1], w.shape[0])

    @staticmethod
    def backward(ctx, dy):
        a, qa, sa, w, qwt, sw, qat_saved = ctx.saved_tensors
        dtype = torch.float8_e5m2 if ctx.e5 else torch.float8_e4m3fn
        g = dy.reshape(-1, dy.shape[-1]).to(torch.bfloat16)
        sg = scale_for(g, dtype)
        convert = fused_cast if ctx.fused else cast
        if ctx.dual:
            qg, qgt = fused_dual(g, sg, dtype)
        else:
            qg = convert(g, sg, dtype)
            qgt = qg.T.contiguous() if ctx.reuse else convert(g.T.contiguous(), sg, dtype)
        # cuBLAS requires row-major operands before transposing B.
        # Reuse the scale and quantized values; materialize alternate layouts.
        qat = qat_saved if ctx.dual else (qa.T.contiguous() if ctx.reuse else convert(a.T.contiguous(), sa, torch.float8_e4m3fn))
        dx = mm(qg, qwt, sg, sw)
        dw = mm(qgt, qat, sg, sa)
        return dx.reshape(ctx.shape), dw.float(), None, None, None, None, None, None, None

def configure_model(model, variant):
    fused = variant.startswith("fused_") or variant.startswith("dual_")
    dual = variant.startswith("dual_")
    variant = variant.removeprefix("fused_").removeprefix("dual_")
    convert = fused_cast if fused else cast
    if variant not in VARIANTS:
        raise ValueError(variant)
    if variant in VARIANTS[:3]:
        configure_a4(model, variant)
        return lambda: None
    configure_a4(model, "residual_bf16")
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() < (8,9):
        raise RuntimeError("FP8 requires SM89 or newer")
    reuse = variant in ("reuse", "all")
    cache = variant in ("weight_cache", "delayed", "all")
    delayed = variant in ("delayed", "all")
    e5 = variant in ("e5m2", "all")
    layers = [m for m in model.modules() if isinstance(m, nn.Linear) and m is not model.lm_head]
    dtype = torch.float8_e4m3fn
    for m in layers:
        w = m.weight.detach().to(torch.bfloat16)
        m.register_buffer("_a5_scale", scale_for(w,dtype), persistent=False)
        m.register_buffer("_a5_qw", convert(w,m._a5_scale,dtype), persistent=False)
        m.register_buffer("_a5_qwt", m._a5_qw.T.contiguous(), persistent=False)
        def forward(self,x):
            if cache:
                qw,qwt,sw = self._a5_qw,self._a5_qwt,self._a5_scale
            else:
                w = self.weight.detach().to(torch.bfloat16)
                sw = scale_for(w,dtype)
                qw = convert(w,sw,dtype)
                qwt = qw.T.contiguous()
            return ReuseLinear.apply(x,self.weight,qw,qwt,sw,reuse,e5,fused,dual)
        m.forward = types.MethodType(forward,m)
    @torch.no_grad()
    def refresh():
        if not cache:
            return
        for m in layers:
            w = m.weight.detach().to(torch.bfloat16)
            current = scale_for(w,dtype)
            # Delayed scaling uses previous optimizer step's amax.
            used = m._a5_previous if delayed and hasattr(m,"_a5_previous") else current
            m._a5_scale.copy_(used)
            m._a5_qw.copy_(convert(w,used,dtype))
            m._a5_qwt.copy_(m._a5_qw.T)
            m._a5_previous = current
    return refresh

def main(argv=None):
    from .phase_a4 import main as run
    import sys
    args = list(sys.argv[1:] if argv is None else argv)
    defaults = {"--out":"runs/phase-a5", "--batches":"16,32",
                "--variants":",".join(VARIANTS), "--steps":"960",
                "--seeds":"1337,1338", "--eval-every":"100",
                "--targets":"2.0,1.8,1.6,1.4", "--phase":"a5"}
    for k,v in defaults.items():
        if not any(a==k or a.startswith(k+"=") for a in args):
            args.extend([k,v])
    if "--no-profile" not in args:
        args.append("--no-profile")
    return run(args)

if __name__ == "__main__":
    raise SystemExit(main())
