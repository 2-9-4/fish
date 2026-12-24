"""Minimal GPT-like transformer with an optional repeated weight-shared core.

Dory-inspired ablation, NOT an exact Dory architecture or training recipe.
"""
from dataclasses import asdict, dataclass

import torch
from torch import nn
from torch.nn import functional as F


@dataclass(frozen=True)
class ModelConfig:
    vocab_size: int = 256
    block_size: int = 256
    dim: int = 256
    n_heads: int = 4
    n_prefix: int = 1
    n_core: int = 2
    n_suffix: int = 1
    dropout: float = 0.0
    recurrent: bool = True
    default_loops: int = 1

    def __post_init__(self):
        if self.dim < 1 or self.n_heads < 1 or self.dim % self.n_heads:
            raise ValueError("dim must be divisible by n_heads")
        if not 0 <= self.dropout < 1:
            raise ValueError("dropout must be in [0, 1)")
        if any(x < 0 for x in (self.n_prefix, self.n_suffix)) or self.n_core < 1:
            raise ValueError("n_prefix/suffix must be nonnegative, n_core positive")
        if self.block_size < 2 or self.vocab_size < 2 or self.default_loops < 1:
            raise ValueError("invalid vocabulary, context, or loop count")


class RMSNorm(nn.Module):
    def __init__(self, width: int):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(width))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.rms_norm(x, (x.size(-1),), self.weight)


class Attention(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.n_heads = cfg.n_heads
        self.head_dim = cfg.dim // cfg.n_heads
        self.qkv = nn.Linear(cfg.dim, 3 * cfg.dim, bias=False)
        self.proj = nn.Linear(cfg.dim, cfg.dim, bias=False)
        self.drop = nn.Dropout(cfg.dropout)
        self.dropout = cfg.dropout

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, t, c = x.shape
        q, k, v = self.qkv(x).split(c, dim=-1)
        q = q.view(b, t, self.n_heads, self.head_dim).transpose(1, 2)
        k = k.view(b, t, self.n_heads, self.head_dim).transpose(1, 2)
        v = v.view(b, t, self.n_heads, self.head_dim).transpose(1, 2)
        y = F.scaled_dot_product_attention(
            q, k, v, is_causal=True,
            dropout_p=self.dropout if self.training else 0.0,
        )
        y = y.transpose(1, 2).contiguous().view(b, t, c)
        return self.drop(self.proj(y))


class Block(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.attn_norm = RMSNorm(cfg.dim)
        self.attn = Attention(cfg)
        self.mlp_norm = RMSNorm(cfg.dim)
        self.fc = nn.Linear(cfg.dim, 4 * cfg.dim, bias=False)
        self.fc_out = nn.Linear(4 * cfg.dim, cfg.dim, bias=False)
        self.drop = nn.Dropout(cfg.dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.attn_norm(x))
        y = F.relu(self.fc(self.mlp_norm(x))).square()
        return x + self.drop(self.fc_out(y))


class FishLM(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.config = cfg
        self.token = nn.Embedding(cfg.vocab_size, cfg.dim)
        self.pos = nn.Embedding(cfg.block_size, cfg.dim)
        self.prefix = nn.ModuleList(Block(cfg) for _ in range(cfg.n_prefix))
        self.core = nn.ModuleList(Block(cfg) for _ in range(cfg.n_core))
        self.suffix = nn.ModuleList(Block(cfg) for _ in range(cfg.n_suffix))
        self.final_norm = RMSNorm(cfg.dim)
        self.lm_head = nn.Linear(cfg.dim, cfg.vocab_size, bias=False)
        self.lm_head.weight = self.token.weight
        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(module):
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, std=0.02)

    def forward(self, idx: torch.Tensor, targets: torch.Tensor | None = None,
                loops: int | None = None):
        b, t = idx.shape
        if t > self.config.block_size:
            raise ValueError(f"sequence {t} exceeds block_size {self.config.block_size}")
        nloops = self.config.default_loops if loops is None else loops
        if nloops < 1:
            raise ValueError("loops must be >= 1")
        if not self.config.recurrent and nloops != 1:
            raise ValueError("non-recurrent baseline only supports 1 loop")
        positions = torch.arange(t, device=idx.device)
        x = self.token(idx) + self.pos(positions)[None, :, :]
        for block in self.prefix:
            x = block(x)
        for _ in range(nloops):
            for block in self.core:
                x = block(x)
        for block in self.suffix:
            x = block(x)
        logits = self.lm_head(self.final_norm(x))
        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), targets.reshape(-1))
        return logits, loss

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def description(self, loops: int | None = None) -> dict:
        n = self.config.default_loops if loops is None else loops
        return {"config": asdict(self.config), "parameters": self.count_parameters(),
                "effective_layers": self.config.n_prefix + self.config.n_core * n + self.config.n_suffix}
