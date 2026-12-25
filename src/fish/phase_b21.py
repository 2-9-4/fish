"""Combined B2 qualification with three paired seeds and equal token budgets."""
import sys
from .phase_b2 import main as run

def spec(batch, warmup, decay, embedding):
    return dict(batch=batch, warmup_steps=warmup, weight_decay=decay,
                optimizer=dict(muon_lr=.005, embedding_factor=embedding))

CASES = {
    "control": spec(64,50,.1,1.),
    "a": spec(64,25,.3,1.),
    "b": spec(32,25,.3,1.),
    "c": spec(64,25,.3,2.),
    "d": spec(32,25,.3,2.),
}

def main(argv=None):
    args = list(sys.argv[1:] if argv is None else argv)
    defaults = {"--out":"runs/phase-b21", "--seeds":"1337,1338,1339",
                "--reference-steps":"1440", "--targets":"1.2,1.0,0.9,0.8,0.75,0.7"}
    for k,v in defaults.items():
        if not any(x == k or x.startswith(k+"=") for x in args):
            args.extend([k,v])
    return run(args, cases_registry=CASES)

if __name__ == "__main__":
    raise SystemExit(main())
