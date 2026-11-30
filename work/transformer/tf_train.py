# transformer path: training loop (device-agnostic; Modal wrapper in tf_modal.py, CPU smoke in smoke_cpu.py).
# Layer 6 recipe (RecSys 2023 1st): phase 1 = joint loss  a*BCE + (1-a)*InfoNCE  (a = 0.6, dropout 0.1),
# phase 2 = supervised finetune from the best phase-1 checkpoint (a = 1, dropout 0.05). Both phases early-stop on the
# fold's validation AUC (Layer 6 monitored validation logloss; our metric is AUC). ssl=False -> one supervised phase
# (the paper's "supervised" ablation row), which is the paired control for the contrastive gain.
import copy, math, time
import numpy as np
import torch
import torch.nn.functional as Fn
from tf_model import TokenTransformer, make_view, nt_xent

DEFAULT = dict(
    # inputs (consumed by tf_data._prepare -- same knobs and defaults as nn-pipeline, except PLE bins = 32 (W2 keep))
    n_bins=32, use_eng=True, use_raw_emb=True, eng2=False, sid_blocks=(), ids=False, id_min=100, cat_min=30,
    top_flag=False,
    # tokenization
    group_size=16, d_f=8, num_enc="ple", raw_groups=None,   # raw_groups: launcher fills from results/corr_groups.json
    # transformer (Layer 6: 6 blocks, d 128, ff 128, 8 heads)
    d=128, layers=6, heads=8, ff=128, head_hidden=128, proj_dim=64, prior=0.05,
    # self-supervision (Layer 6: a = 0.6, corruption 5-25 % of features, embedding mask rates 5-25 %)
    ssl=True, alpha=0.6, tau=0.2, fc_rate=(0.05, 0.25), ep_rate=(0.05, 0.25),
    view1_ops=("mp",), view2_ops=("fc", "ep", "mp"), sup_both=False,
    con_norm=False,      # True: InfoNCE / log(2B-1) (its value at chance) so it does not swamp the BCE (~0.2 vs ~6)
    # optimisation (Layer 6: AdamW, batch 4096, warmup to 3e-4 then cosine)
    batch=4096, lr=3e-4, lr_ft=1e-4, wd=1e-2, warmup=500, warmup_ft=100, clip=1.0,
    dropout=0.1, dropout_ft=0.05, attn_dropout=True,
    # FT-Transformer recipe knobs (Gorishniy 2021; research/sources/06-nn-methods): wd_excl = no weight decay on the
    # tokenizer, embeddings, CLS/pos, LayerNorms and biases; drop_split = dict(attn, ffn, res) block dropouts;
    # first_prenorm=False removes block 1's first LayerNorm; cls_last = CLS-only last block (exact, cheaper)
    wd_excl=False, drop_split=None, first_prenorm=True, cls_last=True,
    n_cls=1,             # k > 1: k CLS readout tokens + k heads, mean of member probabilities (internal ensemble)
    ptffn=False,         # True: RankMixer per-token FFN (each token its own FFN weights)
    be_k=1,              # k > 1: BatchEnsemble token adapters (TabM-mini), k members on one shared transformer
    accum=1,             # supervised step split into `accum` equal row micro-batches, gradients accumulated (exact
                         # same loss as one batch; peak memory / accum -- be_k multiplies activation memory by k)
    epochs_joint=20, patience_joint=3, epochs_ft=6, patience_ft=2, epochs_sup=12, patience_sup=2,
    final_joint=None, final_ft=None, final_sup=None,     # fixed epoch counts for the full-train refit
    seeds=[0], max_minutes=45, smoke=0, compile=False, ckpt_every_min=0.0,   # 0 = checkpoint every epoch (COMPUTE.md)
    # early kill (GPU money): a run that is clearly losing stops instead of training to patience.
    #   floor: [[epochs_done, min_best_auc], ...]  absolute floors on the best validation AUC so far
    #   kill_ref: {"phase@epoch": auc} curve of a finished reference run with the same phase structure (launch.py
    #   fills it from KILL_REF); stop after kill_after consecutive epochs more than kill_margin below it
    floor=(), kill_ref=None, kill_margin=0.002, kill_after=2,
    # snapshot averaging (free variance reduction; nn-pipeline: variance is the largest remaining lever): with a
    # validation set, the mean prediction of the last 2 / 3 epochs of a phase is scored every epoch (auc_snap2/3) and
    # the best snapshot kept next to the best single epoch. final_snap = k: the full-train refit averages the test
    # predictions of the last k epochs of its last phase (1 = last epoch only).
    snap=3, final_snap=1,
    emb_bf16=True,       # CUDA: embeddings stored in bf16 (exact: the autocast einsum casts them to bf16 anyway)
)


def _kill_reason(cfg, S, ph, ep, a):
    """Early-kill check after an epoch with validation AUC `a` (ep is 1-based within phase `ph`). Updates S."""
    n_done = len(S["hist"])
    for e, lo in cfg.get("floor") or ():
        if n_done == e and S["best_all"] < lo:
            return f"floor: best {S['best_all']:.5f} < {lo} after {e} epochs"
    ref = cfg.get("kill_ref")
    if ref:
        r = ref.get(f"{ph}@{ep}")
        if r is None:                                     # reference stopped earlier in this phase: its phase best
            vals = [v for k, v in ref.items() if k.startswith(ph + "@")]
            r = max(vals) if vals else None
        if r is not None:
            S["kill_bad"] = S.get("kill_bad", 0) + 1 if a < r - cfg["kill_margin"] else 0
            if S["kill_bad"] >= cfg["kill_after"]:
                return f"kill_ref: {a:.5f} < ref {r:.5f} - {cfg['kill_margin']} for {S['kill_bad']} epochs"
    return None


def auc(y, p):
    from sklearn.metrics import roc_auc_score
    return float(roc_auc_score(y, p))


def to_device(D, y, dev, emb_bf16=True):
    E = torch.from_numpy(D["Emb"]).to(dev)
    if dev == "cuda" and emb_bf16:
        E = E.to(torch.bfloat16)                          # -1.4 GB of device memory; same numbers under autocast
    G = dict(X=torch.from_numpy(D["X"]).to(dev), E=E,
             N=torch.from_numpy(D["embnull"]).to(dev), C=torch.from_numpy(D["cats"]).to(dev))
    if y is not None:
        G["y"] = torch.from_numpy(y).to(dev)
    return G


def batch_of(G, idx):
    return G["X"][idx], G["E"][idx], G["N"][idx], G["C"][idx]


def predict(model, G, idx_all, dev, chunk=None):
    chunk = chunk or (16384 if dev == "cuda" else 4096)   # CPU: smaller transient tensors (local commit limit)
    chunk = max(256, chunk // getattr(model, "bk", 1))   # be_k: each row runs as k sequences
    model.eval(); out = []
    with torch.no_grad(), torch.autocast(dev, dtype=torch.bfloat16, enabled=(dev == "cuda")):
        for s in range(0, len(idx_all), chunk):
            pr = torch.sigmoid(model(*batch_of(G, idx_all[s:s + chunk])).float())
            out.append(pr.mean(1) if pr.ndim == 2 else pr)     # n_cls members: mean of member probabilities
    model.train()
    return torch.cat(out).cpu().numpy()


def _param_groups(model, cfg):
    """Weight decay only on the Linear weights of blocks / head / projection when wd_excl (FT-T package rule)."""
    if not cfg.get("wd_excl"):
        return [{"params": list(model.parameters()), "weight_decay": cfg["wd"]}]
    dec, nod = [], []
    for n, p in model.named_parameters():
        (dec if (p.ndim == 2 and n.split(".")[0] in ("blocks", "head", "proj")) else nod).append(p)
    return [{"params": dec, "weight_decay": cfg["wd"]}, {"params": nod, "weight_decay": 0.0}]


def _phases(cfg, final):
    """(name, alpha, dropout, lr, warmup, max_epochs, patience)"""
    pick = lambda k_final, k: (cfg[k_final] if final and cfg[k_final] is not None else cfg[k])
    if not cfg["ssl"]:
        return [("sup", 1.0, cfg["dropout"], cfg["lr"], cfg["warmup"], pick("final_sup", "epochs_sup"), cfg["patience_sup"])]
    return [("joint", cfg["alpha"], cfg["dropout"], cfg["lr"], cfg["warmup"], pick("final_joint", "epochs_joint"), cfg["patience_joint"]),
            ("ft", 1.0, cfg["dropout_ft"], cfg["lr_ft"], cfg["warmup_ft"], pick("final_ft", "epochs_ft"), cfg["patience_ft"])]


def run_seed(D, G, fit, cfg, seed, va=None, yv=None, dev="cuda", tag="", log=print, ckpt_save=None, ckpt_load=None,
             epoch_hook=None):
    assert not (cfg["ssl"] and max(cfg.get("n_cls", 1), cfg.get("be_k", 1)) > 1), "n_cls / be_k > 1 are supervised-only"
    assert cfg.get("accum", 1) == 1 or not cfg["ssl"], "accum is supervised-only"
    assert cfg["batch"] % cfg.get("accum", 1) == 0
    """Train one model. With va: early stopping per phase on validation AUC; returns best preds overall.
    Without va (final fit): exactly the configured epochs per phase; returns the final model.
    Checkpoint protocol (COMPUTE.md): after every epoch the full training state (model, optimizer, RNGs, phase/epoch/
    step counters, history, best preds, best-in-phase weights) goes to ckpt_save(obj); on start, ckpt_load() resumes.
    epoch_hook(model, info) runs after every epoch, before the checkpoint (final fit: snapshot test predictions).
    The best snapshot-average validation prediction is returned in res["_snap_pred"] (callers pop it before JSON)."""
    torch.manual_seed(seed); np.random.seed(seed)
    model = TokenTransformer(D, cfg).to(dev)
    if cfg["compile"]:                                   # in-place: covers the joint (2-view) path and the supervised one
        for blk in model.blocks:
            blk.compile()
        model.num.compile()
    fwd = model
    gfit = torch.from_numpy(fit).to(dev)
    gva = torch.from_numpy(va).to(dev) if va is not None else None
    gen = torch.Generator(device=dev); gen.manual_seed(seed)
    gy = G["y"]; B = cfg["batch"]; steps_ep = max(1, len(fit) // B)   # drop_last: static shapes (torch.compile)
    use_amp = dev == "cuda"
    phases = _phases(cfg, final=va is None)
    S = dict(pi=0, ep=0, step=0, hist=[], best_all=-1.0, best_pred=None, best_tag=None, phase_best={},
             pbest=-1.0, pbest_state=None, bad=0, minutes=0.0, out_of_time=False,
             win=[], snap_best=-1.0, snap_tag=None, snap_pred=None)
    opt_state = None
    st = ckpt_load() if ckpt_load else None
    if st is not None:
        model.load_state_dict(st["model"]); gen.set_state(st["gen"].to(gen.get_state().device))
        torch.set_rng_state(st["cpu_rng"])
        if dev == "cuda" and st.get("cuda_rng") is not None:
            torch.cuda.set_rng_state(st["cuda_rng"])
        S.update(st["S"]); opt_state = st["opt"]
        log(tag, "seed", seed, f"RESUME phase {S['pi']} epoch {S['ep']} ({S['minutes']:.1f} min done)")
    while S["pi"] < len(phases):
        ph, alpha, drop, lr, warm, max_ep, patience = phases[S["pi"]]
        if S["out_of_time"] or max_ep <= 0:
            S["pi"] += 1; continue
        model.set_dropout(drop, cfg.get("drop_split"))
        opt = torch.optim.AdamW(_param_groups(model, cfg), lr=lr, fused=(dev == "cuda"))
        if opt_state is not None:
            opt.load_state_dict(opt_state); opt_state = None
        # cosine horizon = the CV phase length (epochs_<phase>), also in the final fit: a refit that stops at its fixed
        # epoch E must follow the same LR curve as the validated runs, not anneal over E epochs (never validated)
        cv_ep = {"sup": cfg["epochs_sup"], "joint": cfg["epochs_joint"], "ft": cfg["epochs_ft"]}[ph]
        total = max(max_ep, cv_ep) * steps_ep
        while S["ep"] < max_ep:
            te = time.time(); tot = torch.zeros(3, device=dev)            # summed on device: no per-step sync
            perm = gfit[torch.randperm(len(gfit), device=dev, generator=gen)]
            for s in range(0, steps_ep * B, B):
                idx = perm[s:s + B]; step = S["step"]
                cur = lr * min(1.0, (step + 1) / warm) * (0.5 * (1 + math.cos(math.pi * min(1.0, step / total))) * 0.95 + 0.05)
                for pg in opt.param_groups:
                    pg["lr"] = cur
                bt = batch_of(G, idx); yb = gy[idx]
                with torch.autocast(dev, dtype=torch.bfloat16, enabled=use_amp):
                    if alpha < 1.0:
                        h1 = make_view(model, G, gfit, bt, cfg["view1_ops"], cfg, gen)
                        h2 = make_view(model, G, gfit, bt, cfg["view2_ops"], cfg, gen)
                        lg = model.head(h1).squeeze(-1).float()
                        bce = Fn.binary_cross_entropy_with_logits(lg, yb)
                        if cfg["sup_both"]:
                            bce = 0.5 * (bce + Fn.binary_cross_entropy_with_logits(model.head(h2).squeeze(-1).float(), yb))
                        con = nt_xent(model.proj(h1), model.proj(h2), cfg["tau"])
                        if cfg.get("con_norm"):
                            con = con / math.log(2 * len(idx) - 1)
                        loss = alpha * bce + (1 - alpha) * con
                    elif cfg.get("accum", 1) == 1:
                        lg = fwd(*bt).float()                    # (B,) or (B, k): every member gets the full BCE
                        bce = Fn.binary_cross_entropy_with_logits(lg, yb if lg.ndim == 1 else yb[:, None].expand_as(lg))
                        con = torch.zeros((), device=dev)
                        loss = bce
                if cfg.get("accum", 1) > 1:                      # micro-batches: mean of equal-size chunk means == batch mean
                    opt.zero_grad(set_to_none=True); bsum = torch.zeros((), device=dev)
                    for ci in idx.chunk(cfg["accum"]):
                        with torch.autocast(dev, dtype=torch.bfloat16, enabled=use_amp):
                            lg = fwd(*batch_of(G, ci)).float(); yc = gy[ci]
                            lc = Fn.binary_cross_entropy_with_logits(lg, yc if lg.ndim == 1 else yc[:, None].expand_as(lg))
                        (lc / cfg["accum"]).backward(); bsum += lc.detach()
                    bce = loss = bsum / cfg["accum"]; con = torch.zeros((), device=dev)
                else:
                    opt.zero_grad(set_to_none=True); loss.backward()
                if cfg["clip"]:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["clip"])
                opt.step(); S["step"] += 1
                tot += torch.stack([loss.detach().float(), bce.detach().float(), con.detach().float()])
            tl = (tot / steps_ep).tolist()
            h = dict(phase=ph, epoch=S["ep"] + 1, loss=tl[0], bce=tl[1], con=tl[2], lr=cur)
            if va is not None:
                pv = predict(model, G, gva, dev); h["auc"] = auc(yv, pv)
                if h["auc"] > S["pbest"]:
                    S["pbest"], S["bad"] = h["auc"], 0
                    S["pbest_state"] = {k: v.detach().clone() for k, v in model.state_dict().items()}
                    S["phase_best"][ph] = dict(auc=h["auc"], epoch=S["ep"] + 1)
                    if h["auc"] > S["best_all"]:
                        S["best_all"], S["best_pred"], S["best_tag"] = h["auc"], pv, f"{ph}@{S['ep'] + 1}"
                else:
                    S["bad"] += 1
                S["win"] = (S["win"] + [pv.astype(np.float32)])[-max(1, cfg["snap"]):]   # this phase's last epochs
                for k in range(2, len(S["win"]) + 1):
                    a = auc(yv, np.mean(S["win"][-k:], 0)); h[f"auc_snap{k}"] = a
                    if a > S["snap_best"]:
                        S["snap_best"], S["snap_tag"], S["snap_pred"] = a, f"{ph}@{S['ep'] + 1}-{k}", np.mean(S["win"][-k:], 0)
            if dev == "cuda":
                h["gpu_gb"] = torch.cuda.max_memory_allocated() / 1e9
            h["sec"] = time.time() - te; S["minutes"] += h["sec"] / 60
            S["hist"].append(h); S["ep"] += 1
            log(tag, "seed", seed, {k: (round(v, 5) if isinstance(v, float) else v) for k, v in h.items()})
            if S["minutes"] > cfg["max_minutes"]:
                log(tag, "max_minutes reached -> stop"); S["out_of_time"] = True
            if va is not None and not S["out_of_time"]:
                why = _kill_reason(cfg, S, ph, S["ep"], h["auc"])
                if why:
                    log(tag, "EARLY KILL ->", why); S["out_of_time"] = True; S["killed"] = why
            done = S["out_of_time"] or S["ep"] >= max_ep or (va is not None and S["bad"] >= patience)
            if epoch_hook:
                epoch_hook(model, dict(phase=ph, pi=S["pi"], n_phases=len(phases), ep=S["ep"], max_ep=max_ep, done=done))
            if done:                                     # next phase starts from this phase's best checkpoint
                if va is not None and S["pbest_state"] is not None:
                    model.load_state_dict(S["pbest_state"])
                S.update(pi=S["pi"] + 1, ep=0, step=0, pbest=-1.0, pbest_state=None, bad=0, kill_bad=0, win=[])
            if ckpt_save and (done or cfg["ckpt_every_min"] <= 0 or time.time() - S.get("last_ckpt", 0) > 60 * cfg["ckpt_every_min"]):
                S["last_ckpt"] = time.time()
                ckpt_save(dict(model=model.state_dict(), opt=None if done else opt.state_dict(), gen=gen.get_state(),
                               cpu_rng=torch.get_rng_state(), cuda_rng=torch.cuda.get_rng_state() if dev == "cuda" else None,
                               S=S))
            if done:
                break
    res = dict(seed=seed, auc=S["best_all"], best=S["best_tag"], phase_best=S["phase_best"], steps_per_epoch=steps_ep,
               hist=S["hist"], n_tokens=model.m, n_params=int(sum(p.numel() for p in model.parameters())),
               minutes=S["minutes"], out_of_time=S["out_of_time"], killed=S.get("killed"),
               snap=dict(auc=S["snap_best"], best=S["snap_tag"]), _snap_pred=S["snap_pred"])
    return res, S["best_pred"], model
