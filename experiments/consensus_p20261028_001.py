"""consensus_p20261028_001: cosine_boot_002 + consenso entre consultas (análogo = top-1 confiante de outra consulta parecida)."""
import os
import sys
from pathlib import Path

if os.environ.get("KIT_ON_KAGGLE") != "1":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np  # noqa: E402
from chem import ELECTRON_MASS, ensure_rdkit, neutral_mass  # noqa: E402
from common import (FoldCtx, dedupe, finish, load_spectra, load_train, parse_args,  # noqa: E402
                    rows_by_struct, run_cv)
from spectra import Spectra, cosine_one_to_many, weigh, weigh_many  # noqa: E402

PARENT = "cosine_boot_002"
NOTES = ("Hipótese: consultas do mesmo lote com espectros parecidos têm estruturas parecidas (liberado pela org, "
         "[751373, 752297]). O top-1 de uma consulta B vira análogo das candidatas de A, com peso "
         "sim(A,B)^k · s1(B) · Tanimoto(c, top1(B))^gamma, só para sim ≥ limiar. A candidata igual ao top-1 de B "
         "não ganha nada (o teste não repete estrutura). Sem rótulo; só espectros de ctx.queries e a biblioteca do fold.")

PARAMS = dict(ppm=10.0, tol=0.01, top=60, power=0.5, fp_radius=2, fp_bits=2048, gamma=1.0, sigma_ppm=3.0,
              xq_thr=0.7, xq_k=1.0, xq_gamma=1.0, xq_w=1.0, xq_shift=False)

_FP: dict = {}


def fingerprints(structs, smiles):
    """Morgan (bit vector) por id de estrutura, com cache."""
    ensure_rdkit()
    from rdkit import Chem
    from rdkit.Chem import rdFingerprintGenerator

    if "gen" not in _FP:
        _FP["gen"] = rdFingerprintGenerator.GetMorganGenerator(radius=PARAMS["fp_radius"], fpSize=PARAMS["fp_bits"])
    out = []
    for s, smi in zip(structs, smiles):
        if s not in _FP:
            mol = Chem.MolFromSmiles(smi)
            _FP[s] = _FP["gen"].GetFingerprint(mol) if mol is not None else None
        out.append(_FP[s])
    return out


def tanimoto(fa, fb) -> np.ndarray:
    from rdkit import DataStructs

    T = np.zeros((len(fa), len(fb)))
    ok_b = [j for j, f in enumerate(fb) if f is not None]
    if not ok_b:
        return T
    fb_ok = [fb[j] for j in ok_b]
    for i, f in enumerate(fa):
        if f is not None:
            T[i, ok_b] = DataStructs.BulkTanimotoSimilarity(f, fb_ok)
    return T


def query_mass(q, is_test):
    prec = q["precursor_mz"].to_numpy(dtype=float)
    if not is_test:  # enveda-180/np do train não foram corrigidos; o teste oculto foi
        fix = (q["instrument_type"] == "timsTOF").to_numpy() & (q["ionization_mode"] == "positive").to_numpy()
        prec = prec - ELECTRON_MASS * fix
    return prec, float(np.nanmedian([neutral_mass(p, a) for p, a in zip(prec, q["adduct"])]))


def base_scores(ctx, qid, q, mass, mode, spectra, order, start, pool):
    """Score do cosine_boot_002 antes do prior de ppm: (candidatas, score, erro de massa em Da)."""
    cands = pool.window(mass, PARAMS["ppm"]) if np.isfinite(mass) else pool.df.iloc[:0]
    if cands.empty:
        return cands, np.zeros(0), np.zeros(0)
    modes = set(q["ionization_mode"])
    rows, owner = [], []
    for k, s in enumerate(cands["struct"].to_numpy()):
        r = order[start[s]:start[s + 1]]
        r = r[ctx.train_mask[r] & np.isin(mode[r], list(modes))]
        rows.append(r)
        owner.append(np.full(len(r), k))
    rows, owner = np.concatenate(rows), np.concatenate(owner)
    own = np.zeros(len(cands))
    if len(rows):
        lib = weigh_many(spectra.take(rows), PARAMS["top"], PARAMS["power"])
        for qmz, qint, qmode in zip(q["mz"], q["inten"], q["ionization_mode"]):
            cos = cosine_one_to_many(*weigh(qmz, qint, PARAMS["top"], PARAMS["power"]), lib, PARAMS["tol"])
            cos[mode[rows] != qmode] = 0.0
            best = np.zeros(len(cands))
            np.maximum.at(best, owner, cos)
            own += best / len(q)
    score = own.copy()
    has = np.flatnonzero(np.bincount(owner, minlength=len(cands)) > 0) if len(rows) else np.zeros(0, int)
    if len(has):
        fps = fingerprints(cands["struct"].to_numpy(), cands["smiles"].to_numpy())
        T = tanimoto(fps, [fps[j] for j in has])          # candidatas × candidatas com espectro
        T[has, np.arange(len(has))] = 0.0                 # o próprio já está em `own`
        prop = (own[has][None, :] * T ** PARAMS["gamma"]).max(axis=1)
        score = np.maximum(own, prop)
    return cands, score, np.abs(cands["mass"].to_numpy() - mass)


def query_similarity(ctx, qids, precs):
    """sim[A, B] = maior cosseno entre um espectro de A e um de B no mesmo modo (0 na diagonal).
    Com xq_shift, cada espectro de B entra também deslocado pela diferença de precursor (cosseno modificado)."""
    qs = ctx.queries
    idx = {qid: i for i, qid in enumerate(qids)}
    owner = qs["query_id"].map(idx).to_numpy()
    smode = qs["ionization_mode"].to_numpy()
    prec = np.concatenate([precs[qid] for qid in qids])  # mesma ordem de ctx.queries (agrupado por query_id)
    w = [weigh(m, i, PARAMS["top"], PARAMS["power"]) for m, i in zip(qs["mz"], qs["inten"])]
    off = np.zeros(len(w) + 1, dtype=np.int64)
    np.cumsum([len(m) for m, _ in w], out=off[1:])
    lib = Spectra(np.concatenate([m for m, _ in w]), np.concatenate([x for _, x in w]), off)
    sim = np.zeros((len(qids), len(qids)))
    for i, (m, x) in enumerate(w):
        cos = cosine_one_to_many(m, x, lib, PARAMS["tol"])
        if PARAMS["xq_shift"]:
            # lib deslocada: picos do espectro j em m/z − (prec_j − prec_i); um pico de j pode casar 2×, por isso o corte em 1
            shift = np.repeat(prec - prec[i], np.diff(off))
            moved = Spectra(lib.mz - shift, lib.inten, off)
            cos = np.minimum(1.0, np.maximum(cos, cosine_one_to_many(m, x, moved, PARAMS["tol"])))
        cos[(smode != smode[i]) | (owner == owner[i])] = 0.0
        np.maximum.at(sim[owner[i]], owner, cos)
    return np.maximum(sim, sim.T)


def predict(ctx: FoldCtx) -> dict:
    """{query_id: [smiles, ...]} melhor primeiro.

    Regras do fold: biblioteca e dados de treino só das linhas com ctx.train_mask;
    nenhuma chave de ctx.excluded como candidata (ctx.pool() já tira).
    """
    mode = load_train()["ionization_mode"].to_numpy()
    spectra = load_spectra()
    order, start = rows_by_struct()
    pool = ctx.pool()
    groups = list(ctx.queries.groupby("query_id", sort=False))
    qids = [qid for qid, _ in groups]
    base, precs = {}, {}
    for qid, q in groups:
        precs[qid], mass = query_mass(q, ctx.is_test)
        cands, score, err = base_scores(ctx, qid, q, mass, mode, spectra, order, start, pool)
        prior = np.exp(-0.5 * (err / mass * 1e6 / PARAMS["sigma_ppm"]) ** 2) if len(cands) else err
        base[qid] = (cands, score, err, prior)

    # top-1 de cada consulta (já com o prior de ppm) e a confiança dele
    top_struct, top_smiles, top_key, conf = [], [], [], np.zeros(len(qids))
    for i, qid in enumerate(qids):
        cands, score, err, prior = base[qid]
        if len(cands) == 0:
            top_struct.append(-1), top_smiles.append(""), top_key.append(None)
            continue
        j = np.lexsort((err, -score * prior))[0]
        top_struct.append(int(cands["struct"].iat[j]))
        top_smiles.append(cands["smiles"].iat[j])
        top_key.append(cands["key"].iat[j])
        conf[i] = score[j] * prior[j]
    sim = query_similarity(ctx, qids, precs)
    sim[sim < PARAMS["xq_thr"]] = 0.0
    ok = [b for b in range(len(qids)) if top_struct[b] >= 0]
    top_fps = fingerprints([top_struct[b] for b in ok], [top_smiles[b] for b in ok])

    out = {}
    for a, qid in enumerate(qids):
        cands, score, err, prior = base[qid]
        if len(cands) == 0:
            out[qid] = []
            continue
        nb = [n for n, b in enumerate(ok) if b != a and sim[a, b] > 0 and conf[b] > 0]
        if nb:
            fps = fingerprints(cands["struct"].to_numpy(), cands["smiles"].to_numpy())
            T = tanimoto(fps, [top_fps[n] for n in nb])
            keys = cands["key"].to_numpy()
            for col, n in enumerate(nb):
                T[keys == top_key[ok[n]], col] = 0.0      # o teste não repete estrutura: o top-1 de B não é a resposta de A
            wb = np.array([sim[a, ok[n]] ** PARAMS["xq_k"] * conf[ok[n]] for n in nb])
            bonus = (wb[None, :] * T ** PARAMS["xq_gamma"]).max(axis=1)
            score = np.maximum(score, PARAMS["xq_w"] * bonus)
        rank = np.lexsort((err, -score * prior))[:50]
        out[qid] = dedupe(cands["smiles"].to_numpy()[rank], cands["key"].to_numpy()[rank])
    return out


if __name__ == "__main__":
    args = parse_args()
    oof, pred, fold_scores = run_cv(predict, args)
    finish(oof, pred, args, notes=NOTES, parent=PARENT, params=PARAMS, fold_scores=fold_scores)
