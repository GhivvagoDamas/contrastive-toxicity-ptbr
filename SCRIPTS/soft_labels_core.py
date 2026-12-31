"""Núcleo do Estágio 3: soft labels por distância a centroides.

Depende apenas de numpy, pandas e scipy. Não carrega modelos: recebe embeddings
já normalizados (L2) e, para inferência, uma função ``encode_fn(list[str]) -> ndarray``.
Notebook e script CLI usam exatamente este módulo.

Convenções fixas:
  * ordem das classes: índice 0 = não tóxico, índice 1 = tóxico;
  * distância cosseno (ou euclidiana, só como sensibilidade), nunca misturada;
  * entropia de Shannon em nats; ln 2 ≈ 0.693 é o máximo.
"""
from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence

import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from scipy.special import softmax

LN2 = math.log(2.0)
DEFAULT_TEMPERATURE = 1.0
PROTOCOL_TEMPERATURES = (0.5, 1.0, 2.0, 5.0)        # grade pré-registrada (prompt)
SENSITIVITY_TEMPERATURES = (0.05, 0.1, 0.2)          # exploratória: não escolhe T
ENTROPY_THRESHOLDS = (0.5, 0.69)                     # em nats
SPLITS = ("train", "validation", "test")
RESULT_KEYS = ("d_nontoxic", "d_toxic", "p_nontoxic", "p_toxic", "entropy", "entropy_norm", "distance_margin")
PASSTHROUGH_COLS = ("sample_id", "original_text", "type", "split", "group_id")

# Catálogo do estágio 2. Campos de variante ficam "unknown" até serem lidos do
# toxic_embedder_meta.json de cada checkpoint: nada é inferido do nome.
MODEL_CONFIGS: List[dict] = [
    {"name": "minilm", "model_dir": "paraphrase-multilingual-minilm-l12-v2-toxic-ptbr-supcon", "dim_expected": 384},
    {"name": "bgem3", "model_dir": "bge-m3-toxic-ptbr-supcon", "dim_expected": 1024},
    {"name": "bert_large_pt", "model_dir": "bert-large-portuguese-cased-toxic-ptbr-supcon", "dim_expected": 1024},
    {"name": "e5_large_instruct", "model_dir": "multilingual-e5-large-instruct-toxic-ptbr-supcon", "dim_expected": 1024},
    {"name": "qwen3_emb_06b", "model_dir": "Qwen3-Embedding-0.6B-toxic-ptbr-supcon", "dim_expected": None},
    {"name": "e5_large", "model_dir": "multilingual-e5-large-toxic-ptbr-supcon", "dim_expected": 1024},
    {"name": "e5_base", "model_dir": "multilingual-e5-base-toxic-ptbr-supcon", "dim_expected": 768},
    {"name": "bekko", "model_dir": "bekko-embedding-v1-a25m-toxic-ptbr-supcon", "dim_expected": None},
]
VARIANT_FIELDS = ("loss", "pair_scheme", "hard_oversample", "only_curated_generated")


# --------------------------------------------------------------------------- utilidades numéricas
def check_temperature(T) -> float:
    try:
        t = float(T)
    except (TypeError, ValueError) as e:
        raise ValueError(f"temperatura inválida: {T!r}") from e
    if not (math.isfinite(t) and t > 0):
        raise ValueError(f"T deve ser finito e > 0 (recebi {T!r}).")
    return t


def shannon_entropy(probabilities, normalize: bool = False, axis: int = -1) -> np.ndarray:
    """H = -sum(p ln p) com 0 ln 0 = 0. ``normalize=True`` divide por ln 2 (0..1)."""
    p = np.asarray(probabilities, dtype=np.float64)
    if not np.isfinite(p).all():
        raise ValueError("probabilidades contêm NaN/inf")
    if (p < -1e-12).any():
        raise ValueError("probabilidades negativas")
    p = np.clip(p, 0.0, 1.0)
    safe = np.where(p > 0, p, 1.0)
    h = -(p * np.log(safe)).sum(axis=axis)
    return h / LN2 if normalize else h


def _l2(v: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(v))
    if not (math.isfinite(n) and n > 0):
        raise ValueError("centroide com norma zero ou não finita")
    return v / n


def validate_embeddings(X, expected_dim: Optional[int] = None) -> np.ndarray:
    X = np.asarray(X, dtype=np.float64)
    if X.size == 0:
        if expected_dim is None:
            raise ValueError("embeddings vazios e dimensão desconhecida.")
        return np.empty((0, expected_dim))
    if X.ndim != 2:
        raise ValueError(f"embeddings devem ser 2-D; recebi shape {X.shape}.")
    if expected_dim is not None and X.shape[1] != expected_dim:
        raise ValueError(f"dimensão incompatível: embeddings têm {X.shape[1]}, esperado {expected_dim}.")
    if not np.isfinite(X).all():
        raise ValueError("embeddings contêm NaN/inf.")
    return X


# --------------------------------------------------------------------------- dados e split
def load_reference_dataset(path, text_col: str = "text", label_col: str = "label") -> tuple[pd.DataFrame, dict]:
    """Lê um CSV de rótulos (binário ou aumentado), limpa e devolve (df, relatório).

    Remove, com contagem: rótulos inválidos, textos vazios e duplicatas exatas
    (texto, rótulo, tipo). Nada é removido sem registro no relatório.
    """
    raw = pd.read_csv(path)
    for c in (text_col, label_col):
        if c not in raw.columns:
            raise ValueError(f"{path}: coluna obrigatória '{c}' ausente. Colunas: {list(raw.columns)}")
    report: dict = {"source": str(path), "rows_raw": int(len(raw))}
    text = raw[text_col].fillna("").astype(str).str.strip()
    lab = pd.to_numeric(raw[label_col], errors="coerce")
    valid_label = lab.isin([0, 1])
    empty = text.str.len() == 0
    report["rows_invalid_label"] = int((~valid_label).sum())
    report["rows_empty_text"] = int(empty.sum())
    keep = valid_label & ~empty
    d = pd.DataFrame({"text": text[keep], "label_original": lab[keep].astype(int)})
    for c in ("type", "original_text", "sample_id", "split"):
        if c in raw.columns:
            d[c] = raw.loc[keep, c]
    report["type_column_present"] = "type" in raw.columns
    if "type" not in d.columns:
        d["type"] = "original"
    if "original_text" not in d.columns:
        d["original_text"] = d["text"]
    dup = d.duplicated(["text", "label_original", "type"], keep="first")
    report["rows_duplicate_dropped"] = int(dup.sum())
    d = d[~dup].reset_index(drop=True)
    report["texts_with_label_conflict"] = int((d.groupby("text")["label_original"].nunique() > 1).sum())
    report["rows_final"] = int(len(d))
    return d, report


def reconcile_with_binary(aug: pd.DataFrame, binary: pd.DataFrame) -> dict:
    """Confere se os originais do dataset aumentado batem com o binário de referência."""
    orig = aug[aug["type"].astype(str) == "original"] if "type" in aug.columns else aug
    a = orig[["text", "label_original"]].drop_duplicates("text")
    b = binary[["text", "label_original"]].drop_duplicates("text")
    m = a.merge(b, on="text", how="left", suffixes=("_aug", "_bin"))
    present = m["label_original_bin"].notna()
    return {
        "originals_in_augmented": int(len(m)),
        "not_in_binary": int((~present).sum()),
        "label_mismatch": int((present & (m["label_original_aug"] != m["label_original_bin"])).sum()),
    }


def make_stratified_split(df: pd.DataFrame, seed: int = 42, fracs=(0.8, 0.1, 0.1),
                          group_col: str = "original_text") -> pd.DataFrame:
    """Divisão estratificada por rótulo e por grupo (variantes do mesmo texto não atravessam splits)."""
    if abs(sum(fracs) - 1.0) > 1e-9:
        raise ValueError("fracs deve somar 1.")
    rng = np.random.RandomState(seed)
    groups = df[group_col].astype(str).values if group_col in df.columns else df.index.astype(str).values
    g = pd.DataFrame({"g": groups, "y": df["label_original"].values})
    if (g.groupby("g")["y"].nunique() > 1).any():
        raise ValueError("grupo com rótulos conflitantes: não é possível dividir sem vazamento.")
    g = g.drop_duplicates("g")
    assign: Dict[str, str] = {}
    for y in sorted(g["y"].unique()):
        ids = np.array(sorted(g.loc[g["y"] == y, "g"]))
        rng.shuffle(ids)
        n = len(ids)
        n_tr, n_va = int(round(n * fracs[0])), int(round(n * fracs[1]))
        for i, gid in enumerate(ids):
            assign[gid] = SPLITS[0] if i < n_tr else (SPLITS[1] if i < n_tr + n_va else SPLITS[2])
    out = df.copy()
    out["split"] = [assign[x] for x in groups]
    return out


def centroid_mask(df: pd.DataFrame, include_augmented: bool = False) -> np.ndarray:
    """Linhas elegíveis para os centroides: somente split de treino (e só originais, por padrão)."""
    if "split" not in df.columns:
        raise ValueError("coluna 'split' ausente: use o split oficial ou make_stratified_split antes de estimar centroides.")
    m = np.asarray((df["split"].astype(str) == "train").to_numpy(), dtype=bool).copy()
    if not include_augmented and "type" in df.columns:
        m = m & (df["type"].astype(str) == "original").to_numpy()
    y = df["label_original"].to_numpy()
    for c in (0, 1):
        if int((m & (y == c)).sum()) == 0:
            raise ValueError(f"sem exemplos da classe {c} no treino elegível "
                             f"(split=train, somente originais={not include_augmented}).")
    return m


# --------------------------------------------------------------------------- centroides
@dataclass
class Centroids:
    """Centroides na ordem fixa [não tóxico, tóxico], com metadados de reprodutibilidade."""
    nontoxic: np.ndarray
    toxic: np.ndarray
    metadata: dict = field(default_factory=dict)

    @property
    def array(self) -> np.ndarray:
        return np.stack([np.asarray(self.nontoxic, float), np.asarray(self.toxic, float)])

    @property
    def dim(self) -> int:
        return int(self.array.shape[1])

    def save(self, path, overwrite: bool = False) -> Path:
        path = Path(path)
        if path.exists() and not overwrite:
            raise FileExistsError(f"{path} já existe (use overwrite=True para substituir).")
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(path, nontoxic=self.nontoxic, toxic=self.toxic,
                 meta=json.dumps(self.metadata, ensure_ascii=False, default=str))
        return path

    @classmethod
    def load(cls, path) -> "Centroids":
        with np.load(path, allow_pickle=False) as z:
            return cls(nontoxic=z["nontoxic"], toxic=z["toxic"], metadata=json.loads(str(z["meta"])))


def compute_centroids(embeddings, labels, l2_normalize: bool = True, metadata: Optional[dict] = None) -> Centroids:
    """Estratégia: média dos embeddings (já normalizados pelo encoder) e, opcionalmente, L2 no centroide."""
    X = validate_embeddings(embeddings)
    y = np.asarray(labels)
    if y.shape[0] != X.shape[0]:
        raise ValueError("embeddings e rótulos têm tamanhos diferentes.")
    if not np.isin(y, [0, 1]).all():
        raise ValueError("rótulos devem ser 0/1.")
    y = y.astype(int)
    n0, n1 = int((y == 0).sum()), int((y == 1).sum())
    if n0 == 0 or n1 == 0:
        raise ValueError(f"preciso de pelo menos um exemplo de cada classe (n_não_tóxico={n0}, n_tóxico={n1}).")
    c0, c1 = X[y == 0].mean(axis=0), X[y == 1].mean(axis=0)
    if l2_normalize:
        c0, c1 = _l2(c0), _l2(c1)
    meta = dict(metadata or {})
    meta.update(n_nontoxic=n0, n_toxic=n1, dim=int(X.shape[1]), centroid_l2_normalized=bool(l2_normalize),
                centroid_strategy="mean_of_normalized_embeddings" + ("->l2" if l2_normalize else ""))
    return Centroids(c0, c1, meta)


def check_compatible(centroids: Centroids, dim: Optional[int] = None, model_name: Optional[str] = None) -> None:
    """Impede combinar centroides de um modelo com embeddings de outro."""
    if dim is not None and int(dim) != centroids.dim:
        raise ValueError(f"centroides têm dim={centroids.dim}, embeddings têm dim={dim}.")
    saved = centroids.metadata.get("model_name")
    if model_name is not None and saved and saved != model_name:
        raise ValueError(f"centroides foram calculados com '{saved}', mas o embedder é '{model_name}'.")


# --------------------------------------------------------------------------- soft labels
def soft_labels(embeddings, centroids: Centroids, T: float = DEFAULT_TEMPERATURE, metric: str = "cosine") -> Dict[str, np.ndarray]:
    """d = dist(e, C); p = softmax([-d_ntox, -d_tox] / T); H = entropia(p)."""
    T = check_temperature(T)
    if metric not in ("cosine", "euclidean"):
        raise ValueError("metric deve ser 'cosine' ou 'euclidean'.")
    saved_metric = centroids.metadata.get("metric")
    if saved_metric and saved_metric != metric:
        raise ValueError(f"centroides foram calculados com métrica '{saved_metric}', pedido '{metric}'.")
    X = validate_embeddings(embeddings, expected_dim=centroids.dim)
    if X.shape[0] == 0:
        return {k: np.zeros(0) for k in RESULT_KEYS}
    d = cdist(X, centroids.array, metric=metric)
    if not np.isfinite(d).all():
        raise ValueError("distâncias não finitas (embedding nulo?).")
    p = softmax(-d / T, axis=1)
    h = shannon_entropy(p)
    return dict(d_nontoxic=d[:, 0], d_toxic=d[:, 1], p_nontoxic=p[:, 0], p_toxic=p[:, 1],
                entropy=h, entropy_norm=h / LN2, distance_margin=np.abs(d[:, 1] - d[:, 0]))


def label_smoothing(labels, epsilon: float = 0.1) -> tuple[np.ndarray, np.ndarray]:
    """Baseline: q_c = (1-ε)·1[c=y] + ε/2. Com ε=0.1: [0.05, 0.95] para y=1 e [0.95, 0.05] para y=0.
    Devolve (p_nontoxic, p_toxic). Convenção '0.9/0.1' NÃO é usada aqui."""
    if not (0.0 <= float(epsilon) < 1.0):
        raise ValueError("epsilon deve estar em [0, 1).")
    y = np.asarray(labels).astype(float)
    p_tox = (1.0 - epsilon) * y + epsilon / 2.0
    return 1.0 - p_tox, p_tox


def validate_texts(texts: Sequence) -> np.ndarray:
    """Máscara de textos válidos (string não vazia após strip)."""
    return np.array([isinstance(t, str) and t.strip() != "" for t in texts], dtype=bool)


def encode_in_batches(encode_fn: Callable[[List[str]], np.ndarray], texts: List[str], batch_size: int = 64) -> np.ndarray:
    if not texts:
        return np.empty((0, 0))
    parts = [np.asarray(encode_fn(texts[i:i + batch_size]), dtype=np.float64)
             for i in range(0, len(texts), batch_size)]
    return validate_embeddings(np.vstack(parts))


def infer_soft_labels(texts, encode_fn, centroids: Centroids, T: float = DEFAULT_TEMPERATURE, metric: str = "cosine",
                      model_name: Optional[str] = None, batch_size: int = 64) -> pd.DataFrame:
    """Modo inferência: textos novos, centroides fixos, sem rótulos. Entradas inválidas viram NaN com valid=False."""
    if isinstance(texts, str):
        texts = [texts]
    texts = list(texts)
    check_compatible(centroids, model_name=model_name)
    valid = validate_texts(texts)
    res = {k: np.full(len(texts), np.nan) for k in RESULT_KEYS}
    if valid.any():
        clean = [t.strip() for t, v in zip(texts, valid) if v]
        emb = encode_in_batches(encode_fn, clean, batch_size)
        check_compatible(centroids, dim=emb.shape[1])
        r = soft_labels(emb, centroids, T=T, metric=metric)
        for k in RESULT_KEYS:
            res[k][valid] = r[k]
    return pd.DataFrame({
        "text": texts, "valid": valid,
        "soft_label_nontoxic": res["p_nontoxic"], "soft_label_toxic": res["p_toxic"],
        "entropy": res["entropy"], "entropy_norm": res["entropy_norm"],
        "distance_nontoxic": res["d_nontoxic"], "distance_toxic": res["d_toxic"],
        "distance_margin": res["distance_margin"], "temperature": float(T),
    })


# --------------------------------------------------------------------------- estatísticas e saída
def entropy_stats(entropy, entropy_norm=None) -> dict:
    """Entropia em nats. ``pct_entropy_norm_gt_0.5`` usa H/ln2 > 0.5, que equivale a H > 0.3466 nats:
    é um limiar diferente de ``pct_entropy_gt_0.5`` e os dois não devem ser comparados diretamente."""
    h = np.asarray(entropy, dtype=float)
    if h.size == 0:
        return {"n": 0}
    hn = np.asarray(entropy_norm, dtype=float) if entropy_norm is not None else h / LN2
    return {
        "n": int(h.size), "mean_entropy": float(h.mean()), "median_entropy": float(np.median(h)),
        "std_entropy": float(h.std(ddof=1)) if h.size > 1 else 0.0,
        "p25_entropy": float(np.quantile(h, 0.25)), "p75_entropy": float(np.quantile(h, 0.75)),
        "p90_entropy": float(np.quantile(h, 0.90)), "p95_entropy": float(np.quantile(h, 0.95)),
        "pct_entropy_gt_0.5": float(100 * (h > 0.5).mean()),
        "pct_entropy_gt_0.69": float(100 * (h > 0.69).mean()),
        "pct_entropy_norm_gt_0.5": float(100 * (hn > 0.5).mean()),
    }


def build_output_frame(df: pd.DataFrame, res: Dict[str, np.ndarray], eps: float, meta: dict) -> pd.DataFrame:
    pn, pt = label_smoothing(df["label_original"].values, eps)
    out = pd.DataFrame({
        "text": df["text"].values,
        "label_original": df["label_original"].values.astype(int),
        "soft_label_toxic": res["p_toxic"], "soft_label_nontoxic": res["p_nontoxic"],
        "entropy": res["entropy"], "entropy_norm": res["entropy_norm"],
        "distance_toxic": res["d_toxic"], "distance_nontoxic": res["d_nontoxic"],
        "distance_margin": res["distance_margin"],
        "label_smooth_toxic": pt, "label_smooth_nontoxic": pn,
    })
    for c in PASSTHROUGH_COLS:
        if c in df.columns:
            out[c] = df[c].values
    for k, v in meta.items():
        out[k] = v
    return out


def validate_soft_output(out: pd.DataFrame, expected_rows: int) -> bool:
    problems = []
    if len(out) != expected_rows:
        problems.append(f"{len(out)} linhas, esperado {expected_rows}")
    for c in ("soft_label_toxic", "soft_label_nontoxic"):
        v = out[c].to_numpy(float)
        if not np.isfinite(v).all():
            problems.append(f"{c} não finito")
        elif ((v < -1e-12) | (v > 1 + 1e-12)).any():
            problems.append(f"{c} fora de [0, 1]")
    if len(out):
        s = out["soft_label_toxic"].to_numpy(float) + out["soft_label_nontoxic"].to_numpy(float)
        if not np.allclose(s, 1.0, atol=1e-9):
            problems.append("soma das probabilidades ≠ 1")
    if not out["label_original"].isin([0, 1]).all():
        problems.append("label_original fora de {0,1}")
    if problems:
        raise ValueError("validação da saída falhou: " + "; ".join(problems))
    return True


def write_csv_safe(df: pd.DataFrame, path, overwrite: bool = False) -> Path:
    path = Path(path)
    if path.exists() and not overwrite:
        raise FileExistsError(f"{path} já existe; não sobrescrevo sem overwrite=True.")
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False, encoding="utf-8")
    return path


def config_tag(cfg: dict) -> str:
    def clean(x) -> str:
        return re.sub(r"[^A-Za-z0-9.]+", "", str(x))
    return "_".join([clean(cfg["name"]), clean(cfg.get("loss", "unknown")), clean(cfg.get("pair_scheme", "unknown")),
                     "os" + clean(cfg.get("hard_oversample", "unknown")),
                     "cur" + clean(cfg.get("only_curated_generated", "unknown"))])


def output_csv_name(tag: str, T: float) -> str:
    """Ex.: told_br_soft_labels_minilm_supcon_intent_os3_curFalse_T1.0.csv"""
    return f"told_br_soft_labels_{tag}_T{float(T)!r}.csv"


def enrich_config(cfg: dict, stage2_meta: Optional[dict]) -> dict:
    """Preenche campos de variante a partir do meta do estágio 2. Sem meta, permanecem 'unknown'."""
    out = dict(cfg)
    for k in VARIANT_FIELDS:
        out.setdefault(k, "unknown")
    src = (stage2_meta or {}).get("config", stage2_meta or {})
    for k in VARIANT_FIELDS:
        if src.get(k) is not None:
            out[k] = src[k]
    out["stage2_meta_found"] = bool(stage2_meta)
    return out


def discover_models(models_dir, configs: Sequence[dict] = MODEL_CONFIGS) -> pd.DataFrame:
    rows = []
    for c in configs:
        p = Path(models_dir) / c["model_dir"]
        ok = p.is_dir() and ((p / "modules.json").exists() or (p / "config.json").exists())
        rows.append(dict(name=c["name"], model_dir=c["model_dir"], path=str(p),
                         status="found" if ok else "missing", dim_expected=c.get("dim_expected")))
    return pd.DataFrame(rows)


def load_stage2_meta(model_path) -> Optional[dict]:
    p = Path(model_path) / "toxic_embedder_meta.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def select_configs(mode: str, names: Optional[Sequence[str]], found: Sequence[str],
                   configs: Sequence[dict] = MODEL_CONFIGS) -> tuple[List[dict], List[str]]:
    """single: MiniLM se disponível, senão o primeiro encontrado. selected: nomes pedidos. all: todos.
    Devolve (configs prontos, nomes ausentes)."""
    known = {c["name"] for c in configs}
    if mode == "single":
        cands = [c for c in configs if c["name"] == "minilm"] or list(configs)[:1]
        cands = [c for c in cands if c["name"] in found] or [c for c in configs if c["name"] in found][:1]
    elif mode == "selected":
        if not names:
            raise ValueError("modo 'selected' exige pelo menos um nome em names.")
        unknown = set(names) - known
        if unknown:
            raise ValueError(f"nomes desconhecidos: {sorted(unknown)}. Válidos: {sorted(known)}")
        cands = [c for c in configs if c["name"] in names]
    elif mode == "all":
        cands = list(configs)
    else:
        raise ValueError("mode deve ser 'single', 'selected' ou 'all'.")
    ready = [c for c in cands if c["name"] in found]
    missing = [c["name"] for c in cands if c["name"] not in found]
    return ready, missing


def run_config(df: pd.DataFrame, emb: np.ndarray, cfg: dict, out_dir, *,
               temperatures=PROTOCOL_TEMPERATURES, eps: float = 0.1, metric: str = "cosine",
               include_augmented_centroids: bool = False, overwrite: bool = False,
               model_name: Optional[str] = None) -> dict:
    """Pipeline completo para um checkpoint: centroides (só treino) → soft labels por T → CSVs → resumo."""
    if len(emb) != len(df):
        raise ValueError(f"{len(emb)} embeddings para {len(df)} linhas.")
    out_dir = Path(out_dir)
    tag = config_tag(cfg)
    name = model_name or cfg["name"]
    mask = centroid_mask(df, include_augmented=include_augmented_centroids)
    cent = compute_centroids(
        emb[mask], df.loc[mask, "label_original"].values,
        metadata=dict(model_name=name, config_tag=tag, metric=metric, source="train",
                      include_augmented=bool(include_augmented_centroids), n_rows_source=int(mask.sum()),
                      config=cfg))
    cent_path = cent.save(out_dir / "centroids" / f"centroids_{tag}.npz", overwrite=overwrite)
    y = df["label_original"].values
    rows, files = [], []
    for T in dict.fromkeys(float(t) for t in temperatures):
        grid = "protocol" if T in PROTOCOL_TEMPERATURES else "sensitivity"
        res = soft_labels(emb, cent, T=T, metric=metric)
        meta = dict(temperature=T, metric=metric, model_name=name, config_tag=tag,
                    model_config=json.dumps(cfg, ensure_ascii=False, default=str),
                    centroid_source="train", include_augmented_centroids=bool(include_augmented_centroids))
        out = build_output_frame(df, res, eps, meta)
        validate_soft_output(out, len(df))
        path = write_csv_safe(out, out_dir / output_csv_name(tag, T), overwrite=overwrite)
        files.append(str(path))
        pred = res["p_toxic"] > res["p_nontoxic"]
        rows.append(dict(config_tag=tag, model=name, T=T, grid=grid, **entropy_stats(res["entropy"], res["entropy_norm"]),
                         pct_disagree=float(100 * (pred.astype(int) != y).mean()),
                         mean_pmax=float(np.maximum(res["p_toxic"], res["p_nontoxic"]).mean()), csv=str(path)))
    pn, pt = label_smoothing(y, eps)
    h_ls = shannon_entropy(np.stack([pn, pt], axis=1))
    rows.append(dict(config_tag=tag, model=name, T="label_smoothing", grid="baseline",
                     **entropy_stats(h_ls), pct_disagree=float(100 * ((pt > pn).astype(int) != y).mean()),
                     mean_pmax=float(np.maximum(pt, pn).mean()), csv=""))
    summary = pd.DataFrame(rows)
    summary.to_csv(out_dir / f"summary_{tag}.csv", index=False)
    return dict(summary=summary, centroids=cent, centroid_path=cent_path, csv_files=files, config_tag=tag)


def plot_entropy_hist(out: pd.DataFrame, path, T: float, thresholds=ENTROPY_THRESHOLDS) -> Path:
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(8.5, 4.6))
    bins = np.linspace(0, LN2, 36)
    for lab, name in ((0, "não tóxico"), (1, "tóxico")):
        e = out.loc[out["label_original"] == lab, "entropy"].values
        ax.hist(e, bins=bins, histtype="step", linewidth=1.8, label=f"{name} (n={len(e):,})")
    for t in thresholds:
        ax.axvline(t, linestyle="--", linewidth=1, color="#33322f")
        ax.text(t, ax.get_ylim()[1] * 0.95, f" {t}", fontsize=8, va="top")
    ax.set_title(f"Entropia dos soft labels (T={T:g}; máx. ln2≈0.693)", loc="left")
    ax.set_xlabel("entropia (nats)"); ax.set_ylabel("nº de comentários")
    ax.legend(frameon=False, fontsize=9)
    fig.tight_layout()
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, facecolor="white")
    plt.close(fig)
    return path
