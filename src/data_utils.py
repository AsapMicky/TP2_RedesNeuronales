"""
Utilidades para la preparación del dataset de lesiones de piel (TP2 - CNN).

Resuelven el "recordatorio" de la consigna: hay imágenes duplicadas (incluso
copias exactas de Train dentro de Val => data leakage). Acá las detectamos,
rearmamos un pool limpio y volvemos a splitear con estratificación.

Pipeline:
    1. Recolectar todas las imágenes de un dataset organizado por carpetas/clase.
    2. Dedup EXACTO por hash de contenido (MD5) -> elimina el leakage train<->val.
    3. Dedup NEAR-DUPLICATE por perceptual hash (phash) -> caza recortes /
       recompresiones de la misma foto (rigor extra, configurable).
    4. Re-split ESTRATIFICADO en train/val/test copiando a un árbol nuevo.

Todo queda reportado para poder documentar las decisiones tomadas.
"""

import os
import csv
import shutil
import hashlib
from collections import defaultdict, Counter

from PIL import Image
import imagehash
from sklearn.model_selection import train_test_split

IMG_EXTS = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff")


# --------------------------------------------------------------------------- #
# 1. Recolección
# --------------------------------------------------------------------------- #
def collect_images(roots):
    """Recolecta (path, clase, split_origen) desde uno o varios árboles
    root/<split opcional>/<clase>/<archivo>. Acá pasamos train/ y val/ por
    separado para poder reportar el leakage cruzado.

    `roots` es un dict {nombre_origen: ruta_raiz}, p.ej.
    {"train": ".../train", "val": ".../val"}.
    """
    records = []
    for origin, root in roots.items():
        for cls in sorted(os.listdir(root)):
            cls_dir = os.path.join(root, cls)
            if not os.path.isdir(cls_dir):
                continue
            for fname in os.listdir(cls_dir):
                if fname.lower().endswith(IMG_EXTS):
                    records.append(
                        {
                            "path": os.path.join(cls_dir, fname),
                            "cls": cls,
                            "origin": origin,
                            "fname": fname,
                        }
                    )
    return records


# --------------------------------------------------------------------------- #
# 2. Dedup exacto (MD5)
# --------------------------------------------------------------------------- #
def md5_of_file(path, chunk=1 << 16):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def dedup_exact(records):
    """Agrupa por MD5 y se queda con UNA copia por grupo. Devuelve
    (records_unicos, reporte). El reporte separa el leakage train<->val."""
    by_hash = defaultdict(list)
    for r in records:
        r["md5"] = md5_of_file(r["path"])
        by_hash[r["md5"]].append(r)

    kept, removed = [], []
    leakage_pairs = []  # mismo contenido en distintos origins (train/val)
    for h, group in by_hash.items():
        # Si el grupo toca más de un origin, es leakage entre splits.
        origins = {g["origin"] for g in group}
        if len(origins) > 1:
            leakage_pairs.append(group)
        # Nos quedamos con la primera aparición (orden estable).
        kept.append(group[0])
        removed.extend(group[1:])

    report = {
        "n_in": len(records),
        "n_unique": len(kept),
        "n_removed_exact": len(removed),
        "n_leakage_groups": len(leakage_pairs),
        "leakage_pairs": leakage_pairs,
        "removed": removed,
    }
    return kept, report


# --------------------------------------------------------------------------- #
# 3. Dedup near-duplicate (perceptual hash)
# --------------------------------------------------------------------------- #
def dedup_near(records, max_distance=5, within_class_only=True):
    """Detecta near-duplicates por phash (Hamming <= max_distance).

    - within_class_only=True: solo elimina near-dups dentro de la misma clase
      (conservador: no perdemos ejemplos por colisiones entre clases).
    - Los pares near-dup ENTRE clases se reportan como 'sospechosos' pero no se
      borran (podrían ser mislabels para revisar a mano).

    Devuelve (records_filtrados, reporte).
    """
    for r in records:
        try:
            with Image.open(r["path"]) as im:
                r["phash"] = imagehash.phash(im.convert("RGB"))
        except Exception as e:  # imagen corrupta
            r["phash"] = None
            r["phash_error"] = str(e)

    valid = [r for r in records if r["phash"] is not None]

    removed_idx = set()
    near_groups = []          # grupos eliminados (misma clase)
    cross_class_pairs = []    # sospechosos (distinta clase), solo reporte

    # Comparación O(n^2): el dataset es chico (~800), alcanza de sobra.
    for i in range(len(valid)):
        if i in removed_idx:
            continue
        for j in range(i + 1, len(valid)):
            if j in removed_idx:
                continue
            dist = valid[i]["phash"] - valid[j]["phash"]
            if dist <= max_distance:
                if valid[i]["cls"] == valid[j]["cls"]:
                    removed_idx.add(j)
                    near_groups.append((valid[i], valid[j], dist))
                elif not within_class_only:
                    removed_idx.add(j)
                    near_groups.append((valid[i], valid[j], dist))
                else:
                    cross_class_pairs.append((valid[i], valid[j], dist))

    kept = [r for k, r in enumerate(valid) if k not in removed_idx]
    report = {
        "n_in": len(records),
        "n_unique": len(kept),
        "n_removed_near": len(removed_idx),
        "max_distance": max_distance,
        "near_groups": near_groups,
        "cross_class_pairs": cross_class_pairs,
    }
    return kept, report


# --------------------------------------------------------------------------- #
# 4. Re-split estratificado + copia a disco
# --------------------------------------------------------------------------- #
def stratified_split(records, val_size=0.15, test_size=0.15, seed=42):
    """Split estratificado por clase en train/val/test.
    Primero separa test, después val sobre el remanente."""
    y = [r["cls"] for r in records]

    train_val, test = train_test_split(
        records, test_size=test_size, stratify=y, random_state=seed
    )
    # val relativo al remanente para que el global quede ~val_size
    rel_val = val_size / (1.0 - test_size)
    y_tv = [r["cls"] for r in train_val]
    train, val = train_test_split(
        train_val, test_size=rel_val, stratify=y_tv, random_state=seed
    )
    return {"train": train, "val": val, "test": test}


def write_split(splits, out_dir, manifest_path=None):
    """Copia las imágenes al árbol out_dir/<split>/<clase>/ y, opcionalmente,
    escribe un manifest CSV con la trazabilidad (origen -> destino)."""
    if os.path.exists(out_dir):
        shutil.rmtree(out_dir)
    rows = []
    for split, recs in splits.items():
        for r in recs:
            dst_dir = os.path.join(out_dir, split, r["cls"])
            os.makedirs(dst_dir, exist_ok=True)
            dst = os.path.join(dst_dir, r["fname"])
            # Evita colisiones de nombre dentro de la misma clase/split.
            if os.path.exists(dst):
                base, ext = os.path.splitext(r["fname"])
                dst = os.path.join(dst_dir, f"{base}_{r['md5'][:6]}{ext}")
            shutil.copy2(r["path"], dst)
            rows.append(
                {
                    "split": split,
                    "cls": r["cls"],
                    "src": r["path"],
                    "dst": dst,
                    "origin": r["origin"],
                    "md5": r.get("md5", ""),
                }
            )
    if manifest_path:
        with open(manifest_path, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(
                f, fieldnames=["split", "cls", "src", "dst", "origin", "md5"]
            )
            w.writeheader()
            w.writerows(rows)
    return rows


def class_counts(splits):
    """Tabla {clase: {split: n}} para reportar la distribución final."""
    table = defaultdict(lambda: defaultdict(int))
    for split, recs in splits.items():
        c = Counter(r["cls"] for r in recs)
        for cls, n in c.items():
            table[cls][split] = n
    return table


# --------------------------------------------------------------------------- #
# Orquestador
# --------------------------------------------------------------------------- #
def build_clean_dataset(
    roots,
    out_dir,
    near_dup=True,
    near_distance=5,
    val_size=0.15,
    test_size=0.15,
    seed=42,
    manifest_path=None,
    verbose=True,
):
    """Pipeline completo: recolecta -> dedup exacto -> (near-dup) -> split
    estratificado -> copia. Devuelve un dict con todos los reportes."""
    records = collect_images(roots)
    if verbose:
        print(f"[collect] {len(records)} imágenes en {list(roots)}")

    kept, rep_exact = dedup_exact(records)
    if verbose:
        print(
            f"[dedup exacto] {rep_exact['n_removed_exact']} duplicados exactos "
            f"eliminados ({rep_exact['n_leakage_groups']} grupos eran "
            f"leakage train<->val). Quedan {rep_exact['n_unique']}."
        )

    rep_near = None
    if near_dup:
        kept, rep_near = dedup_near(kept, max_distance=near_distance)
        if verbose:
            print(
                f"[dedup near] {rep_near['n_removed_near']} near-duplicates "
                f"(phash<= {near_distance}) eliminados. "
                f"{len(rep_near['cross_class_pairs'])} pares sospechosos "
                f"entre clases (solo reporte). Quedan {rep_near['n_unique']}."
            )

    splits = stratified_split(kept, val_size=val_size, test_size=test_size, seed=seed)
    rows = write_split(splits, out_dir, manifest_path=manifest_path)
    if verbose:
        n = {k: len(v) for k, v in splits.items()}
        print(f"[split estratificado] {n} -> copiado a {out_dir}")

    return {
        "records": records,
        "kept": kept,
        "splits": splits,
        "report_exact": rep_exact,
        "report_near": rep_near,
        "counts": class_counts(splits),
        "rows": rows,
    }
