# ====== CD31 subset analysis with robust cell-ID matching (.1 vs -1) ======
# Run: python3 endothelialcellanalysis.py   from the folder with the two .csv.gz files

import os, glob, re
import pandas as pd
import scanpy as sc
from scipy import sparse

print("CWD =", os.getcwd())
print("Here:", glob.glob("*"))

expr_path = "GSE199460_normalized_expr.cd31_selection.sctransform.csv.gz"
meta_path = "GSE199460_cell_annotation.meta_data.cd31_selection.csv.gz"

assert os.path.exists(expr_path), f"Can't find: {expr_path}"
assert os.path.exists(meta_path), f"Can't find: {meta_path}"

print("Loading expression (CD31, SCTransform-normalized)...")
expr = pd.read_csv(expr_path, index_col=0)   # rows=genes, cols=cells

print("Loading metadata (CD31)...")
meta = pd.read_csv(meta_path, index_col=0)   # rows=cells, cols=annotations

# ---------- Helper: normalize cell IDs so they match ----------
def normalize_ids(idx: pd.Index, remove_prefix=False):
    s = pd.Index(idx.astype(str)).str.strip()
    # Remove trailing "-1", "-2", ".1", ".2", etc. (10x style suffixes)
    s = s.str.replace(r"[-\.]\d+$", "", regex=True)
    # Optionally remove sample prefixes like "EAE1_" if needed
    if remove_prefix:
        s = s.str.replace(r"^[^_]+_", "", regex=True)
    return s

# Detect if one side has a sample prefix (e.g., "EAE1_") and the other doesn't
expr_has_prefix = expr.columns.astype(str).str.contains("_").any()
meta_has_prefix = meta.index.astype(str).str.contains("_").any()

# Normalize both (strip suffixes)
expr_norm = normalize_ids(pd.Index(expr.columns), remove_prefix=False)
meta_norm = normalize_ids(pd.Index(meta.index), remove_prefix=False)

# If exactly one side has prefixes, drop prefixes on that side only
if expr_has_prefix and not meta_has_prefix:
    expr_norm = normalize_ids(pd.Index(expr.columns), remove_prefix=True)
elif meta_has_prefix and not expr_has_prefix:
    meta_norm = normalize_ids(pd.Index(meta.index), remove_prefix=True)

print("Expr IDs (first 3) raw:", list(expr.columns[:3]))
print("Meta IDs (first 3) raw:", list(meta.index[:3]))
print("Expr IDs (first 3) norm:", list(expr_norm[:3]))
print("Meta IDs (first 3) norm:", list(meta_norm[:3]))

# Reassign normalized IDs for alignment
expr_can = expr.copy()
expr_can.columns = expr_norm
meta_can = meta.copy()
meta_can.index = meta_norm

common = expr_can.columns.intersection(meta_can.index)
print(f"Cells in expression: {expr.shape[1]}")
print(f"Cells in metadata:   {meta.shape[0]}")
print(f"Common after norm:   {common.size}")

if common.size == 0:
    raise ValueError(
        "Still zero overlap after normalization. Check the 'raw' vs 'norm' prints above. "
        "If endings or prefixes look different in some other way, tell me and I’ll tweak it."
    )

# Subset to shared cells (same order)
expr_can = expr_can.loc[:, common]
meta_can = meta_can.loc[common]

# ---------- Build AnnData ----------
adata = sc.AnnData(X=sparse.csr_matrix(expr_can.values.T))
adata.var_names = expr_can.index
adata.obs_names = common
adata.obs = meta_can

adata.var_names_make_unique()
print("adata shape (cells x genes):", adata.n_obs, "x", adata.n_vars)
print("Metadata cols (first 12):", list(adata.obs.columns)[:12])

# ---------- PCA → neighbors → UMAP ----------
print("\nRunning PCA / neighbors / UMAP...")
sc.tl.pca(adata, svd_solver="arpack")
sc.pp.neighbors(adata, n_neighbors=10, n_pcs=30)
sc.tl.umap(adata)

# ---------- Plot ----------
sc.settings.figdir = "."
possible_labels = [c for c in adata.obs.columns
                   if c.lower() in (
                       "cell_type", "celltype", "annotation", "celltype_major",
                       "cell_subtype", "cluster", "seurat_clusters", "cellclass"
                   )]
if len(possible_labels) > 0:
    label_col = possible_labels[0]
    print(f"Coloring UMAP by: {label_col}")
    sc.pl.umap(adata, color=label_col, show=False, save="_cd31.png")
else:
    print("No obvious cell-type column found; computing Leiden clusters.")
    sc.tl.leiden(adata, key_added="clusters")
    sc.pl.umap(adata, color="clusters", show=False, save="_clusters.png")

# ---------- Save ----------
adata.write("cd31_subset_processed.h5ad")
print("\nSaved files:")
print(" - cd31_subset_processed.h5ad")
print(" - umap_cd31.png  (or umap_clusters.png)")
