# gse10072_analysis.py
#
# GSE10072 analysis pipeline (gene-level, multi-factor)
#
# Steps:
# 1. Load local "GSE10072_series_matrix.txt" from ./data
# 2. Build expression matrix (probes × samples)
# 3. Use GEOparse to fetch GSM metadata (title, gender, smoking status)
# 4. Derive tumor_status, smoker_group, sex
# 5. Log2 check/transform
# 6. Collapse probes -> genes using GPL96 annotation (gene symbols)
# 7. Multi-factor linear model:
#       Expression ~ Tumor + Smoker + Sex   (per gene)
#    -> tumor vs normal, smoker vs others, male vs female
# 8. Volcano plots, PCA, optional UMAP, heatmaps
# 9. Shared top gene summary across all three effects
# 10. Generate Markdown report in ./output

import os
import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.multitest import multipletests
import statsmodels.api as sm
import GEOparse
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.decomposition import PCA


# ========== PATHS ==========

def get_paths():
    script_dir = os.path.dirname(os.path.abspath(__file__))

    data_dir = os.path.join(script_dir, "data")
    os.makedirs(data_dir, exist_ok=True)

    out_dir = os.path.join(script_dir, "output")
    os.makedirs(out_dir, exist_ok=True)

    expr_path = os.path.join(data_dir, "GSE10072_series_matrix.txt")
    meta_cache = os.path.join(data_dir, "GSE10072_metadata_from_GSM.csv")

    return expr_path, data_dir, out_dir, meta_cache


# ========== LOAD EXPRESSION MATRIX (PROBES) ==========

def load_expression_matrix(expr_path):
    if not os.path.exists(expr_path):
        raise FileNotFoundError(
            f"Expression file not found:\n  {expr_path}\n"
            "Place 'GSE10072_series_matrix.txt' inside the data folder."
        )

    print(f"\nLoading expression file: {expr_path}")

    with open(expr_path, "r", encoding="utf-8", errors="ignore") as f:
        lines = f.readlines()

    start = None
    end = None
    for i, line in enumerate(lines):
        if line.startswith("!series_matrix_table_begin"):
            start = i + 1
        elif line.startswith("!series_matrix_table_end"):
            end = i
            break

    if start is None or end is None:
        raise RuntimeError("Could not find table begin/end markers in series matrix.")

    from io import StringIO
    table_str = "".join(lines[start:end])
    expr = pd.read_csv(StringIO(table_str), sep="\t")

    expr = expr.set_index(expr.columns[0])
    expr = expr.apply(pd.to_numeric, errors="coerce")

    print(f"Probe-level expression shape: {expr.shape[0]} probes × {expr.shape[1]} samples")
    print("Example sample IDs:", list(expr.columns[:5]))

    return expr


# ========== FETCH METADATA FROM GSM PAGES ==========

def fetch_gsm_metadata(sample_ids, data_dir, cache_path):
    """
    Use GEOparse to download metadata for each GSM sample.
    Extracts:
      - title
      - gender (Gender: ...)
      - smoking status (Cigarette Smoking Status: ...)
      - disease state (for tumor/normal)
    """
    if os.path.exists(cache_path):
        print(f"\nLoading cached metadata: {cache_path}")
        return pd.read_csv(cache_path, index_col=0)

    records = []

    print("\nFetching GSM metadata (this may take a bit on first run)...")

    for gsm_id in sample_ids:
        print(f"  Fetching: {gsm_id}")
        gsm = GEOparse.get_GEO(geo=gsm_id, destdir=data_dir, silent=True)
        md = gsm.metadata

        title = md.get("title", [""])[0]

        char_lines = md.get("characteristics_ch1", [])
        char_dict = {}
        for line in char_lines:
            if ":" in line:
                key, val = line.split(":", 1)
                key = key.strip().lower()
                val = val.strip()
                char_dict[key] = val

        gender = char_dict.get("gender", "")
        if not gender:
            gender = char_dict.get("sex", "")

        smoking = char_dict.get("cigarette smoking status", "")
        if not smoking:
            smoking = char_dict.get("smoking status", "")

        disease = char_dict.get("disease state", "")

        records.append({
            "gsm": gsm_id,
            "title": title,
            "gender_raw": gender,
            "smoking_raw": smoking,
            "disease_raw": disease
        })

    pheno = pd.DataFrame.from_records(records).set_index("gsm")
    pheno.to_csv(cache_path)
    print(f"Saved metadata to cache: {cache_path}")

    return pheno


# ========== DERIVED VARIABLES (TUMOR, SMOKER, SEX) ==========

def derive_metadata(pheno):
    pheno = pheno.copy()

    def clean_sex(x):
        t = str(x).strip().lower()
        if t.startswith("m"):
            return "male"
        if t.startswith("f"):
            return "female"
        return "unknown"

    pheno["sex"] = pheno["gender_raw"].apply(clean_sex)

    def classify_tumor(title, disease):
        t = str(title).lower()
        d = str(disease).lower()
        if "tumor" in t or "adenocarcinoma" in d:
            return "tumor"
        if "normal" in t:
            return "normal"
        return "unknown"

    pheno["tumor_status"] = [
        classify_tumor(t, d) for t, d in zip(pheno["title"], pheno["disease_raw"])
    ]

    def classify_smoking(s):
        s = str(s).lower()
        if "never" in s:
            return "non-smoker"
        if "former" in s:
            return "former-smoker"
        if "current" in s:
            return "smoker"
        if "smoker" in s:
            return "smoker"
        return "unknown"

    pheno["smoker_group"] = pheno["smoking_raw"].apply(classify_smoking)

    print("\nTumor status counts:")
    print(pheno["tumor_status"].value_counts(dropna=False))

    print("\nSmoking group counts:")
    print(pheno["smoker_group"].value_counts(dropna=False))

    print("\nSex counts:")
    print(pheno["sex"].value_counts(dropna=False))

    return pheno


# ========== LOG2 TRANSFORMATION ==========

def maybe_log2(expr):
    max_val = float(np.nanmax(expr.values))
    print(f"\nMax probe-level value: {max_val:.2f}")
    if max_val > 50:
        print("Applying log2(x+1)...")
        return np.log2(expr + 1)
    print("Already log-scale.")
    return expr


# ========== GPL96 ANNOTATION (PROBE -> GENE) ==========

def load_gpl_annotation(data_dir, gpl_id="GPL96"):
    """
    Load platform annotation for GPL96 and return a DataFrame
    mapping probe ID -> gene_symbol.

    Expects a file in data_dir whose name contains gpl_id and
    includes a platform table between !platform_table_begin/end.
    """
    files = os.listdir(data_dir)
    candidates = [f for f in files if gpl_id in f]

    if not candidates:
        raise FileNotFoundError(
            f"No GPL file containing '{gpl_id}' found in {data_dir}.\n"
            f"Files in directory: {files}\n"
            "Download GPL96 Annotation SOFT file (e.g., GPL96.annot or GPL96_family.soft) "
            "and place it in the 'data' folder."
        )

    gpl_path = os.path.join(data_dir, candidates[0])
    print(f"\nLoading platform annotation from: {gpl_path}")

    with open(gpl_path, "r", encoding="utf-8", errors="ignore") as f:
        lines = f.readlines()

    start = None
    end = None
    for i, line in enumerate(lines):
        if line.startswith("!platform_table_begin"):
            start = i + 1
        elif line.startswith("!platform_table_end"):
            end = i
            break

    if start is None or end is None:
        raise RuntimeError("Could not find platform_table_begin/end in GPL file.")

    from io import StringIO
    table_str = "".join(lines[start:end])
    gpl = pd.read_csv(StringIO(table_str), sep="\t")

    cols_lower = {c.lower(): c for c in gpl.columns}
    if "id" not in cols_lower:
        raise RuntimeError("GPL file is missing 'ID' column.")
    id_col = cols_lower["id"]

    gene_col = None
    for cand in ["gene symbol", "gene_symbol", "symbol"]:
        if cand in cols_lower:
            gene_col = cols_lower[cand]
            break

    if gene_col is None:
        raise RuntimeError("Could not find a gene symbol column in GPL file.")

    annot = gpl[[id_col, gene_col]].rename(
        columns={id_col: "probe_id", gene_col: "gene_symbol"}
    )
    annot = annot.dropna(subset=["probe_id"]).set_index("probe_id")

    print("Annotation preview:")
    print(annot.head())

    return annot


# ========== COLLAPSE PROBES -> GENES ==========

def collapse_probes_to_genes(expr_probes, annot):
    """
    Merge probe-level expression with GPL96 annotation and collapse to gene level.
    For probes mapped to multiple symbols (e.g., "GENE1 /// GENE2"), keep the first.
    Aggregate by taking the mean expression across probes for each gene.
    """
    print("\nCollapsing probes -> gene symbols...")
    df = expr_probes.merge(annot, left_index=True, right_index=True, how="left")

    # Clean gene_symbol
    df["gene_symbol"] = df["gene_symbol"].astype(str)
    df["gene_symbol"] = df["gene_symbol"].replace(["", "nan"], np.nan)
    df["gene_symbol"] = df["gene_symbol"].str.split(" /// ").str[0]
    df = df.dropna(subset=["gene_symbol"])

    # Group by gene_symbol and average probes
    expr_genes = df.groupby("gene_symbol").mean(numeric_only=True)

    print(f"Collapsed from {expr_probes.shape[0]} probes to {expr_genes.shape[0]} genes.")
    return expr_genes


# ========== MULTI-FACTOR DEG MODEL ==========

def deg_multifactor(expr_genes, pheno, min_samples=40):
    """
    Multi-factor linear model per gene:
        expression ~ tumor_bin + smoker_bin + sex_bin

    Where:
      tumor_bin  = 1 for tumor, 0 for normal (others dropped)
      smoker_bin = 1 for current smoker, 0 for non-smoker/former
      sex_bin    = 1 for male, 0 for female

    Returns:
      DataFrame (genes x coefficients/pvalues/FDRs) with columns:
        log2FC_tumor_vs_normal, p_tumor, padj_tumor
        log2FC_smoker_vs_other, p_smoker, padj_smoker
        log2FC_male_vs_female, p_sex, padj_sex
    """
    # Align samples
    common = expr_genes.columns.intersection(pheno.index)
    expr = expr_genes[common]
    ph = pheno.loc[common].copy()

    # Design variables
    ph["tumor_bin"] = ph["tumor_status"].map({"normal": 0, "tumor": 1})
    ph["sex_bin"] = ph["sex"].map({"female": 0, "male": 1})
    # 1 for current smoker, 0 for non-/former-smoker
    ph["smoker_bin"] = ph["smoker_group"].map(
        {"smoker": 1, "non-smoker": 0, "former-smoker": 0}
    )

    design = ph[["tumor_bin", "smoker_bin", "sex_bin"]]
    design = design.dropna()
    samples = design.index.tolist()

    if len(samples) < min_samples:
        raise ValueError(f"Not enough samples for multi-factor model (n={len(samples)}).")

    expr = expr[samples]
    design = design.loc[samples]

    X = sm.add_constant(design)  # adds intercept
    n_genes = expr.shape[0]

    coef_tumor = np.zeros(n_genes)
    p_tumor = np.ones(n_genes)
    coef_smoker = np.zeros(n_genes)
    p_smoker = np.ones(n_genes)
    coef_sex = np.zeros(n_genes)
    p_sex = np.ones(n_genes)

    print("\nFitting multi-factor linear model per gene...")
    for i, gene in enumerate(expr.index):
        y = expr.loc[gene].values
        model = sm.OLS(y, X).fit()

        coef_tumor[i] = model.params.get("tumor_bin", np.nan)
        p_tumor[i] = model.pvalues.get("tumor_bin", np.nan)

        coef_smoker[i] = model.params.get("smoker_bin", np.nan)
        p_smoker[i] = model.pvalues.get("smoker_bin", np.nan)

        coef_sex[i] = model.params.get("sex_bin", np.nan)
        p_sex[i] = model.pvalues.get("sex_bin", np.nan)

    res = pd.DataFrame({
        "log2FC_tumor_vs_normal": coef_tumor,
        "p_tumor": p_tumor,
        "log2FC_smoker_vs_other": coef_smoker,
        "p_smoker": p_smoker,
        "log2FC_male_vs_female": coef_sex,
        "p_sex": p_sex,
    }, index=expr.index)

    # FDR for each effect
    for p_col, q_col in [("p_tumor", "padj_tumor"),
                         ("p_smoker", "padj_smoker"),
                         ("p_sex", "padj_sex")]:
        valid = res[p_col].replace([np.inf, -np.inf], np.nan).dropna()
        q = np.ones(len(res))
        if len(valid) > 0:
            _, q_valid, _, _ = multipletests(valid.values, method="fdr_bh")
            q[valid.index.to_series().map(dict(zip(valid.index, range(len(valid))))).fillna(-1).astype(int) >= 0] = q_valid
        res[q_col] = q

    return res


# ========== HEATMAP ==========

def plot_heatmap(expr, results, top_n, out_path, title="Top DEGs Heatmap"):
    top_genes = results.sort_values("padj").head(top_n).index
    data = expr.loc[top_genes]

    plt.figure(figsize=(10, 8))
    sns.heatmap(
        data,
        cmap="vlag",
        center=0
    )
    plt.title(title)
    plt.tight_layout()
    plt.savefig(out_path, dpi=300)
    plt.close()


# ========== PCA PLOTS ==========

def plot_pca(expr, pheno, group_col, out_path, title="PCA Plot"):
    """
    Make a 2D PCA plot colored by a metadata column.
    """
    common = expr.columns.intersection(pheno.index)
    X = expr[common].T
    groups = pheno.loc[common, group_col].astype(str)

    pca = PCA(n_components=2, random_state=0)
    comps = pca.fit_transform(X)

    var1 = pca.explained_variance_ratio_[0] * 100
    var2 = pca.explained_variance_ratio_[1] * 100

    df_plot = pd.DataFrame({
        "PC1": comps[:, 0],
        "PC2": comps[:, 1],
        group_col: groups.values
    })

    sns.set_style("whitegrid")
    sns.set_context("talk")

    plt.figure(figsize=(8, 7))
    ax = sns.scatterplot(
        data=df_plot,
        x="PC1",
        y="PC2",
        hue=group_col,
        s=70,
        edgecolor="black",
        linewidth=0.6,
        alpha=0.85,
    )

    plt.axhline(0, color="lightgray", lw=0.8, ls="--")
    plt.axvline(0, color="lightgray", lw=0.8, ls="--")

    plt.xlabel(f"PC1 ({var1:.1f}% variance)", fontsize=12)
    plt.ylabel(f"PC2 ({var2:.1f}% variance)", fontsize=12)
    plt.title(title, fontsize=14)

    plt.legend(title=group_col, frameon=True, loc="best")

    plt.tight_layout()
    plt.savefig(out_path, dpi=300)
    plt.close()


# ========== UMAP PLOTS (OPTIONAL) ==========

def plot_umap(expr, pheno, group_col, out_path, title="UMAP Plot"):
    """
    2D UMAP colored by group_col.
    Requires umap-learn to be installed.
    """
    try:
        import umap
    except ImportError:
        print(f"umap-learn not installed; skipping UMAP for {group_col}.")
        return

    common = expr.columns.intersection(pheno.index)
    X = expr[common].T
    groups = pheno.loc[common, group_col].astype(str)

    reducer = umap.UMAP(random_state=0)
    emb = reducer.fit_transform(X)

    df_plot = pd.DataFrame({
        "UMAP1": emb[:, 0],
        "UMAP2": emb[:, 1],
        group_col: groups.values
    })

    sns.set_style("whitegrid")
    sns.set_context("talk")

    plt.figure(figsize=(8, 7))
    sns.scatterplot(
        data=df_plot,
        x="UMAP1",
        y="UMAP2",
        hue=group_col,
        s=70,
        edgecolor="black",
        linewidth=0.6,
        alpha=0.85,
    )
    plt.title(title)
    plt.tight_layout()
    plt.savefig(out_path, dpi=300)
    plt.close()


# ========== VOLCANO PLOTS ==========

def plot_volcano(df, fc_col, out_path, title="", p_col="padj", top_n=3, **kwargs):
    """
    Volcano plot with directional colors and labeled genes.

    df must contain:
      - fc_col: log2 fold change column
      - p_col: adjusted p-value (FDR)
      - index = gene_symbol (ideally)
    """

    import matplotlib.patches as Patch

    if "top_n_labels" in kwargs:
        try:
            top_n = int(kwargs["top_n_labels"])
        except Exception:
            pass

    df = df.copy().dropna(subset=[fc_col, p_col])
    df["neglog10FDR"] = -np.log10(df[p_col] + 1e-300)

    sig = df[p_col] < 0.05
    df["color"] = "gray"
    df.loc[(sig) & (df[fc_col] > 0), "color"] = "red"
    df.loc[(sig) & (df[fc_col] < 0), "color"] = "blue"

    # For labels, index is already gene symbol after collapse
    def label_for(idx):
        return str(idx)

    df_sorted = df.sort_values(p_col).head(top_n)
    labeled_idx = set(df_sorted.index)

    sig_df = df[sig].copy()
    if not sig_df.empty:
        up_idx = sig_df[fc_col].idxmax()
        down_idx = sig_df[fc_col].idxmin()
        labeled_idx.add(up_idx)
        labeled_idx.add(down_idx)

    plt.figure(figsize=(10, 7))
    plt.scatter(
        df[fc_col],
        df["neglog10FDR"],
        c=df["color"],
        s=12,
        alpha=0.7,
        edgecolor="none"
    )

    plt.axhline(-np.log10(0.05), color="green", linestyle="--", linewidth=1)
    plt.axvline(1, color="blue", linestyle="--", linewidth=1)
    plt.axvline(-1, color="blue", linestyle="--", linewidth=1)

    for idx in labeled_idx:
        row = df.loc[idx]
        x = row[fc_col]
        y = row["neglog10FDR"]
        txt = label_for(idx)
        plt.text(
            x,
            y + 0.3,
            txt,
            fontsize=9,
            ha="center",
            color="black",
            weight="bold",
        )

    legend_elements = [
        Patch.Patch(color="red", label="Up-regulated (FDR < 0.05)"),
        Patch.Patch(color="blue", label="Down-regulated (FDR < 0.05)"),
        Patch.Patch(color="gray", label="Not significant"),
    ]
    plt.legend(handles=legend_elements, frameon=True)

    plt.xlabel("log2 Fold Change")
    plt.ylabel("-log10(FDR)")
    plt.title(title)
    plt.tight_layout()
    plt.savefig(out_path, dpi=300)
    plt.close()


# ========== SHARED TOP GENES SUMMARY ==========

def summarize_shared_top_genes(tumor_degs, smoker_degs, sex_degs, out_path, top_n=100):
    """
    Look at overlap of top-N (by FDR) genes across the three contrasts.
    Index is gene_symbol.
    """

    def prep(df, fc_col, label_prefix):
        sub = df.sort_values("padj").head(top_n).copy()
        sub = sub[[fc_col, "padj"]].rename(
            columns={
                fc_col: f"{label_prefix}_log2FC",
                "padj": f"{label_prefix}_FDR"
            }
        )
        return sub

    t = prep(tumor_degs, "log2FC_tumor_vs_normal", "tumor_vs_normal")
    s = prep(smoker_degs, "log2FC_smoker_vs_other", "smoker_vs_other")
    x = prep(sex_degs, "log2FC_male_vs_female", "male_vs_female")

    merged = t.join(s, how="outer").join(x, how="outer")

    merged["in_tumor_vs_normal"] = ~merged["tumor_vs_normal_log2FC"].isna()
    merged["in_smoker_vs_other"] = ~merged["smoker_vs_other_log2FC"].isna()
    merged["in_male_vs_female"] = ~merged["male_vs_female_log2FC"].isna()

    merged.to_csv(out_path)
    print(f"\nShared top-gene summary written to: {out_path}")


# ========== SMALL HELPER: COUNT DEGS ==========

def count_degs(res, fc_col, padj_col="padj", fc_thresh=1.0, fdr_thresh=0.05):
    mask = (res[padj_col] < fdr_thresh) & (res[fc_col].abs() >= fc_thresh)
    return mask.sum()


# ========== REPORT GENERATION ==========

def write_markdown_report(out_dir, pheno, expr_genes,
                          tumor_degs, smoker_degs, sex_degs):
    report_path = os.path.join(out_dir, "GSE10072_report.md")

    n_samples = pheno.shape[0]
    n_genes = expr_genes.shape[0]

    tumor_counts = pheno["tumor_status"].value_counts()
    smoker_counts = pheno["smoker_group"].value_counts()
    sex_counts = pheno["sex"].value_counts()

    n_deg_tumor = count_degs(tumor_degs, "log2FC_tumor_vs_normal")
    n_deg_smoker = count_degs(smoker_degs, "log2FC_smoker_vs_other")
    n_deg_sex = count_degs(sex_degs, "log2FC_male_vs_female")

    top_tumor = list(tumor_degs.sort_values("padj").head(5).index)
    top_smoker = list(smoker_degs.sort_values("padj").head(5).index)
    top_sex = list(sex_degs.sort_values("padj").head(5).index)

    md = []

    md.append("# GSE10072 Lung Adenocarcinoma – Gene Expression Analysis\n")
    md.append("## Dataset overview\n")
    md.append(f"- Total samples: **{n_samples}**\n")
    md.append(f"- Gene-level features (after collapsing probes): **{n_genes}**\n")
    md.append("\n### Sample breakdown\n")
    md.append(f"- Tumor status: {tumor_counts.to_dict()}\n")
    md.append(f"- Smoking group: {smoker_counts.to_dict()}\n")
    md.append(f"- Sex: {sex_counts.to_dict()}\n\n")

    md.append("## Methods summary\n")
    md.append(
        "- Probe-level expression matrix loaded from `GSE10072_series_matrix.txt`.\n"
        "- Log2 scale checked and preserved.\n"
        "- GPL96 annotation SOFT file used to map probes to gene symbols.\n"
        "- Probes mapping to the same gene symbol were averaged to obtain a single gene-level expression value.\n"
        "- Sample metadata (tumor status, smoking status, sex) fetched via GEOparse from individual GSM records.\n"
        "- Multi-factor linear model fitted per gene:\n"
        "  \n"
        "  `expression ~ tumor_bin + smoker_bin + sex_bin`\n"
        "  \n"
        "  where:\n"
        "  - `tumor_bin = 1` for tumor, `0` for normal\n"
        "  - `smoker_bin = 1` for current smoker, `0` for non-/former-smoker\n"
        "  - `sex_bin = 1` for male, `0` for female\n"
        "- Benjamini–Hochberg FDR used to correct p-values for each effect.\n\n"
    )

    md.append("## Differential expression results\n")
    md.append(f"- Tumor vs normal (adjusted for smoking and sex): **{n_deg_tumor}** genes with FDR < 0.05 and |log2FC| ≥ 1.\n")
    md.append(f"  - Example top genes: {', '.join(top_tumor)}\n")
    md.append(f"- Current smoker vs others (adjusted for tumor and sex): **{n_deg_smoker}** genes with FDR < 0.05 and |log2FC| ≥ 1.\n")
    md.append(f"  - Example top genes: {', '.join(top_smoker)}\n")
    md.append(f"- Male vs female (adjusted for tumor and smoking): **{n_deg_sex}** genes with FDR < 0.05 and |log2FC| ≥ 1.\n")
    md.append(f"  - Example top genes: {', '.join(top_sex)}\n\n")

    md.append("## Key visualizations\n")
    md.append("### Tumor vs Normal\n")
    md.append("![Tumor vs Normal Volcano](volcano_tumor_vs_normal.png)\n\n")
    md.append("![PCA Tumor vs Normal](PCA_tumor_vs_normal.png)\n\n")
    md.append("![Heatmap Tumor vs Normal](heatmap_tumor_vs_normal.png)\n\n")

    md.append("### Smoking (Current Smoker vs Others)\n")
    md.append("![Smoker vs Non-Smoker Volcano](volcano_smoker_vs_nonsmoker.png)\n\n")
    md.append("![PCA Smoker vs Non-Smoker](PCA_smoker_vs_nonsmoker.png)\n\n")
    md.append("![Heatmap Smoker vs Non-Smoker](heatmap_smoker_vs_nonsmoker.png)\n\n")

    md.append("### Sex (Male vs Female)\n")
    md.append("![Male vs Female Volcano](volcano_male_vs_female.png)\n\n")
    md.append("![PCA Male vs Female](PCA_male_vs_female.png)\n\n")
    md.append("![Heatmap Male vs Female](heatmap_male_vs_female.png)\n\n")

    md.append("## Interpretation and conclusions (draft)\n")
    md.append(
        "- Tumor status is the dominant source of transcriptional variation, with a large number of genes differentially expressed between tumor and normal lung tissue, and clear separation of samples in PCA.\n"
        "- Smoking status also influences lung gene expression, although with more modest effect sizes compared to tumor status. The DEG and PCA patterns suggest smoking contributes an additional layer of variability on top of the tumor/normal difference.\n"
        "- Sex-associated differences in lung gene expression are relatively subtle in this dataset, with only a small set of genes showing robust sex-biased expression after adjusting for tumor status and smoking.\n"
        "- The multi-factor model helps disentangle these effects, providing tumor-vs-normal log2 fold changes that are adjusted for both smoking and sex, and vice versa.\n"
        "- Shared top-gene analysis (see `shared_top_genes_summary.csv`) can be used to identify genes that are consistently affected across multiple contrasts versus those specific to tumor biology, smoking exposure, or sex.\n\n"
    )

    with open(report_path, "w", encoding="utf-8") as f:
        f.write("\n".join(md))

    print(f"\nMarkdown report written to: {report_path}")


# ========== MAIN ==========

def main():
    expr_path, data_dir, out_dir, meta_cache = get_paths()

    # 1) Load probe-level expression
    expr_probes = load_expression_matrix(expr_path)

    # 2) Fetch metadata and derive phenotype variables
    pheno = fetch_gsm_metadata(expr_probes.columns, data_dir, meta_cache)
    pheno = derive_metadata(pheno)

    # 3) Log2 check / transform
    expr_probes = maybe_log2(expr_probes)

    # 4) Load GPL96 annotation and collapse to gene level
    annot = load_gpl_annotation(data_dir, gpl_id="GPL96")
    expr_genes = collapse_probes_to_genes(expr_probes, annot)

    # Save matrices for reference
    expr_probes.to_csv(os.path.join(out_dir, "expression_raw_probes.csv"))
    expr_genes.to_csv(os.path.join(out_dir, "expression_gene_level.csv"))
    pheno.to_csv(os.path.join(out_dir, "metadata_clean.csv"))

    # 5) Multi-factor DEGs at gene level
    mf_res = deg_multifactor(expr_genes, pheno)

    # Build contrast-specific DEG tables with standard column names
    tumor_degs = mf_res[["log2FC_tumor_vs_normal", "p_tumor", "padj_tumor"]].rename(
        columns={"p_tumor": "pvalue", "padj_tumor": "padj"}
    )
    smoker_degs = mf_res[["log2FC_smoker_vs_other", "p_smoker", "padj_smoker"]].rename(
        columns={"p_smoker": "pvalue", "padj_smoker": "padj"}
    )
    sex_degs = mf_res[["log2FC_male_vs_female", "p_sex", "padj_sex"]].rename(
        columns={"p_sex": "pvalue", "padj_sex": "padj"}
    )

    tumor_degs.to_csv(os.path.join(out_dir, "DEGs_tumor_vs_normal_gene_level.csv"))
    smoker_degs.to_csv(os.path.join(out_dir, "DEGs_smoker_vs_others_gene_level.csv"))
    sex_degs.to_csv(os.path.join(out_dir, "DEGs_male_vs_female_gene_level.csv"))

    # 6) Plots: Tumor vs Normal
    plot_volcano(
        tumor_degs,
        fc_col="log2FC_tumor_vs_normal",
        out_path=os.path.join(out_dir, "volcano_tumor_vs_normal.png"),
        title="Tumor vs Normal Volcano Plot (Multi-factor)",
        top_n_labels=3,
    )
    plot_pca(
        expr_genes,
        pheno,
        group_col="tumor_status",
        out_path=os.path.join(out_dir, "PCA_tumor_vs_normal.png"),
        title="PCA: Tumor vs Normal"
    )
    plot_umap(
        expr_genes,
        pheno,
        group_col="tumor_status",
        out_path=os.path.join(out_dir, "UMAP_tumor_vs_normal.png"),
        title="UMAP: Tumor vs Normal"
    )
    plot_heatmap(
        expr_genes,
        tumor_degs,
        top_n=50,
        out_path=os.path.join(out_dir, "heatmap_tumor_vs_normal.png"),
        title="Top 50 DEGs: Tumor vs Normal"
    )

    print("\nTop 10 DEGs (Tumor vs Normal):")
    print(tumor_degs.head(10))

    # 7) Plots: Current Smoker vs Others
    plot_volcano(
        smoker_degs,
        fc_col="log2FC_smoker_vs_other",
        out_path=os.path.join(out_dir, "volcano_smoker_vs_nonsmoker.png"),
        title="Current Smoker vs Others Volcano Plot (Multi-factor)",
        top_n_labels=3,
    )
    plot_pca(
        expr_genes,
        pheno,
        group_col="smoker_group",
        out_path=os.path.join(out_dir, "PCA_smoker_vs_nonsmoker.png"),
        title="PCA: Smoking Groups"
    )
    plot_umap(
        expr_genes,
        pheno,
        group_col="smoker_group",
        out_path=os.path.join(out_dir, "UMAP_smoker_vs_nonsmoker.png"),
        title="UMAP: Smoking Groups"
    )
    plot_heatmap(
        expr_genes,
        smoker_degs,
        top_n=50,
        out_path=os.path.join(out_dir, "heatmap_smoker_vs_nonsmoker.png"),
        title="Top 50 DEGs: Current Smoker vs Others"
    )

    print("\nTop 10 DEGs (Smoker vs Others):")
    print(smoker_degs.head(10))

    # 8) Plots: Male vs Female
    plot_volcano(
        sex_degs,
        fc_col="log2FC_male_vs_female",
        out_path=os.path.join(out_dir, "volcano_male_vs_female.png"),
        title="Male vs Female Volcano Plot (Multi-factor)",
        top_n_labels=3,
    )
    plot_pca(
        expr_genes,
        pheno,
        group_col="sex",
        out_path=os.path.join(out_dir, "PCA_male_vs_female.png"),
        title="PCA: Male vs Female"
    )
    plot_umap(
        expr_genes,
        pheno,
        group_col="sex",
        out_path=os.path.join(out_dir, "UMAP_male_vs_female.png"),
        title="UMAP: Male vs Female"
    )
    plot_heatmap(
        expr_genes,
        sex_degs,
        top_n=50,
        out_path=os.path.join(out_dir, "heatmap_male_vs_female.png"),
        title="Top 50 DEGs: Male vs Female"
    )

    print("\nTop 10 DEGs (Male vs Female):")
    print(sex_degs.head(10))

    # 9) Shared top-gene summary
    summarize_shared_top_genes(
        tumor_degs,
        smoker_degs,
        sex_degs,
        out_path=os.path.join(out_dir, "shared_top_genes_summary.csv"),
        top_n=100,
    )

    # 10) Markdown report
    write_markdown_report(
        out_dir,
        pheno,
        expr_genes,
        tumor_degs,
        smoker_degs,
        sex_degs
    )


if __name__ == "__main__":
    main()
