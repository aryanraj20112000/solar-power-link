"""
solar_analysis.py  --  Complete analysis pipeline for the M.Sc. project

    Residential vs non-residential distributed solar (DPV) and utility-scale
    solar (UPV): statistical and machine-learning analysis of solar value, 2012-2020

HOW TO RUN (Windows, terminal, virtual environment active):
    1. Put this file and Annual_Solar_Value.xlsx in the SAME folder.
    2. python solar_analysis.py            -> runs every phase (1 to 7)
       python solar_analysis.py 2 3        -> runs only phases 2 and 3
       python solar_analysis.py 6:Ridge    -> runs one ML model (phase 6 only)
    Phases: 1 inspect | 2 clean | 3 EDA | 4 hypothesis tests |
            5 panel regression | 6 machine learning | 7 output index
    Libraries: pandas numpy matplotlib seaborn scipy scikit-learn openpyxl
    All outputs go to ./results/ (created automatically).
"""
import sys
import json
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")                       # draw to files, no pop-up windows
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats

import joblib
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import (GradientBoostingRegressor, HistGradientBoostingRegressor,
                              RandomForestRegressor)
from sklearn.inspection import permutation_importance
from sklearn.linear_model import ElasticNet, Lasso, LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import (GroupKFold, GroupShuffleSplit, ParameterGrid,
                                     RandomizedSearchCV, cross_val_score)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVR
from sklearn.tree import DecisionTreeRegressor

warnings.filterwarnings("ignore")

# ----------------------------------------------------------------------------
# Paths (relative to this script's own folder) and global settings
# ----------------------------------------------------------------------------
BASE_DIR = Path("D:/mini project of aryan/Annual_Solar_Value_by_plant_and_county (2).xlsx").resolve().parent
DATA_FILE = BASE_DIR / "Annual_Solar_Value_by_plant_and_county (2).xlsx"
RES = BASE_DIR / "results"
CLEAN = RES / "cleaned_data"
DESC = RES / "descriptive_statistics"
TESTS = RES / "hypothesis_tests"
FIGS = RES / "visualizations"
MODELS = RES / "model_results"
REP = RES / "reports"
CACHE = MODELS / "cache"
for _d in (CLEAN, DESC, TESTS, FIGS, MODELS, REP, CACHE):
    _d.mkdir(parents=True, exist_ok=True)

SEED = 42
ALPHA = 0.05
KEY_FILE = REP / "key_results.json"

sns.set_theme(style="whitegrid", context="paper", font_scale=1.15)
plt.rcParams.update({"figure.dpi": 100, "savefig.dpi": 300, "axes.titleweight": "bold"})
COL = {"UPV": "#1f77b4", "DPV_res": "#ff7f0e", "DPV_non_res": "#2ca02c"}


# ----------------------------------------------------------------------------
# Small helpers
# ----------------------------------------------------------------------------

def save_table(df, path, index=False):
    """Save CSV with automatic fallback if the file is locked."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    try:
        df.to_csv(path, index=index, encoding="utf-8-sig")
        print("  saved table:", path.name)

    except PermissionError:
        print(f"  WARNING: {path.name} is locked or inaccessible.")

        fallback = path.with_name(
            path.stem + "_new" + path.suffix
        )

        df.to_csv(fallback, index=index, encoding="utf-8-sig")
        print("  saved alternative:", fallback.name)


def save_fig(fig, name):
    """Save a figure at 300 DPI into results/visualizations."""
    fig.tight_layout()
    fig.savefig(FIGS / f"{name}.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("  saved figure:", f"results/visualizations/{name}.png")


def kr_update(section, data):
    """Store key numbers (used later in the paper) in one JSON file."""
    cur = json.loads(KEY_FILE.read_text()) if KEY_FILE.exists() else {}
    cur[section] = data
    KEY_FILE.write_text(json.dumps(
        cur, indent=2, default=lambda o: o.item() if hasattr(o, "item") else str(o)))


def load_raw():
    return pd.read_excel(DATA_FILE, sheet_name=None)      # {"UPV": df, "DPV": df}


def load_clean():
    upv = pd.read_csv(CLEAN / "UPV_cleaned.csv", dtype={"EIA_Plant_ID": str})
    dpv = pd.read_csv(CLEAN / "DPV_cleaned.csv", dtype={"County_FIPS": str})
    return upv, dpv


def holm(pvals):
    """Holm-Bonferroni adjusted p-values (controls family-wise error)."""
    p = np.asarray(pvals, float)
    order = np.argsort(p)
    adj = np.empty_like(p)
    running = 0.0
    for rank, idx in enumerate(order):
        running = max(running, (len(p) - rank) * p[idx])
        adj[idx] = min(1.0, running)
    return adj


# ============================================================================
# PHASE 1 -- DATA UNDERSTANDING
# ============================================================================
def phase1():
    print("\n=== PHASE 1: data understanding ===")
    sheets = load_raw()
    keys = {"UPV": ["EIA_Plant_ID", "Year"], "DPV": ["County_FIPS", "Year", "Sector"]}
    ov_all = {}
    for name, df in sheets.items():
        cols = pd.DataFrame({
            "dtype": df.dtypes.astype(str), "non_null": df.notna().sum(),
            "missing": df.isna().sum(), "missing_pct": (df.isna().mean() * 100).round(3),
            "unique_values": df.nunique()})
        save_table(cols, DESC / f"{name}_1_columns_types_missing_unique.csv", index=True)
        save_table(df.describe().T, DESC / f"{name}_2_summary_statistics.csv", index=True)
        save_table(pd.concat([df.head(5), df.tail(5)]), DESC / f"{name}_3_head_tail.csv")
        cats = []
        for c in df.select_dtypes(exclude="number").columns:
            vc = df[c].value_counts().reset_index()
            vc.columns = ["value", "count"]
            vc.insert(0, "column", c)
            cats.append(vc)
        save_table(pd.concat(cats), DESC / f"{name}_4_categorical_counts.csv")
        ry = df["Year"].value_counts().sort_index().reset_index()
        ry.columns = ["Year", "rows"]
        save_table(ry, DESC / f"{name}_5_rows_per_year.csv")
        cm = df[df["Cap_Value_MWh"].isna()]["BA"].value_counts().reset_index()
        cm.columns = ["BA", "rows_missing_Cap_Value"]
        save_table(cm, DESC / f"{name}_6_cap_missing_by_BA.csv")
        gap = (df["Total_Value_MWh"] - df["Energy_Value_MWh"] - df["Cap_Value_MWh"]).abs().max()
        ent = keys[name][0]
        ov = {"rows": len(df), "columns": df.shape[1], "full_row_duplicates": int(df.duplicated().sum()),
              "duplicate_key_rows": int(df.duplicated(keys[name]).sum()),
              "unique_entities": int(df[ent].nunique()), "unique_BA": int(df["BA"].nunique()),
              "years": f"{df['Year'].min()}-{df['Year'].max()}",
              "max_abs_Total_minus_Energy_minus_Cap": float(gap)}
        ov_all[name] = ov
        save_table(pd.DataFrame({"item": list(ov), "value": list(ov.values())}),
                   DESC / f"{name}_7_overview.csv")
        print(f"  {name}: {df.shape}, duplicates={ov['full_row_duplicates']}, identity gap={gap:.2e}")
    kr_update("phase1_overview", ov_all)


# ============================================================================
# PHASE 2 -- CLEANING AND PREPROCESSING
# ============================================================================
def iqr_flag(s):
    """True for values outside Q1 - 1.5*IQR and Q3 + 1.5*IQR."""
    q1, q3 = s.quantile([0.25, 0.75])
    iqr = q3 - q1
    return (s < q1 - 1.5 * iqr) | (s > q3 + 1.5 * iqr)


def clean_sheet(df, name):
    df = df.copy()                                       # original is never modified
    df["BA"] = df["BA"].astype(str).str.strip().str.upper()
    df["Year"] = df["Year"].astype(int)
    if name == "DPV":
        df["County_FIPS"] = df["County_FIPS"].astype(int).astype(str).str.zfill(5)  # identifier, 5 digits
        df["Sector"] = df["Sector"].astype(str).str.strip()
        gen, cap = "Generation_MWh", "DPV_sectoral_Capacity_MW"
        df["log_capacity"] = np.log(df[cap].where(df[cap] > 0))
    else:
        df["EIA_Plant_ID"] = df["EIA_Plant_ID"].astype(str)
        gen = "Generation_(post-curtailment)"
        df["curtailed"] = (df["Curtailment"] > 0).astype(int)
        df["curtail_to_gen_ratio"] = df["Curtailment"] / df[gen]
    df["log_generation"] = np.log(df[gen].where(df[gen] > 0))
    # --- flags (information is kept; nothing is deleted) ---
    df["is_ERCO"] = (df["BA"] == "ERCO").astype(int)
    df["cap_value_missing"] = df["Cap_Value_MWh"].isna().astype(int)
    df["negative_energy_value"] = (df["Energy_Value_MWh"] < 0).astype(int)
    df["cap_share_of_total"] = df["Cap_Value_MWh"] / df["Total_Value_MWh"].where(df["Total_Value_MWh"] > 0)
    for c in ["Energy_Value_MWh", "Value_Factor", gen]:
        df[f"iqr_outlier_{c.split('(')[0].strip('_')}"] = iqr_flag(df[c]).astype(int)
    z = (df["Value_Factor"] - df["Value_Factor"].mean()) / df["Value_Factor"].std()
    df["z_outlier_Value_Factor"] = (z.abs() > 3).astype(int)
    return df


def phase2():
    print("\n=== PHASE 2: cleaning and preprocessing ===")
    sheets = load_raw()
    checks, outl, impute = [], [], []
    for name in ["UPV", "DPV"]:
        raw = sheets[name]
        cl = clean_sheet(raw, name)
        gen = "Generation_MWh" if name == "DPV" else "Generation_(post-curtailment)"
        c = {"sheet": name,
             "duplicate_rows": int(raw.duplicated().sum()),
             "years_outside_2012_2020": int((~raw["Year"].between(2012, 2020)).sum()),
             "nonpositive_generation": int((raw[gen] <= 0).sum()),
             "nonpositive_capacity_MW": int((raw["DPV_sectoral_Capacity_MW"] <= 0).sum()) if name == "DPV" else "n/a",
             "negative_curtailment": int((raw["Curtailment"] < 0).sum()) if name == "UPV" else "n/a",
             "negative_Energy_Value": int((raw["Energy_Value_MWh"] < 0).sum()),
             "negative_Total_Value": int((raw["Total_Value_MWh"] < 0).sum()),
             "nonpositive_Value_Factor": int((raw["Value_Factor"] <= 0).sum()),
             "zero_Cap_Value": int((raw["Cap_Value_MWh"] == 0).sum()),
             "BA_labels_with_whitespace_or_case_issues": int((raw["BA"] != raw["BA"].astype(str).str.strip().str.upper()).sum()),
             "max_abs_Total_minus_Energy_minus_Cap": float((raw["Total_Value_MWh"] - raw["Energy_Value_MWh"] - raw["Cap_Value_MWh"]).abs().max())}
        checks.append(c)
        # ---- outlier summary (flagged, not removed) ----
        for col in cl.columns:
            if col.startswith("iqr_outlier") or col.startswith("z_outlier"):
                outl.append({"sheet": name, "flag": col, "n_flagged": int(cl[col].sum()),
                             "pct": round(100 * cl[col].mean(), 2)})
        # ---- missing-value decisions ----
        for col in raw.columns[raw.isna().any()]:
            miss = raw[col].isna()
            share_erco = float((raw.loc[miss, "BA"] == "ERCO").mean() * 100)
            if col.startswith("Cap_Value"):
                mech = "Structural / MNAR-like: missing mainly where BA = ERCO"
                method = "Not imputed (left as NaN). Imputation would invent capacity value; analyses use available cases or analyse Energy_Value separately."
            else:
                mech = "Cause unknown; very small share of rows (0.04%); MCAR cannot be verified without documentation"
                method = "Not imputed; the 15 rows are excluded only from models that need the variable."
            impute.append({"sheet": name, "column": col, "missing": int(miss.sum()),
                           "missing_pct": round(100 * miss.mean(), 3),
                           "pct_of_missing_in_ERCO": round(share_erco, 1),
                           "assessment": mech, "decision": method})
        out = CLEAN / f"{name}_cleaned.csv"
        cl.to_csv(out, index=False, encoding="utf-8-sig")
        print(f"  saved {out.relative_to(BASE_DIR)}  {cl.shape}")
        # missing-value pattern figure (rows sorted by BA, 3000-row sample)
        samp = raw.sample(min(3000, len(raw)), random_state=SEED).sort_values("BA")
        fig, ax = plt.subplots(figsize=(8, 4.5))
        sns.heatmap(samp.isna().to_numpy(), cbar=False, cmap=["#e8eef7", "#c0392b"], ax=ax,
                    xticklabels=list(samp.columns), yticklabels=False)
        ax.set_title(f"{name}: missing-value pattern (red = missing; random 3,000 rows sorted by BA)")
        ax.set_xlabel("Variable")
        ax.set_ylabel("Observations (sorted by balancing authority)")
        plt.setp(ax.get_xticklabels(), rotation=60, ha="right")
        save_fig(fig, f"{name}_missing_value_pattern")
    save_table(pd.DataFrame(checks), DESC / "validity_checks.csv")
    save_table(pd.DataFrame(outl), DESC / "outlier_flag_summary.csv")
    save_table(pd.DataFrame(impute), DESC / "missing_value_decisions.csv")
    kr_update("phase2_checks", checks)
    kr_update("phase2_missing", impute)
    # boxplots to inspect extremes (Energy value and Value_Factor)
    upv, dpv = load_clean()
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.5))
    for ax, (df, nm) in zip(axes, [(upv, "UPV"), (dpv, "DPV")]):
        sns.boxplot(data=df, x="Year", y="Value_Factor", color="#9ecae1", fliersize=1.5, ax=ax)
        ax.set_title(f"{nm}: Value_Factor by year (IQR whiskers)")
        ax.set_xlabel("Year")
        ax.set_ylabel("Value factor (ratio)")
    save_fig(fig, "boxplots_value_factor_by_year")
    print("  Scaling/encoding: done inside the ML pipelines (Phase 6) so that test data never leaks into training.")


# ============================================================================
# PHASE 3 -- EXPLORATORY DATA ANALYSIS
# ============================================================================
def univariate(df, cols):
    rows = []
    for c in cols:
        s = df[c].dropna()
        rows.append({"variable": c, "n": len(s), "mean": s.mean(), "median": s.median(),
                     "mode": s.mode().iloc[0], "std": s.std(), "variance": s.var(),
                     "min": s.min(), "Q1": s.quantile(.25), "Q3": s.quantile(.75), "max": s.max(),
                     "skewness": stats.skew(s), "excess_kurtosis": stats.kurtosis(s)})
    return pd.DataFrame(rows)


def corr_table(df, cols):
    rows = []
    for i, a in enumerate(cols):
        for b in cols[i + 1:]:
            d = df[[a, b]].dropna()
            pr, pp = stats.pearsonr(d[a], d[b])
            sr, sp = stats.spearmanr(d[a], d[b])
            rows.append({"var1": a, "var2": b, "n": len(d), "pearson_r": pr, "pearson_p": pp,
                         "spearman_rho": sr, "spearman_p": sp})
    return pd.DataFrame(rows)


def phase3():
    print("\n=== PHASE 3: exploratory data analysis ===")
    upv, dpv = load_clean()
    ucols = ["Generation_(post-curtailment)", "Curtailment", "Energy_Value_MWh", "Cap_Value_MWh",
             "Cap_Value_kW_yr", "Total_Value_MWh", "Value_Factor"]
    dcols = ["DPV_sectoral_Capacity_MW", "Generation_MWh", "Energy_Value_MWh", "Cap_Value_MWh",
             "Cap_Value_kW_yr", "Total_Value_MWh", "Value_Factor"]
    save_table(univariate(upv, ucols), DESC / "UPV_univariate_statistics.csv")
    save_table(univariate(dpv, dcols), DESC / "DPV_univariate_statistics.csv")

    # ---- correlations (Pearson with log-transformed size variables, and Spearman) ----
    uk = ["log_generation", "Energy_Value_MWh", "Cap_Value_MWh", "Total_Value_MWh", "Value_Factor"]
    dk = ["log_capacity", "log_generation", "Energy_Value_MWh", "Cap_Value_MWh", "Total_Value_MWh", "Value_Factor"]
    ct_u, ct_d = corr_table(upv, uk), corr_table(dpv, dk)
    save_table(ct_u, DESC / "UPV_correlations_pearson_spearman.csv")
    save_table(ct_d, DESC / "DPV_correlations_pearson_spearman.csv")
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    for ax, (df, ks, nm) in zip(axes, [(upv, uk, "UPV"), (dpv, dk, "DPV")]):
        m = df[ks].corr(method="spearman")
        sns.heatmap(m, annot=True, fmt=".2f", cmap="RdBu_r", vmin=-1, vmax=1, ax=ax,
                    cbar_kws={"label": "Spearman rho"})
        ax.set_title(f"{nm}: Spearman correlation matrix")
        plt.setp(ax.get_xticklabels(), rotation=40, ha="right")
    save_fig(fig, "correlation_heatmaps_spearman")

    # ---- histograms + density ----
    for df, nm, vars_ in [(upv, "UPV", ["Energy_Value_MWh", "Total_Value_MWh", "Value_Factor", "log_generation"]),
                          (dpv, "DPV", ["Energy_Value_MWh", "Total_Value_MWh", "Value_Factor", "log_generation"])]:
        fig, axes = plt.subplots(2, 2, figsize=(10, 7))
        for ax, v in zip(axes.ravel(), vars_):
            sns.histplot(df[v].dropna(), kde=True, bins=60, color=COL["UPV"] if nm == "UPV" else COL["DPV_res"], ax=ax)
            ax.set_title(f"{nm}: distribution of {v}")
            ax.set_xlabel(v)
            ax.set_ylabel("Frequency")
        save_fig(fig, f"{nm}_histograms_density")

    # ---- temporal analysis ----
    def yearly(df, label):
        g = df.groupby("Year").agg(rows=("Year", "size"), mean_energy_value=("Energy_Value_MWh", "mean"),
                                   mean_cap_value=("Cap_Value_MWh", "mean"),
                                   mean_total_value=("Total_Value_MWh", "mean"),
                                   mean_value_factor=("Value_Factor", "mean"),
                                   median_value_factor=("Value_Factor", "median")).reset_index()
        g.insert(0, "group", label)
        for c in ["mean_energy_value", "mean_cap_value", "mean_total_value", "mean_value_factor"]:
            g[c.replace("mean_", "pct_change_")] = g[c].pct_change() * 100
        return g
    ytab = pd.concat([yearly(upv, "UPV"), yearly(dpv[dpv.Sector == "DPV_res"], "DPV_res"),
                      yearly(dpv[dpv.Sector == "DPV_non_res"], "DPV_non_res")])
    save_table(ytab, DESC / "yearly_trends_by_group.csv")
    full_plants = upv.groupby("EIA_Plant_ID")["Year"].nunique()
    full_plants = full_plants[full_plants == 9].index
    ubal = upv[upv.EIA_Plant_ID.isin(full_plants)]
    save_table(yearly(ubal, "UPV_balanced_plants_only"), DESC / "UPV_balanced_plants_yearly_trends.csv")
    # capacity / generation growth
    gr = dpv.groupby(["Year", "Sector"]).agg(total_capacity_MW=("DPV_sectoral_Capacity_MW", "sum"),
                                              total_generation_MWh=("Generation_MWh", "sum")).reset_index()
    gr["capacity_growth_pct"] = gr.groupby("Sector")["total_capacity_MW"].pct_change() * 100
    save_table(gr, DESC / "DPV_capacity_generation_growth_by_sector.csv")
    ug = upv.groupby("Year").agg(plants=("Year", "size"), total_generation=("Generation_(post-curtailment)", "sum")).reset_index()
    save_table(ug, DESC / "UPV_plants_and_generation_by_year.csv")

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    dpv_ne = dpv[dpv.is_ERCO == 0]
    for ax, (col, ttl, use_ne) in zip(axes, [("Energy_Value_MWh", "Mean energy value", False),
                                              ("Cap_Value_MWh", "Mean capacity value (ERCO excluded)", True),
                                              ("Value_Factor", "Mean value factor", False)]):
        up_ = upv[upv.is_ERCO == 0] if use_ne else upv
        dp_ = dpv_ne if use_ne else dpv
        for lab, d in [("UPV", up_), ("DPV_res", dp_[dp_.Sector == "DPV_res"]),
                       ("DPV_non_res", dp_[dp_.Sector == "DPV_non_res"])]:
            m = d.groupby("Year")[col].mean()
            ax.plot(m.index, m.values, marker="o", label=lab, color=COL[lab])
        ax.set_title(ttl)
        ax.set_xlabel("Year")
        ax.set_ylabel(col)
        ax.legend()
    save_fig(fig, "temporal_trends_mean_value_measures")

    # ---- geography: balancing authorities ----
    def ba_tab(df, label):
        g = df.groupby("BA").agg(rows=("BA", "size"), mean_energy=("Energy_Value_MWh", "mean"),
                                  mean_cap=("Cap_Value_MWh", "mean"), mean_total=("Total_Value_MWh", "mean"),
                                  mean_vf=("Value_Factor", "mean"), median_vf=("Value_Factor", "median"),
                                  mean_cap_share=("cap_share_of_total", "mean")).reset_index()
        g.insert(0, "dataset", label)
        return g.sort_values("mean_vf", ascending=False)
    bt = pd.concat([ba_tab(upv, "UPV"), ba_tab(dpv, "DPV")])
    save_table(bt, DESC / "balancing_authority_summary.csv")
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))
    for ax, (df, nm) in zip(axes, [(upv, "UPV"), (dpv, "DPV")]):
        order = df.groupby("BA")["Value_Factor"].mean().sort_values().index
        sns.barplot(data=df, y="BA", x="Value_Factor", order=order, errorbar=("ci", 95),
                    color="#6baed6", ax=ax)
        ax.set_title(f"{nm}: mean value factor by balancing authority (95% CI)")
        ax.set_xlabel("Mean value factor")
        ax.set_ylabel("Balancing authority")
    save_fig(fig, "balancing_authority_value_factor")

    share = dpv_ne.groupby("BA")["cap_share_of_total"].mean().sort_values()
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.barh(share.index, share.values * 100, color="#74c476")
    ax.set_title("DPV: capacity value as % of total value, by BA (ERCO has no capacity value)")
    ax.set_xlabel("Mean capacity share of total value (%)")
    ax.set_ylabel("Balancing authority")
    save_fig(fig, "DPV_capacity_share_by_BA")

    # ---- high / low performing counties and plants ----
    cm = dpv.groupby(["County_FIPS", "BA"]).agg(obs=("Year", "size"), mean_vf=("Value_Factor", "mean"),
                                                mean_total=("Total_Value_MWh", "mean")).reset_index()
    cm = cm[cm.obs >= 18]
    save_table(pd.concat([cm.nlargest(10, "mean_vf").assign(rank="highest 10"),
                          cm.nsmallest(10, "mean_vf").assign(rank="lowest 10")]),
               DESC / "DPV_top_bottom_counties_value_factor.csv")
    pm = upv.groupby(["EIA_Plant_ID", "BA"]).agg(years=("Year", "size"), mean_vf=("Value_Factor", "mean"),
                                                  mean_total=("Total_Value_MWh", "mean")).reset_index()
    pm = pm[pm.years >= 5]
    save_table(pd.concat([pm.nlargest(10, "mean_vf").assign(rank="highest 10"),
                          pm.nsmallest(10, "mean_vf").assign(rank="lowest 10")]),
               DESC / "UPV_top_bottom_plants_value_factor.csv")

    # ---- sector analysis ----
    sec = dpv.groupby("Sector").agg(rows=("Year", "size"), mean_capacity_MW=("DPV_sectoral_Capacity_MW", "mean"),
                                    median_capacity_MW=("DPV_sectoral_Capacity_MW", "median"),
                                    mean_generation_MWh=("Generation_MWh", "mean"),
                                    mean_energy_value=("Energy_Value_MWh", "mean"),
                                    mean_cap_value=("Cap_Value_MWh", "mean"),
                                    mean_total_value=("Total_Value_MWh", "mean"),
                                    mean_value_factor=("Value_Factor", "mean"),
                                    median_value_factor=("Value_Factor", "median")).reset_index()
    save_table(sec, DESC / "DPV_sector_summary.csv")
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.5))
    for ax, col in zip(axes, ["Value_Factor", "Energy_Value_MWh", "log_generation"]):
        sns.boxplot(data=dpv, x="Sector", y=col, palette=[COL["DPV_res"], COL["DPV_non_res"]],
                    order=["DPV_res", "DPV_non_res"], fliersize=1.5, ax=ax)
        ax.set_title(f"DPV sectors: {col}")
        ax.set_xlabel("Sector")
        ax.set_ylabel(col)
    save_fig(fig, "DPV_sector_boxplots")

    # ---- scatter plots ----
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.8))
    s = dpv.dropna(subset=["log_capacity"]).sample(8000, random_state=SEED)
    sns.scatterplot(data=s, x="log_capacity", y="log_generation", hue="Sector", s=7, alpha=.5, ax=axes[0])
    axes[0].set_title("DPV: log generation vs log capacity")
    axes[0].set_xlabel("log(DPV sectoral capacity, MW)")
    axes[0].set_ylabel("log(generation, MWh)")
    s2 = dpv.sample(8000, random_state=SEED)
    sns.scatterplot(data=s2, x="Energy_Value_MWh", y="Value_Factor", s=6, alpha=.4, color=COL["DPV_res"], ax=axes[1])
    axes[1].set_title("DPV: value factor vs energy value")
    axes[1].set_xlabel("Energy value (MWh basis)")
    axes[1].set_ylabel("Value factor")
    s3 = upv.sample(8000, random_state=SEED)
    sns.scatterplot(data=s3, x="Energy_Value_MWh", y="Value_Factor", s=6, alpha=.4, color=COL["UPV"], ax=axes[2])
    axes[2].set_title("UPV: value factor vs energy value")
    axes[2].set_xlabel("Energy value (MWh basis)")
    axes[2].set_ylabel("Value factor")
    save_fig(fig, "scatter_plots_key_relationships")

    kr_update("phase3", {
        "upv_rows_2012": int((upv.Year == 2012).sum()), "upv_rows_2020": int((upv.Year == 2020).sum()),
        "upv_plants_all_9_years": int(len(full_plants)),
        "dpv_vf_mean": float(dpv.Value_Factor.mean()), "upv_vf_mean": float(upv.Value_Factor.mean()),
        "corr_dpv_total_energy_spearman": float(dpv[["Total_Value_MWh", "Energy_Value_MWh"]].corr(method="spearman").iloc[0, 1]),
        "corr_upv_total_energy_spearman": float(upv[["Total_Value_MWh", "Energy_Value_MWh"]].corr(method="spearman").iloc[0, 1])})


# ============================================================================
# PHASE 4 -- HYPOTHESIS TESTS
# ============================================================================
def paired_summary(d):
    """t-test, Wilcoxon, Cohen's dz, rank-biserial r, 95% CI for paired differences."""
    d = np.asarray(d, float)
    d = d[~np.isnan(d)]
    n = len(d)
    mean, sd = d.mean(), d.std(ddof=1)
    se = sd / np.sqrt(n)
    tcrit = stats.t.ppf(0.975, n - 1)
    t, pt = stats.ttest_1samp(d, 0.0)
    nz = d[d != 0]
    if len(nz) > 0:
        w = stats.wilcoxon(nz)
        ranks = stats.rankdata(np.abs(nz))
        rbc = (ranks[nz > 0].sum() - ranks[nz < 0].sum()) / ranks.sum()
        wstat, pw = float(w.statistic), float(w.pvalue)
    else:
        wstat, pw, rbc = np.nan, np.nan, np.nan
    rng = np.random.default_rng(SEED)
    samp = rng.choice(d, 5000, replace=False) if n > 5000 else d
    sh = stats.shapiro(samp)
    return {"n_pairs": n, "mean_diff": mean, "sd_diff": sd, "ci95_low": mean - tcrit * se,
            "ci95_high": mean + tcrit * se, "t_stat": t, "t_p": pt, "cohens_dz": mean / sd if sd > 0 else np.nan,
            "wilcoxon_stat": wstat, "wilcoxon_p": pw, "rank_biserial_r": rbc,
            "share_zero_diff": float((d == 0).mean()), "skew_diff": stats.skew(d),
            "excess_kurt_diff": stats.kurtosis(d), "shapiro_W_5000sample": sh.statistic, "shapiro_p": sh.pvalue}


def phase4():
    print("\n=== PHASE 4: hypothesis tests ===")
    upv, dpv = load_clean()
    T = []                                               # master table of tests

    def add(tid, question, h0, h1, test, stat, p, effect_name, effect, n, note=""):
        T.append({"id": tid, "research_question": question, "H0": h0, "H1": h1, "test": test,
                  "statistic": stat, "p_value": p, "effect_size_measure": effect_name,
                  "effect_size": effect, "n": n, "note": note})

    # ---- paired design: residential vs non-residential in the same county-year ----
    piv = dpv.pivot_table(index=["BA", "County_FIPS", "Year"], columns="Sector",
                          values=["Value_Factor", "Energy_Value_MWh", "Cap_Value_MWh", "Total_Value_MWh"])
    pair_rows = []
    for var in ["Value_Factor", "Energy_Value_MWh", "Total_Value_MWh", "Cap_Value_MWh"]:
        both = piv[var][["DPV_res", "DPV_non_res"]].dropna()
        d = both["DPV_non_res"] - both["DPV_res"]
        r = paired_summary(d)
        r.update({"variable": var, "mean_res": both["DPV_res"].mean(), "mean_non_res": both["DPV_non_res"].mean(),
                  "max_abs_diff": float(d.abs().max())})
        pair_rows.append(r)
    pt = pd.DataFrame(pair_rows).set_index("variable")
    save_table(pt, TESTS / "paired_residential_vs_nonresidential.csv", index=True)
    for i, var in enumerate(["Value_Factor", "Energy_Value_MWh", "Total_Value_MWh"], start=1):
        r = pt.loc[var]
        add(f"H{i}a", f"Does {var} differ between non-residential and residential DPV in the same county-year?",
            "Mean paired difference = 0", "Mean paired difference != 0", "Paired t-test",
            r.t_stat, r.t_p, "Cohen's dz", r.cohens_dz, int(r.n_pairs),
            f"mean diff (non-res minus res) = {r.mean_diff:.4f}, 95% CI [{r.ci95_low:.4f}, {r.ci95_high:.4f}]")
        add(f"H{i}b", f"Same question, rank-based check for {var}", "Median paired difference = 0",
            "Median paired difference != 0", "Wilcoxon signed-rank", r.wilcoxon_stat, r.wilcoxon_p,
            "Rank-biserial r", r.rank_biserial_r, int(r.n_pairs), f"share of zero differences = {r.share_zero_diff:.3f}")
    rc = pt.loc["Cap_Value_MWh"]
    kr_update("phase4_cap_identity", {"n_pairs": int(rc.n_pairs), "max_abs_diff": float(rc.max_abs_diff),
                                     "share_zero_diff": float(rc.share_zero_diff)})

    # ---- bootstrap CIs of sector means (Value_Factor) ----
    rng = np.random.default_rng(SEED)
    boots = []
    for sec in ["DPV_res", "DPV_non_res"]:
        x = dpv.loc[dpv.Sector == sec, "Value_Factor"].to_numpy()
        bm = [rng.choice(x, len(x)).mean() for _ in range(1000)]
        boots.append({"sector": sec, "mean": x.mean(), "boot_ci95_low": np.percentile(bm, 2.5),
                      "boot_ci95_high": np.percentile(bm, 97.5)})
    save_table(pd.DataFrame(boots), TESTS / "bootstrap_ci_sector_mean_value_factor.csv")

    # ---- UPV vs DPV ----
    u, d_ = upv["Value_Factor"], dpv["Value_Factor"]
    wt = stats.ttest_ind(u, d_, equal_var=False)
    sp = np.sqrt(((len(u) - 1) * u.var() + (len(d_) - 1) * d_.var()) / (len(u) + len(d_) - 2))
    add("H4a", "Does mean Value_Factor differ between UPV plants and DPV county-sector records (row level)?",
        "Equal means", "Unequal means", "Welch t-test", wt.statistic, wt.pvalue, "Cohen's d",
        (u.mean() - d_.mean()) / sp, len(u) + len(d_),
        f"mean UPV {u.mean():.3f} vs DPV {d_.mean():.3f}; confounded by BA mix")
    mw = stats.mannwhitneyu(u, d_, alternative="two-sided")
    add("H4b", "Same question, rank-based", "Same distribution", "Different distributions", "Mann-Whitney U",
        mw.statistic, mw.pvalue, "Rank-biserial r", 2 * mw.statistic / (len(u) * len(d_)) - 1, len(u) + len(d_))
    bu = upv.groupby(["BA", "Year"])["Value_Factor"].mean().rename("upv")
    bd = dpv.groupby(["BA", "Year"])["Value_Factor"].mean().rename("dpv")
    bm_ = pd.concat([bu, bd], axis=1, join="inner").dropna()
    r = paired_summary(bm_["upv"] - bm_["dpv"])
    add("H4c", "Controlling for BA and year: does mean Value_Factor differ between UPV and DPV (BA-year means)?",
        "Mean difference = 0", "Mean difference != 0", "Paired t-test on BA-year means", r["t_stat"], r["t_p"],
        "Cohen's dz", r["cohens_dz"], r["n_pairs"],
        f"mean diff (UPV minus DPV) = {r['mean_diff']:.4f}, 95% CI [{r['ci95_low']:.4f}, {r['ci95_high']:.4f}]")
    add("H4d", "Same BA-year comparison, rank-based", "Median difference = 0", "Median difference != 0",
        "Wilcoxon signed-rank", r["wilcoxon_stat"], r["wilcoxon_p"], "Rank-biserial r", r["rank_biserial_r"], r["n_pairs"])
    save_table(bm_.reset_index(), TESTS / "UPV_vs_DPV_BA_year_means.csv")

    # ---- Kruskal-Wallis: capacity share across BAs; Value_Factor across years ----
    def kw(groups, labels):
        H, p = stats.kruskal(*groups)
        n = sum(len(g) for g in groups)
        return H, p, H * (n + 1) / (n ** 2 - 1), n
    ne = dpv[(dpv.is_ERCO == 0) & dpv.cap_share_of_total.notna()]
    grp = [g["cap_share_of_total"].to_numpy() for _, g in ne.groupby("BA") if len(g) >= 30]
    H, p, e2, n = kw(grp, None)
    add("H5a", "Does the capacity share of total value differ across balancing authorities (DPV, ERCO excluded)?",
        "All BA distributions are equal", "At least one BA differs", "Kruskal-Wallis", H, p, "epsilon-squared", e2, n)
    ug = upv[(upv.is_ERCO == 0) & upv.cap_share_of_total.notna()]
    grp = [g["cap_share_of_total"].to_numpy() for _, g in ug.groupby("BA") if len(g) >= 30]
    H, p, e2, n = kw(grp, None)
    add("H5b", "Does the capacity share of total value differ across balancing authorities (UPV, ERCO excluded)?",
        "All BA distributions are equal", "At least one BA differs", "Kruskal-Wallis", H, p, "epsilon-squared", e2, n)
    for nm, df in [("DPV", dpv), ("UPV", upv)]:
        grp = [g["Value_Factor"].to_numpy() for _, g in df.groupby("Year")]
        H, p, e2, n = kw(grp, None)
        add(f"H6{'a' if nm == 'DPV' else 'b'}", f"Does Value_Factor differ across years ({nm})?",
            "All year distributions are equal", "At least one year differs", "Kruskal-Wallis", H, p,
            "epsilon-squared", e2, n)
    # one-way ANOVA + Levene for comparison (Value_Factor by year, DPV)
    grp = [g["Value_Factor"].to_numpy() for _, g in dpv.groupby("Year")]
    F, pF = stats.f_oneway(*grp)
    lev = stats.levene(*grp)
    add("H6c", "Same question with parametric ANOVA (DPV)", "Equal year means", "At least one year mean differs",
        "One-way ANOVA", F, pF, "Levene p (equal variances?)", lev.pvalue, len(dpv),
        "reported for comparison; Levene test indicates whether equal variance holds")

    # ---- ERCO vs other BAs ----
    for var, tid in [("Value_Factor", "H7a"), ("Energy_Value_MWh", "H7b")]:
        a, b = dpv.loc[dpv.is_ERCO == 1, var], dpv.loc[dpv.is_ERCO == 0, var]
        m = stats.mannwhitneyu(a, b, alternative="two-sided")
        add(tid, f"Does {var} differ between ERCO and other BAs (DPV)?", "Same distribution",
            "Different distributions", "Mann-Whitney U", m.statistic, m.pvalue, "Rank-biserial r",
            2 * m.statistic / (len(a) * len(b)) - 1, len(a) + len(b),
            f"median ERCO {a.median():.3f} vs others {b.median():.3f}")

    # ---- Chi-square: curtailment incidence vs BA and vs year (UPV) ----
    for fac, tid in [("BA", "H8a"), ("Year", "H8b")]:
        sub = upv
        if fac == "BA":
            keep = sub.groupby("BA").size()
            sub = sub[sub.BA.isin(keep[keep >= 100].index)]
        ct = pd.crosstab(sub[fac], sub["curtailed"])
        chi2, p, dof, exp = stats.chi2_contingency(ct)
        v = np.sqrt(chi2 / (ct.to_numpy().sum() * (min(ct.shape) - 1)))
        add(tid, f"Is the occurrence of curtailment (>0) associated with {fac} (UPV)?",
            "Independent", "Associated", "Chi-square test of independence", chi2, p, "Cramer's V", v,
            int(ct.to_numpy().sum()), f"dof={dof}; min expected count={exp.min():.1f}")
        save_table(ct.reset_index(), TESTS / f"UPV_curtailment_by_{fac}_contingency.csv")

    res = pd.DataFrame(T)
    res["p_holm_adjusted"] = holm(res["p_value"].fillna(1).to_numpy())
    res["reject_H0_at_5pct"] = np.where(res["p_value"] < ALPHA, "Yes", "No")
    res["reject_H0_after_Holm"] = np.where(res["p_holm_adjusted"] < ALPHA, "Yes", "No")
    save_table(res, TESTS / "hypothesis_test_results.csv")
    kr_update("phase4_tests", res.to_dict(orient="records"))
    kr_update("phase4_paired", pt.reset_index().to_dict(orient="records"))
    kr_update("phase4_boot", boots)

    # figure: distribution of paired differences
    both = piv["Value_Factor"][["DPV_res", "DPV_non_res"]].dropna()
    d = both["DPV_non_res"] - both["DPV_res"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    sns.histplot(d.clip(d.quantile(.005), d.quantile(.995)), bins=80, kde=True, color=COL["DPV_non_res"], ax=axes[0])
    axes[0].axvline(0, color="k", ls="--")
    axes[0].set_title("Paired difference in Value_Factor (non-res minus res)")
    axes[0].set_xlabel("Difference (0.5%-99.5% range shown)")
    axes[0].set_ylabel("Frequency")
    stats.probplot(d.sample(min(5000, len(d)), random_state=SEED), dist="norm", plot=axes[1])
    axes[1].set_title("Normal Q-Q plot of paired differences (5,000-pair sample)")
    save_fig(fig, "paired_difference_value_factor_diagnostics")
    print(res[["id", "test", "statistic", "p_value", "effect_size", "n"]].to_string(index=False))


# ============================================================================
# PHASE 5 -- PANEL (FIXED-EFFECTS) REGRESSION
# ============================================================================
def fe_cluster(df, y, xs, entity, year_dummies=True, label=""):
    """
    Two-way fixed effects: entity effects removed by demeaning (within estimator), year effects as
    dummies, standard errors clustered by entity (CR1 correction). Written with numpy so that no extra
    library is needed.
    """
    d = df.dropna(subset=[y] + xs).copy()
    cnt = d.groupby(entity)[y].transform("size")
    d = d[cnt >= 2]                                      # singletons carry no within-entity information
    X = d[xs].astype(float).copy()
    if year_dummies:
        yd = pd.get_dummies(d["Year"], prefix="yr", drop_first=True).astype(float)
        X = pd.concat([X, yd], axis=1)
    Y = d[y].astype(float)
    g = d[entity]
    Xd = X - X.groupby(g).transform("mean")
    Yd = Y - Y.groupby(g).transform("mean")
    A = Xd.to_numpy()
    b = np.linalg.lstsq(A, Yd.to_numpy(), rcond=None)[0]
    u = Yd.to_numpy() - A @ b
    XtXi = np.linalg.pinv(A.T @ A)
    meat = np.zeros((A.shape[1], A.shape[1]))
    codes = pd.factorize(g)[0]
    order = np.argsort(codes)
    A_s, u_s, c_s = A[order], u[order], codes[order]
    bounds = np.flatnonzero(np.diff(c_s)) + 1
    for Ag, ug in zip(np.split(A_s, bounds), np.split(u_s, bounds)):
        s = Ag.T @ ug
        meat += np.outer(s, s)
    G, N, K = len(bounds) + 1, len(Y), A.shape[1]
    corr = G / (G - 1) * (N - 1) / (N - K)
    V = corr * XtXi @ meat @ XtXi
    se = np.sqrt(np.diag(V))
    tv = b / se
    pv = 2 * stats.t.sf(np.abs(tv), G - 1)
    tcrit = stats.t.ppf(0.975, G - 1)
    tab = pd.DataFrame({"model": label, "term": X.columns, "coef": b, "std_err_cluster": se, "t": tv,
                        "p_value": pv, "ci95_low": b - tcrit * se, "ci95_high": b + tcrit * se})
    r2w = 1 - (u ** 2).sum() / (Yd.to_numpy() ** 2).sum()
    info = {"model": label, "outcome": y, "n_obs": int(N), "n_entities": int(G), "within_R2": float(r2w)}
    return tab, info


def phase5():
    print("\n=== PHASE 5: panel regression (fixed effects) ===")
    upv, dpv = load_clean()
    dpv = dpv.copy()
    dpv["nonres"] = (dpv["Sector"] == "DPV_non_res").astype(int)
    upv = upv.copy()
    tabs, infos = [], []
    specs = [("M1: Value_Factor ~ sector + year FE | county FE", "Value_Factor", ["nonres"], dpv, "County_FIPS"),
             ("M2: M1 + log capacity + log generation", "Value_Factor", ["nonres", "log_capacity", "log_generation"], dpv, "County_FIPS"),
             ("M3: Energy_Value_MWh ~ sector + year FE | county FE", "Energy_Value_MWh", ["nonres"], dpv, "County_FIPS"),
             ("M4: Total_Value_MWh ~ sector + year FE | county FE", "Total_Value_MWh", ["nonres"], dpv, "County_FIPS"),
             ("U1: UPV Value_Factor ~ log generation + curtailed + year FE | plant FE", "Value_Factor",
              ["log_generation", "curtailed"], upv, "EIA_Plant_ID")]
    for label, y, xs, df, ent in specs:
        tab, info = fe_cluster(df, y, xs, ent, True, label)
        tabs.append(tab)
        infos.append(info)
        print(" ", label, "| N =", info["n_obs"], "| clusters =", info["n_entities"], "| within R2 = %.4f" % info["within_R2"])
        print(tab[~tab.term.str.startswith("yr_")][["term", "coef", "std_err_cluster", "p_value"]].to_string(index=False))
    all_t = pd.concat(tabs)
    save_table(all_t, REP / "panel_regression_coefficients_all_terms.csv")
    save_table(all_t[~all_t.term.str.startswith("yr_")], REP / "panel_regression_main_coefficients.csv")
    save_table(pd.DataFrame(infos), REP / "panel_regression_model_info.csv")
    kr_update("phase5_coefs", all_t[~all_t.term.str.startswith("yr_")].to_dict(orient="records"))
    kr_update("phase5_info", infos)


# ============================================================================
# PHASE 6 -- MACHINE LEARNING (target: Value_Factor, DPV records)
# ============================================================================
FEATS = ["BA", "Year", "nonres", "log_capacity", "log_generation"]
TARGET = "Value_Factor"
NUM = ["Year", "nonres", "log_capacity", "log_generation"]


def ml_data():
    d = pd.read_csv(CLEAN / "DPV_cleaned.csv", dtype={"County_FIPS": str})
    d = d.dropna(subset=["log_capacity", "log_generation"]).reset_index(drop=True)
    d["nonres"] = (d["Sector"] == "DPV_non_res").astype(int)
    split = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=SEED)
    tr, te = next(split.split(d, groups=d["County_FIPS"]))   # whole counties go to train OR test
    return d, tr, te


def make_pre(scale):
    num = StandardScaler() if scale else "passthrough"
    return ColumnTransformer([("ba", OneHotEncoder(handle_unknown="ignore", sparse_output=False), ["BA"]), ("num", num, NUM)])


def specs():
    # name: (estimator, search grid, scale?, n_iter)
    return {
        "Linear Regression": (LinearRegression(), {}, True, 1),
        "Ridge": (Ridge(), {"model__alpha": [0.01, 0.1, 1, 10, 100]}, True, 5),
        "Lasso": (Lasso(max_iter=5000), {"model__alpha": [1e-4, 1e-3, 1e-2, 1e-1]}, True, 4),
        "Elastic Net": (ElasticNet(max_iter=5000), {"model__alpha": [1e-4, 1e-3, 1e-2],
                                                    "model__l1_ratio": [0.2, 0.5, 0.8]}, True, 6),
        "Decision Tree": (DecisionTreeRegressor(random_state=SEED),
                          {"model__max_depth": [6, 10, 16], "model__min_samples_leaf": [5, 20, 50]}, False, 6),
        "Random Forest": (RandomForestRegressor(n_estimators=100, random_state=SEED, n_jobs=-1),
                          {"model__max_depth": [12, None], "model__min_samples_leaf": [3, 10],
                           "model__max_features": [0.6, 1.0]}, False, 4),
        "Gradient Boosting": (GradientBoostingRegressor(random_state=SEED),
                              {"model__n_estimators": [100, 200], "model__max_depth": [3, 5],
                               "model__learning_rate": [0.05, 0.1]}, False, 4),
        "HistGradientBoosting": (HistGradientBoostingRegressor(random_state=SEED),
                                 {"model__max_iter": [200, 400], "model__learning_rate": [0.05, 0.1],
                                  "model__max_leaf_nodes": [15, 31]}, False, 4),
        "SVR (RBF, 5000-row subsample)": (SVR(kernel="rbf"), {"model__C": [1, 10], "model__epsilon": [0.05, 0.1]}, True, 4),
    }


def metrics(y, p):
    mse = mean_squared_error(y, p)
    return {"MAE": mean_absolute_error(y, p), "MSE": mse, "RMSE": float(np.sqrt(mse)), "R2": r2_score(y, p),
            "MAPE_pct": float(np.mean(np.abs((y - p) / y)) * 100)}       # valid: Value_Factor > 0


def fit_one(name, d, tr, te):
    est, grid, scale, n_iter = specs()[name]
    tr_idx = tr
    if name.startswith("SVR"):                                   # SVR is O(n^2): subsample the training rows
        tr_idx = np.random.default_rng(SEED).choice(tr, 5000, replace=False)
    X, y, g = d.loc[tr_idx, FEATS], d.loc[tr_idx, TARGET], d.loc[tr_idx, "County_FIPS"]
    pipe = Pipeline([("pre", make_pre(scale)), ("model", est)])
    cv = GroupKFold(n_splits=3)                                  # folds never split a county
    t0 = time.time()
    if grid:
        n_it = min(n_iter, len(ParameterGrid(grid)))
        srch = RandomizedSearchCV(pipe, grid, n_iter=n_it, cv=cv, scoring="neg_root_mean_squared_error",
                                  random_state=SEED, n_jobs=-1, refit=True)
        srch.fit(X, y, groups=g)
        best, params, cvr = srch.best_estimator_, srch.best_params_, -srch.best_score_
    else:
        cvr = -cross_val_score(pipe, X, y, groups=g, cv=cv, scoring="neg_root_mean_squared_error").mean()
        best = pipe.fit(X, y)
        params = {}
    secs = time.time() - t0
    m = metrics(d.loc[te, TARGET].to_numpy(), best.predict(d.loc[te, FEATS]))
    out = {"model": name, "best_params": str(params), "cv_RMSE_train": float(cvr), "fit_seconds": round(secs, 1), **m}
    joblib.dump(best, CACHE / f"{name.replace(' ', '_').replace('(', '').replace(')', '').replace(',', '')}.joblib")
    (CACHE / f"{name.replace(' ', '_').replace('(', '').replace(')', '').replace(',', '')}.json").write_text(json.dumps(out))
    print(f"  {name}: test RMSE={m['RMSE']:.4f} R2={m['R2']:.4f} (CV RMSE {cvr:.4f}, {secs:.0f}s)")


def cache_name(name):
    return name.replace(" ", "_").replace("(", "").replace(")", "").replace(",", "")


def baselines(d, tr, te):
    y_te = d.loc[te, TARGET].to_numpy()
    rows = []
    dm = DummyRegressor(strategy="mean").fit(d.loc[tr, FEATS], d.loc[tr, TARGET])
    rows.append({"model": "Baseline: training mean", **metrics(y_te, dm.predict(d.loc[te, FEATS]))})
    by = d.loc[tr].groupby(["BA", "Year"])[TARGET].mean().rename("p").reset_index()
    t = d.loc[te, ["BA", "Year"]].merge(by, on=["BA", "Year"], how="left")
    t["p"] = t["p"].fillna(d.loc[tr, TARGET].mean())
    rows.append({"model": "Baseline: BA x Year mean (lookup)", **metrics(y_te, t["p"].to_numpy())})
    return rows


def finalize_ml(d, tr, te):
    print("  finalizing: comparison table, best model, permutation importance")
    rows = []
    for name in specs():
        rows.append(json.loads((CACHE / f"{cache_name(name)}.json").read_text()))
    comp = pd.DataFrame(rows)
    base = pd.DataFrame(baselines(d, tr, te))
    full = pd.concat([comp, base], ignore_index=True).sort_values("RMSE").reset_index(drop=True)
    save_table(full, MODELS / "model_comparison_test_set.csv")
    best_name = comp.sort_values("RMSE").iloc[0]["model"]
    best = joblib.load(CACHE / f"{cache_name(best_name)}.joblib")
    Xte, yte = d.loc[te, FEATS], d.loc[te, TARGET].to_numpy()
    pred = best.predict(Xte)

    # permutation importance (on the held-out counties; increase in RMSE when a feature is shuffled)
    pi = permutation_importance(best, Xte, yte, scoring="neg_root_mean_squared_error", n_repeats=5,
                                random_state=SEED, n_jobs=1)
    imp = pd.DataFrame({"feature": FEATS, "rmse_increase_mean": pi.importances_mean,
                        "rmse_increase_sd": pi.importances_std}).sort_values("rmse_increase_mean", ascending=False)
    save_table(imp, MODELS / "permutation_importance_best_model.csv")

    # chronological check: train on 2012-2018, test on 2019-2020 (same hyper-parameters)
    est = clone(best)
    trc, tec = d.index[d.Year <= 2018], d.index[d.Year >= 2019]
    est.fit(d.loc[trc, FEATS], d.loc[trc, TARGET])
    chron = metrics(d.loc[tec, TARGET].to_numpy(), est.predict(d.loc[tec, FEATS]))
    chron_base = metrics(d.loc[tec, TARGET].to_numpy(), np.full(len(tec), d.loc[trc, TARGET].mean()))
    save_table(pd.DataFrame([{"setting": "train 2012-2018 -> test 2019-2020", "model": best_name, **chron},
                             {"setting": "train 2012-2018 -> test 2019-2020", "model": "training mean", **chron_base}]),
               MODELS / "chronological_validation_best_model.csv")

    # figures
    fig, ax = plt.subplots(figsize=(9, 5.5))
    plot = full.sort_values("RMSE", ascending=False)
    colors = ["#bdbdbd" if m.startswith("Baseline") else "#3182bd" for m in plot["model"]]
    ax.barh(plot["model"], plot["RMSE"], color=colors)
    ax.set_title("Test-set RMSE by model (held-out counties; grey = baselines)")
    ax.set_xlabel("RMSE of Value_Factor")
    ax.set_ylabel("Model")
    save_fig(fig, "model_comparison_rmse")
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6))
    axes[0].scatter(yte, pred, s=5, alpha=.35)
    lim = [min(yte.min(), pred.min()), max(yte.max(), pred.max())]
    axes[0].plot(lim, lim, "k--", lw=1)
    axes[0].set_title(f"{best_name}: predicted vs actual")
    axes[0].set_xlabel("Actual Value_Factor")
    axes[0].set_ylabel("Predicted Value_Factor")
    sns.histplot(yte - pred, bins=80, kde=True, ax=axes[1], color="#756bb1")
    axes[1].set_title("Residual distribution (test counties)")
    axes[1].set_xlabel("Residual (actual - predicted)")
    axes[1].set_ylabel("Frequency")
    axes[2].barh(imp["feature"][::-1], imp["rmse_increase_mean"][::-1], xerr=imp["rmse_increase_sd"][::-1], color="#e6550d")
    axes[2].set_title("Permutation importance (increase in RMSE)")
    axes[2].set_xlabel("Increase in RMSE when feature is shuffled")
    axes[2].set_ylabel("Feature")
    save_fig(fig, "best_model_diagnostics_and_importance")
    kr_update("phase6", {"n_train": int(len(tr)), "n_test": int(len(te)), "n_train_counties": int(d.loc[tr, "County_FIPS"].nunique()),
                         "n_test_counties": int(d.loc[te, "County_FIPS"].nunique()), "best_model": best_name,
                         "comparison": full.to_dict(orient="records"),
                         "importance": imp.to_dict(orient="records"),
                         "chronological": {"best": chron, "training_mean": chron_base}})
    print(full[["model", "MAE", "RMSE", "R2", "MAPE_pct"]].to_string(index=False))
    print("  BEST MODEL (lowest test RMSE):", best_name)


def phase6(only=None):
    print("\n=== PHASE 6: machine learning (target = Value_Factor, DPV) ===")
    d, tr, te = ml_data()
    print(f"  rows used: {len(d)} | train {len(tr)} rows | test {len(te)} rows (counties do not overlap)")
    names = [only] if only else list(specs())
    for name in names:
        if name not in specs():
            sys.exit(f"Unknown model '{name}'. Choose from: {list(specs())}")
        if (CACHE / f"{cache_name(name)}.json").exists() and not only:
            print(f"  {name}: using saved result (delete results/model_results/cache to refit)")
            continue
        fit_one(name, d, tr, te)
    if all((CACHE / f"{cache_name(n)}.json").exists() for n in specs()):
        finalize_ml(d, tr, te)


# ============================================================================
# PHASE 7 -- OUTPUT INDEX
# ============================================================================
def phase7():
    print("\n=== PHASE 7: output index ===")
    rows = [{"folder": p.parent.relative_to(BASE_DIR).as_posix(), "file": p.name,
             "size_kb": round(p.stat().st_size / 1024, 1)}
            for p in sorted(RES.rglob("*")) if p.is_file() and "cache" not in p.parts]
    save_table(pd.DataFrame(rows), REP / "output_index.csv")


PHASES = {"1": phase1, "2": phase2, "3": phase3, "4": phase4, "5": phase5, "6": phase6, "7": phase7}

if __name__ == "__main__":
    if not DATA_FILE.exists():
        sys.exit(f"Workbook not found: {DATA_FILE}\nPut Annual_Solar_Value.xlsx in the same folder as this script.")
    for arg in (sys.argv[1:] or list(PHASES)):
        num, _, model = arg.partition(":")
        PHASES[num](model) if (num == "6" and model) else PHASES[num]()
    print("\nDone. Results are in:", RES)
