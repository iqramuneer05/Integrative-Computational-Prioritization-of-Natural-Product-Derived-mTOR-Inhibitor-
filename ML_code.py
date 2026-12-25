import pandas as pd
import numpy as np
import re
import matplotlib.pyplot as plt
from rdkit import Chem
from rdkit.Chem import Descriptors, Crippen
from rdkit.Chem.SaltRemover import SaltRemover
from rdkit import RDLogger
RDLogger.DisableLog('rdApp.*')


INFILE   = "File_S1.csv"
SMI_COL  = "Ligand SMILES"
IC50_COL = "IC50"
IC50_UNIT_FACTOR = 1e-9
MAX_SPREAD = 1.0
MIN_HEAVY_ATOMS = 5
MAX_LIPINSKI_VIOLATIONS = 1

df = pd.read_csv(INFILE, sep=None, engine="python")
df.columns = [c.strip() for c in df.columns]
print("Columns:", list(df.columns), "| rows:", len(df), "\n")

df[SMI_COL]  = df[SMI_COL].astype(str).str.strip()
df[IC50_COL] = df[IC50_COL].astype(str).str.strip()

funnel = [("Original", len(df))]
removed = []

def drop(mask, reason):
    global df
    bad = df[mask].copy()
    if len(bad):
        bad["removal_reason"] = reason
        removed.append(bad)
    df = df[~mask].copy()
    print(f"   {reason}: {len(bad)} removed  -> {len(df)} left")


drop(df[IC50_COL].isin(["", "nan", "NaN", "None", "NA", "-"]) | df[IC50_COL].isna(), "empty IC50")
drop(df[IC50_COL].str.contains(r"[><~==]", regex=True, na=False), "censored IC50 (> or <)")
drop(df[IC50_COL].str.contains(r"\d\s*[-–]\s*\d", regex=True, na=False), "range IC50")
tmp = df[IC50_COL].str.replace(",", "", regex=False).str.replace(" ", "", regex=False)
drop(~tmp.str.fullmatch(r"\d*\.?\d+([eE][+-]?\d+)?", na=False), "non-numeric IC50")
df[IC50_COL] = (df[IC50_COL].str.replace(",", "", regex=False)
                            .str.replace(" ", "", regex=False).astype(float))
drop(df[IC50_COL] <= 0, "IC50 <= 0")
drop(df[SMI_COL].isin(["", "nan", "NaN", "None"]), "empty SMILES")
ALLOWED = re.compile(r"^[A-Za-z0-9@+\-\[\]\(\)\\/%=#$.:*]+$")
drop(~df[SMI_COL].str.match(ALLOWED, na=False), "unusual characters in SMILES")

df["pIC50"] = -np.log10(df[IC50_COL] * IC50_UNIT_FACTOR)

df[[SMI_COL, IC50_COL]].to_csv("File_S1_cleaned.csv", index=False)
funnel.append(("After Censored/\nJunk Removal", len(df)))
print(f"   -> File_S1_cleaned.csv written ({len(df)} rows)\n")


remover = SaltRemover()
keep, canon = [], []
for s in df[SMI_COL]:
    m = Chem.MolFromSmiles(s)
    if m is None:
        keep.append(False); canon.append(None); continue
    m = remover.StripMol(m, dontRemoveEverything=True)
    frags = Chem.GetMolFrags(m, asMols=True, sanitizeFrags=True)
    if len(frags) > 1:
        m = max(frags, key=lambda x: x.GetNumHeavyAtoms())
    if m.GetNumHeavyAtoms() < MIN_HEAVY_ATOMS or not any(a.GetSymbol() == "C" for a in m.GetAtoms()):
        keep.append(False); canon.append(None); continue
    keep.append(True); canon.append(Chem.MolToSmiles(m))
df["keep"] = keep
df["canonical_smiles"] = canon
drop(~df["keep"], "invalid SMILES / salt / inorganic")
df = df.drop(columns=["keep"])
funnel.append(("After Invalid/Salt\nRemoval", len(df)))
print()

mw, lp, hd, ha = [], [], [], []
for s in df["canonical_smiles"]:
    m = Chem.MolFromSmiles(s)
    mw.append(Descriptors.MolWt(m)); lp.append(Crippen.MolLogP(m))
    hd.append(Descriptors.NumHDonors(m)); ha.append(Descriptors.NumHAcceptors(m))
df["MW"], df["LogP"], df["HBD"], df["HBA"] = mw, lp, hd, ha
viol = ((df.MW > 500).astype(int) + (df.LogP > 5).astype(int) +
        (df.HBD > 5).astype(int) + (df.HBA > 10).astype(int))
drop(viol > MAX_LIPINSKI_VIOLATIONS, "Lipinski violation")
funnel.append(("After Lipinski\nFilter", len(df)))
print()


exact = df.duplicated(subset=["canonical_smiles", IC50_COL], keep="first")
print(f"   exact duplicates (same SMILES + same IC50): {exact.sum()} removed")
df = df[~exact].copy()

rows, disc = [], []
for smi, g in df.groupby("canonical_smiles"):
    if len(g) == 1:
        r = g.iloc[0].copy(); r["n_measurements"] = 1; rows.append(r); continue
    spread = g["pIC50"].max() - g["pIC50"].min()
    if spread <= MAX_SPREAD:
        r = g.iloc[0].copy()
        r["pIC50"]  = g["pIC50"].mean()
        r[IC50_COL] = 10 ** (-r["pIC50"]) / IC50_UNIT_FACTOR
        r["n_measurements"] = len(g)
        rows.append(r)
    else:
        b = g.copy()
        b["removal_reason"] = f"conflicting activities (spread {spread:.2f} log units)"
        disc.append(b)
if disc:
    d = pd.concat(disc); removed.append(d)
    print(f"   conflicting duplicates discarded: {len(d)} rows ({d['canonical_smiles'].nunique()} compounds)")
df = pd.DataFrame(rows).reset_index(drop=True)
funnel.append(("After Duplicate\nRemoval", len(df)))
print(f"   -> {len(df)} unique compounds\n")

df = df[["canonical_smiles", SMI_COL, IC50_COL, "pIC50", "MW", "LogP", "HBD", "HBA", "n_measurements"]]
df.to_csv("File_S1_final_dataset.csv", index=False)
if removed:
    pd.concat(removed).to_csv("removed_records.csv", index=False)


steps  = [s for s, _ in funnel]
counts = [c for _, c in funnel]
colors = ["#4C72B0", "#DD8452", "#937860", "#55A868", "#C44E52"]

fig, ax = plt.subplots(1, 2, figsize=(11, 4.5))

bars = ax[0].bar(steps, counts, color=colors[:len(steps)], edgecolor="black", linewidth=0.5)
for b, c in zip(bars, counts):
    ax[0].text(b.get_x() + b.get_width()/2, b.get_height() + max(counts)*0.015,
               f"{c}", ha="center", va="bottom", fontsize=10, fontweight="bold")
ax[0].set_ylabel("Number of Ligands", fontsize=12)
ax[0].set_ylim(0, max(counts) * 1.12)
ax[0].tick_params(axis="x", rotation=30, labelsize=9)
for l in ax[0].get_xticklabels():
    l.set_ha("right")
ax[0].grid(axis="y", linestyle="--", alpha=0.4); ax[0].set_axisbelow(True)
ax[0].text(-0.14, 1.04, "A", transform=ax[0].transAxes, fontsize=16, fontweight="bold")

p = df["pIC50"]
ax[1].hist(p, bins=40, color="#4C72B0", edgecolor="black", linewidth=0.4)
ax[1].axvline(p.mean(),   color="red",   linestyle="--", linewidth=1.4, label=f"Mean = {p.mean():.2f}")
ax[1].axvline(p.median(), color="green", linestyle="-.", linewidth=1.4, label=f"Median = {p.median():.2f}")
ax[1].set_xlabel("pIC50", fontsize=12); ax[1].set_ylabel("Frequency", fontsize=12)
ax[1].legend(fontsize=9)
ax[1].grid(axis="y", linestyle="--", alpha=0.4); ax[1].set_axisbelow(True)
ax[1].text(-0.12, 1.04, "B", transform=ax[1].transAxes, fontsize=16, fontweight="bold")

plt.tight_layout()
plt.savefig("Figure2_revised.png", dpi=600, bbox_inches="tight")
plt.savefig("Figure2_revised.tiff", dpi=600, bbox_inches="tight")
plt.show()

print("FINAL:", len(df), "compounds")
print(f"pIC50 range: {p.min():.2f} – {p.max():.2f} | mean {p.mean():.2f} | median {p.median():.2f}")
print("Compounds at exactly pIC50 = 5.0:", (p.round(2) == 5.00).sum())

import pandas as pd
import numpy as np


INPUT_FILE = "File_S1_final_dataset.csv"
IC50_COL = "IC50"
IC50_UNIT = "nM"
OUTPUT_FILE = "part3_annotated_data.csv"


ACTIVE_THRESHOLD = 1000
INACTIVE_THRESHOLD = 10000
# 1000 nM < IC50 < 10000 nM -> Intermediate


def load_data(path):
    df = pd.read_csv(path)
    print(f"Data shape: {df.shape}")
    return df



def annotate_activity_class(df, ic50_col, active_thresh=1000, inactive_thresh=10000):
    df = df.copy()
    df[ic50_col] = pd.to_numeric(df[ic50_col], errors="coerce")
    df = df.dropna(subset=[ic50_col])

    def classify(ic50):
        if ic50 <= active_thresh:
            return "Active"
        elif ic50 >= inactive_thresh:
            return "Inactive"
        else:
            return "Intermediate"

    df["Activity_Class"] = df[ic50_col].apply(classify)

    print("\nActivity class distribution:")
    print(df["Activity_Class"].value_counts())
    print("\nActivity class percentage:")
    print((df["Activity_Class"].value_counts(normalize=True) * 100).round(2))

    return df



def convert_to_pic50(df, ic50_col, unit="nM"):
    df = df.copy()

    unit_to_molar = {
        "M": 1,
        "mM": 1e-3,
        "uM": 1e-6,
        "µM": 1e-6,
        "nM": 1e-9,
        "pM": 1e-12,
    }
    if unit not in unit_to_molar:
        raise ValueError(f"Unknown unit '{unit}'. Use one of {list(unit_to_molar.keys())}")

    factor = unit_to_molar[unit]


    n_before = len(df)
    df = df[df[ic50_col].astype(float) > 0].copy()
    n_removed = n_before - len(df)
    if n_removed > 0:
        print(f"Removed {n_removed} rows with IC50 <= 0 (invalid for log conversion)")

    ic50_molar = df[ic50_col].astype(float) * factor
    df["pIC50"] = -np.log10(ic50_molar)


    n_before_inf = len(df)
    df = df[np.isfinite(df["pIC50"])].copy()
    if len(df) < n_before_inf:
        print(f"Removed {n_before_inf - len(df)} rows with infinite/invalid pIC50")

    print(f"pIC50 range: {df['pIC50'].min():.2f} to {df['pIC50'].max():.2f}")
    print(f"pIC50 mean: {df['pIC50'].mean():.2f}, median: {df['pIC50'].median():.2f}")

    return df


def main():
    df = load_data(INPUT_FILE)


    df = annotate_activity_class(df, IC50_COL, ACTIVE_THRESHOLD, INACTIVE_THRESHOLD)


    df = convert_to_pic50(df, IC50_COL, unit=IC50_UNIT)

    df.to_csv(OUTPUT_FILE, index=False)
    print(f"\nPart 3 dataset (Activity_Class + pIC50) saved to: {OUTPUT_FILE}")
    print(f"Final shape: {df.shape}")


if __name__ == "__main__":
    main()


import pandas as pd
import numpy as np
import matplotlib.pyplot as plt


INPUT_FILE = "File_S1_final_dataset.csv"
IC50_COL = "IC50"
IC50_UNIT = "nM"
OUTPUT_FILE = "data_with_pic50.csv"
PLOT_FILE = "pIC50_distribution.png"


def load_data(path):
    df = pd.read_csv(path)
    print(f"Data shape: {df.shape}")
    return df


def convert_to_pic50(df, ic50_col, unit="nM"):
    df = df.copy()

    unit_to_molar = {
        "M": 1,
        "mM": 1e-3,
        "uM": 1e-6,
        "nM": 1e-9,
        "pM": 1e-12,
    }
    if unit not in unit_to_molar:
        raise ValueError(f"Unknown unit '{unit}'. Use one of {list(unit_to_molar.keys())}")

    factor = unit_to_molar[unit]

    n_before = len(df)
    df[ic50_col] = pd.to_numeric(df[ic50_col], errors="coerce")
    df = df.dropna(subset=[ic50_col])
    df = df[df[ic50_col] > 0].copy()
    n_removed = n_before - len(df)
    if n_removed > 0:
        print(f"Removed {n_removed} rows with IC50 <= 0 or invalid (needed for log conversion)")

    ic50_molar = df[ic50_col].astype(float) * factor
    df["pIC50"] = -np.log10(ic50_molar)


    n_before_inf = len(df)
    df = df[np.isfinite(df["pIC50"])].copy()
    if len(df) < n_before_inf:
        print(f"Removed {n_before_inf - len(df)} rows with infinite/invalid pIC50")

    print(f"pIC50 range: {df['pIC50'].min():.2f} to {df['pIC50'].max():.2f}")
    print(f"pIC50 mean: {df['pIC50'].mean():.2f}, median: {df['pIC50'].median():.2f}")

    return df


def plot_pic50_distribution(df, save_path="pIC50_distribution.png", bins=40):
    mean_val = df["pIC50"].mean()
    median_val = df["pIC50"].median()

    plt.figure(figsize=(8, 7))
    plt.hist(df["pIC50"], bins=bins, color="steelblue", edgecolor="black")

    # Mean line
    plt.axvline(mean_val, color="red", linestyle="--", linewidth=2,
                label=f"Mean = {mean_val:.2f}")


    plt.axvline(median_val, color="green", linestyle="-.", linewidth=2,
                label=f"Median = {median_val:.2f}")

    plt.xlabel("pIC50", fontsize=18)
    plt.ylabel("Frequency", fontsize=18)

    plt.grid(alpha=0.3)
    plt.xticks(fontsize=18)
    plt.yticks(fontsize=18)
    plt.legend(fontsize=15)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.show()

    print(f"Mean pIC50: {mean_val:.3f}, Median pIC50: {median_val:.3f}")

def main():
    df = load_data(INPUT_FILE)
    df = convert_to_pic50(df, IC50_COL, unit=IC50_UNIT)

    df.to_csv(OUTPUT_FILE, index=False)
    print(f"\nDataset with pIC50 saved to: {OUTPUT_FILE}")
    print(f"Final shape: {df.shape}")

    plot_pic50_distribution(df, save_path=PLOT_FILE)


if __name__ == "__main__":
    main()
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
from scipy import stats
from sklearn.feature_selection import VarianceThreshold
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from rdkit import Chem
from rdkit.Chem import Descriptors, Crippen
from rdkit import RDLogger
RDLogger.DisableLog('rdApp.*')


SMILES_COL  = "canonical_smiles"
TARGET_COL  = "pIC50"
CLASS_COL   = "Activity_Class"
ID_COLS     = ["canonical_smiles", "Ligand SMILES", "SMILES",
               "IC50", "pIC50", "Activity_Class", "n_measurements"]

TEST_SIZE    = 0.30
RANDOM_STATE = 99
STRATIFY     = True

VARIANCE_CUTOFF    = 0.011
CORRELATION_CUTOFF = 0.75
ZSCORE_CUTOFF      = 7
DESC_FILE    = "rdkit_all_descriptors.csv"
FEATURE_FILE = "selected_features.txt"
X_TRAIN_FILE = "X_train.csv"; X_TEST_FILE = "X_test.csv"
Y_TRAIN_FILE = "y_train.csv"; Y_TEST_FILE = "y_test.csv"
SCALER_FILE  = "scaler.pkl"

HEATMAP_BEFORE = "correlation_heatmap_before.png"
HEATMAP_AFTER  = "correlation_heatmap_after.png"
CLASS_PLOT     = "class_balance_train_test.png"
PCA_PLOT       = "pca_train_test_overlay.png"
HEATMAP_MAX    = 60
DPI = 500

plt.rcParams.update({"font.size": 14, "axes.labelsize": 15,
                     "xtick.labelsize": 13, "ytick.labelsize": 13,
                     "legend.fontsize": 13})


df = pd.read_csv(INPUT_FILE)
print(f"Data shape: {df.shape}")

df["Mol"] = df[SMILES_COL].apply(Chem.MolFromSmiles)
n0 = len(df)
df = df.dropna(subset=["Mol"]).reset_index(drop=True)
if n0 - len(df):
    print(f"Removed {n0 - len(df)} rows with unparseable SMILES")

names = [n for n, f in Descriptors._descList]
funcs = [f for n, f in Descriptors._descList]
print(f"Calculating {len(names)} RDKit descriptors for {len(df)} molecules...")

def one(mol):
    out = {}
    for n, f in zip(names, funcs):
        try:
            out[n] = f(mol)
        except Exception:
            out[n] = np.nan
    return out

desc = pd.DataFrame([one(m) for m in df["Mol"]]).reset_index(drop=True)
desc["MW"]   = [Descriptors.MolWt(m)         for m in df["Mol"]]
desc["LogP"] = [Crippen.MolLogP(m)           for m in df["Mol"]]
desc["HBD"]  = [Descriptors.NumHDonors(m)    for m in df["Mol"]]
desc["HBA"]  = [Descriptors.NumHAcceptors(m) for m in df["Mol"]]

id_cols = [c for c in df.columns if c != "Mol"]
full = pd.concat([df[id_cols].reset_index(drop=True), desc], axis=1)
full.to_csv(DESC_FILE, index=False)
print(f"Full descriptor matrix: {full.shape} -> {DESC_FILE}\n")


feature_cols_all = [c for c in full.columns if c not in ID_COLS]
feature_cols_all = [c for c in feature_cols_all if pd.api.types.is_numeric_dtype(full[c])]


strat = full[CLASS_COL] if (STRATIFY and CLASS_COL in full.columns) else None
if STRATIFY and strat is None:
    raise ValueError(f"'{CLASS_COL}' not found - stratification nahi ho sakti")

train_df, test_df = train_test_split(
    full, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=strat
)
print(f"Train: {len(train_df)} | Test: {len(test_df)}")
print(pd.DataFrame({
    "Train %": train_df[CLASS_COL].value_counts(normalize=True).mul(100).round(1),
    "Test %":  test_df[CLASS_COL].value_counts(normalize=True).mul(100).round(1),
}).to_string(), "\n")

z = stats.zscore(train_df[TARGET_COL])
mask = np.abs(z) > ZSCORE_CUTOFF
print(f"Training outliers removed (|Z| > {ZSCORE_CUTOFF} on {TARGET_COL}): {mask.sum()}")
train_df = train_df[~mask].reset_index(drop=True)
test_df  = test_df.reset_index(drop=True)



Xtr_raw = train_df[feature_cols_all]


nan_cols = Xtr_raw.columns[Xtr_raw.isna().any()].tolist()
feats = [c for c in feature_cols_all if c not in nan_cols]
print(f"Removed {len(nan_cols)} columns containing NaN  -> {len(feats)} left")

sel = VarianceThreshold(threshold=VARIANCE_CUTOFF).fit(train_df[feats])
kept = np.array(feats)[sel.get_support()].tolist()
print(f"Removed {len(feats)-len(kept)} low-variance features (threshold={VARIANCE_CUTOFF})  -> {len(kept)} left")
feats = kept


def heatmap(cols, path, title=""):
    use = cols
    if len(use) > HEATMAP_MAX:
        rng = np.random.RandomState(42)
        use = list(rng.choice(use, size=HEATMAP_MAX, replace=False))
    corr = train_df[use].corr(method="pearson")
    plt.figure(figsize=(10, 8))
    sns.heatmap(corr, cmap="coolwarm", center=0, vmin=-1, vmax=1, square=True,
                xticklabels=False, yticklabels=False, cbar_kws={"label": "Pearson r"})
    if title:
        plt.title(title)
    plt.tight_layout(); plt.savefig(path, dpi=DPI, bbox_inches="tight"); plt.show()

heatmap(feats, HEATMAP_BEFORE)


corr = train_df[feats].corr(method="pearson").abs()
upper = corr.where(np.triu(np.ones(corr.shape), k=1).astype(bool))
drop = [c for c in upper.columns if any(upper[c] > CORRELATION_CUTOFF)]
feats = [c for c in feats if c not in drop]
print(f"Removed {len(drop)} highly correlated features (|r| > {CORRELATION_CUTOFF})  -> {len(feats)} left")

heatmap(feats, HEATMAP_AFTER)

with open(FEATURE_FILE, "w") as f:
    f.write("\n".join(feats))
print(f"\nSelected features ({len(feats)}) saved to {FEATURE_FILE}")
print(feats)

X_train = train_df[feats]
X_test  = test_df[feats]
y_train = train_df[TARGET_COL]
y_test  = test_df[TARGET_COL]

if X_test.isna().sum().sum():
    bad = X_test.isna().any(axis=1)
    print(f"Test compounds removed (NaN in selected features): {bad.sum()}")
    X_test, y_test, test_df = X_test[~bad], y_test[~bad], test_df[~bad]

scaler = StandardScaler().fit(X_train)
X_train_s = pd.DataFrame(scaler.transform(X_train), columns=feats)
X_test_s  = pd.DataFrame(scaler.transform(X_test),  columns=feats)

X_train_s.to_csv(X_TRAIN_FILE, index=False)
X_test_s.to_csv(X_TEST_FILE, index=False)
y_train.to_csv(Y_TRAIN_FILE, index=False)
y_test.to_csv(Y_TEST_FILE, index=False)
joblib.dump(scaler, SCALER_FILE)

print(f"\nFinal: X_train {X_train_s.shape} | X_test {X_test_s.shape}")


tr = train_df[CLASS_COL].value_counts(normalize=True) * 100
te = test_df[CLASS_COL].value_counts(normalize=True) * 100
classes = sorted(set(tr.index) | set(te.index))
x = np.arange(len(classes)); w = 0.35
fig, ax = plt.subplots(figsize=(7, 6))
ax.bar(x - w/2, [tr.get(c, 0) for c in classes], w, label="Train", color="#1B7A6E")
ax.bar(x + w/2, [te.get(c, 0) for c in classes], w, label="Test",  color="#A0234A")
for i, c in enumerate(classes):
    ax.text(i - w/2, tr.get(c, 0) + 1, f"{tr.get(c,0):.1f}%", ha="center", fontsize=12)
    ax.text(i + w/2, te.get(c, 0) + 1, f"{te.get(c,0):.1f}%", ha="center", fontsize=12)
ax.set_xticks(x); ax.set_xticklabels(classes)
ax.set_ylabel("Percentage of compounds (%)"); ax.legend()
plt.tight_layout(); plt.savefig(CLASS_PLOT, dpi=DPI); plt.show()

pca = PCA(n_components=2).fit(np.vstack([X_train_s, X_test_s]))
tr_p, te_p = pca.transform(X_train_s), pca.transform(X_test_s)
v1, v2 = pca.explained_variance_ratio_[:2] * 100
plt.figure(figsize=(7, 6))
plt.scatter(tr_p[:, 0], tr_p[:, 1], alpha=0.4, s=15, color="#1B7A6E", label="Train")
plt.scatter(te_p[:, 0], te_p[:, 1], alpha=0.4, s=15, color="#A0234A", label="Test")
plt.xlabel(f"PC1 ({v1:.1f}% var.)"); plt.ylabel(f"PC2 ({v2:.1f}% var.)")
plt.legend(); plt.tight_layout(); plt.savefig(PCA_PLOT, dpi=DPI); plt.show()


FEATURE_COUNT_PLOT = "feature_count_after_each_step.png"

step_labels = ["Total\nFeatures",
               "After removing\nNaN values",
               "After removing\nlow-variance",
               "After removing\nhighly correlated"]

step_counts = [len(feature_cols_all),
               len(feature_cols_all) - len(nan_cols),
               len(kept),
               len(feats)]

fig, ax = plt.subplots(figsize=(7, 6))
bars = ax.bar(step_labels, step_counts, color="#FAC090",
              edgecolor="black", linewidth=1.0, width=0.6)

for b, c in zip(bars, step_counts):
    ax.text(b.get_x() + b.get_width()/2, c + max(step_counts)*0.015,
            str(c), ha="center", va="bottom", fontsize=13)

ax.set_ylabel("Number of Features", fontsize=15)
ax.set_title("Feature Count After Each Selection Step", fontsize=15)
ax.set_ylim(0, max(step_counts) * 1.12)
ax.tick_params(axis="x", labelrotation=30, labelsize=12)
ax.tick_params(axis="y", labelsize=13)
for lbl in ax.get_xticklabels():
    lbl.set_ha("right")

plt.tight_layout()
plt.savefig(FEATURE_COUNT_PLOT, dpi=DPI, bbox_inches="tight")
plt.show()


for l, c in zip([s.replace("\n", " ") for s in step_labels], step_counts):
    print(f"{l:<35} {c}")
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import joblib

from sklearn.ensemble import RandomForestRegressor, ExtraTreesRegressor, GradientBoostingRegressor
from sklearn.tree import DecisionTreeRegressor
from sklearn.neighbors import KNeighborsRegressor
from xgboost import XGBRegressor
from lightgbm import LGBMRegressor

from sklearn.model_selection import KFold, cross_val_predict, GridSearchCV
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
from sklearn.base import clone
from joblib import Parallel, delayed

plt.rcParams.update({
    "font.size": 16, "axes.labelsize": 16, "axes.titlesize": 15,
    "xtick.labelsize": 13, "ytick.labelsize": 13, "legend.fontsize": 13,
})
DPI = 500

Y_TRAIN_FILE = "y_train.csv"; Y_TEST_FILE = "y_test.csv"

N_FOLDS = 10
TUNING_FOLDS = 5
YRAND_FOLDS = 5
RANDOM_STATE = 42
N_YRAND_ITER = 20
SCORING = "r2"

SCATTER_PLOT_TRAIN_FILE = "predicted_vs_experimental_train.png"
SCATTER_PLOT_TEST_FILE  = "predicted_vs_experimental_test.png"
ABS_ERROR_PLOT_TRAIN_FILE = "absolute_error_by_model_train.png"
ABS_ERROR_PLOT_TEST_FILE  = "absolute_error_by_model_test.png"
METRICS_FILE = "model_evaluation_metrics.csv"
HYPERPARAM_FILE = "Table_S1_hyperparameters.csv"
BEST_MODEL_FILE = "best_model.pkl"
MODEL_COMPARISON_FILE = "model_comparison_bar_chart.png"
FEATURE_IMPORTANCE_FILE = "feature_importance_best_model.png"
WILLIAMS_PLOT_FILE = "williams_plot_applicability_domain.png"
YRANDOMIZATION_FILE = "y_randomization_test.png"


def load_data():
    X_train = pd.read_csv(X_TRAIN_FILE); X_test = pd.read_csv(X_TEST_FILE)
    y_train = pd.read_csv(Y_TRAIN_FILE).squeeze()
    y_test  = pd.read_csv(Y_TEST_FILE).squeeze()
    print(f"X_train: {X_train.shape}, X_test: {X_test.shape}")
    print(f"y_train: {y_train.shape}, y_test: {y_test.shape}")
    return X_train, X_test, y_train, y_test


def define_models_and_grids(random_state=42):
    return {
        "Random Forest": (
            RandomForestRegressor(random_state=random_state, n_jobs=1),
            {"n_estimators": [100, 200, 300],
             "max_depth": [None, 20],
             "min_samples_split": [2, 5],
             "max_features": ["sqrt", 0.3]},
        ),
        "XGBoost": (
            XGBRegressor(random_state=random_state, n_jobs=1, verbosity=0),
            {"n_estimators": [100, 200, 300],
             "learning_rate": [0.05, 0.1],
             "max_depth": [4, 6],
             "subsample": [0.8, 1.0]},
        ),
        "KNN": (
            KNeighborsRegressor(n_jobs=1),
            {"n_neighbors": [3, 5, 7, 9, 11],
             "weights": ["uniform", "distance"]},
        ),
        "Extra Trees (Random Tree)": (
            ExtraTreesRegressor(random_state=random_state, n_jobs=1),
            {"n_estimators": [100, 200, 300],
             "max_depth": [None, 20],
             "min_samples_split": [2, 5],
             "max_features": ["sqrt", 0.3]},
        ),
        "LightGBM": (
            LGBMRegressor(random_state=random_state, n_jobs=1, verbosity=-1),
            {"n_estimators": [100, 200, 300],
             "learning_rate": [0.05, 0.1],
             "num_leaves": [31, 63],
             "min_child_samples": [10, 20]},
        ),
        "Gradient Boosting": (
            GradientBoostingRegressor(random_state=random_state),
            {"n_estimators": [100, 200, 300],
             "learning_rate": [0.05, 0.1],
             "max_depth": [3, 5]},
        ),
        "Decision Tree": (
            DecisionTreeRegressor(random_state=random_state),
            {"max_depth": [None, 10, 20],
             "min_samples_split": [2, 10],
             "min_samples_leaf": [1, 5]},
        ),
    }


def get_fixed_params(estimator, grid):

    defaults = type(estimator)().get_params()
    skip = {"random_state", "n_jobs", "verbosity", "verbose", "silent", "missing"}
    fixed = {}
    for k, v in estimator.get_params().items():
        if k in grid or k in skip:
            continue
        d = defaults.get(k)
        try:
            same = bool(v == d)
        except Exception:
            same = True
        if not same:
            fixed[k] = v
    return fixed


def compute_metrics(y_true, y_pred, y_train_for_naive):
    r2 = r2_score(y_true, y_pred)
    mae = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    naive_pred = np.full_like(np.asarray(y_true, dtype=float),
                              fill_value=np.mean(y_train_for_naive), dtype=float)
    mae_naive = mean_absolute_error(y_true, naive_pred)
    mase = mae / mae_naive if mae_naive != 0 else np.nan
    return {"R2": r2, "MAE": mae, "MASE": mase, "RMSE": rmse}

def tune_and_evaluate(models_grids, X_train, X_test, y_train, y_test,
                      n_folds=10, random_state=42):
    tune_kfold = KFold(n_splits=TUNING_FOLDS, shuffle=True, random_state=random_state)
    kfold      = KFold(n_splits=n_folds,      shuffle=True, random_state=random_state)

    cv_results, test_results, hyper_rows = [], [], []
    train_predictions, test_predictions = {}, {}
    train_abs_errors, abs_errors, fitted_models = {}, {}, {}

    for name, (estimator, grid) in models_grids.items():
        n_comb = int(np.prod([len(v) for v in grid.values()]))
        print(f"\n=== {name} === grid search over {n_comb} combinations x {TUNING_FOLDS} folds")

        gs = GridSearchCV(estimator, grid, cv=tune_kfold, scoring=SCORING,
                          n_jobs=-1, refit=True, verbose=0)
        gs.fit(X_train, y_train)
        best = gs.best_estimator_
        print(f"  best params: {gs.best_params_}")
        print(f"  best CV {SCORING}: {gs.best_score_:.3f}")

        fixed = get_fixed_params(estimator, grid)
        hyper_rows.append({
            "Model": name,
            "Parameters searched": "; ".join(f"{k}: {v}" for k, v in grid.items()),
            "Fixed parameters": "; ".join(f"{k} = {v}" for k, v in fixed.items()) or "defaults",
            "Selected values": "; ".join(f"{k} = {v}" for k, v in gs.best_params_.items()),
            f"Best {TUNING_FOLDS}-fold CV {SCORING} (grid search)": round(gs.best_score_, 3),
        })

        cv_pred = cross_val_predict(clone(best), X_train, y_train, cv=kfold, n_jobs=-1)
        cv_m = compute_metrics(y_train, cv_pred, y_train)
        cv_m["Model"] = name; cv_m["Set"] = f"{n_folds}-fold CV (train)"
        cv_results.append(cv_m)

        train_pred = best.predict(X_train)
        train_predictions[name] = train_pred
        train_abs_errors[name] = np.abs(np.asarray(y_train) - train_pred)

        test_pred = best.predict(X_test)
        t_m = compute_metrics(y_test, test_pred, y_train)
        t_m["Model"] = name; t_m["Set"] = "Test set"
        test_results.append(t_m)

        test_predictions[name] = test_pred
        abs_errors[name] = np.abs(np.asarray(y_test) - test_pred)
        fitted_models[name] = best

        print(f"  CV   -> R2={cv_m['R2']:.3f}, MAE={cv_m['MAE']:.3f}, MASE={cv_m['MASE']:.3f}, RMSE={cv_m['RMSE']:.3f}")
        print(f"  Test -> R2={t_m['R2']:.3f}, MAE={t_m['MAE']:.3f}, MASE={t_m['MASE']:.3f}, RMSE={t_m['RMSE']:.3f}")

    metrics_df = pd.DataFrame(cv_results + test_results)[["Model", "Set", "R2", "MAE", "MASE", "RMSE"]]
    hyper_df = pd.DataFrame(hyper_rows)
    return (metrics_df, hyper_df, train_predictions, test_predictions,
            train_abs_errors, abs_errors, fitted_models)


def plot_predicted_vs_experimental(y_true, predictions_dict, plot_title_suffix="Test Set",
                                   save_path="predicted_vs_experimental.png"):
    n_models = len(predictions_dict); n_cols = 3
    n_rows = int(np.ceil(n_models / n_cols))
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(6*n_cols, 5*n_rows))
    axes = np.array(axes).flatten()
    y_min, y_max = y_true.min(), y_true.max(); pad = (y_max - y_min) * 0.05
    for i, (name, y_pred) in enumerate(predictions_dict.items()):
        ax = axes[i]
        ax.scatter(y_pred, y_true, alpha=0.9, edgecolor="black", linewidth=0.3, s=25)
        ax.plot([y_min-pad, y_max+pad], [y_min-pad, y_max+pad], 'r--', linewidth=1.5)
        ax.set_xlabel("Predicted pIC50", fontsize=17); ax.set_ylabel("Experimental pIC50", fontsize=17)
        ax.set_title(f"{name} ({plot_title_suffix})", fontsize=15)
        ax.tick_params(axis="both", labelsize=14); ax.grid(alpha=0.3)
    for j in range(n_models, len(axes)):
        axes[j].axis("off")
    plt.tight_layout(); plt.savefig(save_path, dpi=300, bbox_inches="tight"); plt.show()


def plot_absolute_error_by_model(abs_errors_dict, plot_title_suffix="Test Set",
                                 save_path="absolute_error_by_model.png"):
    names = list(abs_errors_dict.keys()); data = [abs_errors_dict[n] for n in names]
    plt.figure(figsize=(9, 7))
    plt.boxplot(data, vert=False, tick_labels=names, patch_artist=True,
                boxprops=dict(facecolor="steelblue", alpha=0.7),
                medianprops=dict(color="red", linewidth=2))
    plt.xlabel("Absolute Error", fontsize=17); plt.ylabel("Model", fontsize=17)
    plt.title(f"Absolute Error Distribution by Model ({plot_title_suffix})", fontsize=15)
    plt.grid(axis="x", alpha=0.3); plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches="tight"); plt.show()


def save_best_model(metrics_df, fitted_models, n_folds=N_FOLDS, save_path=BEST_MODEL_FILE):

    cv = metrics_df[metrics_df["Set"] == f"{n_folds}-fold CV (train)"]
    row = cv.loc[cv["R2"].idxmax()]
    best_name = row["Model"]; best = fitted_models[best_name]
    joblib.dump(best, save_path)
    test_row = metrics_df[(metrics_df.Model == best_name) & (metrics_df.Set == "Test set")].iloc[0]
    print(f"\nBest model (selected on {n_folds}-fold CV): {best_name}")
    print(f"  CV   -> R2={row['R2']:.3f}, MAE={row['MAE']:.3f}, MASE={row['MASE']:.3f}, RMSE={row['RMSE']:.3f}")
    print(f"  Test -> R2={test_row['R2']:.3f}, MAE={test_row['MAE']:.3f}, "
          f"MASE={test_row['MASE']:.3f}, RMSE={test_row['RMSE']:.3f}")
    return best_name, best


def plot_model_comparison(metrics_df, n_folds=N_FOLDS, save_path=MODEL_COMPARISON_FILE):
    cv_label = f"{n_folds}-fold CV (train)"
    models_list = metrics_df["Model"].unique()
    g = lambda m, s, c: metrics_df[(metrics_df.Model == m) & (metrics_df.Set == s)][c].values[0]
    cv_r2  = [g(m, cv_label, "R2")   for m in models_list]
    te_r2  = [g(m, "Test set", "R2") for m in models_list]
    cv_rm  = [g(m, cv_label, "RMSE") for m in models_list]
    te_rm  = [g(m, "Test set", "RMSE") for m in models_list]
    x = np.arange(len(models_list)); w = 0.35
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    for ax, (a, b, lab) in zip(axes, [(cv_r2, te_r2, "R2"), (cv_rm, te_rm, "RMSE")]):
        ax.bar(x - w/2, a, w, label=cv_label, color="#4C72B0")
        ax.bar(x + w/2, b, w, label="Test set", color="#DD8452")
        ax.set_xticks(x); ax.set_xticklabels(models_list, rotation=30, ha="right")
        ax.set_ylabel(lab); ax.set_title(f"Model Comparison: {lab}")
        ax.legend(); ax.grid(axis="y", alpha=0.3)
    plt.tight_layout(); plt.savefig(save_path, dpi=DPI); plt.show()


def plot_feature_importance(best_model, best_model_name, feature_names, top_n=20,
                            save_path=FEATURE_IMPORTANCE_FILE):
    if not hasattr(best_model, "feature_importances_"):
        print(f"'{best_model_name}' has no feature_importances_ - skipping"); return
    imp = pd.DataFrame({"Feature": feature_names,
                        "Importance": best_model.feature_importances_})
    imp = imp.sort_values("Importance", ascending=False).head(top_n)
    plt.figure(figsize=(9, max(6, top_n*0.35)))
    plt.barh(imp["Feature"][::-1], imp["Importance"][::-1], color="#55A868")
    plt.xlabel("Feature Importance"); plt.title(f"Top {top_n} Important Features - {best_model_name}")
    plt.tight_layout(); plt.savefig(save_path, dpi=DPI); plt.show()


def plot_williams_plot(X_train, X_test, y_train, y_test, best_model, best_model_name,
                       save_path=WILLIAMS_PLOT_FILE):
    Xtr = X_train.values; Xte = X_test.values
    n, p = Xtr.shape
    XtX_inv = np.linalg.pinv(Xtr.T @ Xtr)
    tr_lev = np.einsum("ij,jk,ik->i", Xtr, XtX_inv, Xtr)
    te_lev = np.einsum("ij,jk,ik->i", Xte, XtX_inv, Xte)

    cv_pred = cross_val_predict(clone(best_model), X_train, y_train,
                                cv=KFold(n_splits=N_FOLDS, shuffle=True,
                                         random_state=RANDOM_STATE), n_jobs=-1)
    tr_res = np.asarray(y_train) - cv_pred
    te_res = np.asarray(y_test)  - best_model.predict(X_test)

    s = np.std(te_res)
    tr_sr, te_sr = tr_res/s, te_res/s
    h_star = 3*(p+1)/n

    plt.figure(figsize=(8, 6))
    plt.scatter(tr_lev, tr_sr, alpha=0.5, s=25, color="#1B7A6E", label="Train")
    plt.scatter(te_lev, te_sr, alpha=0.6, s=25, color="#A0234A", label="Test")
    plt.axhline(3, color="black", linestyle="--", linewidth=1)
    plt.axhline(-3, color="black", linestyle="--", linewidth=1)
    plt.axvline(h_star, color="red", linestyle="--", linewidth=1.5, label=f"h* = {h_star:.3f}")
    plt.xlabel("Leverage (h)"); plt.ylabel("Standardized Residuals")
    plt.title(f"Applicability Domain (Williams Plot) - {best_model_name}")
    plt.legend(); plt.tight_layout(); plt.savefig(save_path, dpi=DPI); plt.show()

    n_tr_out = ((tr_lev > h_star) | (np.abs(tr_sr) > 3)).sum()
    n_te_out = ((te_lev > h_star) | (np.abs(te_sr) > 3)).sum()
    print(f"Training compounds outside AD: {n_tr_out} / {n}")
    print(f"Test compounds outside AD: {n_te_out} / {len(Xte)}")

def y_randomization_test(model_template, X_train, y_train, real_r2,
                         n_iterations=N_YRAND_ITER, random_state=42, cv_folds=YRAND_FOLDS,
                         save_path=YRANDOMIZATION_FILE, model_name=""):
    print(f"\nRunning Y-randomization test ({n_iterations} iterations, {cv_folds}-fold CV each)...")

    def _one(seed):
        rng = np.random.RandomState(seed)
        y_sh = rng.permutation(np.asarray(y_train))
        m = clone(model_template)
        if hasattr(m, "n_jobs"):
            m.set_params(n_jobs=1)
        kf = KFold(n_splits=cv_folds, shuffle=True, random_state=seed)
        y_pred = cross_val_predict(m, X_train, y_sh, cv=kf, n_jobs=1)
        return r2_score(y_sh, y_pred)

    seeds = np.random.RandomState(random_state).randint(0, 1_000_000, size=n_iterations)
    scores = np.array(Parallel(n_jobs=-1)(delayed(_one)(s) for s in seeds))

    plt.figure(figsize=(8, 6))
    plt.hist(scores, bins=20, color="steelblue", alpha=0.75, edgecolor="black",
             label="Y-randomized models")
    plt.axvline(real_r2, color="red", linestyle="--", linewidth=2.5,
                label=f"Real model (R$^2$ = {real_r2:.3f})")
    plt.axvline(0, color="grey", linestyle=":", linewidth=1.2)
    plt.xlabel("Cross-validated R$^2$"); plt.ylabel("Frequency")
    plt.title(f"Y-Randomization Test - {model_name}")
    plt.legend(loc="upper center")
    plt.tight_layout(); plt.savefig(save_path, dpi=DPI, bbox_inches="tight"); plt.show()

    print(f"Randomized models - mean R2: {scores.mean():.3f}, "
          f"max R2: {scores.max():.3f}, min R2: {scores.min():.3f}")
    if scores.max() < real_r2:
        print("PASS")
    else:
        print("WARNING")
    return scores


def main():
    X_train, X_test, y_train, y_test = load_data()
    models_grids = define_models_and_grids(random_state=RANDOM_STATE)

    (metrics_df, hyper_df, train_predictions, test_predictions,
     train_abs_errors, abs_errors, fitted_models) = tune_and_evaluate(
        models_grids, X_train, X_test, y_train, y_test,
        n_folds=N_FOLDS, random_state=RANDOM_STATE)

    print(metrics_df.round(3).to_string(index=False))
    metrics_df.to_csv(METRICS_FILE, index=False)


    print(hyper_df.to_string(index=False))
    hyper_df.to_csv(HYPERPARAM_FILE, index=False)

    plot_predicted_vs_experimental(y_train, train_predictions, "Training Set", SCATTER_PLOT_TRAIN_FILE)
    plot_predicted_vs_experimental(y_test,  test_predictions,  "Test Set",     SCATTER_PLOT_TEST_FILE)
    plot_absolute_error_by_model(train_abs_errors, "Training Set", ABS_ERROR_PLOT_TRAIN_FILE)
    plot_absolute_error_by_model(abs_errors,       "Test Set",     ABS_ERROR_PLOT_TEST_FILE)
    plot_model_comparison(metrics_df)

    best_name, best_model = save_best_model(metrics_df, fitted_models)
    plot_feature_importance(best_model, best_name, list(X_train.columns))
    plot_williams_plot(X_train, X_test, y_train, y_test, best_model, best_name)


    best_cv_r2 = metrics_df[(metrics_df.Model == best_name) &
                            (metrics_df.Set == f"{N_FOLDS}-fold CV (train)")]["R2"].values[0]
    y_randomization_test(clone(best_model), X_train, y_train,
                         real_r2=best_cv_r2, model_name=best_name)


if __name__ == "__main__":
    main()