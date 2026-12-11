from pathlib import Path
import pandas as pd

BASE_DIR = Path("D:/mini project of aryan/Annual_Solar_Value_by_plant_and_county (2).xlsx").resolve().parent             # folder this script is saved in
DATA_FILE = BASE_DIR / "Annual_Solar_Value_by_plant_and_county (2).xlsx"       # workbook sits next to the script
OUT = BASE_DIR / "results" / "descriptive_statistics"  # CSVs are saved here
OUT.mkdir(parents=True, exist_ok=True)

pd.set_option("display.width", 200)
pd.set_option("display.max_columns", 50)

sheets = pd.read_excel(DATA_FILE, sheet_name=None)

def inspect(name, df, key_cols):
    print(f"\n{'=' * 20} {name} {'=' * 20}")
    print("Shape (rows, cols):", df.shape)
    print("\nData types:\n", df.dtypes)
    print("\nFirst 5 rows:\n", df.head())
    print("\nLast 5 rows:\n", df.tail())
    pd.concat([df.head(5), df.tail(5)]).to_csv(OUT / f"{name}_head_tail.csv", index=False, encoding="utf-8-sig")  # NEW

    desc = df.describe().T
    print("\nNumeric summary:\n", desc)
    desc.to_csv(OUT / f"{name}_summary_statistics.csv", encoding="utf-8-sig")

    miss = pd.DataFrame({"missing": df.isna().sum(),
                         "pct": (df.isna().mean() * 100).round(3)})
    print("\nMissing values:\n", miss)
    miss.to_csv(OUT / f"{name}_missing_values.csv", encoding="utf-8-sig")

    types_unique = pd.DataFrame({"dtype": df.dtypes.astype(str), "unique_values": df.nunique()})  # NEW
    print("\nUnique values per column:\n", df.nunique())
    types_unique.to_csv(OUT / f"{name}_types_and_unique.csv", encoding="utf-8-sig")                # NEW

    print("\nFull-row duplicates:", df.duplicated().sum())
    print("Duplicate key rows", key_cols, ":", df.duplicated(key_cols).sum())

    for col in df.select_dtypes(exclude="number").columns:
        vc = df[col].value_counts()
        print(f"\n{col} value counts:\n", vc)
        vc.to_csv(OUT / f"{name}_counts_{col}.csv", encoding="utf-8-sig")                          # NEW

    print("\nYears present:", sorted(df["Year"].unique()))
    rows_year = df["Year"].value_counts().sort_index()
    print("Rows per year:\n", rows_year)
    rows_year.to_csv(OUT / f"{name}_rows_per_year.csv", encoding="utf-8-sig")                      # NEW

    gap = (df["Total_Value_MWh"] - df["Energy_Value_MWh"] - df["Cap_Value_MWh"]).abs()
    print("\nMax |Total - Energy - Cap| (rows with Cap present):", gap.max())

inspect("UPV", sheets["UPV"], ["EIA_Plant_ID", "Year"])
inspect("DPV", sheets["DPV"], ["County_FIPS", "Year", "Sector"])

for name in ["UPV", "DPV"]:
    d = sheets[name]
    by_ba = d[d["Cap_Value_MWh"].isna()]["BA"].value_counts()
    print(f"\n{name}: rows missing Cap_Value_MWh, by BA")
    print(by_ba)
    by_ba.to_csv(OUT / f"{name}_cap_missing_by_BA.csv", encoding="utf-8-sig")                      # NEW