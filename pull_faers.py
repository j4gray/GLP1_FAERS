"""
Pull FAERS quarterly ASCII files and build a report-level dataset of
tirzepatide vs. semaglutide primary-suspect reports.

Usage (from the folder containing this script):
    python pull_faers.py --skip-download          # reuse zips already in data/raw/

Steps:
  1. Download each quarter's ASCII zip from fis.fda.gov (cached in data/raw/).
  2. From each quarter, keep only reports whose primary suspect (role_cod == "PS")
     drug is tirzepatide or semaglutide
  3. Deduplicate across quarters (latest version of each caseid), drop deleted cases.
  4. Build one row per report with binary/categorical nodes -> data/analysis_dataset.csv
  5. Write a feasibility summary (counts, missingness, crude ROR) -> data/feasibility_summary.txt


Time variables:
  quarter      = FAERS file quarter of the LATEST case version kept by dedup
  init_quarter = quarter FDA first received the case (from init_fda_dt)
  year         = calendar year of init_fda_dt -- use this for temporal analyses
"""

import argparse
import io
import re
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

BASE_URL = "https://fis.fda.gov/content/Exports/faers_ascii_{yq}.zip"

# ---------------------------------------------------------------- definitions
TIRZ_TERMS = ["TIRZEPATIDE", "MOUNJARO", "ZEPBOUND"]
SEMA_TERMS = ["SEMAGLUTIDE", "OZEMPIC", "WEGOVY", "RYBELSUS"]
COMPOUNDED_PATTERN = r"COMPOUND"

BRAND_INDICATION = {  # brand-based indication proxy
    "MOUNJARO": "T2D", "OZEMPIC": "T2D", "RYBELSUS": "T2D",
    "ZEPBOUND": "obesity", "WEGOVY": "obesity",
}

# Outcomes list
OUTCOMES = {
    "nausea": ["Nausea"],
    "vomiting": ["Vomiting"],
    "diarrhea": ["Diarrhoea"],
    "constipation": ["Constipation"],
    "pancreatitis": ["Pancreatitis", "Pancreatitis acute"],
    "gallbladder": ["Cholelithiasis", "Cholecystitis", "Cholecystitis acute"],
    "gastroparesis": ["Gastroparesis", "Impaired gastric emptying"],
    "depression_suicidality": ["Depression", "Suicidal ideation",
                               "Suicide attempt", "Completed suicide"],
}

# Negative-control outcomes: events with no expected difference between the two drugs.
# Injection-site rash/pruritus are separate PTs ("Injection site rash") and are not included.
NEG_CONTROLS = {
    "rash_pruritus": ["Rash", "Rash pruritic", "Rash erythematous", "Rash macular",
                      "Rash papular", "Rash maculo-papular", "Pruritus",
                      "Pruritus generalised"],
}

# Report-composition flags: regular expressions matched against upper-case PTs.
REPORT_FLAGS = {
    "flag_med_error": (r"MEDICATION ERROR|WRONG |INCORRECT |EXTRA DOSE|UNDERDOSE|ACCIDENTAL"
                       r"|DOSE OMISSION|INAPPROPRIATE SCHEDULE|ADMINISTRATION ERROR"
                       r"|PRESCRIBING ERROR|DISPENSING ERROR|STORAGE ERROR|OFF LABEL USE"
                       r"|PRODUCT USE ISSUE|PRODUCT USE IN UNAPPROVED|INTENTIONAL PRODUCT"
                       r"|INTENTIONAL OVERDOSE|^OVERDOSE$|DRUG DOSE TITRATION NOT PERFORMED"),
    "flag_product_issue": (r"DEVICE|PRODUCT QUALITY|PRODUCT PACKAGING|PRODUCT CONTAMINATION"
                           r"|PRODUCT PHYSICAL|PRODUCT LEAKAGE|PRODUCT DELIVERY|PRODUCT SUPPLY"
                           r"|PRODUCT AVAILABILITY|COUNTERFEIT|NEEDLE ISSUE|SYRINGE ISSUE"
                           r"|PRODUCT COMMUNICATION|PRODUCT LABEL"),
    "flag_ineffective": (r"DRUG INEFFECTIVE|THERAPEUTIC RESPONSE DECREASED|THERAPEUTIC PRODUCT EFFECT"
                         r"|DRUG EFFECT LESS|DRUG EFFECT DECREASED|DRUG EFFECT INCOMPLETE"
                         r"|LACK OF EFFICACY|TREATMENT FAILURE|THERAPY NON-RESPONDER"),
    "flag_injection_site": r"^INJECTION SITE",
    "flag_weight_glucose": (r"^WEIGHT (?:DECREASED|INCREASED|FLUCTUATION|LOSS POOR|ABNORMAL)"
                            r"|^BLOOD GLUCOSE|GLYCOSYLATED HAEMOGLOBIN"),
}
NON_CLINICAL = ["flag_med_error", "flag_product_issue", "flag_ineffective"]

# Direction of dosing errors: exact preferred terms, upper case.
# Intentional overdose is left out (self-harm, not a dosing error).
DOSE_ERROR_FLAGS = {
    "err_overdose": ["EXTRA DOSE ADMINISTERED", "ACCIDENTAL OVERDOSE", "OVERDOSE",
                     "PRESCRIBED OVERDOSE"],
    "err_underdose_accidental": ["ACCIDENTAL UNDERDOSE", "UNDERDOSE", "PRESCRIBED UNDERDOSE"],
    "err_dose_omission": ["PRODUCT DOSE OMISSION ISSUE", "PRODUCT DOSE OMISSION IN ERROR",
                          "PRODUCT DOSE OMISSION"],
    "err_intentional_underdose": ["INTENTIONAL UNDERDOSE", "INTENTIONAL DOSE OMISSION"],
    "err_incorrect_dose": ["INCORRECT DOSE ADMINISTERED", "WRONG DOSE"],
    "err_titration_skipped": ["DRUG DOSE TITRATION NOT PERFORMED"],
    "no_adverse_event": ["NO ADVERSE EVENT"],
}

REPORTER_MAP = {"CN": "consumer", "MD": "hcp", "PH": "hcp", "OT": "hcp",
                "HP": "hcp", "LW": "lawyer"}

# rept_cod: EXP/5DAY/30DAY = manufacturer expedited (15-day) and follow-ups,
# PER = manufacturer periodic, DIR = sent directly to FDA (MedWatch)
REPT_MAP = {"EXP": "expedited", "5DAY": "expedited", "30DAY": "expedited",
            "PER": "periodic", "DIR": "direct"}

AGE_TO_YEARS = {"YR": 1.0, "DEC": 10.0, "MON": 1 / 12, "WK": 1 / 52,
                "DY": 1 / 365.25, "HR": 1 / 8766}
WT_TO_KG = {"KG": 1.0, "LBS": 0.453592, "LB": 0.453592, "GMS": 0.001, "G": 0.001}

TABLES = ["DEMO", "DRUG", "REAC", "INDI", "RPSR"]

# Categorical graph nodes
CATEGORICAL_NODES = {
    "indication": ["T2D", "obesity"],
    "sex": ["F", "M"],
    "age_band": ["<45", "45-64", "65+"],
    "reporter": ["consumer", "hcp", "lawyer"],
    "report_type": ["direct", "expedited", "periodic"],
    "region": ["US", "non-US"],
}
BINARY_NODES = ["drug", "conc_insulin"] + list(OUTCOMES)


# ---------------------------------------------------------------- helpers
def quarter_range(start: str, end: str):
    sy, sq = int(start[:4]), int(start[-1])
    ey, eq = int(end[:4]), int(end[-1])
    y, q = sy, sq
    while (y, q) <= (ey, eq):
        yield f"{y}q{q}"
        q += 1
        if q == 5:
            y, q = y + 1, 1


def download_quarter(yq: str, raw_dir: Path) -> Path:
    import requests
    dest = raw_dir / f"faers_ascii_{yq}.zip"
    if dest.exists() and dest.stat().st_size > 0:
        return dest
    # FDA is inconsistent about q/Q in file names
    for name in (yq, yq.upper(), yq.replace("q", "Q")):
        url = BASE_URL.format(yq=name)
        r = requests.get(url, stream=True, timeout=120)
        if r.status_code == 200:
            with open(dest, "wb") as f:
                for chunk in r.iter_content(1 << 20):
                    f.write(chunk)
            print(f"  downloaded {url}")
            return dest
    raise RuntimeError(f"Could not download quarter {yq} (tried q/Q variants)")


def read_table(zf: zipfile.ZipFile, table: str) -> pd.DataFrame:
    """Read one $-delimited table (e.g. DEMO) from a quarterly zip."""
    pat = re.compile(rf"(^|/){table}\d{{2}}Q\d\.TXT$", re.IGNORECASE)
    names = [n for n in zf.namelist() if pat.search(n)]
    if not names:
        raise FileNotFoundError(f"{table} not found in zip")
    with zf.open(names[0]) as fh:
        df = pd.read_csv(io.TextIOWrapper(fh, encoding="latin-1"), sep="$",
                         dtype=str, quoting=3, on_bad_lines="warn",
                         index_col=False)
    df.columns = [c.strip().lower() for c in df.columns]
    return df.loc[:, ~df.columns.str.startswith("unnamed")]


def read_deleted_caseids(zf: zipfile.ZipFile) -> set:
    ids = set()
    for n in zf.namelist():
        if "delete" in n.lower() and n.lower().endswith(".txt"):
            with zf.open(n) as fh:
                for line in io.TextIOWrapper(fh, encoding="latin-1"):
                    tok = line.strip().split("$")[0]
                    if tok.isdigit():
                        ids.add(tok)
    return ids


def classify_drug(row) -> str | None:
    text = f"{row.get('drugname', '')} {row.get('prod_ai', '')}".upper()
    if re.search(COMPOUNDED_PATTERN, text):
        return None
    if any(t in text for t in TIRZ_TERMS):
        return "tirzepatide"
    if any(t in text for t in SEMA_TERMS):
        return "semaglutide"
    return None


def brand_of(drugname: str) -> str | None:
    s = str(drugname).upper()
    for b in BRAND_INDICATION:
        if b in s:
            return b
    return None


def clean_code(s: pd.Series) -> pd.Series:
    return s.astype("string").str.strip().str.upper()

def report_terms(sub: dict, keep: set) -> pd.DataFrame:
    """Distinct (primaryid, upper-case PT) pairs for the reports kept by dedup."""
    reac = sub["REAC"][sub["REAC"]["primaryid"].isin(keep)].copy()
    reac["pt_u"] = reac["pt"].astype("string").str.strip().str.upper()
    return reac.dropna(subset=["pt_u"]).drop_duplicates(["primaryid", "pt_u"])[["primaryid", "pt_u"]]


# ---------------------------------------------------------------- step 2
def extract_quarter(zip_path: Path, yq: str) -> dict:
    with zipfile.ZipFile(zip_path) as zf:
        drug = read_table(zf, "DRUG")
        drug["role_cod"] = drug["role_cod"].str.strip().str.upper()
        ps = drug[drug["role_cod"] == "PS"].copy()
        ps["glp1"] = ps.apply(classify_drug, axis=1)
        ps = ps[ps["glp1"].notna()]
        ids = set(ps["primaryid"])

        out = {"PS": ps}
        out["DRUG"] = drug[drug["primaryid"].isin(ids)]
        for t in ["DEMO", "REAC", "INDI", "RPSR"]:
            df = read_table(zf, t)
            out[t] = df[df["primaryid"].isin(ids)]
        out["DELETED"] = read_deleted_caseids(zf)
    for k, v in out.items():
        if isinstance(v, pd.DataFrame):
            v.insert(0, "quarter", yq)
    print(f"  {yq}: {len(ids):,} GLP-1 primary-suspect reports")
    return out


# ---------------------------------------------------------------- step 3-4
def build_dataset(sub: dict, deleted: set) -> pd.DataFrame:
    demo = sub["DEMO"].copy()
    # columns that may be absent in some quarterly layouts
    for c in ["init_fda_dt", "rept_cod", "occr_country"]:
        if c not in demo.columns:
            demo[c] = pd.NA
    # dedup: latest version of each case (max fda_dt, then max primaryid)
    demo["fda_dt_n"] = pd.to_numeric(demo["fda_dt"], errors="coerce")
    demo["pid_n"] = pd.to_numeric(demo["primaryid"], errors="coerce")
    demo = (demo.sort_values(["caseid", "fda_dt_n", "pid_n"])
                .drop_duplicates("caseid", keep="last"))
    demo = demo[~demo["caseid"].isin(deleted)]
    keep = set(demo["primaryid"])

    ps = sub["PS"][sub["PS"]["primaryid"].isin(keep)].copy()
    # sort drug_seq numerically ("2" before "10"); keep the string for the INDI merge
    ps["drug_seq_n"] = pd.to_numeric(ps["drug_seq"], errors="coerce")
    ps = ps.sort_values("drug_seq_n").drop_duplicates("primaryid")
    df = demo[["primaryid", "caseid", "quarter", "init_fda_dt", "rept_cod",
               "occr_country", "age", "age_cod", "sex", "wt", "wt_cod",
               "occp_cod"]].merge(
        ps[["primaryid", "glp1", "drugname", "drug_seq"]], on="primaryid")

    # time: date FDA first received the case (not the latest follow-up)
    init = pd.to_datetime(df["init_fda_dt"].astype("string").str.strip().str[:8],
                          format="%Y%m%d", errors="coerce")
    file_year = df["quarter"].str[:4].astype(int)
    df["init_quarter"] = init.dt.to_period("Q").astype("string").str.lower()
    df["year"] = init.dt.year.astype("Int64").fillna(file_year).astype(int)

    # report type and region
    df["report_type"] = clean_code(df["rept_cod"]).map(REPT_MAP)
    country = clean_code(df["occr_country"]).fillna("")
    df["region"] = pd.Series(np.where(country == "", None,
                                      np.where(country == "US", "US", "non-US")),
                             index=df.index, dtype="object")

    # exposure
    df["drug"] = (df["glp1"] == "tirzepatide").astype(int)

    # indication: brand first, then INDI table for the PS drug
    df["brand"] = df["drugname"].map(brand_of)
    df["indication_brand"] = df["brand"].map(BRAND_INDICATION)
    indi = sub["INDI"].merge(df[["primaryid", "drug_seq"]],
                             left_on=["primaryid", "indi_drug_seq"],
                             right_on=["primaryid", "drug_seq"])
    def indi_class(pt):
        s = str(pt).upper()
        if "DIABETES" in s:
            return "T2D"
        if any(k in s for k in ["OBESITY", "WEIGHT", "OVERWEIGHT", "BODY MASS"]):
            return "obesity"
        return None
    indi["ind"] = indi["indi_pt"].map(indi_class)
    indi = indi.dropna(subset=["ind"]).drop_duplicates("primaryid")
    df = df.merge(indi[["primaryid", "ind"]].rename(columns={"ind": "indication_field"}),
                  on="primaryid", how="left")
    df["indication"] = df["indication_brand"].fillna(df["indication_field"])

    # demographics
    sex = clean_code(df["sex"])
    df["sex"] = sex.where(sex.isin(["M", "F"]))
    age = (pd.to_numeric(df["age"], errors="coerce")
           * clean_code(df["age_cod"]).map(AGE_TO_YEARS))
    df["age_years"] = age.where((age >= 0) & (age < 110))
    df["age_band"] = pd.cut(df["age_years"], [0, 45, 65, 110], right=False,
                            labels=["<45", "45-64", "65+"])
    wt = pd.to_numeric(df["wt"], errors="coerce") * clean_code(df["wt_cod"]).map(WT_TO_KG)
    df["weight_kg"] = wt.where((wt > 20) & (wt < 400))
    df["weight_band"] = pd.cut(df["weight_kg"], [0, 90, 120, 400], right=False,
                               labels=["<90", "90-119", "120+"])
    df["reporter"] = clean_code(df["occp_cod"]).map(REPORTER_MAP)

    # concomitant meds (any non-PS role)
    d = sub["DRUG"][sub["DRUG"]["primaryid"].isin(keep)].copy()
    d = d[d["role_cod"].str.strip().str.upper() != "PS"]
    txt = (d["drugname"].fillna("") + " " + d["prod_ai"].fillna("")).str.upper()
    df["conc_insulin"] = df["primaryid"].isin(d.loc[txt.str.contains("INSULIN"), "primaryid"]).astype(int)
    df["conc_metformin"] = df["primaryid"].isin(d.loc[txt.str.contains("METFORMIN"), "primaryid"]).astype(int)

    # outcomes and negative controls
    reac = report_terms(sub, keep)
    for name, pts in {**OUTCOMES, **NEG_CONTROLS}.items():
        hit = reac.loc[reac["pt_u"].isin([p.upper() for p in pts]), "primaryid"]
        df[name] = df["primaryid"].isin(hit).astype(int)
    
    # report-composition flags
    for name, pat in REPORT_FLAGS.items():
        hit = reac.loc[reac["pt_u"].str.contains(pat, regex=True, na=False), "primaryid"]
        df[name] = df["primaryid"].isin(hit).astype(int)
    df["flag_non_clinical"] = df[NON_CLINICAL].max(axis=1).astype(int)
    
    # direction of dosing errors
    for name, pts in DOSE_ERROR_FLAGS.items():
        hit = reac.loc[reac["pt_u"].isin(pts), "primaryid"]
        df[name] = df["primaryid"].isin(hit).astype(int)
    
    # number of terms on the report, overall and outside the outcome definitions
    outcome_pts = {p.upper() for pts in OUTCOMES.values() for p in pts}
    df["n_pt"] = df["primaryid"].map(reac.groupby("primaryid").size()).fillna(0).astype(int)
    other = reac[~reac["pt_u"].isin(outcome_pts)]
    df["n_pt_other"] = df["primaryid"].map(other.groupby("primaryid").size()).fillna(0).astype(int)

    cols = (["primaryid", "caseid", "quarter", "init_quarter", "year",
                 "glp1", "brand", "drug",
                 "indication", "indication_brand", "indication_field",
                 "sex", "age_years", "age_band", "weight_kg", "weight_band",
                 "reporter", "report_type", "region", "occr_country",
                 "conc_insulin", "conc_metformin"] + list(OUTCOMES) + list(NEG_CONTROLS)
                + list(REPORT_FLAGS) + ["flag_non_clinical", "n_pt", "n_pt_other"]
                + list(DOSE_ERROR_FLAGS))
    
    return df[cols].reset_index(drop=True)


# ---------------------------------------------------------------- step 5
def pt_counts(sub: dict, df: pd.DataFrame) -> pd.DataFrame:
    """Number of reports mentioning each preferred term, by drug and brand."""
    reac = report_terms(sub, set(df["primaryid"]))
    reac = reac.merge(df[["primaryid", "glp1", "brand", "init_quarter"]], on="primaryid")
    reac["brand"] = reac["brand"].fillna("none")
    reac["init_quarter"] = reac["init_quarter"].fillna("missing")
    return (reac.groupby(["pt_u", "glp1", "brand", "init_quarter"]).size()
                .rename("n_reports").reset_index().rename(columns={"pt_u": "pt"}))

def crude_ror(df, outcome):
    a = ((df.drug == 1) & (df[outcome] == 1)).sum()
    b = ((df.drug == 1) & (df[outcome] == 0)).sum()
    c = ((df.drug == 0) & (df[outcome] == 1)).sum()
    d = ((df.drug == 0) & (df[outcome] == 0)).sum()
    if min(a, b, c, d) == 0:
        return a, c, np.nan, np.nan, np.nan
    ror = (a * d) / (b * c)
    se = np.sqrt(1 / a + 1 / b + 1 / c + 1 / d)
    return a, c, ror, np.exp(np.log(ror) - 1.96 * se), np.exp(np.log(ror) + 1.96 * se)


def feasibility_summary(df: pd.DataFrame) -> str:
    L = []
    L.append(f"Reports after dedup: {len(df):,}")
    L.append(df["glp1"].value_counts().to_string())
    L.append("\nReports by brand:\n" + df["brand"].value_counts(dropna=False).to_string())
    L.append("\nReports by initial-receipt quarter and drug:\n" +
             pd.crosstab(df["init_quarter"].fillna("missing"), df["glp1"]).to_string())
    L.append("\nReports by year (initial receipt) and drug:\n" +
             pd.crosstab(df["year"], df["glp1"]).to_string())
    L.append("\nReports by file quarter (latest version) and drug:\n" +
             pd.crosstab(df["quarter"], df["glp1"]).to_string())
    L.append("\nMissingness (% missing):")
    for c in ["indication", "indication_field", "sex", "age_band",
              "weight_band", "reporter", "report_type", "region", "init_quarter"]:
        L.append(f"  {c:18s} {df[c].isna().mean() * 100:5.1f}%")
    for c in ["indication", "reporter", "report_type", "region"]:
        L.append(f"\n{c} x drug:\n" +
                 pd.crosstab(df[c].fillna("missing"), df["glp1"]).to_string())
    L.append("\nComplete cases (all covariates incl. weight): "
             f"{df[['indication','sex','age_band','weight_band','reporter']].notna().all(axis=1).sum():,}")
    L.append("Complete cases (excluding weight): "
             f"{df[['indication','sex','age_band','reporter']].notna().all(axis=1).sum():,}")
    L.append("\nReport-composition flags (% of each drug's reports):")
    flags = list(REPORT_FLAGS) + ["flag_non_clinical"]
    L.append((df.groupby("glp1")[flags].mean().T * 100).round(1).to_string())
    L.append("\nDosing-error flags (number of reports):")
    L.append(df.groupby("glp1")[list(DOSE_ERROR_FLAGS)].sum().T.to_string())
    both = ((df["err_overdose"] == 1) & (df["err_underdose_accidental"] == 1)).sum()
    only = ((df["err_overdose"] == 1) ^ (df["err_underdose_accidental"] == 1)).sum()
    L.append(f"  overdose-type XOR accidental-underdose-type (dosing-error analysis set): {only:,}"
             f"  (both on the same report, excluded: {both:,})")
    L.append("\nMedian number of preferred terms per report:\n" +
             df.groupby("glp1")[["n_pt", "n_pt_other"]].median().to_string())
    L.append("\nOutcome counts and crude ROR (tirzepatide vs semaglutide):")
    L.append(f"  {'outcome':24s}{'n_tirz':>8s}{'n_sema':>8s}{'ROR':>8s}  95% CI")
    for o in list(OUTCOMES) + list(NEG_CONTROLS):
        a, c, r, lo, hi = crude_ror(df, o)
        L.append(f"  {o:24s}{a:8d}{c:8d}{r:8.2f}  ({lo:.2f}, {hi:.2f})")
    return "\n".join(L)


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", default="2022Q2")
    ap.add_argument("--end", default="2026Q3")
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--skip-download", action="store_true",
                    help="use zips already in data/raw")
    args = ap.parse_args()

    data = Path(args.data_dir)

    raw = data / "raw"
    raw.mkdir(parents=True, exist_ok=True)

    parts = {k: [] for k in ["PS"] + TABLES}
    deleted = set()
    for yq in quarter_range(args.start.lower(), args.end.lower()):
        print(f"Quarter {yq}")
        zp = raw / f"faers_ascii_{yq}.zip"
        if args.skip_download:
            # match manually downloaded files regardless of q/Q capitalization
            hits = [p for p in raw.glob("*.zip") if p.name.lower() == zp.name]
            if not hits:
                sys.exit(f"Missing {zp.name} in {raw}/ -- download it first")
            zp = hits[0]
        else:
            zp = download_quarter(yq, raw)
        out = extract_quarter(zp, yq)
        deleted |= out.pop("DELETED")
        for k, v in out.items():
            parts[k].append(v)

    sub = {k: pd.concat(v, ignore_index=True) for k, v in parts.items()}

    df = build_dataset(sub, deleted)
    df.to_csv(data / f"analysis_dataset.csv", index=False)
    pt_counts(sub, df).to_csv(data / f"pt_counts.csv", index=False)

    summary = feasibility_summary(df)
    (data / f"feasibility_summary.txt").write_text(summary)
    print("\n" + summary)


if __name__ == "__main__":
    sys.exit(main())
