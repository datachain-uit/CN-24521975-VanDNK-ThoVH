import numpy as np
import pandas as pd

from paths import DATA_DIR, OUT_DIR
from modality_utils import *

HORIZON = 36
MRI_WINDOW = 90

# ============================================================
# 1. PATHS
# ============================================================
COH_DIR = OUT_DIR / "mci_cohort_results"
COHORT_PATH = COH_DIR / "mci_cohort_baseline.csv"
DETAIL_PATH = COH_DIR / "mci_horizon_classification_detail.csv"
ADSL_PATH = DATA_DIR / "ADSL.csv"
MRI_PATH = DATA_DIR / "UCSFFSX7.csv"

OUTPUT_DIR = OUT_DIR / "modality_availability_output"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# ============================================================
# 2. LOAD MCI BASELINE COHORT
# ============================================================
print("=" * 60)
print("2. LOAD MCI BASELINE COHORT")
print("=" * 60)

cohort = pd.read_csv(COHORT_PATH, low_memory=False,
                     dtype={"RID": str, "RID_KEY": str})
print("Shape cohort:", cohort.shape)

if "RID_KEY" in cohort.columns:
    cohort["RID_KEY"] = make_rid_key(cohort["RID_KEY"])
elif "RID" in cohort.columns:
    cohort["RID_KEY"] = make_rid_key(cohort["RID"])
else:
    raise ValueError("Cohort không có RID_KEY hoặc RID.")

check_required_columns(cohort, ["RID_KEY", "ORIGPROT", "BASELINE_DATE"], "Cohort")
cohort["ORIGPROT"] = clean_string(cohort["ORIGPROT"])
cohort["BASELINE_DATE"] = pd.to_datetime(cohort["BASELINE_DATE"], errors="coerce")
cohort = cohort.dropna(subset=["RID_KEY"]).copy()
cohort = cohort[cohort["ORIGPROT"].str.upper() != "TEAM"].copy()

if cohort["RID_KEY"].duplicated().any():
    dup = cohort.loc[cohort["RID_KEY"].duplicated(keep=False), "RID_KEY"].unique()[:20].tolist()
    raise ValueError(f"Cohort có RID trùng: {dup}")

n_no_date = int(cohort["BASELINE_DATE"].isna().sum())
if n_no_date:
    print(f"CẢNH BÁO: {n_no_date} người không có BASELINE_DATE (sẽ không khớp được MRI)")

print("Số RID trong cohort:", cohort["RID_KEY"].nunique())
print(cohort["ORIGPROT"].value_counts(dropna=False))

# ============================================================
# 3. LOAD ADSL + KIỂM TRA KHỚP VỚI DXSUM (O14)
# ============================================================
print("\n" + "=" * 60)
print("3. LOAD ADSL + ADSL ALIGNMENT")
print("=" * 60)

adsl = pd.read_csv(ADSL_PATH, low_memory=False, dtype={"SUBJID": str})
print("Shape ADSL:", adsl.shape)
check_required_columns(adsl, ["SUBJID", "ORIGPROT"], "ADSL")

adsl = adsl[adsl["ORIGPROT"].astype("string").str.upper() != "TEAM"].copy()
adsl["RID_KEY"] = make_rid_key(adsl["SUBJID"])
adsl["ORIGPROT"] = clean_string(adsl["ORIGPROT"])
adsl = adsl.dropna(subset=["RID_KEY"]).copy()

# Sửa nhánh báo trùng (Mục 7.4)
dup = adsl["RID_KEY"].duplicated(keep=False)
if dup.any():
    ids = adsl.loc[dup, "RID_KEY"].unique()[:20].tolist()
    raise ValueError(f"ADSL có SUBJID trùng: {ids}")

# RID của cohort không có trong ADSL (chỉ lưu trên máy)
unmatched_adsl = cohort.loc[~cohort["RID_KEY"].isin(adsl["RID_KEY"]),
                            ["RID_KEY", "ORIGPROT"]]
unmatched_adsl.to_csv(OUTPUT_DIR / "unmatched_adsl.csv", index=False, encoding="utf-8-sig")
print("Số RID không nối được ADSL:", len(unmatched_adsl))

# adsl_alignment chạy trên ADSL đầy đủ (trước khi giữ cột cần thiết).
# Chỉ truyền RID_KEY, DX, ENRLDT để DX của ADSL không bị đổi tên nếu cohort
# cũng có cột DX.
check_required_columns(adsl, ["DX", "ENRLDT"], "ADSL")
align = adsl_alignment(cohort, adsl[["RID_KEY", "DX", "ENRLDT"]])

# Lưu các bảng đếm cho data card (số liệu tổng hợp)
pd.crosstab(align["ORIGPROT"], align["DX"], dropna=False).to_csv(
    OUTPUT_DIR / "adsl_dx_by_phase.csv", encoding="utf-8-sig")
gap = (pd.to_datetime(align["ENRLDT"], errors="coerce")
       - align["BASELINE_DATE"]).dt.days
gap.groupby(align["ORIGPROT"]).describe(
    percentiles=[.05, .5, .95]).round(0).to_csv(OUTPUT_DIR / "adsl_enrldt_gap_days.csv", encoding="utf-8-sig")
n_off = int(((align["DX"].astype("string").str.upper() != "MCI") | (gap.abs() > 90)).sum())
print(f"Người có DX ADSL khác MCI hoặc lệch ENRLDT > 90 ngày: {n_off} "
      "(báo cáo riêng, chưa loại)")

# ---- QĐ34: cờ lệch ENRLDT quá 90 ngày (thiếu ENRLDT -> False) ----
align["ENRLDT_LECH_90"] = gap.abs().gt(90)
align["THIEU_ENRLDT"] = gap.isna()

# ============================================================
# 4. BIẾN BASELINE TỪ ADSL (QĐ25)
# ============================================================
print("\n" + "=" * 60)
print("4. ADSL FEATURES (CORE)")
print("=" * 60)

# APOE4: số alen ε4 từ kiểu gen ("ε3/ε4" -> 1). Kiểm tra định dạng APOE.
check_required_columns(adsl, ["APOE"], "ADSL")
print("Mẫu giá trị APOE:", adsl["APOE"].dropna().astype(str).unique()[:6].tolist())
adsl["APOE4"] = adsl["APOE"].astype("string").str.count("4")

adsl_vars = [c for g, cols in CORE.items() if g != "mri" for c in cols]
check_required_columns(adsl, [c for c in adsl_vars if c != "APOE4"], "ADSL (nhóm lõi)")
adsl_keep = ["RID_KEY", "ORIGPROT"] + list(dict.fromkeys(adsl_vars))
adsl = adsl[adsl_keep].copy()

# ============================================================
# 5. MRI BASELINE: KHỚP THEO CỬA SỔ NGÀY (R5, QĐ24)
# ============================================================
print("\n" + "=" * 60)
print("5. MRI BASELINE (UCSFFSX7)")
print("=" * 60)

mri = pd.read_csv(MRI_PATH, dtype=str)
print("Shape UCSFFSX7:", mri.shape)
check_required_columns(
    mri, ["RID", "IMAGEUID", "EXAMDATE", "OVERALLQC", "FIELD_STRENGTH",
          "STATUS", "VISCODE2"] + list(ROI), "UCSFFSX7")
mri["RID_KEY"] = make_rid_key(mri["RID"])

matched = match_baseline_mri(cohort, mri, window=MRI_WINDOW)
print("Số RID khớp được MRI baseline:", matched["RID_KEY"].nunique())

# Chẩn đoán: ảnh 'Hippocampus Only' có ICV không?
hip_only = matched["OVERALLQC"].astype("string").str.upper().eq("HIPPOCAMPUS ONLY")
print("Ảnh Hippocampus Only:", int(hip_only.sum()),
      "| trong đó thiếu MRI_ICV:", int((hip_only & matched["MRI_ICV"].isna()).sum()))
print("Ảnh có HIPPO đủ nhưng thiếu MRI_ICV (sẽ bị tính là 'thiếu' ở nhóm mri):",
      int((matched["MRI_HIPPO_L"].notna() & matched["MRI_HIPPO_R"].notna()
           & matched["MRI_ICV"].isna()).sum()))

matched.to_csv(OUTPUT_DIR / "mri_baseline_records.csv", index=False, encoding="utf-8-sig")  # chỉ trên máy

feats = adsl.merge(matched, on="RID_KEY", how="left", validate="one_to_one")

# ---- QĐ29/QĐ33: cờ nghi lỗi phân đoạn; ảnh bị cờ coi là thiếu MRI ở phân tích chính ----
da_chot = bool(MRI_FLAG_LIMITS)
limits = MRI_FLAG_LIMITS if da_chot else mri_flag_limits(feats)
flag_cu = flag_mri_outliers(feats)["MRI_NGHI_LOI"]  # cách cũ, chỉ để đối chiếu
feats = flag_mri_fixed(feats, limits)
flag_khop = bool(flag_cu.equals(feats["MRI_NGHI_LOI"]))
print("\nẢnh nghi lỗi phân đoạn theo giai đoạn (toàn bộ ADSL, chỉ người có MRI ghép):")
print(pd.crosstab(feats["ORIGPROT"], feats["MRI_NGHI_LOI"]))
pd.crosstab(feats["ORIGPROT"], feats["MRI_NGHI_LOI"]).to_csv(
    OUTPUT_DIR / "mri_outlier_flags_by_phase.csv", encoding="utf-8-sig")
mri_cols = [c for c in feats.columns if c.startswith("MRI_") and c != "MRI_NGHI_LOI"]
feats_main = feats.copy()
feats_main.loc[feats_main["MRI_NGHI_LOI"], mri_cols] = np.nan  # phân tích chính

# ============================================================
# 6. BẢNG BASELINE ĐẦY ĐỦ (chỉ trên máy)
# ============================================================
overlap = [c for c in feats.columns
           if c in cohort.columns and c not in ("RID_KEY", "ORIGPROT")]  # Y16: giữ ORIGPROT
bl = cohort.drop(columns=overlap, errors="ignore").merge(
    feats.drop(columns="ORIGPROT"), on="RID_KEY", how="left", validate="one_to_one")
bl = bl.merge(align[["RID_KEY", "ENRLDT_LECH_90"]],  # QĐ34
              on="RID_KEY", how="left", validate="one_to_one")
check_required_columns(bl, ["RID_KEY", "ORIGPROT"], "Baseline")  # Y16
bl.to_csv(OUTPUT_DIR / "mci_baseline_with_modalities.csv", index=False, encoding="utf-8-sig")
print("\nShape bảng baseline:", bl.shape)

# ============================================================
# 7. COHORT PHÂN TÍCH Ở H = 36 (QĐ26, QĐ27)
# ============================================================
print("\n" + "=" * 60)
print(f"7. COHORT PHÂN TÍCH H = {HORIZON}")
print("=" * 60)

res = pd.read_csv(DETAIL_PATH, dtype={"RID": str})
res36 = res[res["Horizon_months"] == HORIZON].rename(columns={"RID": "RID_KEY"}).copy()
res36["RID_KEY"] = make_rid_key(res36["RID_KEY"])

flow = flow_table(res36, feats_main)
print(flow)
flow.to_csv(OUTPUT_DIR / "flow_table.csv", encoding="utf-8-sig")

lab = res36[res36["Outcome"].isin(["pMCI", "sMCI"])]
lab = lab.merge(feats_main.drop(columns="ORIGPROT"), on="RID_KEY", how="left")
lab = lab.merge(align[["RID_KEY", "ENRLDT_LECH_90", "THIEU_ENRLDT"]],  # QĐ34
                on="RID_KEY", how="left", validate="one_to_one")
lab["SPLIT"] = np.where(lab["ORIGPROT"].eq("ADNI1"), "train", "test")
print("\nSố người có nhãn:", len(lab))
print(lab["SPLIT"].value_counts())

# 7.1 Mức sẵn có theo nhóm lõi (theo giai đoạn và theo train/test)
def availability_table(df, by):
    f = group_flags(df)
    f[by] = df[by].values
    out = f.groupby(by).mean().round(3)
    out["n"] = f.groupby(by).size()
    return out

avail_phase = availability_table(lab, "ORIGPROT")
avail_split = availability_table(lab, "SPLIT")
print("\nMức sẵn có theo giai đoạn:\n", avail_phase)
print("\nMức sẵn có theo train/test:\n", avail_split)
avail_phase.to_csv(OUTPUT_DIR / "availability_by_phase.csv", encoding="utf-8-sig")
avail_split.to_csv(OUTPUT_DIR / "availability_by_split.csv", encoding="utf-8-sig")

# 7.2 Mức sẵn có theo từng biến (nhóm mri gồm đủ 7 ROI)
var_groups = dict(CORE)
var_groups["mri"] = ["MRI_" + v for v in ROI.values()]

def per_variable_availability(df, by, groups):
    rows = []
    for g, cols in groups.items():
        for c in cols:
            for key, sub in df.groupby(by):
                n, a = len(sub), int(sub[c].notna().sum())
                rows.append({by: key, "Group": g, "Variable": c, "N": n,
                             "N_available": a, "N_missing": n - a,
                             "Availability_percent": round(a / n * 100, 2)})
    return pd.DataFrame(rows)

per_variable_availability(lab, "ORIGPROT", var_groups).to_csv(
    OUTPUT_DIR / "per_variable_availability_by_phase.csv", index=False, encoding="utf-8-sig")
per_variable_availability(lab, "SPLIT", var_groups).to_csv(
    OUTPUT_DIR / "per_variable_availability_by_split.csv", index=False, encoding="utf-8-sig")

# 7.3 Mẫu khuyết dạng cột (không mất số 0 đầu)
pat_phase = pattern_table(lab)
pat_split = pattern_table(lab, by="SPLIT")
print("\nMẫu khuyết theo giai đoạn:\n", pat_phase)
pat_phase.to_csv(OUTPUT_DIR / "missing_patterns_by_phase.csv", index=False, encoding="utf-8-sig")
pat_split.to_csv(OUTPUT_DIR / "missing_patterns_by_split.csv", index=False, encoding="utf-8-sig")

# 7.4 Bảng MRI của QĐ24 (cohort đầy đủ và cohort phân tích)
cohort_lab = cohort[cohort["RID_KEY"].isin(lab["RID_KEY"])]
for tag, coh in [("all_mci", cohort), ("analysis_h36", cohort_lab)]:
    cov, fs, st, vc = mri_coverage(coh, matched)
    print(f"\nMRI coverage ({tag}):\n", cov)
    cov.to_csv(OUTPUT_DIR / f"mri_coverage_{tag}.csv", encoding="utf-8-sig")
    fs.to_csv(OUTPUT_DIR / f"mri_field_strength_{tag}.csv", encoding="utf-8-sig")
    st.to_csv(OUTPUT_DIR / f"mri_status_{tag}.csv", encoding="utf-8-sig")
    vc.to_csv(OUTPUT_DIR / f"mri_viscode2_{tag}.csv", encoding="utf-8-sig")

# Ảnh bị cờ trong cohort phân tích (QĐ29)
pd.crosstab(lab["ORIGPROT"], lab["MRI_NGHI_LOI"]).to_csv(
    OUTPUT_DIR / "mri_outlier_flags_analysis_h36.csv", encoding="utf-8-sig")
print("\nẢnh nghi lỗi trong cohort phân tích:\n", pd.crosstab(lab["ORIGPROT"], lab["MRI_NGHI_LOI"]))

# Số người ghép được với cửa sổ ±180 ngày (chỉ đếm)
cov180 = mri_coverage(cohort_lab, match_baseline_mri(cohort_lab, mri, 180))[0]
print("\nMRI coverage cửa sổ ±180 ngày:\n", cov180)
cov180.to_csv(OUTPUT_DIR / "mri_coverage_analysis_h36_window180.csv", encoding="utf-8-sig")

# 7.5 Nhóm mất theo dõi so với nhóm có nhãn (O16)
smd = lost_vs_labeled(res36, feats_main)
print("\nSMD (mất theo dõi vs có nhãn):\n", smd)
smd.to_csv(OUTPUT_DIR / "smd_lost_vs_labeled.csv", index=False, encoding="utf-8-sig")
print("Các dòng |SMD| >= 0,2:")
print(smd[smd["SMD"].abs() >= 0.2])

# 7.6 Phân loại nguyên nhân mất theo dõi (O16)
dx = pd.read_csv(DATA_DIR / "DXSUM.csv", dtype=str)
check_required_columns(dx, ["RID", "VISCODE2", "DIAGNOSIS"], "DXSUM")
dx["RID_KEY"] = make_rid_key(dx["RID"])
dx["M_NOM"] = dx["VISCODE2"].map(visit_month)

adsl_full = pd.read_csv(ADSL_PATH, dtype={"SUBJID": str}, low_memory=False)
check_required_columns(adsl_full, ["SUBJID", "EOSDT", "DTHDT"], "ADSL")
adsl_full["RID_KEY"] = make_rid_key(adsl_full["SUBJID"])

tab, yr, eos_tab = lost_diagnostics(res36, dx, adsl_full[["RID_KEY", "EOSDT", "DTHDT"]],
                           horizon=HORIZON)
print("\nNguyên nhân mất theo dõi theo giai đoạn:\n", tab)
print("\nADNI-3: năm baseline x tháng khám cuối:\n", yr.loc["ADNI3"])
tab.to_csv(OUTPUT_DIR / "lost_diagnostics_by_phase.csv", encoding="utf-8-sig")
eos_tab.to_csv(OUTPUT_DIR / "lost_eosdt_missing.csv", encoding="utf-8-sig")
print("\nSố người trống EOSDT theo giai đoạn x nguyên nhân:\n", eos_tab)
yr.to_csv(OUTPUT_DIR / "lost_by_baseline_year_x_last_month.csv", encoding="utf-8-sig")

def flag_reasons(feats, keep_rids=None, ref="ADNI1", z=4.0, asym=0.30):
    """Chẩn đoán: đếm ảnh bị cờ theo lý do, giai đoạn, cường độ từ."""
    d = feats[feats["MRI_ICV"].notna()].copy()
    d["HR_L"] = d["MRI_HIPPO_L"] / d["MRI_ICV"]
    d["HR_R"] = d["MRI_HIPPO_R"] / d["MRI_ICV"]
    ref_d = d[d["ORIGPROT"].eq(ref)]
    out = pd.DataFrame(index=d.index)
    for c in ["HR_L", "HR_R", "MRI_ICV"]:
        zc = (d[c] - ref_d[c].mean()) / ref_d[c].std()
        out[c + "_cao"] = zc.gt(z)
        out[c + "_thap"] = zc.lt(-z)
    hip = d[["MRI_HIPPO_L", "MRI_HIPPO_R"]]
    out["lech_trai_phai"] = (hip.diff(axis=1).iloc[:, 1].abs() / hip.mean(axis=1)).gt(asym)
    out["ORIGPROT"] = d["ORIGPROT"]
    out["FS"] = d["FIELD_STRENGTH"].astype("string").fillna("không có")
    if keep_rids is not None:
        out = out[d["RID_KEY"].isin(keep_rids)]
    out["BI_CO"] = out.drop(columns=["ORIGPROT", "FS"]).any(axis=1)
    return out.groupby(["ORIGPROT", "FS"]).sum().astype(int)

reasons = flag_reasons(feats, keep_rids=lab["RID_KEY"])
print(reasons.to_string())
reasons.to_csv(OUTPUT_DIR / "mri_outlier_reasons_analysis_h36.csv", encoding="utf-8-sig")
# ============================================================
# 8. SUMMARY
# ============================================================
print("\n" + "=" * 60)
print("8. SUMMARY")
print("=" * 60)
print("Số RID MCI baseline:", bl["RID_KEY"].nunique())
print("Số người có nhãn H=36:", len(lab))
print("Đã hoàn thành. Kết quả tại:", OUTPUT_DIR)

# ============================================================
# 9. TRẢ LỜI CÂU 1-2 (Review-2026-12-21)
# ============================================================
print("\n" + "=" * 60)
print("QĐ34: lệch ENRLDT > 90 ngày trong cohort phân tích")
print("=" * 60)
cau1 = lab.groupby("ORIGPROT").agg(
    n=("RID_KEY", "size"),
    lech_tren_90=("ENRLDT_LECH_90", "sum"),
    thieu_ENRLDT=("THIEU_ENRLDT", "sum")).astype(int)
cau1.loc["Tổng"] = cau1.sum()
print(cau1)
cau1.to_csv(OUTPUT_DIR / "enrldt_lech90_analysis_h36.csv", encoding="utf-8-sig")

print("\n" + "=" * 60)
print("QĐ33: ngưỡng cờ và số ảnh bị cờ")
print("=" * 60)
print("Ngưỡng:", "ĐÃ CHỐT (hằng số)" if da_chot else "CHƯA CHỐT (vừa tính từ ADNI-1)")
for c, (lo, hi) in limits.items():
    print(f"  {c}: {lo:.6g} đến {hi:.6g}")
if not da_chot:
    print("\nDán dòng sau vào modality_utils.py (thay MRI_FLAG_LIMITS = {}):")
    print(f"MRI_FLAG_LIMITS = {limits!r}")

KY_VONG = {"ADNI1": (3, 316), "ADNI2": (21, 258),
           "ADNI3": (4, 142), "ADNIGO": (6, 103)}
for ph, (co, n) in KY_VONG.items():
    s = lab.loc[lab["ORIGPROT"].eq(ph), "MRI_NGHI_LOI"]
    thuc_te = (int(s.sum()), len(s))
    print(f"  {ph}: {thuc_te[0]}/{thuc_te[1]} (kỳ vọng {co}/{n}) ->",
          "KHỚP" if thuc_te == (co, n) else "LỆCH")
print("flag_mri_fixed trùng từng người với flag_mri_outliers:",
      "CÓ" if flag_khop else "KHÔNG")

# ============================================================
# 10. BẢNG ĐẾM MỨC SẴN CÓ CSF (QĐ30, O17) - chưa đưa vào mô hình
# ============================================================
print("\n" + "=" * 60)
print("10. MỨC SẴN CÓ CSF")
print("=" * 60)

CSF_PATH = DATA_DIR / "UPENNBIOMK_ROCHE_ELECSYS.csv"
csf = pd.read_csv(CSF_PATH, dtype=str)
check_required_columns(csf, ["RID", "EXAMDATE"] + CSF_VARS, "ROCHE_ELECSYS")
csf["RID_KEY"] = make_rid_key(csf["RID"])
print("Mẫu đo lặp (RID, EXAMDATE):",
      int(csf.duplicated(["RID_KEY", "EXAMDATE"]).sum()))

# Giá trị có chữ nhưng không đổi được thành số (phải bằng 0)
for v in CSF_VARS:
    num, _ = parse_censored(csf[v])
    loi = csf.loc[num.isna() & clean_string(csf[v]).notna(), v]
    if len(loi):
        print(f"CẢNH BÁO {v}: {len(loi)} giá trị không đọc được:",
              loi.unique()[:5].tolist())

csf_bl = match_baseline_csf(cohort, csf, window=90)
lab_csf = lab.merge(csf_bl, on="RID_KEY", how="left", validate="one_to_one")
csf_cols = ["CSF_" + v for v in CSF_VARS]
lab_csf["CO_CSF"] = lab_csf[csf_cols].notna().all(axis=1)

csf_phase = lab_csf.groupby("ORIGPROT").agg(
    n=("RID_KEY", "size"), co_CSF=("CO_CSF", "sum"),
    ty_le=("CO_CSF", "mean"),
    lech_ngay_tv=("CSF_DELTA_DAYS", lambda s: s.abs().median())).round(3)
csf_phase.to_csv(OUTPUT_DIR / "csf_availability_by_phase.csv",
                 encoding="utf-8-sig")

# Khuyết CSF có khác nhau giữa pMCI và sMCI không (RQ2)?
csf_outcome = lab_csf.groupby(["ORIGPROT", "Outcome"]).agg(
    n=("RID_KEY", "size"), co_CSF=("CO_CSF", "sum"),
    ty_le=("CO_CSF", "mean")).round(3)
csf_outcome.to_csv(OUTPUT_DIR / "csf_availability_by_outcome.csv",
                   encoding="utf-8-sig")

kd_cols = [c + "_KD" for c in csf_cols]
lab_csf[kd_cols] = lab_csf[kd_cols].eq(True)  # người không có mẫu -> False
csf_kd = lab_csf.groupby("ORIGPROT")[kd_cols].sum()
csf_kd.to_csv(OUTPUT_DIR / "csf_censored_counts.csv", encoding="utf-8-sig")

pat_csf = pattern_table(lab_csf, groups=dict(CORE, csf=csf_cols))
pat_csf.to_csv(OUTPUT_DIR / "missing_patterns_with_csf.csv", index=False,
               encoding="utf-8-sig")


def md_table(df):
    d = df.reset_index()
    rows = [list(map(str, d.columns)), ["---"] * d.shape[1]]
    rows += d.astype(str).values.tolist()
    return "\n".join("| " + " | ".join(r) + " |" for r in rows)


(OUTPUT_DIR / "datacard_v11_csf.md").write_text("\n\n".join([
    "## CSF baseline (QĐ30): cohort phân tích H = 36, cửa sổ ±90 ngày",
    "Có CSF = đủ cả ABETA42, TAU, PTAU. Đã ghép vào bảng đặc trưng, chưa huấn luyện mô hình.",
    "### Theo giai đoạn", md_table(csf_phase),
    "### Theo giai đoạn và nhãn", md_table(csf_outcome),
    "### Số giá trị kiểm duyệt", md_table(csf_kd),
    "### Mẫu khuyết có CSF", md_table(pat_csf.set_index("ORIGPROT")),
]), encoding="utf-8")

print(csf_phase)
print(csf_outcome)
print(csf_kd)
ty_le_a1 = float(lab_csf.loc[lab_csf["ORIGPROT"].eq("ADNI1"), "CO_CSF"].mean())
print(f"Tỷ lệ có CSF ở ADNI-1: {ty_le_a1:.1%} ->",
      "trong khoảng 30-90%" if 0.30 <= ty_le_a1 <= 0.90
      else "NGOÀI khoảng 30-90%: báo giảng viên trước khi dùng")

# ---- Y17: phân bố ICV (cohort phân tích, trước khi loại ảnh bị cờ) ----
d = feats[feats["RID_KEY"].isin(lab["RID_KEY"]) & feats["MRI_ICV"].notna()].copy()
lo, hi = limits["MRI_ICV"]
icv_out = d["MRI_ICV"].lt(lo) | d["MRI_ICV"].gt(hi)
other = flag_mri_fixed(d, {k: v for k, v in limits.items() if k != "MRI_ICV"})["MRI_NGHI_LOI"]
d["CHI_DO_ICV"] = icv_out & ~other
icv = d.groupby("ORIGPROT").agg(
    n=("MRI_ICV", "size"), trung_vi=("MRI_ICV", "median"),
    p95=("MRI_ICV", lambda s: s.quantile(.95)), lon_nhat=("MRI_ICV", "max"),
    bi_co_chi_do_ICV=("CHI_DO_ICV", "sum")).round(0)
icv.to_csv(OUTPUT_DIR / "mri_icv_diagnostic_analysis_h36.csv", encoding="utf-8-sig")
print(icv)

# ============================================================
# 11. O20: SO SÁNH 1,5T/3T TRÊN CÙNG NGƯỜI (ADNI-1)
# ============================================================
print("\n" + "=" * 60)
print("11. 1,5T vs 3T (ADNI-1, chênh % so với 1,5T)")
print("=" * 60)
fs_pair = paired_field_strength(cohort, mri, window=MRI_WINDOW)
print(fs_pair.to_string(index=False))
fs_pair.to_csv(OUTPUT_DIR / "field_strength_paired_adni1.csv",
               index=False, encoding="utf-8-sig")

# ============================================================
# 12. O17/QĐ30: GHÉP CSF VÀO ĐẶC TRƯNG (chỉ lưu trên máy)
# ============================================================
# lab đã lấy MRI từ feats_main (ảnh bị cờ coi là thiếu)
model = lab.merge(csf_bl, on="RID_KEY", how="left", validate="one_to_one")

for c in csf_cols:  # người không có mẫu -> cờ kiểm duyệt = 0
    model[c + "_KD"] = model[c + "_KD"].eq(True).astype(int)

mri_model_cols = ["MRI_" + v for v in ROI.values()]  # 7 ROI
model["CSF_THIEU"] = model[csf_cols].isna().any(axis=1).astype(int)
model["MRI_THIEU"] = model[mri_model_cols].isna().any(axis=1).astype(int)

assert len(model) == len(lab)
print(model.groupby("SPLIT")[["CSF_THIEU", "MRI_THIEU"]].agg(["sum", "mean"]).round(3))

model.to_csv(OUTPUT_DIR / "model_table_h36.csv", index=False,
             encoding="utf-8-sig")