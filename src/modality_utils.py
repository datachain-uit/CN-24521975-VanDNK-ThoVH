import numpy as np
import pandas as pd
import re

def clean_string(series):
    """Chuẩn hóa chuỗi, giữ giá trị thiếu."""
    return series.astype("string").str.strip().replace("", pd.NA)


def check_required_columns(df, required, file_name):
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"{file_name} thiếu các cột bắt buộc: {missing}")


def make_rid_key(series):
    """Chuẩn hóa khóa RID dưới dạng chuỗi."""
    return series.astype("string").str.strip().replace("", pd.NA)


# ---- QĐ24: khớp MRI baseline theo cửa sổ ngày ----
ROI = {"ST29SV": "HIPPO_L", "ST88SV": "HIPPO_R",
       "ST24CV": "ERC_L", "ST83CV": "ERC_R",
       "ST37SV": "LATVENT_L", "ST96SV": "LATVENT_R",
       "ST10CV": "ICV"}  # theo tài liệu UCSFFSX7; đối chiếu lại DATADIC


def tesla(s):
    num = s.astype(str).str.extract(r"(\d+(?:\.\d+)?)")[0]
    return pd.to_numeric(num, errors="coerce")


def match_baseline_mri(cohort, mri, window=90):
    """cohort: RID_KEY, ORIGPROT, BASELINE_DATE (ngày khám bl của DXSUM).
    Trả về tối đa 1 ảnh/RID: gần baseline nhất trong ±window ngày."""
    m = mri.dropna(subset=["IMAGEUID"]).copy()
    m["MRI_DATE"] = pd.to_datetime(m["EXAMDATE"], errors="coerce")
    qc = m["OVERALLQC"].astype("string").str.upper()
    m = m[qc.ne("FAIL").fillna(True)]  # bỏ ảnh QC Fail
    x = cohort[["RID_KEY", "ORIGPROT", "BASELINE_DATE"]].merge(
        m.drop(columns=["ORIGPROT"], errors="ignore"), on="RID_KEY")
    x["DELTA_DAYS"] = (x["MRI_DATE"] - x["BASELINE_DATE"]).dt.days
    x = x[x["DELTA_DAYS"].abs() <= window].copy()
    want = np.where(x["ORIGPROT"].eq("ADNI1"), 1.5, 3.0)
    x["FS_KHAC"] = (tesla(x["FIELD_STRENGTH"]) != want).astype(int)
    x["CHUA_QC"] = x["STATUS"].astype("string").str.lower().ne(
        "complete").fillna(True).astype(int)
    x["ABS_DELTA"] = x["DELTA_DAYS"].abs()
    x = x.sort_values(["RID_KEY", "FS_KHAC", "ABS_DELTA", "CHUA_QC"])  # QĐ29: cường độ từ trước, khoảng cách sau
    x = x.drop_duplicates("RID_KEY")
    for c in ROI:  # UCSFFSX7 lưu dạng chuỗi
        x[c] = pd.to_numeric(x[c], errors="coerce")
    keep = ["RID_KEY", "IMAGEUID", "VISCODE2", "DELTA_DAYS",
            "FIELD_STRENGTH", "FSVER", "STATUS", "OVERALLQC"] + list(ROI)
    return x[keep].rename(columns={c: "MRI_" + v for c, v in ROI.items()})


def mri_coverage(cohort, matched):
    t = cohort[["RID_KEY", "ORIGPROT"]].merge(
        matched, on="RID_KEY", how="left")
    t["CO_MRI"] = t["IMAGEUID"].notna()
    out = t.groupby("ORIGPROT").agg(
        n=("RID_KEY", "size"), co_MRI=("CO_MRI", "sum"),
        lech_ngay_trung_vi=("DELTA_DAYS", lambda s: s.abs().median()))
    out["ty_le"] = (out["co_MRI"] / out["n"]).round(3)
    fs = pd.crosstab(t["ORIGPROT"], t["FIELD_STRENGTH"].fillna("không có"))
    st = pd.crosstab(t["ORIGPROT"], t["STATUS"].fillna("không có"))
    vc = pd.crosstab(t["ORIGPROT"], t["VISCODE2"].fillna("không có"))
    return out, fs, st, vc


# ---- QĐ29: đánh dấu ảnh nghi lỗi phân đoạn (FreeSurfer chưa QC) ----
def flag_mri_outliers(feats, ref="ADNI1", z=4.0, asym=0.30):
    """Ngưỡng tính trên tập phát triển (ADNI-1), không dùng nhãn.
    Trả về cột MRI_NGHI_LOI = True nếu tỷ lệ hồi hải mã/ICV hoặc ICV lệch
    quá z độ lệch chuẩn, hoặc chênh trái-phải > asym."""
    d = feats.copy()
    d["HR_L"] = d["MRI_HIPPO_L"] / d["MRI_ICV"]
    d["HR_R"] = d["MRI_HIPPO_R"] / d["MRI_ICV"]
    ref_d = d[d["ORIGPROT"].eq(ref)]
    flag = pd.Series(False, index=d.index)
    for c in ["HR_L", "HR_R", "MRI_ICV"]:
        mu, sd = ref_d[c].mean(), ref_d[c].std()
        flag |= ((d[c] - mu) / sd).abs().gt(z)
    hip = d[["MRI_HIPPO_L", "MRI_HIPPO_R"]]
    flag |= (hip.diff(axis=1).iloc[:, 1].abs() / hip.mean(axis=1)).gt(asym)
    d["MRI_NGHI_LOI"] = flag & d["MRI_ICV"].notna()
    return d.drop(columns=["HR_L", "HR_R"])


# ---- QĐ33: cố định ngưỡng cờ nghi lỗi (không tính lại mỗi lần chạy) ----
def mri_flag_limits(feats, ref="ADNI1", z=4.0):
    """Chạy MỘT lần trên ADNI-1; chép kết quả vào MRI_FLAG_LIMITS rồi commit."""
    d = feats[feats["ORIGPROT"].eq(ref)].copy()
    d["HR_L"] = d["MRI_HIPPO_L"] / d["MRI_ICV"]
    d["HR_R"] = d["MRI_HIPPO_R"] / d["MRI_ICV"]
    return {c: (float(d[c].mean() - z * d[c].std()),
                float(d[c].mean() + z * d[c].std()))
            for c in ["MRI_ICV", "HR_L", "HR_R"]}

MRI_FLAG_LIMITS = {'MRI_ICV': (904459.638374306, 2253045.585633275), 'HR_L': (0.0008328032403386912, 0.0032812262131080142), 'HR_R': (0.0008530090696589386, 0.003362992082070847)} #Ngay chot: 24/12/2026
ASYM_MAX = 0.30


def flag_mri_fixed(feats, limits=None, asym=ASYM_MAX):
    limits = limits or MRI_FLAG_LIMITS
    if not limits:
        raise ValueError("Chưa chốt MRI_FLAG_LIMITS (QĐ33)")
    d = feats.copy()
    d["HR_L"] = d["MRI_HIPPO_L"] / d["MRI_ICV"]
    d["HR_R"] = d["MRI_HIPPO_R"] / d["MRI_ICV"]
    flag = pd.Series(False, index=d.index)
    for c, (lo, hi) in limits.items():
        flag |= d[c].lt(lo) | d[c].gt(hi)
    hip = d[["MRI_HIPPO_L", "MRI_HIPPO_R"]]
    flag |= (hip.diff(axis=1).iloc[:, 1].abs() / hip.mean(axis=1)).gt(asym)
    d["MRI_NGHI_LOI"] = flag & d["MRI_ICV"].notna()
    return d.drop(columns=["HR_L", "HR_R"])


# ---- QĐ25-QĐ26: nhóm biến lõi, mẫu khuyết, sơ đồ chọn mẫu ----
CORE = {
    "demo": ["AGE", "SEX", "EDUC"],
    "apoe4": ["APOE4"],
    "cog": ["MMSCORE", "ADASTT13", "CDRSB", "FAQTOTAL", "RAVLTIMM"],
    "amyloid": ["AMYSTAT"],
    "mri": ["MRI_HIPPO_L", "MRI_HIPPO_R", "MRI_ICV"],
}


def group_flags(df, groups=CORE):
    # 1 = đủ mọi biến của nhóm; nhóm MRI xét giá trị ROI, không xét cờ 0/1
    return pd.DataFrame({g: df[c].notna().all(axis=1).astype(int)
                         for g, c in groups.items()}, index=df.index)


def pattern_table(df, by="ORIGPROT", groups=CORE):
    f = group_flags(df, groups)
    f[by] = df[by].values
    t = f.groupby([by] + list(groups)).size().rename("n").reset_index()
    t["ty_le"] = (t["n"] / t.groupby(by)["n"].transform("sum")).round(3)
    t[list(groups)] = t[list(groups)].replace({1: "có", 0: "thiếu"})
    return t.sort_values([by, "n"], ascending=[True, False])


def flow_table(res36, feats, groups=CORE):
    """res36: kết quả H=36, mỗi RID một dòng (RID_KEY, ORIGPROT, Outcome).
    feats: biến baseline đã nối ADSL + MRI, mỗi RID một dòng."""
    d = res36.merge(feats.drop(columns="ORIGPROT", errors="ignore"),
                    on="RID_KEY", how="left", validate="one_to_one")
    f = group_flags(d, groups)
    lab = d["Outcome"].isin(["pMCI", "sMCI"])
    core = lab & f[["demo", "apoe4", "cog"]].all(axis=1)
    steps = {
        "1. MCI baseline": pd.Series(True, index=d.index),
        "2. Đủ điều kiện H=36": d["Outcome"].ne("Bị loại - Chưa thể đủ thời gian"),
        "3. Có nhãn pMCI/sMCI": lab,
        "4. + demo, APOE4, nhận thức lõi": core,
        "5. + MRI baseline": core & f["mri"].eq(1),
        "6. + AMYSTAT": core & f["mri"].eq(1) & f["amyloid"].eq(1),
    }
    pm = d["Outcome"].eq("pMCI")
    out = {}
    for k, v in steps.items():
        n = v.groupby(d["ORIGPROT"]).sum()
        p = (v & pm).groupby(d["ORIGPROT"]).sum()
        out[k] = n.astype(str) + " (" + p.astype(str) + ")"
    return pd.DataFrame(out).T  # ô = số người (số pMCI)


def lost_vs_labeled(res36, feats,
                    cols=("AGE", "EDUC", "MMSCORE", "ADASTT13", "CDRSB", "APOE4")):
    d = res36.merge(feats.drop(columns="ORIGPROT", errors="ignore"),
                    on="RID_KEY", how="left", validate="one_to_one")
    lost_lab = "Bị loại - Mất theo dõi"
    d = d[d["Outcome"].isin(["pMCI", "sMCI", lost_lab])]
    rows = []
    for ph, g in d.groupby("ORIGPROT"):
        lost = g["Outcome"].eq(lost_lab)
        for c in cols:
            a = pd.to_numeric(g.loc[lost, c], errors="coerce").astype(float)
            b = pd.to_numeric(g.loc[~lost, c], errors="coerce").astype(float)
            sd = np.sqrt((a.var() + b.var()) / 2)
            smd = (a.mean() - b.mean()) / sd if sd > 0 else np.nan
            rows.append({"ORIGPROT": ph, "bien": c,
                         "n_mat": a.notna().sum(), "n_co_nhan": b.notna().sum(),
                         "TB_mat": round(a.mean(), 2),
                         "TB_co_nhan": round(b.mean(), 2),
                         "SMD": round(smd, 2)})
    return pd.DataFrame(rows)


# ---- O14: kiểm tra khớp ADSL - DXSUM ----
def adsl_alignment(cohort, adsl):
    m = cohort.merge(adsl, on="RID_KEY", how="left", indicator=True,
                     suffixes=("", "_ADSL"), validate="one_to_one")
    print(m["_merge"].value_counts())  # left_only = 0
    print(pd.crosstab(m["ORIGPROT"], m["DX"], dropna=False))  # kỳ vọng MCI
    gap = (pd.to_datetime(m["ENRLDT"], errors="coerce")
           - m["BASELINE_DATE"]).dt.days
    print(gap.groupby(m["ORIGPROT"]).describe(
        percentiles=[.05, .5, .95]).round(0))  # lệch ngày
    return m.drop(columns="_merge")

def visit_month(value):
    if pd.isna(value):
        return np.nan

    value = str(value).strip().lower()

    if value == "bl":
        return 0

    match = re.fullmatch(r"m(\d+)", value)
    if match:
        return int(match.group(1))
    return np.nan

def lost_diagnostics(res36, dx, adsl, horizon=36):
    """res36: kết quả H=36 (RID_KEY, ORIGPROT, Outcome, Baseline_date,
    Last_followup_month_nominal). dx: DXSUM có RID_KEY, M_NOM, DIAGNOSIS.
    adsl: RID_KEY, EOSDT, DTHDT."""
    lost = res36[res36["Outcome"].eq("Bị loại - Mất theo dõi")].copy()
    bl = pd.to_datetime(lost["Baseline_date"], errors="coerce")
    after = dx[dx["M_NOM"].gt(0)]
    n_all = after.groupby("RID_KEY").size()
    n_nodx = after[after["DIAGNOSIS"].isna()].groupby("RID_KEY").size()
    lost["N_KHAM_SAU_BL"] = lost["RID_KEY"].map(n_all).fillna(0)
    lost["N_KHAM_THIEU_DX"] = lost["RID_KEY"].map(n_nodx).fillna(0)
    a = adsl.set_index("RID_KEY")
    eos = pd.to_datetime(lost["RID_KEY"].map(a["EOSDT"]), errors="coerce")
    dth = pd.to_datetime(lost["RID_KEY"].map(a["DTHDT"]), errors="coerce")
    end = bl + pd.DateOffset(months=horizon)
    lost["LOAI"] = np.select(
        [dth.le(end), eos.lt(end), lost["N_KHAM_THIEU_DX"].gt(0)],
        ["Tử vong trước H", "Kết thúc nghiên cứu trước H",
         "Có lượt khám thiếu chẩn đoán"], default="Không rõ")
    lost["NAM_BL"] = bl.dt.year
    lost["THIEU_EOSDT"] = eos.isna()  # câu hỏi 2, Review-2026-12-07
    tab = pd.crosstab(lost["ORIGPROT"], lost["LOAI"], margins=True)
    yr = pd.crosstab([lost["ORIGPROT"], lost["NAM_BL"]],
                     lost["Last_followup_month_nominal"].fillna(0))
    eos_tab = pd.crosstab(lost["ORIGPROT"],
                          [lost["LOAI"], lost["THIEU_EOSDT"]])
    return tab, yr, eos_tab


# ---- QĐ30: CSF baseline (UPENNBIOMK_ROCHE_ELECSYS) ----
CSF_VARS = ["ABETA42", "TAU", "PTAU"]


def parse_censored(s):
    """'>1700' -> 1700 kèm cờ kiểm duyệt; '<8' -> 8 kèm cờ."""
    t = s.astype("string").str.strip()
    cens = t.str.match(r"^[<>]").fillna(False).astype(bool)
    num = pd.to_numeric(t.str.replace(r"^[<>]\s*", "", regex=True),
                        errors="coerce")
    return num, cens


def fill_from_comment(csf):
    """Ô số trống mà COMMENT ghi '<x' hoặc '>x' -> điền chuỗi '<x' / '>x'."""
    c = csf.copy()
    note = c["COMMENT"].astype("string").fillna("")
    for v in CSF_VARS:
        hit = note.str.extract(rf"(?i)(?<![a-z]){v}\s*([<>])\s*(\d+)")
        val = c[v].astype("string")
        lim = (hit[0] + hit[1]).astype("string")
        c[v] = val.mask(val.isna() & lim.notna(), lim)
    return c


def match_baseline_csf(cohort, csf, window=90, abeta_cap=1700):
    """Mỗi RID tối đa 1 mẫu CSF: gần ngày bl nhất trong ±window ngày.
    Bằng nhau: lấy mẫu có ngày sớm hơn; đo lặp cùng ngày: lấy RUNDATE mới nhất."""
    c = fill_from_comment(csf)
    c["CSF_DATE"] = pd.to_datetime(c["EXAMDATE"], errors="coerce")
    x = cohort[["RID_KEY", "BASELINE_DATE"]].merge(
        c.drop(columns=["ORIGPROT"], errors="ignore"), on="RID_KEY")
    x["CSF_DELTA_DAYS"] = (x["CSF_DATE"] - x["BASELINE_DATE"]).dt.days
    x = x[x["CSF_DELTA_DAYS"].abs() <= window].copy()
    x["ABS_DELTA"] = x["CSF_DELTA_DAYS"].abs()
    by, asc = ["RID_KEY", "ABS_DELTA", "CSF_DATE"], [True, True, True]
    if "RUNDATE" in x.columns:
        x["RUN_DT"] = pd.to_datetime(x["RUNDATE"], errors="coerce")
        by, asc = by + ["RUN_DT"], asc + [False]
    x = x.sort_values(by, ascending=asc).drop_duplicates("RID_KEY")
    out = x[["RID_KEY", "CSF_DELTA_DAYS"]].copy()
    for v in CSF_VARS:
        out["CSF_" + v], out["CSF_" + v + "_KD"] = parse_censored(x[v])
    # ABETA42 trên ngưỡng đo (kể cả không có ghi chú): gắn cờ, cắt về ngưỡng.
    # abeta_cap=None: giữ số ngoại suy (phân tích độ nhạy).
    if abeta_cap is not None:
        over = out["CSF_ABETA42"].gt(abeta_cap).fillna(False).astype(bool)
        out["CSF_ABETA42_KD"] = out["CSF_ABETA42_KD"] | over
        out["CSF_ABETA42"] = out["CSF_ABETA42"].clip(upper=abeta_cap)
    return out


# ---- O20: chênh lệch 3T so với 1,5T trên cùng người (ADNI-1, không dùng nhãn) ----
def paired_field_strength(cohort, mri, window=90):
    cols = {k: ROI[k] for k in ("ST10CV", "ST29SV", "ST88SV")}
    m = mri.dropna(subset=["IMAGEUID"]).copy()
    m = m[~m["OVERALLQC"].astype("string").str.upper().eq("FAIL").fillna(False)]
    m["MRI_DATE"] = pd.to_datetime(m["EXAMDATE"], errors="coerce")
    for c in cols:
        m[c] = pd.to_numeric(m[c], errors="coerce")

    a1 = cohort.loc[cohort["ORIGPROT"].eq("ADNI1"), ["RID_KEY", "BASELINE_DATE"]]
    x = a1.merge(m.drop(columns="ORIGPROT", errors="ignore"), on="RID_KEY")
    x["ABS_DELTA"] = (x["MRI_DATE"] - x["BASELINE_DATE"]).dt.days.abs()
    x["T"] = tesla(x["FIELD_STRENGTH"])
    x = x[x["ABS_DELTA"].le(window) & x["T"].isin([1.5, 3.0])]
    x = x.dropna(subset=list(cols))
    # mỗi người, mỗi cường độ từ: 1 ảnh gần ngày bl nhất
    x = x.sort_values(["RID_KEY", "T", "ABS_DELTA", "IMAGEUID"])
    x = x.drop_duplicates(["RID_KEY", "T"]).rename(columns=cols)
    x["HR_L"] = x["HIPPO_L"] / x["ICV"]
    x["HR_R"] = x["HIPPO_R"] / x["ICV"]

    both = x.groupby("RID_KEY")["T"].nunique()
    x = x[x["RID_KEY"].isin(both[both.eq(2)].index)]
    if x.empty:
        raise ValueError("Không có người ADNI-1 nào có cả ảnh 1,5T và 3T.")

    w = x.pivot(index="RID_KEY", columns="T",
                values=["ICV", "HR_L", "HR_R"]).astype(float)
    rows = []
    for c in ["ICV", "HR_L", "HR_R"]:
        rel = (w[(c, 3.0)] / w[(c, 1.5)] - 1) * 100  # % so với 1,5T
        rows.append({"bien": c, "n_cap": len(rel),
                     "trung_vi_pct": rel.median(),
                     "Q1_pct": rel.quantile(.25),
                     "Q3_pct": rel.quantile(.75)})
    return pd.DataFrame(rows).round(2)