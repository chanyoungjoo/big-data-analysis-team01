"""
[공유용] T-DACS(종은) 피처 계산식 — 찬영님 피처 외 우리 쪽 후보 전체
=====================================================================
pandas / numpy만 쓰는 독립 파일입니다. 할부(INST_*) 피처는 같은 폴더의 inst_reconstruction.py(회차 단위)를 사용합니다.

    from tdacs_features import build_all
    feats = build_all(RAW)        # SK_ID_CURR 1행 = 고객 1명, 우리 후보 피처 전부

주의 (통합 규칙과 연결)
- 여기 계산은 '고객 자기 기록만' 요약하는 고정 규칙이라 분할 전에 해도 누수가 없습니다.
- 중앙값 채우기·클리핑 상하한처럼 데이터에서 배우는 값은 넣지 않았습니다 → Train에서 계산해 Test에 적용하세요.
- 시점 기준: 이력 테이블은 신청일 이전 기록만 사용 (DAYS_* ≤ 0, MONTHS_BALANCE < 0).
- 결측 처리(합의 항목 D8): 여기서는 '이력이 아예 없는 고객'의 건수·연체류만 0으로 채우고(구조적 결측, apply_structural_zero),
  비율·추세 같은 부분 결측은 NaN으로 남깁니다.
- 묶음 표기: [기본] [금융] [생활] [규칙성] [수준] [내부] = 통합 규칙 초안 4장 기준 (◆ = 합의 필요)

검증: build_all의 결과는 T-DACS src/00_master_dataset.py(전처리 전 단계)와 같습니다(대조 완료).
"""
import numpy as np
import pandas as pd
from inst_reconstruction import safe_ratio, load_instalments, reconstruct_instalments


# =====================================================================
# 1. application_train (신청서)
# =====================================================================
def app_features(raw):
    a = pd.read_csv(f"{raw}/application_train.csv", low_memory=False)
    a = a[(a["CODE_GENDER"] != "XNA") & (a["NAME_FAMILY_STATUS"] != "Unknown")].copy()   # 비정상 6행 (Level 3에는 없음)
    o = a[["SK_ID_CURR", "TARGET", "CODE_GENDER"]].copy()
    o["AMT_CREDIT_RAW"] = a["AMT_CREDIT"]                                   # 재무 시뮬레이션용 원금 (피처 아님)
    de = a["DAYS_EMPLOYED"].replace(365243, np.nan)
    o["DAYS_EMPLOYED_ANOM"] = (a["DAYS_EMPLOYED"] == 365243).astype(np.int8)   # [기본] 근속 특수값(무직·연금) 플래그
    o["AGE"] = -a["DAYS_BIRTH"] / 365                                        # [기본] 나이
    o["YEARS_EMPLOYED"] = -de / 365                                          # [기본] 근속 연수
    o["EMPLOYED_BIRTH_RT"] = safe_ratio(-de, -a["DAYS_BIRTH"], 0, 1)         # [기본] 근속 ÷ 나이 (찬영님 EMPLOYED_AGE_RT와 같음)
    o["INCOME_PER_FAM"] = safe_ratio(a["AMT_INCOME_TOTAL"], a["CNT_FAM_MEMBERS"])   # [금융] 가구원 1인당 소득
    o["APP_CREDIT_GOODS_RT"] = safe_ratio(a["AMT_CREDIT"], a["AMT_GOODS_PRICE"], 0, 5)   # [금융] 대출액 ÷ 상품가격 (찬영님 GOODS_CREDIT_RT의 역수)
    o["APP_CREDIT_INCOME_RT"] = safe_ratio(a["AMT_CREDIT"], a["AMT_INCOME_TOTAL"])       # [금융] 대출액 ÷ 소득 (= CREDIT_INCOME_RT)
    o["APP_ANNUITY_INCOME_RT"] = safe_ratio(a["AMT_ANNUITY"], a["AMT_INCOME_TOTAL"])     # [금융] 월 상환액 ÷ 소득
    o["FLAG_OWN_CAR"] = (a["FLAG_OWN_CAR"] == "Y").astype(np.int8)           # [기본]
    o["FLAG_OWN_REALTY"] = (a["FLAG_OWN_REALTY"] == "Y").astype(np.int8)     # [기본]
    for c in ["CNT_FAM_MEMBERS", "AMT_INCOME_TOTAL", "AMT_CREDIT", "AMT_ANNUITY", "REGION_RATING_CLIENT",
              "REGION_RATING_CLIENT_W_CITY", "AMT_REQ_CREDIT_BUREAU_YEAR"]:
        o[c] = a[c]                                                          # 원본 그대로 (REGION_RATING_CLIENT = [생활])
    for c in ["NAME_INCOME_TYPE", "NAME_EDUCATION_TYPE", "NAME_FAMILY_STATUS", "NAME_CONTRACT_TYPE", "NAME_HOUSING_TYPE"]:
        o[c] = a[c]                                                          # 범주형 원본
    o["OCCUPATION_TYPE"] = a["OCCUPATION_TYPE"].fillna("Unknown")            # [기본] 직업 (결측 = 'Unknown' 범주)
    ext = a[["EXT_SOURCE_1", "EXT_SOURCE_2", "EXT_SOURCE_3"]]
    o["EXT_VALID_CNT"] = ext.notna().sum(axis=1)                             # [금융] 외부점수 보유 개수
    o["EXT_MEAN"] = ext.mean(axis=1)                                         # [금융] ◆ D3 외부점수 평균 (L3는 1개뿐이라 그 값)
    o["EXT_MIN"] = ext.min(axis=1)
    o["YEARS_PHONE"] = (-a["DAYS_LAST_PHONE_CHANGE"] / 365).clip(lower=0)    # [생활] 휴대폰 변경 후 경과 연수
    o["YEARS_REGISTRATION"] = (-a["DAYS_REGISTRATION"] / 365).clip(lower=0)  # [기본] 주소 등록 후 경과 연수 (재분류 확정)
    o["YEARS_ID"] = (-a["DAYS_ID_PUBLISH"] / 365).clip(lower=0)              # ◆ D4 신분증 재발급 후 경과 연수
    o["CONTACT_CNT"] = a[["FLAG_EMP_PHONE", "FLAG_WORK_PHONE", "FLAG_CONT_MOBILE", "FLAG_PHONE", "FLAG_EMAIL"]].sum(axis=1)  # ◆ D5 연락 수단 수
    o["DOC_CNT"] = a[[f"FLAG_DOCUMENT_{i}" for i in range(2, 22)]].sum(axis=1)   # ◆ D3 제출 서류 수 (찬영님 FLAG_DOCUMENT_3)
    o["SOCIAL_DEF_30_RT"] = safe_ratio(a["DEF_30_CNT_SOCIAL_CIRCLE"], a["OBS_30_CNT_SOCIAL_CIRCLE"], 0, 1)  # ◆ D3 [생활] 주변인 30일 연체 비율
    o["SOCIAL_DEF_60_RT"] = safe_ratio(a["DEF_60_CNT_SOCIAL_CIRCLE"], a["OBS_60_CNT_SOCIAL_CIRCLE"], 0, 1)  # ◆ D3 [생활] 주변인 60일 연체 비율
    o["ADDR_MISMATCH_CNT"] = a[["REG_REGION_NOT_LIVE_REGION", "REG_REGION_NOT_WORK_REGION", "LIVE_REGION_NOT_WORK_REGION",
                                "REG_CITY_NOT_LIVE_CITY", "REG_CITY_NOT_WORK_CITY", "LIVE_CITY_NOT_WORK_CITY"]].sum(axis=1)  # ◆ D3 [생활] 주소 불일치 6개 합
    return o


# =====================================================================
# 2. bureau + bureau_balance (CB 기록) — [금융]
# =====================================================================
def bureau_features(raw, ids):
    b = pd.read_csv(f"{raw}/bureau.csv", usecols=["SK_ID_CURR", "SK_ID_BUREAU", "CREDIT_ACTIVE", "CREDIT_CURRENCY",
                                                 "DAYS_CREDIT", "CREDIT_DAY_OVERDUE", "AMT_CREDIT_SUM", "AMT_CREDIT_SUM_DEBT"])
    b = b[b["SK_ID_CURR"].isin(ids) & (b["DAYS_CREDIT"] <= 0)].copy()
    b.loc[b["CREDIT_CURRENCY"] != "currency 1", ["AMT_CREDIT_SUM", "AMT_CREDIT_SUM_DEBT"]] = np.nan   # 다른 통화 금액은 합산 제외
    b["IS_ACTIVE"] = (b["CREDIT_ACTIVE"] == "Active").astype(np.int8)
    f = b.groupby("SK_ID_CURR").agg(BUREAU_CNT=("SK_ID_BUREAU", "count"),          # CB 대출 건수
                                    BUREAU_ACTIVE_CNT=("IS_ACTIVE", "sum"),        # 진행 중 대출 수
                                    _first=("DAYS_CREDIT", "min"),
                                    BUREAU_DPD_MAX=("CREDIT_DAY_OVERDUE", "max"),  # 현재 최대 연체 일수
                                    _sc=("AMT_CREDIT_SUM", "sum"), _sd=("AMT_CREDIT_SUM_DEBT", "sum"))
    f["BUREAU_HISTORY_DAYS"] = (-f["_first"]).clip(lower=0)                        # 신용 이력 길이 (가장 오래된 대출부터)
    f["BUREAU_DEBT_CREDIT_RT"] = safe_ratio(f["_sd"], f["_sc"], 0, 2)              # 잔여 부채 ÷ 대출 총액
    f = f.drop(columns=["_first", "_sc", "_sd"])
    bb = pd.read_csv(f"{raw}/bureau_balance.csv", usecols=["SK_ID_BUREAU", "MONTHS_BALANCE", "STATUS"])
    bb = bb[bb["SK_ID_BUREAU"].isin(set(b["SK_ID_BUREAU"])) & (bb["MONTHS_BALANCE"] < 0) & (bb["STATUS"] != "X")].copy()
    bb["LATE"] = bb["STATUS"].isin(["1", "2", "3", "4", "5"]).astype(np.int8)
    per = bb.groupby("SK_ID_BUREAU")["LATE"].agg(["sum", "count"]).reset_index().merge(b[["SK_ID_BUREAU", "SK_ID_CURR"]], on="SK_ID_BUREAU")
    cur = per.groupby("SK_ID_CURR")[["sum", "count"]].sum()
    f["BB_LATE_MONTH_RT"] = safe_ratio(cur["sum"], cur["count"], 0, 1)             # CB 월별 기록 중 연체 월 비율
    return f


# =====================================================================
# 3. POS_CASH_balance — [수준] / [규칙성]
# =====================================================================
def pos_features(raw, ids):
    p = pd.read_csv(f"{raw}/POS_CASH_balance.csv", usecols=["SK_ID_CURR", "SK_ID_PREV", "MONTHS_BALANCE", "CNT_INSTALMENT",
                                                            "CNT_INSTALMENT_FUTURE", "SK_DPD", "SK_DPD_DEF", "NAME_CONTRACT_STATUS"])
    p = p[p["SK_ID_CURR"].isin(ids) & (p["MONTHS_BALANCE"] < 0)].copy()
    p["DONE"] = (p["NAME_CONTRACT_STATUS"] == "Completed").astype(np.int8)
    last = p.sort_values(["SK_ID_CURR", "SK_ID_PREV", "MONTHS_BALANCE"]).drop_duplicates(["SK_ID_CURR", "SK_ID_PREV"], keep="last")
    last["REM"] = safe_ratio(last["CNT_INSTALMENT_FUTURE"], last["CNT_INSTALMENT"], 0, 1)
    g = p.groupby("SK_ID_CURR")
    f = pd.DataFrame({
        "POS_MONTHS_CNT": g.size(),                                                    # [수준] 관측 월 수 (계약×월)
        "POS_DPD_MAX": g["SK_DPD_DEF"].max(),                                          # [수준] 최대 연체 일수 (유예 제외)
        "POS_COMPLETED_RT": p.groupby(["SK_ID_CURR", "SK_ID_PREV"])["DONE"].max().groupby("SK_ID_CURR").mean(),  # [수준] 완납 계약 비율
        "POS_REMAINING_RT": last.groupby("SK_ID_CURR")["REM"].mean(),                  # [수준] 계약별 최근 잔여 할부 비율 평균
        "POS_RECENT_6M_DPD": p[p["MONTHS_BALANCE"] >= -6].groupby("SK_ID_CURR")["SK_DPD"].mean(),   # [수준] 최근 6개월 평균 연체
    })
    f["POS_RECENT_6M_DPD_TREND"] = f["POS_RECENT_6M_DPD"] - g["SK_DPD"].mean()        # [규칙성] 최근 6개월 − 전체 평균 (진짜 추세)
    return f


# =====================================================================
# 4. installments_payments — 회차 단위 (inst_reconstruction.py)
# =====================================================================
def inst_features(due):
    g = due.groupby("SK_ID_CURR")
    f = g.agg(INST_CNT=("dpd", "size"),                         # [수준] 상환 회차 수
              INST_PAY_RATIO_MEAN=("pay_ratio", "mean"),        # [수준] 회차 납부율 평균
              INST_SHORTFALL_AMT_MEAN=("shortfall_amt", "mean"),  # [수준] 회차 평균 미납 금액
              INST_DPD_MEAN=("dpd", "mean"),                    # [수준] 평균 연체 일수
              INST_DPD_MAX=("dpd", "max"),                      # [수준] 최대 연체 일수
              INST_DBD_MEAN=("dbd", "mean"),                    # [수준] 평균 조기 납부 일수
              INST_DBD_STD=("dbd", "std"),                      # [규칙성] 조기 납부 일수 표준편차 (변동성 규칙 적용 대상)
              _paid=("paid_amt", "sum"), _due=("due_amt", "sum"))
    f["INST_SHORTFALL_RT"] = g["shortfall_amt"].apply(lambda s: (s > 0.01).mean())   # [수준] 덜 낸 회차 비율
    f["INST_LATE_RT"] = g["dpd"].apply(lambda s: (s > 0).mean())                    # [수준] 늦게 낸 회차 비율
    f["INST_PAY_RATIO_SUM"] = safe_ratio(f["_paid"], f["_due"], 0, 2)               # [수준] 총 납부액 ÷ 총 약정액
    r = due[due["due_day"] >= -365].groupby("SK_ID_CURR")                           # 최근 12개월(약정일 기준)
    rec = r.agg(INST_RECENT_12M_DPD_MEAN=("dpd", "mean"), _rp=("paid_amt", "sum"), _rd=("due_amt", "sum"))
    rec["INST_RECENT_12M_LATE_RT"] = r["dpd"].apply(lambda s: (s > 0).mean())       # [수준] 최근 12개월 지연 비율 (재분류: 추세→수준)
    rec["INST_RECENT_12M_PAY_RATIO"] = safe_ratio(rec["_rp"], rec["_rd"], 0, 2)     # [수준] 최근 12개월 납부율
    f = f.join(rec.drop(columns=["_rp", "_rd"]))
    f["INST_DPD_TREND"] = f["INST_RECENT_12M_DPD_MEAN"] - f["INST_DPD_MEAN"]        # [규칙성] 최근 12개월 − 전체 평균 연체 (진짜 추세)
    return f.drop(columns=["_paid", "_due"])


# =====================================================================
# 5. previous_application (과거 신청) — [내부]
# =====================================================================
def prev_features(raw, ids):
    p = pd.read_csv(f"{raw}/previous_application.csv", usecols=["SK_ID_CURR", "SK_ID_PREV", "NAME_CONTRACT_STATUS", "AMT_APPLICATION",
                                                                "AMT_CREDIT", "AMT_ANNUITY", "CNT_PAYMENT", "DAYS_DECISION", "NAME_YIELD_GROUP"])
    p = p[p["SK_ID_CURR"].isin(ids) & (p["DAYS_DECISION"] <= 0)].copy()
    p["REFUSED"] = (p["NAME_CONTRACT_STATUS"] == "Refused").astype(np.int8)
    p["HIGH_YIELD"] = (p["NAME_YIELD_GROUP"] == "high").astype(np.int8)
    p["CREDIT_DIFF"] = safe_ratio(p["AMT_CREDIT"], p["AMT_APPLICATION"], 0, 3)       # 승인액 ÷ 신청액
    ok = (p["NAME_CONTRACT_STATUS"] == "Approved") & (p["AMT_CREDIT"] > 0) & (p["CNT_PAYMENT"] > 0) & (p["AMT_ANNUITY"] > 0)
    rate = ((p["AMT_ANNUITY"] * p["CNT_PAYMENT"]) / p["AMT_CREDIT"] - 1) / (p["CNT_PAYMENT"] / 12)   # 총이자 비율 ÷ 기간(년) = 단리 근사 연금리
    p["IMPLIED_RATE"] = rate.where(ok).clip(0, 2)
    recent = p["DAYS_DECISION"] >= -180
    p["R180"], p["R180_REF"] = recent.astype(np.int8), (recent & (p["REFUSED"] == 1)).astype(np.int8)
    f = p.groupby("SK_ID_CURR").agg(PREV_APP_CNT=("SK_ID_PREV", "count"),          # 과거 신청 건수
                                    PREV_REFUSED_RT=("REFUSED", "mean"),           # 거절률
                                    PREV_CREDIT_DIFF_MEAN=("CREDIT_DIFF", "mean"), # 승인액÷신청액 평균
                                    PREV_IMPLIED_RATE_MEAN=("IMPLIED_RATE", "mean"),  # 승인 대출 추정 연금리 평균
                                    PREV_HIGH_YIELD_RT=("HIGH_YIELD", "mean"),     # 고금리 상품 비율
                                    PREV_RECENT_180D_APP_CNT=("R180", "sum"),      # 최근 180일 신청 수
                                    PREV_RECENT_180D_REFUSED_CNT=("R180_REF", "sum"))  # 최근 180일 거절 수
    last_ref = (-p.loc[p["REFUSED"] == 1].groupby("SK_ID_CURR")["DAYS_DECISION"].max()).clip(lower=0)
    f["PREV_LAST_REFUSED_DAYS"] = last_ref.reindex(f.index).fillna(3000.0)        # 마지막 거절 후 경과일 (거절 없음 = 3000, 관측 범위 밖)
    return f


# =====================================================================
# 6. credit_card_balance (카드) — [내부]
# =====================================================================
def cc_features(raw, ids):
    c = pd.read_csv(f"{raw}/credit_card_balance.csv", usecols=["SK_ID_CURR", "MONTHS_BALANCE", "AMT_BALANCE", "AMT_CREDIT_LIMIT_ACTUAL",
                    "SK_DPD", "AMT_DRAWINGS_ATM_CURRENT", "AMT_DRAWINGS_CURRENT", "CNT_DRAWINGS_ATM_CURRENT",
                    "AMT_INST_MIN_REGULARITY", "AMT_PAYMENT_TOTAL_CURRENT"])
    c = c[c["SK_ID_CURR"].isin(ids) & (c["MONTHS_BALANCE"] < 0)].copy()
    c["UTIL"] = safe_ratio(c["AMT_BALANCE"], c["AMT_CREDIT_LIMIT_ACTUAL"], 0, 2)
    g, s = c.groupby("SK_ID_CURR"), c.groupby("SK_ID_CURR")[["AMT_DRAWINGS_ATM_CURRENT", "AMT_DRAWINGS_CURRENT",
                                                            "AMT_INST_MIN_REGULARITY", "AMT_PAYMENT_TOTAL_CURRENT"]].sum()
    return pd.DataFrame({
        "CC_LIMIT_USE_MEAN": g["UTIL"].mean(),                                                  # 한도 소진율 평균
        "CC_RECENT_6M_LIMIT_USE": c[c["MONTHS_BALANCE"] >= -6].groupby("SK_ID_CURR")["UTIL"].mean(),  # 최근 6개월 한도 소진율
        "CC_DPD_MAX": g["SK_DPD"].max(),                                                        # 최대 연체 일수
        "CC_ATM_DRAW_RT": safe_ratio(s["AMT_DRAWINGS_ATM_CURRENT"], s["AMT_DRAWINGS_CURRENT"], 0, 1),   # 현금(ATM) 인출 비중
        "CC_ATM_CNT_MEAN": g["CNT_DRAWINGS_ATM_CURRENT"].mean(),                               # 월평균 ATM 인출 횟수
        "CC_MIN_PAY_RATIO": safe_ratio(s["AMT_INST_MIN_REGULARITY"], s["AMT_PAYMENT_TOTAL_CURRENT"], 0, 2),  # 최소결제액 ÷ 총결제액
    })


# =====================================================================
# 7. 통합 + 이력 플래그 + 구조적 결측 0 채우기
# =====================================================================
ZERO_IF_NO_HISTORY = {
    "HAS_BUREAU": ["BUREAU_CNT", "BUREAU_ACTIVE_CNT", "BUREAU_HISTORY_DAYS", "BUREAU_DPD_MAX", "BB_LATE_MONTH_RT"],
    "HAS_POS": ["POS_MONTHS_CNT", "POS_DPD_MAX", "POS_RECENT_6M_DPD", "POS_RECENT_6M_DPD_TREND"],
    "HAS_INST": ["INST_CNT", "INST_DPD_MEAN", "INST_DPD_MAX", "INST_DBD_MEAN", "INST_LATE_RT", "INST_SHORTFALL_RT",
                 "INST_SHORTFALL_AMT_MEAN", "INST_RECENT_12M_DPD_MEAN", "INST_RECENT_12M_LATE_RT", "INST_DPD_TREND"],
    "HAS_CREDIT_CARD": ["CC_LIMIT_USE_MEAN", "CC_RECENT_6M_LIMIT_USE", "CC_DPD_MAX", "CC_ATM_DRAW_RT", "CC_ATM_CNT_MEAN", "CC_MIN_PAY_RATIO"],
}


def apply_structural_zero(df):
    """이력이 '아예 없는' 고객의 건수·연체류만 0 (D8 합의에 따라 생략 가능). 비율·추세의 부분 결측은 NaN 유지."""
    df = df.copy()
    for flag, cols in ZERO_IF_NO_HISTORY.items():
        df.loc[df[flag] == 0, cols] = 0.0
    no_prev = df["PREV_APP_CNT"].isna()
    df.loc[no_prev, ["PREV_APP_CNT", "PREV_REFUSED_RT", "PREV_HIGH_YIELD_RT", "PREV_RECENT_180D_APP_CNT", "PREV_RECENT_180D_REFUSED_CNT"]] = 0.0
    df.loc[no_prev, "PREV_LAST_REFUSED_DAYS"] = 3000.0
    return df


def build_all(raw, ids=None, structural_zero=True):
    """우리 후보 피처 전부 (고객 1명 = 1행). ids: 대상 SK_ID_CURR 집합 (없으면 전체 신청자)."""
    app = app_features(raw)
    ids = set(app["SK_ID_CURR"]) if ids is None else set(ids)
    app = app[app["SK_ID_CURR"].isin(ids)]
    due = reconstruct_instalments(load_instalments(raw, ids))
    out = app
    for part in [bureau_features(raw, ids), pos_features(raw, ids), inst_features(due), prev_features(raw, ids), cc_features(raw, ids)]:
        out = out.merge(part, left_on="SK_ID_CURR", right_index=True, how="left")
    out["HAS_BUREAU"] = out["BUREAU_CNT"].notna().astype(np.int8)        # 이력 관측 플래그
    out["HAS_POS"] = out["POS_MONTHS_CNT"].notna().astype(np.int8)
    out["HAS_INST"] = out["INST_CNT"].notna().astype(np.int8)
    out["HAS_CREDIT_CARD"] = out["CC_DPD_MAX"].notna().astype(np.int8)
    return apply_structural_zero(out) if structural_zero else out


if __name__ == "__main__":
    RAW = "/content/raw/home-credit-default-risk"
    f = build_all(RAW)
    print(f.shape)
