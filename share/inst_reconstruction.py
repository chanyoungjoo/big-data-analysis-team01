"""
[공유용] 할부 납부 '회차 단위' 재구성 코드 — T-DACS (종은) → 찬영님
=====================================================================
pandas / numpy만 사용하는 독립 파일입니다. Colab에서 이 파일을 업로드한 뒤
    from inst_reconstruction import load_instalments, reconstruct_instalments, ...
으로 쓰거나, 셀에 그대로 붙여 넣어도 됩니다.

왜 회차 단위인가
- installments_payments.csv는 '납부 1건 = 1행'이라, 한 회차를 두 번에 나눠 내면 행이 2개가 됩니다.
  행 단위로 납부율(AMT_PAYMENT / AMT_INSTALMENT)을 계산하면 0.5, 0.5처럼 '덜 냈다'로 잡히고,
  행 평균을 내면 같은 회차가 여러 번 세어집니다. (v1에서는 이 문제로 납부율 평균이 8,482까지 왜곡됨)
- 그래서 (고객, 계약, 회차 버전, 회차 번호) 단위로 먼저 합산해 '회차 1개 = 1행'으로 만든 뒤 피처를 계산합니다.

처리 규칙
1) 같은 (고객, 계약, 회차 번호)에 회차 버전(NUM_INSTALMENT_VERSION)이 2개 이상 → 일정이 바뀐 모호한 회차라 제외
2) 같은 회차 안에서 약정일·약정액이 2개 이상 → 제외 (기록 충돌)
3) 약정일이 미래(> 0)이거나 약정액 ≤ 0 → 제외
4) 납부 기록 자체가 없는 행(지급일·지급액 모두 결측) = '신청 시점까지 미납' → 납부액 0, 마지막 납부일 = 0(신청일)
   그 밖의 비정상 행(지급일이 미래, 지급액 음수 등)이 섞인 회차는 제외
5) 분할 납부는 납부액을 합산하고, 지연 판단은 '마지막 납부일' 기준

검증: 이 코드의 결과는 T-DACS src/00_master_dataset.py의 build_installments_features와 같습니다(대조 완료).
"""
import numpy as np
import pandas as pd

INST_COLS = ["SK_ID_CURR", "SK_ID_PREV", "NUM_INSTALMENT_VERSION", "NUM_INSTALMENT_NUMBER",
             "DAYS_INSTALMENT", "DAYS_ENTRY_PAYMENT", "AMT_INSTALMENT", "AMT_PAYMENT"]


def safe_ratio(num, den, lo=None, hi=None):
    """분모 ≤ 0 이면 결측. 필요하면 [lo, hi]로 자름."""
    out = num.div(den.where(den > 0)).replace([np.inf, -np.inf], np.nan)
    return out.clip(lower=lo, upper=hi) if (lo is not None or hi is not None) else out


def load_instalments(raw_dir, ids=None):
    """raw_dir: home-credit-default-risk 폴더 경로. ids: 대상 SK_ID_CURR 집합(예: Level 3)."""
    inst = pd.read_csv(f"{raw_dir}/installments_payments.csv", usecols=INST_COLS,
                       dtype={"SK_ID_CURR": "int32", "SK_ID_PREV": "int32", "NUM_INSTALMENT_VERSION": "float32",
                              "NUM_INSTALMENT_NUMBER": "int16", "DAYS_INSTALMENT": "float32",
                              "DAYS_ENTRY_PAYMENT": "float32", "AMT_INSTALMENT": "float32", "AMT_PAYMENT": "float32"})
    return inst[inst["SK_ID_CURR"].isin(ids)].copy() if ids is not None else inst


def reconstruct_instalments(inst):
    """
    입력: installments_payments 원본(납부 1건 = 1행)
    출력: 회차 1개 = 1행 테이블
      due_day      약정 납부일 (신청일 기준 음수 일수)
      due_amt      약정 납부액
      paid_amt     실제 납부액 합계 (분할 납부 합산, 미납이면 0)
      last_pay_day 마지막 납부일 (미납이면 0 = 신청일)
      n_rows       원본 행 수 (2 이상이면 분할 납부)
      unpaid       신청 시점까지 미납인 회차 여부
      pay_ratio    납부율 = paid_amt / due_amt (0~2로 자름)
      shortfall_amt 덜 낸 금액 = max(due_amt - paid_amt, 0)
      dpd          연체 일수 = max(last_pay_day - due_day, 0)
      dbd          조기 납부 일수 = max(due_day - last_pay_day, 0)
      delay        지연 일수(부호 있음) = last_pay_day - due_day   (+ 늦게, − 일찍) ← 찬영님 DELAY의 회차 단위판
    """
    inst = inst.copy()
    keys = ["SK_ID_CURR", "SK_ID_PREV", "NUM_INSTALMENT_VERSION", "NUM_INSTALMENT_NUMBER"]
    inst["ambig_ver"] = (inst.groupby(["SK_ID_CURR", "SK_ID_PREV", "NUM_INSTALMENT_NUMBER"])["NUM_INSTALMENT_VERSION"]
                         .transform("nunique").gt(1))
    real_pay = (inst["DAYS_ENTRY_PAYMENT"].notna() & inst["DAYS_ENTRY_PAYMENT"].le(0)
                & inst["AMT_PAYMENT"].notna() & inst["AMT_PAYMENT"].ge(0))
    inst["known_pay"] = inst["AMT_PAYMENT"].where(real_pay)
    inst["known_day"] = inst["DAYS_ENTRY_PAYMENT"].where(real_pay)
    inst["unpaid_row"] = (inst["AMT_PAYMENT"].isna() & inst["DAYS_ENTRY_PAYMENT"].isna()).astype(np.int8)

    g = inst.groupby(keys, sort=False)
    due = g.agg(due_day=("DAYS_INSTALMENT", "first"), due_day_n=("DAYS_INSTALMENT", "nunique"),
                due_amt=("AMT_INSTALMENT", "first"), due_amt_n=("AMT_INSTALMENT", "nunique"),
                n_rows=("AMT_PAYMENT", "size"), valid_pay_cnt=("known_pay", "count"),
                unpaid_cnt=("unpaid_row", "sum"), last_pay_day=("known_day", "max"), ambig=("ambig_ver", "max"))
    due["paid_amt"] = g["known_pay"].sum(min_count=1)

    clear = ((~due["ambig"]) & due["due_day_n"].eq(1) & due["due_amt_n"].eq(1)
             & due["due_day"].le(0) & due["due_amt"].gt(0)
             & (due["valid_pay_cnt"] + due["unpaid_cnt"]).eq(due["n_rows"]))
    due = due[clear].reset_index()
    due["unpaid"] = due["paid_amt"].isna().astype(np.int8)
    due["paid_amt"] = due["paid_amt"].fillna(0.0)
    due["last_pay_day"] = due["last_pay_day"].fillna(0.0)

    due["pay_ratio"] = safe_ratio(due["paid_amt"], due["due_amt"], 0.0, 2.0)
    due["shortfall_amt"] = (due["due_amt"] - due["paid_amt"]).clip(lower=0.0)
    due["delay"] = due["last_pay_day"] - due["due_day"]
    due["dpd"] = due["delay"].clip(lower=0.0)
    due["dbd"] = (-due["delay"]).clip(lower=0.0)
    return due.drop(columns=["due_day_n", "due_amt_n", "valid_pay_cnt", "unpaid_cnt", "ambig"])


def _slope(df, x, y, group_keys, min_n=3):
    """그룹별 최소제곱 기울기 = (xy평균 − x평균·y평균) / (x²평균 − x평균²). 기록 min_n 미만이면 결측."""
    d = df[group_keys + [x, y]].dropna().copy()
    d["XY"], d["XX"] = d[x] * d[y], d[x] ** 2
    a = d.groupby(group_keys).agg(mx=(x, "mean"), my=(y, "mean"), mxy=("XY", "mean"), mxx=("XX", "mean"), n=(x, "size"))
    s = ((a["mxy"] - a["mx"] * a["my"]) / (a["mxx"] - a["mx"] ** 2)).replace([np.inf, -np.inf], np.nan)
    s[a["n"] < min_n] = np.nan
    return s


def slope_feature(df, x, y, name, by_contract=False, min_n=3):
    """
    by_contract=False: 고객의 모든 기록을 한 줄로 놓고 기울기 (찬영님 방식)
    by_contract=True : 계약(SK_ID_PREV)별 기울기를 구한 뒤 고객별 평균 (합의 항목 D6 후보)
    """
    if by_contract:
        s = _slope(df, x, y, ["SK_ID_CURR", "SK_ID_PREV"], min_n)
        return s.groupby(level="SK_ID_CURR").mean().rename(name)
    return _slope(df, x, y, ["SK_ID_CURR"], min_n).rename(name)


def regularity_features(due, by_contract=False):
    """
    찬영님 '거래 규칙성' 피처를 회차 단위 테이블(due)에서 다시 계산 (통합 규칙 3장).
    - INST_LATE_STD   : 회차별 연체 일수(dpd)의 표준편차
    - INST_UNDER_STD  : 회차별 min(납부율, 1)의 표준편차  ← 분할 납부가 더 이상 '덜 냄'으로 잡히지 않음
    - INST_DELAY_SLOPE: 약정일에 따른 지연 일수(delay, 부호 있음)의 기울기
    - INST_RATIO_SLOPE: 약정일에 따른 납부율의 기울기
    POS_DPD_SLOPE는 POS 테이블 기반이라 pos_dpd_slope()로 따로 계산합니다.
    """
    d = due.copy()
    d["under"] = d["pay_ratio"].clip(upper=1.0)
    f = d.groupby("SK_ID_CURR").agg(INST_LATE_STD=("dpd", "std"), INST_UNDER_STD=("under", "std"))
    f = f.join(slope_feature(d, "due_day", "delay", "INST_DELAY_SLOPE", by_contract))
    f = f.join(slope_feature(d, "due_day", "pay_ratio", "INST_RATIO_SLOPE", by_contract))
    return f


def pos_dpd_slope(raw_dir, ids=None, by_contract=False):
    """POS_DPD_SLOPE: 월(MONTHS_BALANCE)에 따른 POS 연체 일수(SK_DPD)의 기울기 (과거 월만 사용)."""
    pos = pd.read_csv(f"{raw_dir}/POS_CASH_balance.csv", usecols=["SK_ID_CURR", "SK_ID_PREV", "MONTHS_BALANCE", "SK_DPD"])
    if ids is not None:
        pos = pos[pos["SK_ID_CURR"].isin(ids)]
    pos = pos[pos["MONTHS_BALANCE"] < 0]
    return slope_feature(pos, "MONTHS_BALANCE", "SK_DPD", "POS_DPD_SLOPE", by_contract)


if __name__ == "__main__":
    # 사용 예시 (경로만 바꾸세요)
    RAW = "/content/raw/home-credit-default-risk"
    inst = load_instalments(RAW)
    due = reconstruct_instalments(inst)
    print("원본 행:", len(inst), "→ 회차:", len(due), "| 분할 납부 회차:", int((due.n_rows > 1).sum()),
          "| 미납 회차:", int(due.unpaid.sum()))
    reg = regularity_features(due, by_contract=False).join(pos_dpd_slope(RAW), how="outer")
    print(reg.describe().T)
