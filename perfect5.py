# ヴェロビ v336 試作版：1着特化・旧車券出力撤去（未学習係数）
# 以下の旧版履歴は維持した予想基盤の履歴。新しい公開出力は末尾のv336。
# v335mk: ガールズ／アドバンスの公開推奨を○→◎→▲△×（3連単3点）＋○→▲△×（2車単3点）へ変更。通常競輪・内部予想・保存は原本維持。
# v335mj: 通常6車立てにも公開冒頭形式を適用。選抜・買い目生成は変更しない。
# v335mh: 通常7車の公開表示を推奨買い目のみ冒頭配置。ケンは車券非表示、488R基準率表示。選抜・保存等は維持。
# v335mi: note用コピー欄で、公開本文に含まれるレース名・想定隊列の二重付与を防止。
# v335mg: 通常7車立ての券種推奨のみ変更。軸のヴェロビ評価◎→3連複、○→2車単、その他→ケン。既存×選抜・買い目は維持。
# v335mf: 通常7車立て最終×をヴェロビ評価×優先（重複時はデブリ個人スコア上位）へ変更。最終軸の通常評価印で2車複／3連複／ケン推奨を表示。
# v335me: 通常7車立ての相手2車を、軸・太陽・木星以外の4車から天体距離の最上位・最下位で選抜。
# v335md: 単騎中心で旧2列目が不足する場合に、軸最上位流れから補完。
# v335mbの旧選抜漏れ固定処理はv335meで撤去。
# 太陽・木星を保護し、天体距離最上位・最下位を選抜。3連複1軸4車流し6点／2車複4点。
# 7車立て以外・ガールズ・アドバンス・保存・引継ぎは原本を維持。
# ヴェロビ v335me（天体距離の最上位・最下位選抜／6点）
# 基準：v335lz。予想・軸・相手・3連複・他区分は維持し、通常競輪の2車系のみ2車複へ復帰。
# 【通常競輪】順流・渦・逆流、KO、内部スコア・天体配置、入力保存は原本維持。
# 【通常競輪・3連複】太陽＋惑星／木星＋衛星の2車平均と単騎個人評価で軸を選抜。
# 1列目＝惑星・衛星・単騎から選抜、検証3連複は1車－4車－2車（重複を除いて通常7点）。
# 惑星軸では太陽、衛星軸では木星を2列目にも追加。
# 単騎軸では3列目候補の個人評価上位1車を2列目にも追加。
# 【通常競輪・2車複】1列目の同じ軸と表示2列目4車の順序なし組（通常4点）。
# 【ガールズ／アドバンス】現行の専用処理を変更しない。
# 【公開表示】想定隊列／3流予測／ヴェロビ評価／妙味軸評価／宇宙論・天体配置／最終検証買目を維持。
# 【安全方針】保存・引継ぎ・既存入力・予想・全内部関数は未削除。未使用関数の削除は未実施。
# 【注意】外部のオッズ足切りは、このファイル内で新たに実装していない。

import json
import math
import re
import unicodedata
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from itertools import combinations, permutations
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd
import requests
import streamlit as st


# ==============================
# 偏差値T（車番→T）自動検出ユーティリティ
# ==============================
def _extract_car_t_map_from_obj(obj):
    """
    obj から「車番→偏差値T(dict)」を取り出す。
    - dict: {1: 52.3, "4": 47.1, ...}
    - Series: indexが車番
    - 1列DataFrame: indexが車番
    """
    if obj is None:
        return None

    # dict
    if isinstance(obj, dict) and obj:
        out = {}
        for k, v in obj.items():
            ks = "".join(ch for ch in str(k) if ch.isdigit())
            if not ks:
                continue
            try:
                out[ks] = 50.0 if v is None else float(v)
            except Exception:
                continue
        return out if out else None

    # pandas Series
    if isinstance(obj, pd.Series) and not obj.empty:
        out = {}
        for k, v in obj.to_dict().items():
            ks = "".join(ch for ch in str(k) if ch.isdigit())
            if not ks:
                continue
            try:
                out[ks] = 50.0 if v is None else float(v)
            except Exception:
                continue
        return out if out else None

    # pandas DataFrame（1列だけ偏差値が入ってる想定）
    if isinstance(obj, pd.DataFrame) and (not obj.empty):
        if obj.shape[1] >= 1:
            s = obj.iloc[:, 0]
            return _extract_car_t_map_from_obj(s)

    return None


# =========================================================
# 必須：グローバル共通部品（参照より先に必ず定義）
# =========================================================

def _digits_of_line(ln):
    s = "".join(ch for ch in str(ln) if ch.isdigit())
    return [int(ch) for ch in s] if s else []

# _PATTERNS をどこかで for で回しているなら、最低限ここで存在させる
_PATTERNS = []   # ← まず NameError を止めるための保険（本来は下で登録する）


# =========================================================
# 現行中核
# 1) ライン・順流／渦／逆流・KO評価
# 2) 流れ加重的中／妙味の単騎評価
# 3) 加重2車複21通り・加重3連複35通り
# 4) 3連単成立判定、または元5車三連複7点
# 5) note用の買い目・根拠・評価表
# =========================================================

# ==============================
# ページ設定
# ==============================
st.set_page_config(page_title="ヴェロビ：級別×日程ダイナミクス（5〜9車・買い目付き / 統合版）", layout="wide")

# ==============================
# 現行の流れ比率判定
# ==============================
def _select_recommended_style_by_flow_ratio(current_style, ratio_map):
    """
    v250: 流れ想定比率の単独1位を最終推奨流れにする。

    ・単独1位がある場合は、順流／逆流／渦の別を問わずその流れを採用。
    ・同率の場合は比率だけでは決められないため、直前までの推奨流れを維持。
    ・比率を取得できない場合も直前までの推奨流れを維持。
    """
    _styles = ("順流", "逆流", "渦")
    _current = str(current_style or "")
    _clean = {}

    try:
        for _style in _styles:
            _v = float((ratio_map or {}).get(_style, 0.0) or 0.0)
            if math.isfinite(_v) and _v >= 0.0:
                _clean[_style] = _v
    except Exception:
        return _current, tuple(), "流れ想定比率取得不可"

    if len(_clean) != len(_styles) or sum(_clean.values()) <= 0.0:
        return _current, tuple(), "流れ想定比率取得不可"

    _max_value = max(_clean.values())
    _top_styles = tuple(
        _style for _style in _styles
        if abs(float(_clean[_style]) - float(_max_value)) <= 1e-12
    )

    if len(_top_styles) == 1:
        return _top_styles[0], _top_styles, "流れ想定比率単独1位"

    return _current, _top_styles, "流れ想定比率同率のため既存判定維持"



# ==============================
# v178：開催場決まり手成績 → 会場決まり手補正
# ==============================
# 入力値はオッズパーク等の表をそのまま転記する想定。
# 補正量はコード側で作るため、後から係数だけ調整できる。

VENUE_KIMARITE_BASELINE = {
    "win_escape": 25.0,
    "win_sashi": 50.0,
    "win_makuri": 25.0,
    "sec_escape": 20.0,
    "sec_sashi": 30.0,
    "sec_makuri": 15.0,
    "sec_mark": 35.0,
}

def _pct_input_to_float(v, default=0.0):
    """13.9 / 13.9% / 0.139 のどれでも受ける。戻り値は％値。"""
    try:
        if v is None or v == "":
            return float(default)
        x = float(str(v).replace("%", "").strip())
        if 0.0 < x <= 1.0:
            x *= 100.0
        if not math.isfinite(x):
            return float(default)
        return float(clamp(x, 0.0, 100.0))
    except Exception:
        return float(default)

def _venue_kimarite_reliability(sample_count):
    """回数が少ない時は補正を弱める。150回以上は満額。"""
    try:
        n = int(float(sample_count or 0))
    except Exception:
        n = 0
    if n <= 0:
        return 0.0
    return float(clamp((n / 150.0) ** 0.5, 0.35, 1.0))

def _calc_venue_kimarite_role_bonus_map(stats, max_abs=0.35):
    """
    開催場決まり手成績から、ライン役割別の小幅補正を作る。
    head      : 逃げ/先行残り
    second    : 番手差し・2着マーク
    thirdplus : 後位マーク残り
    single    : 捲り/単騎一撃
    """
    # v331: 開催場決まり手補正は常時使用する。
    # UIのチェック状態や過去のsession_stateで無効化しない。
    if not isinstance(stats, dict):
        return {"head":0.0, "second":0.0, "thirdplus":0.0, "single":0.0}, 0.0, {}

    base = VENUE_KIMARITE_BASELINE
    rel = _venue_kimarite_reliability(stats.get("sample_count", 0))
    if rel <= 0.0:
        return {"head":0.0, "second":0.0, "thirdplus":0.0, "single":0.0}, 0.0, {}

    d = {
        k: _pct_input_to_float(stats.get(k, base[k]), base[k]) - base[k]
        for k in base.keys()
    }

    # 1%差を何ptに変換するか。
    # v180: 先頭車・番手車の補正だけv179比50%へ弱化。
    # v181: 3列目保護へ干渉させないため、thirdplus / single への会場決まり手補正は使わない。
    raw = {
        "head":      0.010*d["win_escape"] + 0.005*d["sec_escape"],
        "second":    0.010*d["win_sashi"]  + 0.005*d["sec_mark"] + 0.003*d["sec_sashi"],
        "thirdplus": 0.0,
        "single":    0.0,
    }

    role_bonus = {
        k: float(clamp(v * rel, -float(max_abs), float(max_abs)))
        for k, v in raw.items()
    }

    detail = {"diff": d, "raw": raw, "reliability": rel, "max_abs": float(max_abs)}
    return role_bonus, rel, detail

def _fmt_signed_pt(v):
    try:
        return f"{float(v):+.2f}pt"
    except Exception:
        return "+0.00pt"

def _apply_venue_kimarite_to_score_map(score_map, line_def, stats):
    """score_mapへ会場決まり手補正を常時小幅反映する。"""
    role_bonus, rel, detail = _calc_venue_kimarite_role_bonus_map(stats)
    reason_map = {}
    out = dict(score_map or {})

    for k in list(out.keys()):
        try:
            car = int(k)
            role = role_in_line(car, line_def) if isinstance(line_def, dict) else "single"
            if role not in role_bonus:
                role = "single"
            b = float(role_bonus.get(role, 0.0) or 0.0)
            out[k] = float(out.get(k, 0.0) or 0.0) + b
            reason_map[car] = f"{role}:{_fmt_signed_pt(b)}"
        except Exception:
            continue

    return out, role_bonus, rel, detail, reason_map

# ==============================
# 既存：風・会場・マスタ
# ==============================
# ==============================
# 既存：風・会場・マスタ
# ==============================
WIND_COEFF = {
    "左上": -0.03, "上": -0.05, "右上": -0.035,
    "左": +0.05,  "右": -0.05,
    "左下": +0.035, "下": +0.05, "右下": +0.035,
    "無風": 0.0
}
WIND_MODE = "directional"
WIND_SIGN = -1
WIND_GAIN = 3.0
WIND_CAP  = 0.10
WIND_ZERO = 1.5
SPECIAL_DIRECTIONAL_VELODROMES = {"弥彦"}

SESSION_HOUR = {"モーニング": 8, "デイ": 11, "ナイター": 18, "ミッドナイト": 22}
JST = timezone(timedelta(hours=9))

BASE_BY_KAKU = {"逃":1.58, "捲":1.65, "差":1.79, "マ":1.45}

KEIRIN_DATA = {
    "函館":{"bank_angle":30.6,"straight_length":51.3,"bank_length":400},
    "青森":{"bank_angle":32.3,"straight_length":58.9,"bank_length":400},
    "いわき平":{"bank_angle":32.9,"straight_length":62.7,"bank_length":400},
    "弥彦":{"bank_angle":32.4,"straight_length":63.1,"bank_length":400},
    "前橋":{"bank_angle":36.0,"straight_length":46.7,"bank_length":335},
    "取手":{"bank_angle":31.5,"straight_length":54.8,"bank_length":400},
    "宇都宮":{"bank_angle":25.8,"straight_length":63.3,"bank_length":500},
    "大宮":{"bank_angle":26.3,"straight_length":66.7,"bank_length":500},
    "西武園":{"bank_angle":29.4,"straight_length":47.6,"bank_length":400},
    "京王閣":{"bank_angle":32.2,"straight_length":51.5,"bank_length":400},
    "立川":{"bank_angle":31.2,"straight_length":58.0,"bank_length":400},
    "松戸":{"bank_angle":29.8,"straight_length":38.2,"bank_length":333},
    "川崎":{"bank_angle":32.2,"straight_length":58.0,"bank_length":400},
    "平塚":{"bank_angle":31.5,"straight_length":54.2,"bank_length":400},
    "小田原":{"bank_angle":35.6,"straight_length":36.1,"bank_length":333},
    "伊東":{"bank_angle":34.7,"straight_length":46.6,"bank_length":333},
    "静岡":{"bank_angle":30.7,"straight_length":56.4,"bank_length":400},
    "名古屋":{"bank_angle":34.0,"straight_length":58.8,"bank_length":400},
    "岐阜":{"bank_angle":32.3,"straight_length":59.3,"bank_length":400},
    "大垣":{"bank_angle":30.6,"straight_length":56.0,"bank_length":400},
    "豊橋":{"bank_angle":33.8,"straight_length":60.3,"bank_length":400},
    "富山":{"bank_angle":33.7,"straight_length":43.0,"bank_length":333},
    "松阪":{"bank_angle":34.4,"straight_length":61.5,"bank_length":400},
    "四日市":{"bank_angle":32.3,"straight_length":62.4,"bank_length":400},
    "福井":{"bank_angle":31.5,"straight_length":52.8,"bank_length":400},
    "奈良":{"bank_angle":33.4,"straight_length":38.0,"bank_length":333},
    "向日町":{"bank_angle":30.5,"straight_length":47.3,"bank_length":400},
    "和歌山":{"bank_angle":32.3,"straight_length":59.9,"bank_length":400},
    "岸和田":{"bank_angle":30.9,"straight_length":56.7,"bank_length":400},
    "玉野":{"bank_angle":30.6,"straight_length":47.9,"bank_length":400},
    "広島":{"bank_angle":32.527778,"straight_length":57.9,"bank_length":400},
    "防府":{"bank_angle":34.7,"straight_length":42.5,"bank_length":333},
    "高松":{"bank_angle":33.3,"straight_length":54.8,"bank_length":400},
    "小松島":{"bank_angle":29.8,"straight_length":55.5,"bank_length":400},
    "高知":{"bank_angle":24.5,"straight_length":52.0,"bank_length":500},
    "松山":{"bank_angle":34.0,"straight_length":58.6,"bank_length":400},
    "小倉":{"bank_angle":34.0,"straight_length":56.9,"bank_length":400},
    "久留米":{"bank_angle":31.5,"straight_length":50.7,"bank_length":400},
    "武雄":{"bank_angle":32.0,"straight_length":64.4,"bank_length":400},
    "佐世保":{"bank_angle":31.5,"straight_length":40.2,"bank_length":400},
    "別府":{"bank_angle":33.7,"straight_length":59.9,"bank_length":400},
    "熊本":{"bank_angle":34.3,"straight_length":60.3,"bank_length":400},
    "手入力":{"bank_angle":30.0,"straight_length":52.0,"bank_length":400},
}
# home_azimuth: ホーム側からバンク正面を見る絶対方位（北=0°／東=90°）。
# 屋外40場はコード内固定、前橋・小倉はドーム場のため無風固定。
# 方位は8方向単位で固定し、API絶対風向をホーム基準の上下左右へ変換する。
# 固定値は、各場の「B→H横風」に対応する絶対風向を、ホーム側→バンク正面の方位として採用する。
# v296再監査結果：防府=0°（北）、佐世保=135°（南東）。両場は同じ方位ではない。
VELODROME_MASTER_REVISION = "2026-08-02"
VELODROME_MASTER = {
    "函館":{"lat":41.777001,"lon":140.762957,"home_azimuth":90.0,"indoor":False},
    "青森":{"lat":40.797113,"lon":140.664490,"home_azimuth":45.0,"indoor":False},
    "いわき平":{"lat":37.045309,"lon":140.891459,"home_azimuth":315.0,"indoor":False},
    "弥彦":{"lat":37.707481,"lon":138.827637,"home_azimuth":90.0,"indoor":False},
    "前橋":{"lat":36.397276,"lon":139.057756,"home_azimuth":None,"indoor":True},
    "取手":{"lat":35.901804,"lon":140.056357,"home_azimuth":135.0,"indoor":False},
    "宇都宮":{"lat":36.573001,"lon":139.884288,"home_azimuth":225.0,"indoor":False},
    "大宮":{"lat":35.919624,"lon":139.634170,"home_azimuth":0.0,"indoor":False},
    "西武園":{"lat":35.769053,"lon":139.447220,"home_azimuth":0.0,"indoor":False},
    "京王閣":{"lat":35.643541,"lon":139.533912,"home_azimuth":225.0,"indoor":False},
    "立川":{"lat":35.703198,"lon":139.422558,"home_azimuth":180.0,"indoor":False},
    "松戸":{"lat":35.804533,"lon":139.910679,"home_azimuth":315.0,"indoor":False},
    "川崎":{"lat":35.528948,"lon":139.710735,"home_azimuth":180.0,"indoor":False},
    "平塚":{"lat":35.325323,"lon":139.362633,"home_azimuth":135.0,"indoor":False},
    "小田原":{"lat":35.250770,"lon":139.148460,"home_azimuth":0.0,"indoor":False},
    "伊東":{"lat":34.954718,"lon":139.092920,"home_azimuth":180.0,"indoor":False},
    "静岡":{"lat":34.972782,"lon":138.418922,"home_azimuth":135.0,"indoor":False},
    "名古屋":{"lat":35.175772,"lon":136.855025,"home_azimuth":225.0,"indoor":False},
    "岐阜":{"lat":35.414136,"lon":136.783714,"home_azimuth":180.0,"indoor":False},
    "大垣":{"lat":35.361332,"lon":136.628452,"home_azimuth":135.0,"indoor":False},
    "豊橋":{"lat":34.770280,"lon":137.417265,"home_azimuth":90.0,"indoor":False},
    "富山":{"lat":36.757271,"lon":137.234873,"home_azimuth":0.0,"indoor":False},
    "松阪":{"lat":34.564675,"lon":136.533881,"home_azimuth":135.0,"indoor":False},
    "四日市":{"lat":34.984933,"lon":136.645461,"home_azimuth":135.0,"indoor":False},
    "福井":{"lat":36.060798,"lon":136.199380,"home_azimuth":90.0,"indoor":False},
    "奈良":{"lat":34.703360,"lon":135.779077,"home_azimuth":180.0,"indoor":False},
    "向日町":{"lat":34.946608,"lon":135.698769,"home_azimuth":0.0,"indoor":False},
    "和歌山":{"lat":34.240481,"lon":135.170923,"home_azimuth":315.0,"indoor":False},
    "岸和田":{"lat":34.481514,"lon":135.393619,"home_azimuth":225.0,"indoor":False},
    "玉野":{"lat":34.497176,"lon":133.960688,"home_azimuth":90.0,"indoor":False},
    "広島":{"lat":34.355465,"lon":132.466965,"home_azimuth":45.0,"indoor":False},
    "防府":{"lat":34.066973,"lon":131.578636,"home_azimuth":0.0,"indoor":False},
    "高松":{"lat":34.345806,"lon":134.061962,"home_azimuth":0.0,"indoor":False},
    "小松島":{"lat":34.005107,"lon":134.594259,"home_azimuth":45.0,"indoor":False},
    "高知":{"lat":33.552468,"lon":133.532950,"home_azimuth":0.0,"indoor":False},
    "松山":{"lat":33.808411,"lon":132.742611,"home_azimuth":225.0,"indoor":False},
    "小倉":{"lat":33.872077,"lon":130.887759,"home_azimuth":None,"indoor":True},
    "久留米":{"lat":33.300938,"lon":130.544418,"home_azimuth":45.0,"indoor":False},
    "武雄":{"lat":33.183616,"lon":130.023074,"home_azimuth":135.0,"indoor":False},
    "佐世保":{"lat":33.155523,"lon":129.730690,"home_azimuth":135.0,"indoor":False},
    "別府":{"lat":33.322369,"lon":131.497860,"home_azimuth":90.0,"indoor":False},
    "熊本":{"lat":32.795915,"lon":130.740262,"home_azimuth":135.0,"indoor":False},
    "手入力":{"lat":None,"lon":None,"home_azimuth":None,"indoor":False},
}

# KO(勝ち上がり)関連
KO_GIRLS_SCALE = 0.0
KO_HEADCOUNT_SCALE = {5:0.6, 6:0.8, 7:1.0, 8:1.0, 9:1.0}
KO_GAP_DELTA = 0.007   # 0.010 → 0.007
KO_STEP_SIGMA = 0.35   # 0.4 → 0.35


# ◎ライン格上げ
LINE_BONUS_ON_TENKAI = {"優位"}
LINE_BONUS = {"second": 0.08, "thirdplus": 0.04}
LINE_BONUS_CAP = 0.10
# ==============================
# ユーティリティ
# ==============================
def clamp(x,a,b): return max(a, min(b, x))

def zscore_list(arr):
    arr = np.array(arr, dtype=float)
    m, s = float(np.mean(arr)), float(np.std(arr))
    return np.zeros_like(arr) if s==0 else (arr-m)/s

# ==============================
# H：最終ホーム地力補正
# ==============================
H_SCORE_SCALE = float(globals().get("H_SCORE_SCALE", 0.045))
H_SCORE_CAP   = float(globals().get("H_SCORE_CAP", 0.075))

def calc_h_score_map(H: dict, active_cars: list[int]) -> dict[int, float]:
    """
    Hをレース内z化して、車番ごとの相対H評価を作る。
    絶対値ではなく、そのレース内でHが高いか低いかを見る。
    """
    vals = np.array(
        [float(H.get(int(n), 0.0)) for n in active_cars],
        dtype=float
    )

    if len(vals) < 2:
        return {int(n): 0.0 for n in active_cars}

    mu = float(np.mean(vals))
    sd = float(np.std(vals))

    if sd < 1e-12:
        return {int(n): 0.0 for n in active_cars}

    return {
        int(n): float((float(H.get(int(n), 0.0)) - mu) / sd)
        for n in active_cars
    }


def h_home_bonus(no: int, role: str, H_Z: dict[int, float]) -> float:
    """
    H補正。
    ライン先頭・単騎を中心に加点。
    番手・三番手は薄く反映。
    """
    role_mult = {
        "head": 1.00,
        "single": 0.70,
        "second": 0.30,
        "thirdplus": 0.15,
    }.get(role, 0.20)

    raw = H_SCORE_SCALE * float(H_Z.get(int(no), 0.0)) * role_mult
    return round(clamp(raw, -H_SCORE_CAP, H_SCORE_CAP), 3)


def t_score_from_finite(values: np.ndarray, eps: float = 1e-9):
    """NaNを除いた母集団でT=50+10*(x-μ)/σを作り、NaNは50に置換して返す"""
    v = values.astype(float, copy=True)
    finite = np.isfinite(v)
    k = int(finite.sum())
    if k < 2:
        return np.full_like(v, 50.0), (float("nan") if k==0 else float(v[finite][0])), 0.0, k
    mu = float(np.mean(v[finite]))
    sd = float(np.std(v[finite], ddof=0))
    if (not np.isfinite(sd)) or sd < eps:
        return np.full_like(v, 50.0), mu, 0.0, k
    T = 50.0 + 10.0 * ((v - mu) / sd)
    T[~finite] = 50.0
    return T, mu, sd, k

def extract_car_list(s, n_cars=None):
    """
    ライン入力文字列から車番を抽出する。

    v179修正：
    ・単騎の「6」も [6] として必ず有効扱いする。
    ・2桁以上のラインだけを有効にする判定は行わない。
    ・出走数 n_cars では車番を制限しない。
      5車立てでも欠番あり入力を許可するため。
    ・同一ライン内の重複は先頭1回だけ残す。
    """
    cars = []
    seen = set()

    raw = "" if s is None else str(s)
    for ch in raw:
        if not ch.isdigit():
            continue
        v = int(ch)
        if 1 <= v <= 9 and v not in seen:
            cars.append(v)
            seen.add(v)

    return cars


def build_line_maps(lines):
    # 最大9ラインまで対応。単騎も1ライン。
    labels = "ABCDEFGHI"
    line_def = {}
    for i, lst in enumerate(lines):
        if not lst:
            continue
        label = labels[i] if i < len(labels) else f"L{i+1}"
        line_def[label] = list(lst)
    car_to_group = {c: g for g, mem in line_def.items() for c in mem}
    return line_def, car_to_group


def _format_lines_for_check(lines):
    """入力確認用：[[7,1,4],[5,3,2],[6]] → '714 / 532 / 6'"""
    try:
        parts = []
        for lst in lines:
            if not lst:
                continue
            parts.append("".join(str(int(x)) for x in lst))
        return " / ".join(parts) if parts else "—"
    except Exception:
        return "—"


def role_in_line(car, line_def):
    for g, mem in line_def.items():
        if car in mem:
            if len(mem) == 1:
                return 'single'
            idx = mem.index(car)
            return ['head', 'second', 'thirdplus'][idx] if idx < 3 else 'thirdplus'
    return 'single'
# =====================================================
# ラスト半周補正：番手差し・前で動ける上位補正
# =====================================================

LAST_HALF_ENABLE = True

# ラスト半周補正の全体上限
LAST_HALF_CAP = 0.050


def calc_last_half_role_bonus(
    role: str,
    kaku: str,
    tenscore: float,
    leader_tenscore: float,
    race_avg_tenscore: float,
    h_count: float = 0.0,
    b_count: float = 0.0,
    race_score_rank=None,
    ko_score_rank=None,
    tenkai_score_rank=None,
    top_third_limit: int = 3,
    scenario_top_count: int = 0,
    p1_rate=None,
    p2_rate=None,
    p3_rate=None,
):
    """
    ラスト半周〜ゴール前の個人戦補正。

    思想：
    ラスト半周までは団体戦。
    ラスト半周からは個人戦。
    そのため、位置ではなく「実際に着を取れる個人成績」で補正する。

    使用するもの：
    ・1着率
    ・2着内率
    ・3着内率

    使わないもの：
    ・番手位置だけの加点
    ・H/Bだけの加点
    ・自力だから加点
    ・単騎だから加点
    ・H主導3番手以降だから加点
    """

    if not LAST_HALF_ENABLE:
        return 0.0, []

    bonus = 0.0
    reasons = []

    try:
        role = str(role)

        def _rate(v):
            try:
                x = float(v)
                if x > 1.0:
                    x = x / 100.0
                return x
            except Exception:
                return None

        p1 = _rate(p1_rate)
        p2 = _rate(p2_rate)
        p3 = _rate(p3_rate)

        # ---------------------------------------------
        # 個人戦補正
        # ---------------------------------------------
        # 勝ち切れる個人力を強めに評価
        if p1 is not None and p1 >= 0.20:
            bonus += 0.025
            reasons.append(f"1着率{p1 * 100:.0f}%以上")

        # 2着内率は評価するが、1着率より軽くする
        if p2 is not None and p2 >= 0.30:
            bonus += 0.010
            reasons.append(f"2着内率{p2 * 100:.0f}%以上")

        # 3着内率は、2着内率もある場合だけ補正
        # 3着に残るだけの選手をラスト半周個人力として過大評価しない
        if (
            p3 is not None
            and p3 >= 0.40
            and p2 is not None
            and p2 >= 0.30
        ):
            bonus += 0.010
            reasons.append(f"3着内率{p3 * 100:.0f}%以上")

        # ---------------------------------------------
        # 役割別上限
        # 位置で加点はしない。
        # ただし3番手以降だけは暴走防止で上限を低くする。
        # ---------------------------------------------
        if role == "thirdplus":
            role_cap = 0.030
        else:
            role_cap = 0.050

        bonus = clamp(bonus, 0.0, role_cap)
        bonus = clamp(bonus, -LAST_HALF_CAP, LAST_HALF_CAP)

        if not reasons:
            reasons.append("補正なし")

        return round(float(bonus), 3), reasons

    except Exception as e:
        return 0.0, [f"ラスト半周補正エラー:{e}"]

# ==============================

# =====================================================
# 混戦度判定
#   平均得点ではなく、競走得点1位と2位の差で見る
#   High   = 上位差が大きく、順当寄り
#   Middle = 標準
#   Low    = 上位差が小さく、波乱気味
#
#   ※スコア補正には使わない。表示・検証用。
# =====================================================
def calc_race_compactness(ratings_val: dict, active_cars: list):
    vals = []

    for no in active_cars:
        try:
            v = float(ratings_val.get(int(no), 0.0))
            if v > 0:
                vals.append(v)
        except Exception:
            pass

    if len(vals) < 2:
        return {
            "label": "未判定",
            "top1": 0.0,
            "top2": 0.0,
            "top_gap": None,
        }

    vals = sorted(vals, reverse=True)

    top1 = vals[0]
    top2 = vals[1]
    top_gap = top1 - top2

    if top_gap >= 2.00:
        label = "順当寄り"
    elif top_gap >= 1.00:
        label = "標準"
    else:
        label = "波乱気味"

    return {
        "label": label,
        "top1": float(top1),
        "top2": float(top2),
        "top_gap": float(top_gap),
    }

# H：最終ホーム想定ライン
# ==============================
# v292 コメント補正
# ・前へ：最終ホーム位置だけを1ライン1回 +0.75
# ・補充出走：ライン2車換算勢力だけを1ライン1回 0.98倍
FRONT_HOME_LINE_BONUS = 0.75
SUPPLEMENT_LINE_FACTOR = 0.98
START_POSITION_CAR_STEP = 0.10

def _line_comment_checked(comment_map, members) -> bool:
    """車番キーがint／strのどちらでも、ライン内にチェック車がいるか判定する。"""
    mp = comment_map or {}
    for car in (members or []):
        try:
            no = int(car)
        except Exception:
            continue
        if bool(mp.get(no, mp.get(str(no), False))):
            return True
    return False

def calc_home_line_scores(line_def: dict, H: dict, B: dict, active_cars: list[int]) -> dict:
    """
    H = 最終ホーム先頭通過回数を使って、
    最終周回ホームで前に出やすいラインを評価する。
    「前へ」チェックがあるラインは、位置決めだけを1ライン1回加点する。
    ※本体KOスコアやライン2車換算勢力には混ぜない。
    """
    scores = {}

    for gid, members in line_def.items():
        mem = [int(x) for x in members if int(x) in active_cars]
        if not mem:
            continue

        head = mem[0]
        second = mem[1] if len(mem) >= 2 else None
        third = mem[2] if len(mem) >= 3 else None

        head_h = float(H.get(head, 0))
        second_h = float(H.get(second, 0)) if second is not None else 0.0
        third_h = float(H.get(third, 0)) if third is not None else 0.0

        # 単騎は自分のHをそのまま見る
        if len(mem) == 1:
            score = head_h
        else:
            # ライン先頭のHを主役、番手・三番手は補助
            score = head_h * 0.75 + second_h * 0.15 + third_h * 0.10

        # 同点時の微差用：Bをほんの少しだけ見る
        score += float(B.get(head, 0)) * 0.01

        # v292：「前へ」は個人能力ではなくライン位置だけを前へ動かす。
        # 同じラインに複数チェックがあっても加点は1回だけ。
        front_map = globals().get("front_comment", {}) or {}
        if _line_comment_checked(front_map, mem):
            score += float(FRONT_HOME_LINE_BONUS)

        scores[gid] = round(score, 3)

    return scores


def make_home_line_order(line_def: dict, H: dict, B: dict, active_cars: list[int]) -> list:
    """
    最終ホーム想定ライン順を返す。
    """
    scores = calc_home_line_scores(line_def, H, B, active_cars)

    return sorted(
        scores.keys(),
        key=lambda gid: scores.get(gid, 0.0),
        reverse=True
    )


def calc_velobi_queue_scores(line_def: dict, S: dict, active_cars: list[int]) -> dict:
    """
    v297：ライン構成を変えず、ライン全車の位置取り力から想定隊列を作る。

    ・Sを主成分とする。
    ・同程度のSなら、1番車がもっとも有利で車番が大きいほど不利とする。
    ・ライン先頭に固定せず、ライン内で最大の車をそのラインの代表値にする。
    """
    scores = {}
    for gid, members in (line_def or {}).items():
        mem = [int(x) for x in (members or []) if int(x) in (active_cars or [])]
        if not mem:
            continue
        member_scores = [
            float(S.get(car, S.get(str(car), 0.0)) or 0.0)
            + float(10 - car) * float(START_POSITION_CAR_STEP)
            for car in mem
        ]
        score = max(member_scores)
        front_map = globals().get("front_comment", {}) or {}
        if _line_comment_checked(front_map, mem):
            score += float(FRONT_HOME_LINE_BONUS)
        scores[gid] = round(score, 3)
    return scores


def make_velobi_queue_order(line_def: dict, S: dict, active_cars: list[int]) -> list:
    """単騎を先頭から除外し、非単騎ラインを先頭にした独自想定隊列を返す。"""
    scores = calc_velobi_queue_scores(line_def, S, active_cars)
    ranked = sorted(
        scores.keys(),
        key=lambda gid: (-float(scores.get(gid, 0.0)), str(gid)),
    )
    if len(ranked) <= 1:
        return ranked
    non_single = [gid for gid in ranked if len(line_def.get(gid, []) or []) >= 2]
    if not non_single:
        return ranked
    first_gid = non_single[0]
    return [first_gid] + [gid for gid in ranked if gid != first_gid]


SINGLE_FOLLOW_BONUS = float(globals().get("SINGLE_FOLLOW_BONUS", 0.10))


def calc_velobi_queue_position_bonus(line_def: dict, queue_order: list, active_cars: list[int]) -> dict:
    """
    ヴェロビ想定隊列のライン位置を、全所属車の基礎スコアへ直接反映する。

    先頭ラインを最有利とし、後ろのラインほど不利にする。
    ライン数が変わっても補正全体の中心が0付近になるよう順位を中央化し、
    1ライン当たり0.03、絶対値上限0.06の薄い補正に抑える。
    """
    order = [gid for gid in (queue_order or []) if gid in (line_def or {})]
    if not order:
        return {int(car): 0.0 for car in (active_cars or [])}

    center = (len(order) - 1) / 2.0
    car_bonus = {int(car): 0.0 for car in (active_cars or [])}
    single_follow_bonus_map = {}
    for rank_index, gid in enumerate(order):
        line_bonus = clamp((center - float(rank_index)) * 0.03, -0.06, 0.06)
        members = [int(car) for car in (line_def.get(gid, []) or [])]
        for car in members:
            car = int(car)
            if car in car_bonus:
                car_bonus[car] = round(float(line_bonus), 3)

        # v327：単騎の役割は変えず、直前の非単騎ラインへ追走できる展開選択だけを加点する。
        # 直前グループが単騎の場合は対象外とし、連続単騎へ補正を連鎖させない。
        if len(members) == 1 and rank_index >= 1:
            previous_gid = order[rank_index - 1]
            previous_members = [
                int(car) for car in (line_def.get(previous_gid, []) or [])
            ]
            if len(previous_members) >= 2:
                single_car = int(members[0])
                if single_car in car_bonus:
                    car_bonus[single_car] = round(
                        float(car_bonus.get(single_car, 0.0)) + float(SINGLE_FOLLOW_BONUS),
                        3,
                    )
                    single_follow_bonus_map[single_car] = float(SINGLE_FOLLOW_BONUS)

    globals()["SINGLE_FOLLOW_BONUS_MAP"] = dict(single_follow_bonus_map)
    return car_bonus


def format_home_line_order(line_def: dict, order: list) -> str:
    """
    A/B/Cなどのgid順を、実際のライン文字列に変換する。
    例：['B','C','A'] → 26　37　145
    """
    parts = []

    for gid in order:
        members = line_def.get(gid, [])
        if members:
            parts.append("".join(str(int(x)) for x in members))

    return "　".join(parts) if parts else "—"


# 単騎を全体的に抑える共通係数（あとでいじれるようにする）
SINGLE_NERF = float(globals().get("SINGLE_NERF", 0.85))  # 0.80〜0.88くらいで調整

def pos_coeff(role, line_factor):
    base_map = {
        'head':      1.00,
        'second':    0.72,   # 0.70→0.72に少し上げてライン2番手をちゃんと評価
        'thirdplus': 0.55,
        'single':    0.52,   # 0.90 → 0.52 にドンと落とす
    }
    base = base_map.get(role, 0.52)
    if role == 'single':
        base *= SINGLE_NERF      # ここでさらに細かく落とせる
    return base * line_factor


# 競走得点は順位別の例外処理を使わず、全車を同じ連続式でKO母集団へ反映する。
# 目標SDは本体スコアに対する寄与幅。極端値だけ±2.5SDで制限する。
KO_RATING_TARGET_SD = float(globals().get("KO_RATING_TARGET_SD", 0.07))
KO_RATING_Z_CAP = float(globals().get("KO_RATING_Z_CAP", 2.50))

def tenscore_correction(tenscores):
    vals = np.asarray(list(tenscores or []), dtype=float)
    n = int(vals.size)
    if n <= 1:
        return [0.0] * n

    finite = np.isfinite(vals)
    if int(finite.sum()) <= 1:
        return [0.0] * n

    mu = float(np.mean(vals[finite]))
    sd = float(np.std(vals[finite]))
    if sd <= 1e-9:
        return [0.0] * n

    out = []
    for value in vals:
        if not np.isfinite(value):
            out.append(0.0)
            continue
        z = clamp((float(value) - mu) / sd, -KO_RATING_Z_CAP, KO_RATING_Z_CAP)
        out.append(round(float(KO_RATING_TARGET_SD) * float(z), 6))
    return out

def track_effective_ratio(track_name: str,
                           alpha_goal: float = 0.50,
                           beta_corner: float = 0.25) -> float:
    d = KEIRIN_DATA.get(track_name)
    if not d:
        return 0.50
    lap  = float(d.get("bank_length", 400))
    home = float(d.get("straight_length", 52.0))
    if lap <= 0:
        return 0.50

    # バック直線を「みなし直線×2」と仮定すると、周長別の風補正が
    # 実在しない距離に左右される。マスターに存在する実測2項目だけで、
    # 標準400m（みなし直線52m）を0.50として緩やかに補正する。
    straight_ratio = home / lap
    ratio = 0.50 + 1.50 * (straight_ratio - (52.0 / 400.0))
    return clamp(ratio, 0.35, 0.65)


def wind_adjust(wind_dir, wind_speed, role, prof_escape):
    s = max(0.0, float(wind_speed))
    WIND_ZERO   = float(globals().get("WIND_ZERO", 0.0))
    WIND_SIGN   = float(globals().get("WIND_SIGN", 1.0))
    WIND_GAIN   = float(globals().get("WIND_GAIN", 1.0))
    WIND_CAP    = float(globals().get("WIND_CAP", 0.06))
    WIND_MODE   = globals().get("WIND_MODE", "scalar")
    WIND_COEFF  = globals().get("WIND_COEFF", {})
    SPECIAL_DIRECTIONAL_VELODROMES = globals().get("SPECIAL_DIRECTIONAL_VELODROMES", set())

    try:
        s_state_track = st.session_state.get("track", "")
    except Exception:
        s_state_track = ""

    # --- 風速→基礎量 ---
    if s <= WIND_ZERO:
        base = 0.0
    elif s <= 5.0:
        base = 0.006 * (s - WIND_ZERO)
    elif s <= 8.0:
        base = 0.021 + 0.008 * (s - 5.0)
    else:
        base = 0.045 + 0.010 * min(s - 8.0, 4.0)

    # --- 位置係数 ---
    pos = {'head':1.00,'second':0.85,'single':0.75,'thirdplus':0.65}.get(role, 0.75)

    # ===== ★ここ①：強風ほど番手・後位を不利にする =====
    wind01 = clamp((s - WIND_ZERO) / (8.0 - WIND_ZERO), 0.0, 1.0)
    track_ratio = track_effective_ratio(s_state_track)
    wind_eff01 = wind01 * track_ratio

    if role in ("second", "thirdplus"):
        pos *= (1.0 - 0.20 * wind_eff01)   # 最大20%だけ削る

    # --- 脚質（自力） ---
    prof = 0.35 + 0.65 * float(prof_escape)
    val = base * pos * prof

    # --- 風向き（既存） ---
    if (WIND_MODE == "directional") or (s >= 7.0 and s_state_track in SPECIAL_DIRECTIONAL_VELODROMES):
        wd = WIND_COEFF.get(wind_dir, 0.0)
        dir_term = clamp(
            s * wd * (0.30 + 0.70 * float(prof_escape)) * 0.6,
            -0.03, 0.03
        )
        val += dir_term

    # ===== ★ここ②：会場ごとに風の効きをスケール =====
    val *= clamp(track_ratio / 0.50, 0.60, 1.40)

    val = (val * float(WIND_SIGN)) * float(WIND_GAIN)
    return round(clamp(val, -float(WIND_CAP), float(WIND_CAP)), 3)


# === 直線ラスト200m（残脚）補正｜周長×みなし直線対応版 ======================
L200_ESC_PENALTY = float(globals().get("L200_ESC_PENALTY", -0.06))  # 先行は垂れやすい（基本）
L200_SASHI_BONUS = float(globals().get("L200_SASHI_BONUS", +0.03))  # 差しは伸びやすい
L200_MARK_BONUS  = float(globals().get("L200_MARK_BONUS",  +0.02))  # 追込は少し上げ

L200_GRADE_GAIN  = globals().get("L200_GRADE_GAIN", {
    "F2": 1.18, "F1": 1.10, "G": 1.05, "GIRLS": 0.95, "TOTAL": 1.00
})

# 33の短い直線だけを緩和し、伊東型（長い直線）は一律緩和から外す
L200_SHORT_GAIN_33   = float(globals().get("L200_SHORT_GAIN_33", 0.85))
L200_SHORT_GAIN_OTH  = float(globals().get("L200_SHORT_GAIN_OTH", 1.00))
L200_LONG_GAIN_MAX   = float(globals().get("L200_LONG_GAIN_MAX", 1.20))
L200_CAP             = float(globals().get("L200_CAP", 0.08))
L200_WET_GAIN        = float(globals().get("L200_WET_GAIN", 1.15))

# 33専用 成分別スケーリング
L200_33_ESC_MULT   = float(globals().get("L200_33_ESC_MULT", 0.80))  # 逃ペナ 20%縮小
L200_33_SASHI_MULT = float(globals().get("L200_33_SASHI_MULT", 0.85))# 差し  15%縮小
L200_33_MARK_MULT  = float(globals().get("L200_33_MARK_MULT", 0.90)) # 追込  10%縮小

def _grade_key_from_class(race_class: str) -> str:
    if "ガール" in race_class: return "GIRLS"
    if "Ｓ級" in race_class or "S級" in race_class: return "G"
    if "チャレンジ" in race_class: return "F2"
    if "Ａ級" in race_class or "A級" in race_class: return "F1"
    return "TOTAL"

def l200_adjust(role: str,
                straight_length: float,
                bank_length: float,
                race_class: str,
                prof_escape: float,    # 逃
                prof_sashi: float,     # 差
                prof_oikomi: float,    # マ
                is_wet: bool = False) -> float:
    """
    ラスト200mの“残脚”を脚質×バンク×グレードで調整した無次元値（±）を返す。
    ※ ENV合計（total_raw）には足さず、独立柱として z 化→anchor_score へ。
    """
    esc_term   = L200_ESC_PENALTY * float(prof_escape)
    sashi_term = L200_SASHI_BONUS * float(prof_sashi)
    mark_term  = L200_MARK_BONUS  * float(prof_oikomi)

    bank_m = float(bank_length)
    straight_m = float(straight_length)
    is_33 = bank_m <= 340.0
    if is_33:
        # 40m以下は従来の短走路補正、45m以上は通常補正。
        # これにより伊東（46.6m）を奈良・小田原型と同一処理しない。
        long33 = clamp((straight_m - 40.0) / 5.0, 0.0, 1.0)
        esc_term   *= L200_33_ESC_MULT   + (1.0 - L200_33_ESC_MULT)   * long33
        sashi_term *= L200_33_SASHI_MULT + (1.0 - L200_33_SASHI_MULT) * long33
        mark_term  *= L200_33_MARK_MULT  + (1.0 - L200_33_MARK_MULT)  * long33

    base = esc_term + sashi_term + mark_term

    if is_33:
        long33 = clamp((straight_m - 40.0) / 5.0, 0.0, 1.0)
        base *= L200_SHORT_GAIN_33 + (1.0 - L200_SHORT_GAIN_33) * long33
    else:
        base *= L200_SHORT_GAIN_OTH

    # 500mの長い直線では残脚差を弱めず、最大20%まで連続的に強める。
    # 逃げのマイナスと差し・マークのプラスを同時に拡大する。
    if bank_m >= 480.0:
        long_gain = 1.0 + 0.015 * max(0.0, straight_m - 50.0)
        base *= clamp(long_gain, 1.0, L200_LONG_GAIN_MAX)

    base *= float(L200_GRADE_GAIN.get(_grade_key_from_class(race_class), 1.0))

    if is_wet:
        base *= L200_WET_GAIN

    pos_factor = {'head':1.00,'second':0.85,'thirdplus':0.70,'single':0.80}.get(role, 0.80)
    base *= pos_factor

    return round(clamp(base, -float(L200_CAP), float(L200_CAP)), 3)


# --- ラインSBボーナス（33mは自動で半減） --------------------
def compute_lineSB_bonus(line_def, S, B, line_factor=1.0, exclude=None, cap=0.06, enable=True):
    """
    33m系（<=340）では自動で効きを半減:
      - LINE_SB_33_MULT（既定0.5）を line_factor に乗算
      - LINE_SB_CAP_33_MULT（既定0.5）を cap に乗算
    """
    if not enable or not line_def:
        return ({g: 0.0 for g in line_def.keys()} if line_def else {}), {}

    # 33かどうかの自動推定
    try:
        bank_len = st.session_state.get("bank_length", st.session_state.get("track_length", None))
    except Exception:
        bank_len = globals().get("BANK_LENGTH", None)

    eff_line_factor = float(line_factor)
    eff_cap = float(cap)

    if bank_len is not None:
        try:
            if float(bank_len) <= 340.0:
                mult = float(globals().get("LINE_SB_33_MULT", 0.50))
                capm = float(globals().get("LINE_SB_CAP_33_MULT", 0.50))
                eff_line_factor *= mult
                eff_cap *= capm
        except Exception:
            pass

    # ライン内の位置重み（単騎を下げる）
    w_pos_base = {
        "head":      1.00,
        "second":    0.55,
        "thirdplus": 0.38,
        "single":    0.34,
    }

    # ラインごとのS/B集計
    Sg = {}
    Bg = {}
    for g, mem in line_def.items():
        s = 0.0
        b = 0.0
        for car in mem:
            if exclude is not None and car == exclude:
                continue
            role = role_in_line(car, line_def)
            w = w_pos_base[role] * eff_line_factor
            s += w * float(S.get(car, 0))
            b += w * float(B.get(car, 0))
        Sg[g] = s
        Bg[g] = b

    # ラインごとの“強さ”スコア
    raw = {}
    for g in line_def.keys():
        s = Sg[g]
        b = Bg[g]
        ratioS = s / (s + b + 1e-6)
        raw[g] = (0.6 * b + 0.4 * s) * (0.6 + 0.4 * ratioS)

    # z化してボーナス化
    zz = zscore_list(list(raw.values())) if raw else []
    bonus = {}
    for i, g in enumerate(raw.keys()):
        bonus[g] = clamp(0.02 * float(zz[i]), -eff_cap, eff_cap)

    return bonus, raw


# ==============================
# KO Utilities（ここから下を1かたまりで）
# ==============================

def _role_of(car, mem):
    """ラインの中での役割を返す（head / second / thirdplus / single）"""
    if len(mem) == 1:
        return "single"
    idx = mem.index(car)
    return ["head", "second", "thirdplus"][idx] if idx < 3 else "thirdplus"


# KOでも、ライン強度でも、同じ位置重みを使う
LINE_W_POS = {
    "head":      1.00,
    "second":    0.55,
    "thirdplus": 0.38,
    "single":    0.34,
}


def _line_strength_raw(line_def, S, B, line_factor: float = 1.0) -> dict:
    """
    KOやトップ2ライン抽出で使う“生のライン強度”
    compute_lineSB_bonus と式をそろえてある
    """
    if not line_def:
        return {}

    w_pos = {k: v * float(line_factor) for k, v in LINE_W_POS.items()}

    raw: dict[str, float] = {}
    for g, mem in line_def.items():
        s = 0.0
        b = 0.0
        for c in mem:
            role = _role_of(c, mem)
            w = w_pos.get(role, 0.34)
            s += w * float(S.get(c, 0))
            b += w * float(B.get(c, 0))
        ratioS = s / (s + b + 1e-6)
        raw[g] = (0.6 * b + 0.4 * s) * (0.6 + 0.4 * ratioS)
    return raw


def _top2_lines(line_def, S, B, line_factor=1.0):
    """ラインの中から強い2本を取る"""
    raw = _line_strength_raw(line_def, S, B, line_factor)
    order = sorted(raw.keys(), key=lambda g: raw[g], reverse=True)
    return (order[0], order[1]) if len(order) >= 2 else (order[0], None) if order else (None, None)


def _extract_role_car(line_def, gid, role_name):
    """指定ラインのhead/secondを抜く"""
    if gid is None or gid not in line_def:
        return None
    mem = line_def[gid]
    if role_name == "head":
        return mem[0] if len(mem) >= 1 else None
    if role_name == "second":
        return mem[1] if len(mem) >= 2 else None
    return None


def _ko_order(v_base_map,
              line_def,
              S,
              B,
              line_factor: float = 1.0,
              gap_delta: float = 0.007):
    """
    KO用の並びを作る
    1) 上2ラインのhead
    2) 上2ラインのsecond
    3) 残りのラインの残りをスコア順
    4) その他の車番
    同じライン内でスコア差が gap_delta 以内なら寄せる
    """
    cars = list(v_base_map.keys())

    # ラインが無いときはふつうにスコア順
    if not line_def or len(line_def) < 1:
        return [c for c, _ in sorted(v_base_map.items(), key=lambda x: x[1], reverse=True)]

    g1, g2 = _top2_lines(line_def, S, B, line_factor)

    head1 = _extract_role_car(line_def, g1, "head")
    head2 = _extract_role_car(line_def, g2, "head")
    sec1  = _extract_role_car(line_def, g1, "second")
    sec2  = _extract_role_car(line_def, g2, "second")

    others: list[int] = []
    if g1:
        mem = line_def[g1]
        if len(mem) >= 3:
            others += mem[2:]
    if g2:
        mem = line_def[g2]
        if len(mem) >= 3:
            others += mem[2:]
    for g, mem in line_def.items():
        if g not in {g1, g2}:
            others += mem

    order: list[int] = []

    # 1) headをスコア順で
    head_pair = [x for x in [head1, head2] if x is not None]
    order += sorted(head_pair, key=lambda c: v_base_map.get(c, -1e9), reverse=True)

    # 2) secondをスコア順で
    sec_pair = [x for x in [sec1, sec2] if x is not None]
    order += sorted(sec_pair, key=lambda c: v_base_map.get(c, -1e9), reverse=True)

    # 3) 残りラインの残り（重複を落とす）
    others = list(dict.fromkeys([c for c in others if c is not None]))
    others_sorted = sorted(others, key=lambda c: v_base_map.get(c, -1e9), reverse=True)
    order += [c for c in others_sorted if c not in order]

    # 4) まだ出てない車を最後に
    for c in cars:
        if c not in order:
            order.append(c)

    # ライン内の小差詰め
    def _same_group(a, b):
        if a is None or b is None:
            return False
        ga = next((g for g, mem in line_def.items() if a in mem), None)
        gb = next((g for g, mem in line_def.items() if b in mem), None)
        return ga is not None and ga == gb

        i = 0
    while i < len(order) - 2:
        a, b, c = order[i], order[i + 1], order[i + 2]
        if _same_group(a, b):
            vx = v_base_map.get(b, 0.0) - v_base_map.get(c, 0.0)
            # b と c の差が小さいなら入れ替えて “寄せる”
            if vx >= -gap_delta:
                order[i + 1], order[i + 2] = order[i + 2], order[i + 1]
        i += 1

    return order


def apply_anchor_line_bonus(score_raw: dict[int, float],
                            line_of: dict[int, str],   # ★ int→str に直す
                            role_map: dict[int, str],
                            anchor: int,
                            tenkai: str) -> dict[int, float]:


    a_line = line_of.get(anchor, None)
    is_on = (tenkai in LINE_BONUS_ON_TENKAI) and (a_line is not None)
    score_adj: dict[int, float] = {}
    for i, s in score_raw.items():
        bonus = 0.0
        if is_on and line_of.get(i) == a_line and i != anchor:
            role = role_map.get(i, "single")
            bonus = min(max(0.0, LINE_BONUS.get(role, 0.0)), LINE_BONUS_CAP)
        score_adj[i] = s + bonus
    return score_adj



# ==============================
# 風の自動取得（Open-Meteo / 時刻固定）
# 風速＋絶対風向を必須取得し、ホーム基準の相対8方向へ変換する
# ==============================
WIND_DIRECTION_OPTIONS = ["無風", "左上", "上", "右上", "左", "右", "左下", "下", "右下"]


def _normalize_azimuth(deg):
    """方位角を0度以上360度未満へ正規化する。"""
    x = float(deg)
    if not math.isfinite(x):
        raise ValueError("方位角が数値ではありません")
    return x % 360.0


def absolute_wind_compass_label(wind_from_deg):
    """API絶対風向を8方位表示へ変換する（風が吹いてくる方位）。"""
    labels = ("北", "北東", "東", "南東", "南", "南西", "西", "北西")
    deg = _normalize_azimuth(wind_from_deg)
    idx = int(((deg + 22.5) % 360.0) // 45.0)
    return labels[idx]


def wind_from_degree_to_home_direction(wind_from_deg, home_azimuth):
    """
    APIの絶対風向を、ホーム側からバンク正面を見た相対8方向へ変換する。

    home_azimuth:
        ホーム側からバンク正面を見る絶対方位。北=0度、東=90度。
    戻り値:
        (左上／上／右上／左／右／左下／下／右下, 相対角度)
    """
    wind_deg = _normalize_azimuth(wind_from_deg)
    home_deg = _normalize_azimuth(home_azimuth)
    relative_deg = (wind_deg - home_deg) % 360.0
    labels = ("上", "右上", "右", "右下", "下", "左下", "左", "左上")
    idx = int(((relative_deg + 22.5) % 360.0) // 45.0)
    return labels[idx], relative_deg



@st.cache_data(ttl=3600, show_spinner=False)
def fetch_openmeteo_hour(lat, lon, target_dt_naive):
    """
    Open-Meteoから同一時刻の風速＋風向を必須取得する。
    同じ場・同じ日時は1時間キャッシュして429を避ける。
    """
    d = target_dt_naive.strftime("%Y-%m-%d")
    base = "https://api.open-meteo.com/v1/forecast"
    params = {
        "latitude": round(float(lat), 5),
        "longitude": round(float(lon), 5),
        "hourly": "wind_speed_10m,wind_direction_10m,precipitation,weather_code",
        "timezone": "Asia/Tokyo",
        "wind_speed_unit": "ms",
        "start_date": d,
        "end_date": d,
    }

    try:
        r = requests.get(base, params=params, timeout=15)
        r.raise_for_status()
        payload = r.json()
        hourly = payload.get("hourly", {}) or {}
        units = payload.get("hourly_units", {}) or {}
        times = [datetime.fromisoformat(t) for t in hourly.get("time", [])]

        if not times:
            raise RuntimeError("時刻データが空です")

        diffs = [abs((t - target_dt_naive).total_seconds()) for t in times]
        k = int(np.argmin(diffs))

        speed_values = hourly.get("wind_speed_10m", [])
        direction_values = hourly.get("wind_direction_10m", [])
        precipitation_values = hourly.get("precipitation", [])
        weather_code_values = hourly.get("weather_code", [])

        if k >= len(speed_values) or speed_values[k] is None:
            raise RuntimeError("風速データを取得できませんでした")
        if k >= len(direction_values) or direction_values[k] is None:
            raise RuntimeError("風向データを取得できませんでした")

        speed = float(speed_values[k])
        wind_from_deg = _normalize_azimuth(direction_values[k])
        if not math.isfinite(speed):
            raise RuntimeError("風速データが不正です")

        speed_unit = str(units.get("wind_speed_10m", "")).strip().lower()
        if speed_unit in {"km/h", "kmh"}:
            speed /= 3.6
        elif speed_unit not in {"", "m/s", "ms"}:
            raise RuntimeError(f"未対応の風速単位です：{speed_unit}")

        precip = (
            float(precipitation_values[k])
            if k < len(precipitation_values) and precipitation_values[k] is not None
            else 0.0
        )
        weather_code = (
            int(weather_code_values[k])
            if k < len(weather_code_values) and weather_code_values[k] is not None
            else None
        )

        return {
            "time": times[k],
            "speed_ms": speed,
            "deg": wind_from_deg,
            "precipitation": precip,
            "weather_code": weather_code,
            "diff_min": diffs[k] / 60.0,
        }

    except requests.exceptions.HTTPError as exc:
        if getattr(exc.response, "status_code", None) == 429:
            raise RuntimeError(
                "Open-Meteoの取得制限中です。少し時間を空けるか、風速と風向を手入力してください。"
            )
        raise RuntimeError(f"Open-Meteo取得失敗：{exc}")
    except Exception as exc:
        raise RuntimeError(f"Open-Meteo取得失敗：{exc}")

# ==============================
# サイドバー：開催情報 / バンク・風・頭数
# ==============================

# --- 会場差分（全会場の中央値を中立基準）ヘルパー（このブロック内に自己完結）

# v335jz: 会場基準統計は実在42場のみ。手入力の仮値は母集団から除外。
_V335JZ_REAL_TRACKS = [k for k in KEIRIN_DATA if k != "手入力"]
_ALL_L  = np.array([KEIRIN_DATA[k]["straight_length"] for k in _V335JZ_REAL_TRACKS], float)
_ALL_TH = np.array([KEIRIN_DATA[k]["bank_angle"]      for k in _V335JZ_REAL_TRACKS], float)
_ALL_C  = np.array([KEIRIN_DATA[k]["bank_length"]     for k in _V335JZ_REAL_TRACKS], float)
_ALL_R  = _ALL_L / np.maximum(_ALL_C, 1.0)

TH_STD = float(np.median(_ALL_TH))
L_STD  = float(np.median(_ALL_L))
C_STD  = float(np.median(_ALL_C))
R_STD  = float(np.median(_ALL_R))

SIG_L  = float(np.std(_ALL_L))  if np.std(_ALL_L)  > 1e-9 else 1.0
SIG_TH = float(np.std(_ALL_TH)) if np.std(_ALL_TH) > 1e-9 else 1.0
SIG_R  = float(np.std(_ALL_R))  if np.std(_ALL_R)  > 1e-9 else 1.0

def venue_z_terms(straight_length: float, bank_angle: float, bank_length: float):
    bl = max(float(bank_length), 1.0)
    zL_abs = (float(straight_length) - L_STD) / SIG_L
    zL_rel = ((float(straight_length) / bl) - R_STD) / SIG_R
    # 絶対長と周長に対する直線比率を併用。伊東型333と短直線333を分離する。
    zL  = 0.55 * zL_abs + 0.45 * zL_rel
    zTH = (float(bank_angle)      - TH_STD) / SIG_TH
    # 333/400/500の三値化をやめ、400mからの距離差を連続値で扱う。
    dC = clamp((bl - 400.0) / 100.0, -0.70, 1.00)
    return zL, zTH, dC

def venue_mix(zL, zTH, dC):
    # 早期の±1張り付きを避け、会場差を滑らかに残す。
    raw = 0.50*zTH - 0.35*zL - 0.30*dC
    return float(np.tanh(raw / 1.50))


# ==============================
# ★ 風取得ユーティリティ（名前衝突を解消）
# ==============================

# 1) 取得ターゲット時刻を作る（JST基準・tzなしdatetime）
def build_openmeteo_target_dt(jst_date, race_slot: str):
    h = SESSION_HOUR.get(race_slot, 11)
    if isinstance(jst_date, datetime):
        jst_date = jst_date.date()
    try:
        y, m, d = jst_date.year, jst_date.month, jst_date.day
    except Exception:
        dt = pd.to_datetime(str(jst_date))
        y, m, d = dt.year, dt.month, dt.day
    return datetime(y, m, d, h, 0, 0)


# ==============================
# UI
# ==============================
st.sidebar.header("開催情報 / バンク・風・頭数")
n_cars = st.sidebar.selectbox("出走数（5〜9）", [5,6,7,8,9], index=2)

track_names = list(KEIRIN_DATA.keys())
track = st.sidebar.selectbox(
    "競輪場（プリセット）",
    track_names,
    index=track_names.index("川崎") if "川崎" in track_names else 0
)
info = KEIRIN_DATA[track]
st.session_state["track"] = track

# v335bp：会場別マスタ判定に必要な開催区分・級別を先に確定する。
race_time = st.sidebar.selectbox(
    "開催区分（天候取得時刻用）",
    ["モーニング", "デイ", "ナイター", "ミッドナイト"],
    index=1,
    key="race_time",
)
race_class = st.sidebar.selectbox(
    "級別",
    ["Ｓ級", "Ａ級", "Ａ級チャレンジ", "ガールズ", "アドバンス"],
    index=0,
    key="race_class",
)
st.sidebar.caption("ロジック版：v335ho")

# ==============================
# v335bc: サイドバー会場評価を過去のA/B/C/D表示へ復帰
# ※表示専用。予想順位・券種・買い目生成には一切使用しない。
# ==============================
_V335X_RECOMMEND_A_TRACKS = {
    "名古屋", "別府", "松山", "小倉",
}

_V335X_RECOMMEND_B_TRACKS = {
    "岸和田", "京王閣", "武雄", "佐世保", "小田原", "豊橋",
    "大垣", "和歌山", "立川", "熊本", "松戸", "松阪",
}

_V335X_RECOMMEND_C_TRACKS = {
    "高知", "いわき平", "弥彦", "西武園", "平塚", "青森", "玉野",
}

_V335X_RECOMMEND_D_TRACKS = {
    "四日市", "川崎", "小松島", "岐阜", "前橋", "宇都宮",
    "防府", "広島", "伊東", "静岡", "奈良",
}

_V335X_UNCLASSIFIED_TRACKS = {
    "函館", "取手", "大宮", "富山", "福井", "向日町", "高松", "久留米",
}


# ==============================
# v335bp: 会場×開催区分×級別×車立てマスタ
# ==============================
# ここへ各会場のスクリーンショット集計を順次追加する。
# ・kimarite：開催場決まり手補正へ自動投入
# ・exacta_rows / trifecta_rows：実車番の出目、回数、平均配当を生データで保持
# ・car_stats：車番別成績。現時点では保存用で、予想順位へ直接は混ぜない
#
# ROI(%) = 回数 × 平均配当 ÷ 母数
# 例：7→1、10回、平均8,353円、N=711 → 10×8353÷711 = 117.5%
#
# 注意：実車番出目は評価順位へ変換しない。
# ヴェロビは「その日の支持度（金/銀）」を判定するだけで、買い目の車番・順序を変更しない。

def _v335bp_profile_class_key(race_class_name):
    _cls = str(race_class_name or "").strip()
    if _cls in ("Ａ級", "Ａ級チャレンジ"):
        return "A級系"
    if _cls == "Ｓ級":
        return "S級"
    if _cls in ("ガールズ", "アドバンス"):
        return _cls
    return _cls


_V335BP_VENUE_PROFILE_DB = {
    ("京王閣", "ミッドナイト", "A級系", 7): {
        "label": "京王閣｜ミッドナイト｜A級＋A級チャレンジ｜7車",
        "source_note": "OddsPark長期集計（ユーザー提供画像）",
        "N": 711,
        "kimarite": {
            "enabled": True,
            "win_escape": 26.6,
            "win_sashi": 47.4,
            "win_makuri": 26.2,
            "sec_escape": 22.9,
            "sec_sashi": 26.4,
            "sec_makuri": 10.0,
            "sec_mark": 40.6,
            "sample_count": 711,
        },
        "car_stats": {
            1: {"win_rate": 40.6, "quinella_rate": 61.8, "trio_rate": 76.9, "N": 709, "finish": (288, 150, 107, 164)},
            2: {"win_rate": 22.1, "quinella_rate": 46.3, "trio_rate": 61.5, "N": 709, "finish": (157, 171, 108, 273)},
            3: {"win_rate": 12.7, "quinella_rate": 32.2, "trio_rate": 48.4, "N": 711, "finish": (90, 139, 115, 367)},
            4: {"win_rate": 8.5, "quinella_rate": 22.7, "trio_rate": 40.0, "N": 710, "finish": (60, 101, 123, 426)},
            5: {"win_rate": 7.9, "quinella_rate": 17.2, "trio_rate": 32.1, "N": 711, "finish": (56, 66, 106, 483)},
            6: {"win_rate": 4.7, "quinella_rate": 11.9, "trio_rate": 24.3, "N": 708, "finish": (33, 51, 88, 536)},
            7: {"win_rate": 4.1, "quinella_rate": 8.7, "trio_rate": 17.6, "N": 711, "finish": (29, 33, 63, 586)},
        },
        "exacta_rows": (
            ((1, 2), 98, 514),
            ((1, 3), 69, 652),
            ((2, 1), 65, 670),
            ((1, 4), 54, 835),
            ((2, 3), 37, 1757),
            ((3, 1), 31, 1574),
            ((1, 5), 29, 1196),
            ((3, 2), 27, 1384),
            ((2, 4), 23, 2070),
            ((1, 6), 23, 1231),
            ((4, 2), 17, 3224),
            ((4, 1), 17, 2252),
            ((5, 1), 16, 2081),
            ((1, 7), 13, 2030),
            ((5, 3), 12, 6307),
            ((3, 5), 12, 4958),
            ((5, 2), 12, 4939),
            ((3, 4), 12, 4693),
            ((2, 5), 12, 1967),
            ((7, 1), 10, 8353),
            ((2, 6), 10, 6326),
            ((6, 1), 10, 5794),
            ((6, 2), 9, 3587),
        ),
        "trifecta_rows": (
            ((1, 2, 4), 25, 1416),
            ((2, 1, 3), 25, 1180),
            ((1, 2, 5), 24, 3146),
            ((1, 2, 3), 23, 1900),
            ((1, 4, 2), 22, 2971),
            ((1, 3, 2), 22, 2329),
            ((1, 3, 4), 19, 1968),
            ((2, 3, 1), 17, 3029),
            ((1, 4, 3), 16, 2372),
            ((3, 1, 2), 14, 4957),
            ((1, 2, 7), 13, 3900),
            ((1, 3, 6), 13, 3588),
            ((1, 2, 6), 13, 1908),
            ((1, 3, 5), 12, 4873),
            ((2, 1, 7), 11, 4787),
            ((2, 1, 4), 11, 3104),
            ((3, 2, 1), 10, 2401),
            ((2, 4, 1), 9, 5332),
            ((2, 1, 5), 9, 4012),
            ((2, 1, 6), 9, 2932),
            ((4, 2, 1), 8, 9550),
            ((2, 3, 4), 8, 6950),
            ((3, 2, 5), 8, 6210),
        ),
    },
}


def _v335bp_get_venue_profile(track_name=None, race_time_name=None, race_class_name=None, field_n=None):
    _track = str(track_name or globals().get("track") or globals().get("place") or "").strip()
    _time = str(race_time_name or globals().get("race_time", "") or "").strip()
    _class_key = _v335bp_profile_class_key(
        race_class_name or globals().get("race_class", "")
    )
    try:
        _field_n = int(field_n or globals().get("n_cars", 0) or 0)
    except Exception:
        _field_n = 0

    _key = (_track, _time, _class_key, _field_n)

    # v335bu：現在のサイドバー入力が同一条件なら最優先で使用。
    _manual = globals().get("_V335BU_ACTIVE_MANUAL_PROFILE", None)
    if isinstance(_manual, dict):
        _manual_key = tuple(_manual.get("_profile_key", tuple()) or tuple())
        if _manual_key == _key:
            return _manual

    return _V335BP_VENUE_PROFILE_DB.get(_key)


def _v335bp_expected_value_candidates(profile, threshold=100.0):
    """会場マスタの生出目から、推定ROIがthresholdを超える実車券だけ抽出する。"""
    if not isinstance(profile, dict):
        return []
    try:
        _N = int(profile.get("N", 0) or 0)
    except Exception:
        _N = 0
    if _N <= 0:
        return []

    _rows = []
    for _kind, _key in (("2車単", "exacta_rows"), ("3連単", "trifecta_rows")):
        for _raw in tuple(profile.get(_key, tuple()) or tuple()):
            try:
                _ticket, _H, _avg = _raw
                _ticket = tuple(int(x) for x in _ticket)
                _H = int(_H)
                _avg = float(_avg)
                # ROI(%) = (H×平均配当)/(N×100)×100 = H×平均配当/N
                _roi = (float(_H) * float(_avg)) / float(_N)
                if _roi > float(threshold):
                    _rows.append({
                        "kind": _kind,
                        "ticket": _ticket,
                        "N": _N,
                        "H": _H,
                        "avg_pay": _avg,
                        "roi": _roi,
                    })
            except Exception:
                continue

    _rows.sort(key=lambda r: (-float(r.get("roi", 0.0)), -int(r.get("H", 0))))
    return _rows



# ==============================
# v335br: 序盤ライン → 最終個人 の想定的中率モデル
# ==============================

def _v335br_safe_float(v, default=0.0):
    try:
        x = float(v)
        return x if math.isfinite(x) else float(default)
    except Exception:
        return float(default)


def _v335br_car_line_info(cars):
    """各車の所属ラインkey・メンバー・役割を返す。"""
    _cars = tuple(int(x) for x in (cars or tuple()))
    _line_def = globals().get("line_def", {}) or {}
    _out = {}
    _used = set()

    for _gid, _mem in (_line_def or {}).items():
        _members = [int(x) for x in (_mem or []) if int(x) in _cars]
        if not _members:
            continue
        _key = "".join(str(int(x)) for x in _members)
        for _car in _members:
            _out[int(_car)] = {
                "gid": str(_gid),
                "key": _key,
                "members": tuple(_members),
                "role": role_in_line(int(_car), _line_def),
            }
            _used.add(int(_car))

    # 未所属車があれば単騎として補完
    for _car in _cars:
        if int(_car) in _used:
            continue
        _out[int(_car)] = {
            "gid": f"S{int(_car)}",
            "key": str(int(_car)),
            "members": (int(_car),),
            "role": "single",
        }
    return _out


def _v335br_normalized_line_share(cars, car_line_info):
    """
    現行ヴェロビのライン勢力比を利用。
    未取得時はラインごと均等。ライン人数では増額しない。
    """
    _cars = tuple(int(x) for x in (cars or tuple()))
    _src = globals().get("LINE_STRENGTH_SHARE_MAP", {}) or {}
    _line_keys = []
    for _car in _cars:
        _info = car_line_info.get(int(_car), {}) or {}
        _key = str(_info.get("key", "") or "")
        if _key and _key not in _line_keys:
            _line_keys.append(_key)

    if not _line_keys:
        return {}

    _raw = {}
    for _key in _line_keys:
        _raw[_key] = max(
            0.0,
            _v335br_safe_float(
                _src.get(_key, _src.get(str(_key), 0.0)),
                0.0,
            ),
        )

    _total = sum(_raw.values())
    if _total <= 0.0:
        _eq = 1.0 / float(len(_line_keys))
        return {_key: _eq for _key in _line_keys}

    return {_key: float(_raw[_key]) / float(_total) for _key in _line_keys}


def _v335br_score_factor_map(cars, final_order):
    """
    最終個人KOスコアをレース内z化し exp(z) へ変換。
    後段で車番着率・脚質適合と幾何平均するため、単独で支配しにくい。
    """
    _cars = tuple(int(x) for x in (cars or tuple()))
    _score_map = globals().get("KO_SCORE_MAP_FOR_SANTEN", {}) or {}
    _rank = {int(c): i for i, c in enumerate((final_order or tuple()), start=1)}

    _vals = []
    for _car in _cars:
        _v = _v335br_safe_float(
            _score_map.get(int(_car), _score_map.get(str(int(_car)), 0.0)),
            0.0,
        )
        _vals.append((int(_car), float(_v)))

    _nums = [v for _, v in _vals]
    if not _nums:
        return {}

    _mu = sum(_nums) / float(len(_nums))
    _var = sum((v - _mu) ** 2 for v in _nums) / float(len(_nums))
    _sd = math.sqrt(max(_var, 0.0))

    _out = {}
    for _car, _v in _vals:
        if _sd > 1e-12:
            _z = (_v - _mu) / _sd
            _z = max(-2.0, min(2.0, float(_z)))
            _factor = math.exp(_z)
        else:
            # スコア同一なら最終着順を弱いタイブレークとしてだけ利用
            _r = int(_rank.get(int(_car), len(_cars)))
            _factor = 1.0 + max(0.0, (len(_cars) - _r)) * 1e-6
        _out[int(_car)] = max(float(_factor), 1e-9)
    return _out


def _v335br_car_number_position_factor(profile, cars, finish_pos):
    """
    会場の車番別成績から「その車番がその着に入った実率」を相対化。
    1着/2着/3着の各列で平均=1。
    v335bu：N=0など未入力の車は中立1.0とし、未入力だけで極端に下げない。
    """
    _cars = tuple(int(x) for x in (cars or tuple()))
    _stats = (profile or {}).get("car_stats", {}) or {}
    _idx = max(0, min(2, int(finish_pos) - 1))
    _raw = {}

    for _car in _cars:
        _row = _stats.get(int(_car), _stats.get(str(int(_car)), {})) or {}
        _finish = tuple(_row.get("finish", tuple()) or tuple())
        _n = max(0.0, _v335br_safe_float(_row.get("N", 0), 0.0))
        if _n > 0.0 and len(_finish) > _idx:
            _rate = max(0.0, _v335br_safe_float(_finish[_idx], 0.0)) / _n
            _raw[int(_car)] = float(_rate)
        else:
            _raw[int(_car)] = None

    _valid = [float(v) for v in _raw.values() if v is not None and float(v) >= 0.0]
    if not _valid:
        return {int(_car): 1.0 for _car in _cars}

    _mean = sum(_valid) / float(len(_valid))
    if _mean <= 1e-12:
        return {int(_car): 1.0 for _car in _cars}

    _out = {}
    for _car in _cars:
        _v = _raw.get(int(_car), None)
        if _v is None:
            _out[int(_car)] = 1.0
        else:
            _out[int(_car)] = max(float(_v) / _mean, 1e-9)
    return _out


def _v335br_rider_tactic_profile(car):
    """当該選手の逃/捲/差/マーク構成を0～1で返す。"""
    _car = int(car)
    _ke = globals().get("k_esc", {}) or {}
    _km = globals().get("k_mak", {}) or {}
    _ks = globals().get("k_sashi", {}) or {}
    _kk = globals().get("k_mark", {}) or {}

    _esc = max(0.0, _v335br_safe_float(_ke.get(_car, _ke.get(str(_car), 0.0)), 0.0))
    _mak = max(0.0, _v335br_safe_float(_km.get(_car, _km.get(str(_car), 0.0)), 0.0))
    _sashi = max(0.0, _v335br_safe_float(_ks.get(_car, _ks.get(str(_car), 0.0)), 0.0))
    _mark = max(0.0, _v335br_safe_float(_kk.get(_car, _kk.get(str(_car), 0.0)), 0.0))
    _tot = _esc + _mak + _sashi + _mark

    if _tot <= 0.0:
        return {"逃": 0.25, "捲": 0.25, "差": 0.25, "マ": 0.25}

    return {
        "逃": _esc / _tot,
        "捲": _mak / _tot,
        "差": _sashi / _tot,
        "マ": _mark / _tot,
    }


def _v335br_tactic_position_factor(profile, cars, car_line_info, finish_pos):
    """
    会場決まり手×当該選手の脚質構成を相対化。
    1着は逃/差/捲、2着は逃/差/捲/マークを使用。
    3着決まり手表はないため3着は中立1.0。
    """
    _cars = tuple(int(x) for x in (cars or tuple()))
    _vk = (profile or {}).get("kimarite", {}) or {}

    if int(finish_pos) == 3:
        return {int(_car): 1.0 for _car in _cars}

    if int(finish_pos) == 1:
        _venue = {
            "逃": max(0.0, _v335br_safe_float(_vk.get("win_escape", 0.0), 0.0)),
            "捲": max(0.0, _v335br_safe_float(_vk.get("win_makuri", 0.0), 0.0)),
            "差": max(0.0, _v335br_safe_float(_vk.get("win_sashi", 0.0), 0.0)),
            # マーク型の勝ち切りは差し側へ寄せる
            "マ": max(0.0, _v335br_safe_float(_vk.get("win_sashi", 0.0), 0.0)),
        }
    else:
        _venue = {
            "逃": max(0.0, _v335br_safe_float(_vk.get("sec_escape", 0.0), 0.0)),
            "捲": max(0.0, _v335br_safe_float(_vk.get("sec_makuri", 0.0), 0.0)),
            "差": max(0.0, _v335br_safe_float(_vk.get("sec_sashi", 0.0), 0.0)),
            "マ": max(0.0, _v335br_safe_float(_vk.get("sec_mark", 0.0), 0.0)),
        }

    _venue_mean = sum(_venue.values()) / 4.0 if _venue else 1.0
    _raw = {}

    for _car in _cars:
        _prof = _v335br_rider_tactic_profile(int(_car))
        _fit = sum(float(_prof[k]) * float(_venue[k]) for k in ("逃", "捲", "差", "マ"))

        # 今日のライン内役割も同じ決まり手表へ接続する。
        _role = str((car_line_info.get(int(_car), {}) or {}).get("role", "single"))
        if int(finish_pos) == 1:
            if _role == "head":
                _role_fit = 0.5 * (_venue["逃"] + _venue["捲"])
            elif _role == "second":
                _role_fit = _venue["差"]
            elif _role == "thirdplus":
                _role_fit = _venue["差"]
            else:
                _role_fit = _venue["捲"]
        else:
            if _role == "head":
                _role_fit = _venue["逃"]
            elif _role == "second":
                _role_fit = 0.5 * (_venue["差"] + _venue["マ"])
            elif _role == "thirdplus":
                _role_fit = _venue["マ"]
            else:
                _role_fit = _venue["捲"]

        # 選手自身の脚質適合と今日のライン役割適合を幾何平均。
        _combined = math.sqrt(max(_fit, 1e-9) * max(_role_fit, 1e-9))
        _raw[int(_car)] = float(_combined)

    _mean = sum(_raw.values()) / float(len(_raw)) if _raw else max(_venue_mean, 1.0)
    return {
        int(_car): max(float(_raw.get(int(_car), _mean)) / max(_mean, 1e-12), 1e-9)
        for _car in _cars
    }


def _v335bv_line_context_factor(cars, car_line_info):
    """
    v335bv：ライン勢力比は各ラインへの「総確率質量」ではなく、
    個人評価へ掛ける軽い文脈補正として使う。

    ・各ライン勢力比をライン平均=1へ相対化
    ・rel ** 0.25 で強く圧縮
    ・0.85～1.15へクランプ
    ・単騎も2車/3車ラインも同じ式（人数による特別扱いなし）
    """
    _cars = tuple(int(x) for x in (cars or tuple()))
    _share = _v335br_normalized_line_share(_cars, car_line_info)
    if not _share:
        return {int(_car): 1.0 for _car in _cars}

    _vals = [max(0.0, _v335br_safe_float(v, 0.0)) for v in _share.values()]
    _mean = sum(_vals) / float(len(_vals)) if _vals else 0.0
    if _mean <= 1e-12:
        return {int(_car): 1.0 for _car in _cars}

    _line_factor = {}
    for _key, _v in _share.items():
        _rel = max(float(_v) / float(_mean), 1e-9)
        _f = _rel ** 0.25
        _line_factor[str(_key)] = max(0.85, min(1.15, float(_f)))

    _out = {}
    for _car in _cars:
        _key = str((car_line_info.get(int(_car), {}) or {}).get("key", str(int(_car))))
        _out[int(_car)] = float(_line_factor.get(_key, 1.0))
    return _out


def _v335br_position_probability_map(profile, final_order, finish_pos):
    """
    v335bv 着順別個人確率:
      1) KOスコア＋車番別着率＋脚質適合を個人ごとに幾何平均
      2) ライン勢力比は0.85～1.15の軽い文脈補正だけ掛ける
      3) 全車を一括で正規化

    旧版の「ラインへ確率質量を配り、そのライン内で人数割り」は廃止。
    これにより単騎がライン勢力を1車で独占する構造をなくす。
    """
    _cars = tuple(int(x) for x in (final_order or tuple()))
    if not _cars:
        return {}

    _line_info = _v335br_car_line_info(_cars)
    _line_factor = _v335bv_line_context_factor(_cars, _line_info)
    _score_factor = _v335br_score_factor_map(_cars, final_order)
    _car_factor = _v335br_car_number_position_factor(profile, _cars, finish_pos)
    _tactic_factor = _v335br_tactic_position_factor(
        profile, _cars, _line_info, finish_pos
    )

    _raw = {}
    for _car in _cars:
        _sf = max(_score_factor.get(int(_car), 1.0), 1e-9)
        _cf = max(_car_factor.get(int(_car), 1.0), 1e-9)
        _tf = max(_tactic_factor.get(int(_car), 1.0), 1e-9)
        _lf = max(_line_factor.get(int(_car), 1.0), 1e-9)

        # 個人3信号は従来どおり同格の幾何平均。
        _personal = (_sf * _cf * _tf) ** (1.0 / 3.0)
        _raw[int(_car)] = max(float(_personal) * float(_lf), 1e-12)

    _total = sum(_raw.values())
    if _total <= 0.0:
        _eq = 1.0 / float(len(_cars))
        return {int(_car): _eq for _car in _cars}

    return {int(_car): float(_raw[int(_car)]) / float(_total) for _car in _cars}

def _v335br_conditional_pick_prob(prob_map, car, excluded):
    _excluded = {int(x) for x in (excluded or set())}
    _car = int(car)
    if _car in _excluded:
        return 0.0

    _den = sum(
        max(0.0, _v335br_safe_float(v, 0.0))
        for c, v in (prob_map or {}).items()
        if int(c) not in _excluded
    )
    if _den <= 0.0:
        return 0.0
    return max(0.0, _v335br_safe_float((prob_map or {}).get(_car, 0.0), 0.0)) / _den


def _v335br_ticket_probability(ticket, p1_map, p2_map, p3_map):
    _ticket = tuple(int(x) for x in (ticket or tuple()))
    if len(_ticket) not in (2, 3) or len(set(_ticket)) != len(_ticket):
        return 0.0

    _a = int(_ticket[0])
    _p = _v335br_conditional_pick_prob(p1_map, _a, set())
    if _p <= 0.0:
        return 0.0

    _b = int(_ticket[1])
    _p *= _v335br_conditional_pick_prob(p2_map, _b, {_a})
    if len(_ticket) == 3:
        _c = int(_ticket[2])
        _p *= _v335br_conditional_pick_prob(p3_map, _c, {_a, _b})
    return max(0.0, min(1.0, float(_p)))





def _v335bt_same_line_pair(ticket):
    """2車単の1着・2着が同一ラインか。"""
    try:
        _ticket = tuple(int(x) for x in (ticket or tuple()))
        if len(_ticket) != 2:
            return False
        _line_def = globals().get("line_def", {}) or {}
        for _gid, _mem in (_line_def or {}).items():
            _members = {int(x) for x in (_mem or [])}
            if int(_ticket[0]) in _members and int(_ticket[1]) in _members:
                return True
    except Exception:
        return False
    return False


def _v335cc_historical_quinella_data(profile, cars):
    """
    会場車番別の過去2着内率（1着+2着）を作る。
    戻り値: (順位map, 2着内率map, N map)
    順位は「自分より率が高い車の数+1」。同率は同順位。
    N=0等の未入力車はNone。
    """
    _cars = tuple(int(x) for x in (cars or tuple()))
    _stats = (profile or {}).get("car_stats", {}) or {}
    _rate = {}
    _n_map = {}

    for _car in _cars:
        _row = _stats.get(int(_car), _stats.get(str(int(_car)), {})) or {}
        _n = max(0.0, _v335br_safe_float(_row.get("N", 0), 0.0))
        _finish = tuple(_row.get("finish", tuple()) or tuple())
        _n_map[int(_car)] = float(_n) if _n > 0.0 else None
        if _n > 0.0 and len(_finish) >= 2:
            _top2 = sum(max(0.0, _v335br_safe_float(_finish[i], 0.0)) for i in range(2))
            _rate[int(_car)] = float(_top2) / float(_n)
        else:
            _rate[int(_car)] = None

    _valid = [float(v) for v in _rate.values() if v is not None]
    if not _valid:
        return (
            {int(_car): None for _car in _cars},
            _rate,
            _n_map,
        )

    _rank = {}
    _eps = 1e-12
    for _car in _cars:
        _v = _rate.get(int(_car))
        if _v is None:
            _rank[int(_car)] = None
            continue
        _rank[int(_car)] = 1 + sum(1 for _x in _valid if float(_x) > float(_v) + _eps)

    return _rank, _rate, _n_map


def _v335cc_historical_quinella_rank_map(profile, cars):
    _rank, _rate, _n_map = _v335cc_historical_quinella_data(profile, cars)
    return _rank


def _v335bv_historical_trio_rank_map(profile, cars):
    """
    会場車番別の過去3着内率（1着+2着+3着）順位。
    順位は「自分より率が高い車の数+1」とし、同率は同順位。
    N=0等の未入力車はNone。
    """
    _cars = tuple(int(x) for x in (cars or tuple()))
    _stats = (profile or {}).get("car_stats", {}) or {}
    _rate = {}

    for _car in _cars:
        _row = _stats.get(int(_car), _stats.get(str(int(_car)), {})) or {}
        _n = max(0.0, _v335br_safe_float(_row.get("N", 0), 0.0))
        _finish = tuple(_row.get("finish", tuple()) or tuple())
        if _n > 0.0 and len(_finish) >= 3:
            _top3 = sum(max(0.0, _v335br_safe_float(_finish[i], 0.0)) for i in range(3))
            _rate[int(_car)] = float(_top3) / float(_n)
        else:
            _rate[int(_car)] = None

    _valid = [float(v) for v in _rate.values() if v is not None]
    if not _valid:
        return {int(_car): None for _car in _cars}

    _out = {}
    _eps = 1e-12
    for _car in _cars:
        _v = _rate.get(int(_car))
        if _v is None:
            _out[int(_car)] = None
            continue
        _out[int(_car)] = 1 + sum(1 for _x in _valid if float(_x) > float(_v) + _eps)
    return _out


def _v335bv_upshift_himo_cars(final_order, profile, axis):
    """
    過去の車番別2着内率順位より今回V評価順位が上の車をヒモ採用。
    同順位は採用しない。軸自身は除外。
    """
    _order = tuple(int(x) for x in (final_order or tuple()))
    _axis = int(axis)
    _v_rank = {int(c): i for i, c in enumerate(_order, start=1)}
    _hist_rank = _v335cc_historical_quinella_rank_map(profile, _order)

    _cars = []
    for _car in _order:
        if int(_car) == _axis:
            continue
        _hr = _hist_rank.get(int(_car))
        _vr = _v_rank.get(int(_car))
        if _hr is None or _vr is None:
            continue
        if int(_vr) < int(_hr):
            _cars.append(int(_car))
    return _cars, _hist_rank


def _v335bt_promote_same_line_exacta(exacta_rows, p3_map):
    """
    選択済み2車単のうち、同ライン買い目で想定的中率が最上位の1組だけ
    3連単1点へ置換する。3着は条件付き3着確率1位。
    """
    _rows = list(exacta_rows or [])
    _same = []
    for _idx, _row in enumerate(_rows):
        if _v335bt_same_line_pair(_row.get("ticket", tuple())):
            _same.append((_idx, _row))

    if not _same:
        return {
            "exacta_rows": _rows,
            "trifecta_row": None,
            "promoted_exacta": None,
        }

    # 表示順ではなく、想定的中率が最大の同ライン買い目を1組だけ置換。
    _same.sort(key=lambda t: (-float((t[1] or {}).get("hit_prob", 0.0)), int(t[0])))
    _promote_idx, _promoted = _same[0]

    _ticket2 = tuple(int(x) for x in (_promoted or {}).get("ticket", tuple()))
    if len(_ticket2) != 2:
        return {
            "exacta_rows": _rows,
            "trifecta_row": None,
            "promoted_exacta": None,
        }

    _excluded = {int(_ticket2[0]), int(_ticket2[1])}
    _third_candidates = []
    for _car in (p3_map or {}).keys():
        try:
            _car = int(_car)
            if _car in _excluded:
                continue
            _p3_cond = _v335br_conditional_pick_prob(p3_map, _car, _excluded)
            _third_candidates.append((_car, float(_p3_cond)))
        except Exception:
            continue

    if not _third_candidates:
        return {
            "exacta_rows": _rows,
            "trifecta_row": None,
            "promoted_exacta": None,
        }

    _third_candidates.sort(key=lambda t: (-float(t[1]), int(t[0])))
    _third, _p3_cond = _third_candidates[0]

    _tri_prob = float((_promoted or {}).get("hit_prob", 0.0)) * float(_p3_cond)
    _tri = {
        "ticket": (int(_ticket2[0]), int(_ticket2[1]), int(_third)),
        "hit_prob": float(_tri_prob),
        "source_exacta_hit_prob": float((_promoted or {}).get("hit_prob", 0.0)),
        "third_cond_prob": float(_p3_cond),
    }

    _remain = [r for i, r in enumerate(_rows) if int(i) != int(_promote_idx)]
    return {
        "exacta_rows": _remain,
        "trifecta_row": _tri,
        "promoted_exacta": _promoted,
    }



def _v335bx_expand_same_line_exacta(exacta_rows, p3_map):
    """
    v335bx:
      ・選出済みの軸→ヒモの中で、軸と同ラインの想定的中率最上位1組だけを3連単化。
      ・1着=軸、2着=同ライン車を固定。
      ・3着は、選出済みの残りヒモすべてを展開する。
      ・3着の表示順は、その1・2着を除いた条件付き3着確率の高い順。
    """
    _rows = list(exacta_rows or [])
    _same = []
    for _idx, _row in enumerate(_rows):
        if _v335bt_same_line_pair((_row or {}).get("ticket", tuple())):
            _same.append((_idx, _row))

    if not _same:
        return {
            "exacta_rows": _rows,
            "promoted_exacta": None,
            "trifecta_head": None,
            "trifecta_second": None,
            "trifecta_thirds": [],
            "trifecta_rows": [],
        }

    _same.sort(key=lambda t: (-float((t[1] or {}).get("hit_prob", 0.0)), int(t[0])))
    _promote_idx, _promoted = _same[0]
    _ticket2 = tuple(int(x) for x in (_promoted or {}).get("ticket", tuple()))
    if len(_ticket2) != 2:
        return {
            "exacta_rows": _rows,
            "promoted_exacta": None,
            "trifecta_head": None,
            "trifecta_second": None,
            "trifecta_thirds": [],
            "trifecta_rows": [],
        }

    _head, _second = int(_ticket2[0]), int(_ticket2[1])
    _remain = [r for i, r in enumerate(_rows) if int(i) != int(_promote_idx)]

    # 3着は「残りの選出済みヒモ」に限定する。
    _third_candidates = []
    _seen = set()
    for _row in _remain:
        _tk = tuple(int(x) for x in (_row or {}).get("ticket", tuple()))
        if len(_tk) != 2 or int(_tk[0]) != _head:
            continue
        _car = int(_tk[1])
        if _car in (_head, _second) or _car in _seen:
            continue
        _seen.add(_car)
        try:
            _p3_cond = float(_v335br_conditional_pick_prob(p3_map, _car, {_head, _second}))
        except Exception:
            _p3_cond = 0.0
        _third_candidates.append((_car, _p3_cond))

    _third_candidates.sort(key=lambda t: (-float(t[1]), int(t[0])))
    _src_prob = float((_promoted or {}).get("hit_prob", 0.0))
    _tri_rows = [
        {
            "ticket": (_head, _second, int(_car)),
            "hit_prob": _src_prob * float(_p3_cond),
            "source_exacta_hit_prob": _src_prob,
            "third_cond_prob": float(_p3_cond),
        }
        for _car, _p3_cond in _third_candidates
    ]

    return {
        "exacta_rows": _remain,
        "promoted_exacta": _promoted,
        "trifecta_head": _head,
        "trifecta_second": _second,
        "trifecta_thirds": [int(c) for c, _ in _third_candidates],
        "trifecta_rows": _tri_rows,
    }

def _v335cd_pass_candidates(final_order, profile):
    """
    v335cd 足切り候補。
    V評価順位 <= 過去車番別2着内率順位 の車を残す。
    つまり上昇車・据え置き車を残し、下落車だけを除外する。
    戻り値: (V順位順の通過候補, 過去順位map, V順位map, ゆがみポイントmap)
    """
    _order = tuple(int(x) for x in (final_order or tuple()))
    _v_rank = {int(c): i for i, c in enumerate(_order, start=1)}
    _hist_rank = _v335cc_historical_quinella_rank_map(profile, _order)

    _passed = []
    _point = {}
    for _car in _order:
        _car = int(_car)
        _vr = _v_rank.get(_car)
        _hr = _hist_rank.get(_car)
        if _vr is None or _hr is None:
            continue
        _point[_car] = int(_hr) - int(_vr)
        if int(_vr) <= int(_hr):
            _passed.append(_car)

    return _passed, _hist_rank, _v_rank, _point


def _v335cd_trifecta_12_13_123(cars3):
    """
    順位1・2・3の3車から、12-13-123 の有効3点を生成する。
    例: [A,B,C] -> A-C-B / B-A-C / B-C-A
    """
    _cars = [int(x) for x in (cars3 or [])]
    if len(_cars) < 3:
        return []
    _a, _b, _c = _cars[:3]
    return [
        (_a, _c, _b),
        (_b, _a, _c),
        (_b, _c, _a),
    ]



def _v335es_finalize_flow_order(flow_order, profile, return_debug=False):
    """流れ別順位を、現行のポイントアップ＋開催日KO＋KO最下位3位制限まで通す。
    return_debug=True の場合は、実計算に使った診断値も返す。
    """
    _order = tuple(int(x) for x in (flow_order or tuple()))
    if len(_order) < 3 or not isinstance(profile, dict):
        return (tuple(), {}) if return_debug else tuple()

    _axis = int(_order[0])
    _hist_rank, _rate_map, _n_map = _v335cc_historical_quinella_data(profile, _order)
    _v_rank = {int(c): int(i) for i, c in enumerate(_order, start=1)}

    _base_point = {}
    _warp_point = {}
    for _c in _order[1:]:
        _vr = int(_v_rank.get(int(_c), 999))
        _base_point[int(_c)] = max(0, 7 - _vr)
        _hr = _hist_rank.get(int(_c))
        _warp_point[int(_c)] = 0 if _hr is None else int(_hr) - int(_vr)

    _total_point = {
        int(_c): int(_base_point.get(int(_c), 0)) + int(_warp_point.get(int(_c), 0))
        for _c in _order[1:]
    }
    _adjusted_himo_order = sorted(
        [int(c) for c in _order[1:]],
        key=lambda c: (
            -int(_total_point.get(int(c), -999)),
            int(_v_rank.get(int(c), 999)),
            int(c),
        ),
    )

    _pre_knock_order = [int(_axis)] + [int(c) for c in _adjusted_himo_order]
    _knock_order = list(_pre_knock_order)
    _flow_knock_log = []
    _flow_knock_error = None
    try:
        _ko_map = globals().get("KO_SCORE_MAP_FOR_SANTEN", {}) or {}
        _fatigue_adj_map = globals().get("FATIGUE_KNOCKDOWN_ADJ_MAP", {}) or {}

        def _base_score(_car):
            try:
                return float(_ko_map.get(int(_car), _ko_map.get(str(int(_car)), 0.0)) or 0.0)
            except Exception:
                return 0.0

        def _fatigue_adj(_car):
            try:
                return float(_fatigue_adj_map.get(int(_car), _fatigue_adj_map.get(str(int(_car)), 0.0)) or 0.0)
            except Exception:
                return 0.0

        def _compare_score(_car):
            return float(_base_score(_car) * max(0.01, 1.0 + _fatigue_adj(_car)))

        _original_axis = int(_pre_knock_order[0])
        _original_v2 = int(_order[1]) if len(_order) >= 2 else None
        if _original_v2 is not None:
            _axis_base = _base_score(_original_axis)
            _chal_base = _base_score(_original_v2)
            _axis_sc = _compare_score(_original_axis)
            _chal_sc = _compare_score(_original_v2)
            _field_scores = {int(c): float(_base_score(c)) for c in _order}
            _min_ko_score = min(_field_scores.values()) if _field_scores else None
            _axis_is_ko_last = bool(
                _min_ko_score is not None and abs(float(_axis_base) - float(_min_ko_score)) <= 1e-12
            )
            _chal_is_ko_last = bool(
                _min_ko_score is not None and abs(float(_chal_base) - float(_min_ko_score)) <= 1e-12
            )
            if _axis_is_ko_last and not _chal_is_ko_last:
                _lost = True
            elif _chal_is_ko_last and not _axis_is_ko_last:
                _lost = False
            else:
                _lost = bool(_chal_sc > _axis_sc)

            _flow_knock_log.append({
                "axis": int(_original_axis),
                "challenger": int(_original_v2),
                "axis_score": float(_axis_sc),
                "challenger_score": float(_chal_sc),
                "v2_v1_ratio": (float(_chal_sc / _axis_sc) if float(_axis_sc) > 0.0 else None),
                "fatigue_lost": bool(_chal_sc > _axis_sc),
                "knock_reason": ("KO最下位除外" if (_axis_is_ko_last or _chal_is_ko_last) else ("疲労逆転" if _lost else "維持")),
                "lost": bool(_lost),
            })
            # v335fa-fix: 開催日査定は元V1 vs 元V2の直接比較なので、
            # その勝敗で最終TOP2を固定する。合成ヒモ順位は3位以下だけに使う。
            _remaining_himo = [
                int(c) for c in _adjusted_himo_order
                if int(c) not in {int(_original_axis), int(_original_v2)}
            ]
            if _lost:
                _knock_order = [int(_original_v2), int(_original_axis)] + _remaining_himo
            else:
                _knock_order = [int(_original_axis), int(_original_v2)] + _remaining_himo
    except Exception as _flow_ko_exc:
        _flow_knock_error = str(_flow_ko_exc)
        _knock_order = list(_pre_knock_order)

    # 現行仕様：KO使用スコア最下位車が1・2位なら最大3位まで下げる。
    try:
        _ko_rank_map = globals().get("KO_SCORE_MAP_FOR_SANTEN", {}) or {}
        _ko_scores = {
            int(c): float(_ko_rank_map.get(int(c), _ko_rank_map.get(str(int(c)), 0.0)) or 0.0)
            for c in _knock_order
        }
        if _ko_scores:
            _ko_min = min(_ko_scores.values())
            _ko_last = {int(c) for c, sc in _ko_scores.items() if abs(float(sc)-float(_ko_min)) <= 1e-12}
            # v335fa-fix: 元V1/V2の直接査定で確定したTOP2はここでは崩さない。
            # KO最下位3位制限はTOP2以外にのみ適用する。
            _locked_top2 = {int(c) for c in _knock_order[:2]}
            for _last_car in list(_knock_order[2:]):
                if int(_last_car) in _ko_last and int(_last_car) not in _locked_top2:
                    # 既に3位以下なので順位変更不要。
                    pass
    except Exception:
        pass

    _final_order = tuple(int(c) for c in _knock_order)
    if return_debug:
        return _final_order, {
            "v_order": tuple(int(c) for c in _order),
            "adjusted_himo_order": tuple(int(c) for c in _adjusted_himo_order),
            "total_point": {int(c): int(_total_point.get(int(c), 0)) for c in _adjusted_himo_order},
            "knock_log": list(_flow_knock_log),
            "knock_error": _flow_knock_error,
        }
    return _final_order



def _v335hu_build_final_style_seq_map(style_map, profile):
    """v335hu: 公開予想で使う三流れ最終順位を1か所で確定する。

    STYLE_SEQ_MAP はシナリオ生成直後の順位。
    ここで現行 _v335es_finalize_flow_order() を各流れへ1回だけ適用し、
    詳細表示・印選定・note簡易出力が同じ最終順位を見るようにする。
    """
    _src = style_map if isinstance(style_map, dict) else {}
    _out = {}
    for _style in ("順流", "渦", "逆流"):
        _seq = _v281_unique_sequence(_src.get(_style, []) or [])
        if not _seq:
            _out[_style] = []
            continue
        try:
            if isinstance(profile, dict) and profile:
                _final = _v335es_finalize_flow_order(_seq, profile, return_debug=False)
            else:
                _final = tuple(int(x) for x in _seq)
        except Exception:
            _final = tuple(int(x) for x in _seq)
        # v335kb: シナリオで確定した1着はKO・会場最終補正では変更しない。
        # 最終順位の残りは既存の補正結果順をそのまま維持する。
        _final_list = [int(x) for x in (_final or tuple())]
        _scenario_head = int(_seq[0])
        if _scenario_head in _final_list:
            _out[_style] = [_scenario_head] + [x for x in _final_list if x != _scenario_head]
        else:
            _out[_style] = [int(x) for x in _seq]
    return _out


def _v335hu_current_final_style_seq_map():
    """保存済み最終マップを優先。未生成時だけその場で同じ方法で生成する。"""
    _saved = globals().get("V335_FINAL_STYLE_SEQ_MAP", {}) or {}
    if isinstance(_saved, dict) and any(_saved.get(k) for k in ("順流", "渦", "逆流")):
        return dict(_saved)
    _raw = globals().get("STYLE_SEQ_MAP", {}) or {}
    try:
        _cars = []
        for _style in ("順流", "渦", "逆流"):
            for _c in (_raw.get(_style, []) or []):
                _ci = int(_c)
                if _ci not in _cars:
                    _cars.append(_ci)
        _profile = _v335bp_get_venue_profile(
            track_name=str(globals().get("track") or globals().get("place") or "").strip(),
            race_time_name=str(globals().get("race_time", "") or "").strip(),
            race_class_name=str(globals().get("race_class", "") or "").strip(),
            field_n=len(_cars),
        )
    except Exception:
        _profile = None
    _final_map = _v335hu_build_final_style_seq_map(_raw, _profile)
    globals()["V335_FINAL_STYLE_SEQ_MAP"] = dict(_final_map)
    return dict(_final_map)



def _v335lg_build_jupiter_model(seq, line_groups, sun, jupiter, single=False, legacy_tickets=True):
    """天体配置と車券だけを作る。3流/KO/予想スコアへは一切介入しない。"""
    seq = tuple(dict.fromkeys(int(x) for x in seq))
    rank = {c: i for i, c in enumerate(seq)}
    if sun not in rank or jupiter not in rank or sun == jupiter:
        return {"reason": "太陽と木星が不成立", "trios": [], "pairs": []}
    groups = []
    used = set()
    if not single:
        for raw in (line_groups or []):
            group = tuple(int(c) for c in raw if int(c) in rank and int(c) not in used)
            if group:
                groups.append(group)
                used.update(group)
    for c in seq:
        if c not in used:
            groups.append((c,))
            used.add(c)
    group_of = {c: i for i, group in enumerate(groups) for c in group}
    sun_line = group_of[sun]
    jup_line = group_of[jupiter]
    if sun_line == jup_line:
        return {"reason": "太陽と木星が同一ライン", "trios": [], "pairs": []}
    planets = sorted((c for c in groups[sun_line] if c != sun), key=rank.__getitem__)
    satellites = sorted((c for c in groups[jup_line] if c != jupiter), key=rank.__getitem__)
    # 単騎は想定順位上位から惑星・衛星へ補完する。既採用車を重複させない。
    assigned = {sun, jupiter, *planets, *satellites}
    singles = [c for c in seq if len(groups[group_of[c]]) == 1 and c not in assigned]
    if not planets and singles:
        c = singles.pop(0)
        planets.append(c)
        assigned.add(c)
    if not satellites and singles:
        c = singles.pop(0)
        satellites.append(c)
        assigned.add(c)
    planets.sort(key=rank.__getitem__)
    satellites.sort(key=rank.__getitem__)
    if not legacy_tickets:
        # v335lk: 旧木星固定の3連複・補足2車複は買目として生成しない。
        # 惑星と衛星の帰属/順位だけを保持して、新方式へ渡す。
        return {"reason": None if planets else "惑星候補不足",
                "sun": sun, "jupiter": jupiter, "planets": planets,
                "satellites": satellites, "debris": [c for c in seq if c not in assigned],
                "trios": [], "pairs": []}
    if not planets or not satellites:
        return {"reason": "惑星・衛星の補完候補不足", "trios": [], "pairs": [],
                "planets": planets, "satellites": satellites}
    # 2列目：太陽と弱い衛星（衛星が一車ならその一車）。
    weaker = satellites[1] if len(satellites) >= 2 else satellites[0]
    second = [sun, weaker]
    # 3列目：最強惑星＋最強衛星。衛星1車時は重複を避けるため
    # 追加候補（未採用惑星・未採用衛星・デブリ）を想定順位から1車補完。
    third = [planets[0]]
    if len(satellites) >= 2:
        third.append(satellites[0])
    else:
        taken = {sun, jupiter, *second, *third}
        additions = [c for c in seq if c not in taken]
        if additions:
            third.append(additions[0])
    # 3連複の列は着順ではなく集合として展開する。
    trios = list(dict.fromkeys(
        tuple(sorted((jupiter, b, c))) for b in second for c in third
        if len({jupiter, b, c}) == 3
    ))
    pairs = [tuple(sorted((jupiter, c))) for c in [sun, *satellites] if c != jupiter]
    pairs = list(dict.fromkeys(pairs))
    return {"reason": None if len(trios) == 4 else f"3連複4点を生成できません（{len(trios)}点）",
            "sun": sun, "jupiter": jupiter, "planets": planets,
            "satellites": satellites, "second": second, "third": third,
            "trios": trios if len(trios) == 4 else [], "pairs": pairs,
            "debris": [c for c in seq if c not in {sun, jupiter, *planets, *satellites}]}




def _v335lt_build_normal_tickets(model, line_groups, flow_rows, score_map, adopted_seq=None, normal_marks=None):
    """v335lt: 通常競輪のみ最終列を選抜。既存の3流・KO・天体は変更しない。

    2車組（太陽＋惑星、木星＋衛星）は個人スコアの単純平均、
    単騎は個人スコアのまま比較。既存の天体に紐づく実際のラインだけを使う。
    1列目は選抜組の惑星／衛星、または最上位単騎。
    """
    sun, jup = model.get("sun"), model.get("jupiter")
    if sun is None or jup is None:
        return {"reason": "太陽・木星候補不足"}
    sun, jup = int(sun), int(jup)
    rows = [r for r in (flow_rows or []) if r.get("order")]
    if not rows:
        return {"reason": "流れ順位不足"}
    cars = list(dict.fromkeys(int(c) for r in rows for c in r["order"]))
    valid = set(cars)
    sc = {int(c): float(v) for c, v in (score_map or {}).items() if str(c).isdigit()}
    if any(c not in sc for c in cars):
        return {"reason": "ヴェロビ個人スコア不足（順位による代用なし）"}

    groups, used = [], set()
    for raw in (line_groups or []):
        group = tuple(int(c) for c in raw if int(c) in valid and int(c) not in used)
        if group:
            groups.append(group)
            used.update(group)
    for c in cars:
        if c not in used:
            groups.append((c,))
            used.add(c)
    by_car = {c: g for g in groups for c in g}
    sun_group, jup_group = by_car.get(sun, (sun,)), by_car.get(jup, (jup,))
    if sun_group == jup_group:
        return {"reason": "太陽と木星が同一ライン"}

    # 実ライン上に所属する天体だけで比較。単騎補完の仮想惑星／衛星は採用しない。
    planets = [int(c) for c in (model.get("planets") or []) if int(c) in sun_group and int(c) != sun]
    sats = [int(c) for c in (model.get("satellites") or []) if int(c) in jup_group and int(c) != jup]
    contenders = []
    if len(sun_group) >= 2 and planets:
        planet = planets[0]
        contenders.append({"kind": "太陽＋惑星", "axis": planet, "partner": sun,
                           "score": (sc[sun] + sc[planet]) / 2.0})
    if len(jup_group) >= 2 and sats:
        sat = sats[0]
        contenders.append({"kind": "木星＋衛星", "axis": sat, "partner": jup,
                           "score": (sc[jup] + sc[sat]) / 2.0})
    singles = sorted((g[0] for g in groups if len(g) == 1), key=lambda c: (-sc[c], c))
    if singles:
        contenders.append({"kind": "単騎", "axis": singles[0], "partner": None,
                           "score": sc[singles[0]]})
    if not contenders:
        return {"reason": "実ラインの惑星・衛星・単騎候補なし"}
    # 同点なら候補の記載順（太陽系→木星系→単騎）で決着し、後付けの流れ選択はしない。
    best = max(enumerate(contenders), key=lambda it: (it[1]["score"], -it[0]))[1]
    axis = best["axis"]

    # 2列目は太陽・木星・単騎を個人点で比較。1列目の車番を重複採用しない。
    second_pool = list(dict.fromkeys([sun, jup, *singles]))
    second_pool = sorted((c for c in second_pool if c != axis), key=lambda c: (-sc[c], c))
    second = second_pool[:2]
    # v335md: 太陽・木星が単騎で、従来の2列目候補が2車未満となる
    # 通常7車立てのみ補完。軸・候補評価・天体配置は変更しない。
    # 軸が最も上位となる流れでの着順上位から、不足車を補う。
    # これにより現行6車の選抜漏れ（盲点1車）を一意に定められる。
    if len(second) < 2 and len(cars) == 7:
        axis_min_rank = min(
            tuple(map(int, r["order"])).index(axis)
            for r in rows if axis in r["order"]
        )
        relevant_rows = [
            r for r in rows if axis in r["order"]
            and tuple(map(int, r["order"])).index(axis) == axis_min_rank
        ]
        fallback_rank = {
            c: min(
                (tuple(map(int, r["order"])).index(c)
                 for r in relevant_rows if c in r["order"]),
                default=999,
            )
            for c in cars
        }
        alternatives = sorted(
            (c for c in cars if c != axis and c not in second),
            key=lambda c: (fallback_rank[c], -sc[c], c),
        )
        second.extend(alternatives[:2 - len(second)])
    # leftは補完前の旧候補群を使い、補完済み車を再採用しない。
    left = [c for c in second_pool[2:] if c not in second]
    if len(second) != 2:
        return {"reason": "2列目2車の候補不足",
                "axis": axis, "contenders": contenders, "best": best}

    # 1列目車が最も上位の流れをすべて並列に用いる。
    axis_best_rank = min(tuple(map(int, r["order"])).index(axis) for r in rows if axis in r["order"])
    tied = [r for r in rows if axis in r["order"] and tuple(map(int, r["order"])).index(axis) == axis_best_rank]
    excluded = {axis, *second}
    # 2列目選考から漏れた候補が存在する場合だけ先頭の一車を確保。
    # 単騎がない通常の複数ライン戦では残余がないため、
    # 3列目の3枠すべてを1列目が最上位となる流れの未選抜車から選ぶ。
    third = [left[0]] if left else []
    if third:
        excluded.add(third[0])
    remaining_slots = 3 - len(third)
    # 同順位流れを並列に評価。候補車は全該当流れにおける最良順位、
    # 溢れたときは既存ヴェロビ個人点を優先する。
    flow_rank = {}
    for r in tied:
        for i, c in enumerate(map(int, r["order"])):
            if c not in excluded:
                flow_rank[c] = min(flow_rank.get(c, 999), i)
    # 同順位の流れが複数あって候補が空き枠を超える場合は、
    # 流れ順位で片側を優先せずヴェロビ評価上位で決定する。
    if len(tied) > 1 and len(flow_rank) > remaining_slots:
        additions = sorted(flow_rank, key=lambda c: (-sc[c], c))
    else:
        additions = sorted(flow_rank, key=lambda c: (flow_rank[c], -sc[c], c))
    third.extend(additions[:remaining_slots])
    if len(third) != 3:
        return {"reason": "3列目3車を生成できない", "axis": axis,
                "second": second, "third": third}
    # 旧3列目（表示2列目）に、惑星／衛星軸ならその組の相方を加える。
    # 単騎軸では相方がいないため、表示3列目（太陽・木星等）のうち
    # ヴェロビ個人スコアが最上位の1車を表示2列目にも追加する。
    # 元の候補・列・選抜スコアは変更せず、買い目のみ1車分拡張する。
    partner = best["partner"]
    displayed_second = list(third)
    if best["kind"] == "単騎":
        if second:
            partner = max(second, key=lambda c: (sc[c], -c))
    if partner is not None and partner not in displayed_second and partner != axis:
        if best["kind"] == "単騎":
            displayed_second.append(partner)
        else:
            displayed_second.insert(0, partner)
    # v335mf: 最終×は既存ヴェロビ評価の的中妙味バランス2位（×）。
    # 軸・太陽・木星・近距離候補に重複するときのみ、デブリの
    # 個人スコア最上位から採用。デブリ以外への独断補完は行わない。
    def _v335mf_pick_x(protected):
        marks = list(normal_marks or ())
        if len(marks) < 5 or marks[4] is None:
            return None, "ヴェロビ評価×が取得できません"
        x_car = int(marks[4])
        if x_car not in valid:
            return None, "ヴェロビ評価×が出走車にありません"
        if x_car not in protected:
            return x_car, None
        debris_pool = sorted(
            (int(c) for c in (model.get("debris") or [])
             if int(c) in valid and int(c) not in protected),
            key=lambda c: (-sc[c], c),
        )
        if not debris_pool:
            return None, "×重複時の未選抜デブリ候補がありません"
        return debris_pool[0], None

    # v335me: 合意した天体距離選抜。通常7車立てのみ。
    # 軸・太陽・木星を固定し、それ以外の4車から天体上の最上位と
    # 最下位を1車ずつ選ぶ。旧選抜漏れによる盲点固定は使わない。
    # 距離は軸と同一重力圏→別重力圏→デブリの順。
    # 同じ重力圏内の順位は採用流れの想定着順で決める。
    if len(cars) == 7:
        anchors = list(dict.fromkeys(c for c in (sun, jup) if c != axis))
        candidates = [c for c in cars if c not in {axis, sun, jup}]
        if len(anchors) != 2 or len(candidates) != 4:
            # 軸が太陽／木星と重なる単騎等は「残り4車」の条件外。
            # 合意されていない新条件を補わず、v335mdの処理を維持する。
            current_selected = {axis, *displayed_second, *second}
            blind_candidates = [c for c in cars if c not in current_selected]
            if len(blind_candidates) != 1:
                return {"reason": "盲点候補を一意に選べません", "axis": axis}
            original_order = list(dict.fromkeys([*displayed_second, *second]))
            near_pool = [c for c in original_order if c not in {axis, *anchors}]
            near_pool.sort(key=lambda c: (
                0 if by_car.get(c) == by_car.get(axis) else 1,
                original_order.index(c), -sc[c], c,
            ))
            near_selected = near_pool[:max(0, 3-len(anchors))]
            protected = {axis, *anchors, *near_selected}
            blind, x_error = _v335mf_pick_x(protected)
            if x_error:
                return {"reason": x_error, "axis": axis}
            opponents = list(dict.fromkeys([*anchors, *near_selected, blind]))
            if len(opponents) != 4 or len(set(opponents) | {axis}) != 5:
                return {"reason": "盲点を含む相手4車の生成不可", "axis": axis}
            trios = [tuple(sorted((axis, b, c))) for b, c in combinations(opponents, 2)]
            quinellas = [tuple(sorted((axis, c))) for c in opponents]
            return {"reason": None, "axis": axis, "second": second, "third": third,
                    "displayed_second": opponents, "blind": blind,
                    "near": [c for c in opponents if c not in {sun, jup, blind}],
                    "contenders": contenders, "best": best, "tied": tied,
                    "quinellas": quinellas, "trios": trios, "trio_format": "box"}

        # 採用流れの想定着順をそのまま使う。天体モデル作成側のseqと同一。
        adopted_order = tuple(map(int, adopted_seq or ()))
        if not adopted_order:
            adopted_rank = {c: min((tuple(map(int, r["order"])).index(c)
                                    for r in rows if c in r["order"]), default=999)
                            for c in cars}
        else:
            adopted_rank = {c: i for i, c in enumerate(adopted_order)}

        axis_line = by_car.get(axis, (axis,))
        sun_line = by_car.get(sun, (sun,))
        jup_line = by_car.get(jup, (jup,))
        def gravity_distance(car):
            group = by_car.get(car, (car,))
            if group == axis_line and len(group) > 1:
                return 0  # 惑星／衛星の同一重力圏
            if group == sun_line or group == jup_line:
                return 1  # 他方の重力圏
            return 2      # デブリ／いずれの重力圏にも属さない車

        ranked = sorted(candidates, key=lambda c: (gravity_distance(c), adopted_rank.get(c, 999), c))
        nearest = ranked[0]
        blind, x_error = _v335mf_pick_x({axis, *anchors, nearest})
        if x_error:
            return {"reason": x_error, "axis": axis}
        opponents = [*anchors, nearest, blind]
        if len(set(opponents) | {axis}) != 5:
            return {"reason": "天体距離による相手4車の生成不可", "axis": axis}
        trios = [tuple(sorted((axis, b, c))) for b, c in combinations(opponents, 2)]
        quinellas = [tuple(sorted((axis, c))) for c in opponents]
        return {"reason": None, "axis": axis, "second": second, "third": third,
                "displayed_second": opponents, "blind": blind, "near": [nearest],
                "contenders": contenders, "best": best, "tied": tied,
                "quinellas": quinellas, "trios": trios, "trio_format": "box"}

    # 7車立て以外は原本の既存買い目を維持する。
    trios = list(dict.fromkeys(
        tuple(sorted((axis, b, c))) for b in second for c in displayed_second
        if len({axis, b, c}) == 3
    ))
    quinellas = list(dict.fromkeys(
        tuple(sorted((axis, c))) for c in displayed_second if c != axis
    ))
    if len(quinellas) != len(displayed_second) or len(trios) < 6:
        return {"reason": "指定買い目の生成不可", "axis": axis,
                "second": second, "third": third}
    return {"reason": None, "axis": axis, "second": second, "third": third,
            "displayed_second": displayed_second,
            "contenders": contenders, "best": best, "tied": tied,
            "quinellas": quinellas, "trios": trios}


def _v335lk_append_normal_model_lines(lines, model, style, seq, normal_marks=None,
                                       line_groups=None, flow_rows=None, score_map=None):
    """通常競輪の天体・候補評価を保持し、通常7車の公開先頭のみ推奨車券表示にする。"""
    lines.append(f"体系　太陽・木星2車平均／単騎個人評価モデル（採用流れ：{style}）")
    sun, jup = model.get("sun"), model.get("jupiter")
    planets = list(model.get("planets") or [])
    satellites = list(model.get("satellites") or [])
    debris = list(model.get("debris") or [])
    lines.append(f"太陽　{sun if sun is not None else '該当なし'}")
    lines.append(f"木星　{jup if jup is not None else '該当なし'}")
    lines.append("惑星　" + ("・".join(map(str, planets)) or "該当なし"))
    if model.get("jupiter_as_planet"):
        lines.append("※太陽が単騎のため、木星を惑星ワイド軸として扱う")
    lines.append("衛星　" + ("・".join(map(str, satellites)) or "該当なし"))
    lines.append("デブリ　" + ("・".join(map(str, debris)) or "該当なし"))
    lines.append("【最終検証買目】")
    selected = _v335lt_build_normal_tickets(
        model, line_groups, flow_rows, score_map,
        adopted_seq=seq, normal_marks=normal_marks,
    )
    if selected.get("reason"):
        lines.append("新方式　該当なし（" + str(selected["reason"]) + "）")
        return
    for row in selected["contenders"]:
        lines.append(f"候補評価　{row['kind']}　{row['score']:.2f}点")
    axis, second = selected["axis"], selected["second"]
    displayed_second = selected["displayed_second"]
    lines.append(f"1列目　{axis}（{selected['best']['kind']}）")

    if selected.get("trio_format") == "box":
        # 既存の軸・相手・×選抜・6点/4点の生成結果だけを使用。
        # ヴェロビ評価（通常評価）の印を参照し、公開推奨券種を確定する。
        marks = list(normal_marks or ())
        axis_mark = next(
            (mark for mark, car in zip("◎○▲△×", marks)
             if car is not None and int(car) == int(axis)),
            None,
        )
        lines.append("相手4車　" + "・".join(map(str, displayed_second)))
        sun_car = model.get("sun")
        jup_car = model.get("jupiter")
        blind_car = selected["blind"]
        mark_cars = [axis]
        for car in (sun_car, jup_car):
            if car in displayed_second and car not in mark_cars:
                mark_cars.append(car)
        for car in displayed_second:
            if car != blind_car and car not in mark_cars:
                mark_cars.append(car)
        if blind_car not in mark_cars:
            mark_cars.append(blind_car)

        final_marks_text = "　".join(
            f"{mark}{car}" for mark, car in zip("◎○▲△×", mark_cars)
        )
        # carFR順位別・過去集計実績488Rの公表値。個別レースの予測的中率ではない。
        # 無印は6位/7位以下の別判定が無いため、2階級の実績範囲で表示する。
        third_place_reference = {
            "◎": "62.9%", "○": "53.9%", "▲": "47.1%",
            "△": "44.1%", "×": "39.8%", None: "23.8～29.2%",
        }
        if axis_mark == "◎":
            ticket_type = "3連複"
            ticket_text = f"{axis}-{''.join(map(str, displayed_second))}-{''.join(map(str, displayed_second))}"
            reference_text = "基準軸3着内率　62.9%（過去集計実績488R参照）"
        elif axis_mark == "○":
            ticket_type = "2車単"
            ticket_text = f"{axis}-{''.join(map(str, displayed_second))}"
            reference_text = "基準軸1着率　23.4%（過去集計実績488R参照）"
        else:
            ticket_type = "ケン"
            ticket_text = None  # ケンは全券種の買い目を非表示
            reference_text = (
                "基準軸3着内率　"
                + third_place_reference[axis_mark]
                + "（過去集計実績488R参照）"
            )

        # 公開用の冒頭ブロックだけを先頭へ配置。既存の予想・評価・天体表示は残す。
        venue = str(globals().get("track") or globals().get("place") or "").strip()
        race_num = str(globals().get("race_no") or "").strip()
        race_title = f"{venue}{race_num if race_num.endswith('R') else race_num + 'R'}" if race_num else venue
        top_lines = []
        if race_title:
            top_lines.extend([race_title, ""])
        top_lines.append(final_marks_text)
        top_lines.append(
            f"推奨車券　{ticket_type}（最終軸：ヴェロビ評価{axis_mark or '無印'}）"
        )
        top_lines.append("＊＊＊＊")
        if ticket_text is not None:
            top_lines.append(ticket_text)
        top_lines.append(reference_text)
        top_lines.extend(["＊＊＊＊", ""])
        queue = str(globals().get("home_line_text") or "").strip()
        if queue:
            top_lines.extend([f"想定隊列　{queue}", ""])
        lines[:0] = top_lines
    elif len(seq) == 6:
        # v335mj：通常6車立ても公開表記だけを7車立てと統一。
        # 6車の既存列・相手4車・3連複フォーメーション（4車×2車）は一切変更しない。
        # 最終印は既存の軸＋表示2列目4車の並びをそのまま示す。
        marks = list(normal_marks or ())
        axis_mark = next(
            (mark for mark, car in zip("◎○▲△×", marks)
             if car is not None and int(car) == int(axis)),
            None,
        )
        if len(displayed_second) != 4 or len(set([axis, *displayed_second])) != 5:
            # 元の買い目を保護し、無理に新フォーマットを作らない。
            lines.append("2列目　" + "・".join(map(str, displayed_second)))
            lines.append("3列目　" + "・".join(map(str, second)))
            lines.append(f"検証3連複　{axis}-{''.join(map(str, displayed_second))}-{''.join(map(str, second))}")
            lines.append(f"推奨2車複　{axis}-{''.join(map(str, displayed_second))}")
            return
        lines.append("2列目　" + "・".join(map(str, displayed_second)))
        lines.append("3列目　" + "・".join(map(str, second)))
        final_marks_text = "　".join(
            f"{mark}{car}" for mark, car in zip("◎○▲△×", [axis, *displayed_second])
        )
        third_place_reference = {
            "◎": "62.9%", "○": "53.9%", "▲": "47.1%",
            "△": "44.1%", "×": "39.8%", None: "23.8～29.2%",
        }
        if axis_mark == "◎":
            ticket_type = "3連複"
            # 6車立ての既存3連複を保持。7車の6点BOXに変換しない。
            ticket_text = f"{axis}-{''.join(map(str, displayed_second))}-{''.join(map(str, second))}"
            reference_text = "基準軸3着内率　62.9%（過去集計実績488R参照）"
        elif axis_mark == "○":
            ticket_type = "2車単"
            ticket_text = f"{axis}-{''.join(map(str, displayed_second))}"
            reference_text = "基準軸1着率　23.4%（過去集計実績488R参照）"
        else:
            ticket_type = "ケン"
            ticket_text = None
            reference_text = (
                "基準軸3着内率　" + third_place_reference[axis_mark]
                + "（過去集計実績488R参照）"
            )
        venue = str(globals().get("track") or globals().get("place") or "").strip()
        race_num = str(globals().get("race_no") or "").strip()
        race_title = f"{venue}{race_num if race_num.endswith('R') else race_num + 'R'}" if race_num else venue
        top_lines = []
        if race_title:
            top_lines.extend([race_title, ""])
        top_lines.append(final_marks_text)
        top_lines.append(
            f"推奨車券　{ticket_type}（最終軸：ヴェロビ評価{axis_mark or '無印'}）"
        )
        top_lines.append("＊＊＊＊")
        if ticket_text is not None:
            top_lines.append(ticket_text)
        top_lines.append(reference_text)
        top_lines.extend(["＊＊＊＊", ""])
        queue = str(globals().get("home_line_text") or "").strip()
        if queue:
            top_lines.extend([f"想定隊列　{queue}", ""])
        lines[:0] = top_lines
    else:
        # 5・8・9車立てその他は従来形式を維持。
        lines.append("2列目　" + "・".join(map(str, displayed_second)))
        lines.append("3列目　" + "・".join(map(str, second)))
        lines.append(f"検証3連複　{axis}-{''.join(map(str, displayed_second))}-{''.join(map(str, second))}")
        lines.append(f"推奨2車複　{axis}-{''.join(map(str, displayed_second))}")


def _v335lk_append_single_model_lines(lines, model, style, seq):
    """単騎は選抜順位1=太陽,2=木星,3=惑星,4=衛星1,5=衛星2。"""
    sun = model.get("sun")
    jup = model.get("jupiter")
    planets = list(model.get("planets") or [])
    sats = list(model.get("satellites") or [])
    if not planets or sun is None or jup is None:
        lines.append(f"体系　惑星軸3連複モデル（採用流れ：{style}）")
        lines.append("【最終検証買目】")
        lines.append("3連複　該当なし（単騎天体候補不足）")
        lines.append("計0点（3連複）")
        return
    planet = int(planets[0])
    # 衛星2は単騎100%の採用順位で衛星1の次に高い未割当車。
    # 木星・惑星の再選抜や3流/KOには影響を与えない。
    assigned = {int(sun), int(jup), planet, *map(int, sats)}
    remain = [int(c) for c in seq if int(c) not in assigned]
    if len(sats) < 2 and remain:
        sats.append(remain[0])
    sats = list(dict.fromkeys(map(int, sats)))
    debris = [int(c) for c in seq if int(c) not in {int(sun), int(jup), planet, *sats}]
    lines.append(f"体系　惑星軸3連複モデル（採用流れ：{style}）")
    lines.append(f"太陽　{sun}")
    lines.append(f"木星　{jup}")
    lines.append(f"惑星　{planet}")
    lines.append("衛星　" + ("・".join(map(str, sats)) or "該当なし"))
    lines.append("デブリ　" + ("・".join(map(str, debris)) or "該当なし"))
    lines.append("【最終検証買目】")
    if len(sats) < 2:
        lines.append("3連複　該当なし（衛星2の候補不足）")
        lines.append("計0点（3連複）")
        return
    sat1, sat2 = sats[:2]
    col2, col3 = [int(sun), sat2], [int(jup), sat1]
    trios = list(dict.fromkeys(tuple(sorted((planet, b, c))) for b in col2 for c in col3 if len({planet,b,c}) == 3))
    if len(trios) != 4:
        lines.append("3連複　該当なし（有効な4点を生成不可）")
        lines.append("計0点（3連複）")
        return
    lines.append(f"3連複　{planet}-{''.join(map(str,col2))}-{''.join(map(str,col3))}")
    lines.append("成立買目　" + "／".join("-".join(map(str,t)) for t in trios))
    lines.append("計4点（3連複）")



def _v335mk_single_mixed_ticket_block(axis, circle, triangle, delta, cross,
                                      race_title, queue_text, circle_p1):
    """ガールズ／アドバンス用、既存の通常印5車だけで6点の公開買目を生成する。"""
    mark_cars = (axis, circle, triangle, delta, cross)
    if any(c is None for c in mark_cars):
        return None
    mark_cars = tuple(int(c) for c in mark_cars)
    if len(set(mark_cars)) != 5:
        return None
    a, o, t, d, x = mark_cars
    group = f"{t}{d}{x}"
    marks = "　".join(f"{m}{c}" for m, c in zip("◎○▲△×", mark_cars))
    trifecta = f"{o}-{a}-{group}"
    exacta = f"{o}-{group}"
    top = []
    if race_title:
        top.extend((race_title, ""))
    top.extend((
        marks,
        "推奨車券　3連単3点＋2車単3点（最終軸：ヴェロビ評価○）",
        "＊＊＊＊",
        trifecta,
        exacta,
        f"想定軸1着率　{float(circle_p1) * 100.0:.1f}%（当該レース内部推定）",
        "＊＊＊＊",
        "",
    ))
    if queue_text:
        top.extend((f"想定隊列　{queue_text}", ""))
    details = (
        "【最終検証買目】",
        f"1列目　{o}（ヴェロビ評価○）",
        f"3連単2列目　{a}（ヴェロビ評価◎）",
        f"相手3車　{t}・{d}・{x}",
        "計6点（3連単3点＋2車単3点）",
    )
    return {"top": top, "details": list(details),
            "trifecta_tickets": ((o, a, t), (o, a, d), (o, a, x)),
            "exacta_tickets": ((o, t), (o, d), (o, x))}


def _v335es_flow_top2_purchase_lines(profile, v_order=None):
    """v335gd：印の役割と券種別おすすめを生成する。

    ◎ = 軸
    ○ = 現行ヒモ
    ▲ = 配当適合車
        ◎→候補の内部2車単想定的中率×9車換算後配当数割合が最大。
    △ = 期待値車
        期待値指数100%以上から◎○▲との重複を除いて採用。
    × = 参考穴
        買目には使わず、残る期待値候補の中で期待値指数最大。

    買目:
      2車単 = ◎→○ / ◎→▲ / ◎→△
      3連複 = ◎-○-▲ / ◎-○-△ / ◎-▲-△
      3連単 = ◎→○→▲ / ◎→○→△

    △不在時だけ配当適合順位の次点で買目3車を補完する。
    """
    if not isinstance(profile, dict):
        return None

    # v335hl: この関数が呼ばれた時点の級別を直接固定する。
    # session_state / globals の間接参照に依存しない。
    _race_class_v335hl = str(race_class or "").strip()
    _single_flow_class_v335hl = _race_class_v335hl in ("ガールズ", "アドバンス")

    # v335hu：公開予想は保存済みの「最終三流れマップ」だけを使う。
    # STYLE_SEQ_MAP をここで再度finalizeすると詳細表示と二重化するため、再計算しない。
    _style_map = _v335hu_current_final_style_seq_map()
    if not isinstance(_style_map, dict):
        return None

    # ---------------------------------------------------------
    # 流れ比率（元の3流れを固定して使う）
    # ---------------------------------------------------------
    _ratio_map = {}
    try:
        _zone = globals().get("FLOW_RATIO_MAP_BY_ZONE", {}) or {}
        _vals = {
            "順流": float(_zone.get("順流", 0.0) or 0.0),
            "逆流": float(_zone.get("逆流", 0.0) or 0.0),
            "渦": float(_zone.get("渦", 0.0) or 0.0),
        }
        _tot = sum(_vals.values())
        if _tot > 0:
            _ratio_map = {k: float(v) / float(_tot) for k, v in _vals.items()}
    except Exception:
        _ratio_map = {}

    if not _ratio_map:
        try:
            _flow = globals().get("_flow", {}) or {}
            _vals = {
                "順流": float(_flow.get("FR", 0.0) or 0.0),
                "逆流": float(_flow.get("U", 0.0) or 0.0),
                "渦": float(_flow.get("VTX", 0.0) or 0.0),
            }
            _tot = sum(_vals.values())
            _ratio_map = (
                {k: float(v) / float(_tot) for k, v in _vals.items()}
                if _tot > 0 else {"順流": 1/3, "逆流": 1/3, "渦": 1/3}
            )
        except Exception:
            _ratio_map = {"順流": 1/3, "逆流": 1/3, "渦": 1/3}

    _fixed = {"順流": 0, "逆流": 1, "渦": 2}

    # ---------------------------------------------------------
    # 元の3流れを、現行処理どおり最終順位化する。
    # ---------------------------------------------------------
    _rows = []
    for _style in ("順流", "逆流", "渦"):
        _seq = _v281_unique_sequence(_style_map.get(_style, []) or [])
        if len(_seq) < 3:
            continue
        # v335hu：_style_map は既にポイントアップ＋開催日KO後の最終順位。
        _final = tuple(int(c) for c in _seq)
        _diag = {}
        if len(_final) < 3:
            continue
        _rows.append({
            "style": _style,
            "ratio": float(_ratio_map.get(_style, 0.0) or 0.0),
            "order": tuple(int(c) for c in _final),
            "diag": dict(_diag or {}),
            "fixed": int(_fixed[_style]),
        })

    _rows.sort(key=lambda r: (-float(r["ratio"]), int(r["fixed"])))
    _rows = _rows[:3]

    # v335hi：ガールズ／アドバンスはライン戦ではないため1流れだけで評価する。
    # 3流れの加重統合は行わず、既存の順流側最終着順を単騎戦の基準順位として100%採用する。
    _single_flow_v335hi = bool(_single_flow_class_v335hl)
    if _single_flow_v335hi:
        _single_row_v335hi = next(
            (dict(r) for r in _rows if str(r.get("style")) == "順流"),
            (dict(_rows[0]) if _rows else None),
        )
        if not _single_row_v335hi:
            return [
                "【想定着順予想】",
                "単騎戦データ不足",
                "",
                "【ヴェロビ分析による基本買目】",
                "単一流れを算出不可",
            ]
        _single_row_v335hi["style"] = "単騎"
        _single_row_v335hi["ratio"] = 1.0
        _single_row_v335hi["fixed"] = 0
        _rows = [_single_row_v335hi]

    if not _rows or (not _single_flow_v335hi and len(_rows) < 2):
        return [
            "【想定着順予想】",
            "展開別データ不足",
            "",
            "【ヴェロビ分析による基本買目】",
            "上位2流れ不足のため算出不可",
        ]

    _flow1 = _rows[0]
    _flow2 = _rows[0] if _single_flow_v335hi else _rows[1]
    _flow3 = None if _single_flow_v335hi else (_rows[2] if len(_rows) >= 3 else None)
    _order1 = tuple(int(c) for c in (_flow1.get("order") or tuple()))
    _order2 = _order1 if _single_flow_v335hi else tuple(int(c) for c in (_flow2.get("order") or tuple()))
    _order3 = _order1 if _single_flow_v335hi else tuple(int(c) for c in ((_flow3 or {}).get("order") or tuple()))
    if len(_order1) < 3 or (not _single_flow_v335hi and len(_order2) < 3):
        return [
            "【想定着順予想】",
            "展開別データ不足",
            "",
            "【ヴェロビ分析による基本買目】",
            "順位不足のため算出不可",
        ]

    def _rank_map(_order):
        return {int(c): int(i) for i, c in enumerate((_order or tuple()), start=1)}

    _rank1 = _rank_map(_order1)
    _rank2 = _rank_map(_order2)
    _rank3 = _rank_map(_order3)

    _cars = []
    for _seq in (_order1, _order2, _order3, tuple(int(x) for x in (v_order or tuple()))):
        for _c in (_seq or tuple()):
            _c = int(_c)
            if _c not in _cars:
                _cars.append(_c)

    # ---------------------------------------------------------
    # ライン情報（通常競輪のみ）。
    # v335hm：ガールズ／アドバンスは全車単騎なので、ここへライン情報を持ち込まない。
    # ---------------------------------------------------------
    _line_groups = []

    def _push_line(_raw):
        try:
            if isinstance(_raw, (list, tuple, set)):
                _xs = [int(x) for x in _raw if str(x).isdigit()]
            else:
                _xs = [int(ch) for ch in str(_raw) if ch.isdigit() and ch != "0"]
            _uniq = []
            for _x in _xs:
                if _x not in _uniq:
                    _uniq.append(_x)
            if _uniq and _uniq not in _line_groups:
                _line_groups.append(_uniq)
        except Exception:
            pass

    if not _single_flow_class_v335hl:
        try:
            _line_def = globals().get("line_def", {}) or {}
            if isinstance(_line_def, dict):
                for _members in _line_def.values():
                    _push_line(_members)
        except Exception:
            pass
        try:
            for _members in (globals().get("all_lines", []) or []):
                _push_line(_members)
        except Exception:
            pass

    _weighted_hit_map = dict(globals().get("V335DS_WEIGHTED_CAR_HIT_MAP", {}) or {})
    _weighted_myoumi_map = dict(globals().get("V335DS_WEIGHTED_CAR_MYOUMI_MAP", {}) or {})

    # ---------------------------------------------------------
    # 汎用ヘルパー
    # ---------------------------------------------------------
    def _line_relation_for(_axis_car, _car):
        _axis_car = int(_axis_car)
        _car = int(_car)
        for _line in _line_groups:
            if _axis_car in _line and _car in _line:
                try:
                    _ia = _line.index(_axis_car)
                    _ic = _line.index(_car)
                    return {
                        "same": True,
                        "behind": _ic > _ia,
                        "adjacent_behind": _ic == _ia + 1,
                        "distance": abs(_ic - _ia),
                    }
                except Exception:
                    return {"same": True, "behind": False, "adjacent_behind": False, "distance": 99}
        return {"same": False, "behind": False, "adjacent_behind": False, "distance": 99}

    def _center_out_sequence(_order, _axis_car):
        """期待値軸を中心に、右→左→右→左…で元順位の近傍を展開する。"""
        _seq = [int(c) for c in _v281_unique_sequence(_order or tuple())]
        _axis_car = int(_axis_car)
        if _axis_car not in _seq:
            return tuple()
        _idx = int(_seq.index(_axis_car))
        _out = [_axis_car]
        _step = 1
        while len(_out) < len(_seq):
            _right = _idx + _step
            _left = _idx - _step
            if _right < len(_seq):
                _out.append(int(_seq[_right]))
            if _left >= 0:
                _out.append(int(_seq[_left]))
            _step += 1
        return tuple(_out)

    def _force_axis_first(_order, _axis_car):
        _axis_car = int(_axis_car)
        _rest = [int(c) for c in (_order or tuple()) if int(c) != _axis_car]
        return tuple([_axis_car] + _rest)

    def _single_strength_factor_v335hn(_cars, _final_order):
        """
        ガールズ／アドバンス専用の個人地力係数。

        SBなし個人スコア v_wo を最優先で使う。
        v_wo が取れない場合だけ scores → KO_SCORE_MAP_FOR_SANTEN の順でフォールバックする。
        レース内z化→exp(z)で正値へ変換し、順位テンプレートではなく個体差を確率へ残す。
        """
        _cars = tuple(int(c) for c in (_cars or tuple()))
        _rank = {int(c): i for i, c in enumerate((_final_order or tuple()), start=1)}

        _src = globals().get("v_wo", {}) or globals().get("scores", {}) or globals().get("KO_SCORE_MAP_FOR_SANTEN", {}) or {}
        _vals = []
        for _car in _cars:
            _v = _v335br_safe_float(
                _src.get(int(_car), _src.get(str(int(_car)), 0.0)),
                0.0,
            )
            _vals.append((int(_car), float(_v)))

        _nums = [float(v) for _, v in _vals]
        if not _nums:
            return {}
        _mu = sum(_nums) / float(len(_nums))
        _var = sum((float(v) - _mu) ** 2 for v in _nums) / float(len(_nums))
        _sd = math.sqrt(max(_var, 0.0))

        _out = {}
        for _car, _v in _vals:
            if _sd > 1e-12:
                _z = (float(_v) - _mu) / _sd
                _z = max(-2.0, min(2.0, float(_z)))
                _factor = math.exp(_z)
            else:
                # 個人スコアが完全同値のときだけ、単騎順位を極小タイブレークに使う。
                _r = int(_rank.get(int(_car), len(_cars)))
                _factor = 1.0 + max(0.0, (len(_cars) - _r)) * 1e-6
            _out[int(_car)] = max(float(_factor), 1e-9)
        return _out

    def _single_rider_tactic_factor_v335hn(_profile, _cars, _finish_pos):
        """
        ガールズ／アドバンス専用の脚質適合。

        本人の逃/捲/差/マ構成 × 会場決まり手だけを見る。
        通常競輪の「今日のライン内役割」や single=捲り固定は使わない。
        3着は会場決まり手表がないため中立1.0。
        """
        _cars = tuple(int(c) for c in (_cars or tuple()))
        if int(_finish_pos) == 3:
            return {int(c): 1.0 for c in _cars}

        _vk = (_profile or {}).get("kimarite", {}) or {}
        if int(_finish_pos) == 1:
            _venue = {
                "逃": max(0.0, _v335br_safe_float(_vk.get("win_escape", 0.0), 0.0)),
                "捲": max(0.0, _v335br_safe_float(_vk.get("win_makuri", 0.0), 0.0)),
                "差": max(0.0, _v335br_safe_float(_vk.get("win_sashi", 0.0), 0.0)),
                "マ": max(0.0, _v335br_safe_float(_vk.get("win_sashi", 0.0), 0.0)),
            }
        else:
            _venue = {
                "逃": max(0.0, _v335br_safe_float(_vk.get("sec_escape", 0.0), 0.0)),
                "捲": max(0.0, _v335br_safe_float(_vk.get("sec_makuri", 0.0), 0.0)),
                "差": max(0.0, _v335br_safe_float(_vk.get("sec_sashi", 0.0), 0.0)),
                "マ": max(0.0, _v335br_safe_float(_vk.get("sec_mark", 0.0), 0.0)),
            }

        # 会場決まり手が未入力なら脚質差を無理に作らず中立。
        if sum(float(v) for v in _venue.values()) <= 1e-12:
            return {int(c): 1.0 for c in _cars}

        _raw = {}
        for _car in _cars:
            _prof = _v335br_rider_tactic_profile(int(_car))
            _fit = sum(
                float(_prof.get(k, 0.0)) * float(_venue.get(k, 0.0))
                for k in ("逃", "捲", "差", "マ")
            )
            _raw[int(_car)] = max(float(_fit), 1e-9)

        _mean = sum(_raw.values()) / float(len(_raw)) if _raw else 0.0
        if _mean <= 1e-12:
            return {int(c): 1.0 for c in _cars}
        return {
            int(c): max(float(_raw.get(int(c), _mean)) / float(_mean), 1e-9)
            for c in _cars
        }

    def _single_flow_position_probability_map_v335hn(_order, _finish_pos):
        """
        ガールズ／アドバンス専用の着順別個人確率。

        v335hmの n-|順位-着順| という順位固定テンプレートは使わない。
        代わりに、通常確率モデルからライン要素だけを除いた3信号を使う。
          1) SBなし個人スコア(v_wo)
          2) 会場の車番別1/2/3着率
          3) 本人の脚質構成×会場決まり手
        3信号を幾何平均し、全車で正規化する。
        """
        _o = tuple(int(c) for c in (_order or tuple()))
        if not _o:
            return {}

        _sf_map = _single_strength_factor_v335hn(_o, _o)
        _cf_map = _v335br_car_number_position_factor(profile, _o, _finish_pos)
        _tf_map = _single_rider_tactic_factor_v335hn(profile, _o, _finish_pos)

        _raw = {}
        for _car in _o:
            _sf = max(float(_sf_map.get(int(_car), 1.0)), 1e-9)
            _cf = max(float(_cf_map.get(int(_car), 1.0)), 1e-9)
            _tf = max(float(_tf_map.get(int(_car), 1.0)), 1e-9)
            _raw[int(_car)] = max((_sf * _cf * _tf) ** (1.0 / 3.0), 1e-12)

        _total = sum(_raw.values())
        if _total <= 0.0:
            _eq = 1.0 / float(len(_o))
            return {int(c): _eq for c in _o}
        return {int(c): float(_raw[int(c)]) / float(_total) for c in _o}

    def _prob_maps_for_order(_order):
        try:
            _o = tuple(int(c) for c in (_order or tuple()))
            if _single_flow_class_v335hl:
                return (
                    _single_flow_position_probability_map_v335hn(_o, 1),
                    _single_flow_position_probability_map_v335hn(_o, 2),
                    _single_flow_position_probability_map_v335hn(_o, 3),
                )
            return (
                _v335br_position_probability_map(profile, _o, 1),
                _v335br_position_probability_map(profile, _o, 2),
                _v335br_position_probability_map(profile, _o, 3),
            )
        except Exception:
            return {}, {}, {}

    def _quinella_prob_with(_a, _b, _p1, _p2, _p3):
        try:
            _ab = _v335br_ticket_probability((int(_a), int(_b)), _p1, _p2, _p3)
            _ba = _v335br_ticket_probability((int(_b), int(_a)), _p1, _p2, _p3)
            return max(0.0, min(1.0, float(_ab) + float(_ba)))
        except Exception:
            return None

    def _exacta_prob_with(_a, _b, _p1, _p2, _p3):
        try:
            return _v335br_ticket_probability((int(_a), int(_b)), _p1, _p2, _p3)
        except Exception:
            return None

    def _trifecta_prob_with(_a, _b, _c, _p1, _p2, _p3):
        try:
            return _v335br_ticket_probability((int(_a), int(_b), int(_c)), _p1, _p2, _p3)
        except Exception:
            return None

    def _prob_text(_prob):
        return "算出不可" if _prob is None else f"{float(_prob) * 100.0:.2f}%"


    def _trio_prob_with_v335gc(_a, _b, _c, _p1, _p2, _p3):
        """3連複3車の順列6通りを合算した内部想定的中率。"""
        try:
            _a, _b, _c = int(_a), int(_b), int(_c)
            _orders = (
                (_a, _b, _c), (_a, _c, _b),
                (_b, _a, _c), (_b, _c, _a),
                (_c, _a, _b), (_c, _b, _a),
            )
            _total = 0.0
            for _ticket in _orders:
                _v = _v335br_ticket_probability(_ticket, _p1, _p2, _p3)
                _total += max(0.0, float(_v))
            return max(0.0, min(1.0, float(_total)))
        except Exception:
            return None

    def _group_hit_prob_v335gc(_probs):
        _total = 0.0
        _has = False
        for _p in (_probs or []):
            if _p is None:
                continue
            try:
                _v = float(_p)
            except Exception:
                continue
            if _v < 0.0:
                continue
            _total += _v
            _has = True
        return float(_total) if _has else None

    def _hit_stars_v335gc(_group_prob):
        if _group_prob is None:
            return "★"
        _pct = float(_group_prob) * 100.0
        if _pct >= 10.0:
            return "★★★"
        if _pct >= 1.0:
            return "★★"
        return "★"

    def _group_theoretical_odds_v335gc(_probs):
        """等額買いグループの理論平均配当 = 点数 / 合計的中率。"""
        _valid = []
        for _p in (_probs or []):
            if _p is None:
                continue
            try:
                _v = float(_p)
            except Exception:
                continue
            if _v > 0.0:
                _valid.append(_v)
        if not _valid:
            return None
        _sum = sum(_valid)
        if _sum <= 0.0:
            return None
        return float(len(_valid)) / float(_sum)

    def _value_stars_v335gc(_probs):
        _odds = _group_theoretical_odds_v335gc(_probs)
        if _odds is None:
            return "☆"
        if _odds >= 30.0:
            return "☆☆☆"
        if _odds >= 10.0:
            return "☆☆"
        return "☆"


    def _uniform_prob_floor_v335gn(_ticket_type):
        """出走数nに対する券種別の均等確率（期待値指数100%基準）を返す。"""
        try:
            _n = len(set(int(c) for c in (_cars or [])))
        except Exception:
            return None

        if str(_ticket_type) == "2車単":
            if _n < 2:
                return None
            _den = float(_n * (_n - 1))
        elif str(_ticket_type) == "3連複":
            if _n < 3:
                return None
            _den = float(_n * (_n - 1) * (_n - 2)) / 6.0
        elif str(_ticket_type) == "3連単":
            if _n < 3:
                return None
            _den = float(_n * (_n - 1) * (_n - 2))
        else:
            return None

        if _den <= 0.0:
            return None
        return 1.0 / _den

    def _variable_cut_v335gf(_rows, _ticket_type):
        """期待値指数順に並べ、100%以上を購入ライン、100%未満を次点候補にする。"""
        _floor = _uniform_prob_floor_v335gn(_ticket_type)
        if _floor is None or float(_floor) <= 0.0:
            return [], [], []

        _valid = []
        for _r in (_rows or []):
            try:
                _p = float(_r.get("prob"))
            except Exception:
                continue
            if _p < 0.0:
                continue

            _rr = dict(_r)
            _rr["prob"] = float(_p)
            _rr["ev_index"] = (float(_p) / float(_floor)) * 100.0
            _valid.append(_rr)

        _valid.sort(
            key=lambda r: (
                -float(r.get("ev_index", -1.0)),
                -float(r.get("prob", -1.0)),
                -float(r.get("total_score", -1.0) or -1.0),
                str(r.get("sort_key", "")),
            )
        )
        if not _valid:
            return [], [], []

        _eps = 1e-12
        _selected = [
            _r for _r in _valid
            if float(_r.get("ev_index", 0.0)) + _eps >= 100.0
        ]
        _rejected = [
            _r for _r in _valid
            if float(_r.get("ev_index", 0.0)) + _eps < 100.0
        ]
        return _selected + _rejected, _selected, _rejected

    def _role_text_v335gf(_car, _role_by_car):
        try:
            return str(_role_by_car.get(int(_car), ""))
        except Exception:
            return ""

    def _append_variable_rows_v335gf(_lines_out, _all_rows, _selected_rows, _formatter):
        """購入ライン→次点候補ラインを表示する。次点が無い場合も境界線を残す。"""
        _all_rows = list(_all_rows or [])
        _sel_n = len(_selected_rows or [])

        for _i, _r in enumerate(_all_rows[:_sel_n]):
            _lines_out.append(_formatter(_r))

        _lines_out.append("──── 次点候補 ────")

        _next_rows = _all_rows[_sel_n:]
        if _next_rows:
            for _r in _next_rows:
                _lines_out.append(_formatter(_r))
        else:
            _lines_out.append("該当なし")


    def _position_fit_map_v335gh(_pos_map):
        """着順適合度を車番間で0～1へ順位正規化。同率は平均順位。"""
        try:
            _items = [(int(c), float(v)) for c, v in dict(_pos_map or {}).items()]
            _n = len(_items)
            if _n <= 0:
                return {}
            if _n == 1:
                return {_items[0][0]: 1.0}

            _bucket = {}
            for _car, _p in _items:
                _bucket.setdefault(round(float(_p), 15), []).append(int(_car))

            _result = {}
            _rank_start = 1
            for _p_key in sorted(_bucket.keys(), reverse=True):
                _cars_same = list(_bucket.get(_p_key, []) or [])
                _rank_end = _rank_start + len(_cars_same) - 1
                _avg_rank = (float(_rank_start) + float(_rank_end)) / 2.0
                _fit = 1.0 - ((float(_avg_rank) - 1.0) / float(_n - 1))
                _fit = max(0.0, min(1.0, float(_fit)))
                for _car in _cars_same:
                    _result[int(_car)] = float(_fit)
                _rank_start = _rank_end + 1
            return _result
        except Exception:
            return {}

    def _current_fit_maps_v335gj():
        """_p1/_p2/_p3_map 生成後に着順適合マップを遅延生成する。"""
        return (
            _position_fit_map_v335gh(_p1_map),
            _position_fit_map_v335gh(_p2_map),
            _position_fit_map_v335gh(_p3_map),
        )

    def _ordered_myoumi_raw_v335gh(_ticket):
        """v335hs：外部AI印を使わず、内部想定確率→配当帯適合だけで順序付き券の妙味を作る。"""
        try:
            _ticket = tuple(int(x) for x in (_ticket or tuple()))
            if len(_ticket) == 2 and len(set(_ticket)) == 2:
                _p = _exacta_prob_with(
                    _ticket[0], _ticket[1], _p1_map, _p2_map, _p3_map
                )
                if _p is None:
                    return None
                _v = _distribution_band_v335fz("2車単", _p).get("selection_score", -1.0)
            elif len(_ticket) == 3 and len(set(_ticket)) == 3:
                _p = _trifecta_prob_with(
                    _ticket[0], _ticket[1], _ticket[2], _p1_map, _p2_map, _p3_map
                )
                if _p is None:
                    return None
                _v = _distribution_band_v335fz("3連単", _p).get("selection_score", -1.0)
            else:
                return None
            _v = float(_v)
            return _v if math.isfinite(_v) and _v >= 0.0 else None
        except Exception:
            return None

    def _trio_myoumi_raw_v335gh(_cars3):
        """3連複は同一3車の6順列の順序付き妙味rawを平均する。"""
        try:
            _cars3 = tuple(int(x) for x in (_cars3 or tuple()))
            if len(_cars3) != 3 or len(set(_cars3)) != 3:
                return None
            _vals = []
            for _perm in permutations(_cars3, 3):
                _v = _ordered_myoumi_raw_v335gh(_perm)
                if _v is not None:
                    _vals.append(float(_v))
            if not _vals:
                return None
            return sum(_vals) / float(len(_vals))
        except Exception:
            return None

    def _deviation_map_v335ha(_value_map):
        """値の母集団を平均50・標準偏差10の偏差値へ変換する。"""
        _clean = {}
        for _k, _v in dict(_value_map or {}).items():
            try:
                _fv = float(_v)
            except Exception:
                continue
            if not math.isfinite(_fv):
                continue
            _clean[_k] = _fv
        if not _clean:
            return {}
        _vals = list(_clean.values())
        _mean = sum(_vals) / float(len(_vals))
        _var = sum((v - _mean) ** 2 for v in _vals) / float(len(_vals))
        _sd = float(_var) ** 0.5
        if _sd <= 1e-12:
            return {_k: 50.0 for _k in _clean}
        return {
            _k: 50.0 + 10.0 * ((float(_v) - _mean) / _sd)
            for _k, _v in _clean.items()
        }

    def _ticket_deviation_maps_v335ha(_axis_override=None):
        """
        v335hb：
        ◎を固定した買目だけを母集団として、的中・妙味を偏差値化する。

        2車単：◎→相手（7車なら6通り）
        3連複：◎を含む3車組（7車なら15通り）
        3連単：◎1着固定（7車なら30通り）
        """
        _cars_all = tuple(int(c) for c in (_cars or []))
        _axis_v335hb = int(_axis_gc if _axis_override is None else _axis_override)

        # 2車単：◎→相手のみ
        _ex_hit, _ex_val = {}, {}
        for _b in _cars_all:
            if int(_b) == _axis_v335hb:
                continue
            _t = (_axis_v335hb, int(_b))
            _p = _exacta_prob_with(
                _t[0], _t[1], _p1_map, _p2_map, _p3_map
            )
            if _single_flow_class_v335hl:
                _m = None if _p is None else float(
                    _distribution_band_v335fz("2車単", _p).get("selection_score", -1.0)
                )
            else:
                _m = _ordered_myoumi_raw_v335gh(_t)
            if _p is not None:
                _ex_hit[_t] = float(_p)
            if _m is not None and float(_m) >= 0.0:
                _ex_val[_t] = float(_m)

        # 3連複：◎を必ず含む全組合せ
        _others = [int(c) for c in _cars_all if int(c) != _axis_v335hb]
        _trio_hit, _trio_val = {}, {}
        for _i in range(len(_others)):
            for _j in range(_i + 1, len(_others)):
                _t = tuple(sorted((
                    _axis_v335hb,
                    int(_others[_i]),
                    int(_others[_j]),
                )))
                _p = _trio_prob_with_v335gc(
                    _t[0], _t[1], _t[2], _p1_map, _p2_map, _p3_map
                )
                if _single_flow_class_v335hl:
                    # 3連複は公開買目では使わない。内部整合用として、
                    # 6順列の3連単配当適合値を平均し、同じ単騎確率だけから値を作る。
                    _vals_v335hm = []
                    for _perm_v335hm in permutations(_t, 3):
                        _pp_v335hm = _trifecta_prob_with(
                            _perm_v335hm[0], _perm_v335hm[1], _perm_v335hm[2],
                            _p1_map, _p2_map, _p3_map
                        )
                        if _pp_v335hm is not None:
                            _sv_v335hm = _distribution_band_v335fz(
                                "3連単", _pp_v335hm
                            ).get("selection_score", -1.0)
                            try:
                                if float(_sv_v335hm) >= 0.0:
                                    _vals_v335hm.append(float(_sv_v335hm))
                            except Exception:
                                pass
                    _m = (sum(_vals_v335hm) / float(len(_vals_v335hm))) if _vals_v335hm else None
                else:
                    _m = _trio_myoumi_raw_v335gh(_t)
                if _p is not None:
                    _trio_hit[_t] = float(_p)
                if _m is not None:
                    _trio_val[_t] = float(_m)

        # 3連単：◎1着固定、2・3着は残り車の全順列
        _tf_hit, _tf_val = {}, {}
        for _b in _others:
            for _c in _others:
                if int(_c) == int(_b):
                    continue
                _t = (_axis_v335hb, int(_b), int(_c))
                _p = _trifecta_prob_with(
                    _t[0], _t[1], _t[2], _p1_map, _p2_map, _p3_map
                )
                if _single_flow_class_v335hl:
                    _m = None if _p is None else float(
                        _distribution_band_v335fz("3連単", _p).get("selection_score", -1.0)
                    )
                else:
                    _m = _ordered_myoumi_raw_v335gh(_t)
                if _p is not None:
                    _tf_hit[_t] = float(_p)
                if _m is not None and float(_m) >= 0.0:
                    _tf_val[_t] = float(_m)

        return {
            "2車単_hit": _deviation_map_v335ha(_ex_hit),
            "2車単_value": _deviation_map_v335ha(_ex_val),
            "3連複_hit": _deviation_map_v335ha(_trio_hit),
            "3連複_value": _deviation_map_v335ha(_trio_val),
            "3連単_hit": _deviation_map_v335ha(_tf_hit),
            "3連単_value": _deviation_map_v335ha(_tf_val),
        }

    def _percentile_score_v335gh(_rows, _raw_key):
        """raw高い順を0～100へ順位正規化。同率は平均順位。"""
        try:
            _vals = []
            for _i, _r in enumerate(_rows or []):
                _v = _r.get(_raw_key)
                if _v is None:
                    continue
                _vals.append((_i, float(_v)))
            _n = len(_vals)
            if _n <= 0:
                return {}
            if _n == 1:
                return {_vals[0][0]: 100.0}

            _bucket = {}
            for _i, _v in _vals:
                _bucket.setdefault(round(float(_v), 15), []).append(int(_i))

            _result = {}
            _rank_start = 1
            for _v_key in sorted(_bucket.keys(), reverse=True):
                _idxs = list(_bucket.get(_v_key, []) or [])
                _rank_end = _rank_start + len(_idxs) - 1
                _avg_rank = (float(_rank_start) + float(_rank_end)) / 2.0
                _score = 100.0 * (
                    1.0 - ((float(_avg_rank) - 1.0) / float(_n - 1))
                )
                _score = max(0.0, min(100.0, float(_score)))
                for _i in _idxs:
                    _result[int(_i)] = float(_score)
                _rank_start = _rank_end + 1
            return _result
        except Exception:
            return {}

    def _attach_total_scores_v335gh(_rows, _ticket_type):
        """
        的中点＋妙味点の50:50総合点を付加。
        的中点：券種内の最大想定的中率=100。
        妙味点：既存妙味評価×着順適合度を券種内0～100へ順位正規化。
        """
        _rows2 = [dict(r) for r in (_rows or [])]
        if not _rows2:
            return []

        _max_p = max(
            [max(0.0, float(r.get("prob", 0.0) or 0.0)) for r in _rows2] or [0.0]
        )

        for _r in _rows2:
            _p = max(0.0, float(_r.get("prob", 0.0) or 0.0))
            _r["hit_score"] = (
                100.0 * _p / float(_max_p)
                if _max_p > 0.0 else 0.0
            )

            if str(_ticket_type) == "2車単":
                _ticket = (int(_axis_gc), int(_r["opp"]))
                _r["myoumi_raw"] = _ordered_myoumi_raw_v335gh(_ticket)
            elif str(_ticket_type) == "3連複":
                _ticket = (int(_axis_gc), int(_r["x"]), int(_r["y"]))
                _r["myoumi_raw"] = _trio_myoumi_raw_v335gh(_ticket)
            else:
                _ticket = (
                    int(_axis_gc),
                    int(_r["second"]),
                    int(_r["third"]),
                )
                _r["myoumi_raw"] = _ordered_myoumi_raw_v335gh(_ticket)

        _myoumi_score_map = _percentile_score_v335gh(_rows2, "myoumi_raw")
        for _i, _r in enumerate(_rows2):
            _m = float(_myoumi_score_map.get(int(_i), 50.0))
            _r["myoumi_score"] = _m
            _r["total_score"] = (
                float(_r.get("hit_score", 0.0)) + float(_m)
            ) / 2.0

        return _rows2


    # ---------------------------------------------------------
    # v335fz：配当数分布
    # ユーザー提示資料
    # 2017/1/1～2019/12/31、S級・A1/A2班、9車立て。
    # 「配当数」列を使用し、回収率列は最終3点選抜には使わない。
    #
    # 区分は元資料が対数目盛（約10^0.25刻み）のため、
    # 表示上の丸め境界ではなく連続境界で判定する。
    # ---------------------------------------------------------
    _PAYOUT_HIT_SHARE_EXACTA_V335FZ = (
        ("1.0～1.7",       10.0 ** 0.25,  0.970),
        ("1.8～3.1",       10.0 ** 0.50,  6.110),
        ("3.2～5.6",       10.0 ** 0.75, 12.690),
        ("5.7～9.9",       10.0 ** 1.00, 14.870),
        ("10.0～17.7",     10.0 ** 1.25, 16.530),
        ("17.8～31.6",     10.0 ** 1.50, 16.170),
        ("31.7～56.2",     10.0 ** 1.75, 13.020),
        ("56.3～99.9",     10.0 ** 2.00,  9.020),
        ("100.0～177.8",   10.0 ** 2.25,  5.730),
        ("177.9～316.2",   10.0 ** 2.50,  3.040),
        ("316.3～562.3",   10.0 ** 2.75,  1.290),
        ("562.4～999.9",   10.0 ** 3.00,  0.440),
        ("1000.0～1778.2", 10.0 ** 3.25,  0.083),
        ("1778.3～3162.2", 10.0 ** 3.50,  0.021),
        ("3162.3～5623.4", 10.0 ** 3.75,  0.005),
        ("5623.5～9999.8", 10.0 ** 4.00,  0.000),
        ("9999.9～",       float("inf"), 0.002),
    )

    _PAYOUT_HIT_SHARE_TRIFECTA_V335FZ = (
        ("1.0～1.7",       10.0 ** 0.25,  0.00),
        ("1.8～3.1",       10.0 ** 0.50,  0.23),
        ("3.2～5.6",       10.0 ** 0.75,  1.66),
        ("5.7～9.9",       10.0 ** 1.00,  4.22),
        ("10.0～17.7",     10.0 ** 1.25,  8.24),
        ("17.8～31.6",     10.0 ** 1.50, 10.97),
        ("31.7～56.2",     10.0 ** 1.75, 13.17),
        ("56.3～99.9",     10.0 ** 2.00, 14.00),
        ("100.0～177.8",   10.0 ** 2.25, 13.41),
        ("177.9～316.2",   10.0 ** 2.50, 11.64),
        ("316.3～562.3",   10.0 ** 2.75,  9.09),
        ("562.4～999.9",   10.0 ** 3.00,  6.43),
        ("1000.0～1778.2", 10.0 ** 3.25,  3.72),
        ("1778.3～3162.2", 10.0 ** 3.50,  2.04),
        ("3162.3～5623.4", 10.0 ** 3.75,  0.82),
        ("5623.5～9999.8", 10.0 ** 4.00,  0.28),
        ("9999.9～",       float("inf"), 0.08),
    )

    def _nine_car_odds_factor_v335ga(_ticket_type, _n_cars):
        """当該車立ての理論オッズを9車立て相当へ正規化する係数。"""
        try:
            _n = int(_n_cars)
        except Exception:
            return 1.0

        if str(_ticket_type) == "2車単":
            if _n < 2:
                return 1.0
            _den = float(_n * (_n - 1))
            return 72.0 / _den if _den > 0.0 else 1.0

        # 3連単
        if _n < 3:
            return 1.0
        _den = float(_n * (_n - 1) * (_n - 2))
        return 504.0 / _den if _den > 0.0 else 1.0

    def _distribution_band_v335fz(_ticket_type, _prob):
        """想定的中率p→理論オッズ→9車換算→該当配当帯・配当数割合。"""
        try:
            _p = float(_prob)
        except Exception:
            _p = -1.0

        if _p <= 0.0:
            return {
                "theoretical_odds": None,
                "nine_car_odds": None,
                "nine_car_factor": 1.0,
                "band": None,
                "hit_share": 0.0,
                "selection_score": -1.0,
            }

        _odds = 1.0 / _p
        try:
            _n_cars_v335ga = len(_cars)
        except Exception:
            _n_cars_v335ga = 9

        _factor = _nine_car_odds_factor_v335ga(
            _ticket_type, _n_cars_v335ga
        )
        _nine_car_odds = float(_odds) * float(_factor)

        _table = (
            _PAYOUT_HIT_SHARE_EXACTA_V335FZ
            if str(_ticket_type) == "2車単"
            else _PAYOUT_HIT_SHARE_TRIFECTA_V335FZ
        )

        _label = None
        _share = 0.0
        for _band_label, _upper, _hit_share in _table:
            if float(_nine_car_odds) < float(_upper):
                _label = str(_band_label)
                _share = float(_hit_share)
                break

        if _label is None:
            _label = str(_table[-1][0])
            _share = float(_table[-1][2])

        # 内部想定的中率はそのまま。
        # 配当帯だけ9車相当に正規化して、9車立て配当分布と比較する。
        _score = float(_p) * (float(_share) / 100.0)

        return {
            "theoretical_odds": float(_odds),
            "nine_car_odds": float(_nine_car_odds),
            "nine_car_factor": float(_factor),
            "band": _label,
            "hit_share": float(_share),
            "selection_score": float(_score),
        }

    def _selection_diag_v335fz(_ticket_type, _prob):
        _d = _distribution_band_v335fz(_ticket_type, _prob)
        if _d.get("theoretical_odds") is None:
            return "配当分布算出不可"
        return (
            f"理論オッズ {float(_d['theoretical_odds']):.1f}倍"
            f"／9車換算 {float(_d['nine_car_odds']):.1f}倍"
            f"／配当帯 {_d['band']}倍"
            f"／配当数割合 {float(_d['hit_share']):.3f}%"
            f"／選抜値 {float(_d['selection_score']) * 100.0:.4f}"
        )

    # ---------------------------------------------------------
    # v335fy：ヴェロビ想定的中率を「理論オッズ=1/p」へ変換し、
    # ユーザー提示の2017～2019年・9車立て市場データの
    # オッズ帯別回収率へ照合する。
    #
    # 左端/右端は画像表示上は丸められているため、
    # 実際の区分は対数目盛（10^0.25刻み）として連続的に扱う。
    # 例：1.8～3.1表示 = 10^0.25 ～ 10^0.50 未満。
    # ---------------------------------------------------------
    _MARKET_ROI_EXACTA_V335FY = (
        ("1.0～1.7",       10.0 ** 0.25, 81.81),
        ("1.8～3.1",       10.0 ** 0.50, 74.94),
        ("3.2～5.6",       10.0 ** 0.75, 78.38),
        ("5.7～9.9",       10.0 ** 1.00, 77.97),
        ("10.0～17.7",     10.0 ** 1.25, 77.38),
        ("17.8～31.6",     10.0 ** 1.50, 77.75),
        ("31.7～56.2",     10.0 ** 1.75, 75.90),
        ("56.3～99.9",     10.0 ** 2.00, 70.44),
        ("100.0～177.8",   10.0 ** 2.25, 67.19),
        ("177.9～316.2",   10.0 ** 2.50, 60.12),
        ("316.3～562.3",   10.0 ** 2.75, 51.23),
        ("562.4～999.9",   10.0 ** 3.00, 45.73),
        ("1000.0～1778.2", 10.0 ** 3.25, 31.24),
        ("1778.3～3162.2", 10.0 ** 3.50, 41.98),
        ("3162.3～5623.4", 10.0 ** 3.75, 61.93),
        ("5623.5～9999.8", 10.0 ** 4.00, 0.00),
        ("9999.9～",       float("inf"), 20.21),
    )

    _MARKET_ROI_TRIFECTA_V335FY = (
        ("1.0～1.7",       10.0 ** 0.25, 0.00),
        ("1.8～3.1",       10.0 ** 0.50, 85.82),
        ("3.2～5.6",       10.0 ** 0.75, 84.59),
        ("5.7～9.9",       10.0 ** 1.00, 80.00),
        ("10.0～17.7",     10.0 ** 1.25, 80.24),
        ("17.8～31.6",     10.0 ** 1.50, 73.99),
        ("31.7～56.2",     10.0 ** 1.75, 74.02),
        ("56.3～99.9",     10.0 ** 2.00, 76.31),
        ("100.0～177.8",   10.0 ** 2.25, 77.95),
        ("177.9～316.2",   10.0 ** 2.50, 77.97),
        ("316.3～562.3",   10.0 ** 2.75, 75.03),
        ("562.4～999.9",   10.0 ** 3.00, 72.20),
        ("1000.0～1778.2", 10.0 ** 3.25, 62.72),
        ("1778.3～3162.2", 10.0 ** 3.50, 58.87),
        ("3162.3～5623.4", 10.0 ** 3.75, 50.09),
        ("5623.5～9999.8", 10.0 ** 4.00, 44.48),
        ("9999.9～",       float("inf"), 41.04),
    )

    def _theoretical_odds_v335fy(_prob):
        """ヴェロビ想定的中率pを理論オッズ1/pへ変換する。実オッズではない。"""
        try:
            _p = float(_prob)
        except Exception:
            return None
        if _p <= 0.0:
            return None
        return 1.0 / _p

    def _market_band_v335fy(_ticket_type, _prob):
        """券種と想定的中率から、理論オッズ帯と市場帯回収率を返す。"""
        _odds = _theoretical_odds_v335fy(_prob)
        if _odds is None:
            return {
                "theoretical_odds": None,
                "band": None,
                "market_roi": None,
            }

        _table = (
            _MARKET_ROI_EXACTA_V335FY
            if str(_ticket_type) == "2車単"
            else _MARKET_ROI_TRIFECTA_V335FY
        )
        for _label, _upper, _roi in _table:
            if float(_odds) < float(_upper):
                return {
                    "theoretical_odds": float(_odds),
                    "band": str(_label),
                    "market_roi": float(_roi),
                }

        return {
            "theoretical_odds": float(_odds),
            "band": "9999.9～",
            "market_roi": float(_table[-1][2]),
        }

    def _market_diag_text_v335fy(_ticket_type, _prob):
        """公開表示用。実オッズと誤認しないよう『理論オッズ』と明記する。"""
        _d = _market_band_v335fy(_ticket_type, _prob)
        _odds = _d.get("theoretical_odds")
        _band = _d.get("band")
        _roi = _d.get("market_roi")
        if _odds is None or _band is None or _roi is None:
            return "理論オッズ 算出不可／市場帯 算出不可"
        return (
            f"理論オッズ {float(_odds):.1f}倍"
            f"／市場帯 {_band}倍"
            f"／市場帯回収率 {float(_roi):.2f}%"
        )

    def _scenario_candidate_rows(_axis_car, _srows, _p1, _p2, _p3):
        """指定軸と指定3流れで、現行B/C/D選定に必要な候補データを作る。"""
        _axis_car = int(_axis_car)
        _so1 = tuple(int(c) for c in ((_srows[0] if len(_srows) >= 1 else {}).get("order") or tuple()))
        _so2 = tuple(int(c) for c in ((_srows[1] if len(_srows) >= 2 else {}).get("order") or tuple()))
        _so3 = tuple(int(c) for c in ((_srows[2] if len(_srows) >= 3 else {}).get("order") or tuple()))
        _sr1 = _rank_map(_so1)
        _sr2 = _rank_map(_so2)
        _sr3 = _rank_map(_so3)

        _scenario_cars = []
        for _seq in (_so1, _so2, _so3, tuple(_cars)):
            for _c in (_seq or tuple()):
                _c = int(_c)
                if _c not in _scenario_cars:
                    _scenario_cars.append(_c)

        _out = []
        for _c in _scenario_cars:
            _c = int(_c)
            if _c == _axis_car:
                continue
            _q = _quinella_prob_with(_axis_car, _c, _p1, _p2, _p3)
            _e = _exacta_prob_with(_axis_car, _c, _p1, _p2, _p3)
            _rel = (
                {"same": False, "behind": False, "adjacent_behind": False, "distance": 99}
                if _single_flow_class_v335hl
                else _line_relation_for(_axis_car, _c)
            )
            _r1 = int(_sr1.get(_c, 999))
            _r2 = int(_sr2.get(_c, 999))
            _r3 = int(_sr3.get(_c, 999))
            try:
                _hit_v = float(_weighted_hit_map.get(_c, _weighted_hit_map.get(str(_c), 0.0)) or 0.0)
            except Exception:
                _hit_v = 0.0
            try:
                _myoumi_v = float(_weighted_myoumi_map.get(_c, _weighted_myoumi_map.get(str(_c), 0.0)) or 0.0)
            except Exception:
                _myoumi_v = 0.0
            _out.append({
                "car": _c,
                "qprob": -1.0 if _q is None else float(_q),
                "eprob": -1.0 if _e is None else float(_e),
                "r1": _r1,
                "r2": _r2,
                "r3": _r3,
                "max12": max(_r1, _r2),
                "sum12": _r1 + _r2,
                "same_line": bool(_rel.get("same", False)),
                "behind": bool(_rel.get("behind", False)),
                "adjacent_behind": bool(_rel.get("adjacent_behind", False)),
                "line_distance": int(_rel.get("distance", 99)),
                "hit_value": float(_hit_v),
                "myoumi_value": float(_myoumi_v),
            })
        return _out

    def _select_hit_himo(_candidate_rows):
        if not _candidate_rows:
            return None, None
        _row = max(
            _candidate_rows,
            key=lambda r: (
                float(r.get("qprob", -1.0)),
                int(bool(r.get("adjacent_behind", False))),
                int(bool(r.get("behind", False))),
                int(bool(r.get("same_line", False))),
                # v335hs：外部AI印を含み得る旧加重hit_valueは○選抜に使わない。
                -int(r.get("max12", 999)),
                -int(r.get("sum12", 999)),
                -int(r.get("car", 99)),
            ),
        )
        return int(_row["car"]), _row

    def _select_value_himos(_candidate_rows, _hit_himo, _n_cars):
        """指定軸→候補の2車単内部確率で、期待値指数100%以上だけ最大2車。"""
        _n_cars = max(2, int(_n_cars))
        _target = 1.0 / float(_n_cars * (_n_cars - 1))
        _eps = 1e-12
        _pool = []
        for _r in (_candidate_rows or []):
            if _hit_himo is not None and int(_r.get("car")) == int(_hit_himo):
                continue
            try:
                _p = float(_r.get("eprob", -1.0))
            except Exception:
                _p = -1.0
            if _p >= (float(_target) - _eps):
                _pool.append(_r)
        _pool = sorted(
            _pool,
            key=lambda r: (
                max(0.0, float(r.get("eprob", -1.0)) - float(_target)),
                -float(r.get("qprob", -1.0)),
                int(r.get("car", 99)),
            ),
        )
        _rows_sel = list(_pool[:2])
        return [int(r["car"]) for r in _rows_sel], _rows_sel, float(_target)

    # ---------------------------------------------------------
    # A：共通軸。流れ1位＋2位の共通順位。
    # ---------------------------------------------------------
    def _axis_key(_c):
        _r1 = int(_rank1.get(int(_c), 999))
        _r2 = int(_rank2.get(int(_c), 999))
        return (max(_r1, _r2), _r1 + _r2, _r1, int(_c))

    _axis_candidates = [int(c) for c in _cars if int(c) in _rank1 and int(c) in _rank2]
    if not _axis_candidates:
        return [
            "【想定着順予想】",
            "共通軸候補なし",
            "",
            "【ヴェロビ分析による基本買目】",
            "共通軸を算出不可",
        ]

    # ---------------------------------------------------------
    # v335gy：◎を「素直な共通軸」へ戻す。
    #
    # v335glでは、いったん算出した従来◎（共通軸）を旧◎として、
    # 旧◎以外から妙味評価で最終◎を選び直していた。
    # v335gyではこの再選抜を行わず、上位2流れの共通順位から
    # _axis_key で決まる従来◎を、そのまま最終◎として採用する。
    #
    # ○はこの◎を基準に、直後の既存 _select_hit_himo() で再計算する。
    # したがって「表示上の◎○を単純swap」するのではなく、
    # ◎を素直な軸へ戻したうえで○も既存ロジックどおり再選定する。
    # ---------------------------------------------------------
    _base_axis_v335gl = int(min(_axis_candidates, key=_axis_key))
    _axis = int(_base_axis_v335gl)

    # v335hp：ガールズ／アドバンスは単騎100%の想定着順をそのまま印へ使う。
    # ◎＝単騎順位1位。通常競輪は従来の共通軸ロジックを維持する。
    if _single_flow_class_v335hl and len(_order1) >= 1:
        _axis = int(_order1[0])

    def _weighted_avg_rank_v335gl(_car):
        """全成立流れの想定比率で加重した着順平均。ワイド等の既存処理用。"""
        _car = int(_car)
        _num = 0.0
        _den = 0.0
        for _sr in (_rows or []):
            try:
                _ratio = float(_sr.get("ratio", 0.0) or 0.0)
                _order = tuple(int(x) for x in (_sr.get("order") or tuple()))
            except Exception:
                continue
            if _ratio <= 0.0 or _car not in _order:
                continue
            _rank = int(_order.index(_car)) + 1
            _num += float(_rank) * _ratio
            _den += _ratio
        if _den <= 0.0:
            return 999.0
        return _num / _den

    # v335in：公開最終着順を、通常競輪の評価確率にも接続する。
    # 個人KO・車番別着率・脚質適合の基礎確率は維持し、
    # 各展開の最終順位から作る順位尤度を展開比率で混合して穏やかに補正。
    # ガールズ／アドバンスの単騎モデルは従来どおり。
    def _flow_reflected_prob_maps_v335in(_base_order, _scenario_rows):
        _base_maps = _prob_maps_for_order(_base_order)
        if _single_flow_class_v335hl:
            return _base_maps
        _valid = []
        _universe = set(int(c) for c in _base_order)
        for _row in (_scenario_rows or []):
            try:
                _order = tuple(int(c) for c in (_row.get("order") or ()))
                _ratio = max(0.0, float(_row.get("ratio", 0.0) or 0.0))
                if _ratio > 0 and len(_order) == len(_universe) and set(_order) == _universe:
                    _valid.append((_ratio, _order))
            except (TypeError, ValueError, AttributeError):
                continue
        _weight_sum = sum(w for w, _ in _valid)
        if _weight_sum <= 0:
            return _base_maps
        _n = len(_universe)
        # 小さな順位補正で個人能力の確率を上書きしない。
        _strength = 0.30
        _results = []
        for _finish, _base in enumerate(_base_maps, start=1):
            _likelihood = {c: 0.0 for c in _universe}
            for _weight, _order in _valid:
                for _idx, _car in enumerate(_order, start=1):
                    _distance = abs(_idx - _finish)
                    _likelihood[_car] += (_weight / _weight_sum) * math.exp(-0.45 * _distance)
            _mean = sum(_likelihood.values()) / _n
            _raw = {
                c: max(1e-12, float(_base.get(c, 0.0)))
                * (max(1e-12, _likelihood[c] / max(_mean, 1e-12)) ** _strength)
                for c in _universe
            }
            _total = sum(_raw.values())
            _results.append({c: _raw[c] / _total for c in _universe})
        return tuple(_results)

    # 基本世界の想定確率。印・券種ともこの共通マップを使用する。
    _p1_map, _p2_map, _p3_map = _flow_reflected_prob_maps_v335in(_order1, _rows)

    # 基本世界の候補行。
    _scenario_rows_v335hi = (
        [_rows[0], _rows[0], _rows[0]]
        if _single_flow_v335hi and _rows
        else _rows
    )
    _candidate_rows = _scenario_candidate_rows(
        _axis,
        _scenario_rows_v335hi,
        _p1_map,
        _p2_map,
        _p3_map,
    )
    if len(_candidate_rows) < 1:
        return [
            "【想定着順予想】",
            *[
                f"{_r['style']}{float(_r['ratio']) * 100.0:.0f}%　"
                + "→".join(str(c) for c in tuple(_r.get("order") or tuple()))
                for _r in _rows
            ],
            "",
            "【ヴェロビ分析による基本買目】",
            "ヒモ候補不足のため算出不可",
        ]

    # B：○。
    # v335hp：ガールズ／アドバンスは単騎順位2位をそのまま○に固定する。
    # 連対指数(qprob)は○の再選抜には使わず、表示用の参考値としてのみ保持する。
    if _single_flow_class_v335hl and len(_order1) >= 2:
        _hit_himo = int(_order1[1])
        _hit_row = next(
            (r for r in _candidate_rows if int(r.get("car")) == int(_hit_himo)),
            None,
        )
    else:
        _hit_himo, _hit_row = _select_hit_himo(_candidate_rows)
    if _hit_himo is None or _hit_row is None:
        return [
            "【想定着順予想】",
            "的中ヒモ算出不可",
            "",
            "【ヴェロビ分析による基本買目】",
            "算出不可",
        ]

    # C/D：期待値指数100%以上だけ。
    _myoumi_himos, _myoumi_rows, _MYOUMI_TARGET_EXACTA_V335FP = _select_value_himos(
        _candidate_rows,
        _hit_himo,
        len(_cars),
    )

    # ---------------------------------------------------------
    # 公開表示：想定着順予想 → 印 → 基本買目
    # ---------------------------------------------------------
    _lines = ["【想定着順予想】"]
    for _r in _rows:
        _order = tuple(int(c) for c in (_r.get("order") or tuple()))
        if not _order:
            continue
        _lines.append(
            f"{_r['style']}{float(_r['ratio']) * 100.0:.0f}%　"
            + "→".join(str(c) for c in _order)
        )

    _lines.append("")
    _lines.append("【ヴェロビ評価】")

    # v335fs：表示用指数。選定ロジック自体は変更しない。
    try:
        _axis_sorted_v335fs = sorted(_axis_candidates, key=_axis_key)
        _axis_rank_v335fs = int(_axis_sorted_v335fs.index(int(_axis)) + 1)
    except Exception:
        _axis_rank_v335fs = 1

    try:
        _n_rank_v335fs = max(2, len(_axis_candidates))
        _den_v335fs = float(_n_rank_v335fs - 1)
        _ar1_v335fs = int(_rank1.get(int(_axis), _n_rank_v335fs))
        _ar2_v335fs = int(_rank2.get(int(_axis), _n_rank_v335fs))

        def _rank_score_v335fs(_rank):
            _rank = max(1, min(_n_rank_v335fs, int(_rank)))
            return max(0.0, min(100.0,
                (float(_n_rank_v335fs - _rank) / _den_v335fs) * 100.0
            ))

        _axis_worst_score_v335fs = _rank_score_v335fs(max(_ar1_v335fs, _ar2_v335fs))
        _axis_avg_rank_v335fs = (float(_ar1_v335fs) + float(_ar2_v335fs)) / 2.0
        _axis_avg_score_v335fs = max(0.0, min(100.0,
            (float(_n_rank_v335fs) - _axis_avg_rank_v335fs) / _den_v335fs * 100.0
        ))
        _axis_flow1_score_v335fs = _rank_score_v335fs(_ar1_v335fs)
        _axis_index_v335fs = (
            0.70 * _axis_worst_score_v335fs
            + 0.20 * _axis_avg_score_v335fs
            + 0.10 * _axis_flow1_score_v335fs
        )
    except Exception:
        _axis_index_v335fs = 0.0

    try:
        _hit_sorted_v335fs = sorted(
            _candidate_rows,
            key=lambda r: (
                -float(r.get("qprob", -1.0)),
                -int(bool(r.get("adjacent_behind", False))),
                -int(bool(r.get("behind", False))),
                -int(bool(r.get("same_line", False))),
                # v335hs：○順位表示も外部AI印由来hit_valueを使わない。
                int(r.get("max12", 999)),
                int(r.get("sum12", 999)),
                int(r.get("car", 99)),
            ),
        )
        _hit_rank_v335fs = next(
            (i for i, r in enumerate(_hit_sorted_v335fs, start=1)
             if int(r.get("car")) == int(_hit_himo)),
            1,
        )
    except Exception:
        _hit_rank_v335fs = 1

    try:
        _hit_pair_prob_v335fs = float(_hit_row.get("qprob", -1.0))
    except Exception:
        _hit_pair_prob_v335fs = -1.0

    def _ev_index_v335fs(_row, _target):
        try:
            _p = float(_row.get("eprob", -1.0))
            if _p < 0.0:
                return None
            return (_p / float(_target)) * 100.0
        except Exception:
            return None

    _ev_values_v335ft = [
        _ev_index_v335fs(_r, _MYOUMI_TARGET_EXACTA_V335FP)
        for _r in _myoumi_rows
    ]


    # ---------------------------------------------------------
    # v335gd：印の役割を先に確定する
    # ---------------------------------------------------------
    _axis_gc = int(_axis)
    _b_gc = int(_hit_himo)

    # 全候補の「配当適合」評価。
    # ○は役割が確定しているため、▲選定から除外する。
    _table_rows_gc = []
    for _c in _cars:
        _c = int(_c)
        if _c in (_axis_gc, _b_gc):
            continue
        _ep = _exacta_prob_with(
            _axis_gc, _c, _p1_map, _p2_map, _p3_map
        )
        _dd = _distribution_band_v335fz("2車単", _ep)
        _table_rows_gc.append({
            "car": int(_c),
            "prob": None if _ep is None else float(_ep),
            "score": float(_dd.get("selection_score", -1.0) or -1.0),
        })

    _table_rows_gc.sort(
        key=lambda r: (
            -float(r.get("score", -1.0)),
            -float(r.get("prob", -1.0) if r.get("prob") is not None else -1.0),
            int(r.get("car", 99)),
        )
    )

    # v335gx：▲は通常競輪では◎ライン未選出車を優先。
    # 4車以上ラインは前から3車以内のみ候補。該当なし／ガールズ系は既存▲へ戻す。
    _triangle_gc = None
    _triangle_score_gc = None
    _triangle_from_axis_line_v335gx = False

    _is_girls_like_v335gx = bool(_single_flow_class_v335hl)
    if not _is_girls_like_v335gx:
        _axis_line_v335gx = next(
            (list(map(int, _ln)) for _ln in _line_groups if int(_axis_gc) in list(map(int, _ln))),
            [],
        )
        if _axis_line_v335gx:
            _front_scope_v335gx = (
                _axis_line_v335gx[:3]
                if len(_axis_line_v335gx) >= 4
                else list(_axis_line_v335gx)
            )
            _tri_allowed_v335gx = {
                int(c) for c in _front_scope_v335gx
                if int(c) not in {int(_axis_gc), int(_b_gc)}
            }
            _tri_rows_v335gx = [
                r for r in _table_rows_gc
                if int(r.get("car")) in _tri_allowed_v335gx
            ]
            if _tri_rows_v335gx:
                _triangle_gc = int(_tri_rows_v335gx[0]["car"])
                _triangle_score_gc = float(_tri_rows_v335gx[0].get("score", 0.0) or 0.0)
                _triangle_from_axis_line_v335gx = True

    # ◎ラインから選べない場合は従来の▲（配当適合1位）へフォールバック。
    if _triangle_gc is None and _table_rows_gc:
        _triangle_gc = int(_table_rows_gc[0]["car"])
        _triangle_score_gc = float(_table_rows_gc[0].get("score", 0.0) or 0.0)

    # 配当適合偏差値：
    # 同一レースの配当適合候補スコアを母集団として偏差値化。
    # 1位が常に100になる旧表示は使わない。
    _triangle_fit_deviation_gc = None
    if _triangle_gc is not None and _triangle_score_gc is not None:
        _fit_scores_gc = [
            float(r.get("score", 0.0) or 0.0)
            for r in _table_rows_gc
        ]
        if len(_fit_scores_gc) <= 1:
            _triangle_fit_deviation_gc = 50.0
        else:
            _mean_fit_gc = sum(_fit_scores_gc) / float(len(_fit_scores_gc))
            _var_fit_gc = sum(
                (float(x) - float(_mean_fit_gc)) ** 2
                for x in _fit_scores_gc
            ) / float(len(_fit_scores_gc))
            _sd_fit_gc = float(_var_fit_gc) ** 0.5
            if _sd_fit_gc <= 1e-12:
                _triangle_fit_deviation_gc = 50.0
            else:
                _triangle_fit_deviation_gc = (
                    50.0
                    + 10.0
                    * (
                        float(_triangle_score_gc) - float(_mean_fit_gc)
                    )
                    / float(_sd_fit_gc)
                )

    # 期待値指数を全候補について作る。v335gxでは△の4車化のため
    # 100%未満も候補値として保持する。
    _ev_all_rows_v335gx = []
    for _r in _candidate_rows:
        try:
            _car_gd = int(_r.get("car"))
            _ev_gd = _ev_index_v335fs(
                _r, _MYOUMI_TARGET_EXACTA_V335FP
            )
        except Exception:
            continue
        if _ev_gd is None:
            continue
        _ev_all_rows_v335gx.append({
            "car": _car_gd,
            "ev": float(_ev_gd),
            "row": _r,
        })

    # ---------------------------------------------------------
    # v335ho △：実際に△を使う買目と「的中」評価を一致させる。
    #   1) ◎○▲を除く全車を候補にする。ライン所属による優先・除外はしない。
    #   2) 候補ごとに、実際に購入する次の3買目の内部想定的中率を合算する。
    #        ① 候補→◎       （2車単）
    #        ② ◎→候補→○   （3連単）
    #        ③ ◎→候補→▲   （3連単）
    #      3買目は互いに同時的中しないため、合計確率を「△としての的中力」とする。
    #   3) その合計確率を△候補間で偏差値化し「的中偏差値」とする。
    #   4) 妙味偏差値はv335hnまでの既存値（◎→候補2車単の妙味評価）を維持する。
    #   5) バランス点 = (実買目的中偏差値 + 妙味偏差値) / 2。
    #      同点時は弱い側(min値)→的中→妙味→車番小の順で決定する。
    # ---------------------------------------------------------
    _delta_gc = None
    _delta_balance_v335hf = None
    _delta_hit_dev_v335hf = None
    _delta_value_dev_v335hf = None

    _delta_devs_v335hf = _ticket_deviation_maps_v335ha()
    _delta_value_map_v335hf = _delta_devs_v335hf.get("2車単_value", {}) or {}

    _used_marks_v335hf = {int(_axis_gc), int(_b_gc)}
    if _triangle_gc is not None:
        _used_marks_v335hf.add(int(_triangle_gc))

    # まず候補ごとの「実買目3本の合計的中率」をrawで作り、
    # 候補間だけを母集団として偏差値化する。
    _delta_hit_raw_v335ho = {}
    _delta_candidate_cars_v335ho = []
    for _cand in (int(c) for c in (_cars or [])):
        if int(_cand) in _used_marks_v335hf:
            continue

        _parts_v335ho = []

        # v335hx：△の「的中」は新しい公開実買目で△を使う
        # 3連単2本（◎→○→△／◎→▲→△）だけで評価する。
        # ① ◎→○→△（3連単）
        if int(_b_gc) not in {int(_axis_gc), int(_cand)}:
            _p_axis_b_delta_v335hx = _trifecta_prob_with(
                int(_axis_gc), int(_b_gc), int(_cand),
                _p1_map, _p2_map, _p3_map
            )
            if _p_axis_b_delta_v335hx is not None:
                try:
                    _pv = float(_p_axis_b_delta_v335hx)
                    if math.isfinite(_pv) and _pv >= 0.0:
                        _parts_v335ho.append(_pv)
                except Exception:
                    pass

        # ② ◎→▲→△（3連単）
        if (
            _triangle_gc is not None
            and int(_triangle_gc) not in {int(_axis_gc), int(_cand), int(_b_gc)}
        ):
            _p_axis_triangle_delta_v335hx = _trifecta_prob_with(
                int(_axis_gc), int(_triangle_gc), int(_cand),
                _p1_map, _p2_map, _p3_map
            )
            if _p_axis_triangle_delta_v335hx is not None:
                try:
                    _pv = float(_p_axis_triangle_delta_v335hx)
                    if math.isfinite(_pv) and _pv >= 0.0:
                        _parts_v335ho.append(_pv)
                except Exception:
                    pass

        if not _parts_v335ho:
            continue
        _delta_candidate_cars_v335ho.append(int(_cand))
        _delta_hit_raw_v335ho[int(_cand)] = float(sum(_parts_v335ho))

    _delta_hit_dev_map_v335ho = _deviation_map_v335ha(_delta_hit_raw_v335ho)

    _delta_rows_v335hf = []
    for _cand in _delta_candidate_cars_v335ho:
        _ticket_v335hf = (int(_axis_gc), int(_cand))
        _hit_v335hf = _delta_hit_dev_map_v335ho.get(int(_cand))
        _value_v335hf = _delta_value_map_v335hf.get(_ticket_v335hf)
        if _hit_v335hf is None or _value_v335hf is None:
            continue
        try:
            _hit_v335hf = float(_hit_v335hf)
            _value_v335hf = float(_value_v335hf)
        except Exception:
            continue
        if not (math.isfinite(_hit_v335hf) and math.isfinite(_value_v335hf)):
            continue
        _balance_v335hf = (_hit_v335hf + _value_v335hf) / 2.0
        _delta_rows_v335hf.append({
            "car": int(_cand),
            "hit": _hit_v335hf,
            "value": _value_v335hf,
            "balance": float(_balance_v335hf),
            "hit_raw": float(_delta_hit_raw_v335ho.get(int(_cand), 0.0)),
        })

    # v335ie：△と×は同じ「的中妙味バランス」を素直に順位付けする。
    # 1位＝△、2位＝×。ライン優先・補完は行わない。
    _x_gc = None
    _x_hit_dev_v335ie = None
    _x_value_dev_v335ie = None
    _x_balance_v335ie = None
    _x_ev_gc = None

    if _delta_rows_v335hf:
        _delta_ranked_v335ie = sorted(
            _delta_rows_v335hf,
            key=lambda r: (
                -float(r["balance"]),
                -min(float(r["hit"]), float(r["value"])),
                -float(r["hit"]),
                -float(r["value"]),
                int(r["car"]),
            ),
        )
        _best_delta_v335hf = _delta_ranked_v335ie[0]
        _delta_gc = int(_best_delta_v335hf["car"])
        _delta_hit_dev_v335hf = float(_best_delta_v335hf["hit"])
        _delta_value_dev_v335hf = float(_best_delta_v335hf["value"])
        _delta_balance_v335hf = float(_best_delta_v335hf["balance"])

        if len(_delta_ranked_v335ie) >= 2:
            _best_x_v335ie = _delta_ranked_v335ie[1]
            _x_gc = int(_best_x_v335ie["car"])
            _x_hit_dev_v335ie = float(_best_x_v335ie["hit"])
            _x_value_dev_v335ie = float(_best_x_v335ie["value"])
            _x_balance_v335ie = float(_best_x_v335ie["balance"])

    # ---------------------------------------------------------
    # v335hw：5車目「補完枠」。
    # ◎○▲△の選定は一切変更せず、その4車の外からライン構造だけを補完する。
    # 優先順位：
    #   1) ◎ラインの未選出車
    #   2) ▲ラインの未選出車
    #   3) ◎○▲△が誰も選ばれていないラインの未選出車
    # 同一優先段階に複数候補がいる場合は、現行3流れの比率加重平均順位が
    # 最も良い車（平均順位が小さい車）を採用する。
    # ガールズ／アドバンスはライン戦ではないため補完枠なし。
    # ---------------------------------------------------------
    _complement_gc = None
    _complement_reason_v335hw = ""
    _complement_avg_rank_v335hw = None

    _selected4_v335hw = {int(_axis_gc), int(_b_gc)}
    if _triangle_gc is not None:
        _selected4_v335hw.add(int(_triangle_gc))
    if _delta_gc is not None:
        _selected4_v335hw.add(int(_delta_gc))

    def _complement_pick_v335hw(_pool):
        _pool = [int(c) for c in (_pool or []) if int(c) not in _selected4_v335hw]
        if not _pool:
            return None
        return int(min(
            _pool,
            key=lambda c: (
                float(_weighted_avg_rank_v335gl(int(c))),
                -float((_p1_map or {}).get(int(c), 0.0) or 0.0),
                int(c),
            ),
        ))

    if not _single_flow_class_v335hl:
        _line_groups_v335hw = [list(map(int, ln)) for ln in (_line_groups or []) if ln]

        # ① ◎ラインの未選出車
        _axis_line_v335hw = next(
            (ln for ln in _line_groups_v335hw if int(_axis_gc) in ln),
            [],
        )
        _pick_v335hw = _complement_pick_v335hw(_axis_line_v335hw)
        if _pick_v335hw is not None:
            _complement_gc = int(_pick_v335hw)
            _complement_reason_v335hw = "◎ライン補完"

        # ② ▲ラインの未選出車
        if _complement_gc is None and _triangle_gc is not None:
            _triangle_line_v335hw = next(
                (ln for ln in _line_groups_v335hw if int(_triangle_gc) in ln),
                [],
            )
            _pick_v335hw = _complement_pick_v335hw(_triangle_line_v335hw)
            if _pick_v335hw is not None:
                _complement_gc = int(_pick_v335hw)
                _complement_reason_v335hw = "▲ライン補完"

        # ③ ◎○▲△が誰も選ばれていないラインから評価上位1車
        if _complement_gc is None:
            _unselected_line_pool_v335hw = []
            for _ln_v335hw in _line_groups_v335hw:
                if any(int(c) in _selected4_v335hw for c in _ln_v335hw):
                    continue
                _unselected_line_pool_v335hw.extend(
                    int(c) for c in _ln_v335hw if int(c) not in _selected4_v335hw
                )
            _pick_v335hw = _complement_pick_v335hw(_unselected_line_pool_v335hw)
            if _pick_v335hw is not None:
                _complement_gc = int(_pick_v335hw)
                _complement_reason_v335hw = "未選出ライン補完"

    if _complement_gc is not None:
        _complement_avg_rank_v335hw = float(_weighted_avg_rank_v335gl(int(_complement_gc)))

    # ---------------------------------------------------------
    # v335ha：4車印から3券種の候補を素直に生成する。
    # ---------------------------------------------------------
    _ticket_devs_v335ha = _ticket_deviation_maps_v335ha()

    # v335ik: 妙味軸αで通常印の選抜順序・ライン制限・偏差値母集団を再現。
    # 注意: 元の全展開確率マップを利用する暫定実装。
    # α勝利を条件にした展開比率の再推定は行っていない。
    _exacta_candidates_v335ha = []
    _trifecta_candidates_v335ha = []
    _trio_candidates_v335ha = []
    _myoumi_axis_v335ii = int(_delta_gc) if _delta_gc is not None else None
    _myoumi_marks_v335ii = {}
    _myoumi_details_v335ij = {}
    if _myoumi_axis_v335ii is not None:
        _alpha = _myoumi_axis_v335ii
        _myoumi_marks_v335ii["α"] = _alpha
        _alpha_rows = _scenario_candidate_rows(
            _alpha, _scenario_rows_v335hi, _p1_map, _p2_map, _p3_map
        )
        # β = 通常○と同じ連対指数最大（ライン条件は同点時のみ）。
        if _single_flow_class_v335hl and len(_order1) >= 2:
            _beta = next((int(c) for c in _order1 if int(c) != _alpha), None)
            _beta_row = next((r for r in _alpha_rows if int(r["car"]) == _beta), None)
        else:
            _beta, _beta_row = _select_hit_himo(_alpha_rows)
        if _beta is not None:
            _myoumi_marks_v335ii["β"] = int(_beta)
            _myoumi_details_v335ij["β"] = "連対指数" + (
                f" {float(_beta_row['qprob'])*100:.1f}%" if _beta_row else " 算出不可"
            )

            # γ = 通常▲と同じ配当適合選抜。αライン優先・前3車制限。
            _gamma_table = []
            for _c in _cars:
                _c = int(_c)
                if _c in {_alpha, int(_beta)}:
                    continue
                _p = _exacta_prob_with(_alpha, _c, _p1_map, _p2_map, _p3_map)
                _score = float(_distribution_band_v335fz("2車単", _p).get("selection_score", -1.0) or -1.0)
                _gamma_table.append({"car": _c, "score": _score, "prob": -1.0 if _p is None else float(_p)})
            _gamma_table.sort(key=lambda r: (-r["score"], -r["prob"], r["car"]))
            _gamma_pool = _gamma_table
            if not _single_flow_class_v335hl:
                _alpha_line = next((list(map(int, ln)) for ln in _line_groups if _alpha in list(map(int, ln))), [])
                _front = _alpha_line[:3] if len(_alpha_line) >= 4 else _alpha_line
                _line_candidates = [r for r in _gamma_table if r["car"] in _front]
                if _line_candidates:
                    _gamma_pool = _line_candidates
            _gamma = int(_gamma_pool[0]["car"]) if _gamma_pool else None
            if _gamma is not None:
                _myoumi_marks_v335ii["γ"] = _gamma
                _scores = [r["score"] for r in _gamma_table]
                _mean = sum(_scores)/len(_scores)
                _sd = (sum((x-_mean)**2 for x in _scores)/len(_scores))**0.5
                _chosen_score = next(r["score"] for r in _gamma_table if r["car"] == _gamma)
                _dev = 50.0 if _sd <= 1e-12 else 50.0+10.0*(_chosen_score-_mean)/_sd
                _myoumi_details_v335ij["γ"] = f"配当適合偏差値 {_dev:.1f}"

                # ε/Ω = 通常△/×と同じ3連単2本の的中偏差値 + 2車単妙味偏差値。
                # 通常側の3連単2本 (◎→○→候補, ◎→▲→候補) をα/β/γに置換。
                _remaining = [int(c) for c in _cars if int(c) not in {_alpha, int(_beta), _gamma}]
                _raw_hit, _raw_value = {}, {}
                # 通常△×と同じ「全2車単の妙味偏差値」を使用。
                # α→候補の生妙味だけを候補内偏差値化すると、通常側と母集団がずれる。
                _alpha_value_map = (_ticket_deviation_maps_v335ha(_alpha).get("2車単_value", {}) or {})
                for _c in _remaining:
                    _ps = []
                    for _second in (int(_beta), _gamma):
                        _p = _trifecta_prob_with(_alpha, _second, _c, _p1_map, _p2_map, _p3_map)
                        if _p is not None and math.isfinite(float(_p)) and float(_p) >= 0:
                            _ps.append(float(_p))
                    if _ps:
                        _raw_hit[_c] = sum(_ps)
                    _vp = _alpha_value_map.get((_alpha, _c))
                    if _vp is not None and math.isfinite(float(_vp)):
                        _raw_value[_c] = float(_vp)
                _hit_dev = _deviation_map_v335ha(_raw_hit)
                # 妙味側は通常△と同様に券種全買目の偏差値をそのまま使う。
                _value_dev = _raw_value
                _ranked = []
                for _c in _remaining:
                    if _c not in _hit_dev or _c not in _value_dev:
                        continue
                    _h, _v = float(_hit_dev[_c]), float(_value_dev[_c])
                    _ranked.append({"car": _c, "hit": _h, "value": _v, "balance": (_h+_v)/2})
                _ranked.sort(key=lambda r: (-r["balance"], -min(r["hit"], r["value"]), -r["hit"], -r["value"], r["car"]))
                for _mark, _r in zip(("ε", "Ω"), _ranked):
                    _myoumi_marks_v335ii[_mark] = int(_r["car"])
                    _myoumi_details_v335ij[_mark] = (
                        f"的中妙味バランス {_r['balance']:.1f}"
                        f"（的中{_r['hit']:.1f}／妙味{_r['value']:.1f}）"
                    )
            _exacta_candidates_v335ha.append({
                "ticket": (_alpha, int(_beta)), "marks": ("α", "β")
            })

    # v335ip：3連複は「最多展開の上位3車」と「通常評価◎○▲」の2点。
    # 2点が同じ組合せのときだけ通常評価◎▲△へ差し替える。
    # 妙味軸α→β、通常印の選抜ロジックは変更しない。
    _primary_trio_v335ip = tuple(sorted(int(c) for c in _order1[:3]))
    if len(_primary_trio_v335ip) == 3 and len(set(_primary_trio_v335ip)) == 3:
        _trio_candidates_v335ha.append({
            "ticket": _primary_trio_v335ip,
            "marks": ("最多展開", "1-2-3位"),
        })

    _normal_trio_v335ip = None
    if _triangle_gc is not None and _b_gc is not None:
        _normal_trio_v335ip = tuple(sorted((
            int(_axis_gc), int(_b_gc), int(_triangle_gc)
        )))
        if len(set(_normal_trio_v335ip)) != 3:
            _normal_trio_v335ip = None

    _backup_trio_v335ip = None
    if _triangle_gc is not None and _delta_gc is not None:
        _backup_trio_v335ip = tuple(sorted((
            int(_axis_gc), int(_triangle_gc), int(_delta_gc)
        )))
        if len(set(_backup_trio_v335ip)) != 3:
            _backup_trio_v335ip = None

    _second_trio_v335ip = _normal_trio_v335ip
    _second_marks_v335ip = ("◎", "○", "▲")
    if _second_trio_v335ip == _primary_trio_v335ip:
        _second_trio_v335ip = _backup_trio_v335ip
        _second_marks_v335ip = ("◎", "▲", "△")
    if (_second_trio_v335ip is not None
            and all(r["ticket"] != _second_trio_v335ip for r in _trio_candidates_v335ha)):
        _trio_candidates_v335ha.append({
            "ticket": _second_trio_v335ip,
            "marks": _second_marks_v335ip,
        })
    # ◎▲△も重複／不成立の場合は、勝手に第3候補を追加しない。

    # ---------------------------------------------------------
    # 公開評価表示
    # ---------------------------------------------------------
    # v335hd：◎は相対的な軸指数ではなく、既存内部p1の想定1着率を公開表示する。
    try:
        _axis_p1_v335hd = float((_p1_map or {}).get(int(_axis_gc), 0.0))
    except Exception:
        _axis_p1_v335hd = 0.0
    _lines.append(
        f"◎　{int(_axis_gc)}　想定1着率　　　{_axis_p1_v335hd * 100.0:.1f}%"
    )
    if _single_flow_class_v335hl:
        # v335hp：ガールズ／アドバンスの○は単騎想定2着で選ぶ。
        # 連対指数は選抜順位ではなく参考値として表示する。
        _lines.append(
            f"○　{int(_hit_himo)}　想定2着　　　　連対指数 "
            + ("算出不可" if _hit_pair_prob_v335fs < 0.0 else f"{_hit_pair_prob_v335fs * 100.0:.1f}%")
        )
    else:
        _lines.append(
            f"○　{int(_hit_himo)}　連対指数　　　{int(_hit_rank_v335fs)}位・"
            + ("算出不可" if _hit_pair_prob_v335fs < 0.0 else f"{_hit_pair_prob_v335fs * 100.0:.1f}%")
        )

    if _triangle_gc is not None:
        _lines.append(
            f"▲　{int(_triangle_gc)}　配当適合偏差値　"
            + (
                "算出不可"
                if _triangle_fit_deviation_gc is None
                else f"1位・{float(_triangle_fit_deviation_gc):.1f}"
            )
        )
    else:
        _lines.append("▲　該当なし　配当適合偏差値　算出不可")

    if _delta_gc is not None:
        _lines.append(
            f"△　{int(_delta_gc)}　的中妙味バランス　"
            f"1位・{float(_delta_balance_v335hf):.1f}"
            f"（的中{float(_delta_hit_dev_v335hf):.1f}／妙味{float(_delta_value_dev_v335hf):.1f}）"
        )
    else:
        _lines.append("△　該当なし　的中妙味バランス　算出不可")

    if _x_gc is not None:
        _lines.append(
            f"×　{int(_x_gc)}　的中妙味バランス　"
            f"2位・{float(_x_balance_v335ie):.1f}"
            f"（的中{float(_x_hit_dev_v335ie):.1f}／妙味{float(_x_value_dev_v335ie):.1f}）"
        )
    else:
        _lines.append("×　該当なし　的中妙味バランス　算出不可")

    if _single_flow_class_v335hl:
        # 単騎100%の既存予想は維持し、公開買目だけ木星系に統一する。
        _single_seq_v335lg = tuple(int(c) for c in _order1)
        _single_sun_v335lg = _single_seq_v335lg[0] if len(_single_seq_v335lg) >= 1 else None
        _single_jup_v335lg = _single_seq_v335lg[1] if len(_single_seq_v335lg) >= 2 else None
        _lines.append("")
        _lines.append("【宇宙論・天体配置】")
        if _single_sun_v335lg is None or _single_jup_v335lg is None:
            _lines.append("該当なし（単騎の想定順位不足）")
            _lines.append("【最終検証買目】")
            _lines.append("3連複　該当なし")
            _lines.append("計0点（3連複0点）")
        else:
            _single_model_v335lg = _v335lg_build_jupiter_model(
                _single_seq_v335lg, [], _single_sun_v335lg,
                _single_jup_v335lg, single=True, legacy_tickets=False
            )
            _v335lk_append_single_model_lines(_lines, _single_model_v335lg, "単騎100%", _single_seq_v335lg)
        if race_class == "ガールズ":
            _lines.append("※ガールズは傾向分析から除外しています")
    else:
        _lines.append("")
        _lines.append("【ヴェロビ妙味軸評価】")
        for _mark_v335ii in ("α", "β", "γ", "ε", "Ω"):
            if _mark_v335ii in _myoumi_marks_v335ii:
                _car_v335ii = int(_myoumi_marks_v335ii[_mark_v335ii])
                if _mark_v335ii == "α":
                    _lines.append(f"α　{_car_v335ii}　通常評価△を妙味軸に固定")
                else:
                    _lines.append(f"{_mark_v335ii}　{_car_v335ii}　{_myoumi_details_v335ij.get(_mark_v335ii, '算出不可')}")
            else:
                _lines.append(f"{_mark_v335ii}　算出不可")
        _lines.append("")
        # v335jb: 最終総合評価のみε軸2車複専用にする。
        # 通常・妙味評価、共通確率、展開、公開買目は変更しない。
        # 配当適合には2車複の実配当分布がないため、既存の2車単の
        # 表裏それぞれの配当帯適合スコアを確率加重した代理値を使用する。
        _final_epsilon_marks_v335ja = {}
        _final_epsilon_details_v335ja = {}
        _epsilon_anchor_v335ja = _myoumi_marks_v335ii.get("ε")
        if _epsilon_anchor_v335ja is not None:
            _eps_v335ja = int(_epsilon_anchor_v335ja)
            _final_epsilon_marks_v335ja["ε"] = _eps_v335ja
            _used_v335ja = {_eps_v335ja}
            _eps_rows_v335jb = _scenario_candidate_rows(
                _eps_v335ja, _scenario_rows_v335hi, _p1_map, _p2_map, _p3_map
            )
            _all_v335jb = []
            for _r_v335jb in _eps_rows_v335jb:
                _c_v335jb = int(_r_v335jb["car"])
                _q_v335jb = float(_r_v335jb.get("qprob", -1.0))
                if not math.isfinite(_q_v335jb) or _q_v335jb < 0.0:
                    continue
                _ab_v335jb = _exacta_prob_with(
                    _eps_v335ja, _c_v335jb, _p1_map, _p2_map, _p3_map
                )
                _ba_v335jb = _exacta_prob_with(
                    _c_v335jb, _eps_v335ja, _p1_map, _p2_map, _p3_map
                )
                # 2車複専用の配当分布が未実装なので、表裏を合算する代理指標。
                _vsum_v335jb = 0.0
                _wsum_v335jb = 0.0
                for _p_v335jb in (_ab_v335jb, _ba_v335jb):
                    if _p_v335jb is None:
                        continue
                    _p_v335jb = float(_p_v335jb)
                    if not math.isfinite(_p_v335jb) or _p_v335jb <= 0.0:
                        continue
                    _score_v335jb = _distribution_band_v335fz(
                        "2車単", _p_v335jb
                    ).get("selection_score", -1.0)
                    if _score_v335jb is None:
                        continue
                    _score_v335jb = float(_score_v335jb)
                    if math.isfinite(_score_v335jb) and _score_v335jb >= 0.0:
                        _vsum_v335jb += _p_v335jb * _score_v335jb
                        _wsum_v335jb += _p_v335jb
                _value_v335jb = (
                    _vsum_v335jb / _wsum_v335jb if _wsum_v335jb > 0.0 else None
                )
                _all_v335jb.append({
                    "car": _c_v335jb, "qprob": _q_v335jb,
                    "value": _value_v335jb, "row": _r_v335jb,
                })
            # 全候補を同じ母集団で偏差値化し、A/B選出後に基準を変えない。
            _hit_dev_v335jb = _deviation_map_v335ha({
                r["car"]: r["qprob"] for r in _all_v335jb
            })
            _value_dev_v335jb = _deviation_map_v335ha({
                r["car"]: r["value"] for r in _all_v335jb
                if r["value"] is not None
            })
            # A: εとの2車複連対確率最大。ラインは既存同点処理のみ。
            _a_v335jb, _a_row_v335jb = _select_hit_himo(
                [r["row"] for r in _all_v335jb]
            )
            if _a_v335jb is not None:
                _a_v335jb = int(_a_v335jb)
                _used_v335ja.add(_a_v335jb)
                _final_epsilon_marks_v335ja["A"] = _a_v335jb
                _final_epsilon_details_v335ja["A"] = (
                    f"2車複連対指数 {float(_a_row_v335jb['qprob'])*100.0:.1f}%"
                )
            # B: εとの2車複の表裏配当適合代理値最大。
            _b_rows_v335jb = [
                r for r in _all_v335jb
                if r["car"] not in _used_v335ja and r["value"] is not None
            ]
            _b_rows_v335jb.sort(key=lambda r: (
                -r["value"], -r["qprob"], r["car"]
            ))
            if _b_rows_v335jb:
                _b_v335jb = _b_rows_v335jb[0]
                _used_v335ja.add(_b_v335jb["car"])
                _final_epsilon_marks_v335ja["B"] = _b_v335jb["car"]
                _final_epsilon_details_v335ja["B"] = (
                    f"2車複配当適合代理偏差値 "
                    f"{_value_dev_v335jb[_b_v335jb['car']]:.1f}"
                )
            # C/D: εとの2車複連対確率偏差値と表裏妙味代理偏差値の平均。
            _balance_rows_v335jb = []
            for _r_v335jb in _all_v335jb:
                _c_v335jb = _r_v335jb["car"]
                if _c_v335jb in _used_v335ja:
                    continue
                if (_c_v335jb not in _hit_dev_v335jb
                        or _c_v335jb not in _value_dev_v335jb):
                    continue
                _h_v335jb = _hit_dev_v335jb[_c_v335jb]
                _v_v335jb = _value_dev_v335jb[_c_v335jb]
                _balance_rows_v335jb.append({
                    "car": _c_v335jb, "hit": _h_v335jb,
                    "value": _v_v335jb,
                    "balance": (_h_v335jb + _v_v335jb) / 2.0,
                })
            _balance_rows_v335jb.sort(key=lambda r: (
                -r["balance"], -min(r["hit"], r["value"]),
                -r["hit"], -r["value"], r["car"]
            ))
            for _mark_v335jb, _r_v335jb in zip(("C", "D"), _balance_rows_v335jb):
                _final_epsilon_marks_v335ja[_mark_v335jb] = _r_v335jb["car"]
                _final_epsilon_details_v335ja[_mark_v335jb] = (
                    f"2車複的中妙味バランス {_r_v335jb['balance']:.1f}"
                    f"（的中{_r_v335jb['hit']:.1f}／妙味代理{_r_v335jb['value']:.1f}）"
                )
        # v335kw: 【最終総合評価】εABCDは公開出力からのみ削除。
        # 内部選定と関連変数は従来どおり保持する。
        # v335lc: 3流の上位2車を横断評価して太陽を確定。
        # 既存KO・ライン・3流・旧惑星4位保護には介入しない。
        # 太陽候補点：3流それぞれの順位点(n-rank+1)×流れ比率の合計。
        # 候補は各流れ上位2車の重複除外。複数流れの情報を一括利用する。
        # 太陽が最も上位となる流れから相手を選ぶ。同順位は従来の
        # ◎αβε流れ得点→流れ比率→固定流れ順で決定。
        # 太陽が対象流れ1位なら太陽モデル、2位なら木星モデル。
        _v335kv_marks = {
            int(c) for c in (
                _axis_gc,
                _myoumi_marks_v335ii.get("α"),
                _myoumi_marks_v335ii.get("β"),
                _myoumi_marks_v335ii.get("ε"),
            ) if c is not None
        }
        _v335kv_scored = []
        for _v335kv_row in _rows:
            _v335kv_seq = tuple(int(c) for c in (_v335kv_row.get("order") or ()))
            if len(_v335kv_seq) < 3 or len(set(_v335kv_seq)) != len(_v335kv_seq):
                continue
            _v335kv_n = len(_v335kv_seq)
            _v335kv_position_sum = sum(
                (_v335kv_n - _v335kv_seq.index(c))
                for c in _v335kv_marks if c in _v335kv_seq
            )
            _v335kv_ratio = float(_v335kv_row.get("ratio", 0.0) or 0.0)
            _v335kv_scored.append({
                "row": _v335kv_row,
                "seq": _v335kv_seq,
                "sum": _v335kv_position_sum,
                "ratio": _v335kv_ratio,
                "score": float(_v335kv_position_sum) * _v335kv_ratio,
            })
        _v335kv_scored.sort(key=lambda x: (
            -x["score"], -x["ratio"], int(x["row"].get("fixed", 999))
        ))
        _lines.append("【ヴェロビ宇宙論・流れ選抜】")
        _lines.append("※旧方式の◎αβε順位点×流れ予想%は比較用。新方式は3流上位2車から太陽を選抜")
        for _v335kv_item in sorted(
            _v335kv_scored, key=lambda x: int(x["row"].get("fixed", 999))
        ):
            _v335kv_style = str(_v335kv_item["row"].get("style", "不明"))
            _lines.append(
                f"{_v335kv_style}　順位点{_v335kv_item['sum']}"
                f" × {_v335kv_item['ratio'] * 100.0:.2f}%"
                f" ＝ {_v335kv_item['score'] * 100.0:.2f}点（旧比較値）"
            )
        _v335kf_result = None
        _final_pairs_v335kf = []
        _lines.append("【宇宙論・天体配置】")
        if not _v335kv_scored:
            _lines.append("該当なし（有効な流れなし）")
            _lines.append("【最終検証買目】")
            _lines.append("該当なし（有効な流れなし）")
            _lines.append("計0点（2車複0点＋ワイド0点）")
        else:
            _v335lc_candidates = sorted({
                c for item in _v335kv_scored for c in item["seq"][:2]
            })
            _v335lc_sun_scores = {}
            for _v335lc_car in _v335lc_candidates:
                _v335lc_sun_scores[_v335lc_car] = sum(
                    (len(item["seq"]) - item["seq"].index(_v335lc_car)) * item["ratio"]
                    for item in _v335kv_scored if _v335lc_car in item["seq"]
                )
            # 最高点同点時：流れ1位出現確率→最良順位→車番。
            _v335kv_sun = min(_v335lc_candidates, key=lambda c: (
                -_v335lc_sun_scores[c],
                -sum(item["ratio"] for item in _v335kv_scored if item["seq"][0] == c),
                min(item["seq"].index(c) for item in _v335kv_scored if c in item["seq"]),
                c,
            ))
            _v335lc_eligible = [
                item for item in _v335kv_scored if _v335kv_sun in item["seq"][:2]
            ]
            # 木星系：3流評価（既存◎αβεの順位点×流れ比率）の最上位を
            # 採用流れとする。太陽1位の流れへ自動的に乗り換えない。
            # 太陽自体の3流横断評価式はv335lcから一切変更しない。
            _v335kv_selected = _v335kv_scored[0]
            _v335kv_seq = _v335kv_selected["seq"]
            _v335lc_sun_rank = _v335kv_seq.index(_v335kv_sun) + 1
            # 木星選抜は採用流れによって切り替え、天体所属と強弱は
            # 必ず採用流れの順位および入力済みラインだけを参照する。
            _v335lg_style = str(_v335kv_selected["row"].get("style", ""))
            _v335lg_groups = []
            _v335lg_seen = set()
            for _raw in (_line_groups or []):
                _members = tuple(int(c) for c in _raw if int(c) in _v335kv_seq and int(c) not in _v335lg_seen)
                if _members:
                    _v335lg_groups.append(_members)
                    _v335lg_seen.update(_members)
            for _c in _v335kv_seq:
                if _c not in _v335lg_seen:
                    _v335lg_groups.append((_c,))
            _v335lg_group_idx = {c: i for i, g in enumerate(_v335lg_groups) for c in g}
            # v335lp: 通常競輪は太陽・惑星理論で天体を配置する。
            # 採用流れの1位を太陽とし、そのラインの後続を惑星とする。
            # 木星は太陽とは別ラインの最上位車として参考表示するだけで、
            # 太陽の移動や公転/買い目選抜には介入させない。
            # 旧「逆流・渦1位=木星」「木星優先で太陽を移動」は廃止。
            _v335lp_sun = int(_v335kv_seq[0])
            _v335lp_sun_gid = _v335lg_group_idx.get(_v335lp_sun)
            _v335lp_jup = next(
                (int(c) for c in _v335kv_seq
                 if _v335lg_group_idx.get(int(c)) != _v335lp_sun_gid),
                None,
            )
            # 天体のライン帰属・順位、単騎補完は既存関数を再利用。
            # ただし第1引数の太陽と木星は上記の太陽系基準で確定済み。
            _v335lg_model = _v335lg_build_jupiter_model(
                _v335kv_seq, _v335lg_groups, _v335lp_sun, _v335lp_jup,
                legacy_tickets=False
            ) if _v335lp_jup is not None else {
                "reason": "太陽と別ラインの選手なし", "trios": [], "pairs": []
            }
            # v335lq: 太陽が単騎の通常競輪に限り、木星を惑星として扱う。
            # 太陽がラインを持つ場合は、従来の同ライン後続惑星をそのまま使う。
            # ガールズ/アドバンスの単騎100%モデルには適用しない。
            if (_v335lp_sun_gid is not None
                    and len(_v335lg_groups[_v335lp_sun_gid]) == 1
                    and _v335lp_jup is not None
                    and _v335lg_model.get("sun") == _v335lp_sun):
                _v335lg_model["planets"] = [int(_v335lp_jup)]
                _v335lg_model["reason"] = None
                _v335lg_model["jupiter_as_planet"] = True
            _v335lk_append_normal_model_lines(
                _lines, _v335lg_model, _v335lg_style, _v335kv_seq,
                normal_marks=(_axis_gc, _b_gc, _triangle_gc, _delta_gc, _x_gc),
                line_groups=_v335lg_groups,
                flow_rows=_rows,
                score_map=globals().get("score_map", {}) or globals().get("KO_SCORE_MAP_FOR_SANTEN", {}),
            )
        _lines.append("")
        # v335kl: 銀河系・統合3点の計算は保持、表示への書込みのみ停止。
        _v335kl_hidden_galaxy_lines = []
        # v335ki: 銀河系理論（研究・検証表示専用）。
        # 既存の惑星理論、通常／妙味印、総合評価の計算式には一切介入しない。
        # ラインの順位は「各流れにおけるライン最上位車の着順」の
        # 展開比率加重平均で付ける。これはライン評価の暫定的な定義であり、
        # ◎・α・β・εの車別評価や配当評価を上書きしない。
        _galaxy_cars_v335ki = set(int(c) for c in (_cars or []))
        _galaxy_groups_v335ki = []
        _galaxy_assigned_v335ki = set()
        for _raw_group_v335ki in _line_groups:
            _group_v335ki = []
            for _x_v335ki in _raw_group_v335ki:
                _ci_v335ki = int(_x_v335ki)
                if (_ci_v335ki in _galaxy_cars_v335ki
                        and _ci_v335ki not in _galaxy_assigned_v335ki):
                    _group_v335ki.append(_ci_v335ki)
                    _galaxy_assigned_v335ki.add(_ci_v335ki)
            if _group_v335ki:
                _galaxy_groups_v335ki.append(tuple(_group_v335ki))
        # ライン未登録車は単騎恒星系として扱い、取りこぼさない。
        for _ci_v335ki in sorted(_galaxy_cars_v335ki - _galaxy_assigned_v335ki):
            _galaxy_groups_v335ki.append((_ci_v335ki,))

        def _galaxy_line_rank_v335ki(_members):
            _weighted = 0.0
            _weight_total = 0.0
            _fallback = []
            for _flow_row in _rows:
                _seq = tuple(int(c) for c in (_flow_row.get("order") or ()))
                _positions = [i for i, c in enumerate(_seq, start=1) if c in _members]
                if not _positions:
                    continue
                _best = min(_positions)
                _fallback.append(_best)
                _w = max(0.0, float(_flow_row.get("ratio", 0.0) or 0.0))
                _weighted += _w * _best
                _weight_total += _w
            if _weight_total > 0.0:
                return _weighted / _weight_total
            if _fallback:
                return sum(_fallback) / len(_fallback)
            return float("inf")

        _galaxy_ranked_v335ki = sorted(
            _galaxy_groups_v335ki,
            key=lambda group: (
                _galaxy_line_rank_v335ki(group),
                min(group), tuple(group),
            ),
        )
        _galaxy_car_system_v335ki = {
            car: rank
            for rank, group in enumerate(_galaxy_ranked_v335ki, start=1)
            for car in group
        }
        _galaxy_marks_v335ki = (
            ("◎", _axis_gc),
            ("α", _myoumi_marks_v335ii.get("α")),
            ("β", _myoumi_marks_v335ii.get("β")),
            ("ε", _myoumi_marks_v335ii.get("ε")),
        )
        _galaxy_car_marks_v335ki = {}
        for _mark_v335ki, _car_v335ki in _galaxy_marks_v335ki:
            if _car_v335ki is None:
                continue
            _car_v335ki = int(_car_v335ki)
            if _car_v335ki in _galaxy_cars_v335ki:
                _galaxy_car_marks_v335ki.setdefault(_car_v335ki, []).append(_mark_v335ki)
        _galaxy_unique_v335ki = sorted(_galaxy_car_marks_v335ki)
        _galaxy_pairs_v335ki = sorted({
            (a, b)
            for idx, a in enumerate(_galaxy_unique_v335ki)
            for b in _galaxy_unique_v335ki[idx + 1:]
        })
        _old_pairs_v335ki = (
            set(_final_pairs_v335kf)
            if _v335kf_result is not None else set()
        )
        _common_pairs_v335ki = sorted(set(_galaxy_pairs_v335ki) & _old_pairs_v335ki)
        _old_only_pairs_v335ki = sorted(_old_pairs_v335ki - set(_galaxy_pairs_v335ki))
        _galaxy_only_pairs_v335ki = sorted(set(_galaxy_pairs_v335ki) - _old_pairs_v335ki)

        def _galaxy_pair_text_v335ki(pair):
            _a, _b = pair
            _sa = _galaxy_car_system_v335ki.get(_a)
            _sb = _galaxy_car_system_v335ki.get(_b)
            _relation = (
                f"第{_sa}恒星系内部" if _sa == _sb
                else f"第{min(_sa, _sb)}－第{max(_sa, _sb)}恒星系間"
            ) if _sa is not None and _sb is not None else "ライン所属不明"
            _ma = "・".join(_galaxy_car_marks_v335ki.get(_a, [])) or "対象外"
            _mb = "・".join(_galaxy_car_marks_v335ki.get(_b, [])) or "対象外"
            return f"2車複　{_a}－{_b}（{_ma}－{_mb}／{_relation}）"

        _v335kl_hidden_galaxy_lines.append("【銀河系理論・検証2車複】")
        _v335kl_hidden_galaxy_lines.append("※恒星系＝ライン。順位は各流れのライン最上位車の比率加重平均順位（暫定）。")
        for _idx_v335ki, _members_v335ki in enumerate(_galaxy_ranked_v335ki, 1):
            _member_names_v335ki = "－".join(map(str, _members_v335ki))
            _score_v335ki = _galaxy_line_rank_v335ki(_members_v335ki)
            _v335kl_hidden_galaxy_lines.append(
                f"第{_idx_v335ki}恒星系　{_member_names_v335ki}（ライン順位指標 {_score_v335ki:.2f}）"
            )
        _v335kl_hidden_galaxy_lines.append("選抜　" + (
            "／".join(f"{mark}{int(car)}" for mark, car in _galaxy_marks_v335ki if car is not None)
            or "該当なし"
        ))
        _v335kl_hidden_galaxy_lines.append("【恒星系内部・恒星系間の候補】")
        for _pair_v335ki in _galaxy_pairs_v335ki:
            _v335kl_hidden_galaxy_lines.append(_galaxy_pair_text_v335ki(_pair_v335ki))
        if not _galaxy_pairs_v335ki:
            _v335kl_hidden_galaxy_lines.append("2車複　該当なし（選抜車が2車未満）")
        _v335kl_hidden_galaxy_lines.append(f"計{len(_galaxy_pairs_v335ki)}点（候補の全組合せ・同一車重複除外）")
        _v335kl_hidden_galaxy_lines.append("【惑星理論・銀河系理論の比較】")
        for _name_v335ki, _pairs_v335ki in (
            ("両理論で重複", _common_pairs_v335ki),
            ("惑星理論のみ", _old_only_pairs_v335ki),
            ("銀河系理論のみ", _galaxy_only_pairs_v335ki),
        ):
            _v335kl_hidden_galaxy_lines.append(f"〈{_name_v335ki}：{len(_pairs_v335ki)}点〉")
            for _pair_v335ki in _pairs_v335ki:
                _v335kl_hidden_galaxy_lines.append(_galaxy_pair_text_v335ki(_pair_v335ki))
            if not _pairs_v335ki:
                _v335kl_hidden_galaxy_lines.append("該当なし")
        _v335kl_hidden_galaxy_lines.append("※比較は検証候補の分類であり、購入点数を自動増加させません。")
        # v335kk: 両理論の検証候補を車番ペア単位で統合し、的中点のみで3点に圧縮。
        # 妙味点・総合点・実オッズを選抜に使用しない。
        # 既存の加重2車複表と同一の的中点（2車の加重的中単騎点の平均）を使用。
        # 加重点データが未生成の場合は、既存2車複内部想定的中率を代理基準として明示。
        _merged_pairs_v335kk = sorted(_old_pairs_v335ki | set(_galaxy_pairs_v335ki))
        _weighted_hit_v335kk = globals().get("V335DS_WEIGHTED_CAR_HIT_MAP") or {}
        _hit_by_pair_v335kk = {}
        for _r_v335kk in (globals().get("V335DH_WEIGHTED_PAIR_ROWS") or []):
            try:
                _pa_v335kk = int(_r_v335kk["a"])
                _pb_v335kk = int(_r_v335kk["b"])
                _hit_v335kk = float(_r_v335kk["hit_score"])
                if (_pa_v335kk != _pb_v335kk and math.isfinite(_hit_v335kk)):
                    _hit_by_pair_v335kk[tuple(sorted((_pa_v335kk, _pb_v335kk)))] = _hit_v335kk
            except (KeyError, ValueError, TypeError, OverflowError):
                continue
        _ranked_v335kk = []
        for _pair_v335kk in _merged_pairs_v335kk:
            _a_v335kk, _b_v335kk = _pair_v335kk
            _h_v335kk = _hit_by_pair_v335kk.get(_pair_v335kk)
            if _h_v335kk is None:
                try:
                    _ha_v335kk = float(_weighted_hit_v335kk[_a_v335kk])
                    _hb_v335kk = float(_weighted_hit_v335kk[_b_v335kk])
                    if math.isfinite(_ha_v335kk) and math.isfinite(_hb_v335kk):
                        _h_v335kk = max(0.0, min(12.0, (_ha_v335kk + _hb_v335kk) / 2.0))
                except (KeyError, TypeError, ValueError, OverflowError):
                    pass
            try:
                _p_v335kk = _quinella_prob_with(
                    _a_v335kk, _b_v335kk, _p1_map, _p2_map, _p3_map
                )
                _p_v335kk = float(_p_v335kk) if _p_v335kk is not None else None
                if _p_v335kk is not None and not math.isfinite(_p_v335kk):
                    _p_v335kk = None
            except (ValueError, TypeError, OverflowError):
                _p_v335kk = None
            _ranked_v335kk.append({
                "pair": _pair_v335kk,
                "hit": _h_v335kk,
                "prob": _p_v335kk,
                "source": ("両理論" if _pair_v335kk in _old_pairs_v335ki
                           and _pair_v335kk in _galaxy_pairs_v335ki
                           else "惑星" if _pair_v335kk in _old_pairs_v335ki else "銀河系"),
            })
        # 比較対象を混在尺度にしない：全候補で加重的中点が取得できるときだけ使用。
        _use_weighted_v335kk = bool(_ranked_v335kk) and all(
            row["hit"] is not None for row in _ranked_v335kk
        )
        if _use_weighted_v335kk:
            _rankable_v335kk = sorted(
                _ranked_v335kk,
                key=lambda r: (-r["hit"], -(r["prob"] if r["prob"] is not None else -1.0), r["pair"]),
            )
        else:
            _rankable_v335kk = sorted(
                [r for r in _ranked_v335kk if r["prob"] is not None],
                key=lambda r: (-r["prob"], r["pair"]),
            )
        _top3_v335kk = _rankable_v335kk[:3]
        _v335kl_hidden_galaxy_lines.append("")
        _v335kl_hidden_galaxy_lines.append("【惑星理論＋銀河系理論・的中上位3点】")
        _v335kl_hidden_galaxy_lines.append(f"統合候補　{len(_merged_pairs_v335kk)}点（同一ペア重複除外）")
        _v335kl_hidden_galaxy_lines.append(
            "選抜基準　既存2車複的中点（妙味・総合点不使用）"
            if _use_weighted_v335kk else
            "選抜基準　2車複内部想定的中率（加重的中点が全件揃わない場合の代理基準）"
        )
        for _rank_v335kk, _r_v335kk in enumerate(_rankable_v335kk, 1):
            _a_v335kk, _b_v335kk = _r_v335kk["pair"]
            _display_v335kk = (
                f"的中点 {_r_v335kk['hit']:.2f}"
                if _use_weighted_v335kk else
                f"内部想定的中率 {_r_v335kk['prob'] * 100.0:.2f}%"
            )
            _flag_v335kk = "【選抜】" if _rank_v335kk <= 3 else "【次点】"
            _v335kl_hidden_galaxy_lines.append(
                f"{_rank_v335kk}位　2車複　{_a_v335kk}－{_b_v335kk}　"
                f"{_display_v335kk}（{_r_v335kk['source']}）{_flag_v335kk}"
            )
        if not _rankable_v335kk:
            _v335kl_hidden_galaxy_lines.append("該当なし（的中評価算出不可）")
        _v335kl_hidden_galaxy_lines.append("【最終3点検証買目】")
        for _r_v335kk in _top3_v335kk:
            _a_v335kk, _b_v335kk = _r_v335kk["pair"]
            _v335kl_hidden_galaxy_lines.append(f"2車複　{_a_v335kk}－{_b_v335kk}")
        if not _top3_v335kk:
            _v335kl_hidden_galaxy_lines.append("2車複　該当なし")
        _v335kl_hidden_galaxy_lines.append(f"計{len(_top3_v335kk)}点（的中評価降順・最大3点・補充なし）")
        _v335kl_hidden_galaxy_lines.append("")
        # 固定4点の購入券種は未確定のため、この版では評価のみ追加。
        # ガールズのみ、通常評価の4車から◎への2車単を公開する。
        # 通常競輪・アドバンスでは券種別オススメ欄を表示しない。

    # v335hh：公開買目は偏差値ではなく、全成立買目の「的中想定順位」で表示する。
    # 2車単 = n×(n-1) 通り、3連単 = n×(n-1)×(n-2) 通り。
    # 順位付けに使う確率は既存の内部想定的中率で、予想ロジック自体は変更しない。
    def _all_ticket_hit_ranks_v335hh(_ticket_len):
        _rows_rank = []
        for _ticket_rank in permutations([int(c) for c in (_cars or [])], int(_ticket_len)):
            if int(_ticket_len) == 2:
                _prob_rank = _exacta_prob_with(
                    _ticket_rank[0], _ticket_rank[1], _p1_map, _p2_map, _p3_map
                )
            else:
                _prob_rank = _trifecta_prob_with(
                    _ticket_rank[0], _ticket_rank[1], _ticket_rank[2],
                    _p1_map, _p2_map, _p3_map
                )
            if _prob_rank is None:
                continue
            try:
                _prob_rank = float(_prob_rank)
            except Exception:
                continue
            if not math.isfinite(_prob_rank):
                continue
            _rows_rank.append((tuple(int(c) for c in _ticket_rank), _prob_rank))

        _rows_rank.sort(key=lambda x: (-float(x[1]), tuple(x[0])))
        _rank_map = {
            tuple(_ticket_rank): int(_idx_rank)
            for _idx_rank, (_ticket_rank, _prob_rank) in enumerate(_rows_rank, start=1)
        }
        return _rank_map, len(_rows_rank)

    # v335hy：公開する2車単・3連単の全通り的中想定順位を計算する。
    _exacta_rank_map_v335hh, _exacta_total_v335hh = _all_ticket_hit_ranks_v335hh(2)
    _trifecta_rank_map_v335hh, _trifecta_total_v335hh = _all_ticket_hit_ranks_v335hh(3)

    # 2車複：順序なしの全組合せを、表裏の2車単確率の和で順位付け。
    _quinella_rows_v335ix = []
    for _a_v335ix, _b_v335ix in combinations(sorted(int(c) for c in (_cars or [])), 2):
        _p_ab_v335ix = _exacta_prob_with(_a_v335ix, _b_v335ix, _p1_map, _p2_map, _p3_map)
        _p_ba_v335ix = _exacta_prob_with(_b_v335ix, _a_v335ix, _p1_map, _p2_map, _p3_map)
        try:
            _p_pair_v335ix = float(_p_ab_v335ix) + float(_p_ba_v335ix)
        except (TypeError, ValueError):
            continue
        if math.isfinite(_p_pair_v335ix):
            _quinella_rows_v335ix.append(((_a_v335ix, _b_v335ix), _p_pair_v335ix))
    _quinella_rows_v335ix.sort(key=lambda item: (-item[1], item[0]))
    _quinella_rank_map_v335ix = {pair: idx for idx, (pair, _) in enumerate(_quinella_rows_v335ix, 1)}
    _quinella_total_v335ix = len(_quinella_rows_v335ix)

    _lines.append("")
    # 2車複は21通りで独立順位付け。2車単は従来の42通り順位を維持。
    _normal_marked_v335iv = {
        int(c) for c in (_axis_gc, _b_gc, _triangle_gc, _delta_gc, _x_gc)
        if c is not None
    }
    _unmarked_v335iv = sorted(
        int(c) for c in (_cars or []) if int(c) not in _normal_marked_v335iv
    )[:2]
    _normal_axis_v335iv = int(_axis_gc) if _axis_gc is not None else None
    _quinella_v335iv = []
    if _normal_axis_v335iv is not None:
        for _idx_v335iv, _other_v335iv in enumerate(_unmarked_v335iv, start=1):
            if _other_v335iv == _normal_axis_v335iv:
                continue
            _quinella_v335iv.append((
                (_normal_axis_v335iv, _other_v335iv), f"◎-無印{_idx_v335iv}"
            ))

    # v335mk：単騎専用の公開推奨だけを差し替える。通常競輪の分岐には触れない。
    # 既存の印・単騎順位・天体配置は保持し、旧3連複公開欄だけを新6点へ置換。
    if _single_flow_class_v335hl:
        _venue_v335mk = str(globals().get("track") or globals().get("place") or "").strip()
        _race_number_v335mk = str(globals().get("race_no") or "").strip()
        _race_title_v335mk = (
            f"{_venue_v335mk}{_race_number_v335mk if _race_number_v335mk.endswith('R') else _race_number_v335mk + 'R'}"
            if _race_number_v335mk else _venue_v335mk
        )
        _queue_v335mk = str(globals().get("home_line_text") or "").strip()
        _p1_circle_v335mk = float((_p1_map or {}).get(int(_b_gc), 0.0) or 0.0)
        _mixed_v335mk = _v335mk_single_mixed_ticket_block(
            _axis_gc, _b_gc, _triangle_gc, _delta_gc, _x_gc,
            _race_title_v335mk, _queue_v335mk, _p1_circle_v335mk,
        )
        if _mixed_v335mk is not None:
            _old_section_v335mk = _lines.index("【最終検証買目】")
            _old_end_v335mk = next(
                (i for i in range(_old_section_v335mk + 1, len(_lines))
                 if str(_lines[i]).startswith("※ガールズは傾向分析")),
                len(_lines),
            )
            _lines[_old_section_v335mk:_old_end_v335mk] = _mixed_v335mk["details"]
            _lines[:0] = _mixed_v335mk["top"]
        else:
            # 印5車が成立しない場合は、不成立車券を表示せず理由を出す。
            _old_section_v335mk = _lines.index("【最終検証買目】")
            _old_end_v335mk = next(
                (i for i in range(_old_section_v335mk + 1, len(_lines))
                 if str(_lines[i]).startswith("※ガールズは傾向分析")),
                len(_lines),
            )
            _lines[_old_section_v335mk:_old_end_v335mk] = [
                "【最終検証買目】", "ケン（◎○▲△×の5車が一意に成立しないため）"
            ]
            _lines[:0] = [
                _race_title_v335mk, "", "推奨車券　ケン（印5車未確定）",
                "＊＊＊＊", "買い目なし", "＊＊＊＊", "",
                *([f"想定隊列　{_queue_v335mk}", ""] if _queue_v335mk else []),
            ]
    # 通常競輪の既存買目・公開表示・内部計算は維持。
    return _lines

def _v335bt_purchase_lines(final_order, profile):
    """
    v335eh: v335egのV1/V2限定を維持し、KO使用スコア最下位車を軸から除外する。

    順位生成:
      1) 元V1はいったん1位固定
      2) 軸以外6車でゆがみ調整済みの合成ヒモ順位を完成
      3) 元V1 vs 元V2だけを開催日KOで査定
      4) 元V1が負けた場合だけ元V2を軸へ変更（V3以下は軸候補にしない）
      5) ライン保護による強制順位変更は行わず、その最終順位を購入順位に使用

    購入候補:
      2車単 = 2→1, 1→3, 1→4
      3連単 = 1→2→3, 1→2→4, 1→2→5
      各3点

    ★判定:
      ・3連複／2車複の総合点は一切使わない。
      ・券種ごとの全順序買い目について既存v335br想定的中率を算出し、
        券種内順位を0～12点へ正規化して「順序付き的中点」とする。
      ・既存の車別妙味評価に、1着／2着／3着それぞれの位置適合度を掛けて
        券種ごとの順序付き妙味rawを作り、券種内順位を0～10.8点へ正規化する。
      ・順序付き的中点と順序付き妙味点の平均を各買い目の総合点とし、
        各グループ3点の平均総合点が高い側だけを★推奨とする。
    """
    # v335es：推奨購入だけを「流れ上位2展開」方式へ変更する。
    # 予想本体・流れ比率・ポイントアップ・開催日KO・確率モデルは既存処理を再利用する。
    _v335es_lines = _v335es_flow_top2_purchase_lines(profile, final_order)
    if _v335es_lines:
        return _v335es_lines
    # v335fa: 新方式へ統一。旧2車単4点ロジックへフォールバックしない。
    return [
        "【推奨購入】",
        "展開別データ不足のため新4点を算出不可",
        "※旧2車単4点へのフォールバックは行いません。",
    ]

    _order = tuple(int(x) for x in (final_order or tuple()))
    if len(_order) < 5 or not isinstance(profile, dict):
        return ["【推奨購入】", "算出不可"]

    _axis = int(_order[0])
    _hist_rank, _rate_map, _n_map = _v335cc_historical_quinella_data(profile, _order)
    _v_rank = {int(c): int(i) for i, c in enumerate(_order, start=1)}

    _base_point = {}
    for _c in _order[1:]:
        _vr = int(_v_rank.get(int(_c), 999))
        _base_point[int(_c)] = max(0, 7 - _vr)

    _warp_point = {}
    for _c in _order[1:]:
        _hr = _hist_rank.get(int(_c))
        _vr = int(_v_rank.get(int(_c), 999))
        _warp_point[int(_c)] = 0 if _hr is None else int(_hr) - int(_vr)

    _total_point = {
        int(_c): int(_base_point.get(int(_c), 0)) + int(_warp_point.get(int(_c), 0))
        for _c in _order[1:]
    }

    _adjusted_himo_order = sorted(
        [int(c) for c in _order[1:]],
        key=lambda c: (
            -int(_total_point.get(int(c), -999)),
            int(_v_rank.get(int(c), 999)),
            int(c),
        ),
    )

    # v335eg：合成ヒモ順位はヒモ用として保持するが、
    # 開催日KOの軸査定は過去仕様どおり「元V1 vs 元V2」だけに限定する。
    _pre_knock_order = [int(_axis)] + [int(c) for c in _adjusted_himo_order]
    _knock_order = list(_pre_knock_order)
    _knock_log = []
    _knock_error = None
    try:
        _ko_map = globals().get("KO_SCORE_MAP_FOR_SANTEN", {}) or {}
        _fatigue_adj_map = globals().get("FATIGUE_KNOCKDOWN_ADJ_MAP", {}) or {}

        def _base_score(_car):
            try:
                return float(_ko_map.get(int(_car), _ko_map.get(str(int(_car)), 0.0)) or 0.0)
            except Exception:
                return 0.0

        def _fatigue_adj(_car):
            try:
                return float(_fatigue_adj_map.get(int(_car), _fatigue_adj_map.get(str(int(_car)), 0.0)) or 0.0)
            except Exception:
                return 0.0

        def _compare_score(_car):
            return float(_base_score(_car) * max(0.01, 1.0 + _fatigue_adj(_car)))

        _original_axis = int(_pre_knock_order[0])
        # v335eg：開催日KOの軸候補は過去仕様どおり「元V2まで」に限定する。
        # 合成ヒモ順位でV3以下が1位へ上がっても、軸挑戦者には昇格させない。
        _original_v2 = int(_order[1]) if len(_order) >= 2 else None
        if _original_v2 is not None:
            _axis_base = _base_score(_original_axis)
            _chal_base = _base_score(_original_v2)
            _axis_adj = _fatigue_adj(_original_axis)
            _chal_adj = _fatigue_adj(_original_v2)
            _axis_sc = _compare_score(_original_axis)
            _chal_sc = _compare_score(_original_v2)
            _fatigue_lost = bool(_chal_sc > _axis_sc)
            _v2_v1_ratio = float(_chal_sc / _axis_sc) if float(_axis_sc) > 0.0 else None

            # v335eh：KO使用スコア最下位車は軸にしない。
            # 軸候補自体はv335egどおり元V1・元V2だけ。
            # 元V2がKO最下位なら逆転禁止、元V1がKO最下位なら元V2へ強制変更する。
            _field_cars = [int(c) for c in _order]
            _field_scores = {int(c): float(_base_score(c)) for c in _field_cars}
            _min_ko_score = min(_field_scores.values()) if _field_scores else None
            _axis_is_ko_last = bool(
                _min_ko_score is not None and abs(float(_axis_base) - float(_min_ko_score)) <= 1e-12
            )
            _chal_is_ko_last = bool(
                _min_ko_score is not None and abs(float(_chal_base) - float(_min_ko_score)) <= 1e-12
            )

            # v335dz：80-90%比率による第2フィルター逆転を廃止。
            _ratio_lost = False
            if _axis_is_ko_last and not _chal_is_ko_last:
                _lost = True
                _knock_reason = "KO最下位除外"
            elif _chal_is_ko_last and not _axis_is_ko_last:
                _lost = False
                _knock_reason = "KO最下位除外"
            else:
                # どちらもKO最下位でない場合だけ、従来どおり開催日査定で比較する。
                _lost = bool(_fatigue_lost)
                _knock_reason = "疲労逆転" if _fatigue_lost else "維持"
            _knock_log.append({
                "axis": int(_original_axis),
                "challenger": int(_original_v2),
                "axis_base": float(_axis_base),
                "challenger_base": float(_chal_base),
                "axis_fatigue": float(_axis_adj),
                "challenger_fatigue": float(_chal_adj),
                "axis_score": float(_axis_sc),
                "challenger_score": float(_chal_sc),
                "v2_v1_ratio": _v2_v1_ratio,
                "fatigue_lost": bool(_fatigue_lost),
                "ratio_lost": bool(_ratio_lost),
                "knock_reason": str(_knock_reason),
                "lost": bool(_lost),
            })
            if _lost:
                # 元V1が元V2に負けた場合だけ、軸を元V2へ変更する。
                # V3以下は合成ヒモ1位でも軸にはしない。
                _remaining_himo = [
                    int(c) for c in _adjusted_himo_order
                    if int(c) != int(_original_v2)
                ]
                _knock_order = [int(_original_v2), int(_original_axis)] + _remaining_himo
            else:
                _knock_order = [int(_original_axis)] + [int(c) for c in _adjusted_himo_order]
    except Exception as _e:
        _knock_order = list(_pre_knock_order)
        _knock_log = []
        _knock_error = f"{type(_e).__name__}: {_e}"

    # v335ei：KO使用スコア最下位車は、購入用着順予想で最大3位まで。
    # 1位・2位に残った場合だけ3位へ下げ、それ以外の順位は相対順を維持する。
    # 3位以下にいる場合は一切動かさない。
    try:
        _ko_rank_map = globals().get("KO_SCORE_MAP_FOR_SANTEN", {}) or {}
        _ko_scores_for_cap = {
            int(c): float(_ko_rank_map.get(int(c), _ko_rank_map.get(str(int(c)), 0.0)) or 0.0)
            for c in _knock_order
        }
        if _ko_scores_for_cap:
            _ko_min_for_cap = min(_ko_scores_for_cap.values())
            _ko_last_cars = {
                int(c) for c, sc in _ko_scores_for_cap.items()
                if abs(float(sc) - float(_ko_min_for_cap)) <= 1e-12
            }
            for _last_car in list(_knock_order[:2]):
                if int(_last_car) in _ko_last_cars:
                    _knock_order.remove(int(_last_car))
                    _knock_order.insert(min(2, len(_knock_order)), int(_last_car))
    except Exception:
        pass

    _axis = int(_knock_order[0])
    _post_himo_order = [int(c) for c in _knock_order[1:]]

    # v335dx：購入順位ではラインによる強制保護・ライン復元を行わない。
    # 合成ヒモ順位完成後の最終1vs2査定結果を、そのまま唯一の購入順位にする。
    _purchase_order = [int(_axis)] + [int(c) for c in _post_himo_order]
    globals()["V335DR_FINAL_PURCHASE_ORDER"] = tuple(_purchase_order)
    globals()["V335DS_FINAL_PURCHASE_ORDER"] = tuple(_purchase_order)

    if len(_purchase_order) < 5:
        return ["【推奨購入】", "購入用最終順位5位まで不足のため算出不可"]

    _r1, _r2, _r3, _r4, _r5 = [int(x) for x in _purchase_order[:5]]

    # 最終フォーメーションだけを新仕様へ変更。
    # 実際の買い目確定は、既存の順序付き総合点算出後に行う。
    _exacta_tickets = []
    _trifecta_tickets = []

    try:
        # 既存の順序付き確率モデルは変更せず、そのまま評価に使用する。
        _p1_map = _v335br_position_probability_map(profile, _order, 1)
        _p2_map = _v335br_position_probability_map(profile, _order, 2)
        _p3_map = _v335br_position_probability_map(profile, _order, 3)
    except Exception:
        _p1_map, _p2_map, _p3_map = {}, {}, {}

    def _ticket_prob_map(_ticket_len):
        _out_map = {}
        try:
            for _ticket in permutations(_order, int(_ticket_len)):
                _ticket = tuple(int(x) for x in _ticket)
                _out_map[_ticket] = float(
                    _v335br_ticket_probability(_ticket, _p1_map, _p2_map, _p3_map)
                )
        except Exception:
            return {}
        return _out_map

    def _percentile_hit_score_map(_prob_map, _max_score=12.0):
        """
        券種内の絶対的中率差をそのまま比較せず、同券種内順位を0～12点へ正規化する。
        これにより2車単と3連単の母数差による一方的な偏りを避ける。
        同率は平均順位。
        """
        try:
            _items = [(tuple(k), float(v)) for k, v in dict(_prob_map or {}).items()]
            _n = len(_items)
            if _n <= 0:
                return {}
            if _n == 1:
                return {_items[0][0]: float(_max_score)}

            _bucket = {}
            for _ticket, _p in _items:
                _key = round(float(_p), 15)
                _bucket.setdefault(_key, []).append(_ticket)

            _result = {}
            _rank_start = 1
            for _p_key in sorted(_bucket.keys(), reverse=True):
                _tickets = list(_bucket.get(_p_key, []) or [])
                _rank_end = _rank_start + len(_tickets) - 1
                _avg_rank = (float(_rank_start) + float(_rank_end)) / 2.0
                _score = float(_max_score) * (
                    1.0 - ((float(_avg_rank) - 1.0) / float(_n - 1))
                )
                _score = max(0.0, min(float(_max_score), float(_score)))
                for _ticket in _tickets:
                    _result[tuple(_ticket)] = float(_score)
                _rank_start = _rank_end + 1
            return _result
        except Exception:
            return {}

    _weighted_myoumi_map = dict(
        globals().get("V335DS_WEIGHTED_CAR_MYOUMI_MAP", {}) or {}
    )

    _exacta_prob_map = _ticket_prob_map(2)
    _trifecta_prob_map = _ticket_prob_map(3)
    _exacta_hit_score_map = _percentile_hit_score_map(_exacta_prob_map, 12.0)
    _trifecta_hit_score_map = _percentile_hit_score_map(_trifecta_prob_map, 12.0)

    def _position_fit_map(_pos_map):
        """各着順への適合度を車番間で0～1へ順位正規化。同率は平均順位。"""
        try:
            _items = [(int(c), float(v)) for c, v in dict(_pos_map or {}).items()]
            _n = len(_items)
            if _n <= 0:
                return {}
            if _n == 1:
                return {_items[0][0]: 1.0}
            _bucket = {}
            for _car, _p in _items:
                _bucket.setdefault(round(float(_p), 15), []).append(int(_car))
            _result = {}
            _rank_start = 1
            for _p_key in sorted(_bucket.keys(), reverse=True):
                _cars = list(_bucket.get(_p_key, []) or [])
                _rank_end = _rank_start + len(_cars) - 1
                _avg_rank = (float(_rank_start) + float(_rank_end)) / 2.0
                _fit = 1.0 - ((float(_avg_rank) - 1.0) / float(_n - 1))
                _fit = max(0.0, min(1.0, float(_fit)))
                for _car in _cars:
                    _result[int(_car)] = float(_fit)
                _rank_start = _rank_end + 1
            return _result
        except Exception:
            return {}

    _fit1 = _position_fit_map(_p1_map)
    _fit2 = _position_fit_map(_p2_map)
    _fit3 = _position_fit_map(_p3_map)

    def _ordered_myoumi_raw_map(_ticket_len):
        """
        順序付き妙味raw。3連複／2車複の点数は使わない。
        各着順の車別妙味評価に、その車が当該着順へ来る適合度を掛ける。
        したがって 1→2 と 2→1、1→2→3 と 2→1→3 は別評価になる。
        """
        _out_map = {}
        _fit_maps = (_fit1, _fit2, _fit3)
        try:
            for _ticket in permutations(_order, int(_ticket_len)):
                _ticket = tuple(int(x) for x in _ticket)
                _vals = []
                _valid = True
                for _idx, _car in enumerate(_ticket):
                    if int(_car) not in _weighted_myoumi_map:
                        _valid = False
                        break
                    _fit_map = _fit_maps[_idx]
                    if int(_car) not in _fit_map:
                        _valid = False
                        break
                    _base_m = max(0.0, float(_weighted_myoumi_map.get(int(_car), 0.0) or 0.0))
                    _fit = max(0.0, min(1.0, float(_fit_map.get(int(_car), 0.0) or 0.0)))
                    _vals.append(_base_m * _fit)
                if _valid and _vals:
                    _out_map[_ticket] = sum(_vals) / float(len(_vals))
        except Exception:
            return {}
        return _out_map

    _exacta_myoumi_raw_map = _ordered_myoumi_raw_map(2)
    _trifecta_myoumi_raw_map = _ordered_myoumi_raw_map(3)
    _exacta_myoumi_score_map = _percentile_hit_score_map(_exacta_myoumi_raw_map, 10.8)
    _trifecta_myoumi_score_map = _percentile_hit_score_map(_trifecta_myoumi_raw_map, 10.8)

    def _ordered_total_score(_ticket, _hit_score_map, _myoumi_score_map):
        try:
            _ticket = tuple(int(x) for x in (_ticket or tuple()))
            if not _ticket:
                return None
            if _ticket not in _hit_score_map or _ticket not in _myoumi_score_map:
                return None
            _hit_score = float(_hit_score_map.get(_ticket, 0.0) or 0.0)
            _myoumi_score = float(_myoumi_score_map.get(_ticket, 0.0) or 0.0)
            return (max(0.0, _hit_score) + max(0.0, _myoumi_score)) / 2.0
        except Exception:
            return None

    def _group_avg(_scores):
        try:
            _scores = list(_scores or [])
            if not _scores or any(_v is None for _v in _scores):
                return None
            return sum(float(_v) for _v in _scores) / float(len(_scores))
        except Exception:
            return None

    def _ticket_scores(_tickets, _hit_map, _myoumi_map):
        return [
            _ordered_total_score(_t, _hit_map, _myoumi_map)
            for _t in _tickets
        ]

    # v335ep：推奨比較を4点対4点の2候補に変更する。
    # ①3連単 12-12-34 = 1-2-3 / 1-2-4 / 2-1-3 / 2-1-4
    # ②2車単 12-34    = 1-3 / 1-4 / 2-3 / 2-4
    # 評価順位を実車番へ変換し、既存の買い目別総合点だけで平均総合点を算出する。
    # 総合点計算式、V評価順位、軸・ヒモ、開催日KO、その他予想ロジックは変更しない。
    _trifecta_12_box = [
        (_r1, _r2, _r3),
        (_r1, _r2, _r4),
        (_r2, _r1, _r3),
        (_r2, _r1, _r4),
    ]
    _exacta_12_to_34 = [
        (_r1, _r3),
        (_r1, _r4),
        (_r2, _r3),
        (_r2, _r4),
    ]

    _trifecta_12_box_scores = _ticket_scores(
        _trifecta_12_box, _trifecta_hit_score_map, _trifecta_myoumi_score_map
    )
    _exacta_12_to_34_scores = _ticket_scores(
        _exacta_12_to_34, _exacta_hit_score_map, _exacta_myoumi_score_map
    )
    _trifecta_12_box_avg = _group_avg(_trifecta_12_box_scores)
    _exacta_12_to_34_avg = _group_avg(_exacta_12_to_34_scores)

    _candidate_rows = [
        {"key": "trifecta", "avg": _trifecta_12_box_avg, "priority": 0},
        {"key": "exacta",   "avg": _exacta_12_to_34_avg, "priority": 1},
    ]
    _rankable = [r for r in _candidate_rows if r.get("avg") is not None]
    _rankable = sorted(
        _rankable,
        key=lambda r: (-float(r.get("avg", 0.0)), int(r.get("priority", 99))),
    )
    _star_map = {}
    for _idx, _row in enumerate(_rankable):
        _star_map[str(_row.get("key"))] = "★" * max(1, 4 - int(_idx))

    def _avg_text(_v):
        return "算出不可" if _v is None else f"{float(_v):.2f}"

    def _stars(_key):
        return _star_map.get(str(_key), "-")

    _trifecta_text = f"{_r1}{_r2}-{_r1}{_r2}-{_r3}{_r4}"
    _exacta_text = f"{_r1}{_r2}-{_r3}{_r4}"

    globals()["V335DS_GROUP_COMPARISON"] = {
        "trifecta_tickets": tuple(_trifecta_12_box),
        "exacta_tickets": tuple(_exacta_12_to_34),
        "trifecta_scores": tuple(_trifecta_12_box_scores),
        "exacta_scores": tuple(_exacta_12_to_34_scores),
        "trifecta_avg": _trifecta_12_box_avg,
        "exacta_avg": _exacta_12_to_34_avg,
        "stars": dict(_star_map),
        "recommended": str(_rankable[0].get("key")) if _rankable else "算出不可",
    }

    # v335er：推奨購入は「最終着順予想」TOP3から固定3点を生成する。
    # 順位1位=A、2位=B、3位=C として、2車単 A→C / B→C / C→A の3点。
    # 各買い目には既存v335br順序付き確率モデルの想定的中率を表示する。
    _pred1, _pred2, _pred3 = [int(x) for x in _order[:3]]
    _final_exacta_tickets = [
        (_pred1, _pred3),
        (_pred2, _pred1),
        (_pred2, _pred3),
        (_pred3, _pred1),
    ]

    def _final_exacta_line(_ticket):
        _prob = _exacta_prob_map.get(tuple(_ticket))
        _prob_text = "算出不可" if _prob is None else f"{float(_prob) * 100.0:.2f}%"
        return f"2車単　{int(_ticket[0])}-{int(_ticket[1])}（想定的中率 {_prob_text}）"

    _out = [
        "【推奨購入】",
        "",
        *[_final_exacta_line(_ticket) for _ticket in _final_exacta_tickets],
        "",
        "計4点",
        "",
        "※最終着順予想の上位3車をもとに、本線＋展開ズレを想定した3点です。",
        f"※最終着順予想1位→2位（{_pred1}-{_pred2}）の決着は低配当になりやすいため、推奨買い目には採用していません。リアルタイムで購入する場合は、オッズをご確認ください。",
    ]

    try:
        _v_text = " → ".join(str(int(c)) for c in _order)
        _adjusted_text = " → ".join(
            f"{int(c)}（{int(_total_point.get(int(c), 0))}P）"
            for c in _adjusted_himo_order
        )
        _out.append("")
        _out.append(f"今回V評価順位　　　：{_v_text}")
        _out.append(f"合成ヒモ順位　　　 ：{_adjusted_text}")

        if _knock_log:
            for _k in _knock_log:
                _result = "元◎負け" if bool(_k.get("fatigue_lost")) else "元◎維持"
                _out.append(
                    f"開催日査定　　　　 ：{int(_k.get('axis'))} vs {int(_k.get('challenger'))} "
                    f"= {float(_k.get('axis_score')):.6f} vs {float(_k.get('challenger_score')):.6f}（{_result}）"
                )
                _ratio = _k.get("v2_v1_ratio")
                if _ratio is not None:
                    _out.append(
                        f"ヒモ1/元1比率　　 ：{float(_ratio)*100.0:.2f}%（{str(_k.get('knock_reason','維持'))}）"
                    )
        elif len(_order) >= 2:
            if _knock_error:
                _out.append(f"開催日査定エラー　 ：{_knock_error}")
            else:
                _diag_chal = int(_order[1])
                _out.append(f"開催日査定診断　　 ：{int(_order[0])} vs {_diag_chal} の比較ログ未生成")

    except Exception:
        pass

    return _out

def _v335br_hit_top_lines(
    final_order,
    track_name=None,
    race_time_name=None,
    race_class_name=None,
    field_n=None,
    top_n=3,
):
    """
    v335cg note用：読者向けは推奨購入＋候補選定根拠を表示する。
    想定的中率TOP3は表示せず、軸の1着想定確率だけを推奨購入欄へ併記する。
    """
    _order = tuple(int(x) for x in (final_order or tuple()))
    _field_n = int(field_n or len(_order) or 0)
    _profile = _v335bp_get_venue_profile(
        track_name=track_name,
        race_time_name=race_time_name,
        race_class_name=race_class_name,
        field_n=_field_n,
    )

    if not _profile:
        return [
            "【推奨購入】",
            "会場データ未入力のため算出不可",
        ]

    _out = list(_v335bt_purchase_lines(_order, _profile))
    return _out














# v335ks: 年間38会場を原データで再監査。低指数帯を排除しない二帯比較。
# 目的：指数帯の過去的中率を公平に表示。予想ロジック・車券・保存は変更しない。
# 年間実績は異なる買い方の混合であり、将来の期待値や的中率の予測ではない。
V335KR_TRACK_HIT_COUNTS = {
    '熊本': (50, 140),
    '武雄': (47, 226),
    '豊橋': (58, 176),
    '別府': (42, 178),
    '名古屋': (28, 93),
    '松山': (89, 257),
    '小倉': (34, 163),
    '青森': (97, 313),
    '広島': (75, 221),
    '立川': (41, 134),
    '静岡': (20, 86),
    '大垣': (41, 168),
    '小松島': (37, 122),
    '伊東': (34, 162),
    '久留米': (29, 141),
    '函館': (17, 87),
    '玉野': (53, 217),
    '富山': (16, 88),
    '高知': (42, 174),
    '佐世保': (67, 200),
    '松戸': (44, 144),
    '松阪': (48, 183),
    'いわき平': (45, 152),
    '弥彦': (58, 199),
    '四日市': (12, 42),
    '和歌山': (38, 146),
    '岐阜': (48, 182),
    '川崎': (60, 245),
    '岸和田': (39, 148),
    '大宮': (18, 61),
    '取手': (28, 104),
    '平塚': (25, 97),
    '前橋': (54, 195),
    '京王閣': (63, 246),
    '宇都宮': (33, 119),
    '防府': (48, 171),
    '西武園': (38, 139),
    '小田原': (65, 225),
}
# v335kt: 38会場を全域200刻みに統一。帯ごとの的中率を客観表示し、購入判定は自動化しない。
# 1000-1199は松戸1会場のみ。母数と会場数を必ず同時表示する。
V335KS_INDEX_BANDS = (
    (0.0, 1000.0, "1,000未満・該当資料なし", 0, 0, 0),
    (1000.0, 1200.0, "1,000〜1,199" , 44, 144, 1),
    (1200.0, 1400.0, "1,200〜1,399" , 212, 738, 4),
    (1400.0, 1600.0, "1,400〜1,599" , 163, 704, 5),
    (1600.0, 1800.0, "1,600〜1,799" , 392, 1508, 11),
    (1800.0, 2000.0, "1,800〜1,999" , 510, 1754, 9),
    (2000.0, 2200.0, "2,000〜2,199" , 360, 1296, 8),
    (2200.0, float("inf"), "2,200以上・該当資料なし", 0, 0, 0),
)
_v335ks_bank = KEIRIN_DATA.get(track, {}) or {}
_v335ks_straight = _v335ks_bank.get("straight_length")
_v335ks_angle = _v335ks_bank.get("bank_angle")
_v335ks_index = None
if _v335ks_straight is not None and _v335ks_angle is not None:
    _v335ks_index = float(_v335ks_straight) * float(_v335ks_angle)
    st.sidebar.caption(
        f"バンク指数 {_v335ks_index:,.1f}（直線{float(_v335ks_straight):.2f}m × カント{float(_v335ks_angle):.2f}°）"
    )
    _v335ks_band = next((x for x in V335KS_INDEX_BANDS if x[0] <= _v335ks_index < x[1]), None)
    if _v335ks_band:
        _, _, _v335ks_label, _v335ks_hits, _v335ks_races, _v335ks_places = _v335ks_band
        st.sidebar.info(f"200刻み指数帯｜{_v335ks_label}")
        if _v335ks_races:
            _v335ks_rate = 100.0 * _v335ks_hits / _v335ks_races
            st.sidebar.caption(
                f"同指数帯の年間的中率 {_v335ks_rate:.2f}%（{_v335ks_hits}/{_v335ks_races}R・{_v335ks_places}会場）"
            )
            if _v335ks_places < 3:
                st.sidebar.caption("※該当会場が3場未満のため、帯全体の傾向判断には注意")
        else:
            st.sidebar.caption("同指数帯の年間データなし（38会場の対象外）")
else:
    st.sidebar.info("指数帯｜会場バンクデータなし")
_v335ks_name = {"松坂": "松阪", "伊東温泉": "伊東"}.get(str(track).strip(), str(track).strip())
_v335ks_record = V335KR_TRACK_HIT_COUNTS.get(_v335ks_name)
if _v335ks_record:
    _v335ks_hit, _v335ks_total = _v335ks_record
    st.sidebar.caption(
        f"会場自身の年間的中率 {100.0 * _v335ks_hit / _v335ks_total:.2f}%"
        f"（{_v335ks_hit}/{_v335ks_total}R）"
    )
    if _v335ks_total < 80:
        st.sidebar.caption("※当会場は投票R数80未満。会場単独の評価は標本不足")
else:
    st.sidebar.caption("会場別の年間的中率：未登録")
st.sidebar.caption(
    "※全指数帯を200刻みで比較。指数帯と会場単独の実績は別指標。異なる券種・点数・予想方式を含み、購入の可否・利益率は確定できません。"
)

# v335lm: 会場構造スコア（旧：過去実績40/40/20の会場適性スコア）。
# 予想方式が異なる過去的中率・回収率や指数帯的中率をスコアへ混合しない。
# 全登録会場の物理諸元だけを母集団とし、みなし直線×カントの指数を標準化する。
# スコアは指数の相対的位置であり、「高いほど適性・的中・回収が良い」を意味しない。
# 過去の会場別年間データと200刻み指数帯の資料表示は従来どおり別掲する。
def _v335lm_build_track_structure_scores(bank_master):
    index_map = {}
    for _name, _bank in bank_master.items():
        if _name == "手入力" or not isinstance(_bank, dict):
            continue
        _straight = _bank.get("straight_length")
        _angle = _bank.get("bank_angle")
        if _straight is None or _angle is None:
            continue
        try:
            _index = float(_straight) * float(_angle)
        except (TypeError, ValueError, OverflowError):
            continue
        if math.isfinite(_index):
            index_map[_name] = _index
    if not index_map:
        return {}, None, None
    _values = list(index_map.values())
    _mean = sum(_values) / len(_values)
    _sd = (sum((_v - _mean) ** 2 for _v in _values) / len(_values)) ** 0.5
    _scores = {
        _name: (50.0 + 10.0 * (_index - _mean) / _sd) if _sd > 0 else 50.0
        for _name, _index in index_map.items()
    }
    return _scores, _mean, _sd

V335LM_TRACK_STRUCTURE_SCORES, V335LM_INDEX_MEAN, V335LM_INDEX_SD = ( 
    _v335lm_build_track_structure_scores(KEIRIN_DATA)
)
_v335lm_name = {"松坂": "松阪", "伊東温泉": "伊東"}.get(str(track).strip(), str(track).strip())
_v335lm_score = V335LM_TRACK_STRUCTURE_SCORES.get(_v335lm_name)
if _v335lm_score is not None:
    st.sidebar.metric("ヴェロビ会場構造スコア", f"{_v335lm_score:.1f}")
    st.sidebar.caption(
        f"バンク指数の相対値（登録{len(V335LM_TRACK_STRUCTURE_SCORES)}会場、平均50・標準偏差10）。"
        "過去的中率・回収率を使わず算出。"
    )
    st.sidebar.caption(
        "※指数の高低はバンク構造の違いを示すだけで、会場の優劣・予想着内率・期待回収率を示しません。"
        "購入可否の自動判定には使いません。"
    )
else:
    st.sidebar.caption("会場構造スコア：バンク諸元未登録")


# 過去実績は参考資料としてのみ保持。新しい会場構造スコアの計算には参照しない。
# (旧スコア, 年間投票額, 年間払戻額) を原資料のまま保存。
V335LM_HISTORICAL_TRACK_RECORDS = {
    '名古屋': (79.57, 34900, 46170),
    '松山': (71.95, 112400, 90170),
    '豊橋': (71.32, 69500, 62570),
    '佐世保': (71.00, 89000, 73180),
    '取手': (69.43, 42300, 48360),
    '熊本': (68.66, 58400, 39130),
    '立川': (67.52, 71700, 55450),
    '小田原': (66.74, 89400, 73730),
    '松戸': (66.56, 66100, 44140),
    '青森': (65.57, 140000, 94000),
    '広島': (64.61, 94000, 47780),
    '小松島': (62.13, 54600, 37280),
    '松阪': (62.07, 75000, 57770),
    '西武園': (61.93, 58700, 39730),
    'いわき平': (61.21, 60200, 35740),
    '和歌山': (60.99, 68800, 46380),
    '京王閣': (60.62, 102300, 82900),
    '岸和田': (60.29, 55600, 42560),
    '弥彦': (60.10, 80900, 45630),
    '防府': (58.88, 70900, 53700),
    '別府': (58.61, 71900, 52230),
    '大宮': (58.43, 24900, 13790),
    '岐阜': (58.24, 86700, 46750),
    '宇都宮': (57.70, 57100, 33970),
    '四日市': (57.49, 22900, 10830),
    '川崎': (56.97, 91400, 51260),
    '大垣': (55.62, 69700, 44610),
    '平塚': (55.40, 47200, 27100),
    '高知': (55.20, 73300, 37580),
    '前橋': (53.94, 87600, 37750),
    '小倉': (53.54, 70400, 39390),
    '武雄': (53.22, 91700, 55450),
    '久留米': (51.77, 48100, 36230),
    '静岡': (51.26, 32400, 16060),
    '玉野': (50.10, 89800, 46800),
    '伊東': (49.41, 71200, 36140),
    '函館': (46.10, 30900, 16880),
    '富山': (45.85, 38200, 22590),
}
_v335lm_history = V335LM_HISTORICAL_TRACK_RECORDS.get(_v335lm_name)
if _v335lm_history is not None:
    _, _v335lm_stake, _v335lm_payout = _v335lm_history
    _v335lm_roi = (100.0 * _v335lm_payout / _v335lm_stake) if _v335lm_stake else 0.0
    st.sidebar.caption(
        f"参考・旧方式混合の年間回収率 {_v335lm_roi:.2f}%"
        f"（投票{_v335lm_stake:,}円／払戻{_v335lm_payout:,}円）"
    )
else:
    st.sidebar.caption("参考・会場別の年間回収実績：未登録")

# 旧参照との互換用。v335bcでは会場による券種分岐を行わない。
def _v335ac_track_purchase_mode(track_name=None):
    _name = str(track_name or globals().get("track") or "").strip()
    return {
        "mode": "trifecta",
        "hits": tuple(),
        "hit_count": 0,
        "bank_length": (KEIRIN_DATA.get(_name, {}) or {}).get("bank_length"),
        "straight": (KEIRIN_DATA.get(_name, {}) or {}).get("straight_length"),
        "angle": (KEIRIN_DATA.get(_name, {}) or {}).get("bank_angle"),
        "valid": _name in KEIRIN_DATA,
    }

_v335ac_mode_info = _v335ac_track_purchase_mode(track)
V335AO_FUZZY_VENUES = set()

def _v335ao_is_fuzzy_venue(track_name=None):
    return False

st.sidebar.markdown("### 🏟️ 会場データ｜想定的中率用")

# v335gs：コードへ会場マスタを増やさず、ここで入力。
# 会場データの入力状態は「競輪場×級別」で保持する。
# 開催区分(race_time)は会場データのwidget keyから外す。
# 出走数(n_cars)も従来どおりwidget keyに含めない。
# これにより、開催区分・出走数を切り替えても
# 決まり手・車番別N/1着/2着/3着を保持する。
_v335bu_class_key = _v335bp_profile_class_key(race_class)

# 埋込マスタ参照用profile keyは従来どおり開催区分を含める。
# 手入力データの保持キーだけを開催区分非依存にする。
_v335bu_profile_key = (
    str(track),
    str(race_time),
    str(_v335bu_class_key),
    int(n_cars),
)

# v335gs 現行安定キー：
# 競輪場×級別。race_time / n_cars を含めない。
_v335bu_key_prefix = (
    f"v335bu_{str(track)}_{str(_v335bu_class_key)}"
)

# 旧v335co～v335grの開催区分依存キーを移行元として保持。
# 現在選択中の開催区分を最優先し、その後ほかの開催区分も探索する。
_v335gs_race_times = [
    str(race_time),
    *[
        _rt for _rt in ("モーニング", "デイ", "ナイター", "ミッドナイト")
        if str(_rt) != str(race_time)
    ],
]

_v335gs_old_key_prefixes = [
    f"v335bu_{str(track)}_{str(_rt)}_{str(_v335bu_class_key)}"
    for _rt in _v335gs_race_times
]

# v335cn以前のn_cars依存キーも移行対象。
_v335gs_legacy_key_prefixes = [
    f"v335bu_{str(track)}_{str(_rt)}_{str(_v335bu_class_key)}_{int(n_cars)}"
    for _rt in _v335gs_race_times
]

def _v335gs_find_old_state_key(_suffix, _shadow=False):
    """
    旧開催区分依存キーを探索する。
    現在の開催区分を最優先し、見つからなければ他開催区分を探す。
    """
    _suffix = str(_suffix)

    for _prefix in _v335gs_old_key_prefixes:
        _key = (
            f"{_prefix}_shadow_{_suffix}"
            if _shadow
            else f"{_prefix}_{_suffix}"
        )
        if _key in st.session_state:
            return _key

    # shadowは旧n_cars依存版では通常使っていないため、
    # 通常widget stateだけlegacy prefixまで探索する。
    if not _shadow:
        for _prefix in _v335gs_legacy_key_prefixes:
            _key = f"{_prefix}_{_suffix}"
            if _key in st.session_state:
                return _key

    return None

def _v335co_migrate_sidebar_state(_suffix):
    """
    開催区分非依存の新キーへ初回だけ移行する。
    旧v335co～v335grの開催区分別キー、
    旧v335cn以前のn_cars依存キーの双方を引き継ぐ。
    """
    _new_key = f"{_v335bu_key_prefix}_{str(_suffix)}"

    if _new_key not in st.session_state:
        _old_key = _v335gs_find_old_state_key(_suffix, _shadow=False)
        if _old_key is not None:
            st.session_state[_new_key] = st.session_state[_old_key]

    return _new_key

# v335gs：
# Streamlitはその実行で描画されなかったwidget keyを後で破棄するため、
# 8・9番車は従来どおりwidgetとは別のshadow keyへ退避する。
# shadow keyも開催区分非依存にし、旧開催区分別shadowから自動移行する。
def _v335cv_shadow_key(_suffix):
    _new_shadow_key = f"{_v335bu_key_prefix}_shadow_{str(_suffix)}"

    if _new_shadow_key not in st.session_state:
        _old_shadow_key = _v335gs_find_old_state_key(_suffix, _shadow=True)
        if _old_shadow_key is not None:
            st.session_state[_new_shadow_key] = st.session_state[_old_shadow_key]

    return _new_shadow_key

def _v335cv_snapshot_car_stats():
    for _car_no in range(1, 10):
        for _field in ("N", "1", "2", "3"):
            _suffix = f"car{int(_car_no)}_{_field}"

            # まず旧キーがあれば新しい開催区分非依存キーへ移行。
            _widget_key = _v335co_migrate_sidebar_state(_suffix)
            _shadow_key = _v335cv_shadow_key(_suffix)

            # 車数変更直後のrerunでは、非表示になる8・9番車の旧widget値も
            # この時点ではsession_stateに残っているため、先に退避する。
            if _widget_key in st.session_state:
                st.session_state[_shadow_key] = st.session_state[_widget_key]

def _v335cv_restore_car_state(_suffix):
    _widget_key = _v335co_migrate_sidebar_state(_suffix)
    _shadow_key = _v335cv_shadow_key(_suffix)

    if _widget_key not in st.session_state and _shadow_key in st.session_state:
        st.session_state[_widget_key] = st.session_state[_shadow_key]

    return _widget_key

_v335cv_snapshot_car_stats()

# 既存の埋込マスタがある条件だけ、初回入力の初期値として利用。
# 今後の会場追加はこのDBへ書かず、サイドバー入力だけで運用できる。
_v335bu_seed_profile = _V335BP_VENUE_PROFILE_DB.get(_v335bu_profile_key, {}) or {}
_v335bu_seed_k = dict(_v335bu_seed_profile.get("kimarite", {}) or {})
_v335bu_seed_cars = dict(_v335bu_seed_profile.get("car_stats", {}) or {})

with st.sidebar.expander("① 決まり手｜1着・2着", expanded=True):
    st.caption("％で入力。1着＝逃・差・捲／2着＝逃・差・捲・マーク")

    _k1, _k2, _k3 = st.columns(3)
    with _k1:
        vk_win_escape = st.number_input(
            "1着 逃%",
            min_value=0.0, max_value=100.0,
            value=float(_v335bu_seed_k.get("win_escape", 0.0) or 0.0),
            step=0.1,
            key=_v335co_migrate_sidebar_state("win_escape"),
        )
    with _k2:
        vk_win_sashi = st.number_input(
            "1着 差%",
            min_value=0.0, max_value=100.0,
            value=float(_v335bu_seed_k.get("win_sashi", 0.0) or 0.0),
            step=0.1,
            key=_v335co_migrate_sidebar_state("win_sashi"),
        )
    with _k3:
        vk_win_makuri = st.number_input(
            "1着 捲%",
            min_value=0.0, max_value=100.0,
            value=float(_v335bu_seed_k.get("win_makuri", 0.0) or 0.0),
            step=0.1,
            key=_v335co_migrate_sidebar_state("win_makuri"),
        )

    _k4, _k5, _k6, _k7 = st.columns(4)
    with _k4:
        vk_sec_escape = st.number_input(
            "2着 逃%",
            min_value=0.0, max_value=100.0,
            value=float(_v335bu_seed_k.get("sec_escape", 0.0) or 0.0),
            step=0.1,
            key=_v335co_migrate_sidebar_state("sec_escape"),
        )
    with _k5:
        vk_sec_sashi = st.number_input(
            "2着 差%",
            min_value=0.0, max_value=100.0,
            value=float(_v335bu_seed_k.get("sec_sashi", 0.0) or 0.0),
            step=0.1,
            key=_v335co_migrate_sidebar_state("sec_sashi"),
        )
    with _k6:
        vk_sec_makuri = st.number_input(
            "2着 捲%",
            min_value=0.0, max_value=100.0,
            value=float(_v335bu_seed_k.get("sec_makuri", 0.0) or 0.0),
            step=0.1,
            key=_v335co_migrate_sidebar_state("sec_makuri"),
        )
    with _k7:
        vk_sec_mark = st.number_input(
            "2着 マ%",
            min_value=0.0, max_value=100.0,
            value=float(_v335bu_seed_k.get("sec_mark", 0.0) or 0.0),
            step=0.1,
            key=_v335co_migrate_sidebar_state("sec_mark"),
        )

    vk_sample_count = st.number_input(
        "決まり手の母数N",
        min_value=0,
        max_value=100000,
        value=int(_v335bu_seed_k.get(
            "sample_count",
            _v335bu_seed_profile.get("N", 0),
        ) or 0),
        step=1,
        key=_v335co_migrate_sidebar_state("kimarite_n"),
    )

VENUE_KIMARITE_STATS = {
    "enabled": True,
    "win_escape": float(vk_win_escape),
    "win_sashi": float(vk_win_sashi),
    "win_makuri": float(vk_win_makuri),
    "sec_escape": float(vk_sec_escape),
    "sec_sashi": float(vk_sec_sashi),
    "sec_makuri": float(vk_sec_makuri),
    "sec_mark": float(vk_sec_mark),
    "sample_count": int(vk_sample_count),
}

with st.sidebar.expander("② 車番別｜N・1着・2着・3着", expanded=True):
    st.caption(
        "各車番について4項目だけ入力。着外・勝率・2連対率・3連対率は自動計算します。"
    )

    _v335bu_car_stats = {}
    _v335bu_complete_cars = 0

    for _car in range(1, int(n_cars) + 1):
        _seed_row = dict(
            _v335bu_seed_cars.get(
                int(_car),
                _v335bu_seed_cars.get(str(int(_car)), {}),
            ) or {}
        )
        _seed_finish = tuple(_seed_row.get("finish", tuple()) or tuple())
        _seed_n = int(_seed_row.get("N", 0) or 0)
        _seed_1 = int(_seed_finish[0]) if len(_seed_finish) >= 1 else 0
        _seed_2 = int(_seed_finish[1]) if len(_seed_finish) >= 2 else 0
        _seed_3 = int(_seed_finish[2]) if len(_seed_finish) >= 3 else 0

        st.caption(f"**{int(_car)}番車**")
        _cN, _c1, _c2, _c3 = st.columns(4)
        with _cN:
            _n = st.number_input(
                f"{int(_car)}番 N",
                min_value=0, max_value=100000,
                value=int(_seed_n),
                step=1,
                key=_v335cv_restore_car_state(f"car{int(_car)}_N"),
            )
        with _c1:
            _h1 = st.number_input(
                f"{int(_car)}番 1着",
                min_value=0, max_value=100000,
                value=int(_seed_1),
                step=1,
                key=_v335cv_restore_car_state(f"car{int(_car)}_1"),
            )
        with _c2:
            _h2 = st.number_input(
                f"{int(_car)}番 2着",
                min_value=0, max_value=100000,
                value=int(_seed_2),
                step=1,
                key=_v335cv_restore_car_state(f"car{int(_car)}_2"),
            )
        with _c3:
            _h3 = st.number_input(
                f"{int(_car)}番 3着",
                min_value=0, max_value=100000,
                value=int(_seed_3),
                step=1,
                key=_v335cv_restore_car_state(f"car{int(_car)}_3"),
            )

        _n = int(_n)
        _h1, _h2, _h3 = int(_h1), int(_h2), int(_h3)
        _sum3 = _h1 + _h2 + _h3

        if _n > 0 and _sum3 > _n:
            st.warning(
                f"{int(_car)}番車：1着+2着+3着={_sum3} が N={_n} を超えています。"
            )

        _out = max(0, _n - _sum3)
        _win_rate = (100.0 * _h1 / _n) if _n > 0 else 0.0
        _quinella_rate = (100.0 * (_h1 + _h2) / _n) if _n > 0 else 0.0
        _trio_rate = (100.0 * _sum3 / _n) if _n > 0 else 0.0

        if _n > 0:
            _v335bu_complete_cars += 1

        _v335bu_car_stats[int(_car)] = {
            "win_rate": float(_win_rate),
            "quinella_rate": float(_quinella_rate),
            "trio_rate": float(_trio_rate),
            "N": int(_n),
            "finish": (int(_h1), int(_h2), int(_h3), int(_out)),
        }

    st.caption(
        f"入力済み：{int(_v335bu_complete_cars)}/{int(n_cars)}車 "
        "（N=0の車は想定的中率計算で中立扱い）"
    )

# サイドバー入力から、現行の想定的中率モデルが読むprofileをその場で構築。
_v335bu_label_class = (
    "A級＋A級チャレンジ"
    if _v335bu_class_key == "A級系"
    else str(_v335bu_class_key)
)
_V335BU_ACTIVE_MANUAL_PROFILE = {
    "_profile_key": tuple(_v335bu_profile_key),
    "label": (
        f"{str(track)}｜{str(race_time)}｜{_v335bu_label_class}｜"
        f"{int(n_cars)}車｜サイドバー入力"
    ),
    "source_note": "v335bu sidebar manual input",
    "N": int(vk_sample_count),
    "kimarite": dict(VENUE_KIMARITE_STATS),
    "car_stats": dict(_v335bu_car_stats),
    # 旧ROI系関数との互換だけ維持。読者向け2車単推奨では使わない。
    "exacta_rows": tuple(),
    "trifecta_rows": tuple(),
}
globals()["_V335BU_ACTIVE_MANUAL_PROFILE"] = _V335BU_ACTIVE_MANUAL_PROFILE

_vk_role_bonus_preview, _vk_rel_preview, _vk_detail_preview = _calc_venue_kimarite_role_bonus_map(
    VENUE_KIMARITE_STATS
)
st.sidebar.caption(
    "決まり手補正："
    f"先頭 {_fmt_signed_pt(_vk_role_bonus_preview.get('head', 0.0))} / "
    f"番手 {_fmt_signed_pt(_vk_role_bonus_preview.get('second', 0.0))} "
    f"｜信頼係数 {_vk_rel_preview:.2f}"
)
st.sidebar.caption(
    "この入力値を軸の1着想定と2車単ヒモ判定に使用します。"
)

globals()["VENUE_KIMARITE_STATS"] = VENUE_KIMARITE_STATS
st.session_state["VENUE_KIMARITE_STATS"] = VENUE_KIMARITE_STATS

# v247: 2車複で先行採用する「軸の同ライン相手」の最低妙味点。# v247: 2車複で先行採用する「軸の同ライン相手」の最低妙味点。
# 固定ルールにはせず、検証しながらサイドバーで変更できるようにする。
with st.sidebar.expander("🎯 2車複｜同ライン妙味基準", expanded=True):
    NIFUKU_SAME_LINE_MYOUMI_MIN = st.number_input(
        "同ライン相手の最低妙味点",
        min_value=0.0,
        max_value=10.0,
        value=float(st.session_state.get("nifuku_same_line_myoumi_min", 7.0)),
        step=0.1,
        format="%.1f",
        key="nifuku_same_line_myoumi_min",
    )
    st.caption(
        "基準以上の同ライン相手を妙味点順で先に採用。"
        "3点未満は他ラインの総合点上位で補完し、基準未満の同ライン相手は復活させません。"
    )

globals()["NIFUKU_SAME_LINE_MYOUMI_MIN"] = float(NIFUKU_SAME_LINE_MYOUMI_MIN)

st.sidebar.caption("開催区分は会場マスタ選択と、風速・風向・降水量の取得時刻に使用します。")
race_day = st.sidebar.date_input("日付（風取得用）", value=date.today())

# 競輪場固定マスタを先に解決する。ドーム場はウィジェット生成前に無風へ固定する。
info_xy = VELODROME_MASTER.get(track) or {}
is_indoor_venue = bool(info_xy.get("indoor", False))

if is_indoor_venue:
    st.session_state.pop("_wind_api_pending", None)
    st.session_state["wind_speed_input"] = 0.0
    st.session_state["wind_speed"] = 0.0
    st.session_state["wind_dir_input"] = "無風"
    st.session_state.pop("wind_api_absolute_deg", None)
    st.session_state.pop("wind_api_relative_deg", None)
    st.session_state.pop("wind_api_time", None)
else:
    # API取得後の値は、次のrerun開始時にウィジェットへ反映する。
    # ウィジェット生成後に同じsession_stateキーを書き換える例外を避けるための処理。
    _pending_wind = st.session_state.pop("_wind_api_pending", None)
    if isinstance(_pending_wind, dict):
        st.session_state["wind_speed_input"] = float(_pending_wind["speed_ms"])
        st.session_state["wind_speed"] = float(_pending_wind["speed_ms"])
        st.session_state["wind_dir_input"] = str(_pending_wind["relative_dir"])
        st.session_state["wind_api_absolute_deg"] = float(_pending_wind["absolute_deg"])
        st.session_state["wind_api_relative_deg"] = float(_pending_wind["relative_deg"])
        st.session_state["wind_api_time"] = str(_pending_wind["time"])

if "wind_dir_input" not in st.session_state:
    st.session_state["wind_dir_input"] = "無風"
if "wind_speed_input" not in st.session_state:
    st.session_state["wind_speed_input"] = float(st.session_state.get("wind_speed", 3.0))

wind_dir = st.sidebar.selectbox(
    "風向（ホームから見た方向）",
    WIND_DIRECTION_OPTIONS,
    key="wind_dir_input",
    disabled=is_indoor_venue,
)
wind_speed = st.sidebar.number_input(
    "風速(m/s)",
    min_value=0.0,
    max_value=60.0,
    step=0.1,
    key="wind_speed_input",
    disabled=is_indoor_venue,
)
st.session_state["wind_speed"] = float(wind_speed)

# 風・現在降水量と、実際の路面乾湿を分離する。
# 「濡れ」を手動指定してもAPI降水量は書き換えないため、雨が止んだ後の濡れ路面を
# 降雨中として会場styleへ二重反映しない。
ROAD_SURFACE_OPTIONS = ["自動判定", "乾燥", "濡れ"]
road_surface_mode = st.sidebar.selectbox(
    "路面状態",
    ROAD_SURFACE_OPTIONS,
    key="road_surface_mode",
    help="自動判定はAPI降水量0.3mm/h以上で濡れ。雨上がり等は実際の路面に合わせて選択してください。",
)
_surface_precip = float(st.session_state.get("precipitation", 0.0) or 0.0)
_api_wet = bool(_surface_precip >= 0.3)
if road_surface_mode == "濡れ":
    _effective_wet = True
elif road_surface_mode == "乾燥":
    _effective_wet = False
else:
    _effective_wet = _api_wet

st.session_state["api_is_wet"] = bool(_api_wet)
st.session_state["is_wet"] = bool(_effective_wet)
st.sidebar.caption(
    f"路面判定：{'濡れ' if _effective_wet else '乾燥'}"
    f"（選択={road_surface_mode}／API降水={_surface_precip:.1f}mm/h）"
)

with st.sidebar.expander("🌀 風速＋風向をAPIで自動取得（Open-Meteo）", expanded=False):
    flash = st.session_state.pop("_wind_api_flash", None)
    if flash:
        st.success(str(flash))

    st.caption("基準時刻：モ=8時 / デ=11時 / ナ=18時 / ミ=22時（JST）")
    st.caption("風向は『風が吹いてくる方位』を、ホーム側から見た上下左右へ変換します。")

    home_azimuth = info_xy.get("home_azimuth")

    if is_indoor_venue:
        st.info(f"{track}はドーム場のため、風向『無風』・風速0.0m/sで固定します。外気APIの風は評価へ入れません。")
    elif track == "手入力":
        st.info("手入力では固定方位と座標を使用しません。風速・風向を上の入力欄へ直接入力してください。")
    else:
        if home_azimuth is not None:
            st.info(
                f"固定ホーム正面方位：{float(home_azimuth):.1f}° "
                f"（{absolute_wind_compass_label(home_azimuth)}向き・コード内固定マスタ／"
                f"監査日{VELODROME_MASTER_REVISION}）"
            )
            st.caption(
                f"天候取得座標：{float(info_xy['lat']):.6f}, "
                f"{float(info_xy['lon']):.6f}"
            )

        coords_ready = info_xy.get("lat") is not None and info_xy.get("lon") is not None
        direction_ready = home_azimuth is not None
        api_disabled = not coords_ready or not direction_ready

        if not coords_ready:
            st.error(f"{track}の緯度・経度が未登録です。")
        if not direction_ready:
            st.error(f"{track}の固定ホーム正面方位が未登録です。API風向は反映しません。")

        if st.button(
            "APIで取得→風速＋風向に反映",
            use_container_width=True,
            disabled=api_disabled,
        ):
            try:
                target = build_openmeteo_target_dt(race_day, race_time)
                data = fetch_openmeteo_hour(info_xy["lat"], info_xy["lon"], target)
                relative_dir, relative_deg = wind_from_degree_to_home_direction(
                    data["deg"], home_azimuth
                )

                precip = float(data.get("precipitation", 0.0) or 0.0)
                weather_code = data.get("weather_code", None)
                speed_ms = round(float(data["speed_ms"]), 2)

                st.session_state["precipitation"] = precip
                st.session_state["weather_code"] = weather_code
                st.session_state["api_is_wet"] = bool(precip >= 0.3)
                st.session_state["_wind_api_pending"] = {
                    "speed_ms": speed_ms,
                    "relative_dir": relative_dir,
                    "absolute_deg": float(data["deg"]),
                    "relative_deg": float(relative_deg),
                    "time": data["time"].isoformat(),
                }
                st.session_state["_wind_api_flash"] = (
                    f"{track} {data['time']:%Y-%m-%d %H:%M}｜"
                    f"風速 {speed_ms:.1f}m/s｜"
                    f"絶対風向 {data['deg']:.0f}°（{absolute_wind_compass_label(data['deg'])}）→ "
                    f"ホーム基準『{relative_dir}』｜降水 {precip:.1f}mm/h｜"
                    f"時刻差 {data['diff_min']:.0f}分"
                )
                st.rerun()
            except Exception as exc:
                st.error(f"取得に失敗：{exc}")


straight_length = st.sidebar.number_input("みなし直線(m)", 30.0, 80.0, float(info["straight_length"]), 0.1)
bank_angle      = st.sidebar.number_input("バンク角(°)", 20.0, 45.0, float(info["bank_angle"]), 0.1)
bank_length     = st.sidebar.number_input("周長(m)", 300.0, 500.0, float(info["bank_length"]), 0.1)
st.session_state["bank_length"] = float(bank_length)

base_laps = st.sidebar.number_input("周回（通常4）", 1, 10, 4, 1)

# v291：出走数に応じて通常開催の日程を自動切替する。
# 7車以下は通常3日制、8～9車は長期開催用の5日制として扱う。
if int(n_cars) <= 7:
    schedule_total_days = 3
    day_options = ["初日", "2日目", "3日目（最終日）"]
    day_index_map = {
        "初日": 1,
        "2日目": 2,
        "3日目（最終日）": 3,
    }
    day_stage_map = {
        "初日": "初日",
        "2日目": "2日目",
        "3日目（最終日）": "最終日",
    }
else:
    schedule_total_days = 5
    day_options = ["初日", "2日目", "3日目", "4日目", "5日目（最終日）"]
    day_index_map = {
        "初日": 1,
        "2日目": 2,
        "3日目": 3,
        "4日目": 4,
        "5日目（最終日）": 5,
    }
    day_stage_map = {
        "初日": "初日",
        "2日目": "2日目",
        "3日目": "3日目",
        "4日目": "4日目",
        "5日目（最終日）": "最終日",
    }

# v335cu：出走数を切り替えても開催日の「実日数」を保持する。
# 7車以下と8～9車では3日目の表示名が異なるため、
# 表示文字列ではなく 1～5 の日数で引き継ぐ。
# 例：7車「3日目（最終日）」→8車「3日目」、
#     8車「3日目」→7車「3日目（最終日）」。
# 7車以下へ切替時に4・5日目だった場合だけ、存在する最大の3日目へ丸める。
_day_widget_key = "velobi_day_label"

def _v335cu_day_number(_label):
    _s = str(_label or "")
    if _s.startswith("5日目"):
        return 5
    if _s.startswith("4日目"):
        return 4
    if _s.startswith("3日目"):
        return 3
    if _s.startswith("2日目"):
        return 2
    return 1

_prev_day_label = st.session_state.get(_day_widget_key, None)
_prev_day_no = _v335cu_day_number(_prev_day_label)

# 現在の出走数で存在する範囲へだけ丸める。
_target_day_no = min(int(_prev_day_no), int(schedule_total_days))

_day_label_by_no = {
    int(day_index_map[_label]): str(_label)
    for _label in day_options
}
_target_day_label = _day_label_by_no.get(int(_target_day_no), str(day_options[0]))

# options変更でStreamlitが初日に戻す前に、有効な同日ラベルへ置換する。
if st.session_state.get(_day_widget_key) != _target_day_label:
    st.session_state[_day_widget_key] = _target_day_label

day_label = st.sidebar.selectbox(
    "開催日",
    day_options,
    index=day_options.index(_target_day_label),
    key=_day_widget_key,
)
day_index = int(day_index_map[day_label])
day_stage = str(day_stage_map[day_label])

# v335al：開催日に関係なく、バンク形状で追加券種を判定する。
# 2車単は三連複TOP5再順位の1-234・3点を全レース共通で使う。
if _v335ac_mode_info.get("valid", False):
    _v335ac_hits = list(_v335ac_mode_info.get("hits", tuple()) or tuple())
    _v335ac_hit_count = int(_v335ac_mode_info.get("hit_count", 0) or 0)
    if _v335ac_hit_count >= 2:
        st.sidebar.success(f"{'＋'.join(_v335ac_hits)}　{_v335ac_hit_count}該当により3連単")
    elif _v335ac_hit_count == 1:
        st.sidebar.info(f"{_v335ac_hits[0]}のみ該当　三連複")
    else:
        st.sidebar.info("該当なし　三連複")
    st.sidebar.caption(
        f"判定値：{float(_v335ac_mode_info['bank_length']):.0f}m／"
        f"みなし{float(_v335ac_mode_info['straight']):.1f}m／"
        f"角{float(_v335ac_mode_info['angle']):.1f}°"
    )
else:
    st.sidebar.warning("バンク形状データ不足｜券種判定不可")

if int(n_cars) <= 7:
    st.sidebar.caption("7車以下：3日目を最終日補正として処理")
else:
    st.sidebar.caption("8～9車：5日目を最終日補正として処理")

# 経過日数は実際の日数、係数はday_stage（初日／中日／最終日）で評価する。
eff_laps = int(base_laps) + int(day_index)

# v335bp：級別は会場マスタ判定のためサイドバー上部で選択済み。

is_girls_like = race_class in ("ガールズ", "アドバンス")

# === 会場styleを「得意会場平均」を基準に再定義
zL, zTH, dC = venue_z_terms(straight_length, bank_angle, bank_length)
style_raw = venue_mix(zL, zTH, dC)

# 天候による自動バイアス補正
precip = float(st.session_state.get("precipitation", 0.0) or 0.0)

if precip >= 5.0:
    weather_override = 0.6
elif precip >= 2.0:
    weather_override = 0.4
elif precip >= 0.3:
    weather_override = 0.2
else:
    weather_override = 0.0

# v292：主観入力となる手動会場バイアスは使用しない。
# 当日の会場style補正は、API降水量から作る天候自動補正だけを反映する。
override = clamp(weather_override, -2.0, 2.0)

st.sidebar.caption(
    f"天候自動補正：{weather_override:+.1f}（手動会場バイアスなし）"
)

style = clamp(style_raw + 0.25 * override, -1.0, +1.0)



CLASS_FACTORS = {
    "Ｓ級":           {"spread":1.00, "line":1.00},
    "Ａ級":           {"spread":0.90, "line":0.85},
    "Ａ級チャレンジ": {"spread":0.80, "line":0.70},
    "ガールズ":       {"spread":0.85, "line":1.00},
    "アドバンス":     {"spread":0.85, "line":1.00},
}
cf = CLASS_FACTORS[race_class]

DAY_FACTOR = {
    "初日": 1.00,
    "2日目": 1.00,
    "3日目": 0.99,
    "4日目": 0.98,
    "最終日": 0.96,
}
# 7車以下の3日目、8～9車の5日目はday_stage="最終日"となり最大補正を使う。
day_factor = DAY_FACTOR[day_stage]

cap_base = clamp(0.06 + 0.02*style, 0.04, 0.08)
line_factor_eff = cf["line"] * day_factor
cap_SB_eff = cap_base * day_factor
# v293: 開催区分は天候取得時刻の指定だけに使用する。
# モーニング／デイ／ナイター／ミッドナイトで評価係数は変えない。

# ===== 日程・級別・頭数で“周回疲労の効き”を薄くシフト（出力には出さない） =====
DAY_SHIFT = {
    "初日": -0.5,
    "2日目": 0.0,
    "3日目": +0.2,
    "4日目": +0.4,
    "最終日": +0.8,
}
CLASS_SHIFT = {
    "Ｓ級": 0.0,
    "Ａ級": +0.10,
    "Ａ級チャレンジ": +0.20,
    "ガールズ": -0.10,
    "アドバンス": -0.10,
}
HEADCOUNT_SHIFT = {5: -0.20, 6: -0.10, 7: -0.05, 8: 0.0, 9: +0.10}

def fatigue_extra(
    eff_laps: int,
    day_stage: str,
    n_cars: int,
    race_class: str,
    day_index: int | None = None,
    schedule_total_days: int | None = None,
) -> float:
    """
    v291：実経過日数で疲労を作りつつ、開催途中で3.0へ早期到達しないよう
    開催進行に応じた上限を掛ける。最終日は必ず上限3.0。
    """
    d = float(DAY_SHIFT.get(day_stage, 0.0))
    c = float(CLASS_SHIFT.get(race_class, 0.0))
    h = float(HEADCOUNT_SHIFT.get(int(n_cars), 0.0))
    raw = max(0.0, (float(eff_laps) - 2.0) + d + c + h)

    try:
        idx = max(1, int(day_index if day_index is not None else 1))
        total = max(2, int(schedule_total_days if schedule_total_days is not None else 3))
        progress = clamp((idx - 1) / (total - 1), 0.0, 1.0)
    except Exception:
        progress = 1.0 if str(day_stage) == "最終日" else 0.0

    # 初日上限2.60から最終日3.00へ緩やかに上げる。
    stage_cap = 2.60 + 0.40 * float(progress)
    if str(day_stage) == "最終日":
        stage_cap = 3.00

    return float(clamp(raw, 0.0, stage_cap))

# === PATCH-L200:（以下そのまま） ==========================================
# ...（あなたの last200_bonus 以降は変更なし）

fatigue_value = fatigue_extra(
    eff_laps, day_stage, n_cars, race_class, day_index, schedule_total_days
)

globals()["fatigue_value"] = float(fatigue_value)
globals()["fatigue_extra_value"] = float(fatigue_value)

# sidebarの直後あたり（straight_length/style/wind_speedが確定した後）
globals()["straight_length"] = float(straight_length)
globals()["bank_length"]     = float(bank_length)
globals()["bank_angle"]      = float(bank_angle)
globals()["style"]           = float(style)
globals()["wind_speed"]      = float(wind_speed)
globals()["wind_dir"]        = str(wind_dir)
globals()["eff_wind_speed"]  = float(wind_speed)
globals()["eff_wind_dir"]    = str(wind_dir)
globals()["race_class"]      = str(race_class)
globals()["n_cars"]          = int(n_cars)
globals()["day_label"] = str(day_label)
globals()["day_stage"] = str(day_stage)
globals()["day_index"] = int(day_index)
globals()["schedule_total_days"] = int(schedule_total_days)
globals()["eff_laps"]  = int(eff_laps)
    


# ==============================
# メイン：入力
# ==============================
st.title("⭐ ヴェロビ（級別×日程ダイナミクス / 5〜9車・買い目付き：統合版）⭐")
st.caption(f"風補正モード: {WIND_MODE}固定（屋外は風速＋ホーム基準風向を常時反映／前橋・小倉はドーム無風固定）")

st.subheader("v335dc（ヒモ・ライン縦関係復元版）")
if "race_no_main" not in st.session_state:
    st.session_state["race_no_main"] = 1
c1, c2, c3 = st.columns([6,2,2])
with c1:
    race_no_input = st.number_input("R", min_value=1, max_value=12, step=1,
                                    value=int(st.session_state["race_no_main"]),
                                    key="race_no_input")
with c2:
    prev_clicked = st.button("◀ 前のR", use_container_width=True)
with c3:
    next_clicked = st.button("次のR ▶", use_container_width=True)
if prev_clicked:
    st.session_state["race_no_main"] = max(1, int(race_no_input) - 1); st.rerun()
elif next_clicked:
    st.session_state["race_no_main"] = min(12, int(race_no_input) + 1); st.rerun()
else:
    st.session_state["race_no_main"] = int(race_no_input)
race_no = int(st.session_state["race_no_main"])

# ==============================
# メイン入力：通常入力 → 反映ボタンで計算用データを固定
# ※スコア計算ロジックは元コードから変更しない
# ==============================

# ライン構成（最大7：単騎も1ライン）
line_inputs_live = [
    st.text_input("ライン1（例：123）", key="line_1", max_chars=9),
    st.text_input("ライン2（例：456）", key="line_2", max_chars=9),
    st.text_input("ライン3（例：789）", key="line_3", max_chars=9),
    st.text_input("ライン4（任意）", key="line_4", max_chars=9),
    st.text_input("ライン5（任意）", key="line_5", max_chars=9),
    st.text_input("ライン6（任意）", key="line_6", max_chars=9),
    st.text_input("ライン7（任意）", key="line_7", max_chars=9),
    st.text_input("ライン8（任意）", key="line_8", max_chars=9),
    st.text_input("ライン9（任意）", key="line_9", max_chars=9),
]
n_cars = int(n_cars)
lines_live = [extract_car_list(x, n_cars) for x in line_inputs_live if str(x).strip()]
line_def_live, car_to_group_live = build_line_maps(lines_live)
active_cars_live = sorted({c for lst in lines_live for c in lst}) if lines_live else list(range(1, n_cars+1))

# v179：単騎ラインも含めた認識確認
if lines_live:
    st.caption(
        f"ライン認識：{_format_lines_for_check(lines_live)} "
        f"｜入力済み車番：{''.join(str(x) for x in active_cars_live)} "
        f"（{len(active_cars_live)}/{int(n_cars)}車）"
    )

# 5〜9車対応：ライン入力漏れチェック（単騎も1車としてカウント）
if len(active_cars_live) != int(n_cars):
    st.warning(
        f"出走数{n_cars}に対して、ライン入力済みは{len(active_cars_live)}車です。"
        " ライン入力漏れを確認してください。"
    )

# -----------------------------------------
# 市場印入力（計算反映前）
# ※全体妙味と加重妙味評価に使うため、反映ボタンより前に置く
# ※出走表を見たまま入力できるように「車番ごとに印を選ぶ」形式にする
# ※内部では従来通り market_honmei_raw / market_taikou_raw / market_tan_raw / market_batsu_raw に変換する
# -----------------------------------------
st.caption("市場印入力（計算反映前）")
st.caption("各車番ごとに外部印を選択してください（未選択は —）。")

_market_mark_options_live = ["—", "◎", "〇", "△", "×"]

# 旧UIで選んでいた値が残っている場合は、初期表示に引き継ぐ
_old_mark_by_car_live = {}
_old_pairs_live = [
    ("◎", st.session_state.get(f"market_honmei_car_r{race_no}", "—")),
    ("〇", st.session_state.get(f"market_taikou_car_r{race_no}", "—")),
    ("△", st.session_state.get(f"market_tan_car_r{race_no}", "—")),
    ("×", st.session_state.get(f"market_batsu_car_r{race_no}", "—")),
]
for _mk, _car in _old_pairs_live:
    if str(_car) != "—":
        _old_mark_by_car_live[str(_car)] = _mk

market_mark_by_car_live = {}

# 1行目：見出し
_header_cols = st.columns([0.9, 1, 1, 1, 1, 1])
_header_cols[0].markdown("**車番**")
for _i, _label in enumerate(_market_mark_options_live, start=1):
    _header_cols[_i].markdown(f"**{_label}**")

# 車番ごとに印を選択
for no in sorted(active_cars_live):
    no_str = str(no)
    default_mark = _old_mark_by_car_live.get(no_str, "—")
    default_idx = _market_mark_options_live.index(default_mark) if default_mark in _market_mark_options_live else 0

    row_cols = st.columns([0.9, 5])
    row_cols[0].markdown(f"**{no}番**")
    with row_cols[1]:
        market_mark_by_car_live[no] = st.radio(
            f"{no}番の市場印",
            _market_mark_options_live,
            index=default_idx,
            horizontal=True,
            key=f"market_mark_by_car_r{race_no}_{no}",
            label_visibility="collapsed",
        )

# 車番→印を、従来形式（印→車番）へ変換
_mark_to_cars_live = {"◎": [], "〇": [], "△": [], "×": []}
for no in sorted(active_cars_live):
    mk = market_mark_by_car_live.get(no, "—")
    if mk in _mark_to_cars_live:
        _mark_to_cars_live[mk].append(str(no))

_duplicate_marks_live = [mk for mk, cars in _mark_to_cars_live.items() if len(cars) >= 2]
if _duplicate_marks_live:
    st.warning(
        "同じ印が複数の車番に入っています。"
        "各印は1車だけにしてください。計算上は車番昇順で先頭の車を採用します。"
    )

market_honmei_raw_live = _mark_to_cars_live["◎"][0] if _mark_to_cars_live["◎"] else "—"
market_taikou_raw_live = _mark_to_cars_live["〇"][0] if _mark_to_cars_live["〇"] else "—"
market_tan_raw_live    = _mark_to_cars_live["△"][0] if _mark_to_cars_live["△"] else "—"
market_batsu_raw_live  = _mark_to_cars_live["×"][0] if _mark_to_cars_live["×"] else "—"

_market_selected_live = [
    ("◎", market_honmei_raw_live),
    ("〇", market_taikou_raw_live),
    ("△", market_tan_raw_live),
    ("×", market_batsu_raw_live),
]
_market_summary_live = "　".join(
    f"{mk}{car}" for mk, car in _market_selected_live if str(car) != "—"
)
st.caption(f"入力印：{_market_summary_live if _market_summary_live else 'なし'}")

# ←←← ここに入れる
def input_float_text(label: str, key: str, placeholder: str = ""):
    s = st.text_input(label, value=st.session_state.get(key, ""), key=key, placeholder=placeholder)
    ss = unicodedata.normalize("NFKC", str(s)).replace(",", "").strip()
    if ss == "":
        return None
    if not re.fullmatch(r"[+-]?\d+(\.\d+)?", ss):
        st.warning(f"{label} は数値で入力してください（入力値: {s}）")
        return None
    return float(ss)

# →→→ ここまで

st.subheader("個人データ（直近4か月：回数）")
cols = st.columns(len(active_cars_live))
ratings_live, S_live, H_live, B_live = {}, {}, {}, {}

k_esc_live, k_mak_live, k_sashi_live, k_mark_live = {}, {}, {}, {}
x1_live, x2_live, x3_live, x_out_live = {}, {}, {}, {}

for i, no in enumerate(active_cars_live):
    with cols[i]:
        st.markdown(f"**{no}番**")
        ratings_live[no] = input_float_text("得点（空欄可）", key=f"pt_{no}", placeholder="例: 55.0")
        S_live[no] = st.number_input("S", 0, 99, 0, key=f"s_{no}")
        H_live[no] = st.number_input("H", 0, 99, 0, key=f"h_{no}")
        B_live[no] = st.number_input("B", 0, 99, 0, key=f"b_{no}")
        k_esc_live[no]   = st.number_input("逃", 0, 99, 0, key=f"ke_{no}")
        k_mak_live[no]   = st.number_input("捲", 0, 99, 0, key=f"km_{no}")
        k_sashi_live[no] = st.number_input("差", 0, 99, 0, key=f"ks_{no}")
        k_mark_live[no]  = st.number_input("マ", 0, 99, 0, key=f"kk_{no}")
        x1_live[no]  = st.number_input("1着", 0, 99, 0, key=f"x1_{no}")
        x2_live[no]  = st.number_input("2着", 0, 99, 0, key=f"x2_{no}")
        x3_live[no]  = st.number_input("3着", 0, 99, 0, key=f"x3_{no}")
        x_out_live[no]= st.number_input("着外", 0, 99, 0, key=f"xo_{no}")

# =====================================================
# コメントチェック表
#   前検コメントを見て手動チェック
#   自力：自力 / 自力基本 / 自分で 等
#   自力自在：自力自在 / 何でもやる / 前々自力 等
#   自在：自在 / 流れで / 位置取り 等
#   前へ：前へ / 前受け / 前々へ 等（最終ホーム想定ラインの位置決めだけに反映）
#   番手：○○君 / ○○へ / 任せる / 近畿勢 等
#   単騎：一人で / 単騎で / 決めず 等（ライン入力上の単騎とは別のコメント補助）
#   補充出走：追加あっせん・補充（所属ライン／単騎の2車換算勢力だけを軽く減額）
#   競り：競り対象の車番にチェックし、競り相手を選択
#   後位信頼：3番手以降の明確追走/地区まとめ/流動を手動評価
# =====================================================
st.subheader("コメントチェック")
st.caption("前へ＝最終ホーム想定+0.75（同一ライン1回）／補充出走＝ライン2車換算勢力×0.98（同一ライン1回）")

jiryoku_comment_live = {}
jiryoku_jizai_comment_live = {}
jizai_comment_live = {}
target_comment_live = {}
single_comment_live = {}
front_comment_live = {}
supplement_comment_live = {}
seri_comment_live = {}
seri_target_live = {}
line_follow_trust_live = {}

comment_cols = st.columns(len(active_cars_live))

for i, no in enumerate(active_cars_live):
    no = int(no)
    with comment_cols[i]:
        st.markdown(f"**{no}番**")

        jiryoku_comment_live[no] = st.checkbox(
            "自力",
            value=False,
            key=f"jiryoku_comment_r{race_no}_{no}"
        )

        jiryoku_jizai_comment_live[no] = st.checkbox(
            "自力自在",
            value=False,
            key=f"jiryoku_jizai_comment_r{race_no}_{no}"
        )

        jizai_comment_live[no] = st.checkbox(
            "自在",
            value=False,
            key=f"jizai_comment_r{race_no}_{no}"
        )

        front_comment_live[no] = st.checkbox(
            "前へ",
            value=False,
            key=f"front_comment_r{race_no}_{no}"
        )

        target_comment_live[no] = st.checkbox(
            "番手",
            value=False,
            key=f"target_comment_r{race_no}_{no}"
        )

        single_comment_live[no] = st.checkbox(
            "単騎",
            value=False,
            key=f"single_comment_r{race_no}_{no}"
        )

        supplement_comment_live[no] = st.checkbox(
            "補充出走",
            value=False,
            key=f"supplement_comment_r{race_no}_{no}"
        )

        seri_comment_live[no] = st.checkbox(
            "競り",
            value=False,
            key=f"seri_comment_r{race_no}_{no}"
        )

        _seri_target_options = ["—"] + [int(x) for x in active_cars_live if int(x) != int(no)]
        _seri_target_sel = st.selectbox(
            "競り相手",
            options=_seri_target_options,
            index=0,
            key=f"seri_target_r{race_no}_{no}"
        )
        seri_target_live[no] = None if _seri_target_sel == "—" else int(_seri_target_sel)

        # v125: 後位信頼はselectboxではなくチェックボックス式。
        # 単騎コメントは後位信頼ではなく、上の「単騎」チェックで独立管理する。
        # 複数チェック時は、リスクが強い順に 流動 > 地区まとめ > 明確追走 で採用する。
        _old_line_follow_key = f"line_follow_trust_r{race_no}_{no}"
        _old_line_follow_val = str(st.session_state.get(_old_line_follow_key, "通常") or "通常")

        st.caption("後位信頼")
        _lft_clear = st.checkbox(
            "明確",
            value=(_old_line_follow_val == "明確追走"),
            key=f"line_follow_clear_r{race_no}_{no}"
        )
        _lft_district = st.checkbox(
            "地区",
            value=(_old_line_follow_val == "地区まとめ"),
            key=f"line_follow_district_r{race_no}_{no}"
        )
        _lft_flow = st.checkbox(
            "流動",
            value=(_old_line_follow_val == "流動"),
            key=f"line_follow_flow_r{race_no}_{no}"
        )

        _lft_checked_count = sum([
            bool(_lft_clear),
            bool(_lft_district),
            bool(_lft_flow),
        ])
        if _lft_checked_count >= 2:
            st.caption("※複数時は強リスク側を採用")

        if _lft_flow:
            line_follow_trust_live[no] = "流動"
        elif _lft_district:
            line_follow_trust_live[no] = "地区まとめ"
        elif _lft_clear:
            line_follow_trust_live[no] = "明確追走"
        else:
            line_follow_trust_live[no] = "通常"

st.markdown("---")

# v335lj: 予想に使う環境条件を入力確定と同時に保存・監査する。
# 旧実装では race_snapshot に選手データだけが入り、風・降水量・開催日・会場条件は
# snapshot 外の UI 値から計算されるため、同一レースの再表示でも条件が変わり得た。
import json as _v335lj_json
import hashlib as _v335lj_hashlib

_v335lj_environment = {
    "track": str(track),
    "race_day": str(race_day),
    "race_no": int(race_no),
    "n_cars": int(n_cars),
    "race_class": str(race_class),
    "day_label": str(day_label),
    "day_stage": str(day_stage),
    "day_index": int(day_index),
    "schedule_total_days": int(schedule_total_days),
    "bank_length": float(bank_length),
    "straight_length": float(straight_length),
    "bank_angle": float(bank_angle),
    "wind_dir": str(wind_dir),
    "wind_speed": float(wind_speed),
    "precipitation": float(precip),
    "weather_override": float(weather_override),
    "style": float(style),
    "eff_laps": int(eff_laps),
}

def _v335lj_dump(_data):
    return _v335lj_json.dumps(_data, ensure_ascii=False, sort_keys=True, default=str,
                             separators=(",", ":"))

def _v335lj_digest(_data):
    return _v335lj_hashlib.sha256(_v335lj_dump(_data).encode("utf-8")).hexdigest()

apply_input = st.button(
    "入力を反映して計算する",
    type="primary",
    use_container_width=True,
    key="apply_input_main"
)

# v335ka: 開催場・日付・R・出走数が異なる確定結果は再利用しない。
# 旧スナップショットは削除せず保持し、誤表示のみ防止する。
_v335ka_race_identity = (str(track), str(race_day), int(race_no), int(n_cars))
if apply_input:
    st.session_state["race_snapshot"] = {
        "_race_identity": _v335ka_race_identity,
        "line_inputs": list(line_inputs_live),
        "lines": [list(x) for x in lines_live],
        "line_def": {g: list(mem) for g, mem in line_def_live.items()},
        "car_to_group": dict(car_to_group_live),
        "active_cars": list(active_cars_live),

        "market_honmei_raw": market_honmei_raw_live,
        "market_taikou_raw": market_taikou_raw_live,
        "market_tan_raw": market_tan_raw_live,
        "market_batsu_raw": market_batsu_raw_live,
        # v20: 車番ごとの外部印をそのまま保存する。
        # ここを保存しないと、後段で印→車番の圧縮値から復元するため、
        # 表示上の車番と印がズレる原因になる。
        "market_mark_by_car": {int(k): str(v) for k, v in market_mark_by_car_live.items()},

        "ratings": dict(ratings_live),
        "S": dict(S_live),
        "H": dict(H_live),
        "B": dict(B_live),

        "k_esc": dict(k_esc_live),
        "k_mak": dict(k_mak_live),
        "k_sashi": dict(k_sashi_live),
        "k_mark": dict(k_mark_live),

        "x1": dict(x1_live),
        "x2": dict(x2_live),
        "x3": dict(x3_live),
        "x_out": dict(x_out_live),

        "jiryoku_comment": dict(jiryoku_comment_live),
        "jiryoku_jizai_comment": dict(jiryoku_jizai_comment_live),
        "jizai_comment": dict(jizai_comment_live),
        "target_comment": dict(target_comment_live),
        "single_comment": dict(single_comment_live),
        "front_comment": dict(front_comment_live),
        "supplement_comment": dict(supplement_comment_live),
        "seri_comment": dict(seri_comment_live),
        "seri_target": dict(seri_target_live),
        "line_follow_trust": dict(line_follow_trust_live),
    }

if apply_input:
    st.session_state["race_snapshot"]["_v335lj_environment"] = dict(_v335lj_environment)
    st.session_state["race_snapshot"]["_v335lj_version"] = "v335lj"

snapshot = st.session_state.get("race_snapshot")
if snapshot is not None and tuple(snapshot.get("_race_identity", ())) != _v335ka_race_identity:
    # 別レースの確定結果を表示せず、次の計算を促す通常の待機状態にする。
    # 保存済みの前回スナップショットは削除しない。
    st.info("レースの選択が変わりました。入力内容を確認し、『入力を反映して計算する』を押してください。")
    st.stop()

if snapshot is None:
    st.info("入力後、『入力を反映して計算する』を押すと本計算します。")
    st.stop()

# 環境条件は過去の race_snapshot に含まれていなかった。
# 未監査の既存保存状態を予想へ黙って流用せず、再反映を要求する。
_v335lj_locked_environment = snapshot.get("_v335lj_environment")
if _v335lj_locked_environment is None:
    st.error("このレースの保存入力には天候・風・開催日などの計算条件が記録されていません。"
             "『入力を反映して計算する』を押して条件を確定してください。")
    st.stop()
_v335lj_env_diff = {
    _key: {"確定時": _v335lj_locked_environment.get(_key), "現在": _v335lj_environment.get(_key)}
    for _key in _v335lj_environment
    if _v335lj_locked_environment.get(_key) != _v335lj_environment.get(_key)
}
if _v335lj_env_diff:
    st.error("入力確定後に予想条件が変化しています。前回計算の値を混ぜて再計算しないため停止しました。"
             "以下を確認し、必要なら『入力を反映して計算する』を押してください。")
    st.json(_v335lj_env_diff)
    st.stop()
_v335lj_audit = {
    "version": "v335lj",
    "environment": _v335lj_locked_environment,
    "race_snapshot": {k: v for k, v in snapshot.items() if not str(k).startswith("_v335lj")},
}
_v335lj_audit_hash = _v335lj_digest(_v335lj_audit)
st.caption("計算条件照合ID (SHA-256): " + _v335lj_audit_hash[:20])
st.download_button(
    "このレースの計算条件を保存（監査JSON）",
    data=_v335lj_json.dumps(_v335lj_audit, ensure_ascii=False, indent=2, sort_keys=True, default=str),
    file_name=f"velobi_audit_{str(track)}_{str(race_day)}_{int(race_no)}R.json",
    mime="application/json",
    key="v335lj_audit_download",
)

# ==============================
# ここから下は、反映済みデータだけで計算する
# ==============================

line_inputs = snapshot["line_inputs"]
lines = snapshot["lines"]
line_def = snapshot["line_def"]
car_to_group = snapshot["car_to_group"]
active_cars = snapshot["active_cars"]

ratings = snapshot["ratings"]
S = snapshot["S"]
H = snapshot["H"]
B = snapshot["B"]

k_esc = snapshot["k_esc"]
k_mak = snapshot["k_mak"]
k_sashi = snapshot["k_sashi"]
k_mark = snapshot["k_mark"]

x1 = snapshot["x1"]
x2 = snapshot["x2"]
x3 = snapshot["x3"]
x_out = snapshot["x_out"]

jiryoku_comment = snapshot.get("jiryoku_comment", {})
jiryoku_jizai_comment = snapshot.get("jiryoku_jizai_comment", {})
jizai_comment = snapshot.get("jizai_comment", {})
target_comment = snapshot.get("target_comment", {})
single_comment = snapshot.get("single_comment", {})
front_comment = snapshot.get("front_comment", {})
supplement_comment = snapshot.get("supplement_comment", {})
seri_comment = snapshot.get("seri_comment", {})
seri_target = snapshot.get("seri_target", {})
line_follow_trust = snapshot.get("line_follow_trust", {})

globals()["jiryoku_comment"] = jiryoku_comment
globals()["jiryoku_jizai_comment"] = jiryoku_jizai_comment
globals()["jizai_comment"] = jizai_comment
globals()["target_comment"] = target_comment
globals()["single_comment"] = single_comment
globals()["front_comment"] = front_comment
globals()["supplement_comment"] = supplement_comment
globals()["seri_comment"] = seri_comment
globals()["seri_target"] = seri_target
globals()["line_follow_trust"] = line_follow_trust

st.caption(
    "反映済みデータで計算中："
    f"車番={active_cars} ／ "
    f"ライン={'　'.join(''.join(map(str, ln)) for ln in lines) if lines else 'なし'}"
)

# 反映済みデータの整合チェック
if len(active_cars) != int(n_cars):
    st.error(
        f"出走数{n_cars}に対して、反映済みラインは{len(active_cars)}車です。"
        f" 反映済み車番: {active_cars}"
    )
    st.stop()

dup_check = []
for lst in lines:
    dup_check.extend(lst)

dups = sorted([x for x in set(dup_check) if dup_check.count(x) >= 2])

if dups:
    st.error(f"同じ車番が複数ラインに入っています: {dups}")
    st.stop()

ratings_val = {no: (float(ratings[no]) if ratings[no] is not None else 55.0) for no in active_cars}

# =====================================================
# 混戦度判定：競走得点1位と2位の差
# ※ active_cars / ratings_val が確定した後で実行する
# =====================================================
race_compact = calc_race_compactness(ratings_val, active_cars)
race_compact_label = race_compact.get("label", "未判定")
race_compact_gap = race_compact.get("top_gap", None)

globals()["race_compact_label"] = race_compact_label
globals()["race_compact_gap"] = race_compact_gap
globals()["race_compact"] = race_compact

# v297：想定隊列はS＋車番から独自生成する。H主導ラインは別計算で維持する。
home_line_scores = calc_velobi_queue_scores(line_def, S, active_cars)
home_line_order = make_velobi_queue_order(line_def, S, active_cars)
home_line_text = format_home_line_order(line_def, home_line_order)
velobi_queue_position_bonus = calc_velobi_queue_position_bonus(line_def, home_line_order, active_cars)
globals()["velobi_queue_position_bonus"] = dict(velobi_queue_position_bonus)

home_top_gid = home_line_order[0] if home_line_order else None
home_second_gid = home_line_order[1] if len(home_line_order) >= 2 else None
globals()["home_top_gid"] = home_top_gid
globals()["home_second_gid"] = home_second_gid

# H主導ライン判定（独自想定隊列とは分離）
# Hスコアが低すぎる場合は「主導なし」とする
home_lead_scores = calc_home_line_scores(line_def, H, B, active_cars)
home_lead_order = make_home_line_order(line_def, H, B, active_cars)
home_lead_gid = home_lead_order[0] if home_lead_order else None
home_top_score = float(home_lead_scores.get(home_lead_gid, 0.0)) if home_lead_gid is not None else 0.0

if home_lead_gid is not None and home_top_score >= 1.0:
    home_top_line = format_home_line_order(line_def, [home_lead_gid])
else:
    home_lead_gid = None
    home_top_line = "主導なし"

globals()["home_lead_gid"] = home_lead_gid



# 1～3着・着外を一つの確率分布として扱うクラス別事前分布。
# 各行は必ず合計1.0。styleは1着と着外の間だけを同量移動させ、総和を維持する。
FORM_CLASS_PRIOR = globals().get("FORM_CLASS_PRIOR", {
    "GIRLS":     (0.18, 0.24, 0.10, 0.48),
    "S":         (0.22, 0.26, 0.12, 0.40),
    "CHALLENGE": (0.18, 0.22, 0.12, 0.48),
    "A":         (0.20, 0.25, 0.12, 0.43),
})

# 事前分布の仮想走数。実走数によって段階的に変えず、同一クラスは同じ強さで縮約する。
FORM_PRIOR_STRENGTH = globals().get("FORM_PRIOR_STRENGTH", {
    "GIRLS": 6.0, "S": 8.0, "CHALLENGE": 8.0, "A": 8.0,
})

def _form_class_key(cls: str) -> str:
    s = str(cls or "")
    if "ガール" in s: return "GIRLS"
    if "Ｓ級" in s or "S級" in s: return "S"
    if "チャレンジ" in s: return "CHALLENGE"
    return "A"

def prior_by_class(cls, style_adj):
    key = _form_class_key(cls)
    raw = list(FORM_CLASS_PRIOR.get(key, FORM_CLASS_PRIOR["A"]))
    raw = [max(0.0, float(x)) for x in raw[:4]]
    while len(raw) < 4:
        raw.append(0.0)
    total = float(sum(raw))
    if total <= 1e-12:
        raw = [0.20, 0.25, 0.12, 0.43]
        total = 1.0
    p1, p2, p3, pout = [x / total for x in raw]

    shift = clamp(0.010 * float(style_adj), -0.03, 0.03)
    shift = clamp(shift, -p1 + 1e-9, pout - 1e-9)
    p1 += shift
    pout -= shift

    probs = np.asarray([p1, p2, p3, pout], dtype=float)
    probs = np.maximum(probs, 0.0)
    probs /= float(np.sum(probs))
    return tuple(float(x) for x in probs)

def form_prior_strength(cls: str) -> float:
    key = _form_class_key(cls)
    return max(0.0, float(FORM_PRIOR_STRENGTH.get(key, 8.0)))

# === 1～3着＋着外をディリクレ縮約し、合計1.0のFormへ反映 ===
p1_eff, p2_eff, p3_eff, pout_eff = {}, {}, {}, {}
form_sample_confidence = {}

_form_prior = prior_by_class(race_class, style)
_form_n0 = form_prior_strength(race_class)

for no in active_cars:
    n = x1[no] + x2[no] + x3[no] + x_out[no]
    denom = float(n) + float(_form_n0)
    if denom <= 1e-12:
        probs = np.asarray(_form_prior, dtype=float)
    else:
        observed = np.asarray([x1[no], x2[no], x3[no], x_out[no]], dtype=float)
        probs = (observed + float(_form_n0) * np.asarray(_form_prior, dtype=float)) / denom

    probs = np.maximum(probs, 0.0)
    probs /= float(np.sum(probs))
    p1_eff[no], p2_eff[no], p3_eff[no], pout_eff[no] = [float(x) for x in probs]

    # 不確実性は能力減点へ混ぜず、観測用の信頼度として分離する。
    form_sample_confidence[no] = (
        float(n) / (float(n) + float(_form_n0))
        if (float(n) + float(_form_n0)) > 1e-12 else 0.0
    )

globals()["FORM_SAMPLE_CONFIDENCE"] = dict(form_sample_confidence)

# ★Form：1〜3着を評価、着外は減点（ここが効く）
Form = {
    no: (3.0*p1_eff[no] + 2.0*p2_eff[no] + 1.0*p3_eff[no] - 1.2*pout_eff[no])
    for no in active_cars
}

# === Form 偏差値化（平均50, SD10）
form_list = [Form[n] for n in active_cars]
form_T, mu_form, sd_form, _ = t_score_from_finite(np.array(form_list))
form_T_map = {n: float(form_T[i]) for i, n in enumerate(active_cars)}


# --- 脚質プロフィール（会場適性：得意会場平均基準のstyleを掛ける）
prof_base, prof_escape, prof_sashi, prof_oikomi = {}, {}, {}, {}
for no in active_cars:
    tot = k_esc[no]+k_mak[no]+k_sashi[no]+k_mark[no]
    if tot==0: esc=mak=sashi=mark = 0.25
    else:
        esc=k_esc[no]/tot; mak=k_mak[no]/tot; sashi=k_sashi[no]/tot; mark=k_mark[no]/tot
    prof_escape[no]=esc; prof_sashi[no]=sashi; prof_oikomi[no]=mark
    base = esc*BASE_BY_KAKU["逃"] + mak*BASE_BY_KAKU["捲"] + sashi*BASE_BY_KAKU["差"] + mark*BASE_BY_KAKU["マ"]
    vmix = style
    venue_bonus = 0.06 * vmix * ( +1.00*esc + 0.40*mak - 0.60*sashi - 0.25*mark )
    prof_base[no] = base + clamp(venue_bonus, -0.06, +0.06)

# ==============================
# level_rating_scale 保険定義
# ==============================
if "level_rating_scale" not in globals():
    level_rating_scale = 1.0

# ======== 個人補正（得点/脚質上位/着順分布） ========
ratings_sorted = sorted(active_cars, key=lambda n: ratings_val[n], reverse=True)
ratings_rank = {no: i+1 for i,no in enumerate(ratings_sorted)}
def tenscore_bonus(no):
    r = ratings_rank[no]
    top_n = min(3, len(active_cars))
    bottom_n = min(3, len(active_cars))
    if r <= top_n: return +0.03
    if r >= len(active_cars)-bottom_n+1: return -0.02
    return 0.0
def topk_bonus(k_dict, topn=3, val=0.02):
    order = sorted(k_dict.items(), key=lambda x:(x[1], -x[0]), reverse=True)
    grant = set([no for i,(no,v) in enumerate(order) if i<topn])
    return {no:(val if no in grant else 0.0) for no in k_dict}
esc_bonus   = topk_bonus(k_esc,   topn=3, val=0.02)
mak_bonus   = topk_bonus(k_mak,   topn=3, val=0.02)
sashi_bonus = topk_bonus(k_sashi, topn=3, val=0.015)
mark_bonus  = topk_bonus(k_mark,  topn=3, val=0.01)
def finish_bonus(no):
    tot = x1[no]+x2[no]+x3[no]+x_out[no]
    if tot == 0: return 0.0
    in3 = (x1[no]+x2[no]+x3[no]) / tot
    out = x_out[no] / tot
    bonus = 0.0
    if in3 > 0.50: bonus += 0.03
    if out > 0.70: bonus -= 0.03
    if out < 0.40: bonus += 0.02
    return bonus
extra_bonus = {}
for no in active_cars:
    total = (tenscore_bonus(no) +
             esc_bonus.get(no,0.0) + mak_bonus.get(no,0.0) +
             sashi_bonus.get(no,0.0) + mark_bonus.get(no,0.0) +
             finish_bonus(no))
    extra_bonus[no] = clamp(total, -0.10, +0.10)

# ===== 会場個性を“個人スコア”に浸透：bank系補正（差し替え案） =====

def bank_character_bonus(bank_angle, straight_length, prof_escape, prof_sashi, bank_length=None):
    pe = float(prof_escape or 0.0)
    ps = float(prof_sashi  or 0.0)

    # bank_lengthが渡っていない場合の扱いを決める（例：0.0扱い or venue既定値）
    bl = float(bank_length or 0.0)

    zL, zTH, dC = venue_z_terms(straight_length, bank_angle, bl)

    raw = 0.06*zTH - 0.05*zL - 0.03*dC
    # ±0.08への張り付きを避けつつ、従来の最大補正幅は超えない。
    base = 0.08 * float(np.tanh(raw / 0.08))
    out  = base * pe - 0.5 * base * ps
    return round(out, 3)


def bank_length_adjust(bank_length, prof_oikomi):
    po = float(prof_oikomi or 0.0)
    L  = float(bank_length or 0.0)
    dC = (+0.4 if L >= 480 else 0.0 if L >= 380 else -0.4)

    # 500mで後位・マーク型を機械的に減点していた処理を解除する。
    # 333m側の既存加点は、今回の修正範囲外として維持する。
    out = 0.0 if L >= 480 else 0.03 * (-dC) * po
    return round(out, 3)



# --- 安定度（上で一度だけ縮約した着順分布を使用） ---
STAB_W_IN3  = 0.18   # 3着内の寄与
STAB_W_OUT  = 0.22   # 着外のペナルティ
STAB_PRIOR_IN3 = 0.55
STAB_PRIOR_OUT = 0.45

def stability_score(no: int) -> float:
    in3 = (
        float(p1_eff.get(no, 0.0))
        + float(p2_eff.get(no, 0.0))
        + float(p3_eff.get(no, 0.0))
    )
    out_ = float(pout_eff.get(no, 1.0 - in3))

    bonus = 0.0
    bonus += STAB_W_IN3 * (in3 - STAB_PRIOR_IN3) * 2.0
    bonus -= STAB_W_OUT * (out_ - STAB_PRIOR_OUT) * 2.0
    return clamp(bonus, -0.45, +0.45)

# ===== SBなし合計（環境補正 + 得点微補正 + 個人補正 + 周回疲労 + 安定度） =====
tens_list = [ratings_val[no] for no in active_cars]
t_corr = tenscore_correction(tens_list) if active_cars else []
tens_corr = {no:t_corr[i] for i,no in enumerate(active_cars)} if active_cars else {}


# ==============================
# L200_RAW（観測用）を先に作る：ここでは laps_adj 等は一切計算しない
# ==============================
_wind_func = wind_adjust
eff_wind_dir   = globals().get("eff_wind_dir",   wind_dir)
eff_wind_speed = globals().get("eff_wind_speed", wind_speed)

L200_RAW = {}
for no in active_cars:
    role = role_in_line(no, line_def)

    # --- L200（残脚）生値を計算：ENV合計には“入れない”観測用 ---
    l200 = l200_adjust(
        role=role,
        straight_length=straight_length,
        bank_length=bank_length,
        race_class=race_class,
        prof_escape=float(prof_escape[no]),
        prof_sashi=float(prof_sashi[no]),
        prof_oikomi=float(prof_oikomi[no]),
        is_wet=st.session_state.get("is_wet", False)
    )
    L200_RAW[int(no)] = float(l200)


# ==============================
# rows（本体計算）ここで laps_adj を計算して使う（2重計算しない）
# ==============================
rows = []

# H：最終ホーム地力補正マップ
H_Z = calc_h_score_map(H, active_cars)

_wind_func = wind_adjust
eff_wind_dir   = globals().get("eff_wind_dir", wind_dir)
eff_wind_speed = globals().get("eff_wind_speed", wind_speed)

# =====================================================
# コメント補正用：競り相手・後位信頼の前処理
# =====================================================
jiryoku_comment_map = globals().get("jiryoku_comment", {}) or {}
jiryoku_jizai_comment_map = globals().get("jiryoku_jizai_comment", {}) or {}
jizai_comment_map   = globals().get("jizai_comment", {}) or {}
target_comment_map  = globals().get("target_comment", {}) or {}
single_comment_map  = globals().get("single_comment", {}) or {}
# v292：以下2つは個人スコアには直接加減しない。
front_comment_map = globals().get("front_comment", {}) or {}
supplement_comment_map = globals().get("supplement_comment", {}) or {}
seri_comment_map    = globals().get("seri_comment", {}) or {}
seri_target_map     = globals().get("seri_target", {}) or {}
line_follow_trust_map = globals().get("line_follow_trust", {}) or {}

seri_incoming_map = {}
try:
    for _src, _dst in (seri_target_map or {}).items():
        try:
            _s = int(_src)
            if _dst is None or str(_dst).strip() in ("", "None", "—"):
                continue
            _d = int(_dst)
            if _s == _d:
                continue
            seri_incoming_map.setdefault(_d, []).append(_s)
        except Exception:
            continue
except Exception:
    seri_incoming_map = {}

def _line_follow_trust_bonus_for_car(_no, _role, _is_girls_like=False):
    """
    3番手以降の追走信頼補正。
    ・「〇〇君へ」等の明確追走は3着内・ライン決着を少し救う。
    ・「関東勢へ」等の地区まとめや「流動」は、裏切り/切替リスクとして減点。
    ・3番手以降だけに効かせ、番手評価を歪ませない。
    """
    try:
        if str(_role) != "thirdplus":
            return 0.0
        label = str(line_follow_trust_map.get(int(_no), "通常") or "通常")
        mp = {
            "明確追走": 0.050,
            "通常": 0.000,
            "地区まとめ": -0.025,
            "流動": -0.080,
            "単騎寄り": -0.120,
        }
        v = float(mp.get(label, 0.0))
        if _is_girls_like:
            v *= 0.50
        return round(clamp(v, -0.120, 0.050), 3)
    except Exception:
        return 0.0

FATIGUE_KNOCKDOWN_ADJ_MAP = {}

for no in active_cars:
    no = int(no)
    role = role_in_line(no, line_def)

    # =====================================================
    # 周回疲労（DAY×頭数×級別を反映）
    # =====================================================
    extra = fatigue_extra(
        eff_laps, day_stage, n_cars, race_class, day_index, schedule_total_days
    )
    extra = min(extra, 3.0)   # 応急上限（暴走止め）

    fatigue_scale = (
        1.0  if race_class == "Ｓ級" else
        1.1  if race_class == "Ａ級" else
        1.2  if race_class == "Ａ級チャレンジ" else
        1.05
    )

    # =====================================================
    # 周回疲労補正
    # =====================================================
    laps_adj = (
        -0.10 * extra * (1.0 if float(prof_escape[no]) > 0.5 else 0.0)
        + 0.05 * extra * (1.0 if float(prof_oikomi[no]) > 0.4 else 0.0)
    ) * fatigue_scale

    # ガールズは周回疲労を弱める
    if is_girls_like:
        laps_adj *= 0.3

    # 周回疲労の暴走防止
    laps_adj = clamp(laps_adj, -0.22, 0.18)

    # v335cx：開催日KO専用の位置疲労を追加。
    # 脚質疲労とは分離し、開催が進むほど先頭の位置負荷を強くする。
    _v335cx_position_fatigue = {
        "初日":   {"head": -0.005, "single":  0.000, "second":  0.000, "thirdplus": 0.000},
        "2日目":  {"head": -0.025, "single": -0.003, "second": -0.005, "thirdplus": 0.000},
        "3日目":  {"head": -0.050, "single": -0.005, "second": -0.010, "thirdplus": 0.000},
        "4日目":  {"head": -0.070, "single": -0.008, "second": -0.015, "thirdplus": 0.000},
        "最終日": {"head": -0.090, "single": -0.010, "second": -0.020, "thirdplus": 0.000},
    }
    position_adj = float(
        _v335cx_position_fatigue.get(
            str(day_stage), _v335cx_position_fatigue["2日目"]
        ).get(str(role), 0.0)
    )

    # 既存脚質疲労は従来どおり先頭・単騎だけ。
    style_fatigue_adj = float(laps_adj) if role in ("head", "single") else 0.0

    # 開催日KO用疲労 = 既存脚質疲労 + 位置疲労。
    FATIGUE_KNOCKDOWN_ADJ_MAP[int(no)] = float(
        clamp(style_fatigue_adj + position_adj, -0.22, 0.18)
    )
    laps_adj = 0.0

    # =====================================================
    # コメント補正
    #   自力：本人をプラス補正
    #   番手：本人ではなく、前の自力先頭をライン連動で格上げ
    #   競り：競り対象者を減点
    # =====================================================
    is_jiryoku_comment = bool(jiryoku_comment_map.get(int(no), False))
    is_jiryoku_jizai_comment = bool(jiryoku_jizai_comment_map.get(int(no), False))
    is_jizai_comment   = bool(jizai_comment_map.get(int(no), False))
    is_single_comment  = bool(single_comment_map.get(int(no), False))
    is_seri_comment    = bool(seri_comment_map.get(int(no), False))
    seri_opponents = []
    try:
        _sel_target = seri_target_map.get(int(no), None)
        if _sel_target is not None and str(_sel_target).strip() not in ("", "None", "—"):
            seri_opponents.append(int(_sel_target))
    except Exception:
        pass
    try:
        seri_opponents.extend([int(x) for x in seri_incoming_map.get(int(no), [])])
    except Exception:
        pass
    seri_opponents = [int(x) for x in dict.fromkeys(seri_opponents) if int(x) != int(no)]

        # -----------------------------------------------------
    # 自力・自力自在・自在コメント補正
    #   3つは原則どれか1つ。
    #   自力自在チェック、または自力＋自在の同時チェックは内部的に「自力自在」として扱う。
    #   大きく順位を作り替えず、軸判定・ステップ判定の補助に留める。
    # -----------------------------------------------------
    if is_jiryoku_jizai_comment or (is_jiryoku_comment and is_jizai_comment):
        move_style = "自力自在"
    elif is_jiryoku_comment:
        move_style = "自力"
    elif is_jizai_comment:
        move_style = "自在"
    else:
        move_style = ""

    jiryoku_comment_bonus = 0.0
    jizai_comment_bonus = 0.0

    if move_style == "自力":
        # 主導力寄り。旧自力補正より少し抑え、コメントだけで順位が動きすぎないようにする。
        jiryoku_comment_bonus = 0.105
        if role == "head":
            jiryoku_comment_bonus += 0.015
        try:
            h_line = line_def.get(home_lead_gid, []) if home_lead_gid is not None else []
            if h_line and int(h_line[0]) == int(no):
                jiryoku_comment_bonus += 0.025
        except Exception:
            pass
        if is_girls_like:
            jiryoku_comment_bonus *= 0.60

    elif move_style == "自力自在":
        # 主導力と対応力を分割。自力単独より安定寄り、自在単独より主導力あり。
        jiryoku_comment_bonus = 0.065
        jizai_comment_bonus = 0.035
        if role == "head":
            jiryoku_comment_bonus += 0.010
        if role in ("head", "single"):
            jizai_comment_bonus += 0.005
        try:
            h_line = line_def.get(home_lead_gid, []) if home_lead_gid is not None else []
            if h_line and int(h_line[0]) == int(no):
                jiryoku_comment_bonus += 0.015
        except Exception:
            pass
        if is_girls_like:
            jiryoku_comment_bonus *= 0.60
            jizai_comment_bonus *= 0.60

    elif move_style == "自在":
        # 自在は1着固定力ではなく、崩れにくさ・位置取りの安定として軽く加点する。
        jizai_comment_bonus = 0.065
        if role in ("head", "single"):
            jizai_comment_bonus += 0.010
        if is_girls_like:
            jizai_comment_bonus *= 0.60

    jiryoku_comment_bonus = clamp(jiryoku_comment_bonus, 0.0, 0.145)
    jizai_comment_bonus = clamp(jizai_comment_bonus, 0.0, 0.080)

    # -----------------------------------------------------
    # 単騎コメント補正
    #   ライン入力上の単騎とは別に、「一人で」「単騎で」「決めず」を明示する補助。
    #   強く減点せず、ライン保護・軸信頼の過信を少し抑える。
    # -----------------------------------------------------
    single_comment_bonus = 0.0
    if is_single_comment:
        single_comment_bonus = -0.010
        if role != "single":
            single_comment_bonus -= 0.010
        if move_style in ("自力", "自力自在", "自在"):
            single_comment_bonus *= 0.50
        if is_girls_like:
            single_comment_bonus *= 0.50
    single_comment_bonus = clamp(single_comment_bonus, -0.020, 0.0)

    # -----------------------------------------------------
    # ライン連動補正
    #   後ろの選手が「番手・目標」チェックありなら、
    #   その前のライン先頭を少し格上げする。
    #   例：42で2が「小原君」なら、4を少し救う。
    # -----------------------------------------------------
    line_cushion_bonus = 0.0

    try:
        gid = car_to_group.get(int(no), None)
        members = line_def.get(gid, []) if gid is not None else []

        # 自分がそのラインの先頭かどうか
        is_line_head = bool(members and int(members[0]) == int(no))

        if is_line_head:
            behind_members = [int(x) for x in members[1:]]

            has_target_behind = any(
                bool(target_comment_map.get(int(x), False))
                for x in behind_members
            )

            if has_target_behind:
                # 番手・後位が前を指名しているなら、先頭車を少し救う
                line_cushion_bonus = 0.040

                # H主導ラインの先頭なら、ライン成立度を少し上乗せ
                try:
                    h_line = line_def.get(home_lead_gid, []) if home_lead_gid is not None else []
                    if h_line and int(h_line[0]) == int(no):
                        line_cushion_bonus += 0.020
                except Exception:
                    pass

    except Exception:
        line_cushion_bonus = 0.0

    line_cushion_bonus = clamp(line_cushion_bonus, 0.0, 0.060)

    # -----------------------------------------------------
    # 競り補正
    #   ライン入力は崩さず、競り当事者を減点する。
    #   ・自分が競りチェックあり
    #   ・または他車から競り相手として指定されている
    #   このどちらかなら競り当事者として扱う。
    #   さらに、競り相手同士で基礎点が低い側は追加減点する。
    # -----------------------------------------------------
    seri_penalty = 0.0

    is_seri_involved = bool(is_seri_comment or seri_opponents)

    if is_seri_involved:
        seri_penalty = -0.100

        try:
            my_base = float(prof_base.get(int(no), 0.0))
            opp_bases = [
                float(prof_base.get(int(x), 0.0))
                for x in seri_opponents
                if int(x) in prof_base
            ]
            if opp_bases:
                best_opp = max(opp_bases)
                # 弱い側はより競り負け・脚消耗しやすいので追加減点
                if my_base + 1e-9 < best_opp:
                    seri_penalty -= 0.050
                else:
                    seri_penalty -= 0.020
        except Exception:
            pass

        # 番手で競る場合は、ライン連動が壊れやすい
        if role == "second":
            seri_penalty -= 0.030

        # ガールズは基本的に競りの意味が薄いので弱め
        if is_girls_like:
            seri_penalty *= 0.50

    seri_penalty = clamp(seri_penalty, -0.180, 0.0)

    # -----------------------------------------------------
    # 3番手以降の追走信頼補正
    # -----------------------------------------------------
    line_follow_trust_bonus = _line_follow_trust_bonus_for_car(no, role, is_girls_like)

    # =====================================================
    # 環境・個人補正（既存）
    # =====================================================
    wind     = _wind_func(eff_wind_dir, float(eff_wind_speed or 0.0), role, float(prof_escape[no]))
    bank_b   = bank_character_bonus(bank_angle, straight_length, prof_escape[no], prof_sashi[no], bank_length)
    length_b = bank_length_adjust(bank_length, prof_oikomi[no])
    indiv    = extra_bonus.get(no, 0.0)
    stab     = stability_score(no)  # 安定度
    h_bonus  = h_home_bonus(no, role, H_Z)

    l200 = l200_adjust(
        role, straight_length, bank_length, race_class,
        float(prof_escape[no]), float(prof_sashi[no]), float(prof_oikomi[no]),
        is_wet=st.session_state.get("is_wet", False)
    )
    queue_pos_bonus = float(velobi_queue_position_bonus.get(int(no), 0.0) or 0.0)

    # =====================================================
    # 合計スコア
    # =====================================================
    total_raw = (
        prof_base[no]
        + wind
        + cf["spread"] * level_rating_scale * tens_corr.get(no, 0.0)
        + bank_b
        + length_b
        + laps_adj
        + indiv
        + stab
        + h_bonus
        + l200
        + queue_pos_bonus
        + jiryoku_comment_bonus
        + jizai_comment_bonus
        + single_comment_bonus
        + line_cushion_bonus
        + seri_penalty
        + line_follow_trust_bonus
    )

    rows.append([
        no, role,
        round(prof_base[no], 3),
        round(wind, 3),
        round(cf["spread"] * level_rating_scale * tens_corr.get(no, 0.0), 3),
        round(bank_b, 3),
        round(length_b, 3),
        round(laps_adj, 3),
        round(indiv, 3),
        round(stab, 3),
        round(h_bonus, 3),
        round(l200, 3),
        round(queue_pos_bonus, 3),
        round(jiryoku_comment_bonus, 3),
        round(jizai_comment_bonus, 3),
        round(single_comment_bonus, 3),
        round(line_cushion_bonus, 3),
        round(seri_penalty, 3),
        round(line_follow_trust_bonus, 3),
        float(total_raw)
    ])

df = pd.DataFrame(rows, columns=[
    "車番", "役割", "脚質基準(会場)", "風補正", "得点補正", "バンク補正",
    "周長補正", "周回補正", "個人補正", "安定度", "H補正", "ラスト200", "想定隊列位置補正",
    "自力コメント補正", "自在コメント補正", "単騎コメント補正", "ライン連動補正", "競り補正", "後位信頼補正",
    "合計_SBなし_raw",
])

# ===== [PATCH] dfの型を確定させ、SBなし母集団(v_wo/v_final)を必ず作る =====
# 1) dfが空のときも落とさない
if df is None or len(df) == 0:
    st.warning("DEBUG: df（SBなし内訳）が空です。rowsが生成されていない可能性。")
    v_wo = {int(no): 0.0 for no in active_cars}
else:
    # 2) 車番を必ずintにする（★最重要：ここがズレると全部emptyになる）
    df["車番"] = df["車番"].astype(int)

    # 3) v_wo を df から必ず生成（全車キー保証）
    v_wo = {int(r["車番"]): float(r["合計_SBなし_raw"]) for _, r in df.iterrows()}
    for no in active_cars:
        ino = int(no)
        if ino not in v_wo:
            v_wo[ino] = 0.0

# 4) v_final は最低でも v_wo を引き継ぐ（KOが走らない/空でも落ちない）
v_final = dict(v_wo)

# 5) df_sorted_pure をここで確定（アンカー選定が安定）
df_sorted_pure = pd.DataFrame({
    "車番": sorted([int(k) for k in v_final.keys()]),
    "合計_SBなし": [float(v_final[int(k)]) for k in sorted([int(k) for k in v_final.keys()])]
}).sort_values("合計_SBなし", ascending=False).reset_index(drop=True)


    


# === ここは df = pd.DataFrame(...) の直後に貼るだけ ===

# --- fallback: note_sections が無い環境でも落ちないように ---
ns = globals().get("note_sections", None)
if not isinstance(ns, list):
    ns = []
    globals()["note_sections"] = ns
note_sections = ns


# ❶ バンク分類を“みなし直線/周長”から決定（33 / 400 / 500）
def _bank_str_from_lengths(bank_length: float) -> str:
    try:
        bl = float(bank_length)
    except:
        bl = 400.0
    if bl <= 340.0:   # 333系
        return "33"
    elif bl >= 480.0: # 500系
        return "500"
    return "400"

# ❷ 会場の“有利脚質”セット
# ❸ 役割の日本語化（lineの並びから）
def _role_jp(no: int, line_def: dict) -> str:
    r = role_in_line(no, line_def)
    return {"head":"先頭","second":"番手","thirdplus":"三番手","single":"単騎"}.get(r, "単騎")


# ❹ 入力の“逃/捲/差/マ”から、その選手の実脚質を決定（同点時はライン位置でブレない決め方）
def _dominant_style(no: int) -> str:
    vec = [("逃げ", k_esc.get(no,0)), ("まくり", k_mak.get(no,0)),
           ("差し", k_sashi.get(no,0)), ("マーク", k_mark.get(no,0))]
    m = max(v for _,v in vec)
    cand = [s for s,v in vec if v == m and m > 0]
    if cand:
        # タイブレーク：先頭>番手>三番手>単騎 を優先（先行気味→差し→マークの順）
        pr = {"先頭":3,"番手":2,"三番手":1,"単騎":0}
        role = role_in_line(no, line_def)
        role_pr = {"head":"先頭","second":"番手","thirdplus":"三番手","single":"単騎"}.get(role,"単騎")
        if "逃げ" in cand: return "逃げ"
        # 残りはライン位置で“差し”優先、その次に“マーク”
        if "差し" in cand and pr.get(role_pr,0) >= 2: return "差し"
        if "マーク" in cand: return "マーク"
        return cand[0]
    # 出走履歴ゼロなら位置で決める
    role = role_in_line(no, line_def)
    return {"head":"逃げ","second":"差し","thirdplus":"マーク","single":"まくり"}.get(role,"まくり")

# ❺ Rider 構造体（このファイル上部で既に宣言済みなら再定義不要）
@dataclass
class Rider:
    num: int; hensa: float; line_id: int; role: str; style: str

# ❻ 偏差値（Tスコア）を “合計_SBなし_raw” から作る（なければ Form で代用）
# ❻ 安定版：偏差値（Tスコア）を安全に作る
def _hensa_map_from_df(df: pd.DataFrame) -> dict[int,float]:
    col = "合計_SBなし_raw" if "合計_SBなし_raw" in df.columns else None

    # 生値ベクトルを取る（欠損があればフォールバックして補完）
    base = []
    for no in active_cars:
        try:
            v = float(df.loc[df["車番"]==no, col].values[0]) if col else float(form_T_map[no])
        except:
            v = float(form_T_map[no])  # fallback（=従来 Form 偏差値）
        base.append(v)

    base = np.array(base, dtype=float)

    # === 分散チェック：標準偏差が小さすぎる場合の暴走回避 ===
    sd = np.std(base)
    if sd < 1e-6:   # ← 安定化の本丸
        # 全員ほぼ同じ → 差が「無い」ので偏差値の差も付けない
        return {no: 50.0 for no in active_cars}

    # 通常の偏差値化
    T = 50 + 10 * (base - np.mean(base)) / sd

    # 浮動誤差対策で丸め
    T = np.clip(T, 20, 80)

    return {no: float(T[i]) for i,no in enumerate(active_cars)}


# ❼ RIDERS を“実データ”で構築（脚質は ❹、偏差値は ❻）
bank_str = _bank_str_from_lengths(bank_length)
hensa_map = _hensa_map_from_df(df)
RIDERS = []
for no in active_cars:
    # ラインIDは“そのラインの先頭車番”を代表IDに
    gid = None
    for g, mem in line_def.items():
        if no in mem:
            gid = mem[0]; break
    if gid is None: gid = no
    RIDERS.append(
        Rider(
            num=int(no),
            hensa=float(hensa_map[no]),
            line_id=int(gid),
            role=_role_jp(no, line_def),
            style=_dominant_style(no),
        )
    )

# ❽ フォーメーション（本命−2−全）：1列目=有利脚質内の偏差値最大

# 印（◎→▲→偏差値補完）
mu = float(df["合計_SBなし_raw"].mean()) if not df.empty else 0.0
df["合計_SBなし"] = mu + 1.0 * (df["合計_SBなし_raw"] - mu)

# --- SBなし(母集団) を df から「全車ぶん必ず」作る（None防止） ---
sb_map = {int(r["車番"]): float(r.get("合計_SBなし", 0.0)) for _, r in df.iterrows()}

# df が空 / sb_map が空のときは、全車0で母集団を作る（5車・欠番・SB未入力でも止めない）
if not sb_map:
    sb_map = {int(no): 0.0 for no in active_cars}
    

# === [PATCH-A] 安定度をENVから分離し、各柱をレース内z化（SD固定） ===
SD_FORM = 0.28
SD_ENV  = 0.20
SD_STAB = 0.12
SD_L200 = float(globals().get("SD_L200", 0.22))  # ← 追加。まず0.22〜0.30で様子見

# 安定度（raw）と、ENVのベース（= 合計_SBなし_raw から安定度だけ除いたもの）
STAB_RAW = {int(df.loc[i, "車番"]): float(df.loc[i, "安定度"]) for i in df.index}
ENV_BASE = {
    int(df.loc[i, "車番"]): (
        float(df.loc[i, "合計_SBなし_raw"])
        - float(df.loc[i, "安定度"])
        - float(df.loc[i, "ラスト200"])
    )
    for i in df.index
}

# ENV → z
_env_arr = np.array([float(ENV_BASE.get(n, np.nan)) for n in active_cars], dtype=float)
_mask = np.isfinite(_env_arr)
if int(_mask.sum()) >= 2:
    mu_env = float(np.mean(_env_arr[_mask])); sd_env = float(np.std(_env_arr[_mask]))
else:
    mu_env, sd_env = 0.0, 1.0
_den_env = (sd_env if sd_env > 1e-12 else 1.0)
ENV_Z = {int(n): (float(ENV_BASE.get(n, mu_env)) - mu_env) / _den_env for n in active_cars}

# FORM（すでに form_T_map は作ってある前提） → z
FORM_Z = {int(n): (float(form_T_map.get(n, 50.0)) - 50.0) / 10.0 for n in active_cars}

# STAB（安定度 raw） → z
_stab_arr = np.array([float(STAB_RAW.get(n, np.nan)) for n in active_cars], dtype=float)
_m2 = np.isfinite(_stab_arr)
if int(_m2.sum()) >= 2:
    mu_st = float(np.mean(_stab_arr[_m2])); sd_st = float(np.std(_stab_arr[_m2]))
else:
    mu_st, sd_st = 0.0, 1.0
_den_st = (sd_st if sd_st > 1e-12 else 1.0)
STAB_Z = {int(n): (float(STAB_RAW.get(n, mu_st)) - mu_st) / _den_st for n in active_cars}

# L200（残脚）→ z
_l200_arr = np.array([float(L200_RAW.get(n, np.nan)) for n in active_cars], dtype=float)
_m3 = np.isfinite(_l200_arr)
if int(_m3.sum()) >= 2:
    mu_l2 = float(np.mean(_l200_arr[_m3])); sd_l2 = float(np.std(_l200_arr[_m3]))
else:
    mu_l2, sd_l2 = 0.0, 1.0
_den_l2 = (sd_l2 if sd_l2 > 1e-12 else 1.0)
L200_Z = {int(n): (float(L200_RAW.get(n, mu_l2)) - mu_l2) / _den_l2 for n in active_cars}

# ===== KO方式（印に混ぜず：展開・ケンで利用） =====

# 0) SBなし(母集団) を df から確実に作る（全車）
sb_map = {int(k): float(v) for k, v in zip(df["車番"].astype(int), df["合計_SBなし"].astype(float))}

# ★必須：dfが空でも全車0で母集団を作る
if not sb_map:
    sb_map = {int(no): 0.0 for no in active_cars}

# 1) key 欠損チェック
missing = [int(n) for n in active_cars if int(n) not in sb_map]
if missing:
    st.error(f"SBなし(母集団) が欠損してる車番: {missing} / sb_map.keys={sorted(sb_map.keys())}")
    # st.stop()

# 2) 値が None/NaN チェック
bad = [
    int(n) for n in active_cars
    if (int(n) in sb_map) and (
        sb_map[int(n)] is None or
        (isinstance(sb_map[int(n)], float) and np.isnan(sb_map[int(n)]))
    )
]
if bad:
    st.error(f"SBなし(母集団) の値が None/NaN: {bad} / values={[sb_map[int(n)] for n in bad]}")
    # st.stop()

# 3) KO入力に使う母集団（全車）
v_wo = dict(sb_map)

# 4) 以降 KO
_is_girls = is_girls_like
head_scale = KO_HEADCOUNT_SCALE.get(int(n_cars), 1.0)
ko_scale_raw = (KO_GIRLS_SCALE if _is_girls else 1.0) * head_scale
KO_SCALE_MAX = 0.45
ko_scale = min(ko_scale_raw, KO_SCALE_MAX)

if ko_scale > 0.0 and line_def and len(line_def) >= 1 and v_wo:
    # --- KO順序（_ko_order が落ちる/不正でも必ずフォールバックで作る） ---
    try:
        ko_order = _ko_order(
            v_wo, line_def, S, B,
            line_factor=line_factor_eff,
            gap_delta=KO_GAP_DELTA
        )
    except Exception as e:
        # Streamlitで原因を見たいならコメント解除
        # st.warning(f"_ko_order fallback: {type(e).__name__}: {e}")
        ko_order = None

    # ★重要：ko_order が None/空/欠損でも「全車」を必ず含める
    ko_order = [int(c) for c in (ko_order or []) if int(c) in v_wo]
    rest = [int(c) for c in v_wo.keys() if int(c) not in set(ko_order)]
    rest = sorted(rest, key=lambda c: float(v_wo[int(c)]), reverse=True)
    ko_order = ko_order + rest  # ← 全車を必ず含める（ここが最重要）

    # ここ以降は ko_order が必ず全車になるので安全
    vals = [float(v_wo[c]) for c in v_wo.keys()]
    mu0  = float(np.mean(vals))
    sd0  = float(np.std(vals) + 1e-12)
    KO_STEP_SIGMA_LOCAL = max(0.25, KO_STEP_SIGMA * 0.7)
    step = KO_STEP_SIGMA_LOCAL * sd0
    # ★new_scores は「全車のベース」から開始して KO で上書き
    new_scores = dict(v_wo)

    for rank, car in enumerate(ko_order, start=1):
        rank_adjust = step * (len(ko_order) - rank)
        blended = (1.0 - ko_scale) * float(v_wo[int(car)]) + ko_scale * (
            mu0 + rank_adjust - (len(ko_order)/2.0 - 0.5)*step
        )
        new_scores[int(car)] = float(blended)

    v_final = dict(new_scores)

else:
    # KOしない時も「全車保持」
    if v_wo:
        ko_order = sorted(v_wo.keys(), key=lambda c: float(v_wo[c]), reverse=True)
        v_final = dict(v_wo)
    else:
        ko_order = []
        v_final = {}

# --- 純SBなしランキング（KOまで／格上げ前）
df_sorted_pure = (pd.DataFrame({
    "車番": sorted([int(k) for k in v_final.keys()]),
    "合計_SBなし": [round(float(v_final[int(c)]), 6) for c in sorted([int(k) for k in v_final.keys()])]
}).sort_values("合計_SBなし", ascending=False).reset_index(drop=True))


# ===== 印用（既存の安全弁を維持） =====
FINISH_WEIGHT   = globals().get("FINISH_WEIGHT", 6.0)
FINISH_WEIGHT_G = globals().get("FINISH_WEIGHT_G", 3.0)
POS_BONUS  = globals().get("POS_BONUS", {0: 0.0, 1: -0.6, 2: -0.9, 3: -1.2, 4: -1.4})
POS_WEIGHT = globals().get("POS_WEIGHT", 1.0)
SMALL_Z_RATING = globals().get("SMALL_Z_RATING", 0.01)
FINISH_CLIP = globals().get("FINISH_CLIP", 4.0)
TIE_EPSILON  = globals().get("TIE_EPSILON", 0.8)

# --- p2のZ化など（従来どおり） ---
p2_list = [float(p2_eff.get(n, 0.0)) for n in active_cars]
if len(p2_list) >= 1:
    mu_p2  = float(np.mean(p2_list))
    sd_p2  = float(np.std(p2_list) + 1e-12)
else:
    mu_p2, sd_p2 = 0.0, 1.0
p2z_map = {n: (float(p2_eff.get(n, 0.0)) - mu_p2) / sd_p2 for n in active_cars}
p1_eff_safe = {n: float(p1_eff.get(n, 0.0)) if 'p1_eff' in globals() and p1_eff is not None else 0.0 for n in active_cars}
p2only_map = {n: max(0.0, float(p2_eff.get(n, 0.0)) - float(p1_eff_safe.get(n, 0.0))) for n in active_cars}
zt = zscore_list([ratings_val[n] for n in active_cars]) if active_cars else []
zt_map = {n: float(zt[i]) for i, n in enumerate(active_cars)} if active_cars else {}


# === [PATCH-1] ENV/FORM をレース内で z 化し、目標SDを掛ける（anchor_score の前に置く） ===
SD_FORM = 0.28   # Balanced 既定
SD_ENV  = 0.20

# ENV = v_final（風・会場・周回疲労・個人補正・安定度 等を含む“Form以外”）
# ENV = v_final を int キー前提に揃える
_env_arr = np.array([float(v_final.get(int(n), np.nan)) for n in active_cars], dtype=float)

_mask = np.isfinite(_env_arr)
if int(_mask.sum()) >= 2:
    mu_env = float(np.mean(_env_arr[_mask]))
    sd_env = float(np.std(_env_arr[_mask]))
else:
    mu_env, sd_env = 0.0, 1.0

_den = sd_env if sd_env > 1e-12 else 1.0
ENV_Z = {int(n): (float(v_final.get(int(n), mu_env)) - mu_env) / _den for n in active_cars}


# FORM = form_T_map（T=50, SD=10）→ z 化
FORM_Z = {int(n): (float(form_T_map.get(n, 50.0)) - 50.0) / 10.0 for n in active_cars}


# --- ここで必ず定義してから使う（NameError防止） ---
line_sb_enable = bool(globals().get("line_sb_enable", (race_class != "ガールズ")))

def _pos_idx(no: int) -> int:
    g = car_to_group.get(no)
    if g is None or g not in line_def:
        return 4  # 単騎/不明は最後方（POS_BONUS[4]）

    grp = line_def[g]  # 例: [5,2,6] みたいな並び
    try:
        return max(0, grp.index(no))
    except ValueError:
        return 4  # グループに居ないなら最後方扱い


bonus_init, _ = compute_lineSB_bonus(
    line_def, S, B,
    line_factor=line_factor_eff,
    exclude=None, cap=cap_SB_eff,
    enable=line_sb_enable
)

def anchor_score(no: int) -> float:
    role = role_in_line(no, line_def)
    sb = float(
        bonus_init.get(car_to_group.get(no, None), 0.0)
        * (pos_coeff(role, 1.0) if line_sb_enable else 0.0)
    )
    pos_term = (POS_WEIGHT * POS_BONUS.get(_pos_idx(no), 0.0)) if line_sb_enable else 0.0
    env_term  = SD_ENV  * float(ENV_Z.get(int(no), 0.0))
    form_term = SD_FORM * float(FORM_Z.get(int(no), 0.0))
    stab_term = SD_STAB * float(STAB_Z.get(int(no), 0.0))
    l200_term = SD_L200 * float(L200_Z.get(int(no), 0.0))
    tiny      = SMALL_Z_RATING * float(zt_map.get(int(no), 0.0))
    return env_term + form_term + stab_term + l200_term + sb + pos_term + tiny



# ===== ◎候補抽出（既存ロジック維持）
cand_sorted = sorted(active_cars, key=lambda n: anchor_score(n), reverse=True)
C = cand_sorted[:min(3, len(cand_sorted))]
ratings_sorted2 = sorted(active_cars, key=lambda n: ratings_val[n], reverse=True)
ratings_rank2 = {n: i+1 for i,n in enumerate(ratings_sorted2)}
ALLOWED_MAX_RANK = globals().get("ALLOWED_MAX_RANK", 5)

guarantee_top_rating = True
if guarantee_top_rating and (race_class == "ガールズ") and len(ratings_sorted2) >= 1:
    top_rating_car = ratings_sorted2[0]
    if top_rating_car not in C:
        C = [top_rating_car] + [c for c in C if c != top_rating_car]
        C = C[:min(3, len(cand_sorted))]

ANCHOR_CAND_SB_TOPK   = globals().get("ANCHOR_CAND_SB_TOPK", 5)
ANCHOR_REQUIRE_TOP_SB = globals().get("ANCHOR_REQUIRE_TOP_SB", 3)

# ===== ANCHOR 選定（SBなし母集団ベース）+ 安全弁 + DEBUG =====
ANCHOR_CAND_SB_TOPK   = globals().get("ANCHOR_CAND_SB_TOPK", 5)
ANCHOR_REQUIRE_TOP_SB = globals().get("ANCHOR_REQUIRE_TOP_SB", 3)

# --- DEBUG（必要ならOFFにできる） ---
DBG_ANCHOR = bool(globals().get("DBG_ANCHOR", True))

# df_sorted_pure が空なら、active_cars を母集団として使う（落下防止）
df_pure_empty = (df_sorted_pure is None) or (len(df_sorted_pure) == 0)

if df_pure_empty:
    base_order = [int(x) for x in list(active_cars)[:]]  # 1..7
else:
    # 念のため int 化
    base_order = df_sorted_pure["車番"].astype(int).tolist()

# rank_pure（SBなしランキング順位）
rank_pure = {int(no): i + 1 for i, no in enumerate(base_order)}

# 候補プール：C の中で SBなし上位K位
cand_pool = [int(c) for c in C if rank_pure.get(int(c), 999) <= ANCHOR_CAND_SB_TOPK]

# もし空なら、SBなし上位K位から直接作る
if not cand_pool:
    cand_pool = [int(no) for no in base_order[:min(ANCHOR_CAND_SB_TOPK, len(base_order))]]

# 最終フォールバック（どれも無い場合）
fallback_no = int(active_cars[0]) if active_cars else 1

# anchor_no_pre（まずは候補プール内で anchor_score 最大）
if cand_pool:
    anchor_no_pre = max(cand_pool, key=lambda x: anchor_score(int(x)))
else:
    anchor_no_pre = fallback_no

anchor_no = anchor_no_pre

# 同点圏（TIE_EPSILON以内）なら ratings_rank2 で決める
top2 = sorted(cand_pool, key=lambda x: anchor_score(int(x)), reverse=True)[:2]
if len(top2) >= 2:
    s1 = float(anchor_score(int(top2[0])))
    s2 = float(anchor_score(int(top2[1])))
    if (s1 - s2) < TIE_EPSILON:
        better_by_rating = min(top2, key=lambda x: ratings_rank2.get(int(x), 999))
        anchor_no = int(better_by_rating)

# SBなし上位N位縛り
if rank_pure.get(int(anchor_no), 999) > ANCHOR_REQUIRE_TOP_SB:
    pool = [int(c) for c in cand_pool if rank_pure.get(int(c), 999) <= ANCHOR_REQUIRE_TOP_SB]
    if pool:
        anchor_no = max(pool, key=lambda x: anchor_score(int(x)))
    else:
        anchor_no = int(base_order[0]) if base_order else fallback_no

    st.caption(
        f"※ ◎は『SBなし 上位{ANCHOR_REQUIRE_TOP_SB}位以内』縛りで {anchor_no_pre}→{anchor_no} に調整。"
    )



# ===== confidence 算出（anchor_score のギャップ/分散）=====
role_map = {int(no): role_in_line(int(no), line_def) for no in active_cars}

cand_scores = [float(anchor_score(int(no))) for no in C] if len(C) >= 2 else [0.0, 0.0]
cand_scores_sorted = sorted(cand_scores, reverse=True)
conf_gap = float(cand_scores_sorted[0] - cand_scores_sorted[1]) if len(cand_scores_sorted) >= 2 else 0.0

# v_final が空のときは spread=0 で落ちないように（confidenceは混戦寄りになる）
spread = float(np.std(list(v_final.values()))) if isinstance(v_final, dict) and len(v_final) >= 2 else 0.0
norm = conf_gap / (spread if spread > 1e-6 else 1.0)
confidence = "優位" if norm >= 1.0 else ("互角" if norm >= 0.5 else "混戦")

# ===== 格上げ（v_final が空でも落ちないように）=====
if not isinstance(v_final, dict) or len(v_final) == 0:
    # downstream を落とさないための最小母集団（全車0）
    v_final = {int(no): 0.0 for no in active_cars}

score_adj_map = apply_anchor_line_bonus(v_final, car_to_group, role_map, int(anchor_no), confidence)

df_sorted_wo = pd.DataFrame({
    "車番": [int(c) for c in active_cars],
    "合計_SBなし": [
        round(float(score_adj_map.get(int(c), v_final.get(int(c), float("-inf")))), 6)
        for c in active_cars
    ]
}).sort_values("合計_SBなし", ascending=False).reset_index(drop=True)

velobi_wo = list(zip(
    df_sorted_wo["車番"].astype(int).tolist(),
    df_sorted_wo["合計_SBなし"].round(3).tolist()
))
# ==============================
# ★ レース内T偏差値 → 印 → 買い目 → note出力（2車系対応＋会場個性浸透版）
# ==============================

HEN_DEC_PLACES = 1

# ====== ユーティリティ ======
def coerce_score_map(d, n_cars: int) -> dict[int, float]:
    out: dict[int, float] = {}
    t = str(type(d)).lower()
    if "pandas.core.frame" in t:
        df_ = d
        car_col = "車番" if "車番" in df_.columns else None
        if car_col is None:
            for c in df_.columns:
                if np.issubdtype(df_[c].dtype, np.integer):
                    car_col = c; break
        score_col = None
        for cand in ["合計_SBなし","SBなし","スコア","score","SB_wo","SB"]:
            if cand in df_.columns:
                score_col = cand; break
        if score_col is None:
            for c in df_.columns:
                if c == car_col: continue
                if np.issubdtype(df_[c].dtype, np.number):
                    score_col = c; break
        if car_col is not None and score_col is not None:
            for _, r in df_.iterrows():
                try:
                    i = int(r[car_col]); x = float(r[score_col])
                except Exception:
                    continue
                out[i] = x
    elif "pandas.core.series" in t:
        for k, v in d.to_dict().items():
            try:
                i = int(k); x = float(v)
            except Exception:
                continue
            out[i] = x
    elif hasattr(d, "items"):
        for k, v in d.items():
            try:
                i = int(k); x = float(v)
            except Exception:
                continue
            out[i] = x
    elif isinstance(d, (list, tuple, np.ndarray)):
        arr = list(d)
        if len(arr) == n_cars and all(not isinstance(x,(list,tuple,dict)) for x in arr):
            for idx, v in enumerate(arr, start=1):
                try: out[idx] = float(v)
                except Exception: out[idx] = np.nan
        else:
            for it in arr:
                if isinstance(it,(list,tuple)) and len(it) >= 2:
                    try:
                        i = int(it[0]); x = float(it[1])
                        out[i] = x
                    except Exception:
                        continue
    for i in range(1, int(n_cars)+1):
        out.setdefault(i, np.nan)
    return out


# ====== ここから処理本体 ======

# 1) 母集団車番
try:
    USED_IDS = sorted(int(i) for i in (active_cars if active_cars else range(1, n_cars+1)))
except Exception:
    USED_IDS = list(range(1, int(n_cars)+1))
M = len(USED_IDS)

# 2) SBなしのソース（df優先→velobi_wo）
score_map_from_df = coerce_score_map(globals().get("df_sorted_wo", None), n_cars)
score_map_vwo     = coerce_score_map(globals().get("velobi_wo", None),   n_cars)
SB_BASE_MAP = score_map_from_df if any(np.isfinite(list(score_map_from_df.values()))) else score_map_vwo

# 偏差値母集団は「SBなし（KO適用後＆格上げ前後どちらか）」に固定
SB_BASE_MAP = {int(i): float(score_adj_map.get(int(i), v_final.get(int(i), np.nan))) for i in USED_IDS}



# 3) スコア配列（スコア順表示と偏差値母集団を共用）
xs_base_raw = np.array([SB_BASE_MAP.get(i, np.nan) for i in USED_IDS], dtype=float)

# 4) 偏差値T（レース内：平均50・SD10、NaN→50）
xs_race_t, mu_sb, sd_sb, k_finite = t_score_from_finite(xs_base_raw)


missing = ~np.isfinite(xs_base_raw)
if missing.any():
    sb_for_sort = {i: SB_BASE_MAP.get(i, -1e18) for i in USED_IDS}
    idxs = np.where(missing)[0].tolist()
    idxs.sort(key=lambda ii: (-float(sb_for_sort.get(USED_IDS[ii], -1e18)), USED_IDS[ii]))
    k = len(idxs); delta = 0.12; center = (k - 1)/2.0 if k > 1 else 0.0
    for r, ii in enumerate(idxs):
        xs_race_t[ii] = 50.0 + delta * (center - r)

# 5) dict化・表示用
race_t = {USED_IDS[idx]: float(round(xs_race_t[idx], HEN_DEC_PLACES)) for idx in range(M)}

# === 5.5) クラス別ライン偏差値ボーナス（ライン間→ライン内：低T優先 3:2:1） ===
# クラス別の総ポイント（Girlsは無効）
CLASS_LINE_POOL = {
    "Ｓ級":           21.0,
    "Ａ級":           15.0,
    "Ａ級チャレンジ":  9.0,
    "ガールズ":        0.0,
}
pool_total = float(CLASS_LINE_POOL.get(race_class, 0.0))

def _line_rank_weights(n_lines: int) -> list[float]:
    # 2本: 3:2 / 3本: 5:4:3 / 4本以上: 6,5,4,3,2,1...
    if n_lines <= 1: return [1.0]
    if n_lines == 2: return [3.0, 2.0]
    if n_lines == 3: return [5.0, 4.0, 3.0]
    base = [6.0, 5.0, 4.0, 3.0, 2.0, 1.0]
    if n_lines <= len(base): return base[:n_lines]
    ext = base[:]
    while len(ext) < n_lines:
        ext.append(max(1.0, ext[-1]-1.0))
    return ext[:n_lines]

def _in_line_weights(members_sorted_lowT_first: list[int]) -> dict[int, float]:
    # ライン内は「低T優先で 3:2:1、4人目以降0」→合計1に正規化
    raw = [3.0, 2.0, 1.0]
    w = {}
    for i, car in enumerate(members_sorted_lowT_first):
        w[int(car)] = (raw[i] if i < len(raw) else 0.0)
    s = sum(w.values())
    return {k: (v/s if s > 0 else 0.0) for k, v in w.items()}

_lines = list((globals().get("line_def") or {}).values())
if pool_total > 0.0 and _lines:
    # ライン強度＝そのラインの race_t 平均
    line_scores = []
    for mem in _lines:
        if not mem: 
            continue
        avg_t = float(np.mean([race_t.get(int(c), 50.0) for c in mem]))
        line_scores.append((tuple(mem), avg_t))
    # 強い順に並べてライン間ポイント配分
    line_scores.sort(key=lambda x: (-x[1], x[0]))
    rank_w = _line_rank_weights(len(line_scores))
    sum_rank_w = float(sum(rank_w)) if rank_w else 1.0
    line_share = {}
    for (mem, _avg), wr in zip(line_scores, rank_w):
        line_share[mem] = pool_total * (float(wr) / sum_rank_w)

    # 各ラインの配分を「低T→高T」の順に 3:2:1 で割り振り
    bonus_map = {int(i): 0.0 for i in USED_IDS}
    for mem, share in line_share.items():
        mem = list(mem)
        mem_sorted_lowT = sorted(mem, key=lambda c: (race_t.get(int(c), 50.0), int(c)))
        w_in = _in_line_weights(mem_sorted_lowT)  # 合計1
        for car in mem_sorted_lowT:
            bonus_map[int(car)] += share * w_in[int(car)]

    # 偏差値に加算（xs_race_tが計算本体。race_tは表示用に丸め直す）
    for idx, car in enumerate(USED_IDS):
        add = float(bonus_map.get(int(car), 0.0))
        xs_race_t[idx] = float(xs_race_t[idx]) + add
        race_t[int(car)] = float(round(xs_race_t[idx], HEN_DEC_PLACES))
# ← この後に既存の race_z 計算が続く



# ==============================
# 偏差値テーブル（SBなし母集団）＋欠損ガード
# ==============================
race_z = (xs_race_t - 50.0) / 10.0

# --- SBなし(母集団) を map として確定（KO入力もここを使う） ---
# USED_IDS と xs_base_raw は「同じ順番」で対応している前提
sb_map = {}
for cid, x in zip(USED_IDS, xs_base_raw):
    try:
        if x is None:
            continue
        xf = float(x)
        if not np.isfinite(xf):
            continue
        sb_map[int(cid)] = xf
    except Exception:
        pass

# --- 欠損チェック（None連発の犯人特定） ---
missing = [int(n) for n in active_cars if int(n) not in sb_map]
if missing:
    st.error(f"SBなし(母集団) が欠損してる車番: {missing} / sb_map.keys={sorted(sb_map.keys())}")


# zipで短くなってる可能性チェック
if len(xs_base_raw) != len(USED_IDS):
    st.error("xs_base_raw と USED_IDS の長さが一致していません。zip が途中で切れて欠損になります。")


# --- 表（hen_df）を sb_map から作る：Noneは明示的にNoneで残す ---
hen_df = pd.DataFrame({
    "車": USED_IDS,
    "SBなし(母集団)": [sb_map.get(int(cid), None) for cid in USED_IDS],
    "偏差値T(レース内)": [race_t[int(cid)] for cid in USED_IDS],
}).sort_values(["偏差値T(レース内)", "車"], ascending=[False, True]).reset_index(drop=True)

st.markdown("### 偏差値（レース内T＝平均50・SD10｜SBなしと同一母集団）")
st.caption(f"μ={mu_sb if np.isfinite(mu_sb) else 'nan'} / σ={sd_sb:.6f} / 有効件数k={k_finite}")
st.dataframe(hen_df, use_container_width=True)

# 7) 印（◎〇▲）＝ T↓ → SBなし↓ → 車番↑（βは除外）
if "select_beta" not in globals():
    def select_beta(cars): return None
if "enforce_alpha_eligibility" not in globals():
    def enforce_alpha_eligibility(m): return m

# ===== βラベル付与（単なる順位ラベル） =====
# ===== 印の採番（β廃止→無印で保持）========================================
# 依存: USED_IDS, race_t, xs_base_raw, line_def, car_to_group が上で定義済み

# スコアの補助（安定のため race_t 優先→同点は sb_base でタイブレーク）
sb_base = {
    int(USED_IDS[idx]): float(xs_base_raw[idx]) if np.isfinite(xs_base_raw[idx]) else float("-inf")
    for idx in range(len(USED_IDS))
}

def _race_t_val(i: int) -> float:
    try:
        return float(race_t.get(int(i), 50.0))
    except Exception:
        return 50.0

# === βは作らない。全員を候補にして上位から印を振る
seed_pool = list(map(int, USED_IDS))
order_by_T = sorted(
    seed_pool,
    key=lambda i: (-_race_t_val(i), -sb_base.get(i, float("-inf")), i)
)

result_marks: dict[str,int] = {}
reasons: dict[int,str] = {}

# ◎〇▲ を上位から
for mk, car in zip(["◎","〇","▲"], order_by_T):
    result_marks[mk] = int(car)

# ◎の同ラインを優先して残り印（△, ×, α）を埋める
line_def     = globals().get("line_def", {}) or {}
car_to_group = globals().get("car_to_group", {}) or {}
anchor_no    = result_marks.get("◎", None)

mates_sorted: list[int] = []
if anchor_no is not None:
    a_gid = car_to_group.get(anchor_no, None)
    if a_gid is not None and a_gid in line_def:
        used_now = set(result_marks.values())
        mates_sorted = sorted(
            [int(c) for c in line_def[a_gid] if int(c) not in used_now],
            key=lambda x: (-sb_base.get(int(x), float("-inf")), int(x))
        )

used = set(result_marks.values())
overall_rest = [int(c) for c in USED_IDS if int(c) not in used]
overall_rest = sorted(
    overall_rest,
    key=lambda x: (-sb_base.get(int(x), float("-inf")), int(x))
)

# 同ライン優先 → 残りスコア順
tail_priority = mates_sorted + [c for c in overall_rest if c not in mates_sorted]

for mk in ["△","×","α"]:
    if mk in result_marks:
        continue
    if not tail_priority:
        break
    no = int(tail_priority.pop(0))
    result_marks[mk] = no
    reasons[no] = f"{mk}（◎ライン優先→残りスコア順）"

# === 無印の集合（＝上の印が付かなかった残り全員）
marked_ids = set(result_marks.values())
no_mark_ids = [int(c) for c in USED_IDS if int(c) not in marked_ids]
# 表示はT優先・同点はsb_base
no_mark_ids = sorted(
    no_mark_ids,
    key=lambda x: (-_race_t_val(int(x)), -sb_base.get(int(x), float("-inf")), int(x))
)

# ===== 以降のUI出力での使い方 ==============================================
# ・印の一行（note用）: 既存の join を差し替え
#   例）(' '.join(f'{m}{result_marks[m]}' for m in ['◎','〇','▲','△','×','α'] if m in result_marks))
#   の直後などに「無」を追加
#   例）
#   ('無　' + (' '.join(map(str, no_mark_ids)) if no_mark_ids else '—'))
#
# ・以降のロジックでは「β」への参照を残さないこと（Noneチェック含め全削除OK）
#   もし `if i != result_marks.get("β")` のような行が残っていたら、単に削除してください。


if "α" not in result_marks:
    used_now = set(result_marks.values())
    pool = [i for i in USED_IDS if i not in used_now]
    if pool:
        alpha_pick = pool[-1]
        result_marks["α"] = alpha_pick
        reasons[alpha_pick] = reasons.get(alpha_pick, "α（フォールバック：禁止条件全滅→最弱を採用）")


# =========================
#  Tesla369｜出力統合・最終ブロック（安定版・重複なし / 3車ライン厚め対応）
# =========================

# ---------- 基本ヘルパ ----------
def _t369_norm(s) -> str:
    return (str(s) if s is not None else "").replace("　", " ").strip()

def _t369_safe_mean(xs, default: float = 0.0) -> float:
    try:
        return sum(xs) / len(xs) if xs else default
    except Exception:
        return default

# ---------- 文脈→ライン/印/スコア復元 ----------
def _t369_parse_lines_from_context() -> List[List[int]]:
    # _groups 優先
    try:
        _gs = globals().get("_groups") or []
        if _gs:
            out: List[List[int]] = []
            for g in _gs:
                ln = [int(x) for x in g if str(x).strip()]
                if ln: out.append(ln)
            if out: return out
    except Exception:
        pass
    # line_inputs（例："16","524","37"...）
    try:
        arr = [_t369_norm(x) for x in (globals().get("line_inputs") or []) if _t369_norm(x)]
        out: List[List[int]] = []
        for s in arr:
            nums = [int(ch) for ch in s if ch.isdigit()]
            if nums: out.append(nums)
        return out
    except Exception:
        return []

def _t369_lines_str(lines: List[List[int]]) -> str:
    return " ".join("".join(str(n) for n in ln) for ln in lines)

def _t369_buckets(lines: List[List[int]]) -> Dict[int, str]:
    m: Dict[int, str] = {}
    lid = 0
    for ln in lines:
        if len(ln) == 1:
            m[ln[0]] = f"S{ln[0]}"
        else:
            lid += 1
            for n in ln: m[n] = f"L{lid}"
    return m

# ライン
_lines_list: List[List[int]] = _t369_parse_lines_from_context()
lines_str: str = globals().get("lines_str") or _t369_lines_str(_lines_list)

# 印（result_marks → {"◎":3,...}）
_result_marks_raw = (globals().get("result_marks", {}) or {})
marks: Dict[str, int] = {}
for k, v in _result_marks_raw.items():
    m = re.search(r"\d+", str(v))
    if m:
        try: marks[str(k)] = int(m.group(0))
        except Exception: pass

# スコア（race_t / USED_IDS）
race_t   = dict(globals().get("race_t", {}) or {})
USED_IDS = list(globals().get("USED_IDS", []) or [])

def _t369_num(v) -> float:
    try: return float(v)
    except Exception:
        try: return float(str(v).replace("%","").strip())
        except Exception: return 0.0

def _t369_get_score_from_entry(e: Any) -> float:
    if isinstance(e, (int, float)): return float(e)
    if isinstance(e, dict):
        for k in ("偏差値","hensachi","dev","score","sc","S","s","val","value"):
            if k in e: return _t369_num(e[k])
    return 0.0

scores: Dict[int, float] = {}
ids_source = USED_IDS[:] or [n for ln in _lines_list for n in ln]
for n in ids_source:
    e = race_t.get(n, race_t.get(int(n), race_t.get(str(n), {})))
    scores[int(n)] = _t369_get_score_from_entry(e)
for n in [x for ln in _lines_list for x in ln]:
    scores.setdefault(int(n), 0.0)


def _t369_line_core_strength(
    mem,
    scores_map,
    singleton_scale: float = 0.70,
    default_score: float = 50.0,
) -> float:
    """
    ライン人数に左右されない流れ用ライン強度。

    ・先頭=1.00、番手=0.72、3番手以降=0.55（既存の位置係数）
    ・重み合計で割るため、2車/3車/4車で人数そのものの加点は発生しない
    ・単騎は従来の抑制係数0.70を維持
    """
    members = []
    for x in (mem or []):
        try:
            members.append(int(x))
        except Exception:
            continue
    if not members:
        return 0.0

    def _score(car: int) -> float:
        try:
            return float((scores_map or {}).get(int(car), float(default_score)))
        except Exception:
            return float(default_score)

    if len(members) == 1:
        return _score(members[0]) * float(singleton_scale)

    weights = [1.00, 0.72] + [0.55] * max(0, len(members) - 2)
    weighted_sum = sum(_score(car) * w for car, w in zip(members, weights))
    weight_total = sum(weights)
    return weighted_sum / weight_total if weight_total > 0.0 else 0.0



def _t369_two_car_equivalent_strength(
    mem,
    scores_map,
    default_score: float = 0.0,
) -> float:
    """ライン／単騎を同じ2車換算で比較する勢力値。

    ・2車以上のライン：ライン内スコア上位2車の合計
    ・単騎：本人スコア×2
    ・3番手以降はライン人数加点に使わない
    """
    members = []
    for value in (mem or []):
        try:
            car = int(value)
        except Exception:
            continue
        if car not in members:
            members.append(car)

    if not members:
        return 0.0

    def _score(car: int) -> float:
        for key in (car, str(car)):
            try:
                if key in (scores_map or {}):
                    value = float((scores_map or {}).get(key, default_score) or default_score)
                    return value if math.isfinite(value) else float(default_score)
            except Exception:
                continue
        return float(default_score)

    values = sorted((_score(car) for car in members), reverse=True)
    if len(values) == 1:
        return float(values[0]) * 2.0
    return float(values[0]) + float(values[1])


def _build_line_two_car_strength_map(lines, scores_map):
    """ラインキー（例: '127'）→2車換算勢力の辞書を作る。

    v292:
    ・「補充出走」がライン内に1人以上いれば、そのライン／単騎の勢力だけ0.98倍。
    ・同一ラインに複数チェックがあっても減額は1回だけ。
    ・個人KO使用スコア自体は変更しない。
    """
    out = {}
    supplement_map = globals().get("supplement_comment", {}) or {}
    for line in _normalize_lines(lines):
        key = "".join(str(int(car)) for car in line)
        if not key:
            continue
        strength = _t369_two_car_equivalent_strength(
            line,
            scores_map,
            default_score=0.0,
        )
        if _line_comment_checked(supplement_map, line):
            strength *= float(SUPPLEMENT_LINE_FACTOR)
        out[key] = float(strength)
    return out


# ---------- 流れ指標（簡潔・安定版） ----------
# ---------- 流れ指標（簡潔・安定版） ----------
def compute_flow_indicators(lines_str, marks, scores):
    parts = [_t369_norm(p) for p in str(lines_str).split() if _t369_norm(p)]
    lines = [[int(ch) for ch in p if ch.isdigit()] for p in parts if any(ch.isdigit() for ch in p)]
    if not lines:
        return {
            "VTX": 0.0, "FR": 0.0, "U": 0.0,
            "note": "【流れ未循環】ラインなし → ケン",
            "waves": {}, "vtx_bid": "", "lines": [], "dbg": {},
            "FR_line": [], "VTX_line": [], "U_line": []
        }

    buckets = _t369_buckets(lines)
    bucket_to_members = {buckets[ln[0]]: ln for ln in lines}

    def mean(xs, d=0.0):
        try:
            return sum(xs) / len(xs) if xs else d
        except Exception:
            return d

    def avg_score(mem):
        # v259: ライン人数の単純加点を排除し、位置係数で正規化した同一強度を使用
        return _t369_line_core_strength(mem, scores)

    muA = mean([avg_score(ln) for ln in lines], 50.0) / 100.0
    star_id = marks.get("◎", -999)
    none_id = marks.get("無", -999)

    def est(mem):
        A = max(10.0, min(avg_score(mem), 90.0)) / 100.0
        if star_id in mem:
            phi0, d = -0.8, +1
        elif none_id in mem:
            phi0, d = +0.8, -1
        else:
            phi0, d = +0.2, +1
        phi = phi0 + 1.2 * (A - muA)
        return A, phi, d

    def S_end(A, phi, t=0.9, f=0.9, gamma=0.12):
        return A * math.exp(-gamma * t) * (
            2 * math.pi * f * math.cos(2 * math.pi * f * t + phi)
            - gamma * math.sin(2 * math.pi * f * t + phi)
        )

    waves = {}
    for bid, mem in bucket_to_members.items():
        A, phi, d = est(mem)
        waves[bid] = {"A": A, "phi": phi, "d": d, "S": S_end(A, phi, t=0.9)}

    def I(bi, bj):
        if not bi or not bj or bi not in waves or bj not in waves:
            return 0.0
        return math.cos(waves[bi]["phi"] - waves[bj]["phi"])

    # ★v259 順流/逆流：人数ではなく正規化ライン強度で決める
    def line_strength(bid: str) -> float:
        mem = bucket_to_members.get(bid, [])
        return float(_t369_line_core_strength(mem, scores))

    all_buckets = list(bucket_to_members.keys())
    b_star = max(all_buckets, key=lambda bid: (line_strength(bid), bid))
    cand_buckets = [bid for bid in all_buckets if bid != b_star]
    b_none = min(cand_buckets, key=lambda bid: (line_strength(bid), bid)) if cand_buckets else ""

    # --- VTX ---
    vtx_list = []
    for bid, mem in bucket_to_members.items():
        if bid in (b_star, b_none):
            continue
        if waves.get(bid, {}).get("S", -1e9) < -0.02:
            continue
        wA = 0.5 + 0.5 * waves[bid]["A"]
        v = (0.6 * abs(I(bid, b_star)) + 0.4 * abs(I(bid, b_none))) * wA
        vtx_list.append((v, bid))
    vtx_list.sort(reverse=True, key=lambda x: x[0])
    VTX = vtx_list[0][0] if vtx_list else 0.0
    VTX_bid = vtx_list[0][1] if vtx_list else ""

    # --- FR ---
    ws, wn = waves.get(b_star, {}), waves.get(b_none, {})

    def S_point(w, t=0.95, f=0.9, gamma=0.12):
        if not w:
            return 0.0
        A, phi = w.get("A", 0.0), w.get("phi", 0.0)
        return A * math.exp(-gamma * t) * (
            2 * math.pi * f * math.cos(2 * math.pi * f * t + phi)
            - gamma * math.sin(2 * math.pi * f * t + phi)
        )

    blend_star = 0.6 * S_point(ws) + 0.4 * ws.get("S", 0.0)
    blend_none = 0.6 * S_point(wn) + 0.4 * wn.get("S", 0.0)

    def sig(x, k=3.0):
        try:
            return 1.0 / (1.0 + math.exp(-k * x))
        except OverflowError:
            return 0.0 if x < 0 else 1.0

    sd_raw = (sig(-blend_star, 3.0) - 0.5) * 2.0
    nu_raw = (sig(blend_none, 3.0) - 0.5) * 2.0
    sd = max(0.0, sd_raw)
    nu = max(0.05, nu_raw)
    FR = sd * nu

    # --- U ---
    vtx_vals = [v for v, _ in vtx_list] or [0.0]
    vtx_mu = _t369_safe_mean(vtx_vals, 0.0)
    vtx_sd = (_t369_safe_mean([(x - vtx_mu) ** 2 for x in vtx_vals], 0.0)) ** 0.5
    vtx_hi = max(0.60, vtx_mu + 0.35 * vtx_sd)
    VTX_high = 1.0 if VTX >= vtx_hi else 0.0

    S_max = max(1e-6, max(abs(w["S"]) for w in waves.values()))
    S_noneN = max(0.0, wn.get("S", 0.0)) / S_max
    U_raw = sig(I(b_none, b_star), k=2.0)
    U = max(0.05, (0.6 * U_raw + 0.4 * S_noneN) * (1.0 if VTX_high > 0 else 0.8))

    def label(bid):
        mem = bucket_to_members.get(bid, [])
        return "".join(map(str, mem)) if mem else "—"

    note = "\n".join([
        f"【順流】◎ライン {label(b_star)}：失速危険 {'高' if FR >= 0.15 else ('中' if FR >= 0.05 else '低')}",
        f"【渦】候補ライン：{label(VTX_bid)}（VTX={VTX:.2f}）",
        f"【逆流】無ライン {label(b_none)}：U={U:.2f}（※判定基準内）",
    ])

    dbg = {
        "blend_star": blend_star,
        "blend_none": blend_none,
        "sd": sd,
        "nu": nu,
        "vtx_hi": vtx_hi,
        "line_strength_method": "normalized_role_weighted_average",
        "line_strengths": {
            label(bid): round(float(line_strength(bid)), 6)
            for bid in all_buckets
        },
    }

    # ★パッチ2：内部で使ったラインを返す
    def members_of(bid: str) -> list[int]:
        return list(bucket_to_members.get(bid, []) or [])

    FR_line = members_of(b_star)
    VTX_line = members_of(VTX_bid)
    U_line = members_of(b_none)

    return {
        "VTX": VTX,
        "FR": FR,
        "U": U,
        "note": note,
        "waves": waves,
        "vtx_bid": VTX_bid,
        "lines": lines,
        "dbg": dbg,
        "FR_line": FR_line,
        "VTX_line": VTX_line,
        "U_line": U_line,
    }


# === v2.3: 相手4枠ロジック（3車厚め“強制保証”＋3番手保証(帯)＋U高域でも最大2枚まで許容）===


# === /v2.3 ===


# === PATCH（generate_tesla_bets の直前に挿入）==============================
# 前提：ファイル上部に import re があるならここでは不要（無ければ追加）
# 前提：typing を上で import 済みならここでは不要（無ければ追加）

# 軸選定用（generate_tesla_bets から呼ばれる）
# ---- 相手4枠ロジック v2.3（3車厚め“強制保証”＋3番手保証(帯)＋U高域でも最大2枚許容）----
# === /PATCH ==============================================================


# ======================= T369｜FREE-ONLY 完全置換ブロック（精簡版） =======================

# ---- 小ヘルパ（ローカル名で衝突回避） -----------------------------------------
def _free_fmt_nums(arr):
    if isinstance(arr, list):
        return "".join(str(x) for x in arr) if arr else "—"
    return "—"

# --- 3区分バンド（短評で使うなら残す） ---
def _band3_fr(fr: float) -> str:
    if fr >= 0.61: return "不利域"
    if fr >= 0.46: return "標準域"
    return "有利域"

def _band3_vtx(v: float) -> str:
    if v > 0.60:  return "不利域"
    if v >= 0.52: return "標準域"
    return "有利域"

def _band3_u(u: float) -> str:
    if u > 0.65:  return "不利域"
    if u >= 0.55: return "標準域"
    return "有利域"

# --- 優位/互角/混戦 判定（必要なら残す） ---
def infer_eval_with_share(fr_v: float, vtx_v: float, u_v: float, share_pct: float | None) -> str:
    fr_low, fr_high = 0.40, 0.60
    vtx_strong, u_strong = 0.60, 0.65
    share_lo, share_hi = 25.0, 33.0  # %
    if (fr_v > fr_high) and (vtx_v <= vtx_strong) and (u_v <= u_strong) and (share_pct is not None and share_pct >= share_hi):
        return "優位"
    if (fr_v < fr_low) or ((vtx_v > vtx_strong) and (u_v > u_strong)) or (share_pct is not None and share_pct <= share_lo):
        return "混戦"
    return "互角"

# ============================================================
# /T369｜FREE-ONLY 出力一括ブロック（券種コード完全撤去 + 0.000連発対策 + KO統一）
# ============================================================

def _normalize_lines(_lines):
    """
    入力 lines を必ず [[2,4],[5,7,1]...] の形にする
    - "24" / 24 / [24] / [2,4] どれでもOK（数字だけ抜いて桁分解）
    """
    out = []
    for ln in (_lines or []):
        if ln is None:
            continue
        s = "".join(ch for ch in str(ln) if ch.isdigit())
        if not s:
            continue
        out.append([int(ch) for ch in s])
    return out

# --- v294：ライン値は「ライン上位2車合計／単騎2倍」の2車換算勢力比で作る ---
def _build_line_fr_map_v282(lines, scores_map, FRv=None):
    """
    v294:
    レース全体FRとは切り離し、ライン／単騎の2車換算勢力を
    全ライン合計1.000の相対シェアへ正規化して返す。

    FRv は旧呼び出し互換のため受け取るが、勢力比計算には使用しない。
    """
    normalized_lines = _normalize_lines(lines)
    if not normalized_lines:
        return {}

    strength_map = _build_line_two_car_strength_map(normalized_lines, scores_map)
    total = sum(float(value or 0.0) for value in strength_map.values())

    if total <= 0.0:
        equal_share = 1.0 / len(normalized_lines)
        return {
            "".join(map(str, line)): equal_share
            for line in normalized_lines
        }

    return {
        key: float(value or 0.0) / total
        for key, value in strength_map.items()
    }


# --- v283：2車換算勢力上位3組だけを三流れ代表へ割り当てる ---
def _v283_build_top3_strength_zones(line_items):
    """
    全ライン／単騎を2車換算勢力比（line_items[*]['fr']）で並べ、
    上位3組だけを順流・渦・逆流の代表にする。

    ・旧FR／旧渦／旧逆流の対応は「流れ名の割当」にだけ使う。
    ・H主導はタグ表示に残すが、勢力4位以下を代表へ繰り上げない。
    ・旧対応で決め切れない場合は、勢力1位→順流、2位→渦、3位→逆流
      に近い割当を採用する。
    """
    rows = sorted(
        [dict(item or {}) for item in (line_items or []) if (item or {}).get("line")],
        key=lambda item: (
            -float(item.get("fr", 0.0) or 0.0),
            "".join(str(int(x)) for x in (item.get("line", []) or [])),
        ),
    )

    zone_names = ("順流域", "渦域", "逆流域")
    style_flags = {
        "順流域": "is_fr",
        "渦域": "is_vtx",
        "逆流域": "is_u",
    }

    def _tags(item):
        tags = []
        if bool(item.get("is_fr")):
            tags.append("◎")
        if bool(item.get("is_h")):
            tags.append("H主導")
        if bool(item.get("is_vtx")):
            tags.append("旧渦")
        if bool(item.get("is_u")):
            tags.append("旧逆流")
        return tags

    def _origin(item):
        if bool(item.get("is_fr")):
            return "順流"
        if bool(item.get("is_vtx")):
            return "渦"
        if bool(item.get("is_u")):
            return "逆流"
        return ""

    def _zone_item(item):
        return {
            "line": list(item.get("line", []) or []),
            "fr": float(item.get("fr", 0.0) or 0.0),
            "tags": _tags(item),
            "sort_score": float(item.get("fr", 0.0) or 0.0),
        }

    top = rows[:3]
    lower = rows[3:]
    zones = {name: [] for name in zone_names}

    # 上位3組と流れ名の全割当を比較し、旧対応一致を最優先する。
    # 同点時は勢力順位と 順流→渦→逆流 の自然な対応を優先する。
    if top:
        best = None
        n = len(top)
        for assigned_zones in permutations(zone_names, n):
            match_count = 0
            natural_distance = 0
            for row_index, (item, zone_name) in enumerate(zip(top, assigned_zones)):
                if bool(item.get(style_flags[zone_name])):
                    match_count += 1
                natural_distance += abs(row_index - zone_names.index(zone_name))
            score = (match_count, -natural_distance)
            if best is None or score > best[0]:
                best = (score, assigned_zones)

        for item, zone_name in zip(top, best[1] if best else zone_names[:len(top)]):
            zones[zone_name] = [_zone_item(item)]

    other_items = []
    for item in lower:
        copied = _zone_item(item)
        copied["origin_zone"] = _origin(item)
        other_items.append(copied)

    return zones, other_items

# ---------- 3) 安全ラッパ（券種なし：flowだけ） ----------
def _safe_flow(lines_str, marks, scores):
    try:
        fr = compute_flow_indicators(lines_str, marks, scores)
        return fr if isinstance(fr, dict) else {}
    except Exception:
        return {}


def _v265_compact_line_zone_representatives(zones, fmt_line=None):
    """
    順流域・渦域・逆流域を各1代表へ圧縮し、余剰ラインを
    「その他（3列目候補）」として返す。

    前段のゾーン判定・v235の3枠補完で確定した並び順を尊重し、
    各ゾーンの先頭だけを代表に残す。余剰ラインは流れ比率へ加算しない。
    """
    zone_names = ("順流域", "渦域", "逆流域")
    compacted = {name: list((zones or {}).get(name, []) or []) for name in zone_names}
    other_items = []

    for zone_name in zone_names:
        items = list(compacted.get(zone_name, []) or [])
        if not items:
            compacted[zone_name] = []
            continue

        compacted[zone_name] = [items[0]]
        origin = zone_name.replace("域", "")
        for item in items[1:]:
            copied = dict(item or {})
            copied["origin_zone"] = origin
            other_items.append(copied)

    def _line_key(item):
        return "".join(ch for ch in str((item or {}).get("line", "")) if ch.isdigit())

    representative_keys = {
        _line_key(item)
        for zone_name in zone_names
        for item in (compacted.get(zone_name, []) or [])
        if _line_key(item)
    }

    unique_other = []
    seen = set()
    for item in other_items:
        key = _line_key(item)
        if not key or key in representative_keys or key in seen:
            continue
        seen.add(key)
        unique_other.append(item)

    def _fmt(item):
        line = (item or {}).get("line", [])
        if callable(fmt_line):
            try:
                return str(fmt_line(line))
            except Exception:
                pass
        return "".join(ch for ch in str(line) if ch.isdigit())

    unique_other.sort(
        key=lambda item: (
            -float((item or {}).get("fr", 0.0) or 0.0),
            _fmt(item),
        )
    )
    return compacted, unique_other

# ===================== 4) 出力本体（券種なし・一括置換） =====================
try:
    import math

    # --- note_sections を必ず用意 ---
    ns = globals().get("note_sections", None)
    if not isinstance(ns, list):
        ns = []
        globals()["note_sections"] = ns
    note_sections = ns

    # ---- flow 作成 ----
    _flow = _safe_flow(
        globals().get("lines_str", ""),
        globals().get("marks", {}),
        globals().get("scores", {}),
    )
    globals()["_flow"] = _flow  # 後段参照用に保持

    # ---- 値の確定 ----
    FRv = float(_flow.get("FR", 0.0) or 0.0)
    VTXv = float(_flow.get("VTX", 0.0) or 0.0)
    Uv = float(_flow.get("U", 0.0) or 0.0)

    all_lines = list(_flow.get("lines") or [])
    all_lines = _normalize_lines(all_lines)  # ここで必ず正規化
    globals()["all_lines"] = all_lines

    # ---- レース名 ----
    venue = str(globals().get("track") or globals().get("place") or "").strip()
    race_no = str(globals().get("race_no") or "").strip()
    if venue or race_no:
        _rn = race_no if (race_no.endswith("R") or race_no == "") else f"{race_no}R"
        note_sections.append(f"{venue}{_rn}")
        note_sections.append("")

    # =========================================================
    # KO母集団スコア（v_final > v_wo > scores）で統一
    # =========================================================
    def _as_int_float_map(m):
        out = {}
        if not isinstance(m, dict):
            return out
        for k, v in m.items():
            try:
                kk = int(k)
                vv = float(v)
                if math.isfinite(vv):
                    out[kk] = vv
            except Exception:
                pass
        return out

    v_final_map = _as_int_float_map(globals().get("v_final"))
    v_wo_map = _as_int_float_map(globals().get("v_wo"))
    scores_map = _as_int_float_map(globals().get("scores"))

    score_map = dict(v_final_map or v_wo_map or scores_map or {})

    # active_cars を必ず含める（欠けを防ぐ）
    active_cars = [int(x) for x in (globals().get("active_cars") or []) if str(x).isdigit()]
    for n in active_cars:
        score_map.setdefault(int(n), 0.0)

   

        # =========================================================
    # KO母集団スコア補正：ライン3番手以降・H0/B0の過大評価抑制
    # ※脚質名に依存しない版。「追」ではなく「マーク」扱いでも効く。
    # =========================================================
    try:
        _line_def = globals().get("line_def", {})
        _H = globals().get("H", {})
        _B = globals().get("B", {})

        for _n in list(score_map.keys()):
            _car = int(_n)

            _role = role_in_line(_car, _line_def) if isinstance(_line_def, dict) else "single"

            _h_val = float(_H.get(_car, _H.get(str(_car), 0)) or 0)
            _b_val = float(_B.get(_car, _B.get(str(_car), 0)) or 0)

            # 例：364 の 4番 = thirdplus、H0、B0 → 必ず減点
            if _role == "thirdplus":
                if _h_val == 0 and _b_val == 0:
                    score_map[_n] = float(score_map[_n]) - 0.15
                else:
                    score_map[_n] = float(score_map[_n]) - 0.08

    except Exception as _e:
        note_sections.append(f"※KO母集団補正エラー：{_e}")

    score_map_before_last_half = dict(score_map)
    globals()["score_map_before_last_half"] = dict(score_map_before_last_half)

    # =========================================================
    # ラスト半周補正：自力粘り・番手差し
    # ※既存のKO母集団スコアに後付けする
    # =========================================================
    try:
        _line_def = globals().get("line_def", {})
        _H = globals().get("H", {})
        _B = globals().get("B", {})
        _kaku = globals().get("kaku", {})
        _tenscore = globals().get("tenscore", globals().get("tenscores", {}))

        # 競走得点の取り出し
        def _get_num_from_map(_mp, _car, _default=0.0):
            try:
                if isinstance(_mp, dict):
                    return float(_mp.get(int(_car), _mp.get(str(_car), _default)) or _default)
            except Exception:
                pass
            return float(_default)

        _race_scores = []
        for _n in active_cars:
            _v = _get_num_from_map(_tenscore, _n, 0.0)
            if _v > 0:
                _race_scores.append(_v)

        _race_avg_tenscore = float(np.mean(_race_scores)) if _race_scores else 0.0
        _last_half_bonus_map = {}
        _last_half_reason_map = {}
        
                # -------------------------------------------------
        # ラスト半周補正用：レース内順位マップ
        # 上位1/3判定用。7車なら3位以内。
        # -------------------------------------------------
        _active_list = [int(x) for x in active_cars]
        _top_third_limit = int(math.ceil(len(_active_list) / 3.0)) if _active_list else 3
        _top_third_limit = max(1, _top_third_limit)

        # 競走得点順位
        _race_score_rank_map = {}
        _ten_pairs = []
        for _n in _active_list:
            _v = _get_num_from_map(_tenscore, _n, 0.0)
            _ten_pairs.append((int(_n), float(_v)))

        _ten_pairs_sorted = sorted(_ten_pairs, key=lambda x: (-x[1], x[0]))
        for _idx, (_car2, _v2) in enumerate(_ten_pairs_sorted, start=1):
            _race_score_rank_map[int(_car2)] = int(_idx)

        # KO順位・展開順位
        # この時点の score_map_before_last_half は「ラスト半周補正前」のスコア
        _ko_score_rank_map = {}
        _ko_pairs_sorted = sorted(
            [(int(k), float(v)) for k, v in score_map_before_last_half.items()],
            key=lambda x: (-x[1], x[0])
        )
        for _idx, (_car2, _v2) in enumerate(_ko_pairs_sorted, start=1):
            _ko_score_rank_map[int(_car2)] = int(_idx)

        _tenkai_score_rank_map = dict(_ko_score_rank_map)

        # 順流・渦・逆流の複数上位は次段階用
        _scenario_top_count_map = globals().get("scenario_top_count_map", {})
        if not isinstance(_scenario_top_count_map, dict):
            _scenario_top_count_map = {}

        for _n in list(score_map.keys()):
            _car = int(_n)

            # ライン内の役割
            _role = role_in_line(_car, _line_def) if isinstance(_line_def, dict) else "single"

            # 同ライン先頭の競走得点
            _leader = _car
            try:
                if isinstance(_line_def, dict):
                    for _gid, _mem in _line_def.items():
                        _mem2 = [int(x) for x in _mem]
                        if _car in _mem2 and _mem2:
                            _leader = int(_mem2[0])
                            break
            except Exception:
                _leader = _car

            _car_ten = _get_num_from_map(_tenscore, _car, 0.0)
            _leader_ten = _get_num_from_map(_tenscore, _leader, _car_ten)

            _h_val = _get_num_from_map(_H, _car, 0.0)
            _b_val = _get_num_from_map(_B, _car, 0.0)

            # kakuは現在の入力仕様では使わない。
            # 関数互換用に空文字で渡す。
            _style = ""

            # H主導ラインの3番手以降かどうか
            _is_h_lead_thirdplus = False
            try:
                _h_members = []
                if home_lead_gid is not None and isinstance(_line_def, dict):
                    _h_members = [int(x) for x in _line_def.get(home_lead_gid, [])]

                if (
                    len(_h_members) >= 3
                    and _role == "thirdplus"
                    and _car in _h_members[2:]
                ):
                    _is_h_lead_thirdplus = True

            except Exception:
                _is_h_lead_thirdplus = False

            # ---------------------------------------------
            # ラスト半周用：個人成績率
            # x1 / x2 / x3 / x_out から
            # 1着率・2着内率・3着内率を作る
            # ---------------------------------------------
            _p1_rate = None
            _p2_rate = None
            _p3_rate = None

            try:
                _x1 = globals().get("x1", {})
                _x2 = globals().get("x2", {})
                _x3 = globals().get("x3", {})
                _xo = globals().get("x_out", {})

                _n1 = float(_x1.get(_car, _x1.get(str(_car), 0)) or 0)
                _n2 = float(_x2.get(_car, _x2.get(str(_car), 0)) or 0)
                _n3 = float(_x3.get(_car, _x3.get(str(_car), 0)) or 0)
                _no = float(_xo.get(_car, _xo.get(str(_car), 0)) or 0)

                _total = _n1 + _n2 + _n3 + _no

                if _total > 0:
                    _p1_rate = _n1 / _total
                    _p2_rate = (_n1 + _n2) / _total
                    _p3_rate = (_n1 + _n2 + _n3) / _total

            except Exception:
                _p1_rate = None
                _p2_rate = None
                _p3_rate = None

            _bonus, _reasons = calc_last_half_role_bonus(
                role=_role,
                kaku=_style,
                tenscore=_car_ten,
                leader_tenscore=_leader_ten,
                race_avg_tenscore=_race_avg_tenscore,
                h_count=_h_val,
                b_count=_b_val,
                race_score_rank=_race_score_rank_map.get(_car),
                ko_score_rank=_ko_score_rank_map.get(_car),
                tenkai_score_rank=_tenkai_score_rank_map.get(_car),
                top_third_limit=_top_third_limit,
                scenario_top_count=int(_scenario_top_count_map.get(_car, 0) or 0),
                p1_rate=_p1_rate,
                p2_rate=_p2_rate,
                p3_rate=_p3_rate,
            )

            _last_half_bonus_map[_car] = float(_bonus)
            _last_half_reason_map[_car] = list(_reasons)

            score_map[_car] = float(score_map.get(_car, 0.0)) + float(_bonus)

    


            # -------------------------------------------------
        # H主導ライン3番手以降：3着内率40%以上なら最低4番手評価まで床上げ
        # -------------------------------------------------
        THIRDPLUS_TOP3_RATE_MIN = 0.40
        THIRDPLUS_FLOOR_RANK = 4
        THIRDPLUS_FLOOR_EPS = 0.001

        def _normalize_rate_0to1(v):
            try:
                x = float(v)
                if x > 1.0:
                    x = x / 100.0
                return x
            except Exception:
                return None

        def _get_top3_rate_for_car(_car_no):
            """
            車番ごとの3着内率を取得する。
            変数名が多少違っても拾えるように、候補名とglobals内のdictを探す。
            値は 0.40 / 40.0 のどちらでも対応。
            """
            _car_no = int(_car_no)

            # よくありそうな名前を優先
            _candidate_names = [
                "top3_rate_map",
                "in3_rate_map",
                "pTop3_map",
                "ptop3_map",
                "car_top3_rate_map",
                "car_in3_rate_map",
                "top3_map",
                "in3_map",
                "P_TOP3_MAP",
                "IN3_RATE_MAP",
            ]

            for _name in _candidate_names:
                _obj = globals().get(_name, None)
                if isinstance(_obj, dict):
                    _v = _obj.get(_car_no, _obj.get(str(_car_no), None))
                    _r = _normalize_rate_0to1(_v)
                    if _r is not None:
                        return _r

            # 名前が違う場合の保険：globals内の「top3 / in3 / 3着」系dictを探索
            try:
                for _name, _obj in globals().items():
                    _lname = str(_name).lower()
                    if not isinstance(_obj, dict):
                        continue

                    if not (
                        "top3" in _lname
                        or "in3" in _lname
                        or "p_top3" in _lname
                        or "3着" in str(_name)
                        or "三着" in str(_name)
                    ):
                        continue

                    _v = _obj.get(_car_no, _obj.get(str(_car_no), None))
                    _r = _normalize_rate_0to1(_v)
                    if _r is not None:
                        return _r
            except Exception:
                pass

            return None



        globals()["last_half_bonus_map"] = _last_half_bonus_map
        globals()["last_half_reason_map"] = _last_half_reason_map
        globals()["score_map_last_half_applied"] = dict(score_map)

    except Exception as _e:
        note_sections.append(f"※ラスト半周補正エラー：{_e}")

    # =========================================================
    # v178：開催場決まり手補正（常時適用・雨天補正とは別枠）
    # 入力された1着/2着決まり手率を、役割別の小幅ptへ変換して加算。
    # =========================================================
    try:
        _vk_stats = globals().get("VENUE_KIMARITE_STATS", st.session_state.get("VENUE_KIMARITE_STATS", {}))
        _line_def_for_vk = globals().get("line_def", {})
        _before_vk_score_map = dict(score_map)

        score_map, _vk_role_bonus_map, _vk_reliability, _vk_detail, _vk_reason_map = _apply_venue_kimarite_to_score_map(
            score_map=score_map,
            line_def=_line_def_for_vk,
            stats=_vk_stats,
        )

        globals()["score_map_before_venue_kimarite"] = dict(_before_vk_score_map)
        globals()["score_map_venue_kimarite_applied"] = dict(score_map)
        globals()["venue_kimarite_role_bonus_map"] = dict(_vk_role_bonus_map)
        globals()["venue_kimarite_reliability"] = float(_vk_reliability)
        globals()["venue_kimarite_detail"] = dict(_vk_detail or {})
        globals()["venue_kimarite_reason_map"] = dict(_vk_reason_map)

    except Exception as _e:
        note_sections.append(f"※開催場決まり手補正エラー：{_e}")

    # 0/None/NaN の床値補完
    vals_pos = [
        float(v) for v in score_map.values()
        if isinstance(v, (int, float)) and float(v) > 0.0 and math.isfinite(float(v))
    ]

    _floor = min(vals_pos) if vals_pos else 1e-6

    for k in list(score_map.keys()):
        try:
            v = float(score_map[k])
            if (not math.isfinite(v)) or v <= 0.0:
                score_map[k] = float(_floor)
        except Exception:
            score_map[k] = float(_floor)

    globals()["score_map"] = score_map  # 後段参照用に保持

    # =========================================================
    # v294：ライン／単騎を2車換算し、合計1.000の勢力比へ正規化
    # ・2車以上のライン＝ライン内KO使用スコア上位2車の合計
    # ・単騎＝本人のKO使用スコア×2
    # ・レース全体FRは掛けず、独立値として保持する
    # =========================================================
    try:
        line_two_car_strength_map = _build_line_two_car_strength_map(
            all_lines,
            score_map,
        )
        line_fr_map = _build_line_fr_map_v282(
            all_lines,
            score_map,
        )
    except Exception:
        line_two_car_strength_map = {}
        line_fr_map = {}

    globals()["RACE_FR_RAW"] = float(FRv)
    globals()["LINE_TWO_CAR_STRENGTH_MAP"] = dict(line_two_car_strength_map)
    globals()["LINE_STRENGTH_SHARE_MAP"] = dict(line_fr_map)
    globals()["line_fr_map"] = dict(line_fr_map)  # 旧後段互換：中身は正規化勢力比

    def _line_key(ln):
        try:
            if not ln:
                return ""
            return "".join(str(int(x)) for x in ln if str(x).isdigit())
        except Exception:
            return "".join(ch for ch in str(ln) if ch.isdigit())

    def _lfr(ln):
        try:
            return float(line_fr_map.get(_line_key(ln), 0.0) or 0.0)
        except Exception:
            return 0.0
    # =========================================================
    # 展開評価（share_pct は「順流ライン」基準）
    # =========================================================
    FR_line = _flow.get("FR_line") or []
    VTX_line = _flow.get("VTX_line") or []
    U_line = _flow.get("U_line") or []

    FR_line = _normalize_lines([FR_line])[0] if FR_line else []
    VTX_line = _normalize_lines([VTX_line])[0] if VTX_line else []
    U_line = _normalize_lines([U_line])[0] if U_line else []

    globals()["FR_line"] = FR_line
    globals()["VTX_line"] = VTX_line
    globals()["U_line"] = U_line

    # =========================================================
    # 渦ラインを必ず埋める（空なら自動選定）
    # ルール：FR_line / U_line 以外で、想定FRが最大のラインを渦にする
    # =========================================================
    if (not VTX_line) or (_lfr(VTX_line) <= 0.0):
        _cand = []
        for ln in (all_lines or []):
            if not ln:
                continue
            if ln == FR_line or ln == U_line:
                continue
            _cand.append(ln)
        if _cand:
            VTX_line = max(_cand, key=lambda x: _lfr(x))
            globals()["VTX_line"] = VTX_line

    axis_line = FR_line if FR_line else (all_lines[0] if all_lines else [])
    axis_line_fr = float(line_fr_map.get(_line_key(axis_line), 0.0) or 0.0)
    total_fr = sum(float(v or 0.0) for v in line_fr_map.values()) if isinstance(line_fr_map, dict) else 0.0
    share_pct = (axis_line_fr / total_fr * 100.0) if (total_fr > 1e-12 and axis_line) else None

    note_sections.append(f"展開評価：{infer_eval_with_share(FRv, VTXv, Uv, share_pct)}")
    try:
        note_sections.append(f"ヴェロビ想定隊列　{home_line_text}")
        _single_follow_map = dict(globals().get("SINGLE_FOLLOW_BONUS_MAP", {}) or {})
        if _single_follow_map:
            _single_follow_text = "／".join(
                f"{int(car)}（+{float(bonus):.2f}）"
                for car, bonus in sorted(_single_follow_map.items(), key=lambda item: int(item[0]))
            )
            note_sections.append(f"単騎追走補正　{_single_follow_text}")
    except Exception:
        pass
    note_sections.append("")

    # ---- 時刻・クラス ----
    race_time = str(globals().get("race_time", "") or "")
    race_class = str(globals().get("race_class", "") or "")
    hdr = f"{race_time}　{race_class}".strip()
    if hdr:
        note_sections.append(hdr)

        # ---- H主導ライン表示 ----
    line_inputs = globals().get("line_inputs", [])
    if isinstance(line_inputs, list) and any(str(x).strip() for x in line_inputs):
        try:
            note_sections.append(f"H主導ライン　{home_top_line}")
        except Exception:
            pass

    note_sections.append("")

    # =========================================================
    # ライン勢力比（順流/渦/逆流 + その他）表示  ※合計1.000
    # =========================================================
    def _fmt_line(ln):
        try:
            f = globals().get("_free_fmt_nums")
            if callable(f):
                return f(ln)
        except Exception:
            pass
        return "".join(map(str, ln)) if isinstance(ln, (list, tuple)) and ln else "—"

        # =========================================================
    # ライン評価グループ（順流域／渦域／逆流域）
    # =========================================================
    def _fmt_line(ln):
        try:
            f = globals().get("_free_fmt_nums")
            if callable(f):
                return f(ln)
        except Exception:
            pass
        return "".join(map(str, ln)) if isinstance(ln, (list, tuple)) and ln else "—"

    def _same_line(a, b):
        return tuple(int(x) for x in (a or [])) == tuple(int(x) for x in (b or []))

    try:
        h_line_members = line_def.get(home_lead_gid, []) if home_lead_gid is not None else []
    except Exception:
        h_line_members = []

    valid_lines = [ln for ln in (all_lines or []) if ln]
    line_items = []

    for ln in valid_lines:
        fr = float(_lfr(ln))
        line_items.append({
            "line": ln,
            "fr": fr,
            "is_fr": _same_line(ln, FR_line),
            "is_vtx": _same_line(ln, VTX_line),
            "is_u": _same_line(ln, U_line),
            "is_h": _same_line(ln, h_line_members),
        })

    line_items = sorted(line_items, key=lambda x: (-x["fr"], _fmt_line(x["line"])))

    if line_items:
        # v283：勢力上位3組だけを三流れ代表へ採用する。
        # H主導・旧渦・旧逆流は流れ名の割当参考と表示タグに限定し、
        # 勢力4位以下を代表へ繰り上げない。
        zones, _other_line_items = _v283_build_top3_strength_zones(line_items)

        _zone_fr = {
            "順流": sum(float(x.get("fr", 0.0) or 0.0) for x in (zones.get("順流域", []) or [])),
            "渦":   sum(float(x.get("fr", 0.0) or 0.0) for x in (zones.get("渦域", []) or [])),
            "逆流": sum(float(x.get("fr", 0.0) or 0.0) for x in (zones.get("逆流域", []) or [])),
        }
        _zone_total = sum(_zone_fr.values())
        if _zone_total > 0.0:
            globals()["FLOW_RATIO_MAP_BY_ZONE"] = {
                "順流": _zone_fr["順流"] / _zone_total,
                "逆流": _zone_fr["逆流"] / _zone_total,
                "渦": _zone_fr["渦"] / _zone_total,
            }
        else:
            globals()["FLOW_RATIO_MAP_BY_ZONE"] = {
                "順流": 1.0 / 3.0,
                "逆流": 1.0 / 3.0,
                "渦": 1.0 / 3.0,
            }

        globals()["OTHER_LINE_ITEMS_FOR_THIRD"] = [
            {
                "line": list(item.get("line", []) or []),
                "fr": float(item.get("fr", 0.0) or 0.0),
                "origin_zone": str(item.get("origin_zone", "") or ""),
                "tags": list(item.get("tags", []) or []),
            }
            for item in (_other_line_items or [])
        ]

        _LINE_ZONE_MAP = {}
        _zone_to_short = {
            "順流域": "順流",
            "渦域": "渦",
            "逆流域": "逆流",
        }
        for zone_name, items in zones.items():
            short_zone = _zone_to_short.get(zone_name, "その他")
            for item in (items or []):
                key = "".join(str(int(x)) for x in (item.get("line", []) or []))
                if key:
                    _LINE_ZONE_MAP[key] = short_zone

        for item in (_other_line_items or []):
            key = "".join(str(int(x)) for x in (item.get("line", []) or []))
            if key:
                _LINE_ZONE_MAP[key] = "その他"

        globals()["LINE_ZONE_MAP"] = _LINE_ZONE_MAP

        note_sections.append("【ライン評価グループ】")
        for zone_name in ("順流域", "渦域", "逆流域"):
            items = list(zones.get(zone_name, []) or [])
            if not items:
                note_sections.append(f"{zone_name}：—")
                continue
            parts = []
            for item in items:
                tag_txt = ("・" + "・".join(item.get("tags", []) or [])) if item.get("tags") else ""
                parts.append(
                    f"{_fmt_line(item.get('line', []))}［勢力比={float(item.get('fr', 0.0) or 0.0):.3f}{tag_txt}］"
                )
            note_sections.append(f"{zone_name}：" + "／".join(parts))

        if _other_line_items:
            other_parts = []
            for item in _other_line_items:
                tags = []
                origin = str(item.get("origin_zone", "") or "")
                if origin:
                    tags.append(f"元:{origin}")
                tags.extend(str(x) for x in (item.get("tags", []) or []) if str(x))
                tag_txt = ("・" + "・".join(tags)) if tags else ""
                other_parts.append(
                    f"{_fmt_line(item.get('line', []))}［勢力比={float(item.get('fr', 0.0) or 0.0):.3f}{tag_txt}］"
                )
            note_sections.append("その他（3列目候補）：" + "／".join(other_parts))
        else:
            note_sections.append("その他（3列目候補）：—")
    else:
        globals()["FLOW_RATIO_MAP_BY_ZONE"] = {
            "順流": 1.0 / 3.0,
            "逆流": 1.0 / 3.0,
            "渦": 1.0 / 3.0,
        }
        globals()["OTHER_LINE_ITEMS_FOR_THIRD"] = []
        globals()["LINE_ZONE_MAP"] = {}
        note_sections.append("【ライン評価グループ】")
        note_sections.append("順流域：—")
        note_sections.append("渦域：—")
        note_sections.append("逆流域：—")
        note_sections.append("その他（3列目候補）：—")

    note_sections.append("")

        # =========================================================
    # ラスト半周補正 表示
    # =========================================================
    try:
        _lh_bonus_map = globals().get("last_half_bonus_map", {})
        _lh_reason_map = globals().get("last_half_reason_map", {})
        _before_map = globals().get("score_map_before_last_half", {})
        _after_map = globals().get("score_map_last_half_applied", {})

        if isinstance(_lh_bonus_map, dict) and _lh_bonus_map:
            note_sections.append("【ラスト半周補正】")

            _lh_pairs = sorted(
                [(int(k), float(v)) for k, v in _lh_bonus_map.items()],
                key=lambda t: t[0]
            )

            for _car, _bonus in _lh_pairs:
                _before = float(_before_map.get(_car, 0.0) or 0.0)
                _after = float(_after_map.get(_car, _before + _bonus) or 0.0)

                _reasons = _lh_reason_map.get(_car, [])
                if not isinstance(_reasons, list):
                    _reasons = [_reasons]

                _reason_txt = "／".join(str(x) for x in _reasons if str(x).strip())
                if not _reason_txt:
                    _reason_txt = "補正なし"

                note_sections.append(
                    f"{_car}：展開={_before:.6f} ／ 補正={_bonus:+.3f} ／ 最終={_after:.6f}［{_reason_txt}］"
                )

            note_sections.append("")

    except Exception as _e:
        note_sections.append(f"※ラスト半周補正表示エラー：{_e}")
        note_sections.append("")
    # =========================================================
    # KO使用スコア（降順）
    # =========================================================
    _sc_pairs = sorted(
        [(int(k), float(v)) for k, v in (score_map or {}).items()],
        key=lambda t: (-t[1], t[0])
    )
    globals()["KO_SCORE_ORDER_FOR_TIE"] = [int(n) for n, _sc in _sc_pairs]
    globals()["KO_SCORE_MAP_FOR_SANTEN"] = {int(n): float(_sc) for n, _sc in _sc_pairs}

    # 全クラス共通の内部異常検査。順位を強制変更せず、検証用フラグだけを保存する。
    _ko_inversion_flags = []
    try:
        _ko_order_now = [int(n) for n, _sc in _sc_pairs]
        _rating_order_now = sorted(
            [int(n) for n in active_cars],
            key=lambda n: (-float(ratings_val.get(int(n), 0.0)), int(n))
        )
        if _ko_order_now and _rating_order_now:
            _rating_top = int(_rating_order_now[0])
            _ko_rank_map_now = {int(n): i + 1 for i, n in enumerate(_ko_order_now)}
            _top_ko_rank = int(_ko_rank_map_now.get(_rating_top, len(_ko_order_now)))

            if _top_ko_rank == len(_ko_order_now):
                _ko_inversion_flags.append({
                    "type": "rating_top_is_ko_last",
                    "car": _rating_top,
                    "rating": float(ratings_val.get(_rating_top, 0.0)),
                    "ko_rank": _top_ko_rank,
                })

            _runs = int(
                x1.get(_rating_top, 0) + x2.get(_rating_top, 0)
                + x3.get(_rating_top, 0) + x_out.get(_rating_top, 0)
            )
            _in3_runs = int(
                x1.get(_rating_top, 0) + x2.get(_rating_top, 0) + x3.get(_rating_top, 0)
            )
            if _runs > 0 and _in3_runs == _runs and _top_ko_rank >= max(1, len(_ko_order_now) - 1):
                _ko_inversion_flags.append({
                    "type": "rating_top_perfect_in3_is_ko_bottom2",
                    "car": _rating_top,
                    "runs": _runs,
                    "ko_rank": _top_ko_rank,
                })
    except Exception:
        _ko_inversion_flags = []
    globals()["KO_INVERSION_FLAGS"] = list(_ko_inversion_flags)

    note_sections.append("【KO使用スコア（降順）】")

    
    if _sc_pairs:
        for i, (n, sc) in enumerate(_sc_pairs, start=1):
            note_sections.append(f"{i}位：{n} (スコア={sc:.6f})")
    else:
        note_sections.append("—")
    note_sections.append("")

    # =========================================================
    # 最終ジャン想定隊列 → KO（6パターン）
    #   ワープ禁止：全体再ソート禁止
    #   距離：隣同士の交換のみ + 交換コスト
    #   重要：1パス中に同一車が何回も抜けない
    # =========================================================
    def _append_ko_queue_predictions(note_sections, all_lines, score_map, FR_line, VTX_line, U_line, _lfr):
        def _digits_of_line(ln):
            s = "".join(ch for ch in str(ln) if ch.isdigit())
            return [int(ch) for ch in s] if s else []

        def _norm_line(ln):
            return "".join(ch for ch in str(ln) if ch.isdigit())

        _PATTERNS = [
            ("順流→渦→逆流", ["順流", "渦", "逆流"]),
            ("順流→逆流→渦", ["順流", "逆流", "渦"]),
            ("渦→順流→逆流", ["渦", "順流", "逆流"]),
            ("渦→逆流→順流", ["渦", "逆流", "順流"]),
            ("逆流→順流→渦", ["逆流", "順流", "渦"]),
            ("逆流→渦→順流", ["逆流", "渦", "順流"]),
        ]

        def _infer_line_zone(ln):
            s = _norm_line(ln)

            # v335hq:
            # 4ライン以上では、v283で「その他」へ落ちたラインでも
            # 旧FR／旧渦／旧逆流に由来する場合は、KO内だけ元流れを復元する。
            # 表示上のLINE_ZONE_MAPや3流れ代表そのものは変更しない。
            try:
                zmap = globals().get("LINE_ZONE_MAP", {})
                if isinstance(zmap, dict) and s in zmap:
                    _z = str(zmap.get(s, "その他") or "その他")
                    if _z != "その他":
                        return _z

                    _line_count = len([x for x in (all_lines or []) if x])
                    if _line_count >= 4:
                        for _item in (globals().get("OTHER_LINE_ITEMS_FOR_THIRD", []) or []):
                            _key = _norm_line((_item or {}).get("line", []))
                            if _key != s:
                                continue
                            _origin = str((_item or {}).get("origin_zone", "") or "")
                            if _origin in ("順流", "渦", "逆流"):
                                return _origin
                    return "その他"
            except Exception:
                pass

            # 保険：旧方式
            if s and FR_line and s == _norm_line(FR_line):
                return "順流"
            if VTX_line and s == _norm_line(VTX_line):
                return "渦"
            if s and U_line and s == _norm_line(U_line):
                return "逆流"

            return "その他"

        def _queue_for_pattern(lines, svr_order):
            lines = list(lines or [])
            bucket = {"順流": [], "渦": [], "逆流": [], "その他": []}
            for ln in lines:
                bucket[_infer_line_zone(ln)].append(ln)

            queue = []
            for z in (svr_order or ["順流", "渦", "逆流"]):
                xs = sorted(bucket.get(z, []), key=lambda x: _lfr(x), reverse=True)
                for ln in xs:
                    queue.extend(_digits_of_line(ln))

            xs = sorted(bucket.get("その他", []), key=lambda x: _lfr(x), reverse=True)
            for ln in xs:
                queue.extend(_digits_of_line(ln))

            if not queue:
                for ln in lines:
                    queue.extend(_digits_of_line(ln))
            return queue

        def _build_car_zone_map(lines):
            m = {}
            for ln in (lines or []):
                z = _infer_line_zone(ln)
                for c in _digits_of_line(ln):
                    m[int(c)] = z
            return m

        _car_zone_map = _build_car_zone_map(all_lines)

        _car_line_size = {}
        _car_line_pos = {}
        _car_line_fr = {}

        for ln in (all_lines or []):
            ds = _digits_of_line(ln)
            sz = len(ds)
            try:
                _own_fr = max(0.0, float(_lfr(ln)))
            except Exception:
                _own_fr = 0.0

            for idx, c in enumerate(ds):
                _car_line_size[int(c)] = sz if sz > 0 else 1
                _car_line_pos[int(c)] = int(idx)
                _car_line_fr[int(c)] = float(_own_fr)

        def _pos_adj_for_car(car):
            """
            位置補正は隊列全体の何番目かではなく、
            その車が所属ライン内で何番手かを見る。
            単騎は番手利を与えない。
            """
            car = int(car)
            sz = int(_car_line_size.get(car, 1) or 1)
            pos = int(_car_line_pos.get(car, 0) or 0)

            # 単騎は位置補正なし
            if sz <= 1:
                return 0.0

            # ライン先頭
            if pos == 0:
                return -0.040

            # ライン2番手
            if pos == 1:
                return +0.020

            # 3番手以降
            return 0.0

        _FR_K_MAIN = 0.18
        _FR_K_SUB = 0.06
        _FR_BONUS_CAP = 0.06

        def _fr_bonus_for_car(car, main_zone):
            z = _car_zone_map.get(int(car), "その他")
            try:
                _line_count_v335hs = len([ln for ln in (all_lines or []) if ln])
            except Exception:
                _line_count_v335hs = 0

            if _line_count_v335hs >= 4:
                # v335hs：4分戦以上は、代表3ライン以外も自ラインの勢力値を持つ。
                # 「その他」だからFR=0になる旧構造を廃止する。
                z_fr = float(_car_line_fr.get(int(car), 0.0) or 0.0)
            else:
                z_fr = {
                    "順流": float(_lfr(FR_line) if FR_line else 0.0),
                    "渦":   float(_lfr(VTX_line) if VTX_line else 0.0),
                    "逆流": float(_lfr(U_line) if U_line else 0.0),
                }.get(z, 0.0)

            k = _FR_K_MAIN if z == main_zone else _FR_K_SUB
            sz = float(_car_line_size.get(int(car), 1) or 1.0)

            bonus = (k * z_fr) / sz
            if bonus > _FR_BONUS_CAP:
                bonus = _FR_BONUS_CAP
            if bonus < 0.0:
                bonus = 0.0
            return bonus

        def _run_ko(q, main_zone):
            # ======================================================
            # 距離ベース（B）＋ KO閾値（C）
            # ======================================================
            q = [int(x) for x in (q or []) if str(x).isdigit()]

            seen = set()
            order = []
            for c in q:
                if c not in seen:
                    seen.add(c)
                    order.append(c)

        def _run_ko(q, main_zone):
            # ======================================================
            # 距離ベース（B）＋ KO閾値（C）
            # ======================================================
            q = [int(x) for x in (q or []) if str(x).isdigit()]

            seen = set()
            order = []
            for c in q:
                if c not in seen:
                    seen.add(c)
                    order.append(c)


            tail = [int(c) for c in score_map.keys() if int(c) not in seen]
            tail.sort(key=lambda c: float(score_map.get(int(c), 0.0)), reverse=True)
            order.extend(tail)

            straight_m = float(globals().get("straight_length", 60.0) or 60.0)
            style = float(globals().get("style", 0.0) or 0.0)
            wind_ms = float(globals().get("wind_speed", 0.0) or 0.0)
            race_class = str(globals().get("race_class", "Ａ級") or "Ａ級")

            CLASS_SPREAD = {"Ｓ級": 1.00, "Ａ級": 0.90, "Ａ級チャレンジ": 0.80, "ガールズ": 0.85}
            spread = float(CLASS_SPREAD.get(race_class, 0.90))

            def _final_at(car, i):
                base = float(score_map.get(int(car), 0.0))
                return base + _pos_adj_for_car(int(car)) + _fr_bonus_for_car(int(car), main_zone)
            
            # ====== PATCH: venue-aware pass_m / available_m + speed-based MAX_PASSES ======
            pass_m = 14.0 + 0.35 * straight_m
            # 前残り補正は短い直線に限る。伊東型の長い333mで追越しを抑制しない。
            short_straight = clamp((44.0 - straight_m) / 12.0, 0.0, 1.0)
            pass_m *= (1.0 + 0.25 * max(0.0, style) * short_straight)
            pass_m *= (1.0 + 0.03 * max(0.0, wind_ms - 3))

            # 高カントによる外回しロスも短い直線だけに限定する。
            bank_angle = float(globals().get("bank_angle", 30.0) or 30.0)
            pass_m *= (1.0 + 0.10 * max(0.0, (bank_angle - 30.0) / 10.0) * short_straight)

            # クリップ
            if pass_m < 18.0:
                pass_m = 18.0
            if pass_m > 55.0:
                pass_m = 55.0

            # ---- available_m: bank_len を “差分だけ” 反映して飽和を減らす ----
            bank_len = float(globals().get("bank_length", 400.0) or 400.0)
            base_bank = 400.0
            # bank_len差分の反映を少し強める（500が1回に張り付くのを緩和）
            bank_term = 0.20 * base_bank + 0.30 * (bank_len - base_bank)
            available_m = float(straight_m) + bank_term

            # ---- スコア分布（sigma）----
            vals = [float(score_map.get(int(c), 0.0)) for c in order]
            if len(vals) >= 2:
                mu = sum(vals) / float(len(vals))
                var = sum((v - mu) ** 2 for v in vals) / float(len(vals))
                sigma = max(var ** 0.5, 1e-6)
            else:
                mu = (vals[0] if vals else 0.0)
                sigma = 1e-6

            # ---- クラス別の代表速度（終盤の代表値）----
            VREF_KMH = {"Ｓ級": 67.0, "Ａ級": 64.0, "Ａ級チャレンジ": 62.0, "ガールズ": 63.0}
            v_ref = float(VREF_KMH.get(race_class, 64.0)) / 3.6  # m/s

            # ---- スコア→速度：zで圧縮（暴走防止）----
            # 333/335は終盤時間が短く gain_m が出にくいので少し強める
            if bank_len <= 335:
                k_speed = float(globals().get("ko_k_speed_333", 0.014) or 0.014)
            elif bank_len >= 500:
                k_speed = float(globals().get("ko_k_speed_500", 0.012) or 0.012)
            else:
                k_speed = float(globals().get("ko_k_speed", 0.011) or 0.011)
            def _v_from_score(sc: float) -> float:
                z = (float(sc) - float(mu)) / float(sigma)
                if z > 2.0:
                    z = 2.0
                if z < -2.0:
                    z = -2.0
                return float(v_ref) * (1.0 + float(k_speed) * z)

            # ---- 終盤時間 & 相対距離（抜ける回数の根拠）----
            t_final = float(available_m) / max(float(v_ref), 1e-6)

            top_scores = sorted(vals, reverse=True)
            if len(top_scores) >= 3:
                v_fast = _v_from_score(top_scores[0])
                v_mid  = _v_from_score(top_scores[2])
            else:
                v_fast = _v_from_score(mu + sigma)
                v_mid  = _v_from_score(mu)

            gain_m = max(0.0, (float(v_fast) - float(v_mid)) * float(t_final))

            MAX_PASSES = int(gain_m // max(pass_m, 1e-9))
            if MAX_PASSES < 1:
                MAX_PASSES = 1

            # 333/335は最大2、その他は最大3（過剰シャッフル防止）
            cap = 2 if bank_len <= 335 else 3
            if MAX_PASSES > cap:
                MAX_PASSES = cap

            # ---- PASS_DELTAの正規化：available_m依存を弱めて安定化 ----
            base_k = float(globals().get("ko_base_k", 0.040) or 0.040)  # 0.025〜0.060
            score_per_m = base_k * sigma * (1.0 / max(spread, 1e-6)) / max(pass_m, 1e-6)

            PASS_DELTA = score_per_m * pass_m
            cross_mul = 0.35 if bank_len <= 335 else 0.30
            CROSS_DELTA = score_per_m * (cross_mul * pass_m)
            fatigue_delta = 0.35 * PASS_DELTA
            # ====== /PATCH ======

            overtake_cnt = {int(c): 0 for c in order}

            for _ in range(MAX_PASSES):
                swapped = False
                n = len(order)
                moved_this_pass = set()

                for i in range(n - 1):
                    a = order[i]
                    b = order[i + 1]

                    if b in moved_this_pass:
                        continue

                    sa = _final_at(a, i)
                    sb = _final_at(b, i + 1)

                    need = PASS_DELTA + fatigue_delta * float(overtake_cnt.get(b, 0))

                    za = _car_zone_map.get(int(a), "その他")
                    zb = _car_zone_map.get(int(b), "その他")
                    if za != zb:
                        need += CROSS_DELTA

                    if sb >= sa + need:
                        order[i], order[i + 1] = b, a
                        overtake_cnt[b] = overtake_cnt.get(b, 0) + 1
                        moved_this_pass.add(b)
                        swapped = True

                if not swapped:
                    break

            globals()["_overtake_available_m"] = float(available_m)
            globals()["_overtake_pass_m"] = float(pass_m)
            globals()["_overtake_max_passes"] = int(MAX_PASSES)
            globals()["_overtake_pass_delta"] = float(PASS_DELTA)
            globals()["_overtake_cross_delta"] = float(CROSS_DELTA)

            # 任意：調整が速くなるデバッグ（欲しければ d 表示にも足せる）
            globals()["_overtake_gain_m"] = float(gain_m)
            globals()["_overtake_t_final"] = float(t_final)
            globals()["_overtake_v_ref"] = float(v_ref)

            return order

            globals()["_overtake_available_m"] = float(available_m)
            globals()["_overtake_pass_m"] = float(pass_m)
            globals()["_overtake_max_passes"] = int(MAX_PASSES)
            globals()["_overtake_pass_delta"] = float(PASS_DELTA)
            globals()["_overtake_cross_delta"] = float(CROSS_DELTA)

            return order

        outs = {}
        for pname, svr in _PATTERNS:
            q = _queue_for_pattern(all_lines, svr)
            main_zone = (svr[0] if (svr and len(svr) >= 1) else "順流")
            outs[pname] = _run_ko(q, main_zone)

        def _fmt_seq(seq, max_n=None):
            xs = [int(x) for x in (seq or []) if str(x).isdigit()]
            if max_n is None:
                max_n = int(globals().get("n_cars", len(xs)))
            xs = xs[:max_n]
            return " → ".join(str(x) for x in xs) if xs else "（なし）"

        out_j = outs.get("順流→渦→逆流") or []
        out_v = outs.get("渦→順流→逆流") or []
        out_u = outs.get("逆流→順流→渦") or []

        

                       # ======================================================
        # 表示用ガード：
        # 1) KO隊列結果がスコア下位を頭に置きすぎる場合だけ補正
        # 2) 主戦ライン先頭が同ライン低スコア車より後ろに落ちるのを防ぐ
        # ※ _run_ko本体は触らない
        # ======================================================
        def _digits_line(x):
            return [int(ch) for ch in str(x) if ch.isdigit()]

        def _display_score_guard(seq, main_line=None):
            xs = [int(x) for x in (seq or []) if str(x).isdigit()]
            if not xs:
                return xs

            score_order = sorted(
                [int(k) for k in score_map.keys()],
                key=lambda c: (-float(score_map.get(c, 0.0)), c)
            )
            score_rank = {c: i + 1 for i, c in enumerate(score_order)}

            # 1) 先頭ガード
            # 先頭がKOスコア5位以下なら、スコア上位3台のうち
            # 元の隊列内で一番前にいる車を先頭へ上げる
            head = xs[0]
            if score_rank.get(head, 99) >= 5:
                candidates = [c for c in score_order[:3] if c in xs]
                if candidates:
                    best = min(candidates, key=lambda c: xs.index(c))
                    xs.remove(best)
                    xs.insert(0, best)

                        # 2) 主戦ライン先頭ガード
            # 例：364なら3がライン先頭。
            # 3よりスコアが低い同ライン車（例：6）が3より前にいるなら、
            # 3をその車の前まで戻す。
            line_members = _digits_line(main_line)
            if len(line_members) >= 2:
                line_head = line_members[0]

                if line_head in xs:
                    line_head_score = float(score_map.get(line_head, 0.0))
                    line_head_idx = xs.index(line_head)

                    lower_mates_before = []
                    for m in line_members[1:]:
                        if m in xs:
                            m_score = float(score_map.get(m, 0.0))
                            if m_score < line_head_score and xs.index(m) < line_head_idx:
                                lower_mates_before.append(m)

                    if lower_mates_before:
                        target_idx = min(xs.index(m) for m in lower_mates_before)
                        xs.remove(line_head)
                        xs.insert(target_idx, line_head)

                        # 3) 最下位スコア車の早出しガード
            # KOスコア最下位の車が3番手以内に残るのを防ぐ
            n_score = len(score_order)

            for bad in list(xs):
                if score_rank.get(bad, 99) == n_score and xs.index(bad) <= 2:
                    xs.remove(bad)

                    # スコア5位以内の車が並んだ最後の直後へ送る
                    insert_pos = 0
                    for i, c in enumerate(xs):
                        if score_rank.get(c, 99) <= 5:
                            insert_pos = i + 1

                    xs.insert(insert_pos, bad)

                        # 4) KO上位車の沈みすぎガード
            # KOスコア上位3車が沈みすぎるのを防ぐ
            # 1位は頭候補、2〜3位は3番手以内を目安に戻す
            for good in score_order[:3]:
                if good not in xs:
                    continue

                r = score_rank.get(good, 99)

                # KO2〜3位が4番手以下なら、3番手以内へ戻す
                if r in (2, 3) and xs.index(good) >= 3:
                    xs.remove(good)
                    target_pos = min(2, len(xs))
                    xs.insert(target_pos, good)

                # KO1位が3番手以下なら、2番手以内へ戻す
                elif r == 1 and xs.index(good) >= 2:
                    xs.remove(good)
                    target_pos = min(1, len(xs))
                    xs.insert(target_pos, good)

            return xs

        # ======================================================
        # v195：戦法別シナリオ補正
        # 順流・渦・逆流は「同じ全体順位の別名」ではなく、
        # それぞれの流域ラインが主役になった場合の着順予想として組み立てる。
        #
        # 重要：
        # ・無条件にライン先頭を1着固定するのではなく、ライン内のKO/役割で頭候補を選ぶ。
        # ・ただし、その戦法のシナリオでは主役ラインのいずれかが1着候補になる前提を守る。
        # ・逆流域がLINE_ZONE_MAP上で空でも、旧U_lineがあれば逆流シナリオの主役ラインとして使う。
        # ======================================================
        def _scenario_line_digits(_ln):
            try:
                if isinstance(_ln, (list, tuple)):
                    return [int(x) for x in _ln if str(x).isdigit()]
            except Exception:
                pass
            return [int(ch) for ch in str(_ln) if ch.isdigit()]

        def _scenario_line_key(_ln):
            return "".join(str(int(x)) for x in _scenario_line_digits(_ln))

        def _scenario_same_line(_a, _b):
            return _scenario_line_key(_a) == _scenario_line_key(_b) and bool(_scenario_line_key(_a))

        def _scenario_lines_for_zone(_zone_name):
            """LINE_ZONE_MAPから該当ゾーンのラインを取得。line_defを優先して実ライン順を復元する。"""
            out_lines = []
            seen_keys = set()
            try:
                zmap = globals().get("LINE_ZONE_MAP", {}) or {}
                _line_def_local = globals().get("line_def", {}) or {}
                if isinstance(_line_def_local, dict):
                    for _gid, _mem in _line_def_local.items():
                        _xs = _scenario_line_digits(_mem)
                        _key = _scenario_line_key(_xs)
                        if not _key or _key in seen_keys:
                            continue
                        if str(zmap.get(_key, "")) == str(_zone_name):
                            seen_keys.add(_key)
                            out_lines.append(_xs)
                # line_defに無いキーがあれば保険で拾う
                if isinstance(zmap, dict):
                    for _key, _z in zmap.items():
                        if str(_z) != str(_zone_name):
                            continue
                        if str(_key) in seen_keys:
                            continue
                        _xs = _scenario_line_digits(_key)
                        if _xs:
                            seen_keys.add(str(_key))
                            out_lines.append(_xs)
            except Exception:
                out_lines = []
            try:
                out_lines = sorted(out_lines, key=lambda _ln: float(_lfr(_ln)), reverse=True)
            except Exception:
                pass
            return out_lines

        def _scenario_main_line(_style_name):
            """
            各戦法の主役ライン。

            v270-R2:
            表示済みのライン評価グループ（LINE_ZONE_MAP）を唯一の基準にする。
            旧FR_line／VTX_line／U_lineは、該当ゾーンを取得できない場合だけ
            フォールバックとして使う。これにより、表示上は「渦域=37」なのに
            「渦メイン=625」となるラベル逆転を防ぐ。

            2ライン戦などでは、順流・渦・逆流が同じラインを重複して主役に
            しない従来条件を維持する。
            """
            try:
                style = str(_style_name or "")

                def _first_distinct(_lines, _used_keys):
                    for _ln in (_lines or []):
                        _key = _scenario_line_key(_ln)
                        if _key and _key not in _used_keys:
                            return _scenario_line_digits(_ln)
                    return []

                if style == "順流":
                    # 現在のライン評価グループを最優先。
                    _current = _first_distinct(_scenario_lines_for_zone("順流"), set())
                    if _current:
                        return _current
                    # LINE_ZONE_MAPで取得できない場合だけ旧FR_lineへ戻る。
                    return _scenario_line_digits(FR_line) if FR_line else []

                if style == "渦":
                    _jun = _scenario_main_line("順流")
                    _used_keys = {
                        _scenario_line_key(_jun)
                    } if _scenario_line_key(_jun) else set()

                    _current = _first_distinct(_scenario_lines_for_zone("渦"), _used_keys)
                    if _current:
                        return _current

                    # 現在の渦域が取得できない場合だけ旧VTX_lineへ戻る。
                    if VTX_line:
                        _key = _scenario_line_key(VTX_line)
                        if _key and _key not in _used_keys:
                            return _scenario_line_digits(VTX_line)
                    return []

                if style == "逆流":
                    _jun = _scenario_main_line("順流")
                    _vtx = _scenario_main_line("渦")
                    _used_keys = {
                        _key for _key in (
                            _scenario_line_key(_jun),
                            _scenario_line_key(_vtx),
                        ) if _key
                    }

                    _current = _first_distinct(_scenario_lines_for_zone("逆流"), _used_keys)
                    if _current:
                        return _current

                    # 現在の逆流域が取得できない場合だけ旧U_lineへ戻る。
                    if U_line:
                        _key = _scenario_line_key(U_line)
                        if _key and _key not in _used_keys:
                            return _scenario_line_digits(U_line)
                    return []
            except Exception:
                return []
            return []

        def _scenario_queue_for_main(_main_line, _zone_order):
            """
            仮想隊列を作る。

            v335hr:
            ・3ライン以下は従来どおり、主役ライン→ゾーン順＋FR順。
            ・4ライン以上は流れごとの主役ラインを先頭に残し、その後ろへ
              「その他」を含む残り全ラインを個人KO最上位→ライン勢力比で並べる。
              三流れの差を保持しながら、4番手以下もKOで前へ出られる。
            """
            main = _scenario_line_digits(_main_line)
            main_key = _scenario_line_key(main)
            queue = []
            seen_cars = set()

            try:
                lines_src = [ln for ln in list(all_lines or []) if ln]
            except Exception:
                lines_src = []

            # v335hr：4ライン以上は「三流れの主役」を残したまま全ライン開放。
            # 1) その流れの主役ラインだけは仮想隊列の先頭に置く。
            # 2) 残りは「その他」を含め、ライン内の個人KO使用スコア最上位
            #    →ライン勢力比で並べる。
            # これにより、v335hqの「三流れが同じ初期隊列になる」問題を解消しつつ、
            # 勢力4位以下を常時最後尾へ固定しない。
            if len(lines_src) >= 4:
                def _open_line_key(_ln):
                    _members = _scenario_line_digits(_ln)
                    _best = max(
                        [float(score_map.get(int(c), 0.0)) for c in _members] or [0.0]
                    )
                    _fr = float(_lfr(_ln))
                    return (-_best, -_fr, _scenario_line_key(_ln))

                # 流れごとの主役ラインを必ず起点にする。
                if main:
                    for c in main:
                        if int(c) not in seen_cars:
                            seen_cars.add(int(c))
                            queue.append(int(c))

                used_line_keys = {main_key} if main_key else set()
                remaining_lines = []
                for ln in lines_src:
                    key = _scenario_line_key(ln)
                    if key and key in used_line_keys:
                        continue
                    remaining_lines.append(ln)

                # 「その他」かどうかで最後尾へ送らない。能力順で主役ラインの後ろへ参加。
                for ln in sorted(remaining_lines, key=_open_line_key):
                    key = _scenario_line_key(ln)
                    if key:
                        used_line_keys.add(key)
                    for c in _scenario_line_digits(ln):
                        if int(c) not in seen_cars:
                            seen_cars.add(int(c))
                            queue.append(int(c))

                try:
                    tail = sorted(
                        [int(c) for c in score_map.keys() if int(c) not in seen_cars],
                        key=lambda c: float(score_map.get(c, 0.0)),
                        reverse=True,
                    )
                    queue.extend(tail)
                except Exception:
                    pass
                return queue

            # 3ライン以下はv335hpまでの処理をそのまま維持。
            for c in main:
                if int(c) not in seen_cars:
                    seen_cars.add(int(c))
                    queue.append(int(c))

            used_line_keys = {main_key} if main_key else set()

            bucket = {"順流": [], "渦": [], "逆流": [], "その他": []}
            for ln in lines_src:
                key = _scenario_line_key(ln)
                if key and key in used_line_keys:
                    continue
                z = _infer_line_zone(ln)
                bucket.setdefault(z, []).append(ln)

            for z in (_zone_order or []):
                xs = sorted(bucket.get(z, []), key=lambda ln: float(_lfr(ln)), reverse=True)
                for ln in xs:
                    key = _scenario_line_key(ln)
                    if key and key in used_line_keys:
                        continue
                    used_line_keys.add(key)
                    for c in _scenario_line_digits(ln):
                        if int(c) not in seen_cars:
                            seen_cars.add(int(c))
                            queue.append(int(c))

            for z in ["順流", "渦", "逆流", "その他"]:
                if z in (_zone_order or []):
                    continue
                xs = sorted(bucket.get(z, []), key=lambda ln: float(_lfr(ln)), reverse=True)
                for ln in xs:
                    key = _scenario_line_key(ln)
                    if key and key in used_line_keys:
                        continue
                    used_line_keys.add(key)
                    for c in _scenario_line_digits(ln):
                        if int(c) not in seen_cars:
                            seen_cars.add(int(c))
                            queue.append(int(c))

            # 保険：score_mapに存在する車を全て補完
            try:
                tail = sorted([int(c) for c in score_map.keys() if int(c) not in seen_cars], key=lambda c: float(score_map.get(c, 0.0)), reverse=True)
                queue.extend(tail)
            except Exception:
                pass
            return queue

        def _scenario_best_head_from_main_line(_main_line):
            """主役ライン内で最も頭に置きやすい車を選ぶ。ライン先頭固定ではない。"""
            main = _scenario_line_digits(_main_line)
            if not main:
                return None
            def _role_bonus(_car):
                try:
                    pos = main.index(int(_car))
                except Exception:
                    pos = 0
                # 先頭と番手を主に見る。3番手以降は頭固定しにくいが、KOが抜けていれば上がれる。
                if len(main) <= 1:
                    return 0.00
                if pos == 0:
                    return 0.035
                if pos == 1:
                    return 0.025
                return -0.015
            try:
                return max(main, key=lambda c: float(score_map.get(int(c), 0.0)) + _role_bonus(c))
            except Exception:
                return int(main[0])

        # v335lb: 改修前(v335kx)の「主役ライン後続選抜で2位になる車」を
        # 3流それぞれについて保持する。太陽・惑星を決める宇宙論自体は触らない。
        _v335lb_old_planet_by_style = {}

        def _v335lb_original_planet_candidate(_seq, _main_line):
            """v335kxの主役ライン後続選抜を再現し、旧2位車だけを返す。

            KO済みの各流れ固有の順位と、v335kxの番手15%加点を使用。
            旧処理は[head] + main_rest[:protect_count]が先頭になるため、
            2位はmain_rest[0]（主役ラインが単騎ならKO残余の最上位）。
            """
            xs = [int(x) for x in (_seq or []) if str(x).isdigit()]
            main = _scenario_line_digits(_main_line)
            if len(xs) < 2 or not main:
                return None
            main_set = {int(c) for c in main}
            head = int(xs[0]) if int(xs[0]) in main_set else _scenario_best_head_from_main_line(main)
            if head is None or int(head) not in xs:
                return int(xs[1])
            head = int(head)
            main_rest = [int(c) for c in main if int(c) != head and int(c) in xs]
            try:
                rank_now = {int(c): i for i, c in enumerate(xs)}
                all_scores = [float(score_map.get(int(c), 0.0)) for c in xs]
                score_span = max(all_scores) - min(all_scores) if all_scores else 0.0
                head_pos = main.index(head)
                next_mate = int(main[head_pos + 1]) if head_pos + 1 < len(main) else None
                main_rest = sorted(
                    main_rest,
                    key=lambda c: (
                        float(score_map.get(int(c), 0.0))
                        + (0.15 * score_span if next_mate is not None and int(c) == next_mate else 0.0),
                        -int(rank_now.get(int(c), 99)),
                    ),
                    reverse=True,
                )
            except Exception:
                pass
            if main_rest:
                return int(main_rest[0])
            return next((int(c) for c in xs if int(c) != head), None)

        def _v335lb_limit_old_planet_to_fourth(_seq, _old_planet):
            """旧惑星候補が5位以下なら4位へ。その他の相対順位は維持。"""
            xs = [int(x) for x in (_seq or []) if str(x).isdigit()]
            if _old_planet is None or int(_old_planet) not in xs or len(xs) < 4:
                return xs
            i = xs.index(int(_old_planet))
            if i <= 3:
                return xs
            xs.pop(i)
            xs.insert(3, int(_old_planet))
            return xs

        def _scenario_force_main_head(_seq, _main_line):
            """v335la: 3流別KO順位と主役ライン連係を共に維持する限定的な保護。

            変更対象は旧版の ``protected = [head] + main_rest[:protect_count]``
            による、主役ライン後続の無条件の前方移動のみ。
            1着候補、KO本体、表示ガード、流れ別の主役ラインは変更しない。
            同ライン番手・3番手は、展開別KO順位が既に上位圏で、
            競合車との既存15%のKO点幅以内である場合に限って前方へ置く。
            保護の条件外の選手はKO後の相対順位を保持する。
            """
            xs = [int(x) for x in (_seq or []) if str(x).isdigit()]
            main = _scenario_line_digits(_main_line)
            if not xs or not main:
                return xs

            main_set = {int(c) for c in main}
            # v335kxの主役ライン1着決定を一字一句維持する。
            head = int(xs[0]) if int(xs[0]) in main_set else _scenario_best_head_from_main_line(main)
            if head is None or int(head) not in xs:
                return xs
            head = int(head)
            rest = [c for c in xs if c != head]

            # 旧v335imで既に使われていたKO点幅15%を、新しい係数を
            # 増設せず、無条件保護の上限判定として使う。
            scores = [float(score_map.get(int(c), 0.0)) for c in xs]
            score_span = max(scores) - min(scores) if scores else 0.0
            allowance = 0.15 * max(0.0, score_span)

            # 主役ライン内の先頭・番手・3番手という隊列上の関係は残す。
            # 頭が番手の場合も、そのラインの先頭車を連係相手から外さない。
            head_idx = main.index(head)
            followers = [int(c) for c in (main[head_idx + 1:] + main[:head_idx]) if int(c) in rest]

            # 番手はKO後の上位4車（頭を除く3車）に残る場合、
            # 3番手は同上位5車（頭を除く4車）に残る場合のみ保護候補。
            # これにより主役ライン全体を順位の先頭に強制集約しない。
            for follow_idx, mate in enumerate(followers[:2]):
                target = follow_idx  # rest[0] = 2着、rest[1] = 3着
                if mate not in rest or rest.index(mate) <= target:
                    continue
                original_rest_rank = rest.index(mate)
                allowed_rest_rank = 2 if follow_idx == 0 else 3
                if original_rest_rank > allowed_rest_rank:
                    continue
                rival = rest[target]
                mate_ko = float(score_map.get(mate, 0.0))
                rival_ko = float(score_map.get(rival, 0.0))
                if rival_ko - mate_ko > allowance:
                    continue
                rest.remove(mate)
                rest.insert(target, mate)
            return [head] + rest

        def _make_style_scenario_seq(_style_name, _fallback_seq):
            main_line = _scenario_main_line(_style_name)
            if not main_line:
                # v197:
                # シナリオ主役ラインが存在しない流れは、
                # fallbackで無理に買目考察を作らない。
                # 例：2ライン戦で渦=旧逆流ラインの場合、逆流は空扱い。
                return []

            if _style_name == "順流":
                zone_order = ["順流", "渦", "逆流"]
                fallback_main = FR_line
            elif _style_name == "渦":
                zone_order = ["渦", "順流", "逆流"]
                fallback_main = VTX_line
            else:
                zone_order = ["逆流", "順流", "渦"]
                fallback_main = U_line

            q = _scenario_queue_for_main(main_line, zone_order)
            seq = _run_ko(q, _style_name)
            seq = _display_score_guard(seq, main_line or fallback_main)
            _v335lb_old_planet_by_style[_style_name] = _v335lb_original_planet_candidate(seq, main_line)
            seq = _scenario_force_main_head(seq, main_line)
            return [int(x) for x in (seq or []) if str(x).isdigit()]

        # 旧表示順は保持しておく。以後の買目考察にはシナリオ補正版を使う。
        out_j_raw = _display_score_guard(out_j, FR_line)
        out_v_raw = _display_score_guard(out_v, VTX_line)
        out_u_raw = _display_score_guard(out_u, U_line)

        out_j = _make_style_scenario_seq("順流", out_j_raw)
        out_v = _make_style_scenario_seq("渦", out_v_raw)
        out_u = _make_style_scenario_seq("逆流", out_u_raw)

        globals()["STYLE_BASE_SEQ_MAP"] = {
            "順流": [int(x) for x in (out_j_raw or []) if str(x).isdigit()],
            "渦":   [int(x) for x in (out_v_raw or []) if str(x).isdigit()],
            "逆流": [int(x) for x in (out_u_raw or []) if str(x).isdigit()],
        }
        globals()["STYLE_SCENARIO_MAIN_LINE_MAP"] = {
            "順流": _scenario_main_line("順流"),
            "渦":   _scenario_main_line("渦"),
            "逆流": _scenario_main_line("逆流"),
        }

        # ======================================================
        # H主導ライン実3番手：
        # 3着内率40%以上なら、
        # 「その戦法の表示1着候補ライン」と同じ場合だけ4番手以内へ移動
        # ※4番手以降にはこの保護を適用しない
        # ======================================================
        try:
            def _display_promote_gid(_car_no):
                try:
                    _car_no = int(_car_no)
                    if isinstance(line_def, dict):
                        for _gid, _mem in line_def.items():
                            _mem2 = [int(x) for x in _mem]
                            if _car_no in _mem2:
                                return _gid
                except Exception:
                    pass
                return None

            def _display_promote_top3_rate(_car_no):
                try:
                    _car_no = int(_car_no)

                    _x1 = globals().get("x1", {})
                    _x2 = globals().get("x2", {})
                    _x3 = globals().get("x3", {})
                    _xo = globals().get("x_out", {})

                    n1 = float(_x1.get(_car_no, _x1.get(str(_car_no), 0)) or 0)
                    n2 = float(_x2.get(_car_no, _x2.get(str(_car_no), 0)) or 0)
                    n3 = float(_x3.get(_car_no, _x3.get(str(_car_no), 0)) or 0)
                    no = float(_xo.get(_car_no, _xo.get(str(_car_no), 0)) or 0)

                    total = n1 + n2 + n3 + no
                    if total <= 0:
                        return None

                    return float((n1 + n2 + n3) / total)

                except Exception:
                    return None

            def _display_promote_to_top4(_seq, _target_car):
                try:
                    _target_car = int(_target_car)
                    _xs = [int(x) for x in (_seq or []) if str(x).isdigit()]

                    if _target_car not in _xs:
                        return _xs

                    _idx = _xs.index(_target_car)

                    # すでに4番手以内なら何もしない
                    if _idx <= 3:
                        return _xs

                    _xs.pop(_idx)
                    _xs.insert(3, _target_car)

                    return _xs

                except Exception:
                    return _seq

            # v335ct:
            # H主導ラインの位置補正は「実際の3番手」だけを対象にする。
            # 旧処理は _h_members[2:] だったため、4番手以降まで thirdplus として
            # 同じ4番手以内昇格の対象になり、1256 の 6 が 5 を飛び越える余地があった。
            # 4番手以降はこの旧・3番手保護を適用せず、通常の個人評価で順位を決める。
            _promote_targets = []

            if home_lead_gid is not None and isinstance(line_def, dict):
                _h_members = [int(x) for x in line_def.get(home_lead_gid, [])]

                if len(_h_members) >= 3:
                    _car3 = int(_h_members[2])
                    _p3 = _display_promote_top3_rate(_car3)

                    if _p3 is not None and float(_p3) >= 0.40:
                        _promote_targets.append(int(_car3))

            # 各戦法の「表示上の1着候補ライン」と同じ場合だけ、4番手以内へ移動
            for _car3 in _promote_targets:
                _target_gid = _display_promote_gid(_car3)

                if _target_gid is None:
                    continue

                # 順流
                if out_j:
                    _jun_head = int(out_j[0])
                    _jun_gid = _display_promote_gid(_jun_head)
                    if _target_gid == _jun_gid:
                        out_j = _display_promote_to_top4(out_j, _car3)

                # 渦
                if out_v:
                    _vtx_head = int(out_v[0])
                    _vtx_gid = _display_promote_gid(_vtx_head)
                    if _target_gid == _vtx_gid:
                        out_v = _display_promote_to_top4(out_v, _car3)

                # 逆流
                if out_u:
                    _u_head = int(out_u[0])
                    _u_gid = _display_promote_gid(_u_head)
                    if _target_gid == _u_gid:
                        out_u = _display_promote_to_top4(out_u, _car3)

        except Exception as _e:
            note_sections.append(f"※H主導3番手以降・戦法別4番手以内補正エラー：{_e}")
            note_sections.append("")

        # v335lb: 既存H主導3番手補正も終わった最終順位に対して、
        # 各流れで保持した「v335kxの旧惑星候補」のみ4位下限を適用する。
        # 太陽(1位)、現在の惑星(2位)、月(3位)は変更しない。
        out_j = _v335lb_limit_old_planet_to_fourth(out_j, _v335lb_old_planet_by_style.get("順流"))
        out_v = _v335lb_limit_old_planet_to_fourth(out_v, _v335lb_old_planet_by_style.get("渦"))
        out_u = _v335lb_limit_old_planet_to_fourth(out_u, _v335lb_old_planet_by_style.get("逆流"))

        # ======================================================
        # 戦法別評価順を保存
        # v195以降：STYLE_SEQ_MAPは、流域ライン主役のシナリオ補正版を保存する。
        # 後段の「戦法別想定決着率」「2車複候補」「買目考察」はこの補正版を使う。
        # 元の全体KO寄り順位は STYLE_BASE_SEQ_MAP に保持済み。
        # ======================================================
        globals()["STYLE_SCENARIO_SEQ_MAP"] = {
            "順流": [int(x) for x in (out_j or []) if str(x).isdigit()],
            "渦":   [int(x) for x in (out_v or []) if str(x).isdigit()],
            "逆流": [int(x) for x in (out_u or []) if str(x).isdigit()],
        }
        globals()["STYLE_SEQ_MAP"] = dict(globals().get("STYLE_SCENARIO_SEQ_MAP", {}) or {})

        # v335hu：ここで三流れの「公開最終順位」を一度だけ確定する。
        # 以後、詳細表示・採用流れ・印・買目・note簡易出力はこのマップを共通参照する。
        try:
            _v335hu_cars = []
            for _v335hu_style in ("順流", "渦", "逆流"):
                for _v335hu_car in (globals()["STYLE_SEQ_MAP"].get(_v335hu_style, []) or []):
                    _v335hu_ci = int(_v335hu_car)
                    if _v335hu_ci not in _v335hu_cars:
                        _v335hu_cars.append(_v335hu_ci)
            _v335hu_profile = _v335bp_get_venue_profile(
                track_name=str(globals().get("track") or globals().get("place") or "").strip(),
                race_time_name=str(globals().get("race_time", "") or "").strip(),
                race_class_name=str(globals().get("race_class", "") or "").strip(),
                field_n=len(_v335hu_cars),
            )
            globals()["V335_FINAL_STYLE_SEQ_MAP"] = _v335hu_build_final_style_seq_map(
                globals()["STYLE_SEQ_MAP"], _v335hu_profile
            )
        except Exception:
            globals()["V335_FINAL_STYLE_SEQ_MAP"] = dict(globals().get("STYLE_SEQ_MAP", {}) or {})

        # ======================================================
        # 戦法別着順予想を全表示
        # ※ここでは推奨戦法がまだ確定していないため、強調はしない。
        #   推奨戦法は現行サマリーで表示する。
        # ======================================================
        try:
            def _fmt_seq_full(_seq):
                _xs = [int(x) for x in (_seq or []) if str(x).isdigit()]
                return " → ".join(str(x) for x in _xs) if _xs else "該当なし"

            _v335hu_display_map = _v335hu_current_final_style_seq_map()
            note_sections.append("【順流メイン着順予想】")
            note_sections.append(_fmt_seq_full(_v335hu_display_map.get("順流", [])))
            note_sections.append("")
            note_sections.append("【渦メイン着順予想】")
            note_sections.append(_fmt_seq_full(_v335hu_display_map.get("渦", [])))
            note_sections.append("")
            note_sections.append("【逆流メイン着順予想】")
            note_sections.append(_fmt_seq_full(_v335hu_display_map.get("逆流", [])))
            note_sections.append("")
        except Exception as _e:
            note_sections.append(f"※戦法別着順予想表示エラー：{_e}")
            note_sections.append("")


    _append_ko_queue_predictions(note_sections, all_lines, score_map, FR_line, VTX_line, U_line, _lfr)
    # ここまでで note_sections を確実に保持

        # =========================================================
    # ＜短評＞（KOの成否に関係なく表示）※完全tryゼロ
    # =========================================================
    lines_out = ["＜短評＞"]

    # レースFR：flowのFR（過去出力と同じ定義）
    raceFR = float(_flow.get("FR", 0.0) or 0.0) if isinstance(_flow, dict) else 0.0
    if raceFR != raceFR:  # NaN
        raceFR = 0.0

    # flowが0なら「混戦度」= 1 - 最大取り分（line_fr_mapがあれば）
    if raceFR <= 0.0 and isinstance(line_fr_map, dict) and line_fr_map:
        vals = []
        for v in line_fr_map.values():
            s = str(v).strip()
            fv = float(s) if s not in ("", "None", "nan", "NaN") else 0.0
            if fv > 0.0 and fv == fv:
                vals.append(fv)

        total = sum(vals)
        if total > 1e-12:
            max_share = max(fv / total for fv in vals)
            raceFR = 1.0 - max_share
            if raceFR < 0.0:
                raceFR = 0.0
            if raceFR > 1.0:
                raceFR = 1.0

    # レースFR表示
    lines_out.append(f"・レースFR={raceFR:.3f}［{_band3_fr(raceFR)}］")

    # 混戦度表示
    _compact_label = globals().get("race_compact_label", "未判定")
    _compact_gap = globals().get("race_compact_gap", None)

    if _compact_gap is not None:
        lines_out.append(
            f"・順当度：{_compact_label}［上位差={float(_compact_gap):.2f}］"
        )
    else:
        lines_out.append(
            f"・順当度：{_compact_label}"
        )

    # VTX/U はラインFR（ズレ防止）
    _vtx_fr = float(_lfr(VTX_line) if VTX_line else 0.0)
    _u_fr = float(_lfr(U_line) if U_line else 0.0)

    

    lines_out.append(f"・VTXライン勢力比={_vtx_fr:.3f}［{_band3_vtx(_vtx_fr)}］")
    lines_out.append(f"・逆流ライン勢力比={_u_fr:.3f}［{_band3_u(_u_fr)}］")

    # 内訳要約（flow dbg）
    dbg = _flow.get("dbg", {}) if isinstance(_flow, dict) else {}

    if isinstance(dbg, dict) and dbg:
        bs = float(dbg.get("blend_star", 0.0) or 0.0)
        bn = float(dbg.get("blend_none", 0.0) or 0.0)
        sd = float(dbg.get("sd", 0.0) or 0.0)
        nu = float(dbg.get("nu", 0.0) or 0.0)

        star_txt = "先頭負担:強" if bs <= -0.60 else (
                   "先頭負担:中" if bs <= -0.30 else
                   "先頭負担:小")

        none_txt = "無印押上げ:強" if bn >= 1.20 else (
                   "無印押上げ:中" if bn >= 0.60 else
                   "無印押上げ:小")

        sd_txt = "ライン偏差:大" if sd >= 0.60 else (
                 "ライン偏差:中" if sd >= 0.30 else
                 "ライン偏差:小")

        nu_txt = "正規化:小" if 0.90 <= nu <= 1.10 else "正規化:補正強"

        lines_out.append(
            f"・内訳要約：{star_txt}／{none_txt}／{sd_txt}／{nu_txt}"
        )

    # =========================================================
    # ＜短評＞（KOの成否に関係なく表示）
    # =========================================================
    lines_out = ["＜短評＞"]

    raceFR = float(_flow.get("FR", 0.0) or 0.0) if isinstance(_flow, dict) else 0.0
    if raceFR != raceFR:
        raceFR = 0.0

    if raceFR <= 0.0 and isinstance(line_fr_map, dict) and line_fr_map:
        vals = []
        for v in line_fr_map.values():
            s = str(v).strip()
            fv = float(s) if s not in ("", "None", "nan", "NaN") else 0.0
            if fv > 0.0 and fv == fv:
                vals.append(fv)

        total = sum(vals)
        if total > 1e-12:
            max_share = max(fv / total for fv in vals)
            raceFR = 1.0 - max_share
            raceFR = max(0.0, min(1.0, raceFR))

        lines_out.append(f"・レースFR={raceFR:.3f}［{_band3_fr(raceFR)}］")

    # レースレベル表示
    try:
        lines_out.append(
            f"・レースレベル：{race_level_label}［平均得点={race_level_avg:.2f}／得点差={race_level_spread:.2f}］"
        )
    except Exception:
        pass

    _vtx_fr = float(_lfr(VTX_line) if VTX_line else 0.0)
    _u_fr = float(_lfr(U_line) if U_line else 0.0)

        # 混戦度表示
    _compact_label = globals().get("race_compact_label", "未判定")
    _compact_gap = globals().get("race_compact_gap", None)

    if _compact_gap is not None:
        lines_out.append(
            f"・順当度：{_compact_label}［上位差={float(_compact_gap):.2f}］"
        )
    else:
        lines_out.append(
            f"・順当度：{_compact_label}"
        )

    lines_out.append(f"・VTXライン勢力比={_vtx_fr:.3f}［{_band3_vtx(_vtx_fr)}］")
    lines_out.append(f"・逆流ライン勢力比={_u_fr:.3f}［{_band3_u(_u_fr)}］")

    bs = 0.0
    bn = 0.0
    sd = 0.0
    nu = 1.0

    dbg = _flow.get("dbg", {}) if isinstance(_flow, dict) else {}
    if isinstance(dbg, dict) and dbg:
        bs = float(dbg.get("blend_star", 0.0) or 0.0)
        bn = float(dbg.get("blend_none", 0.0) or 0.0)
        sd = float(dbg.get("sd", 0.0) or 0.0)
        nu = float(dbg.get("nu", 1.0) or 1.0)

    star_txt = "先頭負担:強" if bs <= -0.60 else ("先頭負担:中" if bs <= -0.30 else "先頭負担:小")
    none_txt = "無印押上げ:強" if bn >= 1.20 else ("無印押上げ:中" if bn >= 0.60 else "無印押上げ:小")
    sd_txt = "ライン偏差:大" if sd >= 0.60 else ("ライン偏差:中" if sd >= 0.30 else "ライン偏差:小")
    nu_txt = "正規化:小" if 0.90 <= nu <= 1.10 else "正規化:補正強"

    lines_out.append(f"・内訳要約：{star_txt}／{none_txt}／{sd_txt}／{nu_txt}")

    # =========================================================
    # 推奨戦法（優先順位固定・上書き禁止）
    # =========================================================

    try:
        recommend_style = None
        recommend_reason = []
        confidence = "C"

        tenkai_txt = str(
            globals().get("展開評価", "")
            or globals().get("tenkai_eval", "")
            or ""
        ).strip()

        fr_diff = abs(_vtx_fr - _u_fr)

                # =====================================================
        # 現在のライン評価グループでH主導ラインを判定する
        #   旧FR_line / 旧VTX_line / 旧U_line ではなく、
        #   LINE_ZONE_MAP を優先する
        # =====================================================

        def _norm_line_key_for_recommend(ln):
            try:
                if isinstance(ln, (list, tuple)):
                    return "".join(str(int(x)) for x in ln if str(x).isdigit())
            except Exception:
                pass
            return "".join(ch for ch in str(ln) if ch.isdigit())

        def _current_zone_for_line(ln):
            key = _norm_line_key_for_recommend(ln)

            try:
                zmap = globals().get("LINE_ZONE_MAP", {})
                if isinstance(zmap, dict) and key in zmap:
                    return zmap.get(key, "その他")
            except Exception:
                pass

            # 保険：LINE_ZONE_MAPが無い場合だけ旧方式へフォールバック
            if key and key == _norm_line_key_for_recommend(FR_line):
                return "順流"
            if key and key == _norm_line_key_for_recommend(VTX_line):
                return "渦"
            if key and key == _norm_line_key_for_recommend(U_line):
                return "逆流"

            return "その他"

        def _style_fr_for_recommend(style_name):
            if style_name == "順流":
                return float(_lfr(FR_line) if FR_line else 0.0)
            if style_name == "渦":
                return float(_lfr(VTX_line) if VTX_line else 0.0)
            if style_name == "逆流":
                return float(_lfr(U_line) if U_line else 0.0)
            return 0.0

        # =====================================================
        # 1. 展開評価（最優先）
        # =====================================================

        if "混戦" in tenkai_txt:
            recommend_style = "渦"
            recommend_reason = ["展開=混戦"]

        elif "差し" in tenkai_txt:
            recommend_style = "渦"
            recommend_reason = ["展開=差し寄り"]

        elif "先行" in tenkai_txt or "逃げ" in tenkai_txt:
            recommend_style = "順流"
            recommend_reason = ["展開=先行寄り"]

        # =====================================================
        # 2. 短評（ここで確定させる）
        # =====================================================

        if recommend_style is None:

            if bn >= 0.50:
                recommend_style = "渦"
                recommend_reason = ["無印押上げ=中以上"]

            elif sd >= 0.60:
                recommend_style = "順流"
                recommend_reason = ["ライン偏差=大"]

            elif bs <= -0.60 and bn >= 0.50:
                recommend_style = "逆流"
                recommend_reason = ["先頭負担強＋押上げ中以上"]

        # =====================================================
        # 3. FR差（ここは最後）
        # =====================================================

        if recommend_style is None:

            if fr_diff >= 0.02:

                if _u_fr > _vtx_fr:
                    recommend_style = "逆流"
                    recommend_reason = ["逆流FR優勢"]

                else:
                    recommend_style = "順流"
                    recommend_reason = ["VTX優勢"]

        # =====================================================
        # 4. 最終安全側
        # =====================================================

        if recommend_style is None:
            recommend_style = "渦"
            recommend_reason = ["標準判定"]

               
                
                # =====================================================
        # H：推奨理由への反映
        #   旧分類ではなく、現在のライン評価グループで判定
        # =====================================================
        try:
            if home_top_line == "主導なし":
                recommend_reason.append("H主導ラインなし")
            else:
                h_line = line_def.get(home_lead_gid, []) if home_lead_gid is not None else []
                h_zone = _current_zone_for_line(h_line)

                if h_zone in ("順流", "渦", "逆流"):
                    recommend_reason.append(f"H主導={h_zone}ライン")
                else:
                    recommend_reason.append("H主導=その他ライン")
        except Exception:
            pass

                
               
                # =====================================================
        # 信頼度
        # =====================================================
        if bn >= 0.50:
            confidence = "B"

        elif fr_diff >= 0.02:
            confidence = "A"

        elif fr_diff >= 0.01:
            confidence = "B"

        else:
            confidence = "C"

                # =====================================================
        # H：低信頼時の推奨戦法切り替え
        #   旧分類ではなく、現在のライン評価グループで判定
        #   ※ガールズはライン戦ではないため、H主導で戦法を切り替えない
        # =====================================================
        h_style = None
        h_changed = False

        try:
            if home_top_line != "主導なし":
                h_line = line_def.get(home_lead_gid, []) if home_lead_gid is not None else []
                h_zone = _current_zone_for_line(h_line)

                if h_zone in ("順流", "渦", "逆流"):
                    h_style = h_zone
                    h_fr = float(_lfr(h_line) if h_line else 0.0)
                else:
                    h_style = None
                    h_fr = 0.0

                cur_fr = _style_fr_for_recommend(recommend_style)

                if not is_girls_like:
                    if (
                        h_style is not None
                        and h_style != recommend_style
                        and confidence in ("B", "C")
                        and h_fr >= cur_fr - 0.01
                    ):
                        recommend_reason.append(f"H主導により{h_style}寄せ")
                        recommend_style = h_style
                        h_changed = True
                        confidence = "B"
                else:
                    recommend_reason.append("ガールズ/アドバンスのためH主導による戦法変更なし")
        except Exception:
            pass

        # =====================================================
        # H：信頼度への反映
        #   旧分類ではなく、現在のライン評価グループで判定
        #   ※ガールズはライン戦ではないため、H主導で信頼度も上下させない
        # =====================================================
        try:
            if not is_girls_like:
                if home_top_line != "主導なし":
                    h_line = line_def.get(home_lead_gid, []) if home_lead_gid is not None else []
                    h_zone = _current_zone_for_line(h_line)

                    h_match = (
                        h_zone in ("順流", "渦", "逆流")
                        and h_zone == recommend_style
                    )

                    h_conflict = (
                        h_zone in ("順流", "渦", "逆流")
                        and h_zone != recommend_style
                    )

                    if h_match:
                        if confidence == "C":
                            confidence = "B"
                        elif confidence == "B":
                            confidence = "A"

                    elif h_conflict:
                        if confidence == "A":
                            confidence = "B"
                        elif confidence == "B":
                            confidence = "C"

        except Exception:
            pass

        # Hで戦法変更した場合は、過信防止で信頼度AをBに抑える
        try:
            if h_changed and confidence == "A":
                confidence = "B"
        except Exception:
            pass

        # H反映チェック表示
        try:
            if h_style is not None:
                if h_changed:
                    recommend_reason.append("H反映=戦法変更あり")
                else:
                    recommend_reason.append("H反映=戦法変更なし")
        except Exception:
            pass

        # =====================================================
        # v250: 最終推奨流れを「流れ想定比率」の単独1位へ統一
        #   ・KO、H主導、ライン評価などは比率を作る材料として扱う。
        #   ・比率算出後にKO多数決で別流れへ上書きしない。
        #   ・単独1位なら順流／逆流／渦のいずれでもその流れを採用。
        #   ・同率時だけ、直前までの推奨流れを維持する。
        # =====================================================
        try:
            if not is_girls_like:
                _final_ratio_map = globals().get("FLOW_RATIO_MAP_BY_ZONE", {}) or {}
                _ratio_style, _ratio_top_styles, _ratio_reason = (
                    _select_recommended_style_by_flow_ratio(
                        recommend_style,
                        _final_ratio_map,
                    )
                )

                if _ratio_style and _ratio_style != recommend_style:
                    recommend_reason.append(
                        f"{_ratio_reason}により{_ratio_style}へ統一"
                    )
                    recommend_style = _ratio_style
                elif _ratio_top_styles:
                    recommend_reason.append(
                        f"{_ratio_reason}=" + "／".join(_ratio_top_styles)
                    )
        except Exception:
            pass

                # =====================================================
        # ガールズ補正
        #   ガールズはライン戦ではないため、
        #   無印押上げだけで渦に寄せすぎない
        # =====================================================
        try:
            if is_girls_like and recommend_style == "渦":
                recommend_style = "順流"
                recommend_reason.append("ガールズ/アドバンスのため渦寄せを順流扱いに補正")
        except Exception:
            pass

                # =====================================================
        # 信頼度の最終補正：展開評価・順当度・上位差を統合
        # =====================================================
        try:
            compact_label = str(globals().get("race_compact_label", ""))
            compact_gap = globals().get("race_compact_gap", None)

            def _down_conf(conf):
                if conf == "A":
                    return "B"
                if conf == "B":
                    return "C"
                return "C"

            conf_down_reasons = []

            # 波乱気味＋上位差小は、信頼度を1段階下げる
            if "波乱気味" in compact_label and compact_gap is not None:
                if float(compact_gap) < 1.0:
                    old_conf = confidence
                    confidence = _down_conf(confidence)
                    if confidence != old_conf:
                        conf_down_reasons.append(
                            f"波乱気味＋上位差小={float(compact_gap):.2f}"
                        )

            # 混戦＋波乱気味はB以上を出しすぎない
            if "混戦" in tenkai_txt and "波乱気味" in compact_label:
                if confidence in ("A", "B"):
                    old_conf = confidence
                    confidence = "C"
                    if confidence != old_conf:
                        conf_down_reasons.append("混戦＋波乱気味")

            # レースFRが不利域なら、AはBへ落とす
            if raceFR >= 0.65 and confidence == "A":
                confidence = "B"
                conf_down_reasons.append(f"レースFR不利域={raceFR:.3f}")

            # ライン偏差大なら、B以上を1段階下げる
            if sd >= 0.60:
                old_conf = confidence
                confidence = _down_conf(confidence)
                if confidence != old_conf:
                    conf_down_reasons.append("ライン偏差大")

            if conf_down_reasons:
                recommend_reason.append(
                    "信頼度補正：" + "／".join(conf_down_reasons)
                )

        except Exception:
            pass

        # =====================================================
        # 推奨戦法と着順予想を現行サマリーへ渡す
        # =====================================================
        try:
            _style_seq_map_for_display = _v335hu_current_final_style_seq_map()
            _recommended_seq = _style_seq_map_for_display.get(recommend_style, []) or []
            if not _recommended_seq:
                _fallback_map = {
                    "順流": [int(x) for x in (out_j or []) if str(x).isdigit()],
                    "渦":   [int(x) for x in (out_v or []) if str(x).isdigit()],
                    "逆流": [int(x) for x in (out_u or []) if str(x).isdigit()],
                }
                _recommended_seq = _fallback_map.get(recommend_style, []) or []

            if _recommended_seq:
                globals()["RECOMMENDED_STYLE"] = recommend_style
                globals()["RECOMMENDED_STYLE_SEQ"] = _recommended_seq
        except Exception:
            pass

        # 推奨理由は短評内に残す
        lines_out.append(
            f"・推奨理由：{'／'.join(recommend_reason)}"
        )

    except Exception as _e:
        lines_out.append(f"・推奨戦法判定不可：{_e}")

    note_sections.extend(lines_out)
    note_sections.append("")
    globals()["note_sections"] = note_sections

except Exception as _e:
    try:
        ns = globals().get("note_sections", None)
        if not isinstance(ns, list):
            ns = []
            globals()["note_sections"] = ns

        ns.append("")
        ns.append("＜短評＞")
        ns.append(f"・出力生成中に例外が発生しました: {_e}")
        ns.append("判定：混戦")

    except Exception:
        pass

# =========================
# note用コピーエリア：全体妙味＋現行買い目
# =========================

note_text = "\n".join(note_sections)

def _v281_unique_sequence(seq):
    out = []
    seen = set()
    for value in (seq or []):
        try:
            car = int(value)
        except Exception:
            continue
        if car <= 0 or car in seen:
            continue
        seen.add(car)
        out.append(car)
    return out



# v336: 1着特化・多項ロジット（暫定係数、未学習）
# Bolton & Chapman (1986), DOI: 10.1287/mnsc.32.8.1040
# 既存3流の計算には介入しない。市場印・オッズを新しい個人評価には直接使用しない。
V336_COEFFICIENTS = {
    "normal": {"個人1着実績": 1.0, "KO": 1.0, "会場脚質": 1.0, "車番実績": 1.0},
    "single": {"個人1着実績": 1.0, "周回位置脚質": 1.0, "会場脚質": 1.0},
}
# 各位置の勝者の決まり手構成（逃・捲・差）。勝率そのものではない。
# 遠山競輪研究所 ガールズケイリン分析2024 Part2（会話で確認した数値）
V336_POSITION_TACTIC = {
    1:(39.9,26.5,33.6), 2:(11.7,42.6,45.3), 3:(17.0,50.2,32.8),
    4:(21.2,56.1,22.5), 5:(22.9,57.1,20.0), 6:(20.2,51.3,28.5), 7:(19.4,37.9,42.7),
}

def v336_standardize(values, cars):
    a = np.array([float(values[c]) for c in cars], dtype=float)
    if not np.isfinite(a).all():
        raise ValueError("1着評価に非有限値があります")
    sd = float(a.std())
    return dict(zip(cars, ((a-a.mean())/sd if sd > 1e-12 else np.zeros_like(a)).tolist()))

def v336_softmax(scores):
    if not scores:
        raise ValueError("出走車なし")
    m = max(scores.values())
    e = {c: math.exp(v-m) for c,v in scores.items()}
    total = sum(e.values())
    return {c:v/total for c,v in e.items()}

def v336_decision(axis, main_car, single=False, flow_winners=None, require_single_match=False):
    if single:
        if axis is None:
            return "1着評価同率：ケン"
        if require_single_match and (main_car is None or main_car != axis):
            return "単騎戦1着評価不一致：ケン"
        return f"単騎戦1着評価：推奨◎ {axis}"
    if axis is None or not flow_winners:
        return "判定保留（候補未確定）"
    matches = [style for style in ("順流", "渦", "逆流") if flow_winners.get(style) == axis]
    if not matches:
        return "一致なし：ケン"
    return "・".join(matches) + f"一致：推奨◎ {axis}"


def v336_model(cars, single, win_rates, ko, car_factor, tactics, venue, queue):
    # 全項目をレース内標準化。係数1は暫定の等重みであり学習済みではない。
    cars = tuple(cars)
    f = {"個人1着実績": dict(win_rates)}
    # 決まり手は逃・捲・差の連対時構成を利用。マークを1着の差しに自動転換しない。
    v = np.array([venue.get(k,0.0) for k in ("win_escape","win_makuri","win_sashi")],float)
    if v.sum() > 0: v = v/v.sum()
    else: v = np.ones(3)/3
    p = {}
    for c in cars:
        a = np.array(tactics[c],float)
        p[c] = a/a.sum() if a.sum()>0 else np.ones(3)/3
    f["会場脚質"] = {c:float(np.dot(p[c],v)) for c in cars}
    if single:
        if set(queue)!=set(cars) or len(queue)!=len(cars):
            raise ValueError("単騎戦の想定隊列が未確定")
        # 7車以外は相対位置から7車の近似位置へ対応（未検証）。
        # 勝者の位置別決まり手構成を脚質適合の参考にする。位置別勝率とは扱わない。
        pos = {c:1+round(6*i/max(1,len(cars)-1)) for i,c in enumerate(queue)}
        f["周回位置脚質"] = {c:float(np.dot(p[c],np.array(V336_POSITION_TACTIC[pos[c]])/100)) for c in cars}
    else:
        f["KO"] = dict(ko)
        f["車番実績"] = dict(car_factor)
    z = {k:v336_standardize(v,cars) for k,v in f.items()}
    weights = V336_COEFFICIENTS["single" if single else "normal"]
    scores = {c:sum(weights[k]*z[k][c] for k in weights) for c in cars}
    return scores,v336_softmax(scores),z

try:
    _v336_cars = tuple(int(c) for c in active_cars)
    _v336_single = str(race_class).strip() in ("ガールズ","アドバンス")
    _v336_profile = globals().get("_V335BU_ACTIVE_MANUAL_PROFILE", {}) or {}
    _v336_venue = _v336_profile.get("kimarite", {}) or {}
    _v336_queue = [int(c) for g in home_line_order for c in line_def.get(g,[]) if int(c) in _v336_cars]
    _v336_ko = globals().get("KO_SCORE_MAP_FOR_SANTEN", {}) or {}
    _v336_scores,_v336_probs,_v336_features = v336_model(
        _v336_cars,_v336_single,{c:float(p1_eff[c]) for c in _v336_cars},
        {c:float(_v336_ko.get(c,_v336_ko.get(str(c),0))) for c in _v336_cars},
        _v335br_car_number_position_factor(_v336_profile,_v336_cars,1),
        {c:(float(k_esc[c]),float(k_mak[c]),float(k_sashi[c])) for c in _v336_cars},
        _v336_venue,_v336_queue)
    _v336_rank = sorted(_v336_cars,key=lambda c:(-_v336_scores[c],c))
    _v336_axis = _v336_rank[0] if len(_v336_rank)==1 or not math.isclose(_v336_scores[_v336_rank[0]],_v336_scores[_v336_rank[1]],abs_tol=1e-12,rel_tol=0) else None
    _v336_flows = globals().get("V335_FINAL_STYLE_SEQ_MAP", {}) or globals().get("STYLE_SEQ_MAP", {}) or {}
    _v336_ratios = globals().get("FLOW_RATIO_MAP_BY_ZONE", {}) or {}
    _v336_main = str(globals().get("RECOMMENDED_STYLE", ""))
    _v336_seq = _v336_flows.get(_v336_main,[]) or []
    _v336_main_car = int(_v336_seq[0]) if _v336_seq and int(_v336_seq[0]) in _v336_cars else None
    _v336_flow_winners = {
        style: int(seq[0]) for style in ("順流", "渦", "逆流")
        if (seq := _v336_flows.get(style, [])) and int(seq[0]) in _v336_cars
    }
    if _v336_single:
        # 旧単騎100%予想と同じく、確定済み順流側の着順を優先する。
        _v336_single_orders = {
            style: _v281_unique_sequence(_v336_flows.get(style, []))
            for style in ("順流", "逆流", "渦")
        }
        _v336_single_valid = [style for style, seq in _v336_single_orders.items() if len(seq) == len(_v336_cars) and set(seq) == set(_v336_cars)]
        _v336_single_style = ("順流" if "順流" in _v336_single_valid else
            max(_v336_single_valid, key=lambda style: float(_v336_ratios.get(style, 0.0))) if _v336_single_valid else None)
    _v336_require_single_match = str(race_class).strip() == "ガールズ"
    _v336_single_main_car = (
        _v336_single_orders[_v336_single_style][0]
        if _v336_single and _v336_single_style else None
    )
    _v336_status = v336_decision(
        _v336_axis,
        _v336_single_main_car if _v336_require_single_match else _v336_main_car,
        _v336_single,
        _v336_flow_winners,
        require_single_match=_v336_require_single_match,
    )
    _v336_title = f"{track}{race_no}R" if not str(race_no).endswith("R") else f"{track}{race_no}"
    _v336_title_status = ("推奨" if "：推奨◎" in _v336_status else "ケン" if _v336_status.endswith("：ケン") else "判定保留")
    _v336_public = [f"{_v336_title}：{_v336_title_status}","",f"想定隊列　{home_line_text}",""]
    if not _v336_single:
        _v336_public.append("【想定着順予想】")
        for _v336_style in ("順流","渦","逆流"):
            _v336_public.append(f"{_v336_style}{float(_v336_ratios.get(_v336_style,0))*100:.0f}%　"+"→".join(map(str,_v336_flows.get(_v336_style,[]))))

    else:
        _v336_public.extend(["【単騎戦・位置取り評価】","想定周回位置（S・車番等による既存隊列からの近似）　"+"→".join(map(str,_v336_queue)),""])
        _v336_public.extend(["【想定着順予想】", "単騎100%　" + "→".join(map(str, _v336_single_orders[_v336_single_style])) if _v336_single_style else "単騎戦データ不足（算出不可）"])
    _v336_display_status = (f"◎　{_v336_axis}" if _v336_single and _v336_axis is not None else _v336_status)
    _v336_public.extend([
        "", f"多項ロジット評価1位　{_v336_axis if _v336_axis is not None else '未確定'}",
        "", _v336_display_status, "", "【参考】多項ロジット想定1着率"
    ])
    for _v336_c in _v336_rank:
        _v336_public.append(f"{_v336_c}　{_v336_probs[_v336_c]*100:.1f}%")
    compact_note_text="\n".join(_v336_public)
    globals()["V336_WIN_RESULT"]={"axis":_v336_axis,"probabilities":_v336_probs,"scores":_v336_scores,"decision":_v336_status,"main_flow":_v336_main}
    st.markdown("### note用（簡易コピーエリア）")
    st.text_area("ここを選択してコピー",compact_note_text,height=460)
    st.markdown("### 🔍 詳細出力（バグチェック用）")
    st.caption("モデル係数は暫定等重み。実測による確率校正・成績検証は未実施。")
    st.dataframe(pd.DataFrame([{"車番":c,"1着スコア":_v336_scores[c],"想定1着率":_v336_probs[c],**{k:v[c] for k,v in _v336_features.items()}} for c in _v336_rank]))
    st.text_area("詳細を選択してコピー",compact_note_text+"\n\n"+note_text,height=720)
except Exception as _v336_error:
    st.error(f"1着評価生成不可：{_v336_error}")
    st.text_area("詳細を選択してコピー",note_text,height=720)
