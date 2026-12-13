#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
JSONL 결과(B1/CoA)들을 하나의 평가 CSV로 수집
- 입력: 여러 개의 *_dev.jsonl / *_test.jsonl
- 출력: 단일 CSV (열: split, system, id, region_target, dialect_prob, lexicon_hit_ratio,
                 banned_hit_ratio, soft_ban_ratio, quality, score, selected_text)
사용 예:
  python Spanish_variable/collect_to_eval_csv.py \
    --inputs Spanish_variable/out/b1_dev.jsonl \
             Spanish_variable/out/coa_s_dev.jsonl \
             Spanish_variable/out/coa_r_dev.jsonl \
             Spanish_variable/out/coa_h_dev.jsonl \
    --out Spanish_variable/reports/dev_eval.csv
"""
import argparse, json, csv, re
from pathlib import Path
from typing import Dict, Any, List

def infer_split_from_path(p: Path) -> str:
    # *_dev.jsonl / *_test.jsonl
    if "_dev" in p.stem:
        return "dev"
    if "_test" in p.stem:
        return "test"
    return "unknown"

def infer_system_from_path(p: Path) -> str:
    # 파일명 앞부분으로 추정: b1_..., coa_s_..., coa_r_..., coa_h_...
    s = p.stem.lower()
    if s.startswith("b1"):
        return "B1"
    if s.startswith("coa_s"):
        return "COA_S"
    if s.startswith("coa_r"):
        return "COA_R"
    if s.startswith("coa_h"):
        return "COA_H"
    return s.upper()

FIELDS = [
    "split","system","id","region_target",
    "dialect_prob","lexicon_hit_ratio","banned_hit_ratio","soft_ban_ratio",
    "quality","score","selected_text"
]

def parse_record_coa(ex: Dict[str, Any]) -> Dict[str, Any]:
    """CoA 출력( run_coa.py ) 한 레코드에서 최종(best) 후보의 피처를 추출."""
    out: Dict[str, Any] = {}
    # policy / target
    target = (ex.get("policy") or {}).get("target_region") or ex.get("target_region") or ex.get("region_target")
    out["region_target"] = target

    # best 후보
    best_idx = ex.get("best_index", -1)
    scores = ex.get("scores") or []
    feats = {}
    score_val = None
    if isinstance(scores, list):
        for it in scores:
            # it 예: {"idx": i, "score": ..., <features...>}
            if it.get("idx") == best_idx:
                score_val = it.get("score")
                feats = {k: it.get(k) for k in [
                    "dialect_prob","lexicon_hit_ratio","banned_hit_ratio","soft_ban_ratio","quality","total_matches","banned_hits"
                ] if k in it}
                break
    out["score"] = float(score_val) if score_val is not None else None
    out["dialect_prob"] = float(feats.get("dialect_prob", 0.0) or 0.0)
    out["lexicon_hit_ratio"] = float(feats.get("lexicon_hit_ratio", 0.0) or 0.0)
    out["banned_hit_ratio"] = float(feats.get("banned_hit_ratio", 0.0) or 0.0)
    out["soft_ban_ratio"] = float(feats.get("soft_ban_ratio", 0.0) or 0.0)
    out["quality"] = float(feats.get("quality", 0.0) or 0.0)
    out["selected_text"] = ex.get("best_text") or ""
    return out

def parse_record_b1(ex: Dict[str, Any]) -> Dict[str, Any]:
    """Baseline(B1) 출력( run_baseline_b1.py ) 한 레코드에서 피처를 추출."""
    out: Dict[str, Any] = {}
    target = ex.get("target_region") or ex.get("region_target")
    out["region_target"] = target

    # 단일 텍스트 모드
    if ex.get("mode") == "single" or "features" in ex:
        feats = ex.get("features", {})
        out["score"] = float(ex.get("score", 0.0) or 0.0)
        out["dialect_prob"] = float(feats.get("dialect_prob", 0.0) or 0.0)
        out["lexicon_hit_ratio"] = float(feats.get("lexicon_hit_ratio", 0.0) or 0.0)
        out["banned_hit_ratio"] = float(feats.get("banned_hit_ratio", 0.0) or 0.0)
        out["soft_ban_ratio"] = float(feats.get("soft_ban_ratio", 0.0) or 0.0)
        out["quality"] = float(feats.get("quality", 0.0) or 0.0)
        out["selected_text"] = ex.get("text") or ex.get("best_text") or ""
        return out

    # 후보 리스트 모드(있을 경우)
    if "scores" in ex and isinstance(ex["scores"], list):
        best_idx = ex.get("best_index", -1)
        feats = {}
        score_val = None
        for it in ex["scores"]:
            if it.get("idx") == best_idx:
                score_val = it.get("score")
                feats = {k: it.get(k) for k in [
                    "dialect_prob","lexicon_hit_ratio","banned_hit_ratio","soft_ban_ratio","quality"
                ] if k in it}
                break
        out["score"] = float(score_val) if score_val is not None else None
        out["dialect_prob"] = float(feats.get("dialect_prob", 0.0) or 0.0)
        out["lexicon_hit_ratio"] = float(feats.get("lexicon_hit_ratio", 0.0) or 0.0)
        out["banned_hit_ratio"] = float(feats.get("banned_hit_ratio", 0.0) or 0.0)
        out["soft_ban_ratio"] = float(feats.get("soft_ban_ratio", 0.0) or 0.0)
        out["quality"] = float(feats.get("quality", 0.0) or 0.0)
        out["selected_text"] = ex.get("best_text") or ""
        return out

    # fallback
    out.update({
        "score": None,
        "dialect_prob": 0.0,
        "lexicon_hit_ratio": 0.0,
        "banned_hit_ratio": 0.0,
        "soft_ban_ratio": 0.0,
        "quality": 0.0,
        "selected_text": ex.get("text") or "",
    })
    return out

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--inputs", nargs="+", required=True, help="입력 JSONL 경로들")
    ap.add_argument("--out", required=True, help="출력 CSV 경로")
    args = ap.parse_args()

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    rows: List[Dict[str, Any]] = []
    for ip in args.inputs:
        p = Path(ip)
        if not p.exists():
            print(f"[WARN] skip missing: {p}")
            continue
        split = infer_split_from_path(p)
        system = infer_system_from_path(p)

        with p.open(encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                ex = json.loads(line)
                r: Dict[str, Any] = {
                    "split": split,
                    "system": system,
                    "id": ex.get("id"),
                }
                # 시스템별 파서 선택
                if system.startswith("COA"):
                    r.update(parse_record_coa(ex))
                else:
                    r.update(parse_record_b1(ex))
                # 기본값 보정
                for k in FIELDS:
                    r.setdefault(k, None)
                rows.append(r)

    # CSV로 저장
    with out_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        for r in rows:
            w.writerow(r)

    print(f"Wrote {out_path} ({len(rows)} rows)")

if __name__ == "__main__":
    main()
