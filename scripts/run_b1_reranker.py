# -*- coding: utf-8 -*-
"""
run_b1_reranker.py
──────────────────
B1 + Reranker 통제 실험:
  - B1과 동일한 regional prompt 사용 (Planner/Retriever 없음)
  - GPT-4o에 n=6, temp=0.8로 6개 후보 생성
  - Auditor scoring으로 rerank → best 선택

이를 통해 reranking 단독 효과를 CoA 파이프라인 전체와 분리 측정 가능.

Usage:
  export OPENAI_API_KEY='sk-...'

  # 멀티턴 실험
  python run_b1_reranker.py \
    --sessions data/multiturn_sessions.jsonl \
    --rules data/rules.yml \
    --lexicon data/lexicon_combined_cleaned.json \
    --out out/b1_reranker_outputs.jsonl \
    --n_cands 6 --temperature 0.8

  # 더미 모드 (API 없이 파이프라인 테스트)
  python run_b1_reranker.py \
    --sessions data/multiturn_sessions.jsonl \
    --rules data/rules.yml \
    --lexicon data/lexicon_combined_cleaned.json \
    --out out/b1_reranker_dummy.jsonl \
    --dummy

  # 끊긴 뒤 이어서 실행 (자동 — 같은 명령 다시 치면 됨)
  # 이미 처리된 세션은 건너뛰고 나머지만 처리
  python run_b1_reranker.py \
    --sessions data/multiturn_sessions.jsonl \
    --rules data/rules.yml \
    --lexicon data/lexicon_combined_cleaned.json \
    --out out/b1_reranker_outputs.jsonl

  # 처음부터 다시 돌리려면 --no_resume
  python run_b1_reranker.py ... --no_resume
"""

from __future__ import annotations
import argparse, json, sys, csv, time
from pathlib import Path
from typing import List, Dict, Any, Optional

# ── 경로 설정 (run_baseline_b1.py와 동일 패턴) ──────────
_THIS_FILE = Path(__file__).resolve()
_THIS_DIR = _THIS_FILE.parent
# 이 파일이 runs/ 안에 있으면 parent.parent가 프로젝트 루트
# 프로젝트 루트에 직접 있으면 parent가 루트
for _candidate in [_THIS_DIR, _THIS_DIR.parent, _THIS_DIR.parent.parent]:
    if (_candidate / "tag_lexicon.py").exists() or (_candidate / "dialect_runtime.py").exists():
        if str(_candidate) not in sys.path:
            sys.path.insert(0, str(_candidate))
        break

try:
    from tag_lexicon import load_lexicon, build_index, add_rules_to_index
except ModuleNotFoundError:
    try:
        from runtime.tag_lexicon import load_lexicon, build_index, add_rules_to_index
    except ModuleNotFoundError as e:
        raise ModuleNotFoundError(
            "Cannot import 'tag_lexicon'. "
            "Confirm tag_lexicon.py exists in the project root or a sibling directory."
        ) from e

try:
    from dialect_runtime import load_rules, normalize_rules
except ModuleNotFoundError:
    from runtime.dialect_runtime import load_rules, normalize_rules

try:
    from coa_agents import Auditor
except ModuleNotFoundError:
    from runtime.coa_agents import Auditor


# ── B1 regional prompt (논문 Section 3.1과 동일) ──
REGION_NAMES = {
    "ES": "España (español peninsular)",
    "MX": "México (español mexicano)",
    "AR": "Argentina (español rioplatense)",
    "CL": "Chile (español chileno)",
    "PE": "Perú (español peruano)",
}

def build_b1_prompt(region: str, history: List[str], user_utt: str) -> str:
    """
    B1 baseline과 동일한 프롬프트 구성.
    Planner/Retriever 없이 지역만 지정하는 단순 regional prompt.
    """
    region_name = REGION_NAMES.get(region, region)
    system_msg = (
        f"Eres un asistente que responde exclusivamente en español de {region_name}. "
        f"Usa el léxico, modismos y registro propios de esta variedad regional. "
        f"Mantén un tono natural y coloquial."
    )
    parts = [f"[SYSTEM] {system_msg}"]
    for i, turn in enumerate(history):
        role = "USER" if i % 2 == 0 else "ASSISTANT"
        parts.append(f"[{role}] {turn}")
    parts.append(f"[USER] {user_utt}")
    return "\n".join(parts)


# ── LLM 호출 ──────────────────────────────────────────
def load_generate_fn(temperature: float, max_tokens: int, model: str, use_dummy: bool):
    """API 또는 더미 생성기 로딩."""
    if use_dummy:
        print("[INFO] Using DUMMY generator (no API calls)", file=sys.stderr)
        def dummy(prompt: str, n: int) -> List[str]:
            # 더미: prompt에서 지역 단어를 포함한 짧은 응답 생성
            # Auditor 테스트가 가능하도록 지역 어휘를 약간 섞음
            region_words = {
                "España": ["vale", "ordenador", "coche", "gafas", "mola"],
                "México": ["computadora", "carro", "chido", "órale", "padre"],
                "Argentina": ["che", "vos", "auto", "laburo", "piola"],
                "Chile": ["cachai", "polola", "fome", "bacán", "al tiro"],
                "Perú": ["chévere", "carro", "jato", "causa", "pata"],
            }
            # prompt에서 지역명 추출
            words = []
            for rname, rwords in region_words.items():
                if rname.lower() in prompt.lower():
                    words = rwords
                    break
            if not words:
                words = ["hola", "claro", "gracias"]

            import random
            cands = []
            for i in range(n):
                # 각 후보가 약간 다른 어휘 조합을 갖도록
                picked = random.sample(words, min(2, len(words)))
                cand = f"¡Hola! Claro, {', '.join(picked)}. No hay problema."
                cands.append(cand)
            return cands
        return dummy

    try:
        from my_llm_client import call_model
        def wrapped(prompt: str, n: int) -> List[str]:
            return call_model(prompt, n=n, temperature=temperature, max_tokens=max_tokens)
        print(f"[INFO] Using OpenAI API (model={model})", file=sys.stderr)
        return wrapped
    except Exception as e:
        print(f"[ERROR] Cannot load my_llm_client: {e}", file=sys.stderr)
        print("[HINT] Set OPENAI_API_KEY or use --dummy for testing", file=sys.stderr)
        sys.exit(1)


def main():
    ap = argparse.ArgumentParser(
        description="B1 + Reranker: B1 prompt에 Auditor reranking만 추가한 통제 실험"
    )
    # 입출력
    ap.add_argument("--sessions", required=True,
                    help="multiturn_sessions.jsonl 경로")
    ap.add_argument("--out", required=True,
                    help="출력 JSONL 경로 (multiturn_outputs.jsonl과 동일 포맷)")

    # 리소스
    ap.add_argument("--lexicon", default="data/lexicon_combined_cleaned.json")
    ap.add_argument("--rules", default="data/rules.yml")

    # 생성 파라미터
    ap.add_argument("--n_cands", type=int, default=6,
                    help="후보 수 (기존 B1은 1, B1+reranker는 6)")
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--max_tokens", type=int, default=256)
    ap.add_argument("--model", default="gpt-4o",
                    help="OpenAI 모델명")

    # Auditor 가중치 (논문과 동일)
    ap.add_argument("--alpha", type=float, default=0.45, help="dialect_prob")
    ap.add_argument("--beta", type=float, default=0.25, help="lexicon_hit_ratio")
    ap.add_argument("--gamma", type=float, default=0.20, help="banned_hit_ratio")
    ap.add_argument("--delta", type=float, default=0.10, help="quality")
    ap.add_argument("--epsilon", type=float, default=0.15, help="soft_ban_ratio")

    # 디버그 / 체크포인트
    ap.add_argument("--dummy", action="store_true",
                    help="API 없이 더미 생성기로 파이프라인 테스트")
    ap.add_argument("--debug_tsv", default=None,
                    help="후보별 점수 디버그 로그 (TSV)")
    ap.add_argument("--limit", type=int, default=0,
                    help="처리할 세션 수 제한 (0=전체)")
    ap.add_argument("--no_resume", action="store_true",
                    help="처음부터 다시 (기본: 이어쓰기)")

    args = ap.parse_args()

    # ── 리소스 로딩 ──
    print(f"[INFO] Loading lexicon: {args.lexicon}", file=sys.stderr)
    lexicon = load_lexicon(args.lexicon)
    index = build_index(lexicon)
    print(f"[INFO] Loading rules: {args.rules}", file=sys.stderr)
    rules = normalize_rules(load_rules(args.rules))
    add_rules_to_index(index, rules)

    # ── Auditor 초기화 ──
    weights = {
        "alpha": args.alpha, "beta": args.beta,
        "gamma": args.gamma, "delta": args.delta,
        "epsilon": args.epsilon,
    }
    auditor = Auditor(lexicon, index, rules, weights=weights)

    # ── Generator 초기화 ──
    generate_fn = load_generate_fn(
        args.temperature, args.max_tokens, args.model, args.dummy
    )

    # ── 세션 로딩 ──
    in_path = Path(args.sessions)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    with in_path.open("r", encoding="utf-8") as fin:
        sessions = [json.loads(l) for l in fin if l.strip()]

    if args.limit > 0:
        sessions = sessions[:args.limit]

    # ── 체크포인트: 이미 처리된 세션 로딩 ──
    done_ids: set = set()
    resume_mode = (not args.no_resume) and out_path.exists()

    if resume_mode:
        with out_path.open("r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    try:
                        done_ids.add(json.loads(line)["id"])
                    except (json.JSONDecodeError, KeyError):
                        pass  # 깨진 마지막 줄은 무시
        if done_ids:
            print(f"[RESUME] {len(done_ids)}/{len(sessions)} sessions already done — skipping them",
                  file=sys.stderr)

    todo = [s for s in sessions if s["id"] not in done_ids]
    if not todo:
        print(f"[DONE] All {len(sessions)} sessions already processed in {out_path}", file=sys.stderr)
        return

    print(f"[INFO] Processing {len(todo)} sessions (of {len(sessions)} total), n_cands={args.n_cands}",
          file=sys.stderr)

    # ── 디버그 TSV 준비 ──
    debug_fields = [
        "session_id", "turn_idx", "region", "cand_idx", "is_best",
        "score", "dialect_prob", "lexicon_hit_ratio",
        "banned_hits", "banned_hit_ratio", "soft_ban_ratio",
        "total_matches", "quality", "text_preview"
    ]
    debug_file = None
    debug_writer = None
    if args.debug_tsv:
        tsv_path = Path(args.debug_tsv)
        tsv_path.parent.mkdir(parents=True, exist_ok=True)
        # resume이면 append, 아니면 새로 쓰기
        tsv_mode = "a" if resume_mode and tsv_path.exists() else "w"
        debug_file = open(tsv_path, tsv_mode, encoding="utf-8", newline="")
        debug_writer = csv.DictWriter(debug_file, fieldnames=debug_fields, delimiter="\t")
        if tsv_mode == "w":
            debug_writer.writeheader()

    # ── 메인 루프 (append 모드) ──
    n_written = 0
    n_errors = 0
    t0 = time.time()

    # resume이면 append, 처음이면 write
    file_mode = "a" if resume_mode else "w"

    with out_path.open(file_mode, encoding="utf-8") as fout:
        for s_i, sess in enumerate(todo):
            sid = sess["id"]
            region = sess["region"]
            turns = sess["turns"]
            seed_lex = sess.get("seed_lexemes", [])

            try:
                history: List[str] = []
                sys_outs: List[str] = []

                for t_i, user_utt in enumerate(turns):
                    # 1) B1 프롬프트 구성 (Planner/Retriever 없음)
                    prompt = build_b1_prompt(region, history, user_utt)

                    # 2) n=6 후보 생성
                    cands = generate_fn(prompt, n=args.n_cands)
                    if not cands:
                        print(f"[WARN] No candidates for {sid} turn {t_i}", file=sys.stderr)
                        cands = ["(no output)"]

                    # 3) Auditor reranking
                    best_idx, scored = auditor.rerank(cands, region, qualities=None)
                    best_text = cands[best_idx] if (best_idx >= 0 and cands) else ""

                    # 디버그 로그
                    if debug_writer:
                        for (idx, score, feats) in scored:
                            debug_writer.writerow({
                                "session_id": sid,
                                "turn_idx": t_i,
                                "region": region,
                                "cand_idx": idx,
                                "is_best": int(idx == best_idx),
                                "score": f"{score:.4f}",
                                "dialect_prob": f"{feats.get('dialect_prob', 0):.4f}",
                                "lexicon_hit_ratio": f"{feats.get('lexicon_hit_ratio', 0):.4f}",
                                "banned_hits": feats.get("banned_hits", 0),
                                "banned_hit_ratio": f"{feats.get('banned_hit_ratio', 0):.4f}",
                                "soft_ban_ratio": f"{feats.get('soft_ban_ratio', 0):.4f}",
                                "total_matches": feats.get("total_matches", 0),
                                "quality": f"{feats.get('quality', 0):.4f}",
                                "text_preview": cands[idx][:80],
                            })

                    sys_outs.append(best_text)
                    history.append(user_utt)
                    history.append(best_text)

                # 출력 레코드
                rec = {
                    "id": sid,
                    "region": region,
                    "seed_lexemes": seed_lex,
                    "systems": {
                        "B1_rerank": {"outputs": sys_outs}
                    }
                }
                fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                fout.flush()  # 세션마다 즉시 디스크에 쓰기
                n_written += 1

            except Exception as e:
                n_errors += 1
                print(f"[ERROR] {sid}: {type(e).__name__}: {e}", file=sys.stderr)
                # API 에러 시 잠시 대기 후 계속
                if "rate" in str(e).lower() or "limit" in str(e).lower():
                    print(f"[WAIT] Rate limit detected, sleeping 30s...", file=sys.stderr)
                    time.sleep(30)
                continue

            total_done = len(done_ids) + n_written
            if (s_i + 1) % 10 == 0:
                elapsed = time.time() - t0
                eta = (elapsed / (s_i + 1)) * (len(todo) - s_i - 1)
                print(f"  [{total_done}/{len(sessions)}] {elapsed:.1f}s elapsed, "
                      f"~{eta:.0f}s remaining", file=sys.stderr)

    if debug_file:
        debug_file.close()

    elapsed = time.time() - t0
    total_done = len(done_ids) + n_written
    print(f"\n[OK] Wrote {n_written} new sessions ({total_done}/{len(sessions)} total) "
          f"→ {out_path} ({elapsed:.1f}s)", file=sys.stderr)
    if n_errors:
        print(f"[WARN] {n_errors} sessions had errors — re-run to retry them", file=sys.stderr)


if __name__ == "__main__":
    main()
