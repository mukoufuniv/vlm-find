#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
eval_vision.py  (event-level logging & scoring, robust to low-fps processing)

- run:    動画/ストリームを処理し、1検出=1行の JSONL を出力
- score:  JSONL と注釈CSVから、イベント指標を算出
          * Episode Success_last@τ（GTの最終時刻と一致）
          * Episode Recall（区間内に1回でも検出）
          * First-Detection Delay（初回検出遅延の mean/median/P90）
          * Last Error MAE（|最終検出 - 最終GT| の平均絶対誤差）
          * FA/h（陰性時の誤警報率）

注釈CSVスキーマ（ヘッダ必須）
episode_id,video_path,class,appears,t_on_sec,t_off_sec,t_last_sec
  appears=1 の時に t_last_sec（必要に応じて t_on_sec/t_off_sec も）を記入
"""

import os
import sys
import csv
import json
import time
import math
import argparse
from typing import List, Dict, Any, Tuple

import cv2
from PIL import Image

import config
from vision_eval_ready import VLM_Detector


def to_pil(frame) -> Image.Image:
    """OpenCV BGR frame -> PIL RGB"""
    return Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))


def ensure_dir_for_file(path: str):
    d = os.path.dirname(path)
    if d and not os.path.exists(d):
        os.makedirs(d, exist_ok=True)


def write_jsonl(path: str, obj: Dict[str, Any]):
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(obj, ensure_ascii=False) + "\n")


# ---------------- Detector wrapper ----------------

class _Detector:
    """Wrapper around VLM_Detector with minimal interface used here."""

    def __init__(self):
        self.det = VLM_Detector()

    def run_detection(self, pil_img: Image.Image, return_results: bool = True):
        """
        pil_img: 1 frame
        return_results=True の場合、VLM_Detector 側で保持している last_results を返す
        """
        self.det.run_detection(pil_img, return_results=return_results)
        return getattr(self.det, "last_results", [])


def _best_effort_results(det: _Detector, pil: Image.Image) -> List[Dict[str, Any]]:
    """Detector からの結果を受け取り、例外時も安全に [] を返す"""
    try:
        res = det.run_detection(pil, return_results=True)
        if res is None:
            return []
        return res
    except Exception as e:
        print(f"[ERR] detection failed: {e}", file=sys.stderr)
        return []


def _normalize_results(raw: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """
    各検出結果を統一フォーマットに正規化
      { "cls": <class_name>, "score": <float>, "bbox": [x1,y1,x2,y2] }
    """
    norm = []
    for r in raw:
        cls = r.get("cls") or r.get("label") or "unknown"
        score = float(r.get("score", 0.0))
        bbox = r.get("bbox", None)
        if isinstance(bbox, (list, tuple)) and len(bbox) == 4:
            bbox = [float(b) for b in bbox]
        else:
            bbox = None
        norm.append({
            "cls": cls,
            "score": score,
            "bbox": bbox,
        })
    return norm


# ---------------- RUN (logging) ----------------

def cmd_run(args):
    source = args.source
    out_jsonl = args.out

    # --no_log 指定時は JSONL への書き込みを一切行わない
    do_log = not getattr(args, "no_log", False)

    classes_of_interest = None
    if args.classes is not None and args.classes.strip() != "":
        classes_of_interest = set([c.strip() for c in args.classes.split(",") if c.strip()])

    # 出力ファイルを用意（ログを書く場合のみ）
    if do_log:
        ensure_dir_for_file(out_jsonl)
        if args.overwrite and os.path.exists(out_jsonl):
            os.remove(out_jsonl)
        open(out_jsonl, "a", encoding="utf-8").close()

    # capture open
    if isinstance(source, str) and source.isdigit():
        cap = cv2.VideoCapture(int(source))
    else:
        cap = cv2.VideoCapture(source)
    if not cap or not cap.isOpened():
        cap = cv2.VideoCapture(getattr(config, "WEBCAM_DEVICE_ID", 0))
        if not cap or not cap.isOpened():
            print(f"[ERR] Cannot open source: {source}", file=sys.stderr)
            sys.exit(2)

    # video timeline fps（メタデータ）
    cap_fps = cap.get(cv2.CAP_PROP_FPS) or 0.0
    if cap_fps <= 1e-6:
        cap_fps = float(getattr(config, "PROCESSING_FPS", 10))

    det = _Detector()
    if do_log:
        print(f"[RUN] Logging detections to {out_jsonl}")
    else:
        print(f"[RUN] Running detection without JSONL logging (--no_log).")

    # 低fps運用の**忠実な再現**：間引きサンプリング
    process_fps = args.fps if args.fps > 0 else float(getattr(config, "PROCESSING_FPS", 10))
    step_video = (1.0 / process_fps) if process_fps > 0 else 0.0
    next_vt = 0.0  # 次に処理すべき video_time_sec

    start_wall = time.time()
    frame_idx = 0
    num_lines = 0
    last_t_video = 0.0
    processed_frames = 0  # 実際に検出処理を行ったフレーム数

    # ★ 推論処理時間の集計用
    det_time_total = 0.0  # to_pil + _best_effort_results にかかった合計時間 [sec]
    det_count = 0         # 推論を実行した回数

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # 真のビデオ時間（ファイル再生に対して決定的）
        t_video = frame_idx / cap_fps if cap_fps > 0 else (time.time() - start_wall)

        # サンプリング：このフレームの t_video が閾値に達するまで読み飛ばす
        if step_video > 0 and t_video + 1e-9 < next_vt:
            frame_idx += 1
            continue
        next_vt = t_video + step_video

        if args.max_seconds and t_video > args.max_seconds:
            break
        last_t_video = t_video

        # ★ 推論1回分の時間を計測（PIL 変換込み）
        t0 = time.time()
        pil = to_pil(frame)
        results_raw = _best_effort_results(det, pil)
        dt = time.time() - t0

        det_time_total += dt
        det_count += 1

        processed_frames += 1  # このフレームは detector に通した

        results = _normalize_results(results_raw)

        # デバッグ出力はログを取るときだけにする（no_log 時は静かに計測）
        # if do_log:
        #     print(f"[DBG] raw_results={len(results)} at t_video={t_video:.2f}s, frame={frame_idx}")

        if classes_of_interest is not None:
            results = [r for r in results if r.get("cls") in classes_of_interest]

        if do_log:
            for r in results:
                line = {
                    "time_sec": round(time.time() - start_wall, 3),
                    "video_time_sec": round(t_video, 3),
                    "frame_idx": frame_idx,
                    "cls": r.get("cls", "unknown"),
                    "score": float(r.get("score", 0.0)),
                    "bbox": r.get("bbox", None),
                    "source": source
                }
                write_jsonl(out_jsonl, line)
                num_lines += 1

        frame_idx += 1
        # vision_eval_ready.VLM_Detector を使っている場合のみ有効

    if hasattr(det.det, "flush_active_episodes"):
        print("[RUN] Flushing active episodes at end-of-video...")
        # flush_active_episodes は DB 保存もしつつ、フラッシュされたエピソード情報を返す
        flushed = det.det.flush_active_episodes(reason="EndOfVideo") or []
        if flushed and do_log:
            now_wall = time.time()
            for epi in flushed:
                line = {
                    "_event": "episode_flushed",
                    "reason": epi.get("reason", "EndOfVideo"),
                    "cls": epi.get("class"),
                    # 実行開始からの経過時間
                    "time_sec": round(now_wall - start_wall, 3),
                    # 動画タイムライン上での「最後に処理したフレームの時刻」
                    "video_time_sec": round(last_t_video, 3),
                    # DB 保存に使ったタイムスタンプなど
                    "flush_timestamp_str": epi.get("timestamp_str"),
                    "image_path": epi.get("image_path"),
                    "bbox": epi.get("bbox"),
                    "source": source,
                }
                write_jsonl(out_jsonl, line)
                num_lines += 1

    end_wall = time.time()
    elapsed = end_wall - start_wall

    cap.release()
    if do_log:
        write_jsonl(out_jsonl, {
            "_event": "end_of_run",
            "source": source,
            "num_detections": num_lines,
            "ended_at": end_wall,
            "elapsed_sec": elapsed,
            "processed_frames": processed_frames,
            # ★ 純粋な推論時間の統計を追記
            "det_time_total_sec": det_time_total,  # to_pil + VLM 推論の合計時間
            "det_count": det_count,                # 推論を行ったフレーム数
        })


# ---------------- SCORE (metrics) ----------------

def load_annotations(csv_path: str) -> List[Dict[str, Any]]:
    ann = []
    with open(csv_path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            row["appears"] = int(row.get("appears", 0))
            for k in ["t_on_sec", "t_off_sec", "t_last_sec"]:
                v = row.get(k, "")
                try:
                    row[k] = float(v) if v != "" else None
                except Exception:
                    row[k] = None
            ann.append(row)
    return ann


def collapse_times(times: List[float], max_gap: float) -> List[Tuple[float, float]]:
    """検出時刻列を max_gap 以内で束ねて [start, end] の区間列に変換"""
    if not times:
        return []
    times = sorted(times)
    intervals = []
    start = prev = times[0]
    for t in times[1:]:
        if t - prev <= max_gap:
            prev = t
        else:
            intervals.append((start, prev))
            start = prev = t
    intervals.append((start, prev))
    return intervals


def _det_time(d: Dict[str, Any]) -> float:
    return float(d.get("video_time_sec", d.get("time_sec", 0.0)))


def cmd_score(args):
    jsonl = args.log
    csv_path = args.ann
    tau = float(args.tau)
    link_tol = float(args.link_tolerance)
    max_gap = float(args.collapse_gap)
    classes = [c.strip() for c in args.classes.split(",")] if args.classes else None

    # ログ読み込み
    dets = []
    with open(jsonl, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            d = json.loads(line)
            # episode_flushed や end_of_run など、_event を持つ行は評価から除外
            if "_event" in d:
                continue

            # ==== クラス名の正規化（検出結果側）====
            cls = d.get("cls")
            if cls == "smartphone":
                d["cls"] = "phone"

            dets.append(d)

    # アノテーション
    anns = load_annotations(csv_path)

    # ==== クラス名の正規化（GT側）====
    for a in anns:
        if a.get("class") == "smartphone":
            a["class"] = "phone"
        if a.get("class") == "iphone":
            a["class"] = "phone"

    # クラス別の検出時刻
    det_times_by_cls: Dict[str, List[float]] = {}
    for d in dets:
        c = d.get("cls", "unknown")
        t = _det_time(d)
        det_times_by_cls.setdefault(c, []).append(t)

    # 収集用
    delays = []      # 初回検出遅延
    last_errs = []   # |t_last_pred - t_last_gt| のエラー
    ep_recalls = []  # Episode Recall
    ep_succ_last = []  # Episode Success_last@τ
    appears_gts = []
    appears_preds = []

    # 陰性（appears=0）の FA 集計用
    fa_events = 0
    neg_seconds_total = 0.0

    for ann in anns:
        c = ann.get("class")
        if classes and c not in classes:
            continue

        appears = ann["appears"]
        t_on, t_off, t_last_gt = ann.get("t_on_sec"), ann.get("t_off_sec"), ann.get("t_last_sec")
        times_all = sorted(det_times_by_cls.get(c, []))

        # 紐付対象の時刻（エピソード区間に link_tol を持たせて抽出）
        times_epi = []
        if t_on is not None and t_last_gt is not None:
            lo = t_on - link_tol
            hi = t_last_gt + link_tol
            times_epi = [t for t in times_all if lo <= t <= hi]

        # クラス全体について「一度でも検出されたか」は times_all から見る
        intervals_all = collapse_times(times_all, max_gap=max_gap)
        appears_pred = 1 if intervals_all else 0

        # Last の評価は「エピソード内の検出」だけから求める
        if times_epi:
            intervals_epi = collapse_times(times_epi, max_gap=max_gap)
            t_last_pred = intervals_epi[-1][1]  # エピソード内の最後の検出時刻
        else:
            t_last_pred = None

        # 指標算出
        success_last = None
        if appears == 1:
            # Episode Recall（1回でも検出があれば成功）
            epi_recall = 1 if times_epi else 0

            # First-Detection Delay
            if times_epi and t_on is not None:
                delays.append(max(0.0, min(times_epi) - t_on))

            # Last Error / Success_last
            if t_last_pred is not None and t_last_gt is not None:
                last_error = abs(t_last_pred - t_last_gt)
                last_errs.append(last_error)
                success_last = 1 if last_error <= tau else 0
            else:
                success_last = 0  # 検出なし扱い

            ep_recalls.append(epi_recall)
            ep_succ_last.append(success_last if success_last is not None else 0)

        else:
            # 陰性エピソード：FA/h の計算用
            if times_all:
                # ★ エピソード単位に時刻をまとめる
                intervals_all = collapse_times(times_all, max_gap=max_gap)
                num_fa_episodes = len(intervals_all)

                # エピソード単位で FA をカウント
                fa_events += num_fa_episodes

                # 陰性時間の長さの近似
                #   - デフォルトの neg_duration
                #   - もしくは検出が発生した区間の全体スパン
                neg_duration = args.neg_duration
                if intervals_all:
                    span_start = min(s for (s, _) in intervals_all)
                    span_end   = max(e for (_, e) in intervals_all)
                    span = max(0.0, span_end - span_start)
                else:
                    span = 0.0

                neg_seconds_total += max(neg_duration, span)
            else:
                # 検出ゼロの完全陰性エピソード
                neg_seconds_total += args.neg_duration


        appears_gts.append(appears)
        appears_preds.append(appears_pred)

    # 集計
    def _safe_mean(xs: List[float]) -> float:
        return sum(xs) / len(xs) if xs else float("nan")

    def _safe_median(xs: List[float]) -> float:
        if not xs:
            return float("nan")
        s = sorted(xs)
        n = len(s)
        mid = n // 2
        if n % 2 == 1:
            return s[mid]
        return 0.5 * (s[mid - 1] + s[mid])

    def _safe_percentile(xs: List[float], p: float) -> float:
        if not xs:
            return float("nan")
        s = sorted(xs)
        k = (len(s) - 1) * p / 100.0
        f = math.floor(k)
        c = math.ceil(k)
        if f == c:
            return s[int(k)]
        return s[f] * (c - k) + s[c] * (k - f)

    # Episode Success_last@τ は「appears=1 のエピソードのみ」を母数とする
    if ep_succ_last:
        success_last_rate = sum(ep_succ_last) / len(ep_succ_last)
    else:
        success_last_rate = float("nan")

    # Episode Recall
    if ep_recalls:
        ep_recall_mean = sum(ep_recalls) / len(ep_recalls)
    else:
        ep_recall_mean = float("nan")

    # First Detection Delay
    fdd_mean = _safe_mean(delays)
    fdd_med = _safe_median(delays)
    fdd_p90 = _safe_percentile(delays, 90.0)

    # Last Error
    last_err_mae = _safe_mean(last_errs)

    # FA/h
    fa_per_hour = (fa_events / neg_seconds_total * 3600.0) if neg_seconds_total > 0 else float("nan")

    # 出力
    os.makedirs(args.out_dir, exist_ok=True)
    base = os.path.splitext(os.path.basename(jsonl))[0]
    out_json = os.path.join(args.out_dir, f"{base}_metrics.json")

    metrics = {
        "tau": tau,
        "link_tolerance": link_tol,
        "collapse_gap": max_gap,
        "episode_success_last_rate": success_last_rate,
        "episode_recall_mean": ep_recall_mean,
        "first_detection_delay_mean": fdd_mean,
        "first_detection_delay_median": fdd_med,
        "first_detection_delay_p90": fdd_p90,
        "last_error_mae": last_err_mae,
        "fa_per_hour": fa_per_hour,
        "num_episodes": len(ep_recalls),
        "num_positive_episodes": sum(1 for a in anns if a["appears"] == 1),
        "num_negative_episodes": sum(1 for a in anns if a["appears"] == 0),
    }

    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)

    print(f"[SCORE] metrics written to {out_json}")
    print(json.dumps(metrics, ensure_ascii=False, indent=2))


# ---------------- main ----------------

def main():
    ap = argparse.ArgumentParser(description="Vision logging & scoring tool")
    sub = ap.add_subparsers()

    # run
    ap_run = sub.add_parser("run", help="Run detection and log JSONL")
    ap_run.add_argument("--source", required=True, help="Video file path or camera index")
    ap_run.add_argument("--out", required=True, help="Output JSONL path")
    ap_run.add_argument("--fps", type=float, default=0.0, help="Processing FPS (0=auto/PROCESSING_FPS)")
    ap_run.add_argument("--max_seconds", type=float, default=0.0, help="Stop after N seconds (0=no limit)")
    ap_run.add_argument("--classes", type=str, default="", help="Comma-separated class filter")
    ap_run.add_argument("--overwrite", action="store_true", help="Overwrite existing JSONL")
    ap_run.add_argument(
        "--no_log",
        action="store_true",
        help="Do not write JSONL log (only run detection & measure FPS)"
    )
    ap_run.set_defaults(func=cmd_run)

    # score
    ap_score = sub.add_parser("score", help="Score JSONL with annotation CSV")
    ap_score.add_argument("--log", required=True, help="Input JSONL path")
    ap_score.add_argument("--ann", required=True, help="Annotation CSV path")
    ap_score.add_argument("--classes", type=str, default="", help="Comma-separated class filter")
    ap_score.add_argument("--tau", type=float, default=0.5, help="Tolerance (sec) for last-time success")
    ap_score.add_argument("--collapse_gap", type=float, default=0.5, help="時刻のまとまり（interval化）とみなす最大ギャップ秒")
    ap_score.add_argument("--link_tolerance", type=float, default=0.5, help="エピソード区間との紐付け許容（±秒）")
    ap_score.add_argument("--neg_duration", type=float, default=60.0, help="陰性エピソードの想定時間（秒）")
    ap_score.add_argument("--out_dir", required=True, help="Output directory for metrics")
    ap_score.set_defaults(func=cmd_score)

    args = ap.parse_args()
    if not hasattr(args, "func"):
        ap.print_help()
        sys.exit(1)
    args.func(args)


if __name__ == "__main__":
    main()
