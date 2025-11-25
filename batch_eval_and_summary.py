#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
batch_eval_and_summary.py

Video/ 配下のすべての動画について:
  1) eval_vision.cmd_run で JSONL ログを生成
  2) 対応する GT CSV と eval_vision.cmd_score でクラスごとに評価
  3) 物体クラスごとの Episode Recall（グローバル）と
     全体 Episode Recall を集計して表示・保存する
  4) 各クラスについて、「GTにそのクラスが一度も登場しない動画」を
     陰性動画とみなし、誤検出 (False Alarm) を集計して FA/h を算出する
  5) 各クラスについて、GT 側の「最新エピソード」を正解とみなした
     Latest Episode Hit Rate（Hit@1, per-video）と MRR を算出する
  6) 各動画について eval_vision.run が出力した
     processed_frames / elapsed_sec から processing FPS を集計し，
     全体の平均 FPS を算出する

前提:
  - 動画: Video/<name>.MOV など
  - GT:   GT/<name>.csv
          (episode_id,video_path,class,appears,t_on_sec,t_off_sec,t_last_sec)
  - ログ: log3/<name>.jsonl
  - 評価結果: metrics3/<class>/<name>_metrics.json
"""

import os
import json
import math
import csv
import argparse
from types import SimpleNamespace

import eval_vision  # 同じディレクトリにある eval_vision.py を import する想定
import config       # クラス正規化ルールを利用する

# ---------------- 設定 ----------------

VIDEO_DIR = "Video"
GT_DIR = "GT"
LOG_DIR = "log3"
METRICS_ROOT = "metrics3"

# 評価対象クラス：config.CLASS_ALIASES のキーを正とみなす
CLASSES = list(config.CLASS_ALIASES.keys())

# alias → canonical の対応表を事前に作っておく（全部小文字で比較）
ALIAS_TO_CANON = {}
for canon, aliases in config.CLASS_ALIASES.items():
    # canonical 自身
    ALIAS_TO_CANON[canon.lower()] = canon
    # alias 群
    for a in aliases:
        ALIAS_TO_CANON[str(a).lower()] = canon


def canonical_class_name(raw_cls: str):
    """
    config.CLASS_ALIASES に基づいてクラス名を正規化する。
    - raw_cls: ログや GT に書かれている生のクラス名
    - 戻り値: CLASSES に含まれる正規化クラス名 もしくは None

    CLASSES に含まれないクラス（cup など）は None を返す。
    """
    if not raw_cls:
        return None
    name = str(raw_cls).strip().lower()
    canon = ALIAS_TO_CANON.get(name)
    if canon in CLASSES:
        return canon
    return None


# detection の FPS や score のハイパラ
PROCESS_FPS = 0.0      # 0.0 なら config.PROCESSING_FPS に従う
TAU = 0.5              # 許容誤差 [sec]（latest 判定でも使用）
COLLAPSE_GAP = 0.5     # detection 時刻を 1 episode とみなす最大ギャップ [sec]
LINK_TOL = 0.5         # GT 区間との紐付け許容 [sec]
NEG_DURATION = 60.0    # 陰性エピソードの想定時間 [sec]（cmd_score 用パラメータ）


# ---------------- ユーティリティ ----------------

def list_videos(video_dir: str):
    videos = []
    if not os.path.isdir(video_dir):
        return videos
    for name in os.listdir(video_dir):
        if name.lower().endswith((".mov", ".mp4", ".m4v")):
            videos.append(os.path.join(video_dir, name))
    return sorted(videos)


def analyze_gt_for_class(ann_path: str, target_class: str):
    """
    指定クラスに対して:
      - そのクラスの陽性エピソードが存在するかどうか (is_positive)
      - 動画全体の長さ [sec] (duration_sec; GT中の時刻のmaxで近似)
    を返す。

    クラス名の比較には canonical_class_name を用い、
    config.CLASS_ALIASES に基づいて正規化してから比較する。
    """
    if not os.path.exists(ann_path):
        return False, 0.0

    is_positive = False    # 「この動画に target_class の陽性があるか？」
    max_t = 0.0            # 動画長を GT 上の最大時刻で近似

    with open(ann_path, "r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            raw_cls = (row.get("class") or "").strip()
            canon_cls = canonical_class_name(raw_cls)

            if canon_cls == target_class:
                appears_str = (row.get("appears") or "").strip()
                # appears が 1 / true / yes 的な値なら陽性
                if appears_str in ("1", "true", "True", "yes", "YES"):
                    is_positive = True

            # 動画長の推定： t_off_sec, t_last_sec, t_on_sec の最大値を取る
            for key in ("t_off_sec", "t_last_sec", "t_on_sec"):
                if key in row and row[key]:
                    try:
                        t = float(row[key])
                        if t > max_t:
                            max_t = t
                    except ValueError:
                        pass

    return is_positive, max_t


def get_latest_gt_episode_range(ann_path: str, target_class: str):
    """
    GT CSV から target_class の陽性エピソードだけを取り出し，
    「最後に現れたエピソード」を見つけて，
    そのエピソードの [t_start, t_end] を返す（タプル）。

    t_start は t_on_sec 優先，
    t_end は t_last_sec → t_off_sec → t_on_sec の順に使う。

    クラス名は canonical_class_name で正規化して比較する。
    陽性エピソードがなければ None を返す。
    """
    if not os.path.exists(ann_path):
        return None

    latest_ref_t = None
    latest_ep = None  # (t_on, t_off, t_last)

    def _to_float(v):
        try:
            return float(v) if v not in ("", None) else None
        except ValueError:
            return None

    with open(ann_path, "r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            raw_cls = (row.get("class") or "").strip()
            canon_cls = canonical_class_name(raw_cls)

            if canon_cls != target_class:
                continue

            appears_str = (row.get("appears") or "").strip()
            if appears_str not in ("1", "true", "True", "yes", "YES"):
                continue

            t_on = _to_float(row.get("t_on_sec"))
            t_off = _to_float(row.get("t_off_sec"))
            t_last = _to_float(row.get("t_last_sec"))

            # 「エピソードの終わり」を表す代表時刻
            t_ref = t_last if t_last is not None else (t_off if t_off is not None else t_on)
            if t_ref is None:
                continue

            if latest_ref_t is None or t_ref > latest_ref_t:
                latest_ref_t = t_ref
                latest_ep = (t_on, t_off, t_last)

    if latest_ep is None:
        return None

    t_on, t_off, t_last = latest_ep

    # 開始時刻 t_start
    if t_on is not None:
        t_start = t_on
    else:
        # t_on が無い場合は、手がかりとして最小の非 None を使う
        candidates = [t for t in (t_off, t_last) if t is not None]
        t_start = min(candidates) if candidates else None

    # 終了時刻 t_end
    if t_last is not None:
        t_end = t_last
    elif t_off is not None:
        t_end = t_off
    else:
        t_end = t_on  # 最後の手段

    if t_start is None or t_end is None:
        return None

    return (t_start, t_end)


def get_detection_times(log_path: str, target_class: str):
    """
    JSONL ログから target_class の検出時刻をすべて取得し，
    昇順（古い→新しい）ソートしたリストを返す。
    検出が 1 度も無ければ空リスト。

    cls は canonical_class_name で正規化してから比較する。
    """
    if not os.path.exists(log_path):
        return []

    times = []
    with open(log_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            d = json.loads(line)
            if "_event" in d:
                # episode_flushed や end_of_run などは除外
                continue

            det_cls_raw = d.get("cls")
            canon_cls = canonical_class_name(det_cls_raw)
            if canon_cls != target_class:
                continue

            try:
                t = float(d.get("video_time_sec", d.get("time_sec", 0.0)))
            except (TypeError, ValueError):
                continue

            times.append(t)

    times.sort()
    return times


def get_last_detection_time(log_path: str, target_class: str):
    """
    JSONL ログから target_class の検出時刻をすべて集め，
    そのうち最大のもの（最後の検出時刻）を返す。

    検出が 1 度もなければ None を返す。
    """
    times = get_detection_times(log_path, target_class)
    if not times:
        return None
    return times[-1]


# ---------------- バッチ実行 ----------------

def run_and_score_all(skip_run: bool = False, no_log: bool = False):
    """
    すべての動画について eval_vision.run（必要に応じて）と score を実行する。

    Parameters
    ----------
    skip_run : bool
        True のときは detection run を行わず、既存の log/*.jsonl を用いて
        score とサマリだけ行う。
    no_log : bool
        True のときは eval_vision.run を --no_log モードで実行する。
        この場合 JSONL ログが残らないため score はスキップする。
    """
    os.makedirs(LOG_DIR, exist_ok=True)

    videos = list_videos(VIDEO_DIR)
    if not videos:
        print(f"[WARN] no videos found in {VIDEO_DIR}/")
        return

    print(f"[INFO] found {len(videos)} videos")
    for vpath in videos:
        basename = os.path.basename(vpath)          # e.g. glasses_hand3.MOV
        stem, _ = os.path.splitext(basename)        # e.g. glasses_hand3

        log_path = os.path.join(LOG_DIR, f"{stem}.jsonl")
        ann_path = os.path.join(GT_DIR, f"{stem}.csv")

        if not os.path.exists(ann_path):
            print(f"[WARN] GT not found for {vpath}, expected {ann_path}, skip this video")
            continue

        # 1) detection run（全クラスまとめて1回だけ）
        if not skip_run:
            print(f"[RUN] {vpath} -> {log_path}  (no_log={no_log})")
            run_args = SimpleNamespace(
                source=vpath,
                out=log_path,
                fps=PROCESS_FPS,
                max_seconds=0.0,
                classes="",      # フィルタしない（全クラスログする）
                overwrite=True,
                no_log=no_log,
            )
            eval_vision.cmd_run(run_args)

        # no_log モードでは JSONL ログが残らないので score は行えない
        if no_log:
            continue

        # 2) クラスごとに score
        for cls in CLASSES:
            out_dir = os.path.join(METRICS_ROOT, cls)
            os.makedirs(out_dir, exist_ok=True)

            print(f"[SCORE] {basename} / class={cls}")
            score_args = SimpleNamespace(
                log=log_path,
                ann=ann_path,
                classes=cls,
                tau=TAU,
                collapse_gap=COLLAPSE_GAP,
                link_tolerance=LINK_TOL,
                neg_duration=NEG_DURATION,
                out_dir=out_dir,
            )
            eval_vision.cmd_score(score_args)


# ---------------- FPS 集計 ----------------

def summarize_fps():
    """
    log/<stem>.jsonl 内の `_event: "end_of_run"` 行から
      - processed_frames
      - elapsed_sec
      - det_time_total_sec
      - det_count
    を読んで、動画ごとの処理 FPS と「純粋な推論FPS」を算出し，
    さらに全体の平均をまとめる。

    戻り値:
      dict = {
        "num_videos_with_stats": int,
        "overall_avg_fps": float or nan,       # total_frames / total_elapsed
        "mean_per_video_fps": float or nan,    # 各動画 FPS の単純平均
        "det_num_videos_with_stats": int,
        "det_overall_avg_fps": float or nan,   # total_det_count / total_det_time
        "det_mean_per_video_fps": float or nan,# 各動画 det_fps の単純平均
        "det_global_avg_ms_per_frame": float or nan,      # 全体での平均 ms/frame
        "det_mean_per_video_ms_per_frame": float or nan,  # 各動画の avg_ms の単純平均
      }
    """
    videos = list_videos(VIDEO_DIR)

    # ---- 全体スループット (processed_frames / elapsed_sec) ----
    total_frames = 0
    total_elapsed = 0.0
    fps_list = []
    num_videos_with_stats = 0

    # ---- 純粋な推論時間 (det_time_total_sec / det_count) ----
    det_total_time = 0.0   # 全動画合計の det_time_total_sec
    det_total_count = 0    # 全動画合計の det_count
    det_fps_list = []      # 各動画ごとの det_count / det_time_total_sec
    det_ms_list = []       # 各動画ごとの (det_time_total_sec / det_count)*1000
    det_num_videos_with_stats = 0

    for vpath in videos:
        basename = os.path.basename(vpath)
        stem, _ = os.path.splitext(basename)
        log_path = os.path.join(LOG_DIR, f"{stem}.jsonl")
        if not os.path.exists(log_path):
            continue

        processed_frames = None
        elapsed_sec = None
        det_time_total_sec = None
        det_count = None

        # JSONL を頭から読み、一番最後に現れる end_of_run を取る
        with open(log_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    d = json.loads(line)
                except Exception:
                    continue
                if d.get("_event") == "end_of_run":
                    processed_frames = d.get("processed_frames", None)
                    elapsed_sec = d.get("elapsed_sec", None)
                    # eval_vision 側で追加した推論時間の統計を読む
                    det_time_total_sec = d.get("det_time_total_sec", None)
                    det_count = d.get("det_count", None)

        # ---- スループット FPS ----
        try:
            if processed_frames is not None and elapsed_sec is not None:
                processed_frames = int(processed_frames)
                elapsed_sec = float(elapsed_sec)
            else:
                processed_frames = None
                elapsed_sec = None
        except (ValueError, TypeError):
            processed_frames = None
            elapsed_sec = None

        if processed_frames is not None and elapsed_sec is not None:
            if elapsed_sec > 0.0 and processed_frames >= 0:
                fps = processed_frames / elapsed_sec
                fps_list.append(fps)
                total_frames += processed_frames
                total_elapsed += elapsed_sec
                num_videos_with_stats += 1

        # ---- 純粋な推論 FPS / ms ----
        try:
            if det_time_total_sec is not None and det_count is not None:
                det_time_total_sec = float(det_time_total_sec)
                det_count = int(det_count)
            else:
                det_time_total_sec = None
                det_count = None
        except (ValueError, TypeError):
            det_time_total_sec = None
            det_count = None

        if det_time_total_sec is not None and det_count is not None:
            if det_time_total_sec > 0.0 and det_count > 0:
                det_fps = det_count / det_time_total_sec
                det_ms = (det_time_total_sec / det_count) * 1000.0
                det_fps_list.append(det_fps)
                det_ms_list.append(det_ms)
                det_total_time += det_time_total_sec
                det_total_count += det_count
                det_num_videos_with_stats += 1

    # ---- 全体 FPS（スループット）----
    if total_elapsed > 0.0:
        overall_avg_fps = total_frames / total_elapsed
    else:
        overall_avg_fps = float("nan")

    if fps_list:
        mean_per_video_fps = sum(fps_list) / len(fps_list)
    else:
        mean_per_video_fps = float("nan")

    # ---- 純粋な推論 FPS / ms ----
    if det_total_time > 0.0 and det_total_count > 0:
        det_overall_avg_fps = det_total_count / det_total_time
        det_global_avg_ms = (det_total_time / det_total_count) * 1000.0
    else:
        det_overall_avg_fps = float("nan")
        det_global_avg_ms = float("nan")

    if det_fps_list:
        det_mean_per_video_fps = sum(det_fps_list) / len(det_fps_list)
    else:
        det_mean_per_video_fps = float("nan")

    if det_ms_list:
        det_mean_per_video_ms = sum(det_ms_list) / len(det_ms_list)
    else:
        det_mean_per_video_ms = float("nan")

    # ---- 標準出力にまとめて表示 ----

    print("\n===== Throughput Summary (processing FPS) =====")
    print(f"- videos with stats     : {num_videos_with_stats}")
    if isinstance(overall_avg_fps, float) and math.isnan(overall_avg_fps):
        print(f"- overall_avg_fps       : nan")
    else:
        print(f"- overall_avg_fps       : {overall_avg_fps:.3f} FPS (total_frames/total_time)")
    if isinstance(mean_per_video_fps, float) and math.isnan(mean_per_video_fps):
        print(f"- mean_per_video_fps    : nan")
    else:
        print(f"- mean_per_video_fps    : {mean_per_video_fps:.3f} FPS (per-video simple mean)")

    print("\n===== Detection-only Summary (pure inference time) =====")
    print(f"- videos with stats     : {det_num_videos_with_stats}")
    if isinstance(det_overall_avg_fps, float) and math.isnan(det_overall_avg_fps):
        print(f"- det_overall_avg_fps   : nan")
    else:
        print(f"- det_overall_avg_fps   : {det_overall_avg_fps:.3f} FPS (total_det_count/total_det_time)")
    if isinstance(det_mean_per_video_fps, float) and math.isnan(det_mean_per_video_fps):
        print(f"- det_mean_per_video_fps: nan")
    else:
        print(f"- det_mean_per_video_fps: {det_mean_per_video_fps:.3f} FPS (per-video simple mean)")
    if isinstance(det_global_avg_ms, float) and math.isnan(det_global_avg_ms):
        print(f"- det_global_avg_ms     : nan ms/frame")
    else:
        print(f"- det_global_avg_ms     : {det_global_avg_ms:.3f} ms/frame (global average)")
    if isinstance(det_mean_per_video_ms, float) and math.isnan(det_mean_per_video_ms):
        print(f"- det_mean_per_video_ms : nan ms/frame")
    else:
        print(f"- det_mean_per_video_ms : {det_mean_per_video_ms:.3f} ms/frame (per-video simple mean)")

    return {
        "num_videos_with_stats": num_videos_with_stats,
        "overall_avg_fps": overall_avg_fps,
        "mean_per_video_fps": mean_per_video_fps,
        "det_num_videos_with_stats": det_num_videos_with_stats,
        "det_overall_avg_fps": det_overall_avg_fps,
        "det_mean_per_video_fps": det_mean_per_video_fps,
        "det_global_avg_ms_per_frame": det_global_avg_ms,
        "det_mean_per_video_ms_per_frame": det_mean_per_video_ms,
    }


# ---------------- 集計（エピソードリコール + 誤検出 + 最新EP Hit@1/MRR） ----------------

def summarize_episode_recall():
    """
    metrics/<class>/*.json を読み込み、
    - クラスごとの Episode Recall（全動画・全エピソードで集計）
    - 全クラス合計の Episode Recall
    を計算

    さらに、GT にそのクラスが一度も登場しない動画を「陰性動画」とみなし、
    log/*.jsonl における当該クラスの検出回数を False Alarm として集計し、
    - クラスごとの FA/h (False Alarm per Hour)
    - 陰性動画本数、FAが出た陰性動画本数
    も合わせて計算する。

    さらに、GT 側で「そのクラスが出現する動画」について、
    各動画の最新エピソード区間とログ側の検出ランキングから，
    Latest Episode Hit Rate（Hit@1, per-video）と
    MRR（Mean Reciprocal Rank）を算出する。

    最後に、log/*.jsonl の end_of_run から処理 FPS を集計する。

    結果は標準出力と metrics/summary_episode_recall.json に保存する。
    """

    summary = {
        "per_class": {},
        "overall": {},
    }

    # ---------------- Episode Recall の集計 ----------------

    total_detected_all = 0
    total_episodes_all = 0

    for cls in CLASSES:
        cls_dir = os.path.join(METRICS_ROOT, cls)
        if not os.path.isdir(cls_dir):
            print(f"[WARN] metrics dir not found for class={cls}: {cls_dir}")
            continue

        detected_sum = 0
        episodes_sum = 0

        for name in os.listdir(cls_dir):
            if not name.endswith("_metrics.json"):
                continue
            path = os.path.join(cls_dir, name)
            with open(path, "r", encoding="utf-8") as f:
                m = json.load(f)

            ep_recall_mean = m.get("episode_recall_mean", float("nan"))
            num_pos = m.get("num_positive_episodes", 0)

            if num_pos <= 0 or (isinstance(ep_recall_mean, float) and math.isnan(ep_recall_mean)):
                continue

            # ep_recall_mean = (#detected / #positive)
            detected_approx = ep_recall_mean * num_pos
            detected = int(round(detected_approx))

            detected_sum += detected
            episodes_sum += num_pos

        if episodes_sum > 0:
            cls_recall = detected_sum / episodes_sum
        else:
            cls_recall = float("nan")

        summary["per_class"][cls] = {
            "episode_recall": cls_recall,
            "num_positive_episodes": episodes_sum,
            "num_detected_episodes": detected_sum,
        }

        total_detected_all += detected_sum
        total_episodes_all += episodes_sum

    if total_episodes_all > 0:
        overall_recall = total_detected_all / total_episodes_all
    else:
        overall_recall = float("nan")

    summary["overall"].update({
        "episode_recall": overall_recall,
        "num_positive_episodes": total_episodes_all,
        "num_detected_episodes": total_detected_all,
    })

    # ---------------- False Alarm (陰性動画) の集計 ----------------

    total_fa_all = 0
    total_neg_seconds_all = 0.0

    videos = list_videos(VIDEO_DIR)

    print("\n===== False Alarm Summary (negative videos only) =====")

    for cls in CLASSES:
        fa_sum = 0
        neg_seconds_sum = 0.0
        neg_video_count = 0
        neg_video_with_fa = 0

        for vpath in videos:
            basename = os.path.basename(vpath)
            stem, _ = os.path.splitext(basename)
            ann_path = os.path.join(GT_DIR, f"{stem}.csv")
            log_path = os.path.join(LOG_DIR, f"{stem}.jsonl")

            if not os.path.exists(ann_path) or not os.path.exists(log_path):
                continue

            # この動画が target class に対して陽性か／陰性か，動画長はどれくらいか
            is_positive, duration_sec = analyze_gt_for_class(ann_path, cls)
            if is_positive:
                # 陽性動画は Episode Recall 側で評価しているので，ここでは除外
                continue

            if duration_sec <= 0.0:
                # 長さが取れない場合は FA/h が計算できないのでスキップ
                continue

            neg_video_count += 1
            neg_seconds_sum += duration_sec

            # ログから当該クラスの検出回数をカウント（全部 False Alarm）
            fa_count_this_video = 0
            with open(log_path, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    d = json.loads(line)
                    if "_event" in d:
                        # episode_flushed などの管理用イベントは除外
                        continue
                    det_cls_raw = d.get("cls")
                    canon_cls = canonical_class_name(det_cls_raw)
                    if canon_cls == cls:
                        fa_count_this_video += 1

            fa_sum += fa_count_this_video
            if fa_count_this_video > 0:
                neg_video_with_fa += 1

        if neg_seconds_sum > 0.0:
            fa_per_hour = fa_sum / neg_seconds_sum * 3600.0
        else:
            fa_per_hour = float("nan")

        entry = summary["per_class"].setdefault(cls, {})
        entry.update({
            "fa_per_hour": fa_per_hour,
            "num_false_alarms": fa_sum,
            "total_negative_seconds": neg_seconds_sum,
            "num_negative_videos": neg_video_count,
            "num_negative_videos_with_fa": neg_video_with_fa,
        })

        total_fa_all += fa_sum
        total_neg_seconds_all += neg_seconds_sum

        if isinstance(fa_per_hour, float) and math.isnan(fa_per_hour):
            fa_str = "nan"
        else:
            fa_str = f"{fa_per_hour:.3f}"
        print(
            f"- {cls:8s}: FA/h={fa_str}  "
            f"(FA={fa_sum}, neg_videos_with_FA={neg_video_with_fa}/{neg_video_count}, "
            f"neg_time={neg_seconds_sum/60.0:.1f} min)"
        )

    if total_neg_seconds_all > 0.0:
        overall_fa_per_hour = total_fa_all / total_neg_seconds_all * 3600.0
    else:
        overall_fa_per_hour = float("nan")

    summary["overall"].update({
        "fa_per_hour": overall_fa_per_hour,
        "num_false_alarms": total_fa_all,
        "total_negative_seconds": total_neg_seconds_all,
    })

    # ---------------- Latest Episode Hit@1 / MRR（per-video） ----------------

    print("\n===== Latest Episode Hit@1 / MRR (per video, GT-latest as correct) =====")

    total_videos_with_cls_all = 0
    total_latest_hit_all = 0
    total_rr_all = 0.0

    def fmt_float(x):
        return "nan" if (isinstance(x, float) and math.isnan(x)) else f"{x:.3f}"

    for cls in CLASSES:
        num_videos_with_cls = 0
        num_videos_latest_hit = 0
        sum_rr = 0.0

        for vpath in videos:
            basename = os.path.basename(vpath)
            stem, _ = os.path.splitext(basename)
            ann_path = os.path.join(GT_DIR, f"{stem}.csv")
            log_path = os.path.join(LOG_DIR, f"{stem}.jsonl")

            if not os.path.exists(ann_path) or not os.path.exists(log_path):
                continue

            # この動画における target_class の「最新エピソード」の GT 区間
            latest_range = get_latest_gt_episode_range(ann_path, cls)
            if latest_range is None:
                # この動画には target_class の陽性エピソードが存在しない
                continue

            t_start, t_end = latest_range
            num_videos_with_cls += 1

            # この動画における cls の検出時刻リスト
            det_times = get_detection_times(log_path, cls)
            if not det_times:
                # 一度も検出できていない → RR=0, Hit=0
                continue

            # Hit@1（= Latest Episode Hit Rate）
            last_det_t = det_times[-1]
            if (t_start - TAU) <= last_det_t <= (t_end + TAU):
                num_videos_latest_hit += 1

            # MRR 用の Reciprocal Rank
            # 新しい順（時刻の大きい順）に並べて 1,2,3,... の順位を付ける
            rr = 0.0
            for rank, t in enumerate(reversed(det_times), start=1):
                if (t_start - TAU) <= t <= (t_end + TAU):
                    rr = 1.0 / rank
                    break
            sum_rr += rr

        if num_videos_with_cls > 0:
            latest_hit_rate = num_videos_latest_hit / num_videos_with_cls
            mrr = sum_rr / num_videos_with_cls
        else:
            latest_hit_rate = float("nan")
            mrr = float("nan")

        entry = summary["per_class"].setdefault(cls, {})
        entry.update({
            "latest_episode_hit_rate": latest_hit_rate,  # Hit@1
            "mrr_latest_episode": mrr,
            "num_videos_with_class": num_videos_with_cls,
            "num_videos_latest_hit": num_videos_latest_hit,
        })

        total_videos_with_cls_all += num_videos_with_cls
        total_latest_hit_all += num_videos_latest_hit
        total_rr_all += sum_rr

        print(
            f"- {cls:8s}: Hit@1={fmt_float(latest_hit_rate)}  "
            f"MRR={fmt_float(mrr)}  "
            f"(videos={num_videos_with_cls})"
        )

    if total_videos_with_cls_all > 0:
        overall_latest_hit_rate = total_latest_hit_all / total_videos_with_cls_all
        overall_mrr = total_rr_all / total_videos_with_cls_all
    else:
        overall_latest_hit_rate = float("nan")
        overall_mrr = float("nan")

    summary["overall"].update({
        "latest_episode_hit_rate": overall_latest_hit_rate,
        "mrr_latest_episode": overall_mrr,
        "num_videos_with_class": total_videos_with_cls_all,
        "num_videos_latest_hit": total_latest_hit_all,
    })

    print("---------------------------------")
    print(
        f"  OVERALL: Hit@1={fmt_float(overall_latest_hit_rate)}  "
        f"MRR={fmt_float(overall_mrr)}  "
        f"(hit {total_latest_hit_all} / {total_videos_with_cls_all} videos)"
    )

    # ---------------- Episode Recall の表示 ----------------

    if isinstance(summary["overall"]["episode_recall"], float) and math.isnan(summary["overall"]["episode_recall"]):
        r_all_str = "nan"
    else:
        r_all_str = f"{summary['overall']['episode_recall']:.3f}"

    print("\n===== Episode Recall Summary =====")
    for cls, info in summary["per_class"].items():
        r = info.get("episode_recall", float("nan"))
        ne = info.get("num_positive_episodes", 0)
        nd = info.get("num_detected_episodes", 0)
        if isinstance(r, float) and math.isnan(r):
            r_str = "nan"
        else:
            r_str = f"{r:.3f}"
        print(f"- {cls:8s}: recall={r_str}  (detected {nd} / {ne} episodes)")

    print("---------------------------------")
    print(
        f"  OVERALL: recall={r_all_str}  "
        f"(detected {summary['overall']['num_detected_episodes']} / "
        f"{summary['overall']['num_positive_episodes']} episodes)"
    )

    # ---------------- FPS Summary ----------------

    fps_stats = summarize_fps()
    summary["throughput"] = fps_stats

    # JSON にも保存
    os.makedirs(METRICS_ROOT, exist_ok=True)
    summary_path = os.path.join(METRICS_ROOT, "summary_episode_recall.json")
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(f"\n[INFO] summary saved to {summary_path}")


# ---------------- main ----------------

def main():
    parser = argparse.ArgumentParser(
        description="Run eval_vision on all videos, score, and summarize metrics."
    )
    parser.add_argument(
        "--skip-run",
        action="store_true",
        help="既存の log/*.jsonl を利用し、検出(run)をスキップしてスコアリングとサマリだけ実行する"
    )
    parser.add_argument(
        "-nolog", "--no_log",
        action="store_true",
        help="eval_vision.run を no_log モードで実行（JSONL ログを書かずに FPS だけ測定）"
    )
    args = parser.parse_args()

    # バッチ実行
    run_and_score_all(skip_run=args.skip_run, no_log=args.no_log)

    # サマリ
    if not args.no_log:
        summarize_episode_recall()
    else:
        print(
            "\n[INFO] -nolog モードのため、Episode Recall / FA/h / Latest Hit / MRR などの\n"
            "       指標集計はスキップしました。各動画の FPS は eval_vision.run の\n"
            "       [RUN] 出力行に表示されます。"
        )


if __name__ == "__main__":
    main()
