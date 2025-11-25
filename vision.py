# vision.py (全面改訂版 -> クラス単位エピソード管理版)

import re
import os
from datetime import datetime

import torch
from PIL import ImageDraw, ImageFont
from transformers import AutoProcessor, AutoModelForCausalLM

import config
from database import save_detection

# ---------- 単語一致ユーティリティ ----------
_WORD_RE = re.compile(r"[a-z0-9]+")  # 英数字のみ

def _tokenize_eow(text: str):
    return _WORD_RE.findall(str(text).lower())

def _matches_keywords(label: str, keywords):
    if not keywords:
        return True
    label_tokens = set(_tokenize_eow(label))
    for kw in keywords:
        kw_tokens = _tokenize_eow(kw)
        if kw_tokens and all(t in label_tokens for t in kw_tokens):
            return True
    return False

def _class_keys_from_label(label: str, target_classes):
    if not target_classes:
        return [label]
    matches = []
    for c in target_classes:
        if _matches_keywords(label, [c]):
            matches.append(c)
    return matches

def _bbox_center(b):
    x1, y1, x2, y2 = b
    return ((x1 + x2) / 2.0, (y1 + y2) / 2.0)


class VLM_Detector:
    def __init__(self):
        """モデルの読み込みと、クラス単位のエピソード管理初期化"""
        print("VLMモデルの読み込みを開始します...")
        self.dtype = torch.float16 if torch.cuda.is_available() else torch.float32
        if torch.cuda.is_available() and torch.cuda.is_bf16_supported():
            self.dtype = torch.bfloat16
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"使用デバイス: {self.device}, データ型: {self.dtype}")

        self.model = AutoModelForCausalLM.from_pretrained(
            config.MODEL_ID, torch_dtype=self.dtype, trust_remote_code=True
        ).to(self.device)
        self.processor = AutoProcessor.from_pretrained(config.MODEL_ID, trust_remote_code=True)

        # エピソード管理：クラス→状態
        self.class_states = {}
        # eval 用のフレームスナップショット（クラスごと最大1件）
        self.last_results = []
        # そのフレームの全生検出（デバッグ用）
        self.raw_detections = []

        # 追跡対象クラスの決定（優先順: EPISODE_CLASSES > WHITELIST_KEYWORDS > None）
        self.target_classes = getattr(config, "EPISODE_CLASSES", None)
        if not self.target_classes:
            self.target_classes = getattr(config, "WHITELIST_KEYWORDS", None)

        print("モデルの読み込みが完了しました。")

    def set_target_classes(self, classes):
        if classes:
            self.target_classes = list(classes)

    def flush_active_episodes(self, reason: str = "EndOfVideo"):
        flushed = []
        to_finish = [ck for ck, st in self.class_states.items() if st.get("active")]
        for ck in to_finish:
            st = self.class_states[ck]
            print(f"  [{reason}/Class] {ck} を最後に検出。エピソード終端として保存します。")
            ts = st["last_seen_time"] or datetime.now()
            timestamp_str = ts.strftime("%Y-%m-%d %H:%M:%S")
            img_name = ts.strftime("%Y%m%d%H%M%S_%f") + f"_{ck}.jpg"
            image_path = os.path.join(config.HISTORY_DIR, img_name)

            if st["last_seen_image"] is not None:
                st["last_seen_image"].save(image_path, "JPEG")
            save_detection(timestamp_str, image_path, ck, st.get("last_bbox"))

            flushed.append({
                "class": ck,
                "timestamp": ts,
                "timestamp_str": timestamp_str,
                "image_path": image_path,
                "bbox": st.get("last_bbox"),
                "reason": reason,
            })

            # 状態リセット
            self.class_states[ck] = {
                "active": False, "unseen_frames": 0,
                "start_time": None, "last_seen_time": None,
                "last_seen_image": None, "last_bbox": None
            }

        return flushed

    def _post_process(self, image, detections):
        """
        detections: [{bbox, label, score, center}], ここからクラス単位でベストを選び、
        class_states を更新・終端を保存・last_results を整形する
        """
        self.raw_detections = detections

        # 1) 検出をクラスキーにマッピング（1検出が複数クラスに対応しうる）
        mapped = []
        for det in detections:
            class_keys = _class_keys_from_label(det["label"], self.target_classes)
            for ck in class_keys:
                mapped.append({**det, "class_key": ck})

        # 2) クラスごとにベスト（score 最大）を選出
        best_by_class = {}
        for d in mapped:
            ck = d["class_key"]
            if (ck not in best_by_class) or (d.get("score", 1.0) > best_by_class[ck].get("score", 0.0)):
                best_by_class[ck] = d

        # 3) クラス状態を更新（初回検出ログ等）
        seen_now = set(best_by_class.keys())
        for ck, det in best_by_class.items():
            st = self.class_states.get(ck, {
                "active": False, "unseen_frames": 0,
                "start_time": None, "last_seen_time": None,
                "last_seen_image": None, "last_bbox": None
            })
            if not st["active"]:
                print(f"  [Detected/Class] {ck} を検出。エピソード開始します。")
                st["active"] = True
                st["start_time"] = datetime.now()
            st["unseen_frames"] = 0
            st["last_seen_time"] = datetime.now()
            st["last_seen_image"] = image.copy()
            st["last_bbox"] = det.get("bbox")
            self.class_states[ck] = st

        # 4) 見えていないクラスをチェック（見失いカウント→終端保存）
        to_finish = []
        for ck, st in list(self.class_states.items()):
            if ck in seen_now:
                continue
            if st["active"]:
                st["unseen_frames"] += 1
                if st["unseen_frames"] > getattr(config, "FRAMES_TO_CONSIDER_DISAPPEARED", 3):
                    to_finish.append(ck)

        for ck in to_finish:
            st = self.class_states[ck]
            print(f"  [Disappeared/Class] {ck} を最後に検出。エピソード終端として保存します。")
            ts = st["last_seen_time"] or datetime.now()
            timestamp_str = ts.strftime("%Y-%m-%d %H:%M:%S")
            img_name = ts.strftime("%Y%m%d%H%M%S_%f") + f"_{ck}.jpg"
            image_path = os.path.join(config.HISTORY_DIR, img_name)
            if st["last_seen_image"] is not None:
                st["last_seen_image"].save(image_path, "JPEG")
            save_detection(timestamp_str, image_path, ck, st.get("last_bbox"))
            # 状態をリセット
            self.class_states[ck] = {
                "active": False, "unseen_frames": 0,
                "start_time": None, "last_seen_time": None,
                "last_seen_image": None, "last_bbox": None
            }

        # 5) eval 用に last_results を作る（クラスごと1件）
        self.last_results = []
        for ck, d in best_by_class.items():
            self.last_results.append({
                "caption": d["label"],
                "label": ck,
                "score": float(d.get("score", 1.0)),
                "bbox": list(map(float, d["bbox"])) if d.get("bbox") is not None else None,
            })

    def run_detection(self, image, return_results: bool = False):
        """1フレーム推論 + クラス単位エピソード更新"""
        original_image = image.copy()

        # --- 推論 ---
        task_prompt = "<DENSE_REGION_CAPTION>"
        inputs = self.processor(
            text=task_prompt, images=original_image, return_tensors="pt", do_rescale=False
        ).to(self.device, self.dtype)

        gen_ids = self.model.generate(
            input_ids=inputs["input_ids"],
            pixel_values=inputs["pixel_values"],
            max_new_tokens=1024, num_beams=3, do_sample=False,
        )
        gen_text = self.processor.batch_decode(gen_ids, skip_special_tokens=False)[0]
        parsed = self.processor.post_process_generation(
            gen_text, task=task_prompt,
            image_size=(original_image.width, original_image.height),
        )

        detections = []
        if task_prompt in parsed and isinstance(parsed[task_prompt], dict):
            det = parsed[task_prompt]
            bboxes = det.get("bboxes", []) or []
            labels = det.get("labels", []) or []
            scores = det.get("scores") or det.get("confidences") or []
            if scores and len(scores) != len(labels):
                scores = []
            for i, (box, label) in enumerate(zip(bboxes, labels)):
                detections.append({
                    "bbox": box,
                    "label": label,
                    "center": _bbox_center(box) if box is not None else None,
                    "score": float(scores[i]) if (scores and i < len(scores)) else 1.0,
                })

        # クラス単位エピソード更新 + last_results 整形
        self._post_process(original_image, detections)

        # 画面描画：クラスごと最大1件（last_resultsのbboxを使用）
        draw = ImageDraw.Draw(image)
        for i, r in enumerate(self.last_results):
            if r["bbox"] is None:
                continue
            color = config.COLORS[i % len(config.COLORS)]
            x1, y1, x2, y2 = r["bbox"]
            draw.rectangle([x1, y1, x2, y2], outline=color, width=3)
            try:
                font = ImageFont.truetype("meiryo.ttc", 16)
            except IOError:
                font = ImageFont.load_default()
            draw.text((x1, max(0, y1 - 18)), f"{r['label']}", fill=color, font=font)

        if return_results:
            return image, self.last_results
        return image