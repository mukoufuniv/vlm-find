# VLMを用いた物体検出

日常生活において，どこに置いたかなどを支援するためのアプリケーションです。

## 概要
本リポジトリは VLM（Vision Language Model）を用いて画像/映像から物体を検出し、
「見つかった物」を履歴として保存・検索できる仕組みを提供します。
主な機能:
- ライブカメラ解析（リアルタイム表示 + 検出履歴保存）
- 動画ファイル評価（フレーム毎の検出をCSV出力）
- Streamlit ベースの簡易検索UI


## 主要ファイルの役割
- vision.py / vision_eval_ready.py: VLM を用いた検出ロジック（クラス単位エピソード管理あり）
- vision_runner.py: ライブカメラからフレームを読み、検出・表示・履歴保存を行う（推奨ライブ実行）
- vision_runner_eval.py: 動画ファイルを解析して検出結果をCSVへ出力（評価用）
- detect_objects.py: 単発画像でモデルを動かすデバッグ用スクリプト
- app.py: Streamlit アプリ。保存済み検出の検索と画像プレビュー
- database.py: 検出履歴の保存・検索を行う（SQLite）
- config.py: 設定（モデルID、カメラID、WHITELIST_KEYWORDS 等）

## 実行方法（例）
1. データベース初期化・ライブ解析（カメラ）
```bash
python vision_runner.py
```

IPカメラを使う場合（URLはCLIで指定）
```bash
python vision_runner.py --stream-url "http://192.168.1.5:8080/video"
```

ネットワーク遅延が大きい場合（入力側を制限）
```bash
python vision_runner.py --stream-url "http://192.168.1.5:8080/video" --input-fps 5 --input-width 640 --input-height 360 --buffer-size 1 --drop-old-frames --max-frame-drops 10
```

2. 動画ファイルから検出ログを出力（評価用CSV）
```bash
python vision_runner_eval.py --video path/to/video.mp4 --out_csv detections.csv
```

3. Web UI（Streamlit）で検出履歴を検索
```bash
streamlit run app.py
```

4. カメラ接続テスト
```bash
python camera_test.py
python camera_test.py --stream-url "http://192.168.1.5:8080/video"
python camera_test.py --stream-url "http://192.168.1.5:8080/video" --input-fps 5 --input-width 640 --input-height 360 --buffer-size 1
```

## config.py の主な設定
- MODEL_ID: 使用するモデル（例: microsoft/Florence-2-large）
- WEBCAM_DEVICE_ID: ローカルカメラのデバイスID
- PROCESSING_FPS: フレーム当たりの処理頻度（低く設定すると軽く動く）
- WHITELIST_KEYWORDS / EPISODE_CLASSES: 保存対象のラベル（単語一致）
- HISTORY_DIR: 保存画像のディレクトリ

## 動作上の注意・トラブルシューティング
- 大型モデルはGPUメモリを大量に使用します。メモリエラーが出る場合は CPU 実行や小さいモデルを検討してください。   
- Streamlit で画像が表示されない場合は HISTORY_DIR に保存された画像パスが正しいか確認してください。


## 実際の画像プレビュー

![image_kensaku](image_kensaku.png)
