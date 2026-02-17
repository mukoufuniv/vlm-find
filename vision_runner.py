import cv2
from PIL import Image
import time
import argparse

import config
import database
from vision import VLM_Detector
import numpy as np

def parse_args():
    parser = argparse.ArgumentParser(
        description="ライブ映像を解析し、検出履歴を保存します。"
    )
    parser.add_argument(
        "--stream-url",
        type=str,
        default="",
        help="IPカメラの映像URL（例: http://192.168.1.5:8080/video）",
    )
    parser.add_argument(
        "--camera-id",
        type=int,
        default=config.WEBCAM_DEVICE_ID,
        help="ローカルカメラのデバイスID（URL未指定時、またはURL接続失敗時に使用）",
    )
    parser.add_argument(
        "--input-fps",
        type=float,
        default=config.INPUT_STREAM_FPS,
        help="入力ストリームに要求するFPS（0以下で未指定）",
    )
    parser.add_argument(
        "--input-width",
        type=int,
        default=config.INPUT_FRAME_WIDTH,
        help="入力フレーム幅（0以下で未指定）",
    )
    parser.add_argument(
        "--input-height",
        type=int,
        default=config.INPUT_FRAME_HEIGHT,
        help="入力フレーム高さ（0以下で未指定）",
    )
    parser.add_argument(
        "--buffer-size",
        type=int,
        default=config.CAPTURE_BUFFER_SIZE,
        help="OpenCVキャプチャバッファサイズ（0以下で未指定）",
    )
    parser.add_argument(
        "--drop-old-frames",
        action="store_true",
        default=config.DROP_OLD_FRAMES,
        help="処理前に古いフレームを捨てて遅延を抑える",
    )
    parser.add_argument(
        "--no-drop-old-frames",
        action="store_false",
        dest="drop_old_frames",
        help="古いフレーム破棄を無効化",
    )
    parser.add_argument(
        "--max-frame-drops",
        type=int,
        default=config.MAX_FRAME_DROPS,
        help="1ループで破棄する最大フレーム数",
    )
    return parser.parse_args()

def apply_capture_settings(cap, input_fps=0.0, input_width=0, input_height=0, buffer_size=0):
    """入力ストリームに対して可能な範囲で設定値を要求する。"""
    if buffer_size > 0:
        cap.set(cv2.CAP_PROP_BUFFERSIZE, int(buffer_size))
    if input_fps > 0:
        cap.set(cv2.CAP_PROP_FPS, float(input_fps))
    if input_width > 0:
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, int(input_width))
    if input_height > 0:
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, int(input_height))

def read_frame_with_optional_drop(cap, drop_old_frames=False, max_frame_drops=0):
    """
    フレームを読み込み、必要に応じて古いフレームを捨てる。
    返り値: (ret, frame, dropped_count)
    """
    ret, frame = cap.read()
    if not ret:
        return ret, frame, 0

    dropped = 0
    if drop_old_frames and max_frame_drops > 0:
        for _ in range(max_frame_drops):
            if not cap.grab():
                break
            ok, newer_frame = cap.retrieve()
            if not ok:
                break
            frame = newer_frame
            dropped += 1
    return True, frame, dropped

def run_vision_process(
    stream_url="",
    camera_id=config.WEBCAM_DEVICE_ID,
    input_fps=config.INPUT_STREAM_FPS,
    input_width=config.INPUT_FRAME_WIDTH,
    input_height=config.INPUT_FRAME_HEIGHT,
    buffer_size=config.CAPTURE_BUFFER_SIZE,
    drop_old_frames=config.DROP_OLD_FRAMES,
    max_frame_drops=config.MAX_FRAME_DROPS,
):
    """Webカメラを起動し、映像の解析とDBへの保存を続ける"""
    database.init_db()
    detector = VLM_Detector()
    cap = None
    # ステップ1: URLが設定されていれば、まずURLへの接続を試みる
    if stream_url:
        print(f"URLへの接続を試みます: {stream_url}")
        cap = cv2.VideoCapture(stream_url)
    
    # ステップ2: URLでの接続に失敗したか、URLが未設定の場合、ローカルカメラを試みる
    if not cap or not cap.isOpened():
        if stream_url:
            print("URLへの接続に失敗しました。ローカルカメラを試みます。")
        else:
            print("ローカルカメラへの接続を試みます。")
        
        cap = cv2.VideoCapture(camera_id)

    # 最終チェック: 両方の方法で接続に失敗した場合
    if not cap or not cap.isOpened():
        print("--------------------------------------------------")
        print("エラー: カメラに接続できませんでした。")
        print("URLとローカルカメラの両方への接続に失敗しました。")
        print("  - スマートフォンとPCの接続、またはUSBカメラの接続を確認してください。")
        print("--------------------------------------------------")
        return

    apply_capture_settings(
        cap,
        input_fps=input_fps,
        input_width=input_width,
        input_height=input_height,
        buffer_size=buffer_size,
    )

    print(">>> 映像解析プロセスを開始しました。 <<<")
    print(">>> 映像ウィンドウを選択して 'q' キーを押すと終了します。 <<<")
    print(
        f">>> input_fps={input_fps}, input_size={input_width}x{input_height}, "
        f"buffer_size={buffer_size}, drop_old_frames={drop_old_frames}, max_frame_drops={max_frame_drops} <<<"
    )

    while True:
        ret, frame, _ = read_frame_with_optional_drop(
            cap,
            drop_old_frames=drop_old_frames,
            max_frame_drops=max_frame_drops,
        )
        if not ret:
            print("エラー: フレームを読み込めませんでした。")
            break

        # OpenCV(BGR)からPillow(RGB)へ画像を変換
        pil_image = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        
        # 検出処理を実行し、描画済みの画像を受け取る
        # vision.pyのrun_detectionは元々、描画後のimageを返す仕様になっています
        processed_image_pil = detector.run_detection(pil_image)
        
        # 表示用にPillow(RGB)からOpenCV(BGR)へ画像を変換
        display_frame = cv2.cvtColor(np.array(processed_image_pil), cv2.COLOR_RGB2BGR)

        # "Live Vision Feed"という名前のウィンドウに映像を表示
        cv2.imshow('Live Vision Feed', display_frame)

        # 'q'キーが押されたらループを抜ける
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
        
        # 指定したFPSになるように待機 (この行は元からありますが、ループの最後に移動)
        time.sleep(1.0 / config.PROCESSING_FPS)

    # 後処理
    print("アプリケーションを終了します。")
    cap.release()
    cv2.destroyAllWindows()
    
if __name__ == '__main__':
    args = parse_args()
    run_vision_process(
        stream_url=args.stream_url,
        camera_id=args.camera_id,
        input_fps=args.input_fps,
        input_width=args.input_width,
        input_height=args.input_height,
        buffer_size=args.buffer_size,
        drop_old_frames=args.drop_old_frames,
        max_frame_drops=args.max_frame_drops,
    )
