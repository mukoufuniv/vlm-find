import cv2
import argparse
import config

def parse_args():
    parser = argparse.ArgumentParser(
        description="ローカルカメラまたはIPカメラ接続を確認するテストです。"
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
        help="ローカルカメラのデバイスID（URL未指定時に使用）",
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
    return parser.parse_args()

def apply_capture_settings(cap, input_fps=0.0, input_width=0, input_height=0, buffer_size=0):
    if buffer_size > 0:
        cap.set(cv2.CAP_PROP_BUFFERSIZE, int(buffer_size))
    if input_fps > 0:
        cap.set(cv2.CAP_PROP_FPS, float(input_fps))
    if input_width > 0:
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, int(input_width))
    if input_height > 0:
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, int(input_height))

def main():
    """CLI引数で指定されたURLまたはローカルカメラの映像を表示するテストプログラム"""
    args = parse_args()
    using_ip_camera = bool(args.stream_url)

    if using_ip_camera:
        print(f"接続先のURL: {args.stream_url}")
        print("IPカメラに接続を試みています...")
        cap = cv2.VideoCapture(args.stream_url)
    else:
        print(f"ローカルカメラを使用します。(camera-id={args.camera_id})")
        cap = cv2.VideoCapture(args.camera_id)

    apply_capture_settings(
        cap,
        input_fps=args.input_fps,
        input_width=args.input_width,
        input_height=args.input_height,
        buffer_size=args.buffer_size,
    )

    # 接続チェック
    if not cap.isOpened():
        print("--------------------------------------------------")
        print("エラー: カメラに接続できませんでした。")
        if using_ip_camera:
            print("以下の点を確認してください：")
            print("  1. URLが正しいか（コピー＆ペーストがおすすめです）")
            print("  2. スマートフォンとPCが同じWi-Fiに接続されているか")
            print("  3. スマートフォンのIPカメラアプリでサーバーが起動しているか")
            print("  4. PCのファイアウォールが接続をブロックしていないか")
        else:
            print("ローカルカメラが正しく接続されているか確認してください。")
        print("--------------------------------------------------")
        return

    print("接続に成功しました！")
    print("映像ウィンドウが表示されます。'q'キーを押すと終了します。")

    # メインループ
    while True:
        # カメラから1フレーム読み込む
        ret, frame = cap.read()

        # フレームが正しく読み込めなかった場合はループを抜ける
        if not ret:
            print("エラー: 映像ストリームからフレームを読み込めませんでした。接続が切れた可能性があります。")
            break

        # "Camera Test Feed"という名前のウィンドウに映像を表示
        cv2.imshow('Camera Test Feed', frame)

        # 'q'キーが押されたらループを抜けて終了する
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    # 後処理
    print("テストプログラムを終了します。")
    cap.release()          # カメラを解放
    cv2.destroyAllWindows()  # すべてのウィンドウを閉じる

if __name__ == '__main__':
    main()
