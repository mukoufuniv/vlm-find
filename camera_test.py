import cv2

# -------------------------------------------------------------------
# ▼▼▼▼▼ ここに、あなたのスマートフォンのIPカメラアプリが表示したURLを入力してください ▼▼▼▼▼
# 例: 'http://192.168.1.5:8080/video'
VIDEO_STREAM_URL = ''
# ▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲

def main():
    """指定されたURLまたはローカルカメラの映像を表示するテストプログラム"""

    print("使用するカメラを選択してください:")
    print("  1. ローカルカメラ")
    print("  2. IPカメラ")
    choice = input("選択 (1 または 2): ").strip()

    if choice == '1':
        print("ローカルカメラを使用します。")
        cap = cv2.VideoCapture(0)  # ローカルカメラを使用
    elif choice == '2':
        print(f"接続先のURL: {VIDEO_STREAM_URL}")
        print("IPカメラに接続を試みています...")
        cap = cv2.VideoCapture(VIDEO_STREAM_URL)  # IPカメラを使用
    else:
        print("無効な選択です。プログラムを終了します。")
        return

    # 接続チェック
    if not cap.isOpened():
        print("--------------------------------------------------")
        print("エラー: カメラに接続できませんでした。")
        if choice == '2':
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