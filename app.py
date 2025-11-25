# app.py (English UI version)

import streamlit as st
from PIL import Image, ImageDraw, ImageFont
import database
import os
import config  # config.pyをインポート

# --- アプリの基本設定 ---
st.set_page_config(page_title="Lost-item Retrieval App", layout="wide")
st.title("🕵️ Lost-item Retrieval App")
st.write("You can search for objects previously recognized by the camera.")

# サイドバーに管理機能を追加
st.sidebar.title("Admin menu")

if st.sidebar.button("Clear database"):
    # ボタンが押されたら、確認のための状態をセッションに保存
    st.session_state.confirm_delete = True

# 確認状態にある場合のみ、確認メッセージとボタンを表示
if "confirm_delete" in st.session_state and st.session_state.confirm_delete:
    st.sidebar.warning(
        "Are you sure you want to delete all detection records and image files? "
        "This operation cannot be undone."
    )

    col1, col2 = st.sidebar.columns(2)

    with col1:
        if st.button("Yes, delete", type="primary"):
            success, message = database.clear_db()
            if success:
                st.success(message)
            else:
                st.error(message)
            # 処理が終わったら確認状態をリセット
            st.session_state.confirm_delete = False
            # 画面をリフレッシュして結果を反映
            st.rerun()

    with col2:
        if st.button("Cancel"):
            # キャンセルされたら確認状態をリセット
            st.session_state.confirm_delete = False
            st.info("Clear operation has been canceled.")
            # 画面をリフレッシュ
            st.rerun()

st.sidebar.markdown("---")  # 区切り線

# --- 検索フォーム ---
search_term = st.text_input(
    "Enter a keyword for the object you are looking for (e.g., key, cup)", ""
)
show_bbox = st.checkbox(
    "Show detected location (bounding box)", value=True
)

# 画像サイズオプション
size_option = st.radio(
    "Preview image size",
    ["Small", "Medium", "Large"],
    index=1,
    horizontal=True,
)

size_dict = {
    "Small": 300,
    "Medium": 500,
    "Large": 800,
}

font_size_dict = {
    "Small": 16,
    "Medium": 24,
    "Large": 32,
}

if st.button("Search"):
    if search_term:
        # ★★★ 修正点1: データベースからBBOXの座標も取得する ★★★
        # database.pyのsearch_for_objectを改造して、bbox_coordsも返すようにします。
        # 今回は一時的にapp.py側で直接DBにアクセスして実装します。
        conn = database.sqlite3.connect(config.DB_NAME)
        conn.row_factory = database.sqlite3.Row
        cursor = conn.cursor()
        cursor.execute(
            "SELECT timestamp, label, image_path, bbox_coords FROM detections "
            "WHERE label LIKE ? ORDER BY timestamp DESC",
            ("%" + search_term + "%",),
        )
        results = cursor.fetchall()
        conn.close()

        if not results:
            st.warning("No matching objects were found.")
        else:
            st.success(
                f"Found {len(results)} detection results matching '{search_term}'."
            )

            # 結果を一覧表示
            for row in results:
                st.markdown("---")

                if os.path.exists(row["image_path"]):
                    # 画像を常に表示
                    image = Image.open(row["image_path"]).copy()  # 画像をコピーして変更を反映
                    draw = ImageDraw.Draw(image)
                    # チェックボックスがONの場合のみBBOXを描画
                    if show_bbox:
                        try:
                            bbox_str = row["bbox_coords"]
                            bbox = [float(coord) for coord in bbox_str.split(",")]
                            draw.rectangle(bbox, outline="lime", width=5)
                            font = ImageFont.truetype(
                                "meiryo.ttc", font_size_dict[size_option]
                            )
                            draw.text(
                                (bbox[0], bbox[1] - 40),
                                row["label"],
                                fill="lime",
                                font=font,
                            )
                        except (ValueError, TypeError, IOError):
                            st.error("Failed to draw bounding box.")

                    # 画像を表示（BBOXの有無に関係なく）
                    st.image(
                        image,
                        caption=f"Detection time: {row['timestamp']}",
                        width=size_dict[size_option],
                    )

                else:
                    st.error(f"Image file not found: {row['image_path']}")
    else:
        st.info("Please enter a search keyword.")
