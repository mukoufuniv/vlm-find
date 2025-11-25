# config.py

# --- 定数設定 ---
DB_NAME = 'memory_log.db'
HISTORY_DIR = 'history'
MODEL_ID = 'microsoft/Florence-2-large'
COLORS = ['red', 'blue', 'green', 'yellow', 'purple', 'orange']

# --- Webカメラ設定を追加 ---
WEBCAM_DEVICE_ID = 0  
PROCESSING_FPS = 3    
OBJECT_TRACKING_THRESHOLD_PIXELS = 400 

FRAMES_TO_CONSIDER_DISAPPEARED = 5


# 記録したいオブジェクトのキーワードを列挙します。
# 例として、鍵、カップ、眼鏡、スマートフォンを登録します。
WHITELIST_KEYWORDS = [
    'key','keys', 'cup', 'glasses', 'smartphone', 'wallet','phone'
]

MIN_SEEN_FRAMES_TO_SAVE = 1          # 1フレ以上見えていたら保存対象
EPISODE_COLLAPSE_GAP_SEC = 0.6       # 保存後0.6sは同クラスを再保存しない（デバウンス）
CLASS_ALIASES = {
    "glasses": [
        "glasses", "eyeglasses", "spectacles",
        "reading glasses", "sunglasses",     # サングラスも「メガネ」でよければ
    ],
    "keys": [
        "key", "keys", "keychain", "key chain",
        "keyring", "key ring", "key holder",
    ],
    "phone": [
        "phone", "smartphone", "cellphone", "cell phone",
        "mobile phone", "iphone", "android phone",
    ],
    "wallet": [
        "wallet", "Wallet", "wallets",
        "purse", "coin purse", "coin_purse",
        "card holder", "cardholder", "card case", "cardcase",
        "billfold", "money clip", "pass case", "passcase",
    ],
}