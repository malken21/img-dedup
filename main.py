import os
import glob
import shutil
import torch
import numpy as np
import faiss
from PIL import Image
from transformers import AutoImageProcessor, AutoModel
import pickle

# --- 設定 ---
BASE_DIR = "./image_data"
INCOMING_DIR = os.path.join(BASE_DIR, "incoming")   # 毎日画像が追加される場所
UNIQUE_DIR = os.path.join(BASE_DIR, "unique")       # ユニーク画像の保存先
DUPLICATE_DIR = os.path.join(BASE_DIR, "duplicate") # 重複画像の移動先

INDEX_FILE = "vector_index.faiss"   # ベクトルDB保存用
ID_MAP_FILE = "id_map.pkl"          # ID管理用
THRESHOLD = 0.90                    # 類似度閾値
MODEL_NAME = "facebook/dinov2-large"

# --- ディレクトリ初期化 ---
os.makedirs(INCOMING_DIR, exist_ok=True)
os.makedirs(UNIQUE_DIR, exist_ok=True)
os.makedirs(DUPLICATE_DIR, exist_ok=True)

# --- モデルとデバイスの準備 ---
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device for Inference: {device}")

# DINOv2 モデルロード
processor = AutoImageProcessor.from_pretrained(MODEL_NAME)
model = AutoModel.from_pretrained(MODEL_NAME).to(device)
model.eval()

def get_embedding(image_path):
    """画像を読み込み、正規化されたベクトルを返す"""
    try:
        image = Image.open(image_path).convert("RGB")
        inputs = processor(images=image, return_tensors="pt").to(device)
        
        with torch.no_grad():
            outputs = model(**inputs)
            # [CLS]トークン相当の特徴量を取得 (ViT-L large=1024次元)
            embedding = outputs.last_hidden_state.mean(dim=1).cpu().numpy()
        
        faiss.normalize_L2(embedding) # コサイン類似度用に正規化
        return embedding
    except Exception as e:
        print(f"Error reading {image_path}: {e}")
        return None

def load_or_create_index():
    """FAISSインデックスのロードまたは新規作成"""
    if os.path.exists(INDEX_FILE) and os.path.exists(ID_MAP_FILE):
        print("Loading existing index...")
        index = faiss.read_index(INDEX_FILE)
        with open(ID_MAP_FILE, 'rb') as f:
            id_map = pickle.load(f)
            
        # GPUが利用可能ならインデックスをGPUに移す（検索の高速化）
        # ※データ数が数万件以下の場合はCPUのままでも十分高速ですが、ご指定によりGPU活用を意識します
        if hasattr(faiss, 'StandardGpuResources'):
             # 必要であればここで faiss.index_cpu_to_gpu を行いますが、
             # 追記型(IndexFlatIP)の場合、CPU管理の方が管理が楽なため今回はCPUインデックスで管理し
             # 推論(DINOv2)をGPUで回す構成にしています。
             pass
    else:
        print("Creating new index...")
        index = faiss.IndexFlatIP(1024) 
        id_map = {} 
    return index, id_map

def move_file(src_path, dest_folder):
    """ファイルを移動する（同名ファイルがある場合はリネームして回避）"""
    filename = os.path.basename(src_path)
    dest_path = os.path.join(dest_folder, filename)
    
    # 同名ファイルが存在する場合の処理 (例: image.jpg -> image_1.jpg)
    base, ext = os.path.splitext(filename)
    counter = 1
    while os.path.exists(dest_path):
        dest_path = os.path.join(dest_folder, f"{base}_{counter}{ext}")
        counter += 1
        
    shutil.move(src_path, dest_path)
    return dest_path

def main():
    index, id_map = load_or_create_index()
    
    # incoming フォルダ内の画像を収集
    image_extensions = ['*.jpg', '*.jpeg', '*.png', '*.bmp', '*.webp']
    image_files = []
    for ext in image_extensions:
        image_files.extend(glob.glob(os.path.join(INCOMING_DIR, ext)))
    
    if not image_files:
        print(f"No images found in {INCOMING_DIR}")
        return

    print(f"Processing {len(image_files)} images...")
    
    new_unique_count = 0
    duplicate_count = 0

    for img_path in image_files:
        # 1. ベクトル化
        emb = get_embedding(img_path)
        if emb is None:
            continue
            
        is_duplicate = False
        
        # 2. インデックスにデータがある場合、検索実行
        if index.ntotal > 0:
            D, I = index.search(emb, 1) # 上位1件を検索
            similarity = D[0][0]
            
            if similarity > THRESHOLD:
                is_duplicate = True
                match_filename = os.path.basename(id_map[I[0][0]])
                print(f"[DUPLICATE] {os.path.basename(img_path)} (Score: {similarity:.4f}) -> matches {match_filename}")

        # 3. 判定結果に基づく移動処理
        if is_duplicate:
            move_file(img_path, DUPLICATE_DIR)
            duplicate_count += 1
        else:
            # 新規画像としてインデックスに追加
            # FAISSへの追加前にIDマップを更新
            current_id = index.ntotal
            index.add(emb)
            
            # ファイル移動
            final_path = move_file(img_path, UNIQUE_DIR)
            
            # IDマップには移動後のパスを記録（次回以降の参照用）
            id_map[current_id] = final_path
            
            print(f"[UNIQUE] {os.path.basename(img_path)} added.")
            new_unique_count += 1

    # 4. インデックス保存
    if new_unique_count > 0:
        faiss.write_index(index, INDEX_FILE)
        with open(ID_MAP_FILE, 'wb') as f:
            pickle.dump(id_map, f)
        print("Index updated and saved.")
    
    print("-" * 30)
    print(f"Summary: {new_unique_count} unique, {duplicate_count} duplicates processed.")

if __name__ == "__main__":
    main()