import os
import json
import pandas as pd
from tqdm import tqdm
import webdataset as wds

from utils import SGFParseRankPrediction, SGFParsePlayerIdentification

def extract_rank_prediction():
    print("=== Extracting Rank Prediction Features ===")
    TRAIN_PATH = './dataset/rank_prediction_train.csv'
    if not os.path.exists(TRAIN_PATH):
        print(f"Warning: {TRAIN_PATH} not found. Skipping rank prediction extraction.")
        return

    train_data = pd.read_csv(TRAIN_PATH)
    
    unique_ranks = set(train_data['rank'])
    print(f"Total unique ranks: {len(unique_ranks)}")
    
    rank_mapping = {
        "D": 0, "C": 1, "B": 2, "A": 3, "1D": 4,
        "2D": 5, "3D": 6, "4D": 7, "5D": 8, "6D": 9,
    }
    
    JSON_PATH = './rank_labels.json'
    with open(JSON_PATH, 'w') as f:
        json.dump(rank_mapping, f, indent=4)
        
    sgf_parser = SGFParseRankPrediction()
    
    FEATURES_DIR = "./rank-features"
    TRAIN_DIR = f"{FEATURES_DIR}/train"
    VAL_DIR = f"{FEATURES_DIR}/val"
    os.makedirs(TRAIN_DIR, exist_ok=True)
    os.makedirs(VAL_DIR, exist_ok=True)
    
    NUM_VALIDATION_SAMPLES_PER_RANK = 10_000
    selected_rows = []
    for rank in unique_ranks:
        rank_rows = train_data[train_data['rank'] == rank]
        selected_rows.append(rank_rows.tail(NUM_VALIDATION_SAMPLES_PER_RANK))
        
    df_val = pd.concat(selected_rows).reset_index(drop=True)
    df_train = pd.concat([train_data, df_val, df_val]).drop_duplicates(keep=False).reset_index(drop=True)
    df_train = df_train.sample(frac=1, random_state=42).reset_index(drop=True)
    
    def extract_and_save_webdataset(df, rank_mapping, output_pattern, samples_per_shard):
        total_samples = 0
        with wds.ShardWriter(output_pattern, maxcount=samples_per_shard) as sink:
            for idx, row in tqdm(df.iterrows(), total=len(df), desc=f"Processing {output_pattern.split('/')[-1].split('-')[0]}"):
                sgf_content = row['sgf_content']
                rank = row['rank']
                game_name = row['game_id']
                try:
                    feature, err = sgf_parser.features_from_sgf_content(sgf_content)
                    if err is not None:
                        raise err
                    sink.write({
                        "__key__": f"{game_name}",
                        "features.npy": feature,
                        "label.txt": str(rank),
                        "rank_idx.txt": str(rank_mapping[rank]),
                        "game_name.txt": str(game_name)
                    })
                    total_samples += 1
                except Exception as e:
                    continue
        print(f"Total samples saved: {total_samples}")
        return total_samples

    print("Processing training dataset...")
    extract_and_save_webdataset(df_train, rank_mapping, f'{TRAIN_DIR}/train-%06d.tar', 1000)
    
    print("Processing validation dataset...")
    extract_and_save_webdataset(df_val, rank_mapping, f'{VAL_DIR}/val-%06d.tar', 1000)
    print("=== Rank Prediction Feature Extraction Complete ===\n")

def extract_player_identification():
    print("=== Extracting Player Identification Features ===")
    TRAIN_PATH = './dataset/player_identification_train.csv'
    if not os.path.exists(TRAIN_PATH):
        print(f"Warning: {TRAIN_PATH} not found. Skipping player identification extraction.")
        return

    train_data = pd.read_csv(TRAIN_PATH)
    
    unique_players = set(train_data['player_id'])
    print(f"Total unique players: {len(unique_players)}")
    
    players_dict = {i: player for i, player in enumerate(unique_players)}
    with open("./players_i2n.json", 'w') as f:
        json.dump(players_dict, f, indent=4)
        
    PLAYER_NAME_TO_ID = {v: k for k, v in players_dict.items()}
    
    sgf_parser = SGFParsePlayerIdentification()
    
    FEATURES_DIR = "./player-features"
    os.makedirs(FEATURES_DIR, exist_ok=True)
    
    player_to_game_indices = train_data.groupby('player_id').indices
    
    print("Generating training features (this will take a while)...")
    player_to_game_to_move_count = sgf_parser.generate_training_features(
        data=train_data,
        player_to_game_indices=player_to_game_indices,
        player_name_to_id=PLAYER_NAME_TO_ID,
        features_dir=FEATURES_DIR,
    )
    
    with open("./player_game_move_counts.json", 'w') as f:
        json.dump(player_to_game_to_move_count, f, indent=4)
        
    print("=== Player Identification Feature Extraction Complete ===\n")

if __name__ == "__main__":
    extract_rank_prediction()
    extract_player_identification()
