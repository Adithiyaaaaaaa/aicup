from glob import glob
import json
import os

from tqdm import tqdm
import pandas as pd
import numpy as np
import webdataset as wds

import torch
import torch.optim as optim
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from utils import SGFParseRankPrediction
from network import GoRankResNet

import platform
print(platform.python_version())

torch.__version__

TRAIN_PATH = './dataset/rank_prediction_train.csv'
train_data = pd.read_csv(TRAIN_PATH)
train_data

train_data.info()

unique_ranks = set(train_data['rank'])
print(f"Total unique ranks: {len(unique_ranks)}")

# Count of samples per rank
train_data.groupby('rank').size()

# Create a mapping from rank strings to integer labels
# Labels:
rank_mapping = {
    "D": 0, "C": 1, "B": 2, "A": 3, "1D": 4,
    "2D": 5, "3D": 6, "4D": 7, "5D": 8, "6D": 9,
}
# Save labels to a json file for future reference
JSON_PATH = './rank_labels.json'
with open(JSON_PATH, 'w') as f:
    json.dump(rank_mapping, f, indent=4)

# Load the rank to ID mapping
RANK_TO_ID = json.load(open(JSON_PATH, 'r'))
# Create the inverse mapping from ID to rank
ID_TO_RANK = {v: k for k, v in RANK_TO_ID.items()}

# Initialize feature extractor
sgf_parser = SGFParseRankPrediction()

# Create directories to save extracted features
FEATURES_DIR = f"./rank-features/"
TRAIN_DIR = f"{FEATURES_DIR}/train"
VAL_DIR = f"{FEATURES_DIR}/val"

os.makedirs(FEATURES_DIR, exist_ok=True)
os.makedirs(TRAIN_DIR, exist_ok=True)
os.makedirs(VAL_DIR, exist_ok=True)

NUM_VALIDATION_SAMPLES_PER_RANK = 10_000  # Limit the number of validation samples per rank to balance the dataset

# Select the last NUM_VALIDATION_SAMPLES_PER_RANK rows for each rank for validation
selected_rows = []
for rank in unique_ranks:
    rank_rows = train_data[train_data['rank'] == rank]
    selected_rows.append(rank_rows.tail(NUM_VALIDATION_SAMPLES_PER_RANK))

df_val = pd.concat(selected_rows).reset_index(drop=True)
# remove the items in df_val to create df_train
df_train = pd.concat([train_data, df_val, df_val]).drop_duplicates(keep=False).reset_index(drop=True)
# shuffle df_train
df_train = df_train.sample(frac=1, random_state=42).reset_index(drop=True)

df_train

df_val

# Example:
sgf_content = '(;CA[UTF-8]HD[0]RE[W+R];B[pd];W[ed];B[pq];W[po];B[qo];W[pp];B[qp];W[oq];B[pr];W[pn];B[qn];W[pm];B[or];W[nq];B[dp];W[fq];B[cm];W[dr];B[cq];W[ip];B[lq];W[nr];B[lo];W[kp];B[lp];W[kq];B[no];W[nn];B[lr];W[mn];B[np];W[op];B[kn];W[km];B[jn];W[jm];B[ln];W[lm];B[io];W[hp];B[im];W[il];B[hm];W[hl];B[gm];W[gl];B[fm];W[fl];B[pj];W[em];B[fo];W[dm];B[cn];W[eo];B[ep];W[do];B[fp];W[eq];B[co];W[cl];B[bl];W[ck];B[cd];W[df];B[ec];W[fc];B[dc];W[fd];B[cf];W[cg];B[bf];W[dg];B[ml];W[mm];B[ql];W[nd];B[lc];W[pe];B[qe];W[oe];B[qd];W[jc];B[le];W[qf];B[kk];W[lk];B[lj];W[mk];B[mj];W[nk];B[jj];W[nj];B[mh];W[ni];B[fg];W[mi];B[li];W[lh];B[kh];W[lg];B[kg];W[kf];B[lf];W[mg];B[jf];W[ke];B[je];W[kd];B[ji];W[jd];B[nh];W[ng];B[oh];W[oi];B[ph];W[pi];B[qi];W[pg];B[qg];W[rg];B[qh];W[og];B[jl];W[qm];B[pl];W[rl];B[rn];W[rm];B[om];W[on];B[nl];W[ll];B[rf];W[ok];B[ol];W[qj];B[rj];W[qk];B[rk];W[pk];B[pf];W[ig];B[hf];W[hg];B[gg];W[hi];B[jg];W[if];B[ie];W[he];B[gf];W[hd];B[gj];W[hj];B[ih];W[hh];B[ii];W[nc];B[ci];W[di];B[dj];W[cj];B[ek];W[ei];B[el];W[fk];B[fj];W[ej];B[hk];W[ik];B[ij];W[dk];B[gk];W[dl];B[gi];W[cr];B[br];W[bk];B[am];W[dd];B[bc];W[bs];B[ar];W[dq];B[bp];W[sk];B[jr];W[kr];B[ks];W[ir];B[is];W[hr];B[jq];W[jp];B[si];W[hs];B[js];W[iq];B[ls];W[pb];B[qb];W[ob];B[id];W[ic];B[bh];W[bg];B[ag];W[bi];B[ai];W[ch];B[ah];W[aj];B[af];W[fb];B[eb];W[ea];B[da];W[fa];B[cc];W[qa];B[ra];W[pa];B[rb];W[of];B[qf];W[sn];B[so];W[sm];B[rq];W[ns];B[od];W[ne];B[hc];W[hb];B[gd];W[gc];B[ge];W[ld];B[hc];W[hd];B[gp];W[gq];B[ho];W[os];B[ps];W[jk];B[kj];W[kl];B[fn];W[al];B[ak];W[qq];B[qr];W[al];B[en];W[bm];B[dn];W[an];B[ao];W[bn];B[de];W[ee];B[ce];W[eg];B[ff];W[fi];B[gh];W[fh];B[bo];W[jo];B[oc];W[pc];B[qc];W[mb])'

feature, err = sgf_parser.features_from_sgf_content(sgf_content)
if err is not None:
    raise err
feature.shape

def extract_and_save_webdataset(df, rank_mapping, output_pattern, samples_per_shard):
    """
    Extract features from dataframe and save as WebDataset format
    Args:
        df: DataFrame with sgf content and ranks
        rank_mapping: Dictionary mapping rank strings to integers
        output_pattern: Pattern for output tar files (e.g., 'train-%06d.tar')
        samples_per_shard: Number of samples per shard file
    """
    total_samples = 0
    
    with wds.ShardWriter(output_pattern, maxcount=samples_per_shard) as sink:
        for idx, row in tqdm(df.iterrows(), total=len(df), desc=f"Processing {output_pattern.split('/')[-1].split('-')[0]}"):
            sgf_content = row['sgf_content']
            rank = row['rank']
            game_name = row['game_id']
            
            try:
                # Extract features from SGF content
                feature, err = sgf_parser.features_from_sgf_content(sgf_content)
                if err is not None:
                    raise err
                sink.write({ # Write feature and label to the webdataset
                    "__key__": f"{game_name}",
                    "features.npy": feature,
                    "label.txt": str(rank),
                    "rank_idx.txt": str(rank_mapping[rank]),
                    "game_name.txt": str(game_name)
                })
                total_samples += 1
            except Exception as e:
                print(f"Error processing game {game_name} with rank {rank}: {e}")
                continue
    
    print(f"Total samples saved: {total_samples}")
    return total_samples

# Extract and save training set
train_pattern = f'{TRAIN_DIR}/train-%06d.tar'
if not glob(f'{TRAIN_DIR}/train-*.tar'):
    print("Processing training dataset...")
    train_samples = extract_and_save_webdataset(df_train, rank_mapping, train_pattern, 1000)
else:
    print("Training dataset already extracted. Skipping...")

# Extract and save validation set
val_pattern = f'{VAL_DIR}/val-%06d.tar'
if not glob(f'{VAL_DIR}/val-*.tar'):
    print("Processing validation dataset...")
    val_samples = extract_and_save_webdataset(df_val, rank_mapping, val_pattern, 1000)
else:
    print("Validation dataset already extracted. Skipping...")

# CONFIGS
# Data loader config
BATCH_SIZE = 256 # Adjust based on your GPU memory

# Model training config
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
CHECKPOINT_DIR = "./rank-trained-models/"
os.makedirs(CHECKPOINT_DIR, exist_ok=True)
# Training hyperparameters
LEARNING_RATE = 5e-3
NUM_EPOCHS = 50

print(f"Device: {DEVICE}")
print(f"Batch size: {BATCH_SIZE}")
print(f"Learning rate: {LEARNING_RATE}")
print(f"Number of epochs: {NUM_EPOCHS}")

tar_files_train = sorted(glob(f'{TRAIN_DIR}/train-*.tar'))
tar_files_val = sorted(glob(f'{VAL_DIR}/val-*.tar'))

print(f"Found {len(tar_files_train)} training tar files")
print(f"Found {len(tar_files_val)} validation tar files")

def decode_sample(sample):
    """Decode a sample from WebDataset"""
    features = sample['features.npy']
    rank_idx = int(sample['rank_idx.txt'])
    game_name = sample['game_name.txt']
    
    return (
        torch.from_numpy(features).float(),
        torch.tensor(rank_idx, dtype=torch.long),
        game_name
    )

train_dataset = (
    wds.WebDataset(tar_files_train, shardshuffle=1)
    .shuffle(1000)
    .decode()  # This properly decodes the data including numpy arrays
    .map(lambda x: decode_sample(x))
    .batched(BATCH_SIZE, partial=True)
)

# Create train DataLoader
train_loader = DataLoader(
    train_dataset,
    batch_size=None,  # Already batched
)


val_dataset = (
    wds.WebDataset(tar_files_val, shardshuffle=0) # No need to shuffle validation data
    .decode()  # This properly decodes the data including numpy arrays
    .map(lambda x: decode_sample(x))
    .batched(BATCH_SIZE, partial=True)
)

# Create validation DataLoader
val_loader = DataLoader(
    val_dataset,
    batch_size=None,  # Already batched
)

# Get a batch to verify everything works
batched_data, batch_labels, game_name = next(iter(val_loader)) 
print(batched_data.shape, batch_labels)

model = GoRankResNet().to(DEVICE)
optimizer = optim.AdamW(model.parameters(), lr=LEARNING_RATE)
criterion = torch.nn.CrossEntropyLoss()

num_params = sum(p.numel() for p in model.parameters())
print(f"Model initialized: {num_params:,} parameters")
print(f"Optimizer: AdamW (lr={LEARNING_RATE})")

def validate(model, val_loader, criterion, device):
    """
    Run validation on the validation dataset
    Args:
        model: The model to validate
        val_loader: Validation data loader
        criterion: Loss function
    Returns:
        Tuple of (average_loss, accuracy)
    """
    model.eval()
    val_loss = 0.0
    correct = 0
    total = 0
    num_batches = 0
    
    with torch.no_grad():
        for inputs, labels, _ in val_loader:
            inputs = inputs.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            
            val_loss += loss.item()
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
            num_batches += 1
    
    avg_loss = val_loss / num_batches if num_batches > 0 else 0
    accuracy = 100 * correct / total if total > 0 else 0
    
    model.train()
    return avg_loss, accuracy

# Training loop
model.train()
best_val_acc = 0.0

for epoch in range(NUM_EPOCHS):
    print(f'Starting epoch {epoch + 1}/{NUM_EPOCHS}...')
    total_loss = 0.0
    running_loss = 0.0
    correct_preds = 0
    total_preds = 0
    
    pbar = tqdm(enumerate(train_loader), desc=f'Epoch {epoch+1}/{NUM_EPOCHS}')
    
    for i, (inputs, labels, game_names) in pbar:
        inputs = inputs.to(DEVICE, non_blocking=True)
        labels = labels.to(DEVICE, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)
        outputs = model(inputs)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        running_loss += loss.item()
        total_loss += loss.item()
        _, predicted = torch.max(outputs.data, 1)
        total_preds += labels.size(0)
        correct_preds += (predicted == labels).sum().item()
        
        pbar.set_postfix({
            'loss': f'{running_loss / (i + 1):.4f}',
            'acc': f'{100 * correct_preds / total_preds:.2f}%'
        })
    pbar.close()

    # Training result of the epoch
    train_acc = 100 * correct_preds / total_preds
    avg_epoch_loss = total_loss / (i + 1)
    print(f'Epoch [{epoch + 1}/{NUM_EPOCHS}] Training completed.')
    print(f'Training - Average Loss: {avg_epoch_loss:.4f}, Accuracy: {train_acc:.2f}%')
    
    # Run validation at end of epoch
    val_loss, val_acc = validate(model, val_loader, criterion, DEVICE)
    print(f'Validation - Loss: {val_loss:.4f}, Accuracy: {val_acc:.2f}%')
    
    # Save checkpoint if best validation accuracy
    if val_acc > best_val_acc:
        best_val_acc = val_acc
        torch.save(model.state_dict(), f'{CHECKPOINT_DIR}best_model.pth')
        print(f'New best validation accuracy: {best_val_acc:.2f}% - Model saved!')
    
    # Save epoch checkpoint
    torch.save(model.state_dict(), f'{CHECKPOINT_DIR}epoch_{epoch+1}.pth')
    print("-----------------------------------------------------")

print("Training completed!")
print(f"Best validation accuracy achieved: {best_val_acc:.2f}%")

# Visualize confusion matrix on validation set
from sklearn.metrics import confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns
import math

model_path = f'{CHECKPOINT_DIR}best_model.pth'
model = GoRankResNet().to(DEVICE)
model.load_state_dict(torch.load(model_path, map_location=DEVICE))

# Validation Loop
total_games = 0
correct_predictions = 0
corect_predictions_pm_one = 0 # Correct predictions for 1+- classes

val_score = 0.0
e = math.e

# Confusion Matrix Data
all_true = []
all_pred = []

with torch.no_grad():
    model.eval()
    for batch_idx, (features, rank_idxs, game_names) in enumerate(val_loader):
        features = features.to(DEVICE)
        rank_idxs = rank_idxs.to(DEVICE)
        
        outputs = model(features).softmax(dim=1)
        _, predicted = torch.max(outputs, 1)

        # Store for confusion matrix
        all_true.extend(rank_idxs.cpu().numpy())
        all_pred.extend(predicted.cpu().numpy())

        # Check predictions within ±1 of the true rank
        correct_plus_one = (predicted == rank_idxs + 1).sum().item()
        correct_minus_one = (predicted == rank_idxs - 1).sum().item()
        correct_preds = (predicted == rank_idxs).sum().item()
        corect_predictions_pm_one += correct_plus_one + correct_minus_one + correct_preds
        
        total_games += rank_idxs.size(0)
        correct_predictions += (predicted == rank_idxs).sum().item()
        
        if (batch_idx + 1) % 10 == 0:
            print(f"Processed {total_games} games...")
    
    accuracy = correct_predictions / total_games * 100
    accuracy_pm_one = corect_predictions_pm_one / total_games * 100

    val_score = (correct_predictions + ((correct_plus_one + correct_minus_one)/e) )/ total_games

    print('--- Validation Results ---')
    print(f"Validation Accuracy: {accuracy:.2f}%")
    print(f"Validation Accuracy (±1 rank): {accuracy_pm_one:.2f}%")
    print(f"Validation Score: {val_score:.4f}")
    print(f"Total Games Evaluated: {total_games}")
    print(f"Total Correct Predictions (±1 rank): {corect_predictions_pm_one}")
    print(f"Only Same Rank Correct Predictions: {correct_predictions}")
    print(f"Only ±1 Rank Correct Predictions: {corect_predictions_pm_one - correct_predictions}")


JSON_PATH = './rank_labels.json'
RANK_TO_ID = json.load(open(JSON_PATH, 'r'))
ID_TO_RANK = {v: k for k, v in RANK_TO_ID.items()}

# Confusion Matrix
cm = confusion_matrix(all_true, all_pred)
plt.figure(figsize=(10, 8))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
            xticklabels=[str(ID_TO_RANK[i]) for i in range(20)],
            yticklabels=[str(ID_TO_RANK[i]) for i in range(20)])
plt.xlabel('Predicted Label')
plt.ylabel('True Label')
plt.title('Confusion Matrix')
plt.show()

JSON_PATH = './rank_labels.json'
RANK_TO_ID = json.load(open(JSON_PATH, 'r'))
ID_TO_RANK = {v: k for k, v in RANK_TO_ID.items()}

model_path = f'{CHECKPOINT_DIR}best_model.pth'
model = GoRankResNet().to(DEVICE)
model.load_state_dict(torch.load(model_path, map_location=DEVICE))

sgf_parser = SGFParseRankPrediction()

TEST_PATH = './dataset/rank_prediction_test.csv'
testing_data = pd.read_csv(TEST_PATH)
testing_data

# Retrieve all the columns from the testing data where the column name starts with "sgf_"
sgf_columns = [col for col in testing_data.columns if col.startswith('sgf_')]
sgf_colors = [col for col in testing_data.columns if col.startswith('color_')]

# Create submission DataFrame
submission_df = pd.DataFrame(columns=['question_id', 'pred_rank'])

# Predict row by row
for index, row in testing_data.iterrows():
    print(f"Processing test sample {index+1}/{len(testing_data)}")
    sgf_contents = [row[col] for col in sgf_columns if not pd.isna(row[col])]
    colors = [row[col].lower() for col in sgf_colors if not pd.isna(row[col])]
    row_name = row['question_id']

    player_predictions_probs = []
    for sgf_content, color in zip(sgf_contents, colors):
        game_features, err = sgf_parser.features_from_sgf_content(sgf_content)
        if err is not None:
            raise err
        game_features = torch.from_numpy(game_features).float().to(DEVICE)
        with torch.no_grad():
            model.eval()
            outputs = model(game_features.unsqueeze(0)).softmax(dim=1)
            player_predictions_probs.append(outputs.cpu().squeeze().numpy())

    # Probs aggregation
    avg_probs = np.mean(player_predictions_probs, axis=0)
    predicted = np.argmax(avg_probs)

    # Append predictions to submission DataFrame
    submission_df.loc[len(submission_df)] = [
        row_name,
        ID_TO_RANK[predicted],
    ]

submission_df.to_csv('./submission-rank.csv', index=False)
print("Submission file created.")

