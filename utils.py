import os
from collections import deque
import numpy as np
import pandas as pd
from sgfmill import sgf, boards
from tqdm import tqdm

class SGFParseRankPrediction:
    def __init__(self, history_length: int = 250):
        self.history_length = history_length

    # --- FAST BOARD READER UPGRADE ---
    def _prepare_board(self, board:boards.Board):
        board_np = np.zeros((19,19), np.int8)
        for c, (row, col) in board.list_occupied_points():
            if c == 'b':
                board_np[col, row] = 1   
            elif c == 'w':
                board_np[col, row] = -1  
        return board_np
    # ---------------------------------

    def _extract_game_states(self, game):
        board = boards.Board(19) 
        board_states = [] 
        
        for node in game.get_main_sequence():
            move = node.get_move()
            if move[0] is not None: 
                color = move[0]
                if move[1] is not None:
                    row, column = move[1][0], move[1][1]
                    board.play(row, column, color)
                board_states.append(self._prepare_board(board))
            else: 
                board_states.append(self._prepare_board(board))
        return board_states

    # --- FAST PADDING UPGRADE ---
    def _extract_features(self, board_states):
        pad_len = self.history_length - len(board_states)
        if pad_len > 0:
            history_states = [np.zeros((19, 19), dtype=np.int8)] * pad_len + board_states
        else:
            history_states = board_states[-self.history_length:]

        features = []
        for t in history_states:
            features.append((t == 1).astype(np.float32)) 
            features.append((t == -1).astype(np.float32)) 

        return np.array(features)
    # ----------------------------

    def features_from_sgf_content(self, game_content: str):
        try:
            game = sgf.Sgf_game.from_string(game_content)
        except Exception as e:
            return None, e

        board_states = self._extract_game_states(game)
        features_list = self._extract_features(board_states)
        return np.array(features_list, dtype=np.uint8), None
    

class SGFParsePlayerIdentification:
    def __init__(self, history_length: int = 8):
        self.history_length = history_length  

    def _generate_features(self, history_buffer, player_color):
        if player_color == 'b':
            current_player_planes = [s[0] for s in history_buffer]
            opponent_planes = [s[1] for s in history_buffer]
            color_plane = np.ones((19, 19), dtype=np.uint8)
        else: 
            current_player_planes = [s[1] for s in history_buffer]
            opponent_planes = [s[0] for s in history_buffer]
            color_plane = np.zeros((19, 19), dtype=np.uint8)

        while len(current_player_planes) < self.history_length:
            empty_plane = np.zeros((19, 19), dtype=np.uint8)
            current_player_planes.insert(0, empty_plane)
            opponent_planes.insert(0, empty_plane)

        feature_stack = current_player_planes + opponent_planes + [color_plane]
        return np.stack(feature_stack, axis=0)

    def generate_training_features(self, data:pd.DataFrame, player_to_game_indices:dict, player_name_to_id:dict, features_dir:str="./features"):
        target_players = list(player_name_to_id.keys())
        player_to_game_to_move_count = {player_name_to_id[player]: {} for player in target_players}

        for player_name, game_indices in tqdm(player_to_game_indices.items(), desc="Players"):
            player_id = player_name_to_id[player_name]
            # print(f"Processing player {player_name} (ID: {player_id}) with {len(game_indices)} games.")
            os.makedirs(f"{features_dir}/{player_id}/", exist_ok=True)
            
            for game_idx in game_indices:
                game_idx = int(game_idx)
                row = data.iloc[game_idx]
                sgf_content = row['sgf_content']
                target_color = row['color'].lower() 
                feature_filename_prefix = f"{features_dir}/{player_id}/{game_idx}"

                move_number = self.extract_features(
                    sgf_content=sgf_content,
                    target_color=target_color,
                    mode='training',
                    filename=feature_filename_prefix
                )
                player_to_game_to_move_count[player_id][game_idx] = move_number
        return player_to_game_to_move_count

    def extract_features(self, sgf_content:str, target_color:str, mode:str='inference', filename:str=None):
        game_features = []
        sgf_game = sgf.Sgf_game.from_string(sgf_content)
        board = boards.Board(19)
        history_buffer = deque(maxlen=self.history_length)

        moves = sgf_game.get_main_sequence()[1:] 
        move_number = 0
        for node in moves:
            color, move = node.get_move()
            if move is None: 
                continue

            black_stones = np.zeros((19, 19), dtype=np.uint8)
            white_stones = np.zeros((19, 19), dtype=np.uint8)
            for c, (_row, _col) in board.list_occupied_points():
                if c == 'b':
                    black_stones[_row, _col] = 1
                elif c == 'w':
                    white_stones[_row, _col] = 1
            history_buffer.append((black_stones, white_stones))

            if color == target_color and len(history_buffer) >= self.history_length:
                features = self._generate_features(history_buffer, color)
                game_features.append(features)
                if mode == 'training' and filename is not None:
                    features = features.astype(np.uint8)
                    feature_filename = f"{filename}_{move_number}.npy"
                    np.save(feature_filename, features)
                    move_number += 1

            board.play(move[0], move[1], color)
        
        if mode == 'training':
            return move_number
        if mode == 'inference':
            return game_features
        return None