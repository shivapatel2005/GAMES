"""
Chess with Python GUI + simple ML evaluator

Tkinter GUI (clickable pieces using Unicode glyphs)
Uses python-chess for rules/legal moves
Single-player (vs AI) or two-player local
AI uses minimax with an ML board evaluator (sklearn MLPRegressor) trained at runtime
Difficulty: Easy / Medium / Hard (controls minimax depth)
Popups for draw / win / lose

Run:
    pip install python-chess scikit-learn numpy pillow
    python chess_ml_tkinter.py
"""

import tkinter as tk
from tkinter import messagebox, simpledialog
import chess
import random
import numpy as np
from sklearn.neural_network import MLPRegressor
import threading
import time

# Unicode pieces mapping
UNICODE_PIECES = {
    chess.PAWN: ('\u2659', '\u265F'),
    chess.KNIGHT: ('\u2658', '\u265E'),
    chess.BISHOP: ('\u2657', '\u265D'),
    chess.ROOK: ('\u2656', '\u265C'),
    chess.QUEEN: ('\u2655', '\u265B'),
    chess.KING: ('\u2654', '\u265A'),
}


# --- Feature extractor ---
def board_features(board: chess.Board):
    features = []
    piece_types = [chess.PAWN, chess.KNIGHT, chess.BISHOP, chess.ROOK, chess.QUEEN, chess.KING]
    for pt in piece_types:
        features.append(len(board.pieces(pt, chess.WHITE)))
    for pt in piece_types:
        features.append(len(board.pieces(pt, chess.BLACK)))
    features.append(1 if board.turn == chess.WHITE else 0)
    return np.array(features, dtype=float)


# --- Train simple evaluator ---
def train_quick_evaluator(random_seed=42):
    rng = np.random.RandomState(random_seed)
    X, y = [], []

    for _ in range(2000):
        wp, wn, wb, wr, wq, wk = rng.randint(0, 9), rng.randint(0, 3), rng.randint(0, 3), rng.randint(0, 3), rng.randint(0, 2), 1
        bp, bn, bb, br, bq, bk = rng.randint(0, 9), rng.randint(0, 3), rng.randint(0, 3), rng.randint(0, 3), rng.randint(0, 2), 1
        side = rng.randint(0, 2)
        feat = np.array([wp, wn, wb, wr, wq, wk, bp, bn, bb, br, bq, bk, side], dtype=float)

        score = (wp - bp) * 1.0 + (wn - bn) * 3.0 + (wb - bb) * 3.0 + (wr - br) * 5.0 + (wq - bq) * 9.0
        if side == 0:
            score += 0.1
        score += rng.normal(scale=0.5)

        X.append(feat)
        y.append(score)

    X, y = np.vstack(X), np.array(y)
    model = MLPRegressor(hidden_layer_sizes=(32, 16), max_iter=300, random_state=random_seed)
    model.fit(X, y)
    return model


EVALUATOR = None


def start_training_async(app):
    def _train():
        global EVALUATOR
        app.set_status('Training ML evaluator...')
        EVALUATOR = train_quick_evaluator()
        app.set_status('Ready')

    threading.Thread(target=_train, daemon=True).start()


# --- Evaluation and Minimax ---
def simple_material_score(board: chess.Board):
    values = {chess.PAWN: 1, chess.KNIGHT: 3, chess.BISHOP: 3, chess.ROOK: 5, chess.QUEEN: 9}
    return sum(v * (len(board.pieces(pt, chess.WHITE)) - len(board.pieces(pt, chess.BLACK))) for pt, v in values.items())


def minimax(board, depth, alpha, beta, maximizing):
    if board.is_game_over():
        result = board.result()
        if result == '1-0':
            return 10000.0 if maximizing else -10000.0
        elif result == '0-1':
            return -10000.0 if maximizing else 10000.0
        else:
            return 0.0

    if depth == 0:
        if EVALUATOR:
            val = EVALUATOR.predict(board_features(board).reshape(1, -1))[0]
            return val if board.turn == chess.WHITE else -val
        return simple_material_score(board)

    best = -99999.0 if maximizing else 99999.0
    moves = sorted(board.legal_moves, key=lambda m: 0 if board.is_capture(m) else 1)
    for move in moves:
        board.push(move)
        val = minimax(board, depth - 1, alpha, beta, not maximizing)
        board.pop()
        if maximizing:
            if val > best:
                best = val
            alpha = max(alpha, val)
        else:
            if val < best:
                best = val
            beta = min(beta, val)
        if beta <= alpha:
            break
    return best


def choose_ai_move(board, depth):
    best_move = None
    best_value = -99999.0 if board.turn == chess.WHITE else 99999.0
    moves = list(board.legal_moves)
    random.shuffle(moves)

    for move in moves:
        board.push(move)
        val = minimax(board, depth - 1, -100000.0, 100000.0, board.turn == chess.WHITE)
        board.pop()
        if board.turn == chess.WHITE:
            if val > best_value:
                best_value, best_move = val, move
        else:
            if val < best_value:
                best_value, best_move = val, move
    return best_move


# --- GUI ---
class ChessApp(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title('Chess (ML Evaluator + Tkinter)')
        self.geometry('640x720')
        self.resizable(False, False)

        self.board = chess.Board()
        self.square_size = 64
        self.canvas = tk.Canvas(self, width=8 * self.square_size, height=8 * self.square_size)
        self.canvas.pack(pady=10)

        self.status_var = tk.StringVar(value='Welcome')
        tk.Label(self, textvariable=self.status_var).pack()

        self.control_frame = tk.Frame(self)
        self.control_frame.pack(pady=6)
        self.mode = tk.StringVar(value='pvp')
        self.difficulty = tk.StringVar(value='medium')
        self.create_controls()

        self.selected_square = None
        self.canvas.bind('<Button-1>', self.on_click)
        self.draw_board()

        start_training_async(self)
        self.after(200, self.check_game_over_periodic)

    def create_controls(self):
        tk.Button(self.control_frame, text='New Game', command=self.new_game_dialog).grid(row=0, column=0, padx=4)
        tk.Button(self.control_frame, text='Undo', command=self.undo).grid(row=0, column=1, padx=4)
        tk.Button(self.control_frame, text='Show FEN', command=lambda: messagebox.showinfo('FEN', self.board.fen())).grid(row=0, column=2, padx=4)
        tk.Label(self.control_frame, text='Mode:').grid(row=0, column=3)
        tk.Radiobutton(self.control_frame, text='1v1', variable=self.mode, value='pvp').grid(row=0, column=4)
        tk.Radiobutton(self.control_frame, text='vs AI', variable=self.mode, value='ai').grid(row=0, column=5)
        tk.Label(self.control_frame, text='Difficulty:').grid(row=0, column=6)
        tk.OptionMenu(self.control_frame, self.difficulty, 'easy', 'medium', 'hard').grid(row=0, column=7)

    def new_game_dialog(self):
        mode = simpledialog.askstring('Mode', 'Type "pvp" or "ai":', initialvalue=self.mode.get())
        if not mode:
            return
        mode = mode.strip().lower()
        if mode not in ('pvp', 'ai'):
            messagebox.showwarning('Invalid', 'Please type pvp or ai')
            return
        self.mode.set(mode)
        if mode == 'ai':
            diff = simpledialog.askstring('Difficulty', 'easy / medium / hard', initialvalue=self.difficulty.get())
            if not diff:
                return
            diff = diff.strip().lower()
            if diff not in ('easy', 'medium', 'hard'):
                messagebox.showwarning('Invalid', 'Choose easy / medium / hard')
                return
            self.difficulty.set(diff)
        self.board.reset()
        self.draw_board()
        self.set_status(f'New game: {mode.upper()} mode')

    def set_status(self, text):
        self.status_var.set(text)

    def undo(self):
        if len(self.board.move_stack) > 0:
            self.board.pop()
            if self.mode.get() == 'ai' and len(self.board.move_stack) > 0:
                self.board.pop()
            self.draw_board()

    def on_click(self, event):
        col = event.x // self.square_size
        row = 7 - (event.y // self.square_size)
        sq = chess.square(col, row)
        piece = self.board.piece_at(sq)

        if self.selected_square is None:
            if piece and piece.color == self.board.turn:
                self.selected_square = sq
        else:
            move = chess.Move(self.selected_square, sq)
            if chess.Move(self.selected_square, sq, promotion=chess.QUEEN) in self.board.legal_moves:
                move = chess.Move(self.selected_square, sq, promotion=chess.QUEEN)
            if move in self.board.legal_moves:
                self.board.push(move)
                self.selected_square = None
                self.draw_board()
                self.after(100, self.post_move_actions)
            else:
                if piece and piece.color == self.board.turn:
                    self.selected_square = sq
                else:
                    self.selected_square = None
        self.draw_board()

    def post_move_actions(self):
        if self.board.is_game_over():
            self.show_game_result()
            return
        if self.mode.get() == 'ai' and self.board.turn == chess.BLACK:
            depth = {'easy': 1, 'medium': 2, 'hard': 3}[self.difficulty.get()]
            self.set_status(f'AI thinking (depth {depth})...')
            threading.Thread(target=self.run_ai_move, args=(depth,), daemon=True).start()

    def run_ai_move(self, depth):
        move = choose_ai_move(self.board, depth)
        if move:
            self.board.push(move)
            self.after(10, self.draw_board)
            self.after(10, lambda: self.set_status('Your move'))
        else:
            self.after(10, self.show_game_result)

    def draw_board(self):
        self.canvas.delete('all')
        light, dark = '#EEEED2', '#769656'
        for r in range(8):
            for c in range(8):
                x1, y1 = c * self.square_size, (7 - r) * self.square_size
                color = light if (r + c) % 2 == 0 else dark
                self.canvas.create_rectangle(x1, y1, x1 + self.square_size, y1 + self.square_size, fill=color, outline='')
        if self.selected_square is not None:
            c, r = chess.square_file(self.selected_square), chess.square_rank(self.selected_square)
            x1, y1 = c * self.square_size, (7 - r) * self.square_size
            self.canvas.create_rectangle(x1, y1, x1 + self.square_size, y1 + self.square_size, outline='blue', width=3)
        for sq in chess.SQUARES:
            piece = self.board.piece_at(sq)
            if piece:
                file, rank = chess.square_file(sq), chess.square_rank(sq)
                x, y = file * self.square_size + 32, (7 - rank) * self.square_size + 32
                symbol = UNICODE_PIECES[piece.piece_type][0] if piece.color == chess.WHITE else UNICODE_PIECES[piece.piece_type][1]
                self.canvas.create_text(x, y, text=symbol, font=('Arial', 32))

    def check_game_over_periodic(self):
        if self.board.is_game_over():
            self.show_game_result()
        else:
            self.after(500, self.check_game_over_periodic)

    def show_game_result(self):
        result = self.board.result()
        if result == '1-0':
            messagebox.showinfo('Game Over', 'White wins!')
        elif result == '0-1':
            messagebox.showinfo('Game Over', 'Black wins!')
        else:
            messagebox.showinfo('Game Over', 'Draw!')


if __name__ == '__main__':
    app = ChessApp()
    app.mainloop()

