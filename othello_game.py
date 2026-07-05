"""
Othello (Reversi) - Human vs AI
--------------------------------
GUI built with Tkinter (no external dependencies needed).
AI opponent uses the Minimax algorithm with Alpha-Beta pruning.

Run with:  python othello_game.py
"""

import tkinter as tk
from tkinter import messagebox
import copy

# ---------------------------------------------------------
# Constants
# ---------------------------------------------------------
BOARD_SIZE = 8
CELL_SIZE = 70
BOARD_PIXELS = BOARD_SIZE * CELL_SIZE

EMPTY = 0
BLACK = 1   # Human
WHITE = 2   # AI

AI_DEPTH = 4  # Minimax search depth (increase for stronger but slower AI)

DIRECTIONS = [(-1, -1), (-1, 0), (-1, 1),
              (0, -1),          (0, 1),
              (1, -1),  (1, 0), (1, 1)]

# Positional weight table used by the AI's heuristic evaluation.
# Corners are highly valuable; cells next to corners are risky.
POSITION_WEIGHTS = [
    [120, -20, 20,  5,  5, 20, -20, 120],
    [-20, -40, -5, -5, -5, -5, -40, -20],
    [20,   -5, 15,  3,  3, 15,  -5,  20],
    [5,    -5,  3,  3,  3,  3,  -5,   5],
    [5,    -5,  3,  3,  3,  3,  -5,   5],
    [20,   -5, 15,  3,  3, 15,  -5,  20],
    [-20, -40, -5, -5, -5, -5, -40, -20],
    [120, -20, 20,  5,  5, 20, -20, 120],
]


# ---------------------------------------------------------
# Game logic
# ---------------------------------------------------------
def create_board():
    board = [[EMPTY] * BOARD_SIZE for _ in range(BOARD_SIZE)]
    board[3][3] = WHITE
    board[3][4] = BLACK
    board[4][3] = BLACK
    board[4][4] = WHITE
    return board


def opponent(player):
    return WHITE if player == BLACK else BLACK


def in_bounds(r, c):
    return 0 <= r < BOARD_SIZE and 0 <= c < BOARD_SIZE


def get_flips(board, row, col, player):
    """Return list of discs that would be flipped if `player` plays at (row, col)."""
    if board[row][col] != EMPTY:
        return []

    opp = opponent(player)
    flips = []

    for dr, dc in DIRECTIONS:
        r, c = row + dr, col + dc
        line = []
        while in_bounds(r, c) and board[r][c] == opp:
            line.append((r, c))
            r += dr
            c += dc
        if line and in_bounds(r, c) and board[r][c] == player:
            flips.extend(line)

    return flips


def legal_moves(board, player):
    """Return dict {(row, col): [flips]} of all legal moves for player."""
    moves = {}
    for r in range(BOARD_SIZE):
        for c in range(BOARD_SIZE):
            flips = get_flips(board, r, c, player)
            if flips:
                moves[(r, c)] = flips
    return moves


def apply_move(board, row, col, player, flips):
    board[row][col] = player
    for r, c in flips:
        board[r][c] = player


def count_discs(board):
    black = sum(row.count(BLACK) for row in board)
    white = sum(row.count(WHITE) for row in board)
    return black, white


# ---------------------------------------------------------
# AI: Minimax with Alpha-Beta pruning
# ---------------------------------------------------------
def evaluate_board(board, ai_player):
    """Heuristic evaluation: positional weights + mobility + disc difference."""
    human = opponent(ai_player)

    positional_score = 0
    for r in range(BOARD_SIZE):
        for c in range(BOARD_SIZE):
            if board[r][c] == ai_player:
                positional_score += POSITION_WEIGHTS[r][c]
            elif board[r][c] == human:
                positional_score -= POSITION_WEIGHTS[r][c]

    ai_moves = len(legal_moves(board, ai_player))
    human_moves = len(legal_moves(board, human))
    mobility_score = 10 * (ai_moves - human_moves)

    black, white = count_discs(board)
    disc_diff = (white - black) if ai_player == WHITE else (black - white)

    return positional_score + mobility_score + disc_diff


def minimax(board, depth, alpha, beta, maximizing, ai_player):
    current_player = ai_player if maximizing else opponent(ai_player)
    moves = legal_moves(board, current_player)

    if depth == 0 or not moves:
        if not moves:
            # If neither side can move, game is effectively over.
            other_moves = legal_moves(board, opponent(current_player))
            if not other_moves:
                return evaluate_board(board, ai_player), None
        return evaluate_board(board, ai_player), None

    best_move = None

    if maximizing:
        max_eval = float('-inf')
        for move, flips in moves.items():
            new_board = copy.deepcopy(board)
            apply_move(new_board, move[0], move[1], current_player, flips)
            eval_score, _ = minimax(new_board, depth - 1, alpha, beta, False, ai_player)
            if eval_score > max_eval:
                max_eval = eval_score
                best_move = move
            alpha = max(alpha, eval_score)
            if beta <= alpha:
                break
        return max_eval, best_move
    else:
        min_eval = float('inf')
        for move, flips in moves.items():
            new_board = copy.deepcopy(board)
            apply_move(new_board, move[0], move[1], current_player, flips)
            eval_score, _ = minimax(new_board, depth - 1, alpha, beta, True, ai_player)
            if eval_score < min_eval:
                min_eval = eval_score
                best_move = move
            beta = min(beta, eval_score)
            if beta <= alpha:
                break
        return min_eval, best_move


def get_ai_move(board, ai_player, depth=AI_DEPTH):
    _, move = minimax(board, depth, float('-inf'), float('inf'), True, ai_player)
    return move


# ---------------------------------------------------------
# GUI
# ---------------------------------------------------------
class OthelloGUI:
    def __init__(self, root):
        self.root = root
        self.root.title("Othello")

        # Game state (populated once a mode is chosen)
        self.board = None
        self.mode = None            # "HvH" or "HvAI"
        self.current_player = BLACK

        self.canvas = None
        self.status_label = None

        self.show_mode_selection()

    # ---------------- Mode selection screen ----------------
    def show_mode_selection(self):
        self.menu_frame = tk.Frame(self.root, padx=40, pady=40)
        self.menu_frame.pack()

        tk.Label(self.menu_frame, text="Othello", font=("Arial", 24, "bold")).pack(pady=(0, 20))
        tk.Label(self.menu_frame, text="Choose game mode:", font=("Arial", 13)).pack(pady=(0, 15))

        tk.Button(self.menu_frame, text="Human vs Human", width=22, height=2,
                  font=("Arial", 11), command=lambda: self.start_game("HvH")).pack(pady=5)
        tk.Button(self.menu_frame, text="Human vs AI", width=22, height=2,
                  font=("Arial", 11), command=lambda: self.start_game("HvAI")).pack(pady=5)

    def start_game(self, mode):
        self.mode = mode
        self.menu_frame.destroy()

        self.board = create_board()
        self.current_player = BLACK  # Black always moves first

        if mode == "HvAI":
            self.human_player = BLACK
            self.ai_player = WHITE
            title = "Othello - Human (Black) vs AI (White)"
        else:
            self.human_player = None  # both sides are human
            self.ai_player = None
            title = "Othello - Human vs Human"

        self.root.title(title)

        self.canvas = tk.Canvas(self.root, width=BOARD_PIXELS, height=BOARD_PIXELS, bg="#0a6b2d")
        self.canvas.pack(padx=10, pady=10)
        self.canvas.bind("<Button-1>", self.on_click)

        self.status_label = tk.Label(self.root, text="", font=("Arial", 13))
        self.status_label.pack(pady=(0, 5))

        tk.Button(self.root, text="New Game / Change Mode", font=("Arial", 10),
                  command=self.restart).pack(pady=(0, 10))

        self.draw_board()
        self.update_status()

    def restart(self):
        self.canvas.destroy()
        self.status_label.destroy()
        for widget in self.root.pack_slaves():
            widget.destroy()
        self.show_mode_selection()

    def is_ai_turn(self):
        return self.mode == "HvAI" and self.current_player == self.ai_player

    # ---------------- Drawing ----------------
    def draw_board(self):
        self.canvas.delete("all")
        moves = legal_moves(self.board, self.current_player)

        for r in range(BOARD_SIZE):
            for c in range(BOARD_SIZE):
                x0, y0 = c * CELL_SIZE, r * CELL_SIZE
                x1, y1 = x0 + CELL_SIZE, y0 + CELL_SIZE
                self.canvas.create_rectangle(x0, y0, x1, y1, outline="black")

                disc = self.board[r][c]
                if disc != EMPTY:
                    color = "black" if disc == BLACK else "white"
                    pad = 6
                    self.canvas.create_oval(x0 + pad, y0 + pad, x1 - pad, y1 - pad,
                                             fill=color, outline="gray")
                elif (r, c) in moves and not self.is_ai_turn():
                    # Hint dot for legal moves on a human-controlled turn
                    cx, cy = x0 + CELL_SIZE / 2, y0 + CELL_SIZE / 2
                    self.canvas.create_oval(cx - 5, cy - 5, cx + 5, cy + 5,
                                             fill="#c9f7d1", outline="")

    def update_status(self):
        black, white = count_discs(self.board)

        if self.mode == "HvAI":
            turn = "Your turn (Black)" if self.current_player == self.human_player else "AI thinking (White)..."
        else:
            turn = "Human 1's turn (Black)" if self.current_player == BLACK else "Human 2's turn (White)"

        self.status_label.config(text=f"Black: {black}   White: {white}   |   {turn}")

    # ---------------- Interaction ----------------
    def on_click(self, event):
        if self.is_ai_turn():
            return  # Ignore clicks during AI's turn

        col = event.x // CELL_SIZE
        row = event.y // CELL_SIZE
        if not in_bounds(row, col):
            return

        moves = legal_moves(self.board, self.current_player)
        if (row, col) not in moves:
            return  # Illegal move, ignore

        apply_move(self.board, row, col, self.current_player, moves[(row, col)])
        self.draw_board()
        self.next_turn()

    def next_turn(self):
        self.current_player = opponent(self.current_player)

        black_moves = legal_moves(self.board, BLACK)
        white_moves = legal_moves(self.board, WHITE)

        if not black_moves and not white_moves:
            self.end_game()
            return

        current_moves = black_moves if self.current_player == BLACK else white_moves
        if not current_moves:
            name = "Human 1 (Black)" if self.current_player == BLACK else "Human 2 (White)"
            if self.mode == "HvAI" and self.current_player == self.human_player:
                messagebox.showinfo("No moves", "You have no legal moves. Turn passes to AI.")
            elif self.mode == "HvAI":
                messagebox.showinfo("No moves", "AI has no legal moves. Turn passes back to you.")
            else:
                messagebox.showinfo("No moves", f"{name} has no legal moves. Turn passes.")
            self.current_player = opponent(self.current_player)

        self.update_status()
        self.draw_board()

        if self.is_ai_turn():
            self.root.after(300, self.ai_turn)  # Small delay for UX

    def ai_turn(self):
        moves = legal_moves(self.board, self.ai_player)
        if moves:
            move = get_ai_move(self.board, self.ai_player)
            if move:
                flips = moves[move]
                apply_move(self.board, move[0], move[1], self.ai_player, flips)
        self.draw_board()
        self.next_turn()

    def end_game(self):
        black, white = count_discs(self.board)

        # Names for each side depend on the mode being played
        if self.mode == "HvAI":
            black_name = "Human"
            white_name = "AI"
        else:
            black_name = "Human 1 (Black)"
            white_name = "Human 2 (White)"

        if black > white:
            msg = f"Game Over! {black_name} wins {black} - {white}. {white_name} loses. 🎉"
        elif white > black:
            msg = f"Game Over! {white_name} wins {white} - {black}. {black_name} loses. 🎉"
        else:
            msg = f"Game Over! It's a tie {black} - {white}. No winner."

        self.update_status()
        messagebox.showinfo("Game Over", msg)


# ---------------------------------------------------------
# Entry point
# ---------------------------------------------------------
if __name__ == "__main__":
    root = tk.Tk()
    app = OthelloGUI(root)
    root.mainloop()
