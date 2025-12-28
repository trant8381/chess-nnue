#include "move_gen.h"
#include "simple_features.h"
#include "simple_nnue.h"
#include <cmath>
#include <cstdint>
#include <functional>
#include <queue>
#include <vector>

struct MoveEval {
  Move move;
  float eval;

  MoveEval(Move _move, float _eval) {
    eval = _eval;
    move = _move;
  }

  bool operator>(const MoveEval &first) const { return eval > first.eval; }
};

typedef std::priority_queue<MoveEval, std::vector<MoveEval>,
                            std::greater<MoveEval>>
    SortedMovelist;

float evaluate(SimpleNNUE &module, SimpleFeatures &board) {
  return module->forward(board.features.unsqueeze(0)).item().toFloat();
}

SortedMovelist makeSortedMovelist(SimpleNNUE &module, SimpleFeatures &board) {
  std::variant<std::monostate, MoveList<WHITE>, MoveList<BLACK>> move_list;

  if (board.position.turn() == WHITE) {
    move_list.emplace<MoveList<WHITE>>(board.position);
  } else {
    move_list.emplace<MoveList<BLACK>>(board.position);
  }

  SortedMovelist sorted_movelist;

  return std::visit(
      [&](auto &container) {
        using T = std::decay_t<decltype(container)>;
        if constexpr (std::is_same_v<T, std::monostate>) {
        } else if (container.size() == 0) {
          sorted_movelist.push(MoveEval(Move(), -INFINITY));
        } else {
          for (auto &&move : container) {
            makeMove(board, move);
            float eval = evaluate(module, board);
            unmakeMove(board, move);

            sorted_movelist.push(MoveEval(move, eval));
          }
        }
        return sorted_movelist;
      },
      move_list);
}

typedef struct LINE {
  int cmove;        // Number of moves in the line.
  Move argmove[30]; // The line.
} LINE;

float AlphaBeta(long &searched, int depth, float alpha, float beta, LINE *pline,
                SimpleFeatures &board, SimpleNNUE &module) {
  LINE line;
  searched += 1;
  if (depth == 0) {
    pline->cmove = 0;

    return evaluate(module, board);
  }

  SortedMovelist sortedMovelist = makeSortedMovelist(module, board);

  while (!sortedMovelist.empty()) {
    Move move = sortedMovelist.top().move;
    sortedMovelist.pop();

    makeMove(board, move);
    float val = -AlphaBeta(searched, depth - 1, -beta, -alpha, &line, board, module);
    unmakeMove(board, move);
    if (val >= beta) {
      return beta;
    }

    if (val > alpha) {
      alpha = val;
      pline->argmove[0] = move;
      memcpy(pline->argmove + 1, line.argmove, line.cmove * sizeof(Move));
      pline->cmove = line.cmove + 1;
    }
  }

  return alpha;
}

int findSquare(std::string sq) {
  for (int i = 0; i < 64; i++) {
    if (sq == SQ_TO_STRING[i]) {
      return i;
    }
  }
  return 64;
}

int main() {
  torch::Device device = torch::kCPU;
  if (torch::cuda::is_available()) {
    device = torch::kCUDA; // Comment this  if CUDA is worse.
  }
  SimpleNNUE module;
  torch::load(module, "model.pt", device);
  module->to(device, 0);
  module->eval();

  SimpleFeatures board = SimpleFeatures(
      Position("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"));

  while (true) {
    LINE line;
    std::string from;
    std::string to;
    int16_t type;
    long searched = 0;

    std::cout << AlphaBeta(searched, 4, -INFINITY, INFINITY, &line, board, module)
              << std::endl;
    std::cout << "Nodes searched: " << searched << std::endl;

    for (int i = 0; i < 6; i++) {
      std::cout << line.argmove[i] << std::endl;
    }

    makeMove(board, line.argmove[0]);

    std::cin >> from;
    std::cin >> to;
    std::cin >> type;

    makeMove(board,
             Move(Square(findSquare(from)), Square(findSquare(to)), type));

    std::cout << board.position << std::endl;
  }
}
