#include "halfkp.h"
#include "move_gen.h"
#include "nnue.h"
#include <c10/util/Load.h>
#include <cmath>
#include <fstream>
#include <ostream>
#include <torch/torch.h>
#include <variant>

std::ofstream file("output.txt");

float evaluate(NNUE &module, HalfKp &whiteBoard, HalfKp &blackBoard) {
  Color turn = whiteBoard.position.turn();

  if (!(turn == Midnight::WHITE)) {
    MoveList<WHITE, ALL> move_list(whiteBoard.position);
    if (move_list.size() == 0) {
      return -INFINITY;
    }
    return module
        ->forward(whiteBoard.halfkp[0].unsqueeze(0),
                  whiteBoard.halfkp[1].unsqueeze(0))
        .item()
        .toFloat();
  } else {
    MoveList<WHITE, ALL> move_list(blackBoard.position);
    if (move_list.size() == 0) {
      return INFINITY;
    }
    return module
        ->forward(blackBoard.halfkp[0].unsqueeze(0),
                  blackBoard.halfkp[1].unsqueeze(0))
        .item()
        .toFloat();
  }
}

typedef struct LINE {
  int cmove;        // Number of moves in the line.
  Move argmove[30]; // The line.
} LINE;

float AlphaBeta(int depth, float alpha, float beta, LINE *pline,
                HalfKp &whiteBoard, HalfKp &blackBoard, NNUE &module) {
  LINE line;
  if (depth == 0) {
    pline->cmove = 0;

    return evaluate(module, whiteBoard, blackBoard);
  }

  std::variant<std::monostate, MoveList<WHITE>, MoveList<BLACK>> move_list;

  if (whiteBoard.position.turn() == WHITE) {
    move_list.emplace<MoveList<WHITE>>(whiteBoard.position);
  } else {
    move_list.emplace<MoveList<BLACK>>(whiteBoard.position);
  }

  HalfKp _whiteBoard = HalfKp(Position(whiteBoard.position.fen()));
  HalfKp _blackBoard = HalfKp(Position(blackBoard.position.fen()));

  return std::visit(
      [&](auto &container) {
        using T = std::decay_t<decltype(container)>;
        if constexpr (!std::is_same_v<T, std::monostate>) {
          for (auto &&move : container) {
            updateHalfkpBoards(whiteBoard, blackBoard, move);
            float val = -AlphaBeta(depth - 1, -beta, -alpha, &line, whiteBoard,
                                   blackBoard, module);

            if (val >= beta) {
              return beta;
            }
            // file << val << std::endl;
            if (val > alpha) {
              // file << val << std::endl;
              // file << whiteBoard.position << std::endl;
              alpha = val;
              pline->argmove[0] = move;
              memcpy(pline->argmove + 1, line.argmove,
                     line.cmove * sizeof(Move));
              pline->cmove = line.cmove + 1;
            }

            whiteBoard = HalfKp(Position(_whiteBoard.position.fen()));
            blackBoard = HalfKp(Position(_blackBoard.position.fen()));
          }

          return alpha;
        } else {
          return 0.0f;
        }
      },
      move_list);
}

int main() {
  torch::Device device = torch::kCPU;
  if (torch::cuda::is_available()) {
    device = torch::kCUDA; // Comment this  if CUDA is worse.
  }
  NNUE module;
  torch::load(module, "model82.pt", device);
  module->to(device, 0);
  module->eval();

  HalfKp whiteBoard =
      Position("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1");
  HalfKp blackBoard =
      Position("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR b KQkq - 0 1");
  LINE line;

  std::cout << AlphaBeta(10, -INFINITY, INFINITY, &line, whiteBoard, blackBoard,
                         module)
            << std::endl;

  for (int i = 0; i < sizeof(line.argmove) / sizeof(Move); i++) {
    std::cout << line.argmove[i] << std::endl;
  }
}
