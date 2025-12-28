#ifndef HALFKP_H
#define HALFKP_H
#include "move_gen.h"
#include <torch/torch.h>

using namespace Midnight;

torch::Tensor generateHalfkp(Position &board);

struct HalfKp {
  torch::Tensor halfkp;
  Position position;

  HalfKp(torch::Tensor _halfkp, Position _position) {
    halfkp = _halfkp;
    position = _position;
  }

  HalfKp(Position _position) {
    halfkp = generateHalfkp(_position);
    position = _position;
  }
};

void playMove(Position &board, Move &move, Color &turn);
int halfkpIndex(Square pieceSquare, int pieceType, Color pieceColor,
                int kingSquare);
torch::Tensor generateOneHalfkp(Position &board, Color &kingColor);
torch::Tensor generateHalfkp(Position &board);
void updateHalfkp(Position &board, Move move, torch::Tensor &halfkpArray);
void updateHalfkpBoards(HalfKp &whiteBoard, HalfKp &blackBoard, Move move);

#endif