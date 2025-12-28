#include "simple_features.h"
#include "move_gen.h"
#include <ATen/ops/zeros.h>
#include <torch/torch.h>

torch::Tensor generateSimpleFeatures(Position &position) {
  torch::Tensor simpleFeatures = torch::zeros({768});

  for (Color color : {WHITE, BLACK}) {
    for (int pieceType = PAWN; pieceType < NO_PIECE_TYPE; pieceType++) {
      Bitboard pieceBoard = position.pieces[color * 8 + pieceType];

      while (pieceBoard != 0) {
        int index = __builtin_ctzll(pieceBoard);
        simpleFeatures[64 * (pieceType + (color * 6)) + index] = 1;

        pieceBoard ^= (1ULL << index);
      }
    }
  }

  return simpleFeatures;
}

void updateSimpleFeatures(SimpleFeatures &simpleFeatures, Move move,
                          bool make) {
  Position &board = simpleFeatures.position;
  torch::Tensor &features = simpleFeatures.features;

  Piece piece = board.piece_at(make ? move.from() : move.to());
  Color turn = static_cast<Color>(piece >= 8);
  PieceType pieceType = static_cast<PieceType>(piece % 8);

  if (move.type() == OO) {
    int king = turn * 56 + 4;
    int rook = turn * 56 + 7;

    features[64 * (KING + (turn * 6)) + king] = !make;
    features[64 * (KING + (turn * 6)) + king + 2] = make;
    features[64 * (ROOK + (turn * 6)) + rook] = !make;
    features[64 * (ROOK + (turn * 6)) + rook - 2] = make;
  } else if (move.type() == OOO) {
    int king = turn * 56 + 4;
    int rook = turn * 56;

    features[64 * (KING + (turn * 6)) + king] = !make;
    features[64 * (KING + (turn * 6)) + king - 2] = make;
    features[64 * (ROOK + (turn * 6)) + rook] = !make;
    features[64 * (ROOK + (turn * 6)) + rook + 3] = make;
  } else if (move.is_promotion()) {
    int promotionPieceType = (move.type() & 0b0111) - PR_KNIGHT + 1;

    features[64 * (PAWN + (turn * 6)) + move.from()] = !make;
    features[64 * (promotionPieceType + (turn * 6)) + move.to()] = make;
  } else {
    features[64 * (pieceType + (turn * 6)) + move.from()] = !make;
    features[64 * (pieceType + (turn * 6)) + move.to()] = make;
  }

  if (move.type() == ENPASSANT) {
    int taken = turn == WHITE ? 1 : -1;

    features[64 * (PAWN + (!turn * 6)) + move.to() - 8 * taken] = !make;
  } else if (move.is_capture()) {
    PieceType captured;
    if (make) {
      captured = static_cast<PieceType>(board.piece_at(move.to()) % 8);
      simpleFeatures.captured.push(captured);
    } else {
      captured = simpleFeatures.captured.top();
      simpleFeatures.captured.pop();
    }

    features[64 * (captured + (!turn * 6)) + move.to()] = !make;
  }
  if (make) {
    if (turn == WHITE) {
      board.play<WHITE>(move);
    } else {
      board.play<BLACK>(move);
    }
  } else {
    if (turn == WHITE) {
      board.undo<WHITE>(move);
    } else {
      board.undo<BLACK>(move);
    }
  }
}

void makeMove(SimpleFeatures &simpleFeatures, Move move) {
  updateSimpleFeatures(simpleFeatures, move, true);
}

void unmakeMove(SimpleFeatures &simpleFeatures, Move move) {
  updateSimpleFeatures(simpleFeatures, move, false);
}