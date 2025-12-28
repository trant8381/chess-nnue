#include "halfkp.h"
#include "move_gen.h"
#include "util.h"
#include <ATen/core/TensorBody.h>
#include <torch/torch.h>

using namespace Midnight;

void playMove(Position &board, Move &move, Color &turn) {
  if (turn == WHITE) {
    board.play<WHITE>(move);
  } else {
    board.play<BLACK>(move);
  }
}

int halfkpIndex(Square pieceSquare, int pieceType, Color pieceColor,
                int kingSquare) {
  int pieceIndex = pieceType * 2 + pieceColor;
  int halfkpIndex = pieceSquare + (pieceIndex + kingSquare * 10) * 64;

  return halfkpIndex;
}

torch::Tensor generateOneHalfkp(Position &board, Color &kingColor) {
  torch::Tensor oneHalf = torch::zeros({41024});
  int kingSquare = __builtin_ctzll(board.pieces[kingColor * 8 + 5]);

  for (auto pieceType = 0; pieceType < 5; pieceType++) {
    for (Color color : {WHITE, BLACK}) {
      Bitboard pieceBoard = board.pieces[(color) * 8 + pieceType];

      while (Square pieceSquare =
                 static_cast<Square>(__builtin_ctzll(pieceBoard))) {
        oneHalf[halfkpIndex(pieceSquare, pieceType, color, kingSquare)] = 1;

        pieceBoard ^= 1ULL << pieceSquare;
      }
    }
  }

  return oneHalf;
}

torch::Tensor generateHalfkp(Position &board) {
  torch::Tensor halfkpArray = torch::zeros({2, 41024});

  for (Color turn : {WHITE, BLACK}) {
    halfkpArray[turn] = generateOneHalfkp(board, turn);
  }

  return halfkpArray;
}

void updateHalfkp(Position &board, Move move, torch::Tensor &halfkpArray) {
  Piece piece = board.piece_at(move.from());
  Color turn = static_cast<Color>(piece >= 8);
  int kingSquare1 = __builtin_ctzll(board.pieces[turn * 8 + 5]);
  int kingSquare2 = __builtin_ctzll(board.pieces[(!turn) * 8 + 5]);
  PieceType pieceType = static_cast<PieceType>(piece % 8);

  if (pieceType == KING) {
    playMove(board, move, turn);
    halfkpArray[turn] = generateOneHalfkp(board, turn);
  } else {
    halfkpArray[turn][halfkpIndex(move.from(), pieceType,
                                  static_cast<Color>(turn), kingSquare1)] = 0;
    halfkpArray[turn][halfkpIndex(move.to(), pieceType,
                                  static_cast<Color>(turn), kingSquare1)] = 1;
    halfkpArray[!turn][halfkpIndex(move.from(), pieceType,
                                   static_cast<Color>(!turn), kingSquare2)] = 0;
    halfkpArray[!turn][halfkpIndex(move.to(), pieceType,
                                   static_cast<Color>(!turn), kingSquare2)] = 1;
    playMove(board, move, turn);
  }
}

void updateHalfkpBoards(HalfKp &whiteBoard, HalfKp &blackBoard, Move move) {
  updateHalfkp(whiteBoard.position, move, whiteBoard.halfkp);
  updateHalfkp(blackBoard.position, reflect(move), blackBoard.halfkp);
}