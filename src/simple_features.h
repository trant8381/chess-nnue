#ifndef SIMPLE_FEATURES_H
#define SIMPLE_FEATURES_H

#include <torch/torch.h>
#include "move_gen.h"
#include <stack>

using namespace Midnight;

torch::Tensor generateSimpleFeatures(Position& position);

struct SimpleFeatures {
  SimpleFeatures(Position _position) {
    position = _position;
    features = generateSimpleFeatures(position);
  }

  Position position;
  torch::Tensor features;
  std::stack<PieceType> captured;
};

void updateSimpleFeatures(SimpleFeatures &simpleFeatures, Move move,
                          bool make);
void makeMove(SimpleFeatures &simpleFeatures, Move move);
void unmakeMove(SimpleFeatures &simpleFeatures, Move move);

#endif