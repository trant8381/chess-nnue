#pragma once

#include <ATen/core/TensorBody.h>
#include <torch/nn/module.h>
#include <torch/nn/modules/activation.h>
#include <torch/nn/modules/linear.h>
#include <torch/nn/modules/normalization.h>
#include "clipped_relu.h"

class SimpleNNUEImpl : public torch::nn::Module {
    public:
        SimpleNNUEImpl();

        torch::Tensor forward(torch::Tensor input);
        std::vector<float> batchForward(std::vector<torch::Tensor>& split);
    private:
        torch::nn::Linear input = torch::nn::Linear(768, 256);
        ClippedReLU clippedRelu = ClippedReLU();

        torch::nn::Linear hiddenLayer1 = torch::nn::Linear(256, 32);
        torch::nn::Linear hiddenLayer2 = torch::nn::Linear(32, 8);
        ClippedReLU activation = ClippedReLU();

        torch::nn::Linear output = torch::nn::Linear(8, 1);
};

TORCH_MODULE(SimpleNNUE);