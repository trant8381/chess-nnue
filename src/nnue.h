#pragma once

#include <ATen/core/TensorBody.h>
#include <torch/nn/module.h>
#include <torch/nn/modules/activation.h>
#include <torch/nn/modules/linear.h>
#include <torch/nn/modules/normalization.h>
#include "clipped_relu.h"

class NNUEImpl : public torch::nn::Module {
    public:
        NNUEImpl();

        torch::Tensor forward(torch::Tensor half1, torch::Tensor half2);
        std::vector<float> batchForward(std::vector<std::array<torch::Tensor, 2>>& split);
    private:
        torch::nn::Linear input1 = torch::nn::Linear(41024, 256);
        torch::nn::Linear input2 = torch::nn::Linear(41024, 256);
        ClippedReLU clippedRelu1 = ClippedReLU();
        ClippedReLU clippedRelu2 = ClippedReLU();

        torch::nn::Linear hiddenLayer1 = torch::nn::Linear(512, 32);
        torch::nn::Linear hiddenLayer2 = torch::nn::Linear(32, 32);
        ClippedReLU activation1 = ClippedReLU();
        ClippedReLU activation2 = ClippedReLU();

        torch::nn::Linear output = torch::nn::Linear(32, 1);
};

TORCH_MODULE(NNUE);