#include "simple_nnue.h"
#include <ATen/core/TensorBody.h>
#include <torch/nn/utils/clip_grad.h>
#include <torch/torch.h>
#include <vector>

SimpleNNUEImpl::SimpleNNUEImpl() {
    register_module("input", input);
    register_module("clippedRelu", clippedRelu);
    register_module("hiddenLayer1", hiddenLayer1);
    register_module("hiddenLayer2", hiddenLayer2);
    register_module("activation", activation);
    register_module("output", output);
}

torch::Tensor SimpleNNUEImpl::forward(torch::Tensor features) {
    torch::Tensor in = clippedRelu(input(features));

    return output(activation(hiddenLayer2(clippedRelu(hiddenLayer1(in)))));
}

std::vector<float> SimpleNNUEImpl::batchForward(std::vector<torch::Tensor>& split) {
    std::vector<float> outputs;
    for (torch::Tensor& features: split) {
        outputs.push_back(SimpleNNUEImpl::forward(features)[0].item().to<float>());
    }

    return outputs;
}
