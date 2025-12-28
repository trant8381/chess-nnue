#include <torch/torch.h>

struct ClippedReLUImpl : torch::nn::Module {
    ClippedReLUImpl() {}

    torch::Tensor forward(const torch::Tensor& x) {
        return torch::clamp(x, 0.0, 127.0);
    }
};

TORCH_MODULE(ClippedReLU);