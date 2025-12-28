#include <torch/torch.h>

template <typename Data = torch::Tensor, typename Target = torch::Tensor,
          typename Mask = torch::Tensor>
struct TwoInputData {
  using DataType = Data;
  using TargetType = Target;
  using MaskType = Mask;

  Data data;
  Target target;
  Mask mask;

  TwoInputData() = default;
  TwoInputData(Data _data, Target _target, Mask _mask)
      : data(_data), target(_target), mask(_mask) {}
};

template <typename T>
struct NNUEDataStack : public torch::data::transforms::Collation<T> {
  T apply_batch(std::vector<T> examples) override {
    std::vector<torch::Tensor> xs, ys, masks;
    xs.reserve(examples.size());
    ys.reserve(examples.size());
    masks.reserve(examples.size());
    for (auto &example : examples) {
      xs.push_back(example.data);
      ys.push_back(example.target);
      masks.push_back(example.mask);
    }
    return {torch::stack(xs), torch::stack(ys), torch::stack(masks)};
  }
};

using TwoInputDataset = TwoInputData<torch::Tensor, torch::Tensor, torch::Tensor>;
class NNUEDataset : public torch::data::Dataset<NNUEDataset, TwoInputDataset> {
public:
  torch::Tensor half1;
  torch::Tensor half2;
  torch::Tensor evals;
  NNUEDataset(std::vector<torch::Tensor> _half1, std::vector<float> _evals,
                std::vector<torch::Tensor> _half2) {
    half1 = torch::stack(_half1);
    half2 = torch::stack(_half2);
    evals = torch::from_blob(_evals.data(), {static_cast<long>(_evals.size())},
                             torch::TensorOptions().dtype(torch::kFloat))
                .clone();
  }

  torch::optional<size_t> size() const override { return half1.size(0); }

  TwoInputDataset get(size_t index) override {
    return {half1[index], evals[index], half2[index]};
  }
};


template <typename T>
struct SimpleDataStack : public torch::data::transforms::Collation<T> {
  T apply_batch(std::vector<T> examples) override {
    std::vector<torch::Tensor> xs, ys;
    xs.reserve(examples.size());
    ys.reserve(examples.size());
    for (auto &example : examples) {
      xs.push_back(example.data);
      ys.push_back(example.target);
    }
    return {torch::stack(xs), torch::stack(ys)};
  }
};

class SimpleDataset : public torch::data::Dataset<SimpleDataset> {
public:
  torch::Tensor input;
  torch::Tensor evals;
  SimpleDataset(std::vector<torch::Tensor> _input, std::vector<float> _evals) {
    input = torch::stack(_input);
    evals = torch::from_blob(_evals.data(), {static_cast<long>(_evals.size())},
                             torch::TensorOptions().dtype(torch::kFloat))
                .clone();
  }

  torch::optional<size_t> size() const override { return input.size(0); }

  torch::data::Example<> get(size_t index) override {
    return {input[index], evals[index]};
  }
};