#include "custom_dataset.h"
#include "move_gen.h"
#include "simple_features.h"
#include "simple_nnue.h"
#include "util.h"
#include <ATen/core/TensorBody.h>
#include <ATen/ops/isnan.h>
#include <array>
#include <c10/core/Device.h>
#include <complex.h>
#include <fstream>
#include <ios>
#include <ostream>
#include <sstream>
#include <string>
#include <torch/data/example.h>

std::array<std::vector<torch::Tensor>, 2> buildInputs(int numTrain,
                                                      int numTest) {
  std::vector<torch::Tensor> trainData;
  std::vector<torch::Tensor> testData;

  std::stringstream ss;
  std::ifstream positions;
  positions.open("../data/positions.txt", std::ios_base::in);

  int inputs = 0;
  int move;
  std::string gamestr;

  while (std::getline(positions, gamestr)) {
    SimpleFeatures board = SimpleFeatures(
        Position("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"));

    ss.str("");
    ss.clear();

    ss << gamestr;
    bool turn = BLACK;

    while (ss >> move) {
      makeMove(board, Move(move));

      if (inputs < numTrain) {
        trainData.push_back(board.features.clone().detach());
      } else if (inputs < numTrain + numTest) {
        testData.push_back(board.features.clone().detach());
      }

      inputs += 1;
    }

    if (inputs >= numTrain + numTest) {
      break;
    }
  }
  positions.close();

  return {trainData, testData};
}

std::array<std::vector<float>, 2> buildTargets(int numTrain, int numTest) {
  std::vector<float> trainOutputData;
  std::vector<float> testOutputData;

  std::stringstream ss;
  std::ifstream evals;
  evals.open("../data/evals.txt", std::ios_base::in);

  std::string evalStr;
  int inputs = 0;

  while (std::getline(evals, evalStr)) {
    ss.str("");
    ss.clear();

    ss << evalStr;
    int eval;
    while (ss >> eval) {
      if (inputs < numTrain) {
        float output = static_cast<float>(eval);

        trainOutputData.push_back(output);
      } else if (inputs < numTrain + numTest) {
        float output = static_cast<float>(eval);

        testOutputData.push_back(output);
      }
      inputs += 1;
    }

    if (inputs >= numTrain + numTest) {
      break;
    }
  }

  normalize(trainOutputData);
  normalize(testOutputData);

  return {trainOutputData, testOutputData};
}

int main() {
  auto [trainData, testData] = buildInputs(150000, 1000);
  auto [trainOutputData, testOutputData] = buildTargets(150000, 1000);

  torch::Device device = torch::kCPU;
  if (torch::cuda::is_available()) {
    std::cout << "CUDA is available! Training on GPU." << std::endl;
    device = torch::kCUDA;
  }

  SimpleNNUE model = SimpleNNUE();
  model->to(device, 0);

  torch::optim::Adam optimizer = torch::optim::Adam(model->parameters(), 1e-4);
  torch::nn::MSELoss lossFunction = torch::nn::MSELoss();

  double runningLoss = 0;
  double lastLoss = 0;

  model->train();

  auto trainDataset = SimpleDataset(trainData, trainOutputData)
                          .map(SimpleDataStack<torch::data::Example<>>());
  auto testDataset = SimpleDataset(testData, testOutputData)
                         .map(SimpleDataStack<torch::data::Example<>>());
  auto trainDataloader = torch::data::make_data_loader(trainDataset, 256);
  auto testDataloader = torch::data::make_data_loader(testDataset, 256);

  for (int epoch = 0; epoch < 300; epoch++) {
    std::cout << "Epoch: " << epoch << std::endl;

    runningLoss = 0;
    int inputs = 0;
    for (auto &batch : *trainDataloader) {
      optimizer.zero_grad();
      torch::Tensor data = batch.data.to(device, 0);
      torch::Tensor target = batch.target.to(device, 0);

      torch::Tensor outputs = model(data).squeeze(-1);
      torch::Tensor loss = lossFunction(outputs, target);

      loss.backward();

      optimizer.step();
      runningLoss += loss.item().to<double>();
      inputs += 1;
    }
    std::cout << "Train loss: " << std::sqrt(runningLoss / inputs) << std::endl;
    torch::save(model, "model.pt");
  }

  return 0;
}