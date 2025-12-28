#include "custom_dataset.h"
#include "halfkp.h"
#include "move_gen.h"
#include "nnue.h"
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
#include "util.h"

std::array<std::vector<torch::Tensor>, 4> buildInputs(int numTrain,
                                                      int numTest) {
  std::vector<torch::Tensor> trainHalf1Data;
  std::vector<torch::Tensor> trainHalf2Data;
  std::vector<torch::Tensor> testHalf1Data;
  std::vector<torch::Tensor> testHalf2Data;

  std::stringstream ss;
  std::ifstream positions;
  positions.open("../data/positions.txt", std::ios_base::in);
  int inputs = 0;

  int move;
  std::string gamestr;
  int gameNumber = 0;

  while (std::getline(positions, gamestr)) {
    gameNumber += 1;
    HalfKp whiteBoard = HalfKp(
        Position("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"));
    HalfKp blackBoard = HalfKp(
        Position("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR b KQkq - 0 1"));

    ss.str("");
    ss.clear();

    ss << gamestr;
    bool turn = BLACK;

    while (ss >> move) {
      updateHalfkpBoards(whiteBoard, blackBoard, Move(move));
      torch::Tensor halfkp;

      if (turn == WHITE) {
        halfkp = whiteBoard.halfkp;
      } else {
        halfkp = blackBoard.halfkp;
      }
      
      torch::Tensor half1 = halfkp[0];
      torch::Tensor half2 = halfkp[1];

      if (inputs < numTrain) {
        trainHalf1Data.push_back(half1.clone().detach());
        trainHalf2Data.push_back(half2.clone().detach());
      } else if (inputs < numTrain + numTest) {
        testHalf1Data.push_back(half1.clone().detach());
        testHalf2Data.push_back(half2.clone().detach());
      }
      inputs += 1;
      turn = !turn;
    }

    if (inputs >= numTrain + numTest) {
      break;
    }
  }
  positions.close();

  return {trainHalf1Data, trainHalf2Data, testHalf1Data, testHalf2Data};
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
    bool turn = BLACK;
    int eval;
    while (ss >> eval) {
      if (inputs < numTrain) {
        float output = static_cast<float>(eval);
        if (turn == WHITE) {
          trainOutputData.push_back(output);
        } else {
          trainOutputData.push_back(-output);
        }
      } else if (inputs < numTrain + numTest) {
        float output = static_cast<float>(eval);
        
        if (turn == WHITE) {
          testOutputData.push_back(output);
        } else {
          testOutputData.push_back(-output);
        }
      }
      inputs += 1;
      turn = !turn;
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
  auto [trainHalf1Data, trainHalf2Data, testHalf1Data, testHalf2Data] =
      buildInputs(100000, 1000);
  auto [trainOutputData, testOutputData] = buildTargets(100000, 1000);

  torch::Device device = torch::kCPU;
  if (torch::cuda::is_available()) {
    std::cout << "CUDA is available! Training on GPU." << std::endl;
    device = torch::kCUDA;
  }

  NNUE model = NNUE();
  model->to(device, 0);

  torch::optim::Adam optimizer = torch::optim::Adam(model->parameters(), 1e-4);
  torch::nn::MSELoss lossFunction = torch::nn::MSELoss();

  double runningLoss = 0;
  double lastLoss = 0;

  model->train();

  auto trainDataset =
      NNUEDataset(trainHalf1Data, trainOutputData, trainHalf2Data)
          .map(NNUEDataStack<TwoInputDataset>());
  auto testDataset = NNUEDataset(testHalf1Data, testOutputData, testHalf2Data)
                         .map(NNUEDataStack<TwoInputDataset>());
  auto trainDataloader = torch::data::make_data_loader(trainDataset, 256);
  auto testDataloader = torch::data::make_data_loader(testDataset, 256);

  for (int epoch = 0; epoch < 300; epoch++) {
    std::cout << "Epoch: " << epoch << std::endl;

    runningLoss = 0;
    int inputs = 0;
    for (auto &batch : *trainDataloader) {
      optimizer.zero_grad();
      torch::Tensor data = batch.data.to(device, 0);
      torch::Tensor mask = batch.mask.to(device, 0);
      torch::Tensor target = batch.target.to(device, 0);

      torch::Tensor outputs = model(data, mask).squeeze(-1);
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