// Verify GeneralMOEConfig llamafile type ids default to an explicit invalid
// sentinel and are validated before LLAMA_MOE_TP uses them.
#include <cassert>
#include <iostream>
#include <stdexcept>
#include <string>

#include "common.hpp"

int main() {
  GeneralMOEConfig config(4, 2, 8, 16);
  assert(config.gate_type == GGML_TYPE_COUNT);
  assert(config.up_type == GGML_TYPE_COUNT);
  assert(config.down_type == GGML_TYPE_COUNT);
  assert(config.hidden_type == GGML_TYPE_COUNT);

  try {
    config.require_llamafile_types();
    std::cerr << "unset gate_type was accepted\n";
    return 1;
  } catch (const std::invalid_argument& error) {
    assert(std::string(error.what()).find("gate_type") != std::string::npos);
  }

  config.gate_type = GGML_TYPE_Q4_0;
  try {
    config.require_llamafile_types();
    std::cerr << "unset up_type was accepted\n";
    return 1;
  } catch (const std::invalid_argument& error) {
    assert(std::string(error.what()).find("up_type") != std::string::npos);
  }

  config.up_type = GGML_TYPE_Q4_0;
  config.down_type = GGML_TYPE_Q4_0;
  config.hidden_type = GGML_TYPE_BF16;
  config.require_llamafile_types();

  // In-range deprecated or unused ggml ids must fail before layout code divides
  // by ggml_blck_size() (which is zero for ids 4, 5 and 31..38).
  config.gate_type = 4;
  try {
    config.require_llamafile_types();
    std::cerr << "deprecated gate_type was accepted\n";
    return 1;
  } catch (const std::invalid_argument& error) {
    assert(std::string(error.what()).find("gate_type") != std::string::npos);
  }

  config.gate_type = GGML_TYPE_Q4_0;
  config.hidden_type = 31;
  try {
    config.require_llamafile_types();
    std::cerr << "unused hidden_type was accepted\n";
    return 1;
  } catch (const std::invalid_argument& error) {
    assert(std::string(error.what()).find("hidden_type") != std::string::npos);
  }

  config.hidden_type = GGML_TYPE_BF16;
  config.require_llamafile_types();
  if (GGML_TYPE_COUNT > 39) {
    // With the kt-kernel llama.cpp patch applied, id 39 is GGML_TYPE_MXFP4.
    config.gate_type = 39;
    config.up_type = 39;
    config.down_type = 39;
    config.hidden_type = 39;
    config.require_llamafile_types();
  }

  std::cout << "moe config type defaults and validation passed\n";
  return 0;
}
