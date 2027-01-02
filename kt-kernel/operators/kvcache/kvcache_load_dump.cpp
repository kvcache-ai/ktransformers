/**
 * @Description  :
 * @Author       : Jianwei Dong
 * @Date         : 2024-08-26 22:47:06
 * @Version      : 1.0.0
 * @LastEditors  : Jianwei Dong
 * @LastEditTime : 2024-08-26 22:47:06
 * @Copyright (c) 2024 by KVCache.AI, All Rights Reserved.
 **/

#include <algorithm>
#include <chrono>
#include <cstring>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <vector>

#include "kvcache.h"

namespace {

constexpr size_t kKVIoBufferSize = 64 * 1024;

class BufferedReader {
 public:
  explicit BufferedReader(std::ifstream& stream) : stream_(stream), pos_(0), end_(0) {}

  void read_exact(char* dst, size_t bytes) {
    if (bytes == 0) return;
    if (bytes >= kKVIoBufferSize) {
      const size_t avail = end_ - pos_;
      if (avail > 0) {
        std::memcpy(dst, buf_ + pos_, avail);
        dst += avail;
        pos_ = end_;
        bytes -= avail;
      }
      stream_.read(dst, static_cast<std::streamsize>(bytes));
      if (!stream_ || static_cast<size_t>(stream_.gcount()) != bytes) {
        throw std::runtime_error("Failed to read KV cache tensor data");
      }
      return;
    }
    while (bytes > 0) {
      if (pos_ == end_) {
        stream_.read(buf_, static_cast<std::streamsize>(kKVIoBufferSize));
        const std::streamsize got = stream_.gcount();
        if (got <= 0) {
          throw std::runtime_error("Unexpected EOF while reading KV cache");
        }
        pos_ = 0;
        end_ = static_cast<size_t>(got);
      }
      const size_t take = std::min(bytes, end_ - pos_);
      std::memcpy(dst, buf_ + pos_, take);
      dst += take;
      pos_ += take;
      bytes -= take;
    }
  }

 private:
  std::ifstream& stream_;
  alignas(64) char buf_[kKVIoBufferSize];
  size_t pos_;
  size_t end_;
};

class BufferedWriter {
 public:
  explicit BufferedWriter(std::ofstream& stream) : stream_(stream), pos_(0) {}

  void write_bytes(const char* src, size_t bytes) {
    if (bytes == 0) return;
    if (bytes >= kKVIoBufferSize) {
      flush();
      stream_.write(src, static_cast<std::streamsize>(bytes));
      if (!stream_) {
        throw std::runtime_error("Failed to write KV cache tensor data");
      }
      return;
    }
    if (pos_ + bytes > kKVIoBufferSize) {
      flush();
    }
    std::memcpy(buf_ + pos_, src, bytes);
    pos_ += bytes;
  }

  void flush() {
    if (pos_ > 0) {
      stream_.write(buf_, static_cast<std::streamsize>(pos_));
      pos_ = 0;
      if (!stream_) {
        throw std::runtime_error("Failed to flush KV cache tensor data");
      }
    }
  }

 private:
  std::ofstream& stream_;
  alignas(64) char buf_[kKVIoBufferSize];
  size_t pos_;
};

}  // namespace

void KVCache::load_kvcache(std::string tensor_file_path, WorkerPool* backend) {
  (void)backend;
  // Timer start
  auto start = std::chrono::high_resolution_clock::now();
  std::ifstream ifs_tensor(tensor_file_path, std::ios::binary);
  if (!ifs_tensor) {
    throw std::runtime_error("Failed to open tensor file");
  }
  BufferedReader reader(ifs_tensor);
  reader.read_exact(reinterpret_cast<char*>(&cache_total_len_), sizeof(cache_total_len_));
  int past_block_num = (cache_total_len_ + config_.block_len - 1) / config_.block_len;
  printf("cache_total_len: %d, past_block_num: %d\n", cache_total_len_, past_block_num);
  for (int i = 0; i < config_.layer_num; ++i) {
    past_block_num_[i] = past_block_num;
  }
  reader.read_exact(reinterpret_cast<char*>(anchor_.data()), anchor_.size() * sizeof(ggml_fp16_t));
  for (int i = 0; i < config_.layer_num; ++i) {
    for (int j = 0; j < config_.kv_head_num; ++j) {
      for (int k = 0; k < past_block_num_[i]; ++k) {
        if (config_.kv_type == GGML_TYPE_F16) {
          reader.read_exact(reinterpret_cast<char*>(k_cache_fp16_[i][j][k].data()),
                            k_cache_fp16_[i][j][k].size() * sizeof(ggml_fp16_t));
          reader.read_exact(reinterpret_cast<char*>(v_cache_fp16_[i][j][k].data()),
                            v_cache_fp16_[i][j][k].size() * sizeof(ggml_fp16_t));
        } else if (config_.kv_type == GGML_TYPE_Q4_0) {
          reader.read_exact(reinterpret_cast<char*>(k_cache_q4[i][j][k].data()),
                            k_cache_q4[i][j][k].size() * sizeof(block_q4_0));
          reader.read_exact(reinterpret_cast<char*>(v_cache_q4[i][j][k].data()),
                            v_cache_q4[i][j][k].size() * sizeof(block_q4_0));
        } else if (config_.kv_type == GGML_TYPE_Q8_0) {
          reader.read_exact(reinterpret_cast<char*>(k_cache_q8[i][j][k].data()),
                            k_cache_q8[i][j][k].size() * sizeof(block_q8_0));
          reader.read_exact(reinterpret_cast<char*>(v_cache_q8[i][j][k].data()),
                            v_cache_q8[i][j][k].size() * sizeof(block_q8_0));
        }
      }
    }
    for (int k = 0; k < past_block_num_[i]; ++k) {
      for (int l = 0; l < config_.block_len; l++) {
        reader.read_exact(reinterpret_cast<char*>(importance_[i][k][l].data()),
                          importance_[i][k][l].size() * sizeof(ggml_fp16_t));
      }
    }
  }
  ifs_tensor.close();
  // Timer end
  auto end = std::chrono::high_resolution_clock::now();
  std::chrono::duration<double> diff = end - start;
  printf("time of load: %f s\n", diff.count());
}
void KVCache::dump_kvcache(int* block_table, int cache_total_len, std::string tensor_file_path, WorkerPool* backend) {
  (void)backend;
  // Timer start
  auto start = std::chrono::high_resolution_clock::now();
  std::ofstream ofs(tensor_file_path, std::ios::binary);
  printf("dump_kvcache: %s\n", tensor_file_path.c_str());
  if (!ofs.is_open()) {
    std::cerr << "Cannot open file " << tensor_file_path << std::endl;
    return;
  }
  BufferedWriter writer(ofs);
  writer.write_bytes(reinterpret_cast<const char*>(&cache_total_len), sizeof(cache_total_len));
  int past_block_num = (cache_total_len + config_.block_len - 1) / config_.block_len;
  printf("cache_total_len: %d, past_block_num: %d\n", cache_total_len, past_block_num);
  writer.write_bytes(reinterpret_cast<const char*>(anchor_.data()), anchor_.size() * sizeof(ggml_fp16_t));
  for (int i = 0; i < config_.layer_num; ++i) {
    for (int j = 0; j < config_.kv_head_num; ++j) {
      for (int k = 0; k < past_block_num; ++k) {
        int block_idx = block_table[k];
        if (config_.kv_type == GGML_TYPE_F16) {
          writer.write_bytes(reinterpret_cast<const char*>(k_cache_fp16_[i][j][block_idx].data()),
                             k_cache_fp16_[i][j][block_idx].size() * sizeof(ggml_fp16_t));
          writer.write_bytes(reinterpret_cast<const char*>(v_cache_fp16_[i][j][block_idx].data()),
                             v_cache_fp16_[i][j][block_idx].size() * sizeof(ggml_fp16_t));
        } else if (config_.kv_type == GGML_TYPE_Q4_0) {
          writer.write_bytes(reinterpret_cast<const char*>(k_cache_q4[i][j][block_idx].data()),
                             k_cache_q4[i][j][block_idx].size() * sizeof(block_q4_0));
          writer.write_bytes(reinterpret_cast<const char*>(v_cache_q4[i][j][block_idx].data()),
                             v_cache_q4[i][j][block_idx].size() * sizeof(block_q4_0));
        } else if (config_.kv_type == GGML_TYPE_Q8_0) {
          writer.write_bytes(reinterpret_cast<const char*>(k_cache_q8[i][j][block_idx].data()),
                             k_cache_q8[i][j][block_idx].size() * sizeof(block_q8_0));
          writer.write_bytes(reinterpret_cast<const char*>(v_cache_q8[i][j][block_idx].data()),
                             v_cache_q8[i][j][block_idx].size() * sizeof(block_q8_0));
        }
      }
    }
    for (int k = 0; k < past_block_num; ++k) {
      int block_idx = block_table[k];
      for (int l = 0; l < config_.block_len; l++) {
        writer.write_bytes(reinterpret_cast<const char*>(importance_[i][block_idx][l].data()),
                           importance_[i][block_idx][l].size() * sizeof(ggml_fp16_t));
      }
    }
  }
  writer.flush();
  ofs.close();
  // Timer end
  auto end = std::chrono::high_resolution_clock::now();
  std::chrono::duration<double> diff = end - start;
  printf("time of dump: %f s\n", diff.count());
}