// Registration checks that need no device, server or production checkpoint.
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include "nemochonk_lora_adapter.hpp"
#include "tests/nemochonk_gguf_builder.hpp"

namespace {
using namespace nemochonk_test;
using gufo::lora::TextLayout;
using gufo::lora::TextSite;
using gufo::models::nemochonk::ReadLoraAdapter;
using Image = std::vector<char>;

const std::vector<Kv> meta{{"general.type", std::string("adapter")},
                           {"general.architecture", std::string("nemochonk")},
                           {"adapter.type", std::string("lora")},
                           {"adapter.lora.alpha", 3.0F}};
const std::vector<TextSite> sites{{"out.weight", 0, TextLayout::Dense, 8, 8},
                                  {"expert.weight", 1, TextLayout::ExpertStack, 8, 8, 3}};
const std::vector<TensorSpec> dense{{"out.weight.lora_a", {8, 3}, 0, 96},
                                    {"out.weight.lora_b", {3, 8}, 0, 96}};

void save(const std::filesystem::path& path, const Image& data) {
  std::ofstream out;
  out.exceptions(std::ios::badbit | std::ios::failbit);
  out.open(path, std::ios::binary | std::ios::trunc);
  out.write(data.data(), data.size());
  out.close();
}

void check(const std::filesystem::path& path) {
  unsigned rejected = 0;
  const auto reject = [&](const Image& image, std::string_view reason,
                          std::size_t budget = SIZE_MAX) {
    save(path, image);
    try {
      (void)ReadLoraAdapter(path, "nemochonk", sites, nullptr, budget);
    } catch (const std::invalid_argument& e) {
      if (std::string_view(e.what()).find(reason) == std::string_view::npos)
        throw;
      ++rejected;
      return;
    }
    throw std::runtime_error("unexpectedly accepted: " + std::string(reason));
  };
  const auto good = BuildGguf(meta, dense);
  save(path, good);
  const auto first = ReadLoraAdapter(path, "nemochonk", sites);
  if (first.pairs.size() != 1 || first.pairs[0].rank != 3 || first.alpha != 3)
    throw std::runtime_error("rank-3 registration");
  reject(good, "staging memory", good.size() - 1);
  reject(BuildGguf(meta, {}), "no factor pairs");
  for (const auto& key : {"adapter.alora.invocation_tokens", "adapter.lora.use_dora"}) {
    auto fields = meta;
    fields.push_back({key, true});
    reject(BuildGguf(fields, dense), "unsupported");
  }
  auto conflict = meta;
  conflict.push_back({"adapter.lora_alpha", 1.0F});
  reject(BuildGguf(conflict, dense), "conflicting");
  for (const float v : {std::numeric_limits<float>::quiet_NaN(),
                        std::numeric_limits<float>::infinity(),
                        -std::numeric_limits<float>::infinity()}) {
    auto fields = meta;
    fields.back().value = v;
    reject(BuildGguf(fields, dense), "finite F32");
    auto bad = good;
    std::memcpy(bad.data() + bad.size() - sizeof(v), &v, sizeof(v));
    reject(bad, "nonfinite factor");
  }
  reject(BuildGguf(meta, {{"out.weight.lora_a", {8, 513}, 0, 8 * 513 * 4},
                          {"out.weight.lora_b", {513, 8}, 0, 8 * 513 * 4}}),
         "rank must be");
  reject(BuildGguf(meta, {{"expert.weight.lora_a", {8, 1, 2}, 1, 32},
                          {"expert.weight.lora_b", {1, 8, 3}, 1, 48}}),
         "dimensions disagree");
  reject(BuildGguf(meta, {{"expert.weight.lora_a", {8, 1, 3}, 1, 48},
                          {"expert.weight.lora_b", {1, 8, 2}, 1, 32}}),
         "dimensions disagree");
  // BF16 and F16 both occupy two bytes. Check the actual widened values.
  auto expert = BuildGguf(meta, {{"expert.weight.lora_a", {8, 1, 3, 1}, 30, 48},
                                 {"expert.weight.lora_b", {1, 8, 3, 1}, 1, 48}});
  const std::uint16_t bf16 = 0x3f80, f16 = 0xc000;
  std::memcpy(expert.data() + expert.size() - 128, &bf16, sizeof(bf16));
  std::memcpy(expert.data() + expert.size() - 64, &f16, sizeof(f16));
  save(path, expert);
  const auto converted = ReadLoraAdapter(path, "nemochonk", sites);
  const auto& pair = converted.pairs.at(0);
  if (pair.a.size() != 24 || pair.b.size() != 24 || pair.a[0] != 1 ||
      pair.b[0] != -2 || pair.declaration != 1 || converted.fingerprint == first.fingerprint)
    throw std::runtime_error("expert factor layout or fingerprint");
  save(path, good);
  if (ReadLoraAdapter(path, "nemochonk", sites).fingerprint != first.fingerprint)
    throw std::runtime_error("changed fingerprint on re-registration");
  std::cout << "loader: " << rejected << " refusals; F32, BF16/F16 expert factors, "
            << "and re-registration OK\n";
}
}  // namespace

int main(int argc, char** argv) try {
  if (argc != 2 || !std::filesystem::is_directory(argv[1]))
    throw std::invalid_argument("expected an empty private test directory");
  const auto dir = std::filesystem::path(argv[1]);
  if (!std::filesystem::is_empty(dir))
    throw std::invalid_argument("test directory not empty");
  check(dir / "fixture.gguf");
} catch (const std::exception& e) {
  std::cerr << e.what() << '\n';
  return 1;
}
