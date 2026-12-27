// Compare the local base-aware reader and Gufo's standard text LoRA reader.
// This is an offline check of the actual adapter, not model inference.
#include <cstring>
#include <gufo/ext/experimental/text_lora.hpp>
#include <gufo/ext/gguf_reader.hpp>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

#include "nemochonk_lora.hpp"
#include "nemochonk_lora_adapter.hpp"

namespace nemo = gufo::models::nemochonk;

bool Identical(const std::vector<float>& a, const std::vector<float>& b) {
  return !a.empty() && a.size() == b.size() &&
         std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0;
}

int main(int argc, char** argv) try {
  if (argc != 3)
    throw std::invalid_argument("expected PREVIEW-SHARD-1 ADAPTER");
  std::string why;
  auto reader = gufo::core::GgufReader::OpenFile(argv[1], &why);
  nemo::Config config;
  if (!reader || !nemo::ReadConfig(*reader, &config, &why))
    throw std::runtime_error(why);
  const auto sites = nemo::LoraSites(config);
  const auto local =
      nemo::ReadLoraAdapter(argv[2], "nemochonk", sites, reader.get());
  const auto core = gufo::lora::ReadTextAdapter(argv[2], "nemochonk", sites);
  if (local.pairs.size() != 72 || local.pairs.size() != core.pairs.size() ||
      local.alpha != core.alpha || local.task_name != core.task_name ||
      local.prompt_prefix != core.prompt_prefix ||
      local.fingerprint != core.fingerprint)
    throw std::runtime_error("GGUF metadata or site count differs");
  std::size_t elements = 0;
  for (std::size_t i = 0; i < core.pairs.size(); ++i) {
    const auto& x = local.pairs[i];
    const auto& y = core.pairs[i];
    if (x.declaration != y.declaration || x.rank != y.rank ||
        !Identical(x.a, y.a) || !Identical(x.b, y.b))
      throw std::runtime_error("factor layout, order or values differ");
    elements += x.a.size() + x.b.size();
  }
  std::cout
      << "Gufo reader parity: metadata, fingerprint, 72 sites, 144 tensors and "
      << elements << " F32 values identical before upload\n";
} catch (const std::exception& e) {
  std::cerr << e.what() << '\n';
  return 1;
}
