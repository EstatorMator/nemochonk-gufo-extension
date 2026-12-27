// Optional host-only integration check against two real GGUFs. No inference.
#include <gufo/ext/gguf_reader.hpp>

#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <string_view>

#include "nemochonk_lora.hpp"
#include "nemochonk_lora_adapter.hpp"

namespace nemo = gufo::models::nemochonk;

using gufo::core::GgufReader;

std::unique_ptr<GgufReader> Open(const char* path) {
  std::string why;
  auto reader = GgufReader::OpenFile(path, &why);
  if (!reader)
    throw std::runtime_error(why);
  return reader;
}

// Header-only comparison: matching layout does not imply matching weights.
void Layout(const char* name, const GgufReader& base, const GgufReader& reference) {
  std::size_t common = 0, shapes = 0, types = 0;
  for (const auto& t : base.GetTensors()) {
    if (const auto* other = reference.FindTensor(t.name)) {
      ++common;
      if (t.dimensions != other->dimensions) ++shapes;
      if (t.type != other->type) ++types;
    }
  }
  std::cout << name << ": Preview=" << base.GetTensorCount()
            << " Orion=" << reference.GetTensorCount() << " common=" << common
            << " shape_differences=" << shapes << " type_differences=" << types << '\n';
}

void Check(const GgufReader& reader, const char* file, bool expect_match) {
  std::string why;
  nemo::Config config;
  if (!nemo::ReadConfig(reader, &config, &why))
    throw std::runtime_error(why);
  const auto sites = nemo::LoraSites(config);
  try {
    auto adapter = nemo::ReadLoraAdapter(file, "nemochonk", sites, &reader);
    if (!expect_match)
      throw std::runtime_error("unexpectedly accepted the edited model");
    if (adapter.alpha != 3 || adapter.pairs.size() != 72)
      throw std::runtime_error("wrong adapter geometry");
    int attention = 0, shared = 0, latent = 0;
    for (const auto& pair : adapter.pairs) {
      const auto& site = sites.at(pair.declaration);
      const auto layer = site.id / nemo::kLoraSlots;
      const auto* tensor = reader.FindTensor(site.name);
      if (!tensor || tensor->type != gufo::core::GgmlType::kQ8_0 ||
          tensor->dimensions.at(0) != site.inputs || tensor->dimensions.at(1) != site.outputs)
        throw std::runtime_error("declared site does not match the actual projection");
      if (layer < 8 || layer > 35 || pair.rank != 3 ||
          pair.a.size() != 3 * site.inputs || pair.b.size() != 3 * site.outputs)
        throw std::runtime_error("wrong site or factor extent");
      switch (static_cast<nemo::LoraSlot>(site.id % nemo::kLoraSlots)) {
        case nemo::LoraSlot::kMixerOut: ++attention; break;
        case nemo::LoraSlot::kFfnDownShexp: ++shared; break;
        case nemo::LoraSlot::kLatentUp: ++latent; break;
        default: throw std::runtime_error("unexpected projection");
      }
    }
    if (attention != 28 || shared != 22 || latent != 22)
      throw std::runtime_error("wrong projection counts");
    std::cout << "Preview: accepted 28 attention, 22 shared, 22 latent; rank=alpha=3\n";
  } catch (const std::invalid_argument& e) {
    if (expect_match || std::string_view(e.what()).find("different base model") ==
                            std::string_view::npos)
      throw;
    std::cout << "Orion: correctly rejected the already edited model\n";
  }
}

int main(int argc, char** argv) try {
  if (argc != 4 && argc != 8)
    throw std::invalid_argument("expected PREVIEW-SHARD-1 ORION ADAPTER [MTP ORION-MTP VISION ORION-VISION]");
  auto preview = Open(argv[1]);
  auto reference = Open(argv[2]);
  Check(*preview, argv[3], true);
  Check(*reference, argv[3], false);
  Layout("Trunk", *preview, *reference);
  if (argc == 8) {
    Layout("MTP", *Open(argv[4]), *Open(argv[5]));
    Layout("Vision", *Open(argv[6]), *Open(argv[7]));
  }
} catch (const std::exception& e) {
  std::cerr << e.what() << '\n';
  return 1;
}
