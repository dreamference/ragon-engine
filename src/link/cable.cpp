#include "link/cable.hpp"

namespace ragon::link {

std::string cable_text(const CableEnd&) { return {}; }
bool read_cable_text(std::string_view, CableEnd*) { return false; }

namespace {
struct NoCard : CableCard {
  std::unique_ptr<Cable> open(const CableBuffers&, std::string*) override { return nullptr; }
};
}  // namespace

std::shared_ptr<CableCard> verbs_card(std::string) { return std::make_shared<NoCard>(); }

}  // namespace ragon::link
