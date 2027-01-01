#include "link/cable.hpp"

#include <bit>
#include <cstring>
#include <mutex>
#include <random>

#ifdef RAGON_LINK_VERBS
#include <arpa/inet.h>
#include <dlfcn.h>
#include <fcntl.h>
#include <infiniband/verbs.h>

#include <algorithm>
#include <fstream>
#include <span>
#endif

namespace ragon::link {

static_assert(std::endian::native == std::endian::little);
static_assert(sizeof(CableEnd) == 40);  // no padding: its bytes are its text

std::string cable_text(const CableEnd& end) { return {reinterpret_cast<const char*>(&end), sizeof(end)}; }

bool read_cable_text(std::string_view text, CableEnd* end) {
  if (text.size() != sizeof(*end)) return false;
  std::memcpy(end, text.data(), sizeof(*end));
  return true;
}

#ifdef RAGON_LINK_VERBS
namespace {

std::string failed(const char* call, int error) { return std::string(call) + ": " + std::strerror(error); }

// libibverbs.so.1, loaded with the first open(): a stage without a cable needs neither it nor its package.
struct Verbs {
#define RAGON_VERBS(X)                                                                                              \
  X(ibv_get_device_list) X(ibv_free_device_list) X(ibv_get_device_name) X(ibv_open_device) X(ibv_close_device)      \
  X(ibv_query_gid) X(ibv_alloc_pd) X(ibv_dealloc_pd) X(ibv_dereg_mr) X(ibv_create_comp_channel)                     \
  X(ibv_destroy_comp_channel) X(ibv_create_cq) X(ibv_destroy_cq) X(ibv_create_qp) X(ibv_modify_qp) X(ibv_destroy_qp) \
  X(ibv_get_cq_event) X(ibv_ack_cq_events) X(ibv_wc_status_str)
#define X(name) decltype(&::name) name = nullptr;
  RAGON_VERBS(X)
#undef X
  // verbs.h makes macros of these two.
  ibv_mr* (*reg_mr)(ibv_pd*, void*, size_t, int) = nullptr;
  int (*query_port)(ibv_context*, uint8_t, ibv_port_attr*) = nullptr;

  bool load(std::string* why) {
    void* lib = dlopen("libibverbs.so.1", RTLD_NOW | RTLD_LOCAL);
    if (!lib) {
      *why = std::string("no RDMA library: ") + dlerror();
      return false;
    }
    bool all = true;
    const auto find = [&](auto& to, const char* name) {
      to = reinterpret_cast<std::remove_reference_t<decltype(to)>>(dlsym(lib, name));
      if (!to) *why = std::string("libibverbs.so.1 has no ") + name, all = false;
    };
#define X(name) find(name, #name);
    RAGON_VERBS(X)
#undef X
#undef RAGON_VERBS
    find(reg_mr, "ibv_reg_mr");
    find(query_port, "ibv_query_port");
    return all;
  }
};

class VerbsCable : public Cable {
 public:
  VerbsCable(const Verbs& v, const CableBuffers& b) : v_(v), buffers_(b) {}
  ~VerbsCable() override {
    if (qp_) v_.ibv_destroy_qp(qp_);
    if (in_) v_.ibv_dereg_mr(in_);
    if (out_) v_.ibv_dereg_mr(out_);
    if (cq_) v_.ibv_destroy_cq(cq_);
    if (channel_) v_.ibv_destroy_comp_channel(channel_);
    if (pd_) v_.ibv_dealloc_pd(pd_);
    if (context_) v_.ibv_close_device(context_);
  }

  bool open(const std::array<uint8_t, 16>& address, std::string* why) {
    if (!find_port(address, why)) return false;
    const size_t bytes = buffers_.slots * buffers_.slot_bytes;
    const auto made = [&](const void* p, const char* call) {
      if (!p) *why = failed(call, errno);
      return p != nullptr;
    };
    if (!made(pd_ = v_.ibv_alloc_pd(context_), "ibv_alloc_pd") ||
        !made(channel_ = v_.ibv_create_comp_channel(context_), "ibv_create_comp_channel") ||
        !made(cq_ = v_.ibv_create_cq(context_, int(2 * buffers_.slots), nullptr, channel_, 0), "ibv_create_cq")) {
      return false;
    }
    // Only `in` is open to the other end. ENOMEM here is the limit on locked memory (ulimit -l, LimitMEMLOCK).
    if (!made(out_ = v_.reg_mr(pd_, const_cast<uint8_t*>(buffers_.out), bytes, 0), "ibv_reg_mr, memory to lock") ||
        !made(in_ = v_.reg_mr(pd_, buffers_.in, bytes, IBV_ACCESS_LOCAL_WRITE | IBV_ACCESS_REMOTE_WRITE),
              "ibv_reg_mr, memory to lock")) {
      return false;
    }
    if (fcntl(channel_->fd, F_SETFL, fcntl(channel_->fd, F_GETFL) | O_NONBLOCK) != 0) return made(nullptr, "fcntl");
    ibv_qp_init_attr make{};
    make.send_cq = make.recv_cq = cq_;
    make.qp_type = IBV_QPT_RC;
    make.sq_sig_all = 1;
    make.cap.max_send_wr = make.cap.max_recv_wr = buffers_.slots;
    make.cap.max_send_sge = make.cap.max_recv_sge = 1;
    if (!made(qp_ = v_.ibv_create_qp(pd_, &make), "ibv_create_qp")) return false;
    ibv_qp_attr to{};
    to.qp_state = IBV_QPS_INIT;
    to.port_num = port_;
    to.qp_access_flags = IBV_ACCESS_REMOTE_WRITE;
    if (!modify(&to, IBV_QP_STATE | IBV_QP_PKEY_INDEX | IBV_QP_PORT | IBV_QP_ACCESS_FLAGS, why)) return false;
    for (uint32_t i = 0; i < buffers_.slots; ++i)
      if (!await_one(why)) return false;
    end_.queue = qp_->qp_num;
    end_.first = std::random_device{}() & 0xffffff;
    end_.key = in_->rkey;
    end_.address = reinterpret_cast<uint64_t>(buffers_.in);
    end_.port = address;
    return true;
  }

  CableEnd end() const override { return end_; }

  bool join(const CableEnd& peer, std::string* why) override {
    peer_ = peer;
    ibv_qp_attr to{};
    to.qp_state = IBV_QPS_RTR;
    to.path_mtu = ibv_mtu(std::min(peer.mtu, end_.mtu));
    to.dest_qp_num = peer.queue;
    to.rq_psn = peer.first;
    to.max_dest_rd_atomic = 1;
    to.min_rnr_timer = 12;
    to.ah_attr.is_global = 1;
    to.ah_attr.port_num = port_;
    to.ah_attr.grh.sgid_index = gid_index_;
    to.ah_attr.grh.hop_limit = 1;  // the other end of this cable: no router may carry a packet on
    std::memcpy(to.ah_attr.grh.dgid.raw, peer.port.data(), peer.port.size());
    if (!modify(&to, IBV_QP_STATE | IBV_QP_AV | IBV_QP_PATH_MTU | IBV_QP_DEST_QPN | IBV_QP_RQ_PSN |
                         IBV_QP_MAX_DEST_RD_ATOMIC | IBV_QP_MIN_RNR_TIMER, why)) {
      return false;
    }
    to.qp_state = IBV_QPS_RTS;
    // 7 more tries, each after 4.096 us x 2^14 = 67 ms or a few times that: a pulled cable is told within about 2 s,
    // before the link's own 3 s without a byte.
    to.timeout = 14;
    to.retry_cnt = 7;
    to.rnr_retry = 0;  // a receive waits for every slot, so there is always one
    to.sq_psn = end_.first;
    to.max_rd_atomic = 1;
    return modify(&to, IBV_QP_STATE | IBV_QP_TIMEOUT | IBV_QP_RETRY_CNT | IBV_QP_RNR_RETRY | IBV_QP_SQ_PSN |
                           IBV_QP_MAX_QP_RD_ATOMIC, why);
  }

  bool write(uint32_t slot, uint32_t bytes, uint32_t seq, std::string* why) override {
    const size_t at = slot * buffers_.slot_bytes;
    ibv_sge from{reinterpret_cast<uint64_t>(buffers_.out + at), bytes, out_->lkey};
    ibv_send_wr w{}, *bad = nullptr;
    w.wr_id = kWrite;
    w.sg_list = &from;
    w.num_sge = 1;
    w.opcode = IBV_WR_RDMA_WRITE_WITH_IMM;  // the other end is told once the bytes are in its memory
    w.imm_data = htonl(seq);
    w.wr.rdma.remote_addr = peer_.address + at;
    w.wr.rdma.rkey = peer_.key;
    const int error = ibv_post_send(qp_, &w, &bad);
    if (error) *why = failed("ibv_post_send", error);
    return !error;
  }

  bool poll(std::vector<Arrival>* arrivals, uint64_t* written, std::string* why) override {
    ibv_cq* cq = nullptr;
    void* unused = nullptr;
    while (v_.ibv_get_cq_event(channel_, &cq, &unused) == 0) v_.ibv_ack_cq_events(cq, 1);
    ibv_wc done[16];
    int n = 0;
    // A neighbor that writes on and on must not keep the caller here.
    while (arrivals->size() <= buffers_.slots &&
           (n = ibv_poll_cq(cq_, int(std::min<size_t>(16, buffers_.slots + 1 - arrivals->size())), done)) > 0) {
      for (const ibv_wc& d : std::span(done, size_t(n))) {
        if (d.status != IBV_WC_SUCCESS) {
          *why = std::string("RDMA: ") + v_.ibv_wc_status_str(d.status);
          return false;
        }
        if (d.wr_id == kWrite) {
          ++*written;
        } else {
          arrivals->push_back({ntohl(d.imm_data), d.byte_len});
          if (!await_one(why)) return false;
        }
      }
    }
    if (n < 0) *why = "ibv_poll_cq failed";
    return n >= 0;
  }

  bool arm(bool all, std::string* why) override {
    // Nothing is sent as "solicited", so with that alone only a failure is told.
    const int error = ibv_req_notify_cq(cq_, !all);
    if (error) *why = failed("ibv_req_notify_cq", error);
    return !error;
  }
  net::Socket ready() const override { return channel_->fd; }

 private:
  static constexpr uint64_t kWrite = 1;

  // The RoCE v2 entry of the port that carries `address`.
  bool find_port(const std::array<uint8_t, 16>& address, std::string* why) {
    int n = 0;
    ibv_device** const all = v_.ibv_get_device_list(&n);
    const std::unique_ptr<ibv_device*, decltype(v_.ibv_free_device_list)> list(all, v_.ibv_free_device_list);
    *why = n ? "no RDMA port has the cable's address" : "no RDMA card";
    for (int i = 0; i < n; ++i) {
      const std::string name = v_.ibv_get_device_name(all[i]);
      ibv_context* const context = v_.ibv_open_device(all[i]);
      if (!context) {
        *why = failed(("RDMA card " + name).c_str(), errno);
        continue;
      }
      ibv_port_attr port{};
      for (uint8_t p = 1; v_.query_port(context, p, &port) == 0; ++p) {
        for (int g = 0; g < port.gid_tbl_len; ++g) {
          ibv_gid gid{};
          if (v_.ibv_query_gid(context, p, g, &gid) != 0 || std::memcmp(gid.raw, address.data(), 16) != 0) continue;
          std::string type;
          std::getline(std::ifstream("/sys/class/infiniband/" + name + "/ports/" + std::to_string(p) +
                                     "/gid_attrs/types/" + std::to_string(g)), type);
          if (type != "RoCE v2") continue;
          if (port.state != IBV_PORT_ACTIVE) {
            *why = "the cable's port " + name + " has no link";
            v_.ibv_close_device(context);
            return false;
          }
          context_ = context;
          port_ = p;
          gid_index_ = uint8_t(g);
          end_.mtu = port.active_mtu;
          why->clear();
          return true;
        }
      }
      v_.ibv_close_device(context);
    }
    return false;
  }

  bool modify(ibv_qp_attr* to, int what, std::string* why) {
    const int error = v_.ibv_modify_qp(qp_, to, what);
    if (error) *why = failed("ibv_modify_qp", error);
    return !error;
  }

  bool await_one(std::string* why) {
    ibv_recv_wr w{}, *bad = nullptr;
    const int error = ibv_post_recv(qp_, &w, &bad);
    if (error) *why = failed("ibv_post_recv", error);
    return !error;
  }

  const Verbs& v_;
  const CableBuffers buffers_;
  ibv_context* context_ = nullptr;
  uint8_t port_ = 0, gid_index_ = 0;
  ibv_pd* pd_ = nullptr;
  ibv_comp_channel* channel_ = nullptr;
  ibv_cq* cq_ = nullptr;
  ibv_mr *out_ = nullptr, *in_ = nullptr;
  ibv_qp* qp_ = nullptr;
  CableEnd end_, peer_;
};

class VerbsCard : public CableCard {
 public:
  explicit VerbsCard(std::string address) : address_(std::move(address)) {}
  std::unique_ptr<Cable> open(const CableBuffers& buffers, std::string* why) override {
    // An IPv4 address is ::ffff:a.b.c.d in the card's table, and fe80::1%eth0 is there without its interface.
    const std::string plain = address_.substr(0, address_.find('%'));
    std::array<uint8_t, 16> raw{};
    raw[10] = raw[11] = 0xff;
    if (inet_pton(AF_INET, plain.c_str(), raw.data() + 12) != 1 &&
        inet_pton(AF_INET6, plain.c_str(), raw.data()) != 1) {
      *why = "the cable's address is not an IP address: " + address_;
      return nullptr;
    }
    std::lock_guard lk(mu_);
    if (!verbs_) {
      auto verbs = std::make_unique<Verbs>();
      if (!verbs->load(why)) return nullptr;
      verbs_ = std::move(verbs);
    }
    auto cable = std::make_unique<VerbsCable>(*verbs_, buffers);
    if (!cable->open(raw, why)) return nullptr;
    return cable;
  }

 private:
  const std::string address_;
  std::mutex mu_;
  std::unique_ptr<Verbs> verbs_;  // outlives every cable: the link keeps its card as long as itself
};

}  // namespace

std::shared_ptr<CableCard> verbs_card(std::string address) { return std::make_shared<VerbsCard>(std::move(address)); }

#else

std::shared_ptr<CableCard> verbs_card(std::string) {
  struct None : CableCard {
    std::unique_ptr<Cable> open(const CableBuffers&, std::string* why) override {
      *why = "this build has no RDMA";
      return nullptr;
    }
  };
  return std::make_shared<None>();
}

#endif

}  // namespace ragon::link
