// A libibverbs.so.1 without a card, for link_cable_verbs: one RoCE port with the address 10.0.0.1. The test says what
// the other end did; the completions come from here in the batches that the cable asks for.
#include <infiniband/verbs.h>
#undef ibv_query_port
#undef ibv_reg_mr
#include <arpa/inet.h>
#include <unistd.h>

#include <cerrno>
#include <cstring>

extern "C" {
long standin_arrivals = 0;  // writes of the other end that are still to be told of
long standin_finished = 0;  // writes of this end that are
long standin_receives = 0;  // posted and not used up
uint32_t standin_seq = 0;   // the number that comes with the next arrival
}

static ibv_device card;
static ibv_context context;
static ibv_pd domain;
static ibv_cq queue;
static ibv_qp pair;
static ibv_mr memory;
static ibv_comp_channel channel;
static int ends[2];

static int poll_queue(ibv_cq*, int most, ibv_wc* done) {
  int n = 0;
  for (; n < most; ++n) {
    done[n] = {};
    if (standin_finished > 0) {
      --standin_finished;
      done[n].wr_id = 1;  // link/cable.cpp's kWrite
    } else if (standin_arrivals > 0 && standin_receives > 0) {
      --standin_arrivals;
      --standin_receives;
      done[n].imm_data = htonl(standin_seq++);
      done[n].byte_len = 4096;
    } else {
      break;
    }
  }
  return n;
}
static int post_receive(ibv_qp*, ibv_recv_wr*, ibv_recv_wr**) { return ++standin_receives, 0; }

extern "C" {
ibv_device** ibv_get_device_list(int* n) {
  static ibv_device* all[] = {&card, nullptr};
  *n = 1;
  return all;
}
void ibv_free_device_list(ibv_device**) {}
const char* ibv_get_device_name(ibv_device*) { return "standin0"; }
ibv_context* ibv_open_device(ibv_device*) {
  context.ops.poll_cq = poll_queue;
  context.ops.post_recv = post_receive;
  return &context;
}
int ibv_close_device(ibv_context*) { return 0; }
int ibv_query_port(ibv_context*, uint8_t port, _compat_ibv_port_attr* to) {
  if (port > 1) return EINVAL;
  ibv_port_attr a{};
  a.state = IBV_PORT_ACTIVE;
  a.active_mtu = IBV_MTU_4096;
  a.gid_tbl_len = 1;
  std::memcpy(static_cast<void*>(to), &a, sizeof(a));
  return 0;
}
int ibv_query_gid(ibv_context*, uint8_t, int, ibv_gid* gid) {
  *gid = {{0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0xff, 0xff, 10, 0, 0, 1}};
  return 0;
}
ibv_pd* ibv_alloc_pd(ibv_context*) { return &domain; }
int ibv_dealloc_pd(ibv_pd*) { return 0; }
ibv_mr* ibv_reg_mr(ibv_pd*, void*, size_t, int) { return &memory; }
int ibv_dereg_mr(ibv_mr*) { return 0; }
ibv_comp_channel* ibv_create_comp_channel(ibv_context*) {
  if (pipe(ends) != 0) return nullptr;
  channel.fd = ends[0];
  return &channel;
}
int ibv_destroy_comp_channel(ibv_comp_channel*) { return close(ends[0]) | close(ends[1]); }
ibv_cq* ibv_create_cq(ibv_context*, int, void*, ibv_comp_channel*, int) {
  queue.context = &context;
  return &queue;
}
int ibv_destroy_cq(ibv_cq*) { return 0; }
ibv_qp* ibv_create_qp(ibv_pd*, ibv_qp_init_attr*) {
  pair.context = &context;
  return &pair;
}
int ibv_modify_qp(ibv_qp*, ibv_qp_attr*, int) { return 0; }
int ibv_destroy_qp(ibv_qp*) { return 0; }
int ibv_get_cq_event(ibv_comp_channel*, ibv_cq**, void**) { return -1; }
void ibv_ack_cq_events(ibv_cq*, unsigned) {}
const char* ibv_wc_status_str(ibv_wc_status) { return "stand-in"; }
}
