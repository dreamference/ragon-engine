// The certificate a stage shows its peer is valid now and for 100 years, read as the peer reads it, over loopback. Windows
// counts seconds in 32 bits: there 100 years once became -1,141,367,296 seconds, and the certificate had expired 36 years
// before it was made (dreamference/ragon-tracker#347). The link itself judges the key alone, so only this test looks.
#include <openssl/ssl.h>
#include <openssl/x509.h>

#include <cstdio>
#include <memory>
#include <string>
#include <thread>

#include "link/secure.hpp"
#include "link/socket.hpp"

using namespace ragon::link;
namespace {
int failures = 0;
void expect(bool ok, const std::string& what) {
  if (ok) return;
  std::printf("FAILED: %s\n", what.c_str());
  ++failures;
}

struct Socket {
  net::Socket fd = net::invalid;
  ~Socket() {
    if (fd != net::invalid) net::close(fd);
  }
};
using Session = std::unique_ptr<SSL, decltype(&SSL_free)>;

void check_certificate(SSL* ssl, const std::string& whose) {
  const X509* cert = ssl ? SSL_get0_peer_certificate(ssl) : nullptr;
  if (!cert) return expect(false, whose + " certificate did not arrive");
  // OpenSSL counts whole days and the seconds of the rest, both negative for a time that has passed.
  int days = 0, seconds = 0;
  expect(ASN1_TIME_diff(&days, &seconds, nullptr, X509_get0_notAfter(cert)) == 1, whose + " expiry is unreadable");
  std::printf("%s certificate expires in %d days and %d seconds\n", whose.c_str(), days, seconds);
  // Made a moment ago, for 36,500 days.
  expect(days == 36500 || (days == 36499 && seconds > 0), whose + " certificate is not valid for 100 years");
  expect(ASN1_TIME_diff(&days, &seconds, nullptr, X509_get0_notBefore(cert)) == 1, whose + " start is unreadable");
  expect(days == -1, whose + " certificate is not valid since yesterday");
}
}  // namespace

int main() {
  net::start();
  Ed25519Key a{}, b{};
  a[0] = 1;
  b[0] = 2;
  const OwnKey front = key_from_seed(a), back = key_from_seed(b);
  Socket listener{net::open(AF_INET, SOCK_STREAM, 0)}, dialed{net::open(AF_INET, SOCK_STREAM, 0)}, accepted;
  sockaddr_in at{};
  at.sin_family = AF_INET;
  at.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
  net::Length size = sizeof(at);
  auto* address = reinterpret_cast<sockaddr*>(&at);
  if (bind(listener.fd, address, size) != 0 || listen(listener.fd, 1) != 0 ||
      getsockname(listener.fd, address, &size) != 0 || connect(dialed.fd, address, size) != 0 ||
      (accepted.fd = net::accept(listener.fd)) == net::invalid) {
    std::printf("FAILED: no loopback connection: %s\n", net::message().c_str());
    return 1;
  }
  for (const net::Socket fd : {dialed.fd, accepted.fd}) net::timeouts(fd, std::chrono::seconds(10));
  Tls server(back, {front.pub}, true), client(front, {back.pub}, false);
  std::string server_why, client_why;
  Session served(nullptr, SSL_free);
  std::thread other([&] { served.reset(server.handshake(static_cast<int>(accepted.fd), &server_why)); });
  const Session called(client.handshake(static_cast<int>(dialed.fd), &client_why), SSL_free);
  other.join();
  expect(served != nullptr, "the back's handshake: " + server_why);
  expect(called != nullptr, "the front's handshake: " + client_why);
  check_certificate(called.get(), "the back's");
  check_certificate(served.get(), "the front's");
  if (failures) return 1;
  std::printf("the link's certificates are valid now and for 100 years\n");
  return 0;
}
