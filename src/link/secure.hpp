// The stage link's encryption (docs/stage-link.md section 1): mutual TLS 1.3 where each side proves the Ed25519 key
// of the node pairing and accepts only the peers' pinned public keys. There is no plain-text mode.
#pragma once

#include <array>
#include <cstdint>
#include <string>
#include <vector>

typedef struct ssl_ctx_st SSL_CTX;
typedef struct ssl_st SSL;

namespace ragon::link {

using Ed25519Key = std::array<uint8_t, 32>;

// The seed and public key of an unencrypted OpenSSH Ed25519 private key file ("openssh-key-v1", as ssh-keygen -N ""
// writes the pairing key). Throws std::runtime_error naming what is wrong.
struct OwnKey {
  Ed25519Key seed{};
  Ed25519Key pub{};
};
OwnKey load_own_key(const std::string& path);
OwnKey key_from_seed(const Ed25519Key& seed);
OwnKey parse_own_key(const std::string& text);

// Every "ssh-ed25519 <base64> [comment]" line of a pinned-keys file; other lines (comments, other key types) are
// skipped. Throws when a file names no Ed25519 key, since a link that trusts nobody can never come up.
std::vector<Ed25519Key> load_pinned_keys(const std::string& path);
std::vector<Ed25519Key> parse_pinned_keys(const std::string& text);

std::string fingerprint(const Ed25519Key& pub);  // first 8 bytes in hex, for logs

// One side's TLS context: its certificate is made in memory from the key; the peer's certificate is accepted only
// when its public key is pinned.
class Tls {
 public:
  Tls(const OwnKey& key, std::vector<Ed25519Key> pinned, bool server);
  ~Tls();
  Tls(const Tls&) = delete;
  Tls& operator=(const Tls&) = delete;

  // A blocking handshake on a connected socket (its timeouts bound the wait). Returns the SSL on success, else
  // nullptr with the reason in *why.
  SSL* handshake(int fd, std::string* why);
  // The two halves of it, for a caller that waits on many sockets: a session on a nonblocking one, for SSL_accept until
  // that is done, and why it failed. nullptr as above.
  SSL* session(int fd, std::string* why);
  static std::string refusal(SSL* ssl);
  bool pinned(const uint8_t* pub, size_t n) const;

 private:
  SSL_CTX* ctx_ = nullptr;
  bool server_;
  std::vector<Ed25519Key> pinned_;
};

// The peer's Ed25519 public key of an established connection.
Ed25519Key peer_key(SSL* ssl);
// The last OpenSSL error in words (and the queue cleared).
std::string tls_error();

}  // namespace ragon::link
