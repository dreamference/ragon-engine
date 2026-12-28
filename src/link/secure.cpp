#include "link/secure.hpp"

#include <openssl/err.h>
#include <openssl/evp.h>
#include <openssl/ssl.h>
#include <openssl/x509.h>

#include <cstdio>
#include <cstring>
#include <fstream>
#include <memory>
#include <sstream>
#include <stdexcept>

namespace ragon::link {
namespace {

std::string slurp(const std::string& path) {
  std::ifstream f(path, std::ios::binary);
  if (!f) throw std::runtime_error("cannot read " + path);
  std::stringstream ss;
  ss << f.rdbuf();
  return ss.str();
}

std::vector<uint8_t> base64(const std::string& text) {
  static const std::string alphabet = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
  std::vector<uint8_t> out;
  uint32_t acc = 0;
  int bits = 0;
  for (char c : text) {
    if (c == '=' || c == '\n' || c == '\r' || c == ' ') continue;
    size_t v = alphabet.find(c);
    if (v == std::string::npos) throw std::runtime_error("not base64");
    acc = (acc << 6) | uint32_t(v);
    bits += 6;
    if (bits >= 8) {
      bits -= 8;
      out.push_back(uint8_t(acc >> bits));
    }
  }
  return out;
}

// SSH wire strings: a u32 big-endian length, then the bytes.
struct Reader {
  const std::vector<uint8_t>& b;
  size_t at = 0;
  uint32_t u32() {
    if (at + 4 > b.size()) throw std::runtime_error("truncated key");
    uint32_t v = (uint32_t(b[at]) << 24) | (uint32_t(b[at + 1]) << 16) | (uint32_t(b[at + 2]) << 8) | b[at + 3];
    at += 4;
    return v;
  }
  std::string str() {
    uint32_t n = u32();
    if (n > b.size() - at) throw std::runtime_error("truncated key");
    std::string s(reinterpret_cast<const char*>(b.data() + at), n);
    at += n;
    return s;
  }
};

Ed25519Key key_bytes(const std::string& s, const char* what) {
  if (s.size() != 32) throw std::runtime_error(std::string(what) + " is not 32 bytes");
  Ed25519Key k;
  std::memcpy(k.data(), s.data(), 32);
  return k;
}

int verify_pinned(X509_STORE_CTX* store, void* arg) {
  // The whole verdict is the pin: the certificate is self-signed and the handshake already proved its key.
  auto* tls = static_cast<Tls*>(arg);
  X509* leaf = X509_STORE_CTX_get0_cert(store);
  EVP_PKEY* pub = leaf ? X509_get0_pubkey(leaf) : nullptr;
  uint8_t raw[32];
  size_t n = sizeof(raw);
  if (pub && EVP_PKEY_get_id(pub) == EVP_PKEY_ED25519 && EVP_PKEY_get_raw_public_key(pub, raw, &n) == 1 &&
      tls->pinned(raw, n)) {
    return 1;
  }
  X509_STORE_CTX_set_error(store, X509_V_ERR_CERT_REJECTED);
  return 0;
}

}  // namespace

std::string tls_error() {
  std::string out;
  while (unsigned long e = ERR_get_error()) {
    char buf[256];
    ERR_error_string_n(e, buf, sizeof(buf));
    if (!out.empty()) out += "; ";
    out += buf;
  }
  return out.empty() ? "no OpenSSL error" : out;
}

OwnKey parse_own_key(const std::string& text) {
  const std::string begin = "-----BEGIN OPENSSH PRIVATE KEY-----";
  const std::string end = "-----END OPENSSH PRIVATE KEY-----";
  size_t b = text.find(begin), e = text.find(end);
  if (b == std::string::npos || e == std::string::npos || e < b) throw std::runtime_error("not an OpenSSH private key");
  std::vector<uint8_t> blob = base64(text.substr(b + begin.size(), e - b - begin.size()));
  const char magic[] = "openssh-key-v1";
  if (blob.size() < sizeof(magic) || std::memcmp(blob.data(), magic, sizeof(magic)) != 0) {
    throw std::runtime_error("not an openssh-key-v1 key");
  }
  Reader r{blob, sizeof(magic)};
  std::string cipher = r.str(), kdf = r.str();
  r.str();  // kdf options
  if (cipher != "none" || kdf != "none") throw std::runtime_error("the key is passphrase-protected");
  if (r.u32() != 1) throw std::runtime_error("the file holds more than one key");
  std::vector<uint8_t> pub_blob;
  {
    std::string s = r.str();
    pub_blob.assign(s.begin(), s.end());
  }
  std::string priv = r.str();
  std::vector<uint8_t> pb(priv.begin(), priv.end());
  Reader p{pb};
  if (p.u32() != p.u32()) throw std::runtime_error("the key's check words differ");
  if (p.str() != "ssh-ed25519") throw std::runtime_error("not an Ed25519 key");
  OwnKey k;
  k.pub = key_bytes(p.str(), "the public key");
  std::string sk = p.str();  // seed || public key
  if (sk.size() != 64 || std::memcmp(sk.data() + 32, k.pub.data(), 32) != 0) {
    throw std::runtime_error("the private key does not hold its public key");
  }
  std::memcpy(k.seed.data(), sk.data(), 32);
  return k;
}

OwnKey key_from_seed(const Ed25519Key& seed) {
  OwnKey k;
  k.seed = seed;
  EVP_PKEY* pk = EVP_PKEY_new_raw_private_key(EVP_PKEY_ED25519, nullptr, seed.data(), seed.size());
  size_t n = k.pub.size();
  bool ok = pk && EVP_PKEY_get_raw_public_key(pk, k.pub.data(), &n) == 1;
  EVP_PKEY_free(pk);
  if (!ok) throw std::runtime_error("Ed25519 key from seed: " + tls_error());
  return k;
}

OwnKey load_own_key(const std::string& path) {
  try {
    return parse_own_key(slurp(path));
  } catch (const std::exception& e) {
    throw std::runtime_error(path + ": " + e.what());
  }
}

std::vector<Ed25519Key> parse_pinned_keys(const std::string& text) {
  std::vector<Ed25519Key> keys;
  std::istringstream lines(text);
  std::string line;
  while (std::getline(lines, line)) {
    std::istringstream words(line);
    std::string type, b64;
    if (!(words >> type >> b64) || type != "ssh-ed25519") continue;
    std::vector<uint8_t> blob = base64(b64);
    Reader r{blob};
    if (r.str() != "ssh-ed25519") throw std::runtime_error("a pinned key's type field is not ssh-ed25519");
    keys.push_back(key_bytes(r.str(), "a pinned key"));
  }
  if (keys.empty()) throw std::runtime_error("no ssh-ed25519 key to pin");
  return keys;
}

std::vector<Ed25519Key> load_pinned_keys(const std::string& path) {
  try {
    return parse_pinned_keys(slurp(path));
  } catch (const std::exception& e) {
    throw std::runtime_error(path + ": " + e.what());
  }
}

std::string fingerprint(const Ed25519Key& pub) {
  char buf[17];
  for (int i = 0; i < 8; ++i) std::snprintf(buf + 2 * i, 3, "%02x", pub[i]);
  return buf;
}

Tls::Tls(const OwnKey& key, std::vector<Ed25519Key> pinned, bool server) : server_(server), pinned_(std::move(pinned)) {
  ctx_ = SSL_CTX_new(server ? TLS_server_method() : TLS_client_method());
  EVP_PKEY* pk = EVP_PKEY_new_raw_private_key(EVP_PKEY_ED25519, nullptr, key.seed.data(), key.seed.size());
  X509* cert = X509_new();
  bool ok = ctx_ && pk && cert;
  if (ok) {
    // A self-signed certificate for the key; validity is irrelevant to the pin, so it spans 100 years.
    X509_set_version(cert, 2);
    ASN1_INTEGER_set(X509_get_serialNumber(cert), 1);
    X509_gmtime_adj(X509_getm_notBefore(cert), -86400);
    X509_time_adj_ex(X509_getm_notAfter(cert), 100 * 365, 0, nullptr);
    std::unique_ptr<X509_NAME, decltype(&X509_NAME_free)> name(X509_NAME_new(), X509_NAME_free);
    ok = name && X509_NAME_add_entry_by_txt(name.get(), "CN", MBSTRING_ASC,
                                             reinterpret_cast<const unsigned char*>("ragon-stage"), -1, -1, 0) == 1 &&
         X509_set_subject_name(cert, name.get()) == 1 && X509_set_issuer_name(cert, name.get()) == 1 &&
         X509_set_pubkey(cert, pk) == 1 && X509_sign(cert, pk, nullptr) > 0 &&
         SSL_CTX_set_min_proto_version(ctx_, TLS1_3_VERSION) == 1 &&
         SSL_CTX_set_max_proto_version(ctx_, TLS1_3_VERSION) == 1 &&
         SSL_CTX_set_ciphersuites(ctx_, "TLS_AES_256_GCM_SHA384:TLS_CHACHA20_POLY1305_SHA256") == 1 &&
         SSL_CTX_use_certificate(ctx_, cert) == 1 && SSL_CTX_use_PrivateKey(ctx_, pk) == 1 &&
         SSL_CTX_check_private_key(ctx_) == 1;
  }
  X509_free(cert);
  EVP_PKEY_free(pk);
  if (!ok) {
    std::string why = tls_error();
    SSL_CTX_free(ctx_);
    throw std::runtime_error("TLS setup failed: " + why);
  }
  // No resumption: every connection proves its key again.
  SSL_CTX_set_session_cache_mode(ctx_, SSL_SESS_CACHE_OFF);
  SSL_CTX_set_num_tickets(ctx_, 0);
  SSL_CTX_set_verify(ctx_, SSL_VERIFY_PEER | SSL_VERIFY_FAIL_IF_NO_PEER_CERT, nullptr);
  SSL_CTX_set_cert_verify_callback(ctx_, verify_pinned, this);
  SSL_CTX_set_mode(ctx_, SSL_MODE_ENABLE_PARTIAL_WRITE | SSL_MODE_ACCEPT_MOVING_WRITE_BUFFER);
}

Tls::~Tls() { SSL_CTX_free(ctx_); }

bool Tls::pinned(const uint8_t* pub, size_t n) const {
  if (n != 32) return false;
  for (const Ed25519Key& k : pinned_) {
    if (std::memcmp(k.data(), pub, 32) == 0) return true;
  }
  return false;
}

SSL* Tls::session(int fd, std::string* why) {
  ERR_clear_error();
  std::unique_ptr<SSL, decltype(&SSL_free)> owner(SSL_new(ctx_), SSL_free);
  if (!owner || SSL_set_fd(owner.get(), fd) != 1) {
    *why = "SSL_new: " + tls_error();
    return nullptr;
  }
  return owner.release();
}

std::string Tls::refusal(SSL* ssl) {
  return SSL_get_verify_result(ssl) == X509_V_ERR_CERT_REJECTED ? "the peer's key is not pinned"
                                                                : "TLS handshake: " + tls_error();
}

SSL* Tls::handshake(int fd, std::string* why) {
  std::unique_ptr<SSL, decltype(&SSL_free)> owner(session(fd, why), SSL_free);
  SSL* ssl = owner.get();
  if (!ssl) return nullptr;
  if ((server_ ? SSL_accept(ssl) : SSL_connect(ssl)) != 1) {
    *why = refusal(ssl);
    return nullptr;
  }
  return owner.release();
}

Ed25519Key peer_key(SSL* ssl) {
  Ed25519Key k{};
  X509* cert = SSL_get0_peer_certificate(ssl);
  EVP_PKEY* pub = cert ? X509_get0_pubkey(cert) : nullptr;
  size_t n = k.size();
  if (pub) EVP_PKEY_get_raw_public_key(pub, k.data(), &n);
  return k;
}

}  // namespace ragon::link
