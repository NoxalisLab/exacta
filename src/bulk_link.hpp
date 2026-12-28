// Bulk transfer of image chunks from rank 0 to rank 1 (or back, when the image is built). Not the exchange of the decode steps:
// rdma.cuh is untouched. One lane per thread; a lane carries whole chunks, so an RDMA lane can later post its own buffers
// (attach) and complete a chunk with one write. TcpLane is the first implementation.
#pragma once
#include "weight_image.hpp"
#include <arpa/inet.h>
#include <memory>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <sys/random.h>
#include <sys/socket.h>
#include <sys/time.h>

namespace bulk {
constexpr uint64_t END = ~0ull;  // index of the frame that closes a lane
constexpr uint64_t ALIVE = END - 1;  // no chunk: the sender works on something the receiver does not need (its own section of the file)
struct Frame { uint64_t index = END, bytes = 0; wimg::Digest dig; };
struct Lane {
    virtual ~Lane() = default;
    virtual void attach(void* /*buffer*/, size_t /*bytes*/) {}         // called once per buffer, before any chunk
    virtual void put(const Frame& f, const void* data) = 0;            // returns when the buffer can be reused; throws wimg::Error
    virtual Frame get(void* buffer, size_t capacity) = 0;              // one chunk, or the END frame; throws wimg::Error
};
inline int stall_s = 120;  // no byte for that long: the peer or the link is gone. Changed by tests only, before the lanes are made
struct TcpLane : Lane {
    int fd;
    explicit TcpLane(int f) : fd(f) {
        int one = 1; setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof one);
        timeval t{stall_s, 0}; setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &t, sizeof t); setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &t, sizeof t);
    }
    ~TcpLane() override { close(fd); }
    static void stop(const char* what, ssize_t k) {
        wimg::fail(std::string(what) + (k == 0 ? "the other rank closed the transfer" : errno == EAGAIN || errno == EWOULDBLOCK ? "nothing moved for " + std::to_string(stall_s) + " s" : strerror(errno)));
    }
    void out(const void* p, size_t n) {
        for (const char* c = (const char*)p; n;) { const ssize_t k = ::send(fd, c, n, MSG_NOSIGNAL); if (k < 0 && errno == EINTR) continue; if (k <= 0) stop("sending weights: ", k < 0 ? -1 : 0); c += k; n -= k; }
    }
    void in(void* p, size_t n) {
        for (char* c = (char*)p; n;) { const ssize_t k = ::recv(fd, c, n, MSG_WAITALL); if (k < 0 && errno == EINTR) continue; if (k <= 0) stop("receiving weights: ", k); c += k; n -= k; }
    }
    void put(const Frame& f, const void* data) override { out(&f, sizeof f); if (f.bytes) out(data, f.bytes); }
    Frame get(void* buffer, size_t capacity) override {
        Frame f; in(&f, sizeof f);
        if (f.bytes > capacity) wimg::fail("a chunk of " + std::to_string(f.bytes) + " bytes announced, " + std::to_string(capacity) + " expected at most");
        if (f.bytes) in(buffer, f.bytes);
        return f;
    }
};
using Lanes = std::vector<std::unique_ptr<Lane>>;
// Both ranks: n lanes between the two ends of the control connection. Rank 0 listens on the address that connection uses and
// tells its port and a random word over it; a connection without that word is dropped.
inline Lanes tcp_lanes(int n, int rank, int ctrl, void (*tell)(int, const std::string&), void (*hear)(int, void*, size_t)) {
    struct Hello { uint64_t word = 0; uint32_t port = 0, lane = 0; } h;
    Lanes lanes(n); sockaddr_in a{}; socklen_t len = sizeof a;
    if (rank == 0) {
        if (getsockname(ctrl, (sockaddr*)&a, &len)) wimg::fail(wimg::why("address of the control connection"));
        a.sin_port = 0;
        const int ls = socket(AF_INET, SOCK_STREAM | SOCK_CLOEXEC, 0);
        struct Close { int f; ~Close() { close(f); } } guard{ls};
        if (ls < 0 || bind(ls, (sockaddr*)&a, sizeof a) || listen(ls, n) || getsockname(ls, (sockaddr*)&a, &len)) wimg::fail(wimg::why("cannot listen for the transfer"));
        if (getrandom(&h.word, sizeof h.word, 0) != sizeof h.word) wimg::fail("no random bytes");
        h.port = ntohs(a.sin_port);
        tell(ctrl, std::string((const char*)&h, sizeof h));
        for (int left = n; left;) {
            pollfd p{ls, POLLIN, 0};
            if (poll(&p, 1, 30000) <= 0) wimg::fail("the other rank did not connect for the transfer within 30 s");
            const int c = accept4(ls, nullptr, nullptr, SOCK_CLOEXEC);
            if (c < 0) continue;
            timeval t{5, 0}; setsockopt(c, SOL_SOCKET, SO_RCVTIMEO, &t, sizeof t);
            Hello g;
            if (recv(c, &g, sizeof g, MSG_WAITALL) != (ssize_t)sizeof g || g.word != h.word || g.lane >= (uint32_t)n || lanes[g.lane]) { close(c); continue; }
            lanes[g.lane].reset(new TcpLane(c)); --left;
        }
        return lanes;
    }
    hear(ctrl, &h, sizeof h);
    if (getpeername(ctrl, (sockaddr*)&a, &len)) wimg::fail(wimg::why("address of the control connection"));
    a.sin_port = htons((uint16_t)h.port);
    for (int i = 0; i < n; ++i) {
        const int c = socket(AF_INET, SOCK_STREAM | SOCK_CLOEXEC, 0);
        if (c < 0 || connect(c, (sockaddr*)&a, sizeof a)) { const std::string w = wimg::why("cannot connect for the transfer, port " + std::to_string(h.port)); if (c >= 0) close(c); wimg::fail(w); }
        std::unique_ptr<TcpLane> l(new TcpLane(c));
        h.lane = i; l->out(&h, sizeof h);
        lanes[i] = std::move(l);
    }
    return lanes;
}
}  // namespace bulk
