// File of ready-to-use weights (QE_WEIGHTS_IMAGE): what the checkpoint loader puts on the GPU of each rank, stored once.
// Host code only, no CUDA: format, digests, layout, checks, writer and direct reads. The engine side is weight_load.cuh.
//
//   0        header, 4 KiB: magic, version, sizes, sections, digest of the table, digest of the header itself.
//            Written last: a file whose construction stopped has no header.
//   4096     data: COMMON (blobs both ranks hold), RANK 0, RANK 1. A blob is one tensor or one packed matrix with its parts.
//            Every blob starts on 4 KiB; gaps are zero. The data are cut in chunks of equal size, one digest per chunk.
//   table    keys (what the image was made from), values (small host data of each rank), tensors, digests of the chunks.
// All sizes and offsets are 64-bit, little-endian. Digests find accidental damage; they are no protection against forgery.
#pragma once
#include <algorithm>
#include <atomic>
#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fcntl.h>
#include <map>
#include <mutex>
#include <stdexcept>
#include <string>
#include <sys/stat.h>
#include <sys/statvfs.h>
#include <thread>
#include <unistd.h>
#include <vector>

namespace wimg {
constexpr uint32_t VERSION = 1;
constexpr uint64_t PAGE = 4096, CHUNK = 32u << 20;
constexpr char MAGIC[8] = {'E', 'X', 'A', 'C', 'T', 'A', 'W', 'I'};
struct Error : std::runtime_error { using std::runtime_error::runtime_error; };
[[noreturn]] inline void fail(const std::string& s) { throw Error(s); }
inline uint64_t up(uint64_t n, uint64_t a = PAGE) { return (n + a - 1) / a * a; }

// 128-bit digest: two XXH64 of the same bytes under different seeds. Changing one word always changes both halves.
struct Digest {
    uint64_t a = 0, b = 0;
    bool operator==(const Digest& o) const { return a == o.a && b == o.b; }
    bool operator!=(const Digest& o) const { return !(*this == o); }
    bool operator<(const Digest& o) const { return a != o.a ? a < o.a : b < o.b; }
    std::string hex() const { char s[40]; snprintf(s, sizeof s, "%016llx%016llx", (unsigned long long)a, (unsigned long long)b); return s; }
};
namespace xx {
constexpr uint64_t P1 = 0x9E3779B185EBCA87ull, P2 = 0xC2B2AE3D27D4EB4Full, P3 = 0x165667B19E3779F9ull, P4 = 0x85EBCA77C2B2AE63ull, P5 = 0x27D4EB2F165667C5ull;
inline uint64_t rot(uint64_t x, int r) { return x << r | x >> (64 - r); }
inline uint64_t get(const uint8_t* p) { uint64_t v; memcpy(&v, p, 8); return v; }
inline uint64_t round(uint64_t h, uint64_t v) { return rot(h + v * P2, 31) * P1; }
struct Lanes {
    uint64_t v[4], seed;
    explicit Lanes(uint64_t s) : v{s + P1 + P2, s + P2, s, s - P1}, seed(s) {}
    uint64_t end(const uint8_t* p, size_t left, uint64_t n) const {
        uint64_t h = seed + P5;
        if (n >= 32) {
            h = rot(v[0], 1) + rot(v[1], 7) + rot(v[2], 12) + rot(v[3], 18);
            for (uint64_t x : v) h = (h ^ round(0, x)) * P1 + P4;
        }
        h += n;
        for (; left >= 8; p += 8, left -= 8) h = rot(h ^ round(0, get(p)), 27) * P1 + P4;
        if (left >= 4) { uint32_t w; memcpy(&w, p, 4); h = rot(h ^ w * P1, 23) * P2 + P3; p += 4; left -= 4; }
        for (; left; ++p, --left) h = rot(h ^ *p * P5, 11) * P1;
        h = (h ^ h >> 33) * P2; h = (h ^ h >> 29) * P3;
        return h ^ h >> 32;
    }
};
}  // namespace xx
inline Digest digest(const void* data, size_t n) {
    const uint8_t* p = (const uint8_t*)data;
    xx::Lanes x(0), y(0x4558414354415749ull);
    size_t i = 0;
    for (; i + 32 <= n; i += 32) for (int k = 0; k < 4; ++k) { const uint64_t w = xx::get(p + i + 8 * k); x.v[k] = xx::round(x.v[k], w); y.v[k] = xx::round(y.v[k], w); }
    return {x.end(p + i, n - i, n), y.end(p + i, n - i, n)};
}
inline Digest digest(const std::string& s) { return digest(s.data(), s.size()); }

// Little-endian byte stream with checked reads.
struct Out {
    std::string s;
    void raw(const void* p, size_t n) { s.append((const char*)p, n); }
    void u32(uint32_t v) { raw(&v, 4); }
    void u64(uint64_t v) { raw(&v, 8); }
    void str(const std::string& v) { u32((uint32_t)v.size()); raw(v.data(), v.size()); }
    void dig(const Digest& d) { u64(d.a); u64(d.b); }
};
struct In {
    const std::string& s; size_t at = 0;
    void raw(void* p, size_t n) { if (n > s.size() - at) fail("table cut short"); memcpy(p, s.data() + at, n); at += n; }
    uint32_t u32() { uint32_t v; raw(&v, 4); return v; }
    uint64_t u64() { uint64_t v; raw(&v, 8); return v; }
    std::string str() { const uint32_t n = u32(); if (n > s.size() - at) fail("table cut short"); std::string v = s.substr(at, n); at += n; return v; }
    Digest dig() { Digest d; d.a = u64(); d.b = u64(); return d; }
    uint64_t count(uint64_t least) { const uint64_t n = u64(); if (n > (s.size() - at) / least) fail("table cut short"); return n; }
};

enum Kind : uint32_t { RAW, PACKED, FOUR_BIT, SIX_BIT };
// One tensor of one rank. The parts of a packed matrix follow each other in the blob, each on 4 KiB (parts()).
struct Tensor {
    std::string name; uint32_t rank = 0, kind = RAW; uint64_t off = 0, bytes = 0;  // off: from the start of the file
    int32_t base = 0, rows = 0, K = 0; uint64_t escapes = 0;
    Digest dig;  // tensor_digest() of the blob
};
struct Value { std::string name; uint32_t rank = 0; std::string bytes; };
struct Parts { uint64_t off[4] = {}, len[4] = {}, total = 0; int n = 0; void add(uint64_t b) { off[n] = total; len[n++] = b; total = up(total + b); } };
inline Parts parts(uint32_t kind, uint64_t rows, uint64_t K, uint64_t escapes) {
    Parts p; const uint64_t n = rows * K;
    if (kind == PACKED) { p.add(n); p.add(n / 2); p.add((rows + 1) * 4); p.add(escapes * 4); }
    else if (kind == FOUR_BIT) { p.add(n / 2); p.add(n / 32 * 2); }
    else if (kind == SIX_BIT) { p.add(n / 32 * 24); p.add(n / 32 * 2); }
    return p;
}
// A tensor is digested by blocks of CHUNK bytes from its own start, so that threads can share it.
inline Digest tensor_digest(const std::vector<Digest>& blocks) { return digest(blocks.data(), blocks.size() * sizeof(Digest)); }

struct Section { uint64_t off = 0, bytes = 0; };
enum { COMMON, RANK0, RANK1, SECTIONS };
struct Image {
    uint64_t chunk = CHUNK, data_end = PAGE, file_bytes = 0;
    Section section[SECTIONS];
    std::map<std::string, std::string> keys;
    std::vector<Value> values;
    std::vector<Tensor> tensors;
    std::vector<Digest> chunks;
    Digest id;  // digest of the header

    uint64_t chunk_count() const { return (data_end - PAGE + chunk - 1) / chunk; }
    uint64_t chunk_off(uint64_t i) const { return PAGE + i * chunk; }
    uint64_t chunk_len(uint64_t i) const { return std::min(chunk, data_end - chunk_off(i)); }
    // Ranks (bit 0, bit 1) that need chunk i.
    unsigned chunk_ranks(uint64_t i) const {
        const uint64_t a = chunk_off(i), b = a + chunk_len(i); unsigned m = 0;
        for (int s = 0; s < SECTIONS; ++s) if (section[s].bytes && a < section[s].off + section[s].bytes && section[s].off < b) m |= s == COMMON ? 3u : 1u << (s - 1);
        return m;
    }
    std::string table() const {
        Out o; o.u64(keys.size());
        for (const auto& k : keys) { o.str(k.first); o.str(k.second); }
        o.u64(values.size());
        for (const auto& v : values) { o.str(v.name); o.u32(v.rank); o.str(v.bytes); }
        o.u64(tensors.size());
        for (const auto& t : tensors) { o.str(t.name); o.u32(t.rank); o.u32(t.kind); o.u64(t.off); o.u64(t.bytes); o.u32(t.base); o.u32(t.rows); o.u32(t.K); o.u64(t.escapes); o.dig(t.dig); }
        o.u64(chunks.size());
        for (const auto& c : chunks) o.dig(c);
        return o.s;
    }
    // Header for this table, PAGE bytes. Sets file_bytes and id.
    std::string header(const std::string& t) {
        file_bytes = data_end + up(t.size());
        Out o; o.raw(MAGIC, 8); o.u32(VERSION); o.u32((uint32_t)PAGE); o.u64(file_bytes); o.u64(chunk); o.u64(data_end);
        for (const auto& s : section) { o.u64(s.off); o.u64(s.bytes); }
        o.u64(t.size()); o.dig(digest(t));
        id = digest(o.s); o.dig(id);
        o.s.resize(PAGE, '\0');
        return o.s;
    }
    static Image parse(const std::string& head, const std::string& t) {
        Image m; uint64_t tb; Digest td;
        m.read_header(head, tb, td);
        if (t.size() != tb) fail("table cut short");
        if (digest(t) != td) fail("the table is damaged (digest)");
        In in{t};
        for (uint64_t n = in.count(8); n; --n) { const std::string k = in.str(); m.keys[k] = in.str(); }
        for (uint64_t n = in.count(12); n; --n) { Value v; v.name = in.str(); v.rank = in.u32(); v.bytes = in.str(); m.values.push_back(v); }
        for (uint64_t n = in.count(68); n; --n) {
            Tensor x; x.name = in.str(); x.rank = in.u32(); x.kind = in.u32(); x.off = in.u64(); x.bytes = in.u64();
            x.base = (int32_t)in.u32(); x.rows = (int32_t)in.u32(); x.K = (int32_t)in.u32(); x.escapes = in.u64(); x.dig = in.dig();
            m.tensors.push_back(x);
        }
        for (uint64_t n = in.count(16); n; --n) m.chunks.push_back(in.dig());
        if (in.at != t.size()) fail("the table has extra bytes");
        m.check();
        return m;
    }
    // Table size and digest announced by a header, after every check that needs the header alone.
    void read_header(const std::string& h, uint64_t& tb, Digest& td) {
        if (h.size() != PAGE) fail("shorter than a header");
        if (h.find_first_not_of('\0') == std::string::npos) fail("no header: its construction did not finish");
        In in{h}; char mg[8]; in.raw(mg, 8);
        if (memcmp(mg, MAGIC, 8)) fail("not an image of Exacta weights");
        const uint32_t v = in.u32();
        if (v != VERSION) fail("format version " + std::to_string(v) + ", this engine reads version " + std::to_string(VERSION) + ": build the image again");
        if (in.u32() != PAGE) fail("the header is damaged (size)");
        file_bytes = in.u64(); chunk = in.u64(); data_end = in.u64();
        for (auto& s : section) { s.off = in.u64(); s.bytes = in.u64(); }
        tb = in.u64(); td = in.dig();
        const size_t end = in.at; id = in.dig();
        if (digest(h.data(), end) != id) fail("the header is damaged (digest)");
        if (!chunk || chunk % PAGE || chunk > (1u << 30) || data_end < PAGE || data_end % PAGE || tb > (1u << 30) || file_bytes != data_end + up(tb)) fail("the header announces impossible sizes");
    }
    void check() const {
        uint64_t at = PAGE;
        for (const auto& s : section) { if (s.off != at || s.bytes % PAGE || s.bytes > data_end - at) fail("sections do not follow each other"); at += s.bytes; }
        if (at != data_end) fail("sections do not cover the data");
        if (chunks.size() != chunk_count()) fail(std::to_string(chunks.size()) + " chunk digests for " + std::to_string(chunk_count()) + " chunks");
        std::map<std::pair<uint32_t, std::string>, int> seen;
        std::map<std::pair<uint32_t, uint64_t>, uint64_t> range;
        for (const auto& t : tensors) {
            if (t.rank > 1 || t.kind > SIX_BIT) fail("tensor " + t.name + ": unknown rank or kind");
            if (seen[{t.rank, t.name}]++) fail("tensor " + t.name + " twice for rank " + std::to_string(t.rank));
            const auto in = [&](const Section& s) { return t.off >= s.off && t.off - s.off <= s.bytes && t.bytes <= s.bytes - (t.off - s.off); };
            if (!t.bytes || t.off % PAGE || !(in(section[COMMON]) || in(section[RANK0 + t.rank]))) fail("tensor " + t.name + " lies outside the data of rank " + std::to_string(t.rank));
            if (t.kind != RAW && (t.rows <= 0 || t.K <= 0 || t.escapes > t.bytes / 4 || parts(t.kind, t.rows, t.K, t.escapes).total != t.bytes)) fail("tensor " + t.name + ": size and shape disagree");
            if (range.count({t.rank, t.off})) fail("tensor " + t.name + " shares its bytes with another one of the same rank");
            range[{t.rank, t.off}] = t.off + t.bytes;
        }
        uint64_t end = 0; uint32_t r = 0;
        for (const auto& x : range) {
            if (x.first.first != r) { r = x.first.first; end = 0; }
            if (x.first.second < end) fail("tensors of rank " + std::to_string(r) + " overlap");
            end = x.second;
        }
    }
};

// Places the tensors of both ranks. A blob is common when each rank holds one with the same digest and size: the k-th of
// rank 0 is paired with the k-th of rank 1, so two tensors of one rank never share their bytes (the engine tells matrices
// apart by their address). The order of the lists is kept inside each section.
inline void place(Image& m, std::vector<Tensor> list[2]) {
    using Key = std::pair<Digest, uint64_t>;
    std::map<Key, std::vector<size_t>> other;
    for (size_t i = 0; i < list[1].size(); ++i) other[{list[1][i].dig, list[1][i].bytes}].push_back(i);
    std::map<Key, size_t> used; std::vector<int> pair0(list[0].size(), -1); std::vector<bool> common1(list[1].size());
    for (size_t i = 0; i < list[0].size(); ++i) {
        const Key k{list[0][i].dig, list[0][i].bytes}; auto o = other.find(k);
        if (o == other.end()) continue;
        size_t& u = used[k];
        if (u < o->second.size()) { pair0[i] = (int)o->second[u++]; common1[pair0[i]] = true; }
    }
    uint64_t at = PAGE;
    auto put = [&](Tensor& t) { t.off = at; at += up(t.bytes); };
    auto section = [&](int s, auto f) { m.section[s].off = at; f(); m.section[s].bytes = at - m.section[s].off; };
    section(COMMON, [&] { for (size_t i = 0; i < list[0].size(); ++i) if (pair0[i] >= 0) { put(list[0][i]); list[1][pair0[i]].off = list[0][i].off; } });
    section(RANK0, [&] { for (size_t i = 0; i < list[0].size(); ++i) if (pair0[i] < 0) put(list[0][i]); });
    section(RANK1, [&] { for (size_t i = 0; i < list[1].size(); ++i) if (!common1[i]) put(list[1][i]); });
    m.data_end = at; m.tensors.clear();
    for (int r = 0; r < 2; ++r) for (auto& t : list[r]) { t.rank = r; m.tensors.push_back(t); }
}

inline std::string why(const std::string& what) { return what + ": " + strerror(errno); }
inline void pread_all(int fd, void* p, uint64_t n, uint64_t off) {
    for (char* c = (char*)p; n;) {
        const ssize_t k = pread(fd, c, n, (off_t)off);
        if (k < 0 && errno == EINTR) continue;
        if (k < 0) fail(why("read at byte " + std::to_string(off)));
        if (!k) fail("the file ends at byte " + std::to_string(off) + ", before its announced size");
        c += k; off += k; n -= k;
    }
}
inline void pwrite_all(int fd, const void* p, uint64_t n, uint64_t off) {
    for (const char* c = (const char*)p; n;) {
        const ssize_t k = pwrite(fd, c, n, (off_t)off);
        if (k < 0 && errno == EINTR) continue;
        if (k <= 0) fail(why("write at byte " + std::to_string(off)));
        c += k; off += k; n -= k;
    }
}
// Open image: header and table checked, data readable from any thread. direct: reads go past the page cache.
struct File {
    int fd = -1, plain = -1; mutable std::atomic<bool> direct{false}; std::string head, table; Image image;
    File() = default; File(const File&) = delete;
    ~File() { close_file(); }
    void open(const std::string& path) {
        const int f = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
        if (f < 0) fail(why("cannot open it"));
        struct Close { int f; ~Close() { close(f); } } guard{f};
        struct stat sb; if (fstat(f, &sb)) fail(why("stat"));
        if (!S_ISREG(sb.st_mode)) fail("not a regular file");
        if ((uint64_t)sb.st_size < PAGE) fail("cut short: " + std::to_string((long long)sb.st_size) + " bytes");
        head.resize(PAGE); pread_all(f, &head[0], PAGE, 0);
        uint64_t tb; Digest td; Image h; h.read_header(head, tb, td);
        if ((uint64_t)sb.st_size != h.file_bytes) fail("its size is " + std::to_string((long long)sb.st_size) + " bytes, the header announces " + std::to_string((unsigned long long)h.file_bytes) + ((uint64_t)sb.st_size < h.file_bytes ? " (cut short)" : ""));
        table.resize(tb); pread_all(f, &table[0], tb, h.data_end);
        image = Image::parse(head, table);
        plain = ::open(path.c_str(), O_RDONLY | O_CLOEXEC); fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC | O_DIRECT); direct = fd >= 0;
        if (plain < 0) fail(why("cannot open it"));
    }
    void close_file() { for (int* f : {&fd, &plain}) { if (*f >= 0) close(*f); *f = -1; } }  // a deleted image gives its place back at once
    // Chunk c, unchecked. Some file systems and some pinned buffers refuse direct reads: then through the page cache from there on.
    void read_raw(uint64_t c, void* buf) const {  // buf on 4 KiB, chunk_len bytes
        const uint64_t n = image.chunk_len(c), off = image.chunk_off(c);
        if (direct) {
            const ssize_t k = pread(fd, buf, n, (off_t)off);
            if (k == (ssize_t)n) return;
            if (k > 0) { pread_all(k % PAGE ? plain : fd, (char*)buf + k, n - k, off + k); return; }
            if (k < 0 && (errno == EINVAL || errno == EFAULT || errno == EOPNOTSUPP)) direct = false;
        }
        pread_all(plain, buf, n, off);
    }
    void read(uint64_t c, void* buf) const {
        read_raw(c, buf);
        if (digest(buf, image.chunk_len(c)) != image.chunks[c]) fail("chunk " + std::to_string(c) + " of " + std::to_string(image.chunk_count()) + " is damaged (digest), bytes " + std::to_string(image.chunk_off(c)) + " and up");
    }
};

// One sequential write under PATH.partial, renamed once everything is on the disk. An existing file is never replaced, and
// nothing is written when the file system would end above max_use percent (as df counts). drop() removes our own partial file.
struct Writer {
    int fd = -1; std::string path, partial; uint64_t at = PAGE;
    static void room(const std::string& path, uint64_t bytes, double max_use) {
        const size_t cut = path.rfind('/');
        const std::string dir = cut == std::string::npos ? "." : path.substr(0, cut + 1);
        struct statvfs v; if (statvfs(dir.c_str(), &v)) fail(why("cannot read the free space of " + dir));
        const double unit = (double)v.f_frsize, used = (v.f_blocks - v.f_bfree) * unit, avail = v.f_bavail * unit;
        const double after = 100.0 * (used + bytes) / (used + avail);
        if (bytes > avail || after > max_use) {
            char b[256]; snprintf(b, sizeof b, "needs %.1f GB, %.1f GB free: %s would be %.1f %% full, the limit is %.1f %%", bytes / 1e9, avail / 1e9, dir.c_str(), after, max_use);
            fail(b);
        }
    }
    void open(const std::string& p) {
        path = p; struct stat sb;
        if (!lstat(p.c_str(), &sb)) fail(p + " already exists: nothing is replaced");
        const std::string name = p + ".partial";
        fd = ::open(name.c_str(), O_WRONLY | O_CREAT | O_EXCL | O_CLOEXEC | O_DIRECT, 0644);
        if (fd < 0 && errno == EINVAL) fd = ::open(name.c_str(), O_WRONLY | O_CREAT | O_EXCL | O_CLOEXEC, 0644);
        if (fd < 0) fail(why("cannot create " + name));
        partial = name;
    }
    // Takes the whole place now: another writer (a backup) cannot use it up meanwhile.
    void reserve(uint64_t bytes) { if (fallocate(fd, 0, 0, bytes) && errno != EOPNOTSUPP && errno != ENOSYS) fail(why("cannot reserve the space")); }
    void append(const void* p, uint64_t n) { pwrite_all(fd, p, n, at); at += n; }  // p and n on 4 KiB
    // `page` is a buffer on 4 KiB that holds the table and the header, whole pages.
    void commit(const void* table, uint64_t table_bytes, const void* header) {
        append(table, table_bytes);
        if (fdatasync(fd)) fail(why("sync"));
        pwrite_all(fd, header, PAGE, 0);
        if (fsync(fd)) fail(why("sync"));
        close(fd); fd = -1;
        if (link(partial.c_str(), path.c_str())) fail(why("cannot name the image " + path));  // link, not rename: never over another file
        unlink(partial.c_str()); partial.clear();
        const size_t cut = path.rfind('/'); const int d = ::open(cut == std::string::npos ? "." : path.substr(0, cut + 1).c_str(), O_RDONLY | O_DIRECTORY);
        if (d >= 0) { fsync(d); close(d); }
    }
    void drop() { if (fd >= 0) close(fd); fd = -1; if (!partial.empty()) unlink(partial.c_str()); partial.clear(); }
};
// Whole contents of the files, read once when an image is built, and later only if source_stamp() has changed.
inline std::string source_contents(const std::string& dir, std::vector<std::string> files, int threads) {
    std::sort(files.begin(), files.end());
    struct Part { size_t file; uint64_t off, n; Digest d; };
    std::vector<Part> todo; std::vector<int> fd(files.size(), -1); uint64_t total = 0; Out o;
    struct Close { std::vector<int>& f; ~Close() { for (int x : f) if (x >= 0) close(x); } } guard{fd};
    for (size_t i = 0; i < files.size(); ++i) {
        fd[i] = ::open((dir + "/" + files[i]).c_str(), O_RDONLY | O_CLOEXEC); struct stat sb;
        if (fd[i] < 0 || fstat(fd[i], &sb)) fail(why("cannot open " + files[i]));
        o.str(files[i]); o.u64(sb.st_size); total += sb.st_size;
        for (uint64_t at = 0; at < (uint64_t)sb.st_size; at += CHUNK) todo.push_back({i, at, std::min<uint64_t>(CHUNK, sb.st_size - at), {}});
    }
    std::atomic<size_t> next{0}; std::string bad; std::mutex mu;
    auto work = [&] {
        try { std::string b(CHUNK, '\0'); for (size_t k; (k = next++) < todo.size();) { Part& p = todo[k]; pread_all(fd[p.file], &b[0], p.n, p.off); p.d = digest(b.data(), p.n); } }
        catch (const std::exception& e) { std::lock_guard<std::mutex> l(mu); bad = e.what(); next = todo.size(); }
    };
    std::vector<std::thread> t; for (int i = 1; i < threads; ++i) t.emplace_back(work);
    work(); for (auto& x : t) x.join();
    if (!bad.empty()) fail("checkpoint: " + bad);
    for (const auto& p : todo) o.dig(p.d);
    return std::to_string(files.size()) + " files, " + std::to_string(total) + " bytes, " + digest(o.s).hex();
}
// Name, size, date of the last change, tensor list and 64 blocks of 4 KiB of every file: enough to see at each start that the files
// are still those of the image, without reading 142 GB.
inline std::string source_stamp(const std::string& dir, std::vector<std::string> files) {
    std::sort(files.begin(), files.end());
    Out o; std::string b;
    for (const auto& f : files) {
        const int fd = ::open((f[0] == '/' ? f : dir + "/" + f).c_str(), O_RDONLY | O_CLOEXEC);
        if (fd < 0) fail(why("cannot open " + f));
        struct Close { int f; ~Close() { close(f); } } guard{fd};
        struct stat sb; if (fstat(fd, &sb)) fail(why("stat " + f));
        const uint64_t n = sb.st_size;
        o.str(f.substr(f.rfind('/') + 1)); o.u64(n); o.u64(sb.st_mtim.tv_sec); o.u64(sb.st_mtim.tv_nsec);
        uint64_t head = 0; if (n >= 8) pread_all(fd, &head, 8, 0);
        const bool weights = f.size() > 12 && f.substr(f.size() - 12) == ".safetensors";
        const uint64_t whole = std::min(n, weights ? 8 + std::min<uint64_t>(head, 256u << 20) : 1u << 20);
        b.resize(whole); if (whole) pread_all(fd, &b[0], whole, 0);
        o.dig(digest(b));
        if (n > whole) for (int k = 0; k < 64; ++k) {
            const uint64_t left = n - whole, len = std::min<uint64_t>(PAGE, left), at = whole + (uint64_t)((left - len) * (k / 63.0));
            b.resize(len); pread_all(fd, &b[0], len, at); o.dig(digest(b));
        }
    }
    return digest(o.s).hex();
}
}  // namespace wimg
