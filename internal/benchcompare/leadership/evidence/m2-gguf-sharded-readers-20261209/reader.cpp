#include "gguf.h"
#include <CommonCrypto/CommonDigest.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <fcntl.h>
#include <unistd.h>
#include <algorithm>
#include <array>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

using Bytes = std::vector<uint8_t>;
using Digest = std::array<uint8_t, CC_SHA256_DIGEST_LENGTH>;
static void check(bool v, const char *msg) {
    if (!v)
        throw std::runtime_error(msg);
}
static void bytes(Bytes &b, const void *p, size_t n) {
    if (n) {
        auto s = static_cast<const uint8_t *>(p);
        b.insert(b.end(), s, s + n);
    }
}
static void u32(Bytes &b, uint32_t x) {
    for (int i = 0; i < 4; i++)
        b.push_back((x >> (8 * i)) & 255);
}
static void u64(Bytes &b, uint64_t x) {
    for (int i = 0; i < 8; i++)
        b.push_back((x >> (8 * i)) & 255);
}
static void str(Bytes &b, const std::string_view s) {
    u64(b, s.size());
    bytes(b, s.data(), s.size());
}
static Digest sha(const Bytes &v) {
    check(v.size() <= UINT32_MAX, "SHA input too large");
    Digest d{};
    CC_SHA256(v.data(), static_cast<CC_LONG>(v.size()), d.data());
    return d;
}
static std::string hex(const void *p, size_t n) {
    const auto *b = static_cast<const uint8_t *>(p);
    static const char digits[] = "0123456789abcdef";
    std::string s(2 * n, '0');
    for (size_t i = 0; i < n; i++) {
        s[2 * i] = digits[b[i] >> 4];
        s[2 * i + 1] = digits[b[i] & 15];
    }
    return s;
}
static int scalarWidth(gguf_type t) {
    static const int sizes[] = {1, 1, 2, 2, 4, 4, 4, 1, 0, 0, 8, 8, 8};
    check(t >= 0 && size_t(t) < sizeof(sizes) / sizeof(sizes[0]) && sizes[t] != 0, "bad fixed-width type");
    return sizes[t];
}
struct Mapping {
    const uint8_t *base = nullptr;
    size_t length = 0;
    Mapping() = default;
    Mapping(const Mapping &) = delete;
    Mapping &operator=(const Mapping &) = delete;
    void open(const char *file) {
        int fd = ::open(file, O_RDONLY);
        check(fd >= 0, "open failed");
        struct stat st{};
        int rc = fstat(fd, &st);
        if (rc) {
            close(fd);
            throw std::runtime_error("fstat failed");
        }
        length = st.st_size;
        void *p = mmap(nullptr, length, PROT_READ, MAP_SHARED, fd, 0);
        close(fd);
        check(p != MAP_FAILED, "mmap failed");
        base = static_cast<const uint8_t *>(p);
    }
    ~Mapping() {
        if (base)
            munmap(const_cast<uint8_t *>(base), length);
    }
};
struct Tensor {
    const gguf_context *ctx;
    int64_t index;
    const uint8_t *data;
};
int main(int argc, char **argv) try {
    check(argc == 5, "pass header or mapped and three shards");
    bool mapped = std::string_view(argv[1]) == "mapped";
    check(mapped || std::string_view(argv[1]) == "header", "bad mode");
    using Clock = std::chrono::steady_clock;
    auto start = Clock::now();
    std::array<Mapping, 3> maps;
    std::vector<std::unique_ptr<gguf_context, decltype(&gguf_free)>> contexts;
    std::unordered_map<std::string_view, Tensor> tensors;
    size_t expected = 0;
    long long map_ns = 0, parse_ns = 0, index_ns = 0;
    for (int p = 0; p < 3; p++) {
        auto shard_start = Clock::now();
        if (mapped)
            maps[p].open(argv[p + 2]);
        auto after_map = Clock::now();
        auto *ctx = mapped
                        ? gguf_init_from_buffer(maps[p].base, maps[p].length, gguf_init_params{true, nullptr})
                        : gguf_init_from_file(argv[p + 2], gguf_init_params{true, nullptr});
        check(ctx != nullptr, "gguf parser failed");
        contexts.emplace_back(ctx, gguf_free);
        auto after_parse = Clock::now();
        map_ns += std::chrono::duration_cast<std::chrono::nanoseconds>(after_map - shard_start).count();
        parse_ns += std::chrono::duration_cast<std::chrono::nanoseconds>(after_parse - after_map).count();
        const size_t data_start = gguf_get_data_offset(ctx);
        int64_t total = gguf_find_key(ctx, "split.tensors.count"), count = gguf_find_key(ctx, "split.count"),
                no = gguf_find_key(ctx, "split.no");
        check(total >= 0 && count >= 0 && no >= 0, "split keys missing");
        size_t nall = gguf_get_val_i32(ctx, total);
        check(gguf_get_val_u16(ctx, no) == p && gguf_get_val_u16(ctx, count) == 3 &&
                  (p == 0 || expected == nall),
              "invalid split metadata");
        if (p == 0) {
            expected = nall;
            tensors.reserve(expected);
        }
        for (int64_t i = 0; i < gguf_get_n_tensors(ctx); i++) {
            auto name = std::string_view(gguf_get_tensor_name(ctx, i));
            const uint8_t *data = nullptr;
            if (mapped) {
                auto off = data_start + gguf_get_tensor_offset(ctx, i), n = gguf_get_tensor_size(ctx, i);
                check(off <= maps[p].length && n <= maps[p].length - off, "tensor exceeds mapped shard");
                data = maps[p].base + off;
            }
            check(tensors.emplace(name, Tensor{ctx, i, data}).second, "duplicate tensor");
        }
        index_ns += std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - after_parse).count();
    }
    check(tensors.size() == expected, "split tensor count");
    auto opened = Clock::now();
    auto *meta = contexts.front().get();
    std::vector<std::pair<std::string_view, int64_t>> keys;
    for (int64_t i = 0; i < gguf_get_n_kv(meta); i++)
        keys.emplace_back(gguf_get_key(meta, i), i);
    std::sort(keys.begin(), keys.end());
    Bytes all, tok, inv, buf;
    buf.reserve(16 << 20);
    for (auto [k, i] : keys) {
        buf.clear();
        auto typ = gguf_get_kv_type(meta, i);
        u32(buf, typ);
        if (typ == GGUF_TYPE_ARRAY) {
            auto et = gguf_get_arr_type(meta, i);
            size_t n = gguf_get_arr_n(meta, i);
            u32(buf, et);
            u64(buf, n);
            if (et == GGUF_TYPE_STRING)
                for (size_t j = 0; j < n; j++)
                    str(buf, gguf_get_arr_str(meta, i, j));
            else
                bytes(buf, gguf_get_arr_data(meta, i), n * scalarWidth(et));
        } else if (typ == GGUF_TYPE_STRING) {
            str(buf, gguf_get_val_str(meta, i));
        } else
            bytes(buf, gguf_get_val_data(meta, i), scalarWidth(typ));
        auto digest = sha(buf);
        str(all, k);
        bytes(all, digest.data(), digest.size());
        if (k.rfind("tokenizer.", 0) == 0) {
            str(tok, k);
            bytes(tok, digest.data(), digest.size());
        }
    }
    std::vector<std::string_view> names;
    names.reserve(tensors.size());
    for (auto &entry : tensors)
        names.push_back(entry.first);
    std::sort(names.begin(), names.end());
    size_t weightBytes = 0;
    for (auto name : names) {
        auto t = tensors.at(name);
        str(inv, name);
        u32(inv, gguf_get_tensor_type(t.ctx, t.index));
        const int64_t *ne = gguf_get_tensor_ne(t.ctx, t.index);
        int rank = GGML_MAX_DIMS;
        while (rank > 1 && ne[rank - 1] == 1)
            rank--;
        u32(inv, rank);
        for (int j = 0; j < rank; j++)
            u64(inv, ne[j]);
        auto n = gguf_get_tensor_size(t.ctx, t.index);
        u64(inv, n);
        weightBytes += n;
    }
    auto keyHash = sha(all), tokHash = sha(tok), invHash = sha(inv);
    auto find = [&](const char *k) {
        auto i = gguf_find_key(meta, k);
        check(i >= 0, "missing sample");
        return i;
    };
    auto it = find("tokenizer.ggml.tokens"), im = find("tokenizer.ggml.merges"),
         iy = find("tokenizer.ggml.token_type");
    auto nt = gguf_get_arr_n(meta, it), nm = gguf_get_arr_n(meta, im), ny = gguf_get_arr_n(meta, iy);
    const char *arch = gguf_get_val_str(meta, find("general.architecture"));
    uint32_t blocks = gguf_get_val_u32(meta, find("qwen4exp.block_count"));
    const char *first = gguf_get_arr_str(meta, it, 0), *mid = gguf_get_arr_str(meta, it, nt / 2),
               *last = gguf_get_arr_str(meta, it, nt - 1), *merge = gguf_get_arr_str(meta, im, nm / 2);
    auto typeMid = static_cast<const int32_t *>(gguf_get_arr_data(meta, iy))[ny / 2];
    auto end = Clock::now();
    auto ns = [](auto t) { return std::chrono::duration_cast<std::chrono::nanoseconds>(t).count(); };
    std::cout << "open_ns " << ns(opened - start) << "\nconsume_ns " << ns(end - opened)
              << "\nmetadata_sha256 " << hex(keyHash.data(), keyHash.size()) << "\ntokenizer_sha256 "
              << hex(tokHash.data(), tokHash.size()) << "\ntensors_sha256 "
              << hex(invHash.data(), invHash.size()) << "\nkeys " << keys.size() << "\ntensors "
              << names.size() << "\nweight_bytes " << weightBytes << "\narchitecture " << arch << "\nblocks "
              << blocks << "\ntokens " << nt << "\nmerges " << nm << "\ntoken_types " << ny
              << "\nfirst_token_hex " << hex(first, strlen(first)) << "\nmid_token_hex "
              << hex(mid, strlen(mid)) << "\nlast_token_hex " << hex(last, strlen(last)) << "\nmid_merge_hex "
              << hex(merge, strlen(merge)) << "\nmid_token_type " << typeMid << "\n";
    std::cout << "phase_map_ns " << map_ns << "\nphase_parse_ns " << parse_ns << "\nphase_index_ns "
              << index_ns << "\n";
    if (mapped)
        for (const char *name : {"output.weight", "per_layer_token_embd.weight"}) {
            auto t = tensors.at(name);
            size_t n = gguf_get_tensor_size(t.ctx, t.index);
            uint8_t sample[2] = {t.data[0], t.data[n - 1]};
            std::cout << "view_" << name << " " << hex(sample, 2) << "\n";
        }
    return 0;
} catch (const std::exception &e) {
    std::cerr << e.what() << "\n";
    return 2;
}
