#include "ggml.h"
#include "gguf.h"
#include <cstdio>
#include <vector>
int main(int argc, char **argv) {
    if (argc != 3)
        return 1;
    ggml_context *data = nullptr;
    auto *src = gguf_init_from_file(argv[1], {false, &data});
    if (!src || !data)
        return 2;
    auto *dst = gguf_init_empty();
    if (!dst)
        return 3;
    gguf_set_kv(dst, src);
    auto *traits = ggml_get_type_traits(GGML_TYPE_Q4_K);
    if (!traits || !traits->to_float)
        return 4;
    std::vector<std::vector<float>> values;
    const int64_t nt = gguf_get_n_tensors(src);
    values.reserve(nt);
    int q = 0;
    int64_t nvalues = 0;
    for (int64_t i = 0; i < nt; i++) {
        const char *name = gguf_get_tensor_name(src, i);
        auto *t = ggml_get_tensor(data, name);
        if (!t || !t->data)
            return 5;
        gguf_add_tensor(dst, t);
        if (t->type == GGML_TYPE_F32)
            continue;
        if (t->type != GGML_TYPE_Q4_K)
            return 6;
        int64_t n = ggml_nelements(t);
        auto &row = values.emplace_back(n);
        traits->to_float(t->data, row.data(), n);
        gguf_set_tensor_type(dst, name, GGML_TYPE_F32);
        gguf_set_tensor_data(dst, name, row.data());
        ++q;
        nvalues += n;
    }
    if (!gguf_write_to_file(dst, argv[2], false))
        return 7;
    std::printf("{\"tensors\":%lld,\"expanded\":%d,\"expanded_values\":%lld}\n", (long long)nt, q,
                (long long)nvalues);
    gguf_free(dst);
    gguf_free(src);
    ggml_free(data);
    return 0;
}
