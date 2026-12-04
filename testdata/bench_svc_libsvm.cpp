// Standalone worker for bench_svc_working_sets.py and the public LIBSVM C API.
#include "svm.h"
#ifdef _OPENMP
#include <omp.h>
#endif

#include <algorithm>
#include <bit>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace fs = std::filesystem;
using Clock = std::chrono::steady_clock;
using Row = std::vector<svm_node>;

std::vector<double> read_values(std::istream &input, int count) {
    std::vector<double> values(count);
    input.read(reinterpret_cast<char *>(values.data()), sizeof(double) * values.size());
    return values;
}

std::vector<Row> read_rows(std::istream &input, int count, int width) {
    std::vector<Row> rows(count);
    for (auto &row : rows) {
        auto dense = read_values(input, width);
        for (int j = 0; j < width; ++j) {
            if (dense[j] != 0.0) row.push_back({j + 1, dense[j]});
        }
        row.push_back({-1, 0.0});
    }
    return rows;
}

void destroy_model(svm_model *model) { svm_free_and_destroy_model(&model); }
using Model = std::unique_ptr<svm_model, decltype(&destroy_model)>;

void write_array(std::ostream &out, const std::vector<double> &values) {
    out << '[';
    for (std::size_t i = 0; i < values.size(); ++i) {
        if (i) out << ',';
        out << values[i];
    }
    out << ']';
}

std::vector<double> decision_values(const svm_model *model, const std::vector<Row> &rows, int sign) {
    std::vector<double> values(rows.size());
    for (std::size_t i = 0; i < rows.size(); ++i) {
        svm_predict_values(model, rows[i].data(), &values[i]);
        values[i] *= sign;
    }
    return values;
}

void compare_case(const fs::path &data, const fs::path &output, std::ostream &times,
                  const std::string &name, int n, int d, int queries, int kernel,
                  double c, double gamma) {
    std::ifstream input(data / (name + ".bin"), std::ios::binary);
    input.exceptions(std::ios::badbit | std::ios::failbit);
    auto train = read_rows(input, n, d);
    auto labels = read_values(input, n);
    auto held = read_rows(input, queries, d);
    std::vector<svm_node *> pointers;
    pointers.reserve(n);
    for (auto &row : train) pointers.push_back(row.data());
    svm_problem problem{n, labels.data(), pointers.data()};
    svm_parameter param{};
    param.svm_type = C_SVC;
    param.kernel_type = kernel;
    param.C = c;
    param.gamma = gamma;
    param.coef0 = 0;
    param.degree = 3;
    param.eps = 0.001;
    param.cache_size = 200;
    param.shrinking = 1;
    if (const char *error = svm_check_parameter(&problem, &param)) throw std::runtime_error(error);

    Model model{svm_train(&problem, &param), destroy_model};
    auto batch = [&](int repetitions) {
        auto begin = Clock::now();
        for (int i = 0; i < repetitions; ++i) model.reset(svm_train(&problem, &param));
        return std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - begin).count();
    };
    int repetitions = 1;
    auto elapsed = batch(repetitions);
    while (elapsed < 25'000'000) {
        repetitions *= 2;
        elapsed = batch(repetitions);
    }
    repetitions = std::max(1, static_cast<int>(35'000'000.0 * repetitions / elapsed));
    for (int sample = 1; sample <= 3; ++sample) {
        auto ns = batch(repetitions) / repetitions;
        times << name << ',' << sample << ',' << ns << ",,\n";
    }

    // LIBSVM reports the decision for its first label; the shared convention
    // uses positive scores for +1. Support indices are one-based training rows.
    int order[2];
    if (svm_get_nr_class(model.get()) != 2) throw std::runtime_error("expected a binary model");
    svm_get_labels(model.get(), order);
    int sign = order[0];
    if ((sign != -1 && sign != 1) || order[1] != -sign) throw std::runtime_error("invalid labels");
    std::vector<double> alpha(n, 0.0);
    for (int i = 0; i < model->l; ++i) {
        alpha.at(model->sv_indices[i] - 1) = std::abs(model->sv_coef[0][i]);
    }
    std::ofstream out(output / (name + ".json"));
    out.exceptions(std::ios::badbit | std::ios::failbit);
    out << std::setprecision(std::numeric_limits<double>::max_digits10);
    out << "{\"Steps\":null,\"Intercept\":" << -sign * model->rho[0] << ",\"Alpha\":";
    write_array(out, alpha);
    out << ",\"Training\":";
    write_array(out, decision_values(model.get(), train, sign));
    out << ",\"HeldOut\":";
    write_array(out, decision_values(model.get(), held, sign));
    out << "}\n";
}

int main(int argc, char **argv) {
    static_assert(std::endian::native == std::endian::little && sizeof(double) == 8);
    if (argc != 4) return 2;
    try {
        int threads = 1;
#ifdef _OPENMP
#pragma omp parallel
        {
#pragma omp single
            threads = omp_get_num_threads();
        }
#endif
        if (threads != std::stoi(argv[3])) throw std::runtime_error("unexpected native worker count");
        svm_set_print_string_function([](const char *) {});
        fs::path data(argv[1]), output(argv[2]);
        std::ifstream manifest(data / "manifest.tsv");
        std::ofstream times(output / "timing.csv");
        times.exceptions(std::ios::badbit | std::ios::failbit);
        if (!manifest) throw std::runtime_error("cannot open fixture manifest");
        std::string name;
        int n, d, queries, kernel;
        double c, gamma;
        while (manifest >> name >> n >> d >> queries >> kernel >> c >> gamma) {
            if (n <= 0 || d <= 0 || queries <= 0) throw std::runtime_error("invalid fixture shape");
            compare_case(data, output, times, name, n, d, queries, kernel, c, gamma);
        }
        if (!manifest.eof()) throw std::runtime_error("invalid fixture manifest");
    } catch (const std::exception &error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
