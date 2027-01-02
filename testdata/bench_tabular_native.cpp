// Compiled indexed control for bench_tabular.py. Read the initial
// table and write rewards, final table and per-episode nanoseconds.
// All values are native-endian float64, on the same host as the driver.
#include <algorithm>
#include <array>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <vector>

using Clock = std::chrono::steady_clock;

template<bool sarsa>
double episode(double* q, int n, int k) {
    int state = n / 3;
    auto greedy = [=](int s) {
        const double* row = q + s * k;
        return int(std::max_element(row, row + k) - row);
    };
    int action = greedy(state);
    double total = 0;
    for (int step = 0; step < 256; ++step) {
        int next = (state * 17 + 3 * action + 5) % n;
        double reward = ((next + action) % 9 - 4) / 8.0;
        total += reward;
        double target = reward;
        int choice = 0;
        if (step < 255) {
            choice = greedy(next);
            target += 0.5 * q[next * k + choice];
        }
        double& value = q[state * k + action];
        value += 0.5 * (target - value);
        // SARSA commits before the write. Q-learning can also reuse
        // the bootstrap action unless the same row just changed.
        if (!sarsa && state == next && step < 255)
            choice = greedy(next);
        state = next;
        action = choice;
    }
    return total;
}

int main(int argc, char** argv) {
    if (argc != 5) return 1;
    const int n = std::atoi(argv[1]), k = std::atoi(argv[2]);
    const bool sarsa = std::atoi(argv[3]) != 0;
    const int rounds = std::atoi(argv[4]);
    if (n < 1 || n > 32768 || k < 1 || k > 1024 || rounds < 1) return 1;
    std::vector<double> initial(n * k), q(n * k);
    if (std::fread(initial.data(), sizeof(double), initial.size(), stdin) != initial.size())
        return 2;
    std::array<double, 32> rewards;
    for (int r = 0; r <= rounds; ++r) {
        q = initial;
        auto start = Clock::now();
        for (auto& reward : rewards)
            reward = sarsa ? episode<true>(q.data(), n, k) : episode<false>(q.data(), n, k);
        double ns = std::chrono::duration<double, std::nano>(Clock::now() - start).count() / rewards.size();
        std::fwrite(rewards.data(), sizeof(double), rewards.size(), stdout);
        std::fwrite(q.data(), sizeof(double), q.size(), stdout);
        std::fwrite(&ns, sizeof(double), 1, stdout);
    }
    return std::ferror(stdout) ? 3 : 0;
}
