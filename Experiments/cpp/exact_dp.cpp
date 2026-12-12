// Exact subset DP on checked integer-scaled data. No floating-point comparisons.
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

using I = __int128_t;
using U = __uint128_t;
using Clock = std::chrono::steady_clock;
const U LIMIT = U(1) << 125;

U checked_product(U x, U y) {
    if (y != 0 && x >= LIMIT/y) {
        // Strict bound; rejecting an occasional boundary equality is safe.
        throw std::runtime_error("scaled arithmetic exceeds checked int128 range");
    }
    return x*y;
}

U parse_coefficient(const std::string &s) {
    U x = 0;
    if (s.empty()) throw std::runtime_error("empty coefficient");
    for (char c : s) {
        if (c < '0' || c > '9' || x > (LIMIT-1-U(c-'0'))/10)
            throw std::runtime_error("invalid or excessive coefficient");
        x = x*10 + U(c-'0');
    }
    return x;
}

std::string decimal(I x) {
    if (x == 0) return "0";
    std::string s;
    while (x > 0) { s.push_back(static_cast<char>('0' + int(x % 10))); x /= 10; }
    std::reverse(s.begin(), s.end()); return s;
}

int main() {
    auto start = Clock::now();
    auto elapsed = [&]() { return std::chrono::duration<double>(Clock::now()-start).count(); };
    try {
        int n, lex, memory_mb;
        double seconds;
        std::string a_text, b_text;
        if (!(std::cin >> n >> a_text >> b_text >> lex >> memory_mb >> seconds))
            throw std::runtime_error("invalid input header");
        if (n < 2 || n > 24 || (lex != 0 && lex != 1) || memory_mb <= 0 || seconds <= 0)
            throw std::runtime_error("n must be 2..24 and resource limits must be positive");
        U big_a = parse_coefficient(a_text), big_b = parse_coefficient(b_text);
        if (big_a+big_b == 0)
            throw std::runtime_error("invalid objective coefficients");
        std::vector<int64_t> lengths(n), weights(n*n), degree(n, 0);
        U sum_l = 0, total_w = 0;
        for (auto &l : lengths) {
            if (!(std::cin >> l) || l <= 0) throw std::runtime_error("invalid length");
            sum_l += l;
        }
        for (auto &w : weights)
            if (!(std::cin >> w) || w < 0) throw std::runtime_error("invalid flow");
        for (int i=0; i<n; ++i) {
            if (weights[i*n+i] != 0) throw std::runtime_error("nonzero diagonal");
            for (int j=0; j<i; ++j) {
                if (weights[i*n+j] != weights[j*n+i]) throw std::runtime_error("asymmetric flow");
                total_w += weights[i*n+j];
            }
        }
        if (total_w >= (U(1) << 61)) throw std::runtime_error("flow range exceeds checked int64 limit");
        U bound1 = checked_product(2*sum_l, total_w);
        U bound2 = checked_product(bound1, total_w);
        U first = checked_product(big_a, bound1), second_bound = checked_product(big_b, bound2);
        if (first+second_bound >= LIMIT)
            throw std::runtime_error("scaled arithmetic exceeds checked int128 range");
        I a = I(big_a), b = I(big_b);
        for (int i=0; i<n; ++i)
            for (int j=0; j<n; ++j) degree[i] += weights[i*n+j];
        const uint32_t count = uint32_t(1) << n;
        uint64_t bytes = uint64_t(count) * (8 + 16 + 1 + (lex ? 16 : 0)) + 8*1024*1024;
        if (bytes > uint64_t(memory_mb) * 1024 * 1024) {
            std::cout << "{\"status\":\"memory_limit\",\"estimated_bytes\":" << bytes << "}\n";
            return 0;
        }
        std::vector<int64_t> cuts(count, 0);
        std::vector<I> dp(count, 0), secondary(lex ? count : 0, 0);
        std::vector<uint8_t> parent(count, 0);
        auto check_time = [&](uint32_t mask) {
            return (mask == 1 || mask % 4096 == 0) && elapsed() > seconds;
        };
        for (uint32_t mask=1; mask<count; ++mask) {
            if (check_time(mask)) { std::cout << "{\"status\":\"time_limit\"}\n"; return 0; }
            int v = __builtin_ctz(mask);
            uint32_t previous = mask & (mask - 1);
            int64_t inside = 0;
            for (uint32_t bits=previous; bits; bits &= bits-1)
                inside += weights[v*n+__builtin_ctz(bits)];
            cuts[mask] = cuts[previous] + degree[v] - 2*inside;
        }
        const I infinity = I(1) << 126;
        for (uint32_t mask=1; mask<count; ++mask) {
            if (check_time(mask)) { std::cout << "{\"status\":\"time_limit\"}\n"; return 0; }
            I best = infinity, second = infinity;
            int selected = -1;
            for (uint32_t bits=mask; bits; bits &= bits-1) {
                int v = __builtin_ctz(bits);
                uint32_t previous = mask ^ (uint32_t(1) << v);
                I x = cuts[previous], y = cuts[mask];
                I d1 = I(lengths[v]) * (x+y);
                I d2 = I(lengths[v]) * (x*x+y*y);
                I candidate = dp[previous] + a*d1 + b*d2;
                I candidate_second = lex ? secondary[previous]+d2 : 0;
                if (candidate < best || (candidate == best && candidate_second < second)) {
                    best = candidate; second = candidate_second; selected = v;
                }
            }
            dp[mask] = best;
            if (lex) secondary[mask] = second;
            parent[mask] = uint8_t(selected);
        }
        std::vector<int> permutation;
        for (uint32_t mask=count-1; mask;) {
            int v = parent[mask]; permutation.push_back(v); mask ^= uint32_t(1) << v;
        }
        std::reverse(permutation.begin(), permutation.end());
        std::cout << "{\"status\":\"optimal\",\"objective_score\":\"" << decimal(dp.back())
                  << "\",\"seconds\":" << elapsed() << ",\"estimated_bytes\":" << bytes
                  << ",\"permutation\":[";
        for (int i=0; i<n; ++i) { if (i) std::cout << ','; std::cout << permutation[i]; }
        std::cout << "]}\n";
        return 0;
    } catch (const std::exception &e) {
        std::cerr << "exact_dp: " << e.what() << '\n';
        return 2;
    }
}
