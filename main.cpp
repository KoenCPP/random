// Tests for koen::random. The engines are specified down to the last bit, so
// they are compared with std::minstd_rand and std::mt19937 directly; the
// distributions are checked statistically and mixed with the real library.
#include "random.hpp"

#undef NDEBUG                           // the asserts are the tests, keep them in Release too
#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <random>
#include <string>
#include <vector>

static void test_minstd_matches_std()
{
    for (const std::uint32_t seed : {1u, 42u, 0u, 2147483647u, 123456789u}) {
        koen::minstd_rand ours{seed};
        std::minstd_rand real{seed};
        for (int i = 0; i < 1000; ++i) assert(ours() == real());
    }
    koen::minstd_rand engine;
    engine.discard(9999);
    assert(engine() == 399268537u);                   // the standard's check value
}

static void test_mt19937_matches_std()
{
    for (const std::uint32_t seed : {5489u, 0u, 1u, 42u, 0xFFFFFFFFu}) {
        koen::mt19937 ours{seed};
        std::mt19937 real{seed};
        for (int i = 0; i < 2000; ++i) assert(ours() == real());   // more than three tables
    }
    koen::mt19937 engine;
    engine.discard(9999);
    assert(engine() == 4123659995u);
}

static void test_engines_are_values()
{
    koen::mt19937 a{7};
    koen::mt19937 b{7};
    assert(a == b);
    a();
    assert(a != b);
    b();
    assert(a == b);

    koen::mt19937 copy = a;
    for (int i = 0; i < 100; ++i) assert(copy() == a());

    a.seed(7);
    assert(a == koen::mt19937{7});
}

// Counts 0, 1, ..., 9, 0, 1, ...: perfectly even over ten calls.
struct CountingEngine {
    using result_type = unsigned;
    static constexpr result_type min() { return 0; }
    static constexpr result_type max() { return 9; }
    result_type operator()() {
        const result_type out = next;
        next = (next + 1) % 10;
        return out;
    }
    result_type next = 0;
};
static_assert(std::uniform_random_bit_generator<CountingEngine>);

static void test_modulo_is_unfair_and_buckets_are_fair()
{
    CountingEngine engine;
    std::array<int, 3> naive{};
    for (int i = 0; i < 10; ++i) ++naive[engine() % 3];
    assert((naive == std::array<int, 3>{4, 3, 3}));

    CountingEngine engine2;
    koen::uniform_int<int> fair{0, 2};
    std::array<int, 3> ours{};
    for (int i = 0; i < 9; ++i) ++ours[static_cast<std::size_t>(fair(engine2))];
    assert((ours == std::array<int, 3>{3, 3, 3}));    // the raw 9 is thrown away
}

static void test_uniform_int()
{
    koen::mt19937 engine{2026};
    koen::uniform_int<int> die{1, 6};
    std::array<int, 7> count{};
    for (int i = 0; i < 60000; ++i) {
        const int face = die(engine);
        assert(face >= 1 && face <= 6);
        ++count[static_cast<std::size_t>(face)];
    }
    for (int face = 1; face <= 6; ++face) {
        assert(count[static_cast<std::size_t>(face)] > 9600);
        assert(count[static_cast<std::size_t>(face)] < 10400);
    }

    koen::uniform_int<int> around_zero{-3, 3};
    bool saw_lowest = false;
    bool saw_highest = false;
    for (int i = 0; i < 1000; ++i) {
        const int value = around_zero(engine);
        assert(value >= -3 && value <= 3);
        saw_lowest = saw_lowest || value == -3;
        saw_highest = saw_highest || value == 3;
    }
    assert(saw_lowest && saw_highest);

    koen::uniform_int<int> only_five{5, 5};
    assert(only_five(engine) == 5);
}

static void test_canonical_and_uniform_real()
{
    koen::minstd_rand small{3};
    koen::mt19937 big{3};
    for (int i = 0; i < 10000; ++i) {
        const double a = koen::canonical(small);
        const double b = koen::canonical(big);
        assert(a >= 0.0 && a < 1.0);
        assert(b >= 0.0 && b < 1.0);
    }

    koen::uniform_real<double> between{-1.0, 2.0};
    double sum = 0.0;
    const int samples = 100000;
    for (int i = 0; i < samples; ++i) {
        const double x = between(big);
        assert(x >= -1.0 && x < 2.0);
        sum += x;
    }
    assert(std::abs(sum / samples - 0.5) < 0.02);
}

static void test_bernoulli()
{
    koen::mt19937 engine{11};
    koen::bernoulli unfair_coin{0.3};
    int yes = 0;
    const int samples = 100000;
    for (int i = 0; i < samples; ++i) {
        if (unfair_coin(engine)) ++yes;
    }
    assert(std::abs(static_cast<double>(yes) / samples - 0.3) < 0.01);
}

static void test_normal()
{
    koen::mt19937 engine{5};
    koen::normal bell{10.0, 2.0};
    const int samples = 100000;
    double sum = 0.0;
    double sum_of_squares = 0.0;
    for (int i = 0; i < samples; ++i) {
        const double x = bell(engine);
        sum += x;
        sum_of_squares += x * x;
    }
    const double mean = sum / samples;
    const double stddev = std::sqrt(sum_of_squares / samples - mean * mean);
    assert(std::abs(mean - 10.0) < 0.05);
    assert(std::abs(stddev - 2.0) < 0.05);
}

static void test_mixing_with_std()
{
    koen::mt19937 our_engine{1};
    std::mt19937 real_engine{1};

    std::vector<int> cards(52);
    std::iota(cards.begin(), cards.end(), 0);
    std::shuffle(cards.begin(), cards.end(), our_engine);       // std algorithm, our engine
    std::vector<int> sorted = cards;
    std::sort(sorted.begin(), sorted.end());
    for (int i = 0; i < 52; ++i) assert(sorted[static_cast<std::size_t>(i)] == i);

    std::uniform_int_distribution<int> real_die{1, 6};
    koen::uniform_int<int> our_die{1, 6};
    koen::normal our_bell;
    std::minstd_rand real_small_engine;
    for (int i = 0; i < 1000; ++i) {
        const int a = real_die(our_engine);                     // std distribution, our engine
        const int b = our_die(real_engine);                     // our distribution, std engine
        assert(a >= 1 && a <= 6 && b >= 1 && b <= 6);
        assert(std::isfinite(our_bell(real_small_engine)));
    }
}

template <std::uniform_random_bit_generator Engine>
static std::string ten_dice_rolls(Engine& engine)
{
    koen::uniform_int<int> die{1, 6};
    std::string rolls;
    for (int i = 0; i < 10; ++i) rolls += std::to_string(die(engine)) + ' ';
    return rolls;
}

static void showcase()
{
    koen::mt19937 fixed{42};
    std::cout << "Seed 42 (the same on every run):     " << ten_dice_rolls(fixed) << '\n';

    std::random_device os;
    koen::mt19937 fresh{os()};
    std::cout << "Seed from the OS (new on every run): " << ten_dice_rolls(fresh) << '\n';

    std::cout << "\nBell curve: 20000 samples of normal(0, 1), one # per 100 samples\n";
    koen::normal bell;
    std::array<int, 12> bins{};                                 // half-unit bins from -3 to 3
    for (int i = 0; i < 20000; ++i) {
        const double z = bell(fixed);
        if (z < -3.0 || z >= 3.0) continue;
        ++bins[static_cast<std::size_t>((z + 3.0) * 2.0)];
    }
    std::cout << std::fixed << std::setprecision(1);
    for (std::size_t i = 0; i < bins.size(); ++i) {
        const double left_edge = -3.0 + 0.5 * static_cast<double>(i);
        std::cout << std::setw(6) << left_edge << " | "
                  << std::string(static_cast<std::size_t>(bins[i] / 100), '#') << '\n';
    }
    std::cout << std::defaultfloat << std::setprecision(6);

    // Monte Carlo: the share of points of the unit square inside the quarter circle is pi / 4.
    koen::uniform_real<double> unit{0.0, 1.0};
    const int points = 1'000'000;
    int inside = 0;
    for (int i = 0; i < points; ++i) {
        const double x = unit(fixed);
        const double y = unit(fixed);
        if (x * x + y * y < 1.0) ++inside;
    }
    std::cout << "\npi from " << points << " random points: " << 4.0 * inside / points << '\n';
}

int main()
{
    test_minstd_matches_std();
    test_mt19937_matches_std();
    test_engines_are_values();
    test_modulo_is_unfair_and_buckets_are_fair();
    test_uniform_int();
    test_canonical_and_uniform_real();
    test_bernoulli();
    test_normal();
    test_mixing_with_std();
    std::cout << "All tests passed.\n\n";
    showcase();
}
