// <random> from scratch. Seed -> engine -> distribution: the engine is pure
// arithmetic (same seed, same numbers), the distribution only asks it for the
// next raw number, so any engine works with any distribution.
#pragma once

#include <array>
#include <cassert>
#include <cmath>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <numbers>
#include <optional>
#include <random>       // std::uniform_random_bit_generator

namespace koen {

// ---- engines ----------------------------------------------------------------

// next = 48271 * current mod (2^31 - 1). The state is one number and also the output.
class minstd_rand {
public:
    using result_type = std::uint32_t;

    static constexpr result_type multiplier   = 48271;
    static constexpr result_type modulus      = 2147483647;
    static constexpr result_type default_seed = 1;

    static constexpr result_type min() { return 1; }
    static constexpr result_type max() { return modulus - 1; }

    explicit minstd_rand(result_type seed = default_seed) { this->seed(seed); }

    void seed(result_type value) {
        state_ = value % modulus;
        if (state_ == 0) state_ = 1;                  // 0 would stay 0 forever
    }

    result_type operator()() {
        const std::uint64_t product = std::uint64_t{multiplier} * state_;   // needs 47 bits
        state_ = static_cast<result_type>(product % modulus);
        return state_;
    }

    void discard(unsigned long long steps) {
        while (steps-- > 0) (*this)();
    }

    friend bool operator==(const minstd_rand&, const minstd_rand&) = default;

private:
    result_type state_ = default_seed;
};

// A table of 624 numbers. Each call hands out the next entry after "tempering"
// its bits; when the table is used up, one "twist" rebuilds all 624 entries.
class mt19937 {
public:
    using result_type = std::uint32_t;

    static constexpr result_type default_seed = 5489;

    static constexpr result_type min() { return 0; }
    static constexpr result_type max() { return 0xFFFFFFFF; }

    explicit mt19937(result_type seed = default_seed) { this->seed(seed); }

    void seed(result_type value) {
        table_[0] = value;
        for (std::size_t i = 1; i < table_size; ++i) {
            const result_type previous = table_[i - 1];
            table_[i] = 1812433253u * (previous ^ (previous >> 30)) + static_cast<result_type>(i);
        }
        next_ = table_size;                           // twist on the first call
    }

    result_type operator()() {
        if (next_ == table_size) twist();
        result_type y = table_[next_++];
        y ^= (y >> 11);
        y ^= (y << 7) & 0x9D2C5680u;
        y ^= (y << 15) & 0xEFC60000u;
        y ^= (y >> 18);
        return y;
    }

    void discard(unsigned long long steps) {
        while (steps-- > 0) (*this)();
    }

    friend bool operator==(const mt19937&, const mt19937&) = default;

private:
    static constexpr std::size_t table_size = 624;
    static constexpr std::size_t shift      = 397;

    void twist() {
        for (std::size_t i = 0; i < table_size; ++i) {
            const result_type glued = (table_[i] & 0x80000000u)
                                    | (table_[(i + 1) % table_size] & 0x7FFFFFFFu);
            result_type fresh = table_[(i + shift) % table_size] ^ (glued >> 1);
            if ((glued & 1u) != 0) fresh ^= 0x9908B0DFu;
            table_[i] = fresh;
        }
        next_ = 0;
    }

    std::array<result_type, table_size> table_{};
    std::size_t next_ = table_size;
};

static_assert(std::uniform_random_bit_generator<minstd_rand>);
static_assert(std::uniform_random_bit_generator<mt19937>);

// ---- distributions ----------------------------------------------------------

// A double in [0, 1). Each raw number is one digit in base R = (max - min + 1);
// digits are added until there are 53 random bits.
template <std::uniform_random_bit_generator Engine>
double canonical(Engine& engine) {
    const double base = static_cast<double>(Engine::max() - Engine::min()) + 1.0;
    const double bits_per_digit = std::log2(base);
    double sum = 0.0;
    double scale = 1.0;
    for (double bits = 0.0; bits < 53.0; bits += bits_per_digit) {
        sum += static_cast<double>(engine() - Engine::min()) * scale;
        scale *= base;
    }
    double result = sum / scale;
    if (result >= 1.0) result = std::nextafter(1.0, 0.0);   // rounding can reach exactly 1.0
    return result;
}

// Whole numbers in [lowest, highest], each equally likely. `raw % n` would be
// unfair unless n divides the engine's range, so the range is cut into n equal
// buckets and raw numbers in the leftover are drawn again.
template <std::integral T = int>
class uniform_int {
public:
    uniform_int(T lowest, T highest) : lowest_{lowest}, highest_{highest} {
        assert(lowest <= highest);
    }

    template <std::uniform_random_bit_generator Engine>
    T operator()(Engine& engine) const {
        using Wide = std::uint64_t;
        static_assert(Engine::max() - Engine::min() < std::numeric_limits<Wide>::max(),
                      "koen::uniform_int needs an engine with fewer than 64 bits of output");

        const Wide offered = Wide{Engine::max() - Engine::min()} + 1;
        const Wide wanted  = static_cast<Wide>(highest_) - static_cast<Wide>(lowest_) + 1;
        assert(wanted != 0 && wanted <= offered);     // std also glues raw numbers together; we don't

        const Wide bucket = offered / wanted;
        const Wide usable = bucket * wanted;
        Wide raw = 0;
        do {
            raw = Wide{engine()} - Engine::min();
        } while (raw >= usable);
        return static_cast<T>(static_cast<Wide>(lowest_) + raw / bucket);
    }

private:
    T lowest_;
    T highest_;
};

template <std::floating_point T = double>
class uniform_real {
public:
    uniform_real(T lowest, T highest) : lowest_{lowest}, highest_{highest} {
        assert(lowest < highest);
    }

    template <std::uniform_random_bit_generator Engine>
    T operator()(Engine& engine) const {
        const T value = lowest_ + (highest_ - lowest_) * static_cast<T>(canonical(engine));
        return value < highest_ ? value : std::nextafter(highest_, lowest_);
    }

private:
    T lowest_;
    T highest_;
};

class bernoulli {
public:
    explicit bernoulli(double chance_of_true = 0.5) : chance_{chance_of_true} {
        assert(chance_of_true >= 0.0 && chance_of_true <= 1.0);
    }

    template <std::uniform_random_bit_generator Engine>
    bool operator()(Engine& engine) const {
        return canonical(engine) < chance_;
    }

private:
    double chance_;
};

// Box-Muller: two uniforms give two independent bell-curve numbers, so one is
// returned and the other saved for the next call. That memory is why this
// operator() is not const.
class normal {
public:
    explicit normal(double mean = 0.0, double stddev = 1.0) : mean_{mean}, stddev_{stddev} {
        assert(stddev > 0.0);
    }

    template <std::uniform_random_bit_generator Engine>
    double operator()(Engine& engine) {
        double z = 0.0;
        if (saved_) {
            z = *saved_;
            saved_.reset();
        } else {
            const double u1 = 1.0 - canonical(engine);            // (0, 1]: safe for log
            const double u2 = canonical(engine);
            const double radius = std::sqrt(-2.0 * std::log(u1));
            const double angle  = 2.0 * std::numbers::pi * u2;
            z      = radius * std::cos(angle);
            saved_ = radius * std::sin(angle);
        }
        return mean_ + stddev_ * z;
    }

    void reset() { saved_.reset(); }

private:
    double mean_;
    double stddev_;
    std::optional<double> saved_;
};

} // namespace koen
