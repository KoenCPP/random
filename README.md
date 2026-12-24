# random

A small rebuild of `<random>`, header-only, namespace `koen`: two engines (`minstd_rand`, `mt19937`) and four distributions (`uniform_int`, `uniform_real`, `bernoulli`, `normal`), each plug-compatible with the real library.

`main.cpp` checks the engines bit for bit against the standard ones and tests the distributions statistically. C++20, no dependencies.
