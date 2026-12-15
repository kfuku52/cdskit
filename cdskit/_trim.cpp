// Column profiles and pair-weighted protein conservation for cdskit trim.
// Inputs are immutable, row-major bytes. Workers own disjoint output ranges.
#define PY_SSIZE_T_CLEAN
#include <Python.h>
#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <thread>
#include <vector>

namespace {
using Byte = unsigned char;

template <class Task> void distribute(size_t count, int threads, Task task) {
    std::atomic<size_t> cursor{0};
    auto work = [&]() {
        for (;;) {
            size_t i = cursor++;
            if (i >= count)
                return;
            task(i);
        }
    };
    std::vector<std::thread> pool;
    pool.reserve(threads - 1);
    try {
        for (int k = 1; k < threads; ++k)
            pool.emplace_back(work);
    } catch (...) {
        for (auto &worker : pool)
            worker.join();
        throw;
    }
    work();
    for (auto &worker : pool)
        worker.join();
}

struct Matrix {
    const Byte *p;
    size_t rows, width;
    int threads;

    Matrix(const char *data, Py_ssize_t size, Py_ssize_t columns, int workers)
        : p(reinterpret_cast<const Byte *>(data)), width(columns), threads(workers) {
        if (columns <= 0 || size == 0 || size % columns || workers < 1)
            throw std::invalid_argument("Invalid alignment dimensions or threads");
        rows = size / columns;
        const auto capacity = std::max(1u, std::thread::hardware_concurrency());
        threads = static_cast<int>(std::min<size_t>({size_t(workers), rows, capacity}));
    }
};

constexpr size_t profile_tile = 128;

struct Profile {
    size_t gaps = 0;
    int distinct = 0, repeated = 0;
};

PyObject *profile(PyObject *, PyObject *args) {
    const char *data, *missing;
    Py_ssize_t len, width;
    int threads;
    if (!PyArg_ParseTuple(args, "y#nsi", &data, &len, &width, &missing, &threads))
        return nullptr;
    try {
        Matrix x(data, len, width, threads);
        std::array<bool, 256> gap{};
        while (*missing)
            gap[Byte(*missing++)] = true;
        std::vector<Profile> stats(width);
        // Tiling bounds the working set of residue counters on wide alignments.
        distribute((x.width + profile_tile - 1) / profile_tile, x.threads, [&](size_t block) {
            Byte counts[profile_tile][256]{};
            size_t start = profile_tile * block, stop = std::min(x.width, start + profile_tile);
            for (size_t offset = 0; offset < size_t(len); offset += x.width) {
                for (size_t j = start; j < stop; ++j) {
                    Byte residue = x.p[offset + j];
                    auto &s = stats[j];
                    if (gap[residue]) {
                        ++s.gaps;
                        continue;
                    }
                    auto &n = counts[j - start][residue];
                    if (!n) {
                        ++s.distinct;
                        n = 1;
                    } else if (n == 1) {
                        ++s.repeated;
                        n = 2;
                    }
                }
            }
        });
        PyObject *out = PyList_New(width);
        if (!out)
            return nullptr;
        for (Py_ssize_t j = 0; j < width; ++j) {
            auto s = stats[j];
            auto item = Py_BuildValue("nii", Py_ssize_t(s.gaps), s.distinct, s.repeated);
            if (!item) {
                Py_DECREF(out);
                return nullptr;
            }
            PyList_SET_ITEM(out, j, item);
        }
        return out;
    } catch (const std::exception &e) {
        return PyErr_Format(PyExc_ValueError, "%s", e.what());
    }
}

PyObject *project(PyObject *, PyObject *args) {
    const char *data, *mask;
    Py_ssize_t len, width;
    if (!PyArg_ParseTuple(args, "y#y#", &data, &len, &mask, &width))
        return nullptr;
    if (width <= 0 || len % width)
        return PyErr_Format(PyExc_ValueError, "Invalid mask width");
    Py_ssize_t kept = std::count_if(mask, mask + width, [](char c) { return c != 0; });
    PyObject *result = PyBytes_FromStringAndSize(nullptr, (len / width) * kept);
    if (!result)
        return nullptr;
    char *dest = PyBytes_AS_STRING(result);
    for (Py_ssize_t offset = 0; offset < len; offset += width)
        for (Py_ssize_t j = 0; j < width; ++j)
            if (mask[j])
                *dest++ = data[offset + j];
    return result;
}

// Code 0 is absent. Pair identities divide by the size of the union of
// occupied columns. Replacing gaps and unknowns once keeps this loop SIMD-friendly.
inline float identity(const Byte *a, const Byte *b, size_t width) {
    size_t valid = 0, same = 0;
    for (size_t k = 0; k < width; ++k) {
        valid += (a[k] | b[k]) != 0;
        same += (a[k] == b[k]) & (a[k] != 0);
    }
    return valid ? float(same) / valid : 0;
}

bool use_gap_rule(const Matrix &x) {
    if (x.rows < 2)
        return true;
    std::vector<float> mean(x.rows), best(x.rows);
    distribute(x.rows, x.threads, [&](size_t i) {
        float total = 0, largest = 0;
        for (size_t j = 0; j < x.rows; ++j) {
            if (i == j)
                continue;
            float v = identity(x.p + i * x.width, x.p + j * x.width, x.width);
            total += v;
            largest = std::max(largest, v);
        }
        mean[i] = total / (x.rows - 1);
        best[i] = largest;
    });
    float avg = 0, near = 0;
    for (size_t i = 0; i < x.rows; ++i) {
        avg += mean[i];
        near += best[i];
    }
    avg /= x.rows;
    near /= x.rows;
    return avg >= .55 || (avg > .38 && (x.rows <= 20 || (near >= .5 && near <= .65)));
}

PyObject *gap_rule(PyObject *, PyObject *args) {
    const char *data;
    Py_ssize_t len, width;
    int threads;
    if (!PyArg_ParseTuple(args, "y#ni", &data, &len, &width, &threads))
        return nullptr;
    try {
        return PyBool_FromLong(use_gap_rule(Matrix(data, len, width, threads)));
    } catch (const std::exception &e) {
        return PyErr_Format(PyExc_ValueError, "%s", e.what());
    }
}

PyObject *conservation(PyObject *, PyObject *args) {
    const char *data, *table;
    Py_ssize_t len, width, table_size;
    int threads;
    if (!PyArg_ParseTuple(args, "y#niy#", &data, &len, &width, &threads, &table, &table_size))
        return nullptr;
    try {
        Matrix x(data, len, width, threads);
        if (table_size != 256 * 256 * int(sizeof(float)))
            throw std::invalid_argument("Expected a 256x256 distance table");
        std::vector<float> dist(256 * 256);
        std::memcpy(dist.data(), table, table_size);
        std::vector<float> num(width), den(width);
        // Stream batches of pair weights. Each column accumulates pairs in the
        // same order, independent of worker count; no quadratic identity matrix.
        constexpr size_t batch = 16384;
        std::vector<size_t> left(batch), right(batch);
        std::vector<float> weight(batch);
        size_t n = 0;
        auto flush = [&] {
            distribute(n, x.threads, [&](size_t k) {
                weight[k] = float(100.0 * (1.0 - identity(x.p + left[k], x.p + right[k], x.width)));
            });
            distribute((x.width + 31) / 32, x.threads, [&](size_t block) {
                const size_t lo = block * 32, hi = std::min(x.width, lo + 32);
                for (size_t k = 0; k < n; ++k) {
                    auto a = x.p + left[k], b = x.p + right[k];
                    for (size_t c = lo; c < hi; ++c) {
                        const float w = (a[c] && b[c]) ? weight[k] : 0;
                        num[c] += w * dist[256 * a[c] + b[c]];
                        den[c] += w;
                    }
                }
            });
            n = 0;
        };
        for (size_t i = 0; i < x.rows; ++i)
            for (size_t j = i + 1; j < x.rows; ++j) {
                left[n] = i * x.width;
                right[n++] = j * x.width;
                if (n == batch)
                    flush();
            }
        if (n)
            flush();
        for (size_t c = 0; c < x.width; ++c)
            num[c] = den[c] ? float(std::exp(-double(num[c] / den[c]))) : 1;
        return PyBytes_FromStringAndSize(reinterpret_cast<char *>(num.data()),
                                         width * sizeof(float));
    } catch (const std::exception &e) {
        return PyErr_Format(PyExc_ValueError, "%s", e.what());
    }
}

PyMethodDef methods[] = {{"profile", profile, METH_VARARGS, nullptr},
                         {"project", project, METH_VARARGS, nullptr},
                         {"gap_rule", gap_rule, METH_VARARGS, nullptr},
                         {"conservation", conservation, METH_VARARGS, nullptr},
                         {nullptr, nullptr, 0, nullptr}};
PyModuleDef module = {PyModuleDef_HEAD_INIT, "_trim", nullptr, -1, methods};
} // namespace
PyMODINIT_FUNC PyInit__trim() { return PyModule_Create(&module); }
