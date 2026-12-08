// momwire#2289: another section of `_accelerators` reaching a Python
// `_near_interface.TripleMemo`'s store (`factorize::TripleTable`, defined in
// `_accel_factorize.cpp`), so a C++ route can look rows up in the fill's memo
// and insert its fresh ones exactly as `_designed_block` does through
// `TripleMemo.lookup` / `insert`. The table is opaque here.
#pragma once

#include "_accel_common.h"

#include <complex>
#include <cstddef>
#include <cstdint>

namespace triple_table_bridge {
// The `TripleTable` a Python object holds (throws pybind11's cast_error
// for anything else). Call with the GIL.
void *table_of(py::handle h);
// Values per row (the memo's: six).
int64_t width(const void *t);
// The stored values of `row`'s key (its first insertion), or null when the
// table does not hold it (a NaN row never found). Valid until the next insert.
const std::complex<double> *find(const void *t, const double *row);
// `TripleMemo.insert`: (m, 3) rows the table does not hold, with their
// (m, width) values, in order.
void insert(void *t, const double *rows, const std::complex<double> *vals, size_t m);
}  // namespace triple_table_bridge
