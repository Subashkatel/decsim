/* Zero-dependency CPython C-API binding to union_find.c and cluster_gap.c.
 *
 * Portable C11 (GCC, Clang, MSVC):
 * - No VLAs, no POSIX ssize_t, no GNU statement expressions, no void* arithmetic.
 * - Uses Py_ssize_t / size_t / int32_t / int64_t exclusively; 64-bit Python ints
 *   use PyLong_AsLongLong / PyLong_FromLongLong (safe on Windows LLP64).
 * - Uses PEP 3118 Py_buffer only (zero NumPy C-API / pybind11 / Cython build deps).
 * - Zero global mutable state; releases the GIL around all three C kernels.
 */

#define PY_SSIZE_T_CLEAN
#include <Python.h>
#include <limits.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#include "cluster_gap.h"
#include "union_find.h"

static int parse_i32_nonneg(PyObject *obj, int32_t *out, const char *name) {
  long long v = PyLong_AsLongLong(obj);
  if (v == -1 && PyErr_Occurred()) return -1;
  if (v < 0 || v > INT32_MAX) {
    PyErr_Format(PyExc_ValueError, "%s=%lld out of [0, INT32_MAX]", name, v);
    return -1;
  }
  *out = (int32_t)v;
  return 0;
}

static int parse_i64(PyObject *obj, int64_t *out, const char *name) {
  long long v = PyLong_AsLongLong(obj);
  if (v == -1 && PyErr_Occurred()) return -1;
  (void)name;
  *out = (int64_t)v;
  return 0;
}

static int get_ro_buf(PyObject *obj, Py_buffer *buf, Py_ssize_t expected_elems,
                      Py_ssize_t expected_itemsize, const char *name) {
  if (PyObject_GetBuffer(obj, buf, PyBUF_STRIDES | PyBUF_C_CONTIGUOUS) < 0) {
    return -1;
  }
  Py_ssize_t expected_bytes = expected_elems * expected_itemsize;
  if (buf->itemsize != expected_itemsize) {
    Py_ssize_t got_is = buf->itemsize;
    PyBuffer_Release(buf);
    PyErr_Format(PyExc_ValueError, "%s itemsize %zd != expected %zd", name,
                 got_is, expected_itemsize);
    return -1;
  }
  if (buf->len != expected_bytes) {
    Py_ssize_t got = buf->len;
    PyBuffer_Release(buf);
    PyErr_Format(PyExc_ValueError, "%s byte length %zd != expected %zd", name,
                 got, expected_bytes);
    return -1;
  }
  return 0;
}

static int get_rw_buf(PyObject *obj, Py_buffer *buf, Py_ssize_t expected_elems,
                      Py_ssize_t expected_itemsize, const char *name) {
  if (PyObject_GetBuffer(obj, buf,
                         PyBUF_STRIDES | PyBUF_C_CONTIGUOUS | PyBUF_WRITABLE) <
      0) {
    return -1;
  }
  Py_ssize_t expected_bytes = expected_elems * expected_itemsize;
  if (buf->itemsize != expected_itemsize) {
    Py_ssize_t got_is = buf->itemsize;
    PyBuffer_Release(buf);
    PyErr_Format(PyExc_ValueError, "%s itemsize %zd != expected %zd", name,
                 got_is, expected_itemsize);
    return -1;
  }
  if (buf->len != expected_bytes) {
    Py_ssize_t got = buf->len;
    PyBuffer_Release(buf);
    PyErr_Format(PyExc_ValueError, "%s byte length %zd != expected %zd", name,
                 got, expected_bytes);
    return -1;
  }
  return 0;
}

static int validate_edges_and_lengths(int32_t n_det, int32_t n_edge,
                                      const int32_t *ep_a, const int32_t *ep_b,
                                      const int64_t *lengths) {
  for (int32_t i = 0; i < n_edge; ++i) {
    if (ep_a[i] < 0 || ep_a[i] >= n_det) {
      PyErr_Format(PyExc_ValueError, "endpoint_a[%d]=%d out of range [0, %d)",
                   (int)i, (int)ep_a[i], (int)n_det);
      return -1;
    }
    if (ep_b[i] < -1 || ep_b[i] >= n_det) {
      PyErr_Format(PyExc_ValueError, "endpoint_b[%d]=%d out of range [-1, %d)",
                   (int)i, (int)ep_b[i], (int)n_det);
      return -1;
    }
    if (lengths[i] < 0) {
      PyErr_Format(PyExc_ValueError, "lengths[%d]=%lld must be >= 0", (int)i,
                   (long long)lengths[i]);
      return -1;
    }
  }
  return 0;
}

static int validate_intervals_and_parity(int32_t n_edge,
                                         const int64_t *lengths,
                                         const uint8_t *parity,
                                         const uint8_t *closed,
                                         const int64_t *lo,
                                         const int64_t *hi) {
  for (int32_t i = 0; i < n_edge; ++i) {
    if (parity[i] > 1u) {
      PyErr_Format(PyExc_ValueError,
                   "logical_parity[%d]=%u must be 0 or 1", (int)i,
                   (unsigned)parity[i]);
      return -1;
    }
    if (!closed[i]) {
      if (lo[i] < 0 || hi[i] < lo[i] || hi[i] > lengths[i]) {
        PyErr_Format(PyExc_ValueError,
                     "interval[%d]=[%lld, %lld] out of [0, %lld]", (int)i,
                     (long long)lo[i], (long long)hi[i],
                     (long long)lengths[i]);
        return -1;
      }
    }
  }
  return 0;
}

static PyObject *build_steps_tuple(int32_t step_count,
                                   const int32_t *step_edges,
                                   const int32_t *step_hops,
                                   const int64_t *step_ticks,
                                   const uint8_t *step_fusions,
                                   PyObject *growth_step_cls) {
  PyObject *steps = PyTuple_New((Py_ssize_t)step_count);
  if (!steps) return NULL;
  for (int32_t i = 0; i < step_count; ++i) {
    PyObject *v[4];
    v[0] = PyLong_FromLongLong((long long)step_edges[i]);
    v[1] = PyLong_FromLongLong((long long)step_hops[i]);
    v[2] = PyLong_FromLongLong((long long)step_ticks[i]);
    v[3] = PyLong_FromLongLong((long long)step_fusions[i]);
    if (!v[0] || !v[1] || !v[2] || !v[3]) {
      Py_XDECREF(v[0]);
      Py_XDECREF(v[1]);
      Py_XDECREF(v[2]);
      Py_XDECREF(v[3]);
      Py_DECREF(steps);
      return NULL;
    }
    PyObject *gs = PyObject_Vectorcall(growth_step_cls, v, 4, NULL);
    Py_DECREF(v[0]);
    Py_DECREF(v[1]);
    Py_DECREF(v[2]);
    Py_DECREF(v[3]);
    if (!gs) {
      Py_DECREF(steps);
      return NULL;
    }
    PyTuple_SET_ITEM(steps, (Py_ssize_t)i, gs);
  }
  return steps;
}

/* decode(n_det, n_edge, ep_a, ep_b, lengths, syn,
 *        selected, is_closed, lo_tick, hi_tick, growth_step_cls, check_residual)
 * -> (steps_tuple, forest_depth, converged_bool_or_none)
 *
 * When check_residual != 0 (valid iff model.is_graphlike), computes exact O(V+E)
 * syndrome satisfaction (H @ selected == syn mod 2) directly in C using (ep_a, ep_b).
 */
static PyObject *py_uf_decode(PyObject *self, PyObject *const *args,
                              Py_ssize_t nargs) {
  (void)self;
  if (nargs != 12) {
    PyErr_SetString(PyExc_TypeError, "decode expects 12 positional arguments");
    return NULL;
  }
  int32_t n_det = 0, n_edge = 0;
  if (parse_i32_nonneg(args[0], &n_det, "n_det") < 0) return NULL;
  if (parse_i32_nonneg(args[1], &n_edge, "n_edge") < 0) return NULL;
  PyObject *growth_step_cls = args[10];
  int check_residual = PyObject_IsTrue(args[11]);
  if (check_residual < 0) return NULL;

  Py_buffer b_epa = {0}, b_epb = {0}, b_len = {0}, b_syn = {0};
  Py_buffer b_sel = {0}, b_cls = {0}, b_lo = {0}, b_hi = {0};

  if (get_ro_buf(args[2], &b_epa, (Py_ssize_t)n_edge, 4, "endpoint_a") < 0)
    goto fail0;
  if (get_ro_buf(args[3], &b_epb, (Py_ssize_t)n_edge, 4, "endpoint_b") < 0)
    goto fail1;
  if (get_ro_buf(args[4], &b_len, (Py_ssize_t)n_edge, 8, "lengths") < 0)
    goto fail2;
  if (get_ro_buf(args[5], &b_syn, (Py_ssize_t)n_det, 1, "syndrome") < 0)
    goto fail3;
  if (get_rw_buf(args[6], &b_sel, (Py_ssize_t)n_edge, 1, "selected") < 0)
    goto fail4;
  if (get_rw_buf(args[7], &b_cls, (Py_ssize_t)n_edge, 1, "is_closed") < 0)
    goto fail5;
  if (get_rw_buf(args[8], &b_lo, (Py_ssize_t)n_edge, 8, "lo_tick") < 0)
    goto fail6;
  if (get_rw_buf(args[9], &b_hi, (Py_ssize_t)n_edge, 8, "hi_tick") < 0)
    goto fail7;

  const int32_t *ep_a = (const int32_t *)b_epa.buf;
  const int32_t *ep_b = (const int32_t *)b_epb.buf;
  const int64_t *lengths_ro = (const int64_t *)b_len.buf;
  const uint8_t *syn = (const uint8_t *)b_syn.buf;
  uint8_t *selected = (uint8_t *)b_sel.buf;

  if (validate_edges_and_lengths(n_det, n_edge, ep_a, ep_b, lengths_ro) < 0) {
    goto fail8;
  }

  size_t ne = (size_t)(n_edge > 0 ? n_edge : 1);
  size_t nd = (size_t)(n_det > 0 ? n_det : 1);
  size_t scratch_bytes = ne * sizeof(int64_t) + 4 * ne * sizeof(int32_t) +
                         ne * sizeof(uint8_t) +
                         (check_residual ? nd * sizeof(uint8_t) : 0);
  char *scratch = (char *)malloc(scratch_bytes);
  if (!scratch) {
    PyErr_NoMemory();
    goto fail8;
  }
  int64_t *step_ticks = (int64_t *)scratch;
  int32_t *contact_edges = (int32_t *)(step_ticks + ne);
  int32_t *forest_edges = contact_edges + ne;
  int32_t *step_edges = forest_edges + ne;
  int32_t *step_hops = step_edges + ne;
  uint8_t *step_fusions = (uint8_t *)(step_hops + ne);
  uint8_t *residual = check_residual ? (step_fusions + ne) : NULL;

  int32_t contact_count = 0;
  int32_t forest_count = 0;
  int32_t step_count = 0;
  int32_t forest_depth = 0;
  int32_t status = 0;
  int converged = 1;

  Py_BEGIN_ALLOW_THREADS
  status = union_find_decode(
      n_det, n_edge, ep_a, ep_b, (const int64_t *)b_len.buf, syn, selected,
      (uint8_t *)b_cls.buf, (int64_t *)b_lo.buf, (int64_t *)b_hi.buf,
      contact_edges, &contact_count, forest_edges, &forest_count, step_edges,
      step_hops, step_ticks, step_fusions, &step_count, &forest_depth);
  if (status == 0 && check_residual) {
    for (int32_t v = 0; v < n_det; ++v) residual[v] = (uint8_t)(syn[v] & 1u);
    for (int32_t e = 0; e < n_edge; ++e) {
      if (selected[e] & 1u) {
        residual[ep_a[e]] ^= 1u;
        if (ep_b[e] >= 0) residual[ep_b[e]] ^= 1u;
      }
    }
    for (int32_t v = 0; v < n_det; ++v) {
      if (residual[v] != 0) {
        converged = 0;
        break;
      }
    }
  }
  Py_END_ALLOW_THREADS

  if (status != 0) {
    free(scratch);
    PyErr_Format(PyExc_RuntimeError, "union_find_decode failed with status %d",
                 (int)status);
    goto fail8;
  }

  PyObject *steps = build_steps_tuple(step_count, step_edges, step_hops,
                                      step_ticks, step_fusions, growth_step_cls);
  free(scratch);
  if (!steps) goto fail8;

  PyObject *fd_obj = PyLong_FromLongLong((long long)forest_depth);
  if (!fd_obj) {
    Py_DECREF(steps);
    goto fail8;
  }
  PyObject *conv_obj = check_residual ? PyBool_FromLong((long)converged) : Py_None;
  if (!check_residual) Py_INCREF(Py_None);

  PyObject *res = PyTuple_New(3);
  if (!res) {
    Py_DECREF(steps);
    Py_DECREF(fd_obj);
    Py_DECREF(conv_obj);
    goto fail8;
  }
  PyTuple_SET_ITEM(res, 0, steps);
  PyTuple_SET_ITEM(res, 1, fd_obj);
  PyTuple_SET_ITEM(res, 2, conv_obj);

  PyBuffer_Release(&b_hi);
  PyBuffer_Release(&b_lo);
  PyBuffer_Release(&b_cls);
  PyBuffer_Release(&b_sel);
  PyBuffer_Release(&b_syn);
  PyBuffer_Release(&b_len);
  PyBuffer_Release(&b_epb);
  PyBuffer_Release(&b_epa);
  return res;

fail8:
  PyBuffer_Release(&b_hi);
fail7:
  PyBuffer_Release(&b_lo);
fail6:
  PyBuffer_Release(&b_cls);
fail5:
  PyBuffer_Release(&b_sel);
fail4:
  PyBuffer_Release(&b_syn);
fail3:
  PyBuffer_Release(&b_len);
fail2:
  PyBuffer_Release(&b_epb);
fail1:
  PyBuffer_Release(&b_epa);
fail0:
  return NULL;
}

/* cluster_gap(n_det, n_edge, ep_a, ep_b, lengths, parity, closed, lo, hi,
 *             buf_boundary_or_none) -> int (gap_half_ticks, or -1 if inf)
 */
static PyObject *py_cluster_gap(PyObject *self, PyObject *const *args,
                                Py_ssize_t nargs) {
  (void)self;
  if (nargs != 10) {
    PyErr_SetString(PyExc_TypeError,
                    "cluster_gap expects 10 positional arguments");
    return NULL;
  }
  int32_t n_det = 0, n_edge = 0;
  if (parse_i32_nonneg(args[0], &n_det, "n_det") < 0) return NULL;
  if (parse_i32_nonneg(args[1], &n_edge, "n_edge") < 0) return NULL;
  if (n_edge == 0) return PyLong_FromLongLong(-1);

  Py_buffer b_epa = {0}, b_epb = {0}, b_len = {0}, b_par = {0};
  Py_buffer b_cls = {0}, b_lo = {0}, b_hi = {0}, b_bb = {0};
  int has_bb = (args[9] != Py_None);

  if (get_ro_buf(args[2], &b_epa, (Py_ssize_t)n_edge, 4, "endpoint_a") < 0)
    goto fail0;
  if (get_ro_buf(args[3], &b_epb, (Py_ssize_t)n_edge, 4, "endpoint_b") < 0)
    goto fail1;
  if (get_ro_buf(args[4], &b_len, (Py_ssize_t)n_edge, 8, "lengths") < 0)
    goto fail2;
  if (get_ro_buf(args[5], &b_par, (Py_ssize_t)n_edge, 1, "logical_parity") < 0)
    goto fail3;
  if (get_ro_buf(args[6], &b_cls, (Py_ssize_t)n_edge, 1, "is_closed") < 0)
    goto fail4;
  if (get_ro_buf(args[7], &b_lo, (Py_ssize_t)n_edge, 8, "lo_tick") < 0)
    goto fail5;
  if (get_ro_buf(args[8], &b_hi, (Py_ssize_t)n_edge, 8, "hi_tick") < 0)
    goto fail6;
  if (has_bb) {
    if (get_ro_buf(args[9], &b_bb, (Py_ssize_t)n_edge, 1, "buffer_boundary") <
        0)
      goto fail7;
  }

  const int32_t *ep_a = (const int32_t *)b_epa.buf;
  const int32_t *ep_b = (const int32_t *)b_epb.buf;
  const int64_t *lengths = (const int64_t *)b_len.buf;
  const uint8_t *parity = (const uint8_t *)b_par.buf;
  const uint8_t *closed = (const uint8_t *)b_cls.buf;
  const int64_t *lo = (const int64_t *)b_lo.buf;
  const int64_t *hi = (const int64_t *)b_hi.buf;
  const uint8_t *bb = has_bb ? (const uint8_t *)b_bb.buf : NULL;

  if (validate_edges_and_lengths(n_det, n_edge, ep_a, ep_b, lengths) < 0 ||
      validate_intervals_and_parity(n_edge, lengths, parity, closed, lo, hi) <
          0) {
    if (has_bb) PyBuffer_Release(&b_bb);
    goto fail7;
  }

  int64_t gap_out = -1;
  int32_t status = 0;
  int oom = 0;

  Py_BEGIN_ALLOW_THREADS
  if (bb != NULL) {
    int32_t kept = 0;
    uint8_t any_par = 0;
    for (int32_t i = 0; i < n_edge; ++i) {
      if (bb[i] == 0) {
        ++kept;
        any_par |= parity[i];
      }
    }
    if (kept == 0 || !any_par) {
      gap_out = -1;
      status = 0;
    } else if (kept == n_edge) {
      status = union_find_cluster_gap(n_det, n_edge, ep_a, ep_b, lengths,
                                      parity, closed, lo, hi, -1.0, &gap_out,
                                      NULL);
    } else {
      size_t k = (size_t)kept;
      size_t bytes = 3 * k * sizeof(int64_t) + 2 * k * sizeof(int32_t) +
                     2 * k * sizeof(uint8_t);
      char *buf = (char *)malloc(bytes);
      if (!buf) {
        oom = 1;
      } else {
        int64_t *f_len = (int64_t *)buf;
        int64_t *f_lo = f_len + k;
        int64_t *f_hi = f_lo + k;
        int32_t *f_epa = (int32_t *)(f_hi + k);
        int32_t *f_epb = f_epa + k;
        uint8_t *f_par = (uint8_t *)(f_epb + k);
        uint8_t *f_cls = f_par + k;
        int32_t j = 0;
        for (int32_t i = 0; i < n_edge; ++i) {
          if (bb[i] == 0) {
            f_epa[j] = ep_a[i];
            f_epb[j] = ep_b[i];
            f_len[j] = lengths[i];
            f_par[j] = parity[i];
            f_cls[j] = closed[i];
            f_lo[j] = lo[i];
            f_hi[j] = hi[i];
            ++j;
          }
        }
        status = union_find_cluster_gap(n_det, kept, f_epa, f_epb, f_len,
                                        f_par, f_cls, f_lo, f_hi, -1.0,
                                        &gap_out, NULL);
        free(buf);
      }
    }
  } else {
    uint8_t any_par = 0;
    for (int32_t i = 0; i < n_edge; ++i) any_par |= parity[i];
    if (!any_par) {
      gap_out = -1;
      status = 0;
    } else {
      status = union_find_cluster_gap(n_det, n_edge, ep_a, ep_b, lengths,
                                      parity, closed, lo, hi, -1.0, &gap_out,
                                      NULL);
    }
  }
  Py_END_ALLOW_THREADS

  if (has_bb) PyBuffer_Release(&b_bb);
  PyBuffer_Release(&b_hi);
  PyBuffer_Release(&b_lo);
  PyBuffer_Release(&b_cls);
  PyBuffer_Release(&b_par);
  PyBuffer_Release(&b_len);
  PyBuffer_Release(&b_epb);
  PyBuffer_Release(&b_epa);

  if (oom) return PyErr_NoMemory();
  if (status != 0) {
    PyErr_Format(PyExc_RuntimeError,
                 "union_find_cluster_gap failed with status %d", (int)status);
    return NULL;
  }
  return PyLong_FromLongLong((long long)gap_out);

fail7:
  PyBuffer_Release(&b_hi);
fail6:
  PyBuffer_Release(&b_lo);
fail5:
  PyBuffer_Release(&b_cls);
fail4:
  PyBuffer_Release(&b_par);
fail3:
  PyBuffer_Release(&b_len);
fail2:
  PyBuffer_Release(&b_epb);
fail1:
  PyBuffer_Release(&b_epa);
fail0:
  return NULL;
}

/* extra_growth(n_det, n_edge, ep_a, ep_b, lengths, parity, syn,
 *              growth_limit_ticks, closed, lo, hi, growth_step_cls)
 * -> (joined_at_tick, steps_tuple)
 *
 * Copies (closed, lo, hi) into a single C scratch block so caller's
 * ClusterGrowthEvidence arrays remain strictly immutable.
 */
static PyObject *py_extra_growth(PyObject *self, PyObject *const *args,
                                 Py_ssize_t nargs) {
  (void)self;
  if (nargs != 12) {
    PyErr_SetString(PyExc_TypeError,
                    "extra_growth expects 12 positional arguments");
    return NULL;
  }
  int32_t n_det = 0, n_edge = 0;
  int64_t limit_ticks = 0;
  if (parse_i32_nonneg(args[0], &n_det, "n_det") < 0) return NULL;
  if (parse_i32_nonneg(args[1], &n_edge, "n_edge") < 0) return NULL;
  if (parse_i64(args[7], &limit_ticks, "growth_limit_ticks") < 0) return NULL;
  if (limit_ticks < 0) {
    PyErr_Format(PyExc_ValueError, "growth_limit_ticks=%lld must be >= 0",
                 (long long)limit_ticks);
    return NULL;
  }
  PyObject *growth_step_cls = args[11];

  if (n_edge == 0) {
    PyObject *empty = PyTuple_New(0);
    if (!empty) return NULL;
    PyObject *res = PyTuple_New(2);
    if (!res) {
      Py_DECREF(empty);
      return NULL;
    }
    PyObject *nj = PyLong_FromLongLong(-1);
    if (!nj) {
      Py_DECREF(empty);
      Py_DECREF(res);
      return NULL;
    }
    PyTuple_SET_ITEM(res, 0, nj);
    PyTuple_SET_ITEM(res, 1, empty);
    return res;
  }

  Py_buffer b_epa = {0}, b_epb = {0}, b_len = {0}, b_par = {0}, b_syn = {0};
  Py_buffer b_cls = {0}, b_lo = {0}, b_hi = {0};

  if (get_ro_buf(args[2], &b_epa, (Py_ssize_t)n_edge, 4, "endpoint_a") < 0)
    goto fail0;
  if (get_ro_buf(args[3], &b_epb, (Py_ssize_t)n_edge, 4, "endpoint_b") < 0)
    goto fail1;
  if (get_ro_buf(args[4], &b_len, (Py_ssize_t)n_edge, 8, "lengths") < 0)
    goto fail2;
  if (get_ro_buf(args[5], &b_par, (Py_ssize_t)n_edge, 1, "logical_parity") < 0)
    goto fail3;
  if (get_ro_buf(args[6], &b_syn, (Py_ssize_t)n_det, 1, "syndrome") < 0)
    goto fail4;
  if (get_ro_buf(args[8], &b_cls, (Py_ssize_t)n_edge, 1, "is_closed") < 0)
    goto fail5;
  if (get_ro_buf(args[9], &b_lo, (Py_ssize_t)n_edge, 8, "lo_tick") < 0)
    goto fail6;
  if (get_ro_buf(args[10], &b_hi, (Py_ssize_t)n_edge, 8, "hi_tick") < 0)
    goto fail7;

  if (validate_edges_and_lengths(n_det, n_edge, (const int32_t *)b_epa.buf,
                                 (const int32_t *)b_epb.buf,
                                 (const int64_t *)b_len.buf) < 0 ||
      validate_intervals_and_parity(
          n_edge, (const int64_t *)b_len.buf, (const uint8_t *)b_par.buf,
          (const uint8_t *)b_cls.buf, (const int64_t *)b_lo.buf,
          (const int64_t *)b_hi.buf) < 0) {
    PyBuffer_Release(&b_hi);
    goto fail7;
  }

  const uint8_t *parity = (const uint8_t *)b_par.buf;
  uint8_t any_par = 0;
  for (int32_t i = 0; i < n_edge; ++i) any_par |= parity[i];
  if (!any_par) {
    PyBuffer_Release(&b_hi);
    PyBuffer_Release(&b_lo);
    PyBuffer_Release(&b_cls);
    PyBuffer_Release(&b_syn);
    PyBuffer_Release(&b_par);
    PyBuffer_Release(&b_len);
    PyBuffer_Release(&b_epb);
    PyBuffer_Release(&b_epa);
    PyObject *empty = PyTuple_New(0);
    if (!empty) return NULL;
    PyObject *res = PyTuple_New(2);
    if (!res) {
      Py_DECREF(empty);
      return NULL;
    }
    PyObject *nj = PyLong_FromLongLong(-1);
    if (!nj) {
      Py_DECREF(empty);
      Py_DECREF(res);
      return NULL;
    }
    PyTuple_SET_ITEM(res, 0, nj);
    PyTuple_SET_ITEM(res, 1, empty);
    return res;
  }

  size_t ne = (size_t)n_edge;
  size_t cap = ne + 1;
  /* Layout (8-byte aligned first): lo_cp[ne], hi_cp[ne], step_ticks[cap],
   * step_edges[cap], step_hops[cap], cls_cp[ne], step_fusions[cap] */
  size_t bytes = (2 * ne + cap) * sizeof(int64_t) +
                 2 * cap * sizeof(int32_t) + (ne + cap) * sizeof(uint8_t);
  char *scratch = (char *)malloc(bytes);
  if (!scratch) {
    PyErr_NoMemory();
    goto fail8;
  }
  int64_t *lo_cp = (int64_t *)scratch;
  int64_t *hi_cp = lo_cp + ne;
  int64_t *step_ticks = hi_cp + ne;
  int32_t *step_edges = (int32_t *)(step_ticks + cap);
  int32_t *step_hops = step_edges + cap;
  uint8_t *cls_cp = (uint8_t *)(step_hops + cap);
  uint8_t *step_fusions = cls_cp + ne;

  memcpy(lo_cp, b_lo.buf, ne * sizeof(int64_t));
  memcpy(hi_cp, b_hi.buf, ne * sizeof(int64_t));
  memcpy(cls_cp, b_cls.buf, ne * sizeof(uint8_t));

  int32_t step_count = 0;
  int64_t joined_at = -1;
  int32_t status = 0;

  Py_BEGIN_ALLOW_THREADS
  status = union_find_extra_growth(
      n_det, n_edge, (const int32_t *)b_epa.buf, (const int32_t *)b_epb.buf,
      (const int64_t *)b_len.buf, parity, (const uint8_t *)b_syn.buf,
      limit_ticks, cls_cp, lo_cp, hi_cp, step_edges, step_hops, step_ticks,
      step_fusions, &step_count, &joined_at);
  Py_END_ALLOW_THREADS

  if (status != 0) {
    free(scratch);
    PyErr_Format(PyExc_RuntimeError,
                 "union_find_extra_growth failed with status %d", (int)status);
    goto fail8;
  }

  PyObject *steps = build_steps_tuple(step_count, step_edges, step_hops,
                                      step_ticks, step_fusions, growth_step_cls);
  free(scratch);
  if (!steps) goto fail8;

  PyObject *joined_obj = PyLong_FromLongLong((long long)joined_at);
  if (!joined_obj) {
    Py_DECREF(steps);
    goto fail8;
  }
  PyObject *res = PyTuple_New(2);
  if (!res) {
    Py_DECREF(steps);
    Py_DECREF(joined_obj);
    goto fail8;
  }
  PyTuple_SET_ITEM(res, 0, joined_obj);
  PyTuple_SET_ITEM(res, 1, steps);

  PyBuffer_Release(&b_hi);
  PyBuffer_Release(&b_lo);
  PyBuffer_Release(&b_cls);
  PyBuffer_Release(&b_syn);
  PyBuffer_Release(&b_par);
  PyBuffer_Release(&b_len);
  PyBuffer_Release(&b_epb);
  PyBuffer_Release(&b_epa);
  return res;

fail8:
  PyBuffer_Release(&b_hi);
fail7:
  PyBuffer_Release(&b_lo);
fail6:
  PyBuffer_Release(&b_cls);
fail5:
  PyBuffer_Release(&b_syn);
fail4:
  PyBuffer_Release(&b_par);
fail3:
  PyBuffer_Release(&b_len);
fail2:
  PyBuffer_Release(&b_epb);
fail1:
  PyBuffer_Release(&b_epa);
fail0:
  return NULL;
}

static PyMethodDef uf_methods[] = {
    {"decode", (PyCFunction)(void (*)(void))py_uf_decode, METH_FASTCALL,
     "Zero-dep C-API wrapper around union_find_decode (+ optional C residual check)."},
    {"cluster_gap", (PyCFunction)(void (*)(void))py_cluster_gap, METH_FASTCALL,
     "Zero-dep C-API wrapper around union_find_cluster_gap (+ C boundary filter)."},
    {"extra_growth", (PyCFunction)(void (*)(void))py_extra_growth, METH_FASTCALL,
     "Zero-dep C-API wrapper around union_find_extra_growth."},
    {NULL, NULL, 0, NULL},
};

static struct PyModuleDef uf_module = {
    PyModuleDef_HEAD_INIT,
    "_uf_cext",
    "Portable CPython C-API binding to union_find.c and cluster_gap.c.",
    -1,
    uf_methods,
    NULL,
    NULL,
    NULL,
    NULL,
};

PyMODINIT_FUNC PyInit__uf_cext(void) { return PyModule_Create(&uf_module); }
