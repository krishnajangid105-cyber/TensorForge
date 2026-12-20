#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <cstring>
#include <optional>
#include <string_view>
#include <string>

#include "autograd/engine.hpp"
#include "autograd/functions.hpp"
#include "compiler/ir.hpp"
#include "core/random.hpp"
#include "core/tensor.hpp"
#include "ops/elementwise.hpp"
#include "ops/gemm.hpp"
#include "ops/index.hpp"
#include "ops/optim.hpp"
#include "ops/quant.hpp"

namespace py = pybind11;
using tf::DType;
using tf::Shape;
using tf::Storage;
using tf::Tensor;

namespace {

py::dtype numpy_dtype(DType dtype) {
  switch (dtype) {
    case DType::Float32:
      return py::dtype::of<float>();
    case DType::Int32:
      return py::dtype::of<std::int32_t>();
    case DType::Int8:
      return py::dtype::of<std::int8_t>();
  }
  throw std::invalid_argument("unknown dtype");
}

DType dtype_from_array(const py::array& arr) {
  if (py::isinstance<py::array_t<float>>(arr)) return DType::Float32;
  if (py::isinstance<py::array_t<std::int32_t>>(arr)) return DType::Int32;
  if (py::isinstance<py::array_t<std::int8_t>>(arr)) return DType::Int8;
  throw py::type_error("from_numpy supports float32, int32 and int8 arrays; convert with astype first");
}

// Zero-copy for any strided layout, including negative strides. Read-only
// inputs are copied so writes through the tensor can never fault.
Tensor from_numpy(py::array arr) {
  const DType dtype = dtype_from_array(arr);
  if (!arr.writeable()) arr = py::array(arr.attr("copy")());
  const auto isz = static_cast<py::ssize_t>(tf::itemsize(dtype));

  Shape shape(static_cast<std::size_t>(arr.ndim()));
  Shape strides(static_cast<std::size_t>(arr.ndim()));
  for (py::ssize_t i = 0; i < arr.ndim(); ++i) {
    if (arr.strides(i) % isz != 0) {
      throw py::value_error("array strides must be a multiple of the element size");
    }
    shape[static_cast<std::size_t>(i)] = arr.shape(i);
    strides[static_cast<std::size_t>(i)] = arr.strides(i) / isz;
  }

  auto* keepalive = new py::object(arr);
  auto release = [keepalive] {
    py::gil_scoped_acquire gil;
    delete keepalive;
  };
  auto storage = Storage::wrap_external(arr.mutable_data(), static_cast<std::size_t>(arr.nbytes()),
                                        std::move(release));
  return Tensor::from_storage(std::move(storage), std::move(shape), std::move(strides), 0, dtype);
}

py::array to_numpy(const Tensor& t) {
  const auto isz = static_cast<py::ssize_t>(tf::itemsize(t.dtype()));
  std::vector<py::ssize_t> byte_strides;
  bool broadcasted = false;
  for (std::size_t i = 0; i < t.strides().size(); ++i) {
    byte_strides.push_back(t.strides()[i] * isz);
    broadcasted = broadcasted || (t.strides()[i] == 0 && t.shape()[i] > 1);
  }
  auto* holder = new std::shared_ptr<Storage>(t.storage());
  py::capsule base(holder, [](void* p) { delete static_cast<std::shared_ptr<Storage>*>(p); });
  py::array arr(numpy_dtype(t.dtype()), std::vector<py::ssize_t>(t.shape().begin(), t.shape().end()),
                byte_strides, t.data_ptr(), base);
  if (broadcasted) arr.attr("setflags")(py::arg("write") = false);
  return arr;
}

std::optional<std::int64_t> optional_index(const py::object& value) {
  if (value.is_none()) return std::nullopt;
  return py::cast<std::int64_t>(value);
}

Tensor getitem(const Tensor& t, const py::object& key) {
  const py::tuple items = py::isinstance<py::tuple>(key) ? py::reinterpret_borrow<py::tuple>(key)
                                                         : py::make_tuple(key);
  std::int64_t consumed = 0;
  bool has_ellipsis = false;
  for (const py::handle item : items) {
    if (item.is_none()) continue;
    if (item.ptr() == Py_Ellipsis) {
      if (has_ellipsis) throw py::index_error("an index can only have a single ellipsis");
      has_ellipsis = true;
    } else {
      ++consumed;
    }
  }
  if (consumed > t.ndim()) throw py::index_error("too many indices for tensor");

  Tensor out = t;
  std::int64_t dim = 0;
  for (const py::handle item : items) {
    if (item.is_none()) {
      out = tf::autograd::unsqueeze(out, dim++);
    } else if (item.ptr() == Py_Ellipsis) {
      dim += t.ndim() - consumed;
    } else if (py::isinstance<py::slice>(item)) {
      const auto slice = py::reinterpret_borrow<py::object>(item);
      const auto step = optional_index(slice.attr("step")).value_or(1);
      if (step == 0) throw py::value_error("slice step cannot be zero");
      out = tf::autograd::slice(out, dim++, optional_index(slice.attr("start")),
                                optional_index(slice.attr("stop")), step);
    } else if (PyIndex_Check(item.ptr())) {
      out = tf::autograd::select(out, dim, py::cast<std::int64_t>(item));
    } else {
      throw py::index_error("only integers, slices, None and Ellipsis are valid indices");
    }
  }
  return out;
}

py::tuple to_tuple(const Shape& values) { return py::tuple(py::cast(values)); }

Tensor as_tensor(const py::handle& value) {
  if (py::isinstance<Tensor>(value)) return py::cast<Tensor>(value);
  if (py::isinstance<py::float_>(value) || PyLong_Check(value.ptr())) {
    return Tensor::full({}, py::cast<double>(value));
  }
  throw py::type_error("operand must be a Tensor or a Python number");
}

std::vector<std::int64_t> parse_dims(const py::object& dim) {
  if (dim.is_none()) return {};
  if (PyIndex_Check(dim.ptr())) return {py::cast<std::int64_t>(dim)};
  return py::cast<std::vector<std::int64_t>>(dim);
}

using BinaryFn = Tensor (*)(const Tensor&, const Tensor&);
using UnaryFn = Tensor (*)(const Tensor&);
using ReduceFn = Tensor (*)(const Tensor&, const std::vector<std::int64_t>&, bool);

}  // namespace

PYBIND11_MODULE(_tensorforge, m) {
  m.doc() = "TensorForge C++ core";

  py::enum_<DType>(m, "DType")
      .value("float32", DType::Float32)
      .value("int32", DType::Int32)
      .value("int8", DType::Int8);

  auto tensor_cls = py::class_<Tensor>(m, "Tensor", py::dynamic_attr())
      .def_property_readonly("shape", [](const Tensor& t) { return to_tuple(t.shape()); })
      .def_property_readonly("strides", [](const Tensor& t) { return to_tuple(t.strides()); })
      .def_property_readonly("offset", &Tensor::offset)
      .def_property_readonly("dtype", &Tensor::dtype)
      .def_property_readonly("ndim", &Tensor::ndim)
      .def_property_readonly("T", [](const Tensor& t) {
        std::vector<std::int64_t> dims(static_cast<std::size_t>(t.ndim()));
        for (std::size_t i = 0; i < dims.size(); ++i) dims[i] = static_cast<std::int64_t>(dims.size() - 1 - i);
        return tf::autograd::permute(t, dims);
      })
      .def_property("requires_grad", &Tensor::requires_grad, &Tensor::set_requires_grad)
      .def_property("grad",
                    [](const Tensor& t) -> py::object {
                      const Tensor g = t.grad();
                      return g.defined() ? py::cast(g) : py::none();
                    },
                    [](Tensor& t, const py::object& value) {
                      t.set_grad(value.is_none() ? Tensor() : py::cast<Tensor>(value));
                    })
      .def_property_readonly("is_leaf", &Tensor::is_leaf)
      .def_property_readonly("grad_fn",
                             [](const Tensor& t) -> py::object {
                               return t.grad_fn() ? py::object(py::str(t.grad_fn()->name())) : py::none();
                             })
      .def("detach", &Tensor::detach)
      .def("backward",
           [](const Tensor& t, const py::object& gradient, bool retain_graph) {
             tf::autograd::backward(t, gradient.is_none() ? Tensor() : py::cast<Tensor>(gradient), retain_graph);
           },
           py::arg("gradient") = py::none(), py::arg("retain_graph") = false)
      .def("numel", &Tensor::numel)
      .def("size", &Tensor::size, py::arg("dim"))
      .def("is_contiguous", &Tensor::is_contiguous)
      .def("data_ptr", [](const Tensor& t) { return reinterpret_cast<std::uintptr_t>(t.data_ptr()); })
      .def("shares_storage_with", &Tensor::shares_storage_with)
      .def("numpy", &to_numpy)
      .def("item",
           [](const Tensor& t) -> py::object {
             if (t.numel() != 1) throw py::value_error("item() requires a single-element tensor");
             switch (t.dtype()) {
               case DType::Float32:
                 return py::float_(*t.data<float>());
               case DType::Int32:
                 return py::int_(*t.data<std::int32_t>());
               case DType::Int8:
                 return py::int_(*t.data<std::int8_t>());
             }
             throw std::invalid_argument("unknown dtype");
           })
      .def("view", [](const Tensor& t, Shape shape) { return tf::autograd::view(t, std::move(shape)); }, py::arg("shape"))
      .def("reshape", [](const Tensor& t, Shape shape) { return tf::autograd::reshape(t, std::move(shape)); }, py::arg("shape"))
      .def("transpose", &tf::autograd::transpose, py::arg("dim0"), py::arg("dim1"))
      .def("permute", &tf::autograd::permute, py::arg("dims"))
      .def("select", &tf::autograd::select, py::arg("dim"), py::arg("index"))
      .def("unsqueeze", &tf::autograd::unsqueeze, py::arg("dim"))
      .def("squeeze", &tf::autograd::squeeze, py::arg("dim") = py::none())
      .def("broadcast_to", &tf::autograd::expand, py::arg("shape"))
      .def("contiguous", &tf::autograd::contiguous)
      .def("clone", &tf::autograd::clone)
      .def("__getitem__", &getitem)
      .def("__len__",
           [](const Tensor& t) {
             if (t.ndim() == 0) throw py::type_error("len() of a 0-d tensor");
             return t.size(0);
           })
      .def("__repr__", [](const Tensor& t) {
        return "tensor(" + std::string(py::repr(to_numpy(t))) + ", dtype=" + tf::dtype_name(t.dtype()) +
               (t.requires_grad() ? ", requires_grad=True)" : ")");
      });


  py::enum_<tf::ops::GemmBackend>(m, "GemmBackend")
      .value("naive", tf::ops::GemmBackend::Naive)
      .value("tiled", tf::ops::GemmBackend::Tiled)
      .value("simd_omp", tf::ops::GemmBackend::SimdOmp);

  const auto bind_binary = [&](const char* name, BinaryFn fn, const char* dunder, const char* rdunder) {
    m.def(name, [fn](const py::object& a, const py::object& b) { return fn(as_tensor(a), as_tensor(b)); });
    tensor_cls.def(dunder, [fn](const Tensor& a, const py::object& b) { return fn(a, as_tensor(b)); });
    tensor_cls.def(rdunder, [fn](const Tensor& a, const py::object& b) { return fn(as_tensor(b), a); });
  };
  bind_binary("add", &tf::autograd::add, "__add__", "__radd__");
  bind_binary("sub", &tf::autograd::sub, "__sub__", "__rsub__");
  bind_binary("mul", &tf::autograd::mul, "__mul__", "__rmul__");
  bind_binary("div", &tf::autograd::div, "__truediv__", "__rtruediv__");
  tensor_cls.def("__neg__", [](const Tensor& a) { return tf::autograd::neg(a); });

  const auto bind_unary = [&](const char* name, UnaryFn fn) {
    m.def(name, fn, py::arg("x"));
    tensor_cls.def(name, fn);
  };
  bind_unary("exp", &tf::autograd::exp);
  bind_unary("log", &tf::autograd::log);
  bind_unary("tanh", &tf::autograd::tanh);
  bind_unary("relu", &tf::autograd::relu);
  bind_unary("silu", &tf::autograd::silu);
  bind_unary("gelu", &tf::autograd::gelu);

  const auto bind_reduce = [&](const char* name, ReduceFn fn) {
    const auto impl = [fn](const Tensor& t, const py::object& dim, bool keepdim) {
      return fn(t, parse_dims(dim), keepdim);
    };
    m.def(name, impl, py::arg("x"), py::arg("dim") = py::none(), py::arg("keepdim") = false);
    tensor_cls.def(name, impl, py::arg("dim") = py::none(), py::arg("keepdim") = false);
  };
  bind_reduce("sum", &tf::autograd::sum);
  bind_reduce("mean", &tf::autograd::mean);
  bind_reduce("max", &tf::autograd::max);

  const auto matmul = [](const Tensor& a, const Tensor& b, tf::ops::GemmBackend backend) {
    return tf::autograd::matmul(a, b, backend);
  };
  m.def("matmul", matmul, py::arg("a"), py::arg("b"), py::arg("backend") = tf::ops::GemmBackend::SimdOmp);
  tensor_cls.def("matmul", matmul, py::arg("other"), py::arg("backend") = tf::ops::GemmBackend::SimdOmp);
  tensor_cls.def("__matmul__", [](const Tensor& a, const Tensor& b) { return tf::autograd::matmul(a, b); });

  tensor_cls.def(
      "copy_",
      [](Tensor& t, const Tensor& src) -> Tensor& {
        tf::ops::copy_(t, src);
        return t;
      },
      py::arg("src"), py::return_value_policy::reference_internal);

  m.def("manual_seed", &tf::manual_seed, py::arg("seed"));
  m.def("rand", [](Shape shape) { return tf::rand(shape); }, py::arg("shape"));
  m.def("randn", [](Shape shape) { return tf::randn(shape); }, py::arg("shape"));
  m.def("randint", [](std::int32_t low, std::int32_t high, Shape shape) { return tf::randint(low, high, shape); },
        py::arg("low"), py::arg("high"), py::arg("shape"));
  m.def("randperm", &tf::randperm, py::arg("n"));
  m.def("index_select", &tf::ops::index_select, py::arg("x"), py::arg("indices"));
  m.def("arange", &tf::ops::arange, py::arg("n"));
  m.def("cat",
        [](const std::vector<Tensor>& tensors, std::int64_t dim) { return tf::ops::cat(tensors, dim); },
        py::arg("tensors"), py::arg("dim") = 0);
  m.def("gather_windows", &tf::ops::gather_windows, py::arg("data"), py::arg("starts"), py::arg("length"),
        py::arg("offset") = 0);
  m.def("multinomial", &tf::multinomial, py::arg("weights"));
  tensor_cls.def("tobytes", [](const Tensor& t) {
    const Tensor c = t.contiguous();
    return py::bytes(static_cast<const char*>(c.data_ptr()), static_cast<std::size_t>(c.numel()) * tf::itemsize(c.dtype()));
  });
  m.def(
      "from_bytes",
      [](const py::bytes& payload, Shape shape, DType dtype) {
        Tensor out = Tensor::empty(shape, dtype);
        const std::string_view view = payload;
        if (view.size() != static_cast<std::size_t>(out.numel()) * tf::itemsize(dtype)) {
          throw py::value_error("byte count does not match shape and dtype");
        }
        std::memcpy(out.data_ptr(), view.data(), view.size());
        return out;
      },
      py::arg("data"), py::arg("shape"), py::arg("dtype") = DType::Float32);
  m.def("argmax", &tf::ops::argmax_last, py::arg("x"));
  m.def("count_equal", &tf::ops::count_equal, py::arg("a"), py::arg("b"));
  m.def("causal_mask", &tf::ops::causal_mask, py::arg("size"), py::arg("masked_value") = -1e9);

  m.def("conv2d", &tf::autograd::conv2d, py::arg("x"), py::arg("weight"), py::arg("stride") = 1,
        py::arg("padding") = 0);
  m.def("max_pool2d", &tf::autograd::max_pool2d, py::arg("x"), py::arg("kernel_size"), py::arg("stride") = 0);
  m.def("embedding", &tf::autograd::embedding, py::arg("weight"), py::arg("indices"));
  m.def("layer_norm", &tf::autograd::layer_norm, py::arg("x"), py::arg("weight"), py::arg("bias"),
        py::arg("eps") = 1e-5);

  m.def("sgd_step", &tf::ops::sgd_step, py::arg("param"), py::arg("grad"), py::arg("momentum_buf"), py::arg("lr"),
        py::arg("momentum"), py::arg("weight_decay"));
  m.def("adamw_step", &tf::ops::adamw_step, py::arg("param"), py::arg("grad"), py::arg("exp_avg"),
        py::arg("exp_avg_sq"), py::arg("lr"), py::arg("beta1"), py::arg("beta2"), py::arg("eps"),
        py::arg("weight_decay"), py::arg("step"));

  // Copies a bytes-like object of unsigned 8-bit values (e.g. raw dataset
  // files) into a new tensor, optionally scaling when the target is float32.
  m.def(
      "from_u8",
      [](const py::buffer& buffer, Shape shape, DType dtype, double scale) {
        const py::buffer_info info = buffer.request();
        if (info.itemsize != 1) throw py::value_error("from_u8 expects a buffer of single bytes");
        Tensor out = Tensor::empty(shape, dtype);
        if (static_cast<std::int64_t>(info.size) != out.numel()) throw py::value_error("buffer size does not match shape");
        const auto* src = static_cast<const std::uint8_t*>(info.ptr);
        if (dtype == DType::Float32) {
          float* dst = out.data<float>();
          for (std::int64_t i = 0; i < out.numel(); ++i) dst[i] = static_cast<float>(src[i] * scale);
        } else if (dtype == DType::Int32) {
          std::int32_t* dst = out.data<std::int32_t>();
          for (std::int64_t i = 0; i < out.numel(); ++i) dst[i] = src[i];
        } else {
          throw py::value_error("from_u8 supports float32 and int32 targets");
        }
        return out;
      },
      py::arg("buffer"), py::arg("shape"), py::arg("dtype") = DType::Float32, py::arg("scale") = 1.0);

  using tf::compiler::Graph;
  using tf::compiler::Tracer;
  py::class_<Graph>(m, "Graph")
      .def("run", &Graph::run, py::arg("inputs"))
      .def("dump", &Graph::dump)
      .def("op_counts", &Graph::op_counts)
      .def("num_nodes", [](const Graph& g) { return g.nodes.size(); })
      .def("optimize", [](Graph& g) {
        const auto stats = tf::compiler::optimize(g);
        py::dict d;
        d["simplified"] = stats.simplified;
        d["folded"] = stats.folded;
        d["removed"] = stats.removed;
        d["fused_matmul"] = stats.fused_matmul;
        d["fused_elementwise"] = stats.fused_elementwise;
        d["elementwise_absorbed"] = stats.elementwise_absorbed;
        return d;
      });

  py::class_<Tracer>(m, "Tracer")
      .def(py::init<>())
      .def("start", &Tracer::start)
      .def("stop", &Tracer::stop)
      .def("input", &Tracer::input, py::arg("tensor"))
      .def("output", &Tracer::output, py::arg("tensor"))
      .def("graph", &Tracer::graph)
      .def("__enter__", [](Tracer& t) -> Tracer& {
        t.start();
        return t;
      }, py::return_value_policy::reference_internal)
      .def("__exit__", [](Tracer& t, const py::args&) { t.stop(); });

  const auto optional_tensor = [](const py::object& value) {
    return value.is_none() ? Tensor() : py::cast<Tensor>(value);
  };
  m.def("quantize",
        [](const Tensor& x, std::optional<std::int64_t> axis) {
          const auto q = axis ? tf::ops::quantize_per_channel(x, *axis) : tf::ops::quantize_per_tensor(x);
          return py::make_tuple(q.values, q.scales);
        },
        py::arg("x"), py::arg("axis") = py::none());
  m.def("dequantize", &tf::ops::dequantize, py::arg("q"), py::arg("scales"), py::arg("axis") = py::none());
  m.def("int8_matmul", &tf::ops::int8_matmul_i32, py::arg("a"), py::arg("b_t"));
  m.def("qmatmul",
        [optional_tensor](const Tensor& a, float a_scale, const Tensor& b_t, const Tensor& b_scale,
                          const py::object& bias) {
          return tf::ops::qmatmul(a, a_scale, b_t, b_scale, optional_tensor(bias));
        },
        py::arg("a"), py::arg("a_scale"), py::arg("b_t"), py::arg("b_scale"), py::arg("bias") = py::none());
  m.def("quantized_linear",
        [optional_tensor](const Tensor& x, const Tensor& wq, const Tensor& w_scale, const py::object& bias) {
          return tf::ops::quantized_linear(x, wq, w_scale, optional_tensor(bias));
        },
        py::arg("x"), py::arg("wq"), py::arg("w_scale"), py::arg("bias") = py::none());

  m.def("softmax", &tf::autograd::softmax, py::arg("x"), py::arg("dim") = -1);
  m.def("log_softmax", &tf::autograd::log_softmax, py::arg("x"), py::arg("dim") = -1);
  m.def("cross_entropy", &tf::autograd::cross_entropy, py::arg("logits"), py::arg("targets"));
  tensor_cls.def("softmax", &tf::autograd::softmax, py::arg("dim") = -1);
  m.def("is_grad_enabled", &tf::autograd::grad_enabled);
  m.def("set_grad_enabled", &tf::autograd::set_grad_enabled, py::arg("enabled"));

  m.def("from_numpy", &from_numpy, py::arg("array"));
  m.def("empty", [](Shape shape, DType dtype) { return Tensor::empty(shape, dtype); }, py::arg("shape"),
        py::arg("dtype") = DType::Float32);
  m.def("zeros", [](Shape shape, DType dtype) { return Tensor::zeros(shape, dtype); }, py::arg("shape"),
        py::arg("dtype") = DType::Float32);
  m.def("ones", [](Shape shape, DType dtype) { return Tensor::full(shape, 1.0, dtype); }, py::arg("shape"),
        py::arg("dtype") = DType::Float32);
  m.def("full", [](Shape shape, double value, DType dtype) { return Tensor::full(shape, value, dtype); },
        py::arg("shape"), py::arg("value"), py::arg("dtype") = DType::Float32);
  m.def("broadcast_shapes", [](const Shape& a, const Shape& b) { return to_tuple(tf::broadcast_shapes(a, b)); });

  m.def("arena_stats", [] {
    const auto s = tf::global_arena().stats();
    py::dict d;
    d["allocations"] = s.allocations;
    d["deallocations"] = s.deallocations;
    d["reuse_hits"] = s.reuse_hits;
    d["heap_allocations"] = s.heap_allocations;
    d["slab_bytes"] = s.slab_bytes;
    d["bytes_in_use"] = s.bytes_in_use;
    d["peak_bytes_in_use"] = s.peak_bytes_in_use;
    return d;
  });
  m.def("reset_arena_counters", [] { tf::global_arena().reset_counters(); });
}
