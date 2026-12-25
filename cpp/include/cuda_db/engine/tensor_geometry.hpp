#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

namespace cuda_db {

// Per-request tensor shapes, i.e. everything after the batch dimension.
// The layout (NCHW or NHWC) is whatever the model declares: requests arrive as
// flat floats, so nothing here needs to know which axis is the channel.
struct TensorGeometry {
    std::vector<std::int64_t> input_shape;
    std::vector<std::int64_t> output_shape;
    std::size_t input_elems = 0;
    std::size_t output_elems = 0;
};

// What the operator configured. Empty/zero means "take it from the model".
// Values that are set are checked against the model rather than trusted.
struct GeometryRequest {
    std::vector<std::int64_t> input_shape;
    std::size_t input_elems = 0;
    std::size_t output_elems = 0;
};

// Reconciles a model's declared shapes with the configuration. Model shapes
// include the leading batch dimension and use a negative value for a dynamic
// one, as ONNX Runtime reports them. An empty output shape means "undeclared".
//
// Free of ONNX Runtime types so it can be unit-tested without a GPU build.
// Throws InferenceError, with a message saying what to change, when the model
// cannot be served as configured. In particular a model exported with a fixed
// batch size is accepted only if every bucket is exactly that size.
TensorGeometry resolve_geometry(const std::vector<std::int64_t>& model_input,
                                const std::vector<std::int64_t>& model_output,
                                const GeometryRequest& request,
                                const std::vector<std::size_t>& batch_buckets);

// Batch sizes worth keeping ready for a scheduler that emits 1..max_batch_size:
// the powers of two below it, then the maximum itself.
std::vector<std::size_t> standard_batch_sizes(std::size_t max_batch_size);

// Narrows the buckets for a model exported with a fixed batch size equal to the
// largest one: every batch must then be padded to exactly that. Any other fixed
// size is left for resolve_geometry() to reject.
std::vector<std::size_t> fit_buckets_to_model(const std::vector<std::int64_t>& model_input,
                                              std::vector<std::size_t> batch_buckets);

}  // namespace cuda_db
