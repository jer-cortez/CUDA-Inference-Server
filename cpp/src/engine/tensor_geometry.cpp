#include "cuda_db/engine/tensor_geometry.hpp"

#include <algorithm>
#include <limits>
#include <string>

#include "cuda_db/engine/execution_engine.hpp"

namespace cuda_db {

namespace {

std::string describe(const std::vector<std::int64_t>& shape) {
    std::string out = "[";
    for (std::size_t i = 0; i < shape.size(); ++i) {
        out += (i == 0 ? "" : ", ") + (shape[i] < 0 ? std::string("?") : std::to_string(shape[i]));
    }
    return out + "]";
}

// Element count of a fully known shape. Checked because the result sizes
// buffers: a wrapped product would allocate too little and then overrun it.
std::size_t element_count(const std::vector<std::int64_t>& shape, const char* what) {
    constexpr std::size_t kMax = std::numeric_limits<std::size_t>::max() / sizeof(float);
    std::size_t count = 1;
    for (const std::int64_t dim : shape) {
        if (dim <= 0) {
            throw InferenceError(std::string(what) + " shape " + describe(shape) +
                                 " must contain only positive dimensions");
        }
        if (static_cast<std::uint64_t>(dim) > kMax / count) {
            throw InferenceError(std::string(what) + " shape " + describe(shape) + " is too large");
        }
        count *= static_cast<std::size_t>(dim);
    }
    return count;
}

void check_batch_dimension(std::int64_t batch, const char* what,
                           const std::vector<std::size_t>& buckets) {
    if (batch < 0) {
        return;
    }
    const bool matches =
        !buckets.empty() && std::all_of(buckets.begin(), buckets.end(), [&](std::size_t bucket) {
            return bucket == static_cast<std::uint64_t>(batch);
        });
    if (!matches) {
        throw InferenceError("model " + std::string(what) + " has a fixed batch size of " +
                             std::to_string(batch) +
                             "; re-export it with a dynamic batch dimension, or set "
                             "max_batch_size to exactly that value");
    }
}

std::vector<std::int64_t> resolve_input(const std::vector<std::int64_t>& model_row,
                                        const std::vector<std::int64_t>& requested) {
    if (requested.empty()) {
        if (std::any_of(model_row.begin(), model_row.end(),
                        [](std::int64_t dim) { return dim < 0; })) {
            throw InferenceError("model input shape " + describe(model_row) +
                                 " (without batch) has dynamic dimensions; set input_shape "
                                 "to the size to serve");
        }
        return model_row;
    }
    bool compatible = requested.size() == model_row.size();
    for (std::size_t i = 0; compatible && i < requested.size(); ++i) {
        compatible = model_row[i] < 0 || model_row[i] == requested[i];
    }
    if (!compatible) {
        throw InferenceError("configured input_shape " + describe(requested) +
                             " does not match the model's " + describe(model_row) +
                             " (without batch)");
    }
    return requested;
}

std::vector<std::int64_t> resolve_output(std::vector<std::int64_t> row, bool declared,
                                         std::size_t requested_elems) {
    if (!declared) {
        if (requested_elems == 0) {
            throw InferenceError("model does not declare its output shape; set output_elems");
        }
        return {static_cast<std::int64_t>(requested_elems)};
    }
    const auto is_dynamic = [](std::int64_t dim) { return dim < 0; };
    const auto unknown = std::find_if(row.begin(), row.end(), is_dynamic);
    if (unknown == row.end()) {
        return row;
    }
    // One unknown dimension can be solved for from the configured total.
    if (requested_elems == 0 || std::count_if(row.begin(), row.end(), is_dynamic) != 1) {
        throw InferenceError("model output shape " + describe(row) +
                             " (without batch) is not fully known; export a fixed number of "
                             "classes, or set output_elems if only one dimension is dynamic");
    }
    const std::string original = describe(row);
    *unknown = 1;
    const std::size_t known = element_count(row, "model output");
    if (requested_elems % known != 0) {
        throw InferenceError("configured output_elems " + std::to_string(requested_elems) +
                             " does not fit the model's output shape " + original);
    }
    *unknown = static_cast<std::int64_t>(requested_elems / known);
    return row;
}

void check_configured(const char* name, std::size_t configured, std::size_t actual) {
    if (configured != 0 && configured != actual) {
        throw InferenceError("configured " + std::string(name) + " " +
                             std::to_string(configured) + " does not match the model's " +
                             std::to_string(actual));
    }
}

}  // namespace

TensorGeometry resolve_geometry(const std::vector<std::int64_t>& model_input,
                                const std::vector<std::int64_t>& model_output,
                                const GeometryRequest& request,
                                const std::vector<std::size_t>& batch_buckets) {
    if (model_input.size() < 2) {
        throw InferenceError("model input shape " + describe(model_input) +
                             " must have a batch dimension followed by the image dimensions");
    }
    check_batch_dimension(model_input.front(), "input", batch_buckets);
    const bool output_declared = !model_output.empty();
    if (output_declared) {
        check_batch_dimension(model_output.front(), "output", batch_buckets);
    }

    TensorGeometry geometry;
    geometry.input_shape =
        resolve_input({model_input.begin() + 1, model_input.end()}, request.input_shape);
    geometry.output_shape = resolve_output(
        output_declared ? std::vector<std::int64_t>{model_output.begin() + 1, model_output.end()}
                        : std::vector<std::int64_t>{},
        output_declared, request.output_elems);
    geometry.input_elems = element_count(geometry.input_shape, "input");
    geometry.output_elems = element_count(geometry.output_shape, "output");
    check_configured("input_elems", request.input_elems, geometry.input_elems);
    check_configured("output_elems", request.output_elems, geometry.output_elems);
    return geometry;
}

std::vector<std::size_t> standard_batch_sizes(std::size_t max_batch_size) {
    std::vector<std::size_t> sizes;
    for (std::size_t size = 1; size < max_batch_size; size *= 2) {
        sizes.push_back(size);
        if (size > max_batch_size / 2) {
            break;  // Doubling again would pass the maximum, or wrap.
        }
    }
    sizes.push_back(max_batch_size);
    return sizes;
}

std::vector<std::size_t> fit_buckets_to_model(const std::vector<std::int64_t>& model_input,
                                              std::vector<std::size_t> batch_buckets) {
    if (!model_input.empty() && !batch_buckets.empty() && model_input.front() > 0 &&
        static_cast<std::uint64_t>(model_input.front()) == batch_buckets.back()) {
        return {batch_buckets.back()};
    }
    return batch_buckets;
}

}  // namespace cuda_db
