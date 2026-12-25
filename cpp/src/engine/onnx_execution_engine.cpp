#include "cuda_db/engine/onnx_execution_engine.hpp"

#include <algorithm>
#include <cstring>
#include <utility>

#include <cuda_runtime.h>
#include <onnxruntime_cxx_api.h>

#include "cuda_db/kernels/normalize.cuh"
#include "cuda_db/memory/cuda_error.hpp"
#include "cuda_db/memory/device_buffer.hpp"
#include "cuda_db/memory/pinned_buffer.hpp"

namespace cuda_db {

// Holds every ONNX Runtime type, so onnxruntime_cxx_api.h stays out of the
// public header and callers built without ORT can still include it.
struct OnnxExecutionEngine::Impl {
    Ort::Env env;
    Ort::SessionOptions session_options;
    // One per entry in batch_buckets, in the same order, so each session only
    // ever sees one shape and keeps its plan. Never empty after construction.
    std::vector<Ort::Session> sessions;
    Ort::MemoryInfo memory_info{nullptr};

    // Device-resident path. cuda_memory_info describes device memory to ORT so
    // an Ort::Value can be built over a pointer we allocated ourselves.
    Ort::MemoryInfo cuda_memory_info{nullptr};
    PinnedBuffer host_input;
    PinnedBuffer host_output;
    DeviceBuffer device_input;
    DeviceBuffer device_output;
    // Only populated when normalize_on_device is set; a handful of floats,
    // uploaded once rather than per batch.
    DeviceBuffer device_mean;
    DeviceBuffer device_stddev;
    // Copies run on a dedicated non-blocking stream, synchronized around
    // Session::Run. ORT schedules on its own stream, so sharing one would mean
    // handing it user_compute_stream -- more coupling than the copies save.
    cudaStream_t stream = nullptr;

    // No AllocatedStringPtr members here: that type is a unique_ptr with a
    // stateful deleter (it carries the OrtAllocator*), so it has no default
    // constructor and cannot be a default-initialized member. The model's
    // input/output names are copied into std::string in the constructor
    // instead, and the allocated originals are released right after.
    Impl() : env{ORT_LOGGING_LEVEL_WARNING, "cuda_db"} {}

    Ort::Session& session_for(std::size_t padded_batch, const std::vector<std::size_t>& buckets);

    ~Impl() {
        if (stream != nullptr) {
            cudaStreamDestroy(stream);
        }
    }
};

namespace {

// ORT reports failures by throwing Ort::Exception. Callers of this project
// only know about InferenceError, so translate at the boundary rather than
// leaking a third-party exception type through IExecutionEngine.
template <class Fn>
auto translate_ort_errors(const char* what, Fn&& fn) -> decltype(fn()) {
    try {
        return fn();
    } catch (const Ort::Exception& e) {
        throw InferenceError(std::string(what) + ": " + e.what());
    }
}

// Prepends the batch dimension to a per-request shape.
std::vector<std::int64_t> with_batch(std::size_t batch, const std::vector<std::int64_t>& row) {
    std::vector<std::int64_t> shape;
    shape.reserve(row.size() + 1);
    shape.push_back(static_cast<std::int64_t>(batch));
    shape.insert(shape.end(), row.begin(), row.end());
    return shape;
}

}  // namespace

/**
 * @brief Loads the model and creates a CUDA-backed inference session.
 * @details Appends the CUDA execution provider before creating the session.
 * When `options.require_cuda` is set and this ORT build has no
 * CUDAExecutionProvider compiled in, construction fails rather than silently
 * running on CPU -- a fallback would still produce correct predictions, so
 * nothing downstream would notice until the throughput benchmark came out
 * meaningless. This catches the "CPU-only ORT tarball was downloaded" mistake;
 * it does not prove every operator was placed on the GPU at run time.
 *
 * Input/output names are queried from the model rather than hardcoded, so a
 * re-export that renames them does not silently break binding.
 *
 * @param options Model path, device id, and the CUDA-required flag.
 * @throws InferenceError If the model path is empty, the model fails to load,
 * or CUDA was required but not resolved.
 */
OnnxExecutionEngine::OnnxExecutionEngine(Options options)
    : options_{std::move(options)}, impl_{std::make_unique<Impl>()} {
    if (options_.model_path.empty()) {
        throw InferenceError("OnnxExecutionEngine: model_path is empty");
    }

    translate_ort_errors("failed to initialize ONNX Runtime session", [&] {
        // Value-initialized: this is a C struct, and default-initialization
        // would leave arena/cudnn/stream fields holding garbage that gets
        // handed straight to the provider.
        OrtCUDAProviderOptions cuda_options{};
        cuda_options.device_id = options_.device_id;

        // Critical for a dynamic batcher, and NOT the value {} gives us:
        // OrtCudnnConvAlgoSearchExhaustive is enum 0, so zero-initialization
        // silently selects an exhaustive cuDNN algorithm benchmark that re-runs
        // for every new input shape. A batch-size-1 server sees one shape and
        // pays it once; this server produces a different shape per batch size,
        // so the search fires repeatedly during serving and costs far more than
        // batching saves -- measured at 0.1-0.7x the throughput of batch-size-1
        // before this line existed, worst where batch sizes varied most.
        // Heuristic picks an algorithm from cuDNN's cost model instead, which is
        // effectively free per shape.
        cuda_options.cudnn_conv_algo_search = OrtCudnnConvAlgoSearchHeuristic;
        impl_->session_options.AppendExecutionProvider_CUDA(cuda_options);
        impl_->session_options.SetGraphOptimizationLevel(
            GraphOptimizationLevel::ORT_ENABLE_ALL);

        // The first session also answers what the model looks like; the rest
        // are created once that has been checked.
        impl_->sessions.emplace_back(impl_->env, options_.model_path.c_str(),
                                     impl_->session_options);
        impl_->memory_info =
            Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
        return 0;
    });

    for (const std::string& provider : Ort::GetAvailableProviders()) {
        providers_.push_back(provider);
    }

    if (options_.require_cuda &&
        std::find(providers_.begin(), providers_.end(), "CUDAExecutionProvider") ==
            providers_.end()) {
        throw InferenceError(
            "ONNX Runtime resolved no CUDAExecutionProvider; the build is CPU-only. "
            "Set require_cuda=false to run anyway, but note every latency number "
            "would then be a CPU number.");
    }

    if (!std::is_sorted(options_.batch_buckets.begin(), options_.batch_buckets.end())) {
        throw InferenceError("OnnxExecutionEngine: batch_buckets must be ascending");
    }

    read_model_signature();

    if (options_.normalize_on_device) {
        // Only the bound path applies the kernel. Allowing this combination
        // would mean a silent fallback to the host path also silently skipped
        // normalization -- producing plausible, wrong predictions.
        if (!options_.use_io_binding) {
            throw InferenceError(
                "OnnxExecutionEngine: normalize_on_device requires use_io_binding");
        }
        if (options_.mean.empty() || options_.mean.size() != options_.stddev.size()) {
            throw InferenceError(
                "OnnxExecutionEngine: mean and stddev must be non-empty and equal length");
        }
        if (std::find(options_.stddev.begin(), options_.stddev.end(), 0.0F) !=
            options_.stddev.end()) {
            throw InferenceError("OnnxExecutionEngine: stddev entries must be non-zero");
        }
        if (geometry_.input_shape.front() != static_cast<std::int64_t>(options_.mean.size())) {
            throw InferenceError(
                "OnnxExecutionEngine: normalize_on_device requires a channel-first model "
                "with one mean/stddev entry per channel");
        }
    }

    create_bucket_sessions();

    if (options_.use_io_binding) {
        allocate_device_buffers();
    }

    if (options_.warm_buckets) {
        warm_buckets();
    }
}

/**
 * @brief Reads names, types and shapes from the model and fixes the geometry.
 * @details This is what makes the engine model-agnostic: image size, layout and
 * class count come from the file being served. Anything it cannot serve
 * correctly (several inputs, non-float tensors, a batch size baked in at
 * export) is refused here, at startup, instead of on the first request.
 */
void OnnxExecutionEngine::read_model_signature() {
    translate_ort_errors("failed to read the model's inputs and outputs", [&] {
        const Ort::Session& session = impl_->sessions.front();
        const std::size_t inputs = session.GetInputCount();
        const std::size_t outputs = session.GetOutputCount();
        if (inputs != 1 || outputs != 1) {
            throw InferenceError("model must have exactly one input and one output, found " +
                                 std::to_string(inputs) + " and " + std::to_string(outputs));
        }

        Ort::AllocatorWithDefaultOptions allocator;
        // Locals, not members: the std::string assignments below copy the
        // characters, so the ORT-allocated buffers can be freed on scope exit.
        const Ort::AllocatedStringPtr input = session.GetInputNameAllocated(0, allocator);
        const Ort::AllocatedStringPtr output = session.GetOutputNameAllocated(0, allocator);
        input_name_ = input.get();
        output_name_ = output.get();

        // The TypeInfo must outlive the tensor view taken from it, so it is
        // passed in by reference rather than created inside the lambda.
        const auto float_shape = [](const Ort::TypeInfo& type, const std::string& name) {
            if (type.GetONNXType() != ONNX_TYPE_TENSOR ||
                type.GetTensorTypeAndShapeInfo().GetElementType() !=
                    ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT) {
                throw InferenceError("model tensor '" + name + "' must be float32");
            }
            return type.GetTensorTypeAndShapeInfo().GetShape();
        };
        const Ort::TypeInfo input_type = session.GetInputTypeInfo(0);
        const Ort::TypeInfo output_type = session.GetOutputTypeInfo(0);

        const std::vector<std::int64_t> input_shape = float_shape(input_type, input_name_);
        options_.batch_buckets =
            fit_buckets_to_model(input_shape, std::move(options_.batch_buckets));
        geometry_ = resolve_geometry(
            input_shape, float_shape(output_type, output_name_),
            {options_.input_shape, options_.input_elems, options_.output_elems},
            options_.batch_buckets);
        options_.input_shape = geometry_.input_shape;
        options_.input_elems = geometry_.input_elems;
        options_.output_elems = geometry_.output_elems;
        return 0;
    });
}

/**
 * @brief Creates the remaining sessions, so there is one per batch bucket.
 * @details A session that cannot be created (typically GPU memory) fails
 * construction: lowering max_batch_size is the way to need fewer of them.
 */
void OnnxExecutionEngine::create_bucket_sessions() {
    translate_ort_errors("failed to create a session per batch size", [&] {
        while (impl_->sessions.size() < options_.batch_buckets.size()) {
            impl_->sessions.emplace_back(impl_->env, options_.model_path.c_str(),
                                         impl_->session_options);
        }
        return 0;
    });
}

/**
 * @brief Allocates the fixed device and pinned buffers the bound path reuses.
 * @details Everything is sized for the largest bucket, so no allocation happens
 * per request. The padded tail of the pinned input buffer is zeroed once here
 * rather than per call: padding rows never change, and only the real rows are
 * overwritten each request.
 *
 * On failure the engine falls back to the host path instead of refusing to
 * start -- a server that runs slightly slower is a better outcome than one that
 * will not serve.
 */
void OnnxExecutionEngine::allocate_device_buffers() {
    const std::size_t max_batch =
        options_.batch_buckets.empty() ? 1 : options_.batch_buckets.back();
    const std::size_t input_floats = max_batch * options_.input_elems;
    const std::size_t output_floats = max_batch * options_.output_elems;

    try {
        cuda_check(cudaSetDevice(options_.device_id), "cudaSetDevice");
        cuda_check(cudaStreamCreateWithFlags(&impl_->stream, cudaStreamNonBlocking),
                   "cudaStreamCreateWithFlags");

        impl_->host_input = PinnedBuffer{input_floats * sizeof(float)};
        impl_->host_output = PinnedBuffer{output_floats * sizeof(float)};
        impl_->device_input = DeviceBuffer{input_floats * sizeof(float)};
        impl_->device_output = DeviceBuffer{output_floats * sizeof(float)};

        std::memset(impl_->host_input.data(), 0, input_floats * sizeof(float));

        if (options_.normalize_on_device) {
            const std::size_t bytes = options_.mean.size() * sizeof(float);
            impl_->device_mean = DeviceBuffer{bytes};
            impl_->device_stddev = DeviceBuffer{bytes};
            cuda_check(cudaMemcpy(impl_->device_mean.data(), options_.mean.data(), bytes,
                                  cudaMemcpyHostToDevice),
                       "cudaMemcpy (mean)");
            cuda_check(cudaMemcpy(impl_->device_stddev.data(), options_.stddev.data(), bytes,
                                  cudaMemcpyHostToDevice),
                       "cudaMemcpy (stddev)");
        }

        impl_->cuda_memory_info = Ort::MemoryInfo("Cuda", OrtDeviceAllocator,
                                                   options_.device_id, OrtMemTypeDefault);
        io_binding_active_ = true;
    } catch (const std::exception&) {
        io_binding_active_ = false;
        // Falling back is only safe when the bound path was a pure
        // optimization. With device normalization enabled it also carries
        // correctness, and the host path would quietly serve un-normalized
        // input, so fail loudly instead.
        if (options_.normalize_on_device) {
            throw;
        }
    }
}

/**
 * @brief Runs one throwaway inference per bucket so each shape is planned.
 * @details ORT plans and allocates workspace the first time it sees an input
 * shape. Without this, the first real request at each bucket pays that cost and
 * it shows up as a latency spike in p99 rather than as startup time.
 *
 * Failures are deliberately swallowed: warmup is an optimization, and a model
 * that cannot run a given bucket will report that clearly on the first real
 * request rather than failing construction for a shape nobody may ever use.
 */
void OnnxExecutionEngine::warm_buckets() {
    for (const std::size_t bucket : options_.batch_buckets) {
        if (bucket == 0) {
            continue;
        }
        try {
            const std::vector<float> input(bucket * options_.input_elems, 0.0F);
            run_inference(input, bucket, options_.input_elems, options_.output_elems);
        } catch (const std::exception&) {
            // See above: not fatal.
        }
    }
}

// Oversized batches share the largest bucket's session and make it re-plan.
Ort::Session& OnnxExecutionEngine::Impl::session_for(
    std::size_t padded_batch, const std::vector<std::size_t>& buckets) {
    const auto bucket = std::lower_bound(buckets.begin(), buckets.end(), padded_batch);
    const auto index = static_cast<std::size_t>(bucket - buckets.begin());
    return sessions[std::min(index, sessions.size() - 1)];
}

// Defined here, not defaulted in the header, because Impl is incomplete there.
OnnxExecutionEngine::~OnnxExecutionEngine() = default;

/**
 * @brief Smallest configured bucket >= batch_size.
 * @details Returns `batch_size` unchanged when it exceeds every bucket, which
 * runs at its own shape and pays the re-plan cost rather than failing.
 */
std::size_t OnnxExecutionEngine::bucket_for(std::size_t batch_size) const {
    for (const std::size_t bucket : options_.batch_buckets) {
        if (batch_size <= bucket) {
            return bucket;
        }
    }
    return batch_size;
}

/**
 * @brief Runs one batch through the model, padded to a bucket size.
 * @details The batch is padded up to the next configured bucket and the extra
 * output rows are dropped, and that bucket's own session runs it, so each
 * session only ever sees one input shape.
 *
 * That is what makes dynamic batching viable here at all. An ORT
 * dynamic-shape session re-plans per distinct shape; feeding it the raw batch
 * size (which varies on nearly every batch) measured 15.14 ms/request against
 * 1.44 ms/request at a fixed shape on an RTX A4000 -- a 10x penalty that left
 * the batcher slower than serving requests one at a time. Padded rows waste a
 * little compute; re-planning wastes an order of magnitude more.
 *
 * The unpadded path still wraps `batched_input` without copying. The padded
 * path necessarily copies once into a zero-filled buffer.
 *
 * @param batched_input `batch_size * input_elems` already-normalized floats
 * in the model's layout. See the header's input contract -- this engine does not normalize.
 * @param batch_size Number of request rows in the batch.
 * @param input_elems Floats per input row (geometry().input_elems).
 * @param output_elems Floats per output row (geometry().output_elems).
 * @return std::vector<float> `batch_size * output_elems` logits, row-major, in
 * the same row order as the input. Padded rows are not returned.
 * @throws InferenceError If the input length is inconsistent, the model
 * returns an unexpected element count, or the session fails.
 */
std::vector<float> OnnxExecutionEngine::run_inference(const std::vector<float>& batched_input,
                                                       std::size_t batch_size,
                                                       std::size_t input_elems,
                                                       std::size_t output_elems) {
    if (batched_input.size() != batch_size * input_elems) {
        throw InferenceError("batched input size does not match batch_size * input_elems");
    }
    if (batch_size == 0) {
        return {};
    }

    // Geometry is fixed at construction so buffers can be preallocated;
    // disagreement here would silently read or write the wrong extents.
    if (input_elems != options_.input_elems || output_elems != options_.output_elems) {
        throw InferenceError("run_inference called with input/output_elems that differ "
                             "from the configured geometry");
    }

    const std::size_t padded_batch = bucket_for(batch_size);

    // Oversize batches (larger than any bucket) exceed the preallocated
    // buffers, so they take the host path, which allocates to fit. Guarding on
    // empty() as well: an empty bucket list passes the is_sorted check above,
    // and back() on it would be undefined.
    const bool fits_preallocated =
        !options_.batch_buckets.empty() && padded_batch <= options_.batch_buckets.back();
    if (io_binding_active_ && fits_preallocated) {
        return run_bound(batched_input, batch_size, padded_batch);
    }
    return run_host(batched_input, batch_size, padded_batch);
}

/**
 * @brief Device-resident path: pinned staging, preallocated device I/O.
 * @details Copies only the real rows into the pinned buffer (the padded tail
 * was zeroed at construction and never changes), moves the padded extent to a
 * device buffer that is allocated once, optionally normalizes in place on the
 * GPU, then binds both device tensors so ORT allocates and copies nothing.
 *
 * The stream is synchronized before Run and again after the readback because
 * ORT schedules on its own stream; sharing one would mean handing ORT a
 * user_compute_stream, which is more coupling than the remaining overlap is
 * worth here.
 */
std::vector<float> OnnxExecutionEngine::run_bound(const std::vector<float>& batched_input,
                                                   std::size_t batch_size,
                                                   std::size_t padded_batch) {
    const std::size_t input_floats = padded_batch * options_.input_elems;
    const std::size_t output_floats = padded_batch * options_.output_elems;

    std::memcpy(impl_->host_input.data(), batched_input.data(),
                batched_input.size() * sizeof(float));

    cuda_check(cudaMemcpyAsync(impl_->device_input.data(), impl_->host_input.data(),
                               input_floats * sizeof(float), cudaMemcpyHostToDevice,
                               impl_->stream),
               "cudaMemcpyAsync (H2D)");

    if (options_.normalize_on_device) {
        const std::size_t channels = options_.mean.size();
        launch_normalize(impl_->device_input.as<float>(), static_cast<int>(padded_batch),
                         static_cast<int>(channels),
                         static_cast<int>(options_.input_elems / channels),
                         impl_->device_mean.as<float>(), impl_->device_stddev.as<float>(),
                         impl_->stream);
    }

    cuda_check(cudaStreamSynchronize(impl_->stream), "cudaStreamSynchronize (pre-Run)");

    return translate_ort_errors("ONNX Runtime inference failed (bound)", [&] {
        const std::vector<std::int64_t> input_shape =
            with_batch(padded_batch, geometry_.input_shape);
        const std::vector<std::int64_t> output_shape =
            with_batch(padded_batch, geometry_.output_shape);

        Ort::Value input_tensor = Ort::Value::CreateTensor<float>(
            impl_->cuda_memory_info, impl_->device_input.as<float>(), input_floats,
            input_shape.data(), input_shape.size());
        Ort::Value output_tensor = Ort::Value::CreateTensor<float>(
            impl_->cuda_memory_info, impl_->device_output.as<float>(), output_floats,
            output_shape.data(), output_shape.size());

        // Rebuilt per call rather than cached: the bound shape changes with the
        // bucket, and a stale binding would feed the model the previous extent.
        Ort::Session& session = impl_->session_for(padded_batch, options_.batch_buckets);
        Ort::IoBinding binding{session};
        binding.BindInput(input_name_.c_str(), input_tensor);
        binding.BindOutput(output_name_.c_str(), output_tensor);

        session.Run(Ort::RunOptions{nullptr}, binding);

        cuda_check(cudaMemcpyAsync(impl_->host_output.data(), impl_->device_output.data(),
                                   output_floats * sizeof(float), cudaMemcpyDeviceToHost,
                                   impl_->stream),
                   "cudaMemcpyAsync (D2H)");
        cuda_check(cudaStreamSynchronize(impl_->stream), "cudaStreamSynchronize (post-Run)");

        // Rows beyond batch_size are padding and belong to no request.
        const float* data = impl_->host_output.as<float>();
        return std::vector<float>(data, data + batch_size * options_.output_elems);
    });
}

/**
 * @brief Host path: hand ORT a host pointer and let it allocate and copy.
 * @details The original implementation, kept as a fallback when IoBinding is
 * disabled or its buffers could not be allocated. Also the reference the bound
 * path is tested against -- the two must agree on every output.
 */
std::vector<float> OnnxExecutionEngine::run_host(const std::vector<float>& batched_input,
                                                  std::size_t batch_size,
                                                  std::size_t padded_batch) {
    const std::size_t input_elems = options_.input_elems;
    const std::size_t output_elems = options_.output_elems;

    // Only materialized when padding is actually needed, so an exact-bucket
    // batch keeps the zero-copy path.
    std::vector<float> padded_input;
    const float* input_data = batched_input.data();
    if (padded_batch != batch_size) {
        padded_input.assign(padded_batch * input_elems, 0.0F);
        std::copy(batched_input.begin(), batched_input.end(), padded_input.begin());
        input_data = padded_input.data();
    }

    return translate_ort_errors("ONNX Runtime inference failed", [&] {
        const std::vector<std::int64_t> input_shape =
            with_batch(padded_batch, geometry_.input_shape);

        // const_cast is required by the ORT C++ API, which takes a mutable
        // pointer even for inputs it only reads. The buffer is not modified.
        Ort::Value input_tensor = Ort::Value::CreateTensor<float>(
            impl_->memory_info, const_cast<float*>(input_data), padded_batch * input_elems,
            input_shape.data(), input_shape.size());

        const char* input_names[] = {input_name_.c_str()};
        const char* output_names[] = {output_name_.c_str()};

        std::vector<Ort::Value> outputs =
            impl_->session_for(padded_batch, options_.batch_buckets)
                .Run(Ort::RunOptions{nullptr}, input_names, &input_tensor, 1,
                               output_names, 1);

        if (outputs.empty() || !outputs.front().IsTensor()) {
            throw InferenceError("ONNX Runtime returned no output tensor");
        }

        const std::size_t produced =
            static_cast<std::size_t>(
                outputs.front().GetTensorTypeAndShapeInfo().GetElementCount());
        const std::size_t expected = padded_batch * output_elems;
        if (produced != expected) {
            throw InferenceError("model produced " + std::to_string(produced) +
                                 " elements, expected " + std::to_string(expected));
        }

        // Truncate to the real batch: rows beyond batch_size are padding and
        // belong to no request.
        const float* data = outputs.front().GetTensorData<float>();
        return std::vector<float>(data, data + batch_size * output_elems);
    });
}

}  // namespace cuda_db
