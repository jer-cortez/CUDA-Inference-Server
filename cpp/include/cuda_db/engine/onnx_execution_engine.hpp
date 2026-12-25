#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "cuda_db/engine/execution_engine.hpp"
#include "cuda_db/engine/tensor_geometry.hpp"

namespace cuda_db {

// Real inference backend: an ONNX Runtime session running on the CUDA
// execution provider. Third implementation of IExecutionEngine, alongside
// StubExecutionEngine (no GPU needed) and CudaExecutionEngine (custom kernels,
// no model).
//
// INPUT CONTRACT -- read before wiring anything upstream. This engine expects
// input that is ALREADY normalized the way the model was trained (for ResNet-50,
// ImageNet per-channel mean/stddev). Normalization
// currently happens on the CPU in python/cuda_db/preprocessing/image_utils.py.
// The normalize CUDA kernel (kernels/normalize.cuh) deliberately does NOT run
// in this path -- applying it here as well would double-normalize and produce
// confident nonsense. Folding that kernel in belongs with the IoBinding work,
// where input stays device-resident end to end.
//
// Data path: host buffers are handed straight to Ort::Session::Run and the
// CUDA EP performs the H2D copy internally. That leaves one redundant copy per
// batch versus binding pre-allocated DeviceBuffers via Ort::IoBinding, which is
// a deliberate later optimization -- getting correct predictions and getting
// zero-copy predictions are separate problems, and debugging them together
// makes it impossible to tell a preprocessing bug from a binding bug.
class OnnxExecutionEngine : public IExecutionEngine {
public:
    struct Options {
        std::string model_path;
        int device_id = 0;

        // Batch sizes the session is allowed to see. A batch is padded up to
        // the next value here and the extra output rows are discarded.
        //
        // Default is a SINGLE size, and that is deliberate. An ORT
        // dynamic-shape session retains a plan only for the most recent shape,
        // so any switching pays a full re-plan. Measured on an RTX A4000 with
        // ResNet-50, feeding random batch sizes 1-8:
        //
        //   shapes in use   median call   throughput
        //   4 (1,2,4,8)        76.1 ms        75 req/s
        //   2 (4,8)            77.3 ms        91 req/s
        //   1 (8)              12.2 ms       372 req/s
        //
        // Two shapes cost as much as four, so bucketing to a small set does not
        // help -- only collapsing to one does. Set this to the scheduler's
        // max_batch_size; the binding layer does that automatically.
        //
        // The cost is real: a batch of 1 padded to 8 does 8 rows of work
        // (12.1 ms instead of 2.3 ms). Throughput beats one-at-a-time serving
        // once batches average above ~4.7 of 8, so this configuration is a bet
        // that load is high enough to fill batches -- which is precisely the
        // regime dynamic batching exists for.
        //
        // Must be ascending. A batch larger than the last entry runs at its own
        // size and pays the re-plan cost.
        std::vector<std::size_t> batch_buckets{8};

        // Run one throwaway inference per bucket at construction. Without it
        // the first real request at each shape pays the planning cost, which
        // lands in p99 rather than in startup where it belongs.
        bool warm_buckets = true;

        // Tensor geometry. Left empty/zero it is read from the model, which is
        // the normal case. A value that is set must agree with the model or
        // construction fails; input_shape (without the batch dimension) is
        // required only when the model leaves its image size dynamic.
        // Fixed at construction so the device and pinned buffers can be
        // allocated once: run_inference() rejects arguments that disagree.
        std::vector<std::int64_t> input_shape;
        std::size_t input_elems = 0;
        std::size_t output_elems = 0;

        // Bind pre-allocated device buffers via Ort::IoBinding instead of
        // handing ORT a host pointer and letting it allocate and copy per call.
        // Staging goes through pinned host memory, which is the only kind a
        // cudaMemcpy can move without the driver staging it again internally.
        //
        // Targets the ~6 ms per batch cycle the end-to-end benchmark attributed
        // to host-side copying (see docs/benchmarks.md). Set false to fall back
        // to the plain host path, which is useful for isolating whether a
        // regression came from this.
        bool use_io_binding = true;

        // Apply ImageNet normalization on the GPU (kernels/normalize.cuh)
        // instead of in Python.
        //
        // OFF by default, and enabling it is a COUPLED change: preprocessing in
        // python/cuda_db/preprocessing/image_utils.py must stop normalizing at
        // the same time, or every input is normalized twice and the model
        // returns confident nonsense that is still shape-correct. There is no
        // way for this class to detect that mistake, which is why the default
        // is the safe one.
        //
        // It also will not move the benchmark: the load test sends synthetic
        // tensors and never calls the Python preprocessing path at all. The
        // reason to enable it is to take per-request CPU work off the Python
        // layer when serving real images -- and that layer is the current
        // throughput ceiling.
        // Requires a channel-first model: the kernel assumes NCHW.
        bool normalize_on_device = false;
        std::vector<float> mean{0.485F, 0.456F, 0.406F};
        std::vector<float> stddev{0.229F, 0.224F, 0.225F};
        // ORT falls back to the CPU provider when the CUDA EP cannot load,
        // which yields correct answers at a fraction of the speed -- and a
        // meaningless throughput benchmark. When true, construction fails
        // instead of silently degrading.
        bool require_cuda = true;
    };

    explicit OnnxExecutionEngine(Options options);
    ~OnnxExecutionEngine() override;

    OnnxExecutionEngine(const OnnxExecutionEngine&) = delete;
    OnnxExecutionEngine& operator=(const OnnxExecutionEngine&) = delete;

    // `batched_input` must hold batch_size * input_elems already-normalized
    // floats, in the model's own layout. The input shape is rebuilt from `batch_size` on
    // every call, which is what lets one session serve the variable batch
    // sizes the scheduler produces -- and why the model must be exported with
    // a dynamic batch axis.
    std::vector<float> run_inference(const std::vector<float>& batched_input,
                                      std::size_t batch_size, std::size_t input_elems,
                                      std::size_t output_elems) override;

    // Execution providers compiled into this ONNX Runtime build. Note the
    // limitation: this reflects the build, not per-node placement at run time,
    // so it proves the CUDA EP *could* be used, not that every operator
    // actually ran on the GPU. Confirming the latter means watching nvidia-smi
    // during a run or enabling ORT profiling. Still worth logging at startup --
    // no CUDAExecutionProvider here guarantees CPU-only.
    const std::vector<std::string>& providers() const noexcept { return providers_; }

    // Shapes actually being served, resolved from the model at construction.
    const TensorGeometry& geometry() const noexcept { return geometry_; }

    const std::string& input_name() const noexcept { return input_name_; }
    const std::string& output_name() const noexcept { return output_name_; }

    // Smallest configured bucket >= batch_size, or batch_size itself when it
    // exceeds every bucket. Exposed so tests can assert the padding policy
    // without inferring it from timings.
    std::size_t bucket_for(std::size_t batch_size) const;

    // True when the device-resident path is actually in use. Reported so a
    // benchmark run records which path produced its numbers rather than
    // assuming the option took effect.
    bool io_binding_active() const noexcept { return io_binding_active_; }

private:
    void read_model_signature();
    void warm_buckets();
    void allocate_device_buffers();

    // The two paths run_inference() dispatches between. Kept as separate
    // functions so the fallback stays readable rather than becoming branches
    // threaded through one body.
    std::vector<float> run_bound(const std::vector<float>& batched_input,
                                  std::size_t batch_size, std::size_t padded_batch);
    std::vector<float> run_host(const std::vector<float>& batched_input,
                                 std::size_t batch_size, std::size_t padded_batch);

    // ORT types are confined to the .cpp so this header stays includable from
    // translation units built without ONNX Runtime on the include path.
    struct Impl;

    Options options_;
    std::unique_ptr<Impl> impl_;
    std::vector<std::string> providers_;
    TensorGeometry geometry_;
    std::string input_name_;
    std::string output_name_;
    bool io_binding_active_ = false;
};

}  // namespace cuda_db
