#include "cuda_db/engine/tensor_geometry.hpp"

#include <cstdint>
#include <limits>
#include <string>
#include <vector>

#include <gtest/gtest.h>

#include "cuda_db/engine/execution_engine.hpp"

using namespace cuda_db;
using Shape = std::vector<std::int64_t>;

namespace {

TensorGeometry resolve(const Shape& input, const Shape& output, const GeometryRequest& request = {},
                       const std::vector<std::size_t>& buckets = {8}) {
    return resolve_geometry(input, output, request, buckets);
}

// Messages are part of the contract: they are what tells an operator which
// setting or export option to change.
void expect_error(const std::string& fragment, const Shape& input, const Shape& output,
                  const GeometryRequest& request = {},
                  const std::vector<std::size_t>& buckets = {8}) {
    try {
        resolve(input, output, request, buckets);
        FAIL() << "expected an error mentioning: " << fragment;
    } catch (const InferenceError& error) {
        EXPECT_NE(std::string(error.what()).find(fragment), std::string::npos) << error.what();
    }
}

}  // namespace

TEST(TensorGeometryTest, ReadsImageSizeAndClassCountFromModel) {
    const TensorGeometry geometry = resolve({-1, 3, 384, 512}, {-1, 7});
    EXPECT_EQ(geometry.input_shape, (Shape{3, 384, 512}));
    EXPECT_EQ(geometry.output_shape, (Shape{7}));
    EXPECT_EQ(geometry.input_elems, 3u * 384 * 512);
    EXPECT_EQ(geometry.output_elems, 7u);
}

TEST(TensorGeometryTest, KeepsModelLayoutAndOutputRank) {
    const TensorGeometry geometry = resolve({-1, 32, 48, 1}, {-1, 10, 1, 1});
    EXPECT_EQ(geometry.input_shape, (Shape{32, 48, 1}));
    EXPECT_EQ(geometry.output_shape, (Shape{10, 1, 1}));
    EXPECT_EQ(geometry.output_elems, 10u);
}

TEST(TensorGeometryTest, OneScorePerImageMayOmitTheClassDimension) {
    const TensorGeometry geometry = resolve({-1, 3, 8, 8}, {-1});
    EXPECT_TRUE(geometry.output_shape.empty());
    EXPECT_EQ(geometry.output_elems, 1u);
}

TEST(TensorGeometryTest, DynamicImageSizeNeedsAConfiguredShape) {
    expect_error("set input_shape", {-1, 3, -1, -1}, {-1, 5});
    const TensorGeometry geometry = resolve({-1, 3, -1, -1}, {-1, 5}, {{3, 256, 320}, 0, 0});
    EXPECT_EQ(geometry.input_elems, 3u * 256 * 320);
}

TEST(TensorGeometryTest, RejectsConfigurationThatDisagreesWithModel) {
    const Shape input{-1, 3, 224, 224};
    const Shape output{-1, 1000};
    expect_error("does not match the model's [3, 224, 224]", input, output, {{3, 256, 256}, 0, 0});
    // Same element count, different layout: only a shape check can see this.
    expect_error("does not match the model's", input, output, {{224, 224, 3}, 0, 0});
    expect_error("configured input_elems", input, output, {{}, 12, 0});
    expect_error("configured output_elems", input, output, {{}, 0, 10});
    EXPECT_NO_THROW(resolve(input, output, {{3, 224, 224}, 3 * 224 * 224, 1000}));
}

TEST(TensorGeometryTest, FixedBatchMustEqualEveryBucket) {
    expect_error("fixed batch size of 1", {1, 3, 8, 8}, {1, 4});
    expect_error("fixed batch size of 8", {8, 3, 8, 8}, {8, 4}, {}, {4, 8});
    expect_error("fixed batch size of 1", {1, 3, 8, 8}, {1, 4}, {}, {});
    // An output that does not scale with the batch would misassign rows.
    expect_error("output has a fixed batch size", {-1, 3, 8, 8}, {1, 4});
    EXPECT_NO_THROW(resolve({1, 3, 8, 8}, {1, 4}, {}, {1}));
    EXPECT_NO_THROW(resolve({8, 3, 8, 8}, {8, 4}, {}, {8}));
}

TEST(TensorGeometryTest, UnknownOutputNeedsConfiguredCount) {
    const Shape input{-1, 3, 8, 8};
    expect_error("set output_elems", input, {});
    expect_error("not fully known", input, {-1, -1});
    expect_error("not fully known", input, {-1, -1, -1}, {{}, 0, 12});
    expect_error("does not fit", input, {-1, -1, 5}, {{}, 0, 12});
    EXPECT_EQ(resolve(input, {}, {{}, 0, 12}).output_shape, (Shape{12}));
    EXPECT_EQ(resolve(input, {-1, -1, 4}, {{}, 0, 12}).output_shape, (Shape{3, 4}));
}

TEST(TensorGeometryTest, RejectsUnusableDimensions) {
    expect_error("batch dimension", {-1}, {-1, 5});
    expect_error("positive", {-1, 3, 0, 8}, {-1, 5});
    expect_error("positive", {-1, 3, -1, 8}, {-1, 5}, {{3, -4, 8}, 0, 0});
    const std::int64_t huge = std::numeric_limits<std::int64_t>::max();
    expect_error("too large", {-1, huge, huge, 3}, {-1, 5});
}

TEST(TensorGeometryTest, StandardBatchSizesEndAtTheMaximum) {
    using Sizes = std::vector<std::size_t>;
    EXPECT_EQ(standard_batch_sizes(1), (Sizes{1}));
    EXPECT_EQ(standard_batch_sizes(2), (Sizes{1, 2}));
    EXPECT_EQ(standard_batch_sizes(6), (Sizes{1, 2, 4, 6}));
    EXPECT_EQ(standard_batch_sizes(8), (Sizes{1, 2, 4, 8}));
    EXPECT_EQ(standard_batch_sizes(9), (Sizes{1, 2, 4, 8, 9}));
    const std::size_t huge = std::numeric_limits<std::size_t>::max();
    EXPECT_EQ(standard_batch_sizes(huge).back(), huge);
}

TEST(TensorGeometryTest, FixedBatchModelKeepsOnlyItsOwnSize) {
    using Sizes = std::vector<std::size_t>;
    const Sizes all{1, 2, 4, 8};
    EXPECT_EQ(fit_buckets_to_model({8, 3, 8, 8}, all), (Sizes{8}));
    EXPECT_EQ(fit_buckets_to_model({-1, 3, 8, 8}, all), all);
    // Not the maximum: larger batches could not run, so this must stay an error.
    EXPECT_EQ(fit_buckets_to_model({4, 3, 8, 8}, all), all);
    expect_error("fixed batch size of 4", {4, 3, 8, 8}, {4, 5}, {}, all);
}
