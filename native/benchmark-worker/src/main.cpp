#include <onnxruntime_cxx_api.h>
#include <nlohmann/json.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstdint>
#include <cstddef>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <map>
#include <memory>
#include <set>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <type_traits>
#include <vector>
#define NOMINMAX
#include <windows.h>
#include <psapi.h>

namespace {

using Json = nlohmann::json;
GraphOptimizationLevel graph_optimization_level(const Json& settings);
constexpr std::size_t kMaximumRequestBytes = 4U * 1024U * 1024U;
constexpr std::size_t kMaximumTensorElements = 1U * 1024U * 1024U;
constexpr std::size_t kMaximumReturnedTensorElements = 50U * 1024U;
constexpr std::uint64_t kMaximumBenchmarkSamples = 10'000;
constexpr std::uint64_t kMaximumEvaluationSamples = 100'000;
constexpr std::uint64_t kMaximumEvaluationTensorBytes = 512ULL * 1024ULL * 1024ULL;
constexpr std::uint32_t kProtocolVersion = 1;
constexpr std::uint32_t kTypedProtocolVersion = 2;

class RequestError final : public std::runtime_error {
public:
    using std::runtime_error::runtime_error;
};

class DuplicateKey final : public std::runtime_error {
public:
    DuplicateKey() : std::runtime_error("duplicate JSON object key") {}
};

Json parse_request(std::string_view input) {
    std::vector<std::set<std::string>> object_keys;
    const auto callback = [&object_keys](int, Json::parse_event_t event, Json& parsed) {
        switch (event) {
        case Json::parse_event_t::object_start:
            object_keys.emplace_back();
            break;
        case Json::parse_event_t::key:
            if (object_keys.empty() || !object_keys.back().insert(parsed.get<std::string>()).second) {
                throw DuplicateKey();
            }
            break;
        case Json::parse_event_t::object_end:
            if (!object_keys.empty()) {
                object_keys.pop_back();
            }
            break;
        default:
            break;
        }
        return true;
    };
    return Json::parse(input.begin(), input.end(), callback);
}

void require_exact_keys(const Json& object,
                        std::initializer_list<std::string_view> required,
                        std::string_view field_name) {
    if (!object.is_object() || object.size() != required.size()) {
        throw RequestError(std::string(field_name) + " has missing or unknown fields");
    }
    for (const auto key : required) {
        if (!object.contains(key)) {
            throw RequestError(std::string(field_name) + " is missing field '" + std::string(key) + "'");
        }
    }
}

std::string required_string(const Json& object, std::string_view key) {
    if (!object.contains(key) || !object.at(key).is_string() || object.at(key).get_ref<const std::string&>().empty()) {
        throw RequestError("request field '" + std::string(key) + "' must be a non-empty string");
    }
    return object.at(key).get<std::string>();
}

std::string element_type_name(ONNXTensorElementDataType type) {
    switch (type) {
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT: return "float32";
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8: return "uint8";
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_INT8: return "int8";
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT16: return "uint16";
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_INT16: return "int16";
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32: return "int32";
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64: return "int64";
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_STRING: return "string";
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_BOOL: return "bool";
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16: return "float16";
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_DOUBLE: return "float64";
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT32: return "uint32";
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT64: return "uint64";
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_COMPLEX64: return "complex64";
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_COMPLEX128: return "complex128";
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_BFLOAT16: return "bfloat16";
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT8E4M3FN: return "float8e4m3fn";
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT8E4M3FNUZ: return "float8e4m3fnuz";
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT8E5M2: return "float8e5m2";
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT8E5M2FNUZ: return "float8e5m2fnuz";
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT4: return "uint4";
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_INT4: return "int4";
    default: return "undefined";
    }
}

std::size_t element_size(ONNXTensorElementDataType type) {
    switch (type) {
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT: return sizeof(float);
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16: return sizeof(std::uint16_t);
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_DOUBLE: return sizeof(double);
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32: return sizeof(std::int32_t);
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64: return sizeof(std::int64_t);
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8: return sizeof(std::uint8_t);
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_INT8: return sizeof(std::int8_t);
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_BOOL: return sizeof(bool);
    default: throw RequestError("unsupported ONNX tensor dtype");
    }
}

Json describe_value(const Ort::Session& session, bool input, std::size_t index) {
    auto name = input ? session.GetInputNameAllocated(index, Ort::AllocatorWithDefaultOptions{})
                      : session.GetOutputNameAllocated(index, Ort::AllocatorWithDefaultOptions{});
    auto type_info = input ? session.GetInputTypeInfo(index) : session.GetOutputTypeInfo(index);
    Json value{{"name", name.get()}, {"kind", "unknown"}};
    if (type_info.GetONNXType() == ONNX_TYPE_TENSOR) {
        const auto tensor_info = type_info.GetTensorTypeAndShapeInfo();
        Json shape = Json::array();
        for (const auto dimension : tensor_info.GetShape()) {
            shape.push_back(dimension < 0 ? Json(nullptr) : Json(dimension));
        }
        value["kind"] = "tensor";
        value["element_type"] = element_type_name(tensor_info.GetElementType());
        value["shape"] = std::move(shape);
    }
    return value;
}

Json inspect_model(const Json& request) {
    const auto model_path_text = required_string(request.at("inputs"), "model_path");
    std::u8string model_path_utf8;
    model_path_utf8.reserve(model_path_text.size());
    for (const auto byte : model_path_text) {
        model_path_utf8.push_back(static_cast<char8_t>(static_cast<unsigned char>(byte)));
    }
    const std::filesystem::path model_path(model_path_utf8);
    std::error_code filesystem_error;
    if (!std::filesystem::is_regular_file(model_path, filesystem_error) || filesystem_error) {
        throw RequestError("model_path must identify an existing regular file");
    }

    Ort::Env environment(ORT_LOGGING_LEVEL_WARNING, "QuantForge");
    Ort::SessionOptions options;
    options.SetExecutionMode(ExecutionMode::ORT_SEQUENTIAL);
    options.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_DISABLE_ALL);
    options.SetIntraOpNumThreads(1);
    options.SetInterOpNumThreads(1);
    Ort::Session session(environment, model_path.c_str(), options);

    Json inputs = Json::array();
    Json outputs = Json::array();
    for (std::size_t index = 0; index < session.GetInputCount(); ++index) {
        inputs.push_back(describe_value(session, true, index));
    }
    for (std::size_t index = 0; index < session.GetOutputCount(); ++index) {
        outputs.push_back(describe_value(session, false, index));
    }
    if (inputs.empty() || outputs.empty()) {
        throw RequestError("model must declare at least one input and one output");
    }
    return Json{{"runtime_version", Ort::GetVersionString()},
                {"execution_provider", "CPUExecutionProvider"},
                {"inputs", std::move(inputs)},
                {"outputs", std::move(outputs)}};
}

std::vector<std::int64_t> read_shape(const Json& shape_json) {
    if (!shape_json.is_array()) {
        throw RequestError("tensor shape must be an array of positive dimensions");
    }
    std::vector<std::int64_t> shape;
    shape.reserve(shape_json.size());
    for (const auto& dimension : shape_json) {
        if (!dimension.is_number_unsigned() || dimension.get<std::uint64_t>() == 0 ||
            dimension.get<std::uint64_t>() > static_cast<std::uint64_t>(std::numeric_limits<std::int64_t>::max())) {
            throw RequestError("tensor dimensions must be positive signed 64-bit integers");
        }
        shape.push_back(dimension.get<std::int64_t>());
    }
    return shape;
}

struct InputTensor {
    std::string name;
    std::vector<std::int64_t> shape;
    std::vector<float> data;
};

std::uint64_t bounded_setting(const Json& settings,
                              std::string_view name,
                              std::uint64_t fallback,
                              std::uint64_t minimum,
                              std::uint64_t maximum);
double percentile(const std::vector<double>& sorted, double quantile);

std::vector<InputTensor> read_input_tensors(const Ort::Session& session, const Json& inputs) {
    if (!inputs.contains("tensors") || !inputs.at("tensors").is_object()) {
        throw RequestError("inputs.tensors must map every model input name to a float32 tensor");
    }
    const auto& tensors_json = inputs.at("tensors");
    const auto input_count = session.GetInputCount();
    if (tensors_json.size() != input_count) {
        throw RequestError("inputs.tensors must provide exactly one tensor for every model input");
    }

    std::vector<InputTensor> tensors;
    tensors.reserve(input_count);
    Ort::AllocatorWithDefaultOptions allocator;
    for (std::size_t index = 0; index < input_count; ++index) {
        auto input_name = session.GetInputNameAllocated(index, allocator);
        const std::string name(input_name.get());
        const auto found = tensors_json.find(name);
        if (found == tensors_json.end() || !found->is_object() || found->size() != 2 ||
            !found->contains("shape") || !found->contains("data")) {
            throw RequestError("input tensor '" + name + "' must contain only shape and data fields");
        }

        const auto type_info = session.GetInputTypeInfo(index).GetTensorTypeAndShapeInfo();
        if (type_info.GetElementType() != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT) {
            throw RequestError("input tensor '" + name + "' is not float32; this operation accepts float32 inputs");
        }

        InputTensor tensor;
        tensor.name = name;
        tensor.shape = read_shape(found->at("shape"));
        const auto model_shape = type_info.GetShape();
        if (tensor.shape.size() != model_shape.size()) {
            throw RequestError("input tensor '" + name + "' rank does not match the model");
        }
        for (std::size_t dimension = 0; dimension < tensor.shape.size(); ++dimension) {
            if (model_shape[dimension] >= 0 && model_shape[dimension] != tensor.shape[dimension]) {
                throw RequestError("input tensor '" + name + "' shape does not match the model");
            }
        }

        std::size_t element_count = 1;
        for (const auto dimension : tensor.shape) {
            const auto size = static_cast<std::size_t>(dimension);
            if (size > kMaximumTensorElements || element_count > kMaximumTensorElements / size) {
                throw RequestError("input tensor exceeds the 1 Mi-element worker limit");
            }
            element_count *= size;
        }
        const auto& data = found->at("data");
        if (!data.is_array() || data.size() != element_count) {
            throw RequestError("input tensor data length does not match its shape");
        }
        tensor.data.reserve(element_count);
        for (const auto& item : data) {
            if (!item.is_number()) {
                throw RequestError("input tensor values must be finite numbers");
            }
            const auto number = item.get<double>();
            if (!std::isfinite(number) || std::abs(number) > std::numeric_limits<float>::max()) {
                throw RequestError("input tensor values must be finite float32 numbers");
            }
            tensor.data.push_back(static_cast<float>(number));
        }
        tensors.push_back(std::move(tensor));
    }
    return tensors;
}

GraphOptimizationLevel graph_optimization_level(const Json& settings) {
    const auto found = settings.find("graph_optimization_level");
    const auto value = found == settings.end() ? std::string("disable") :
        (found->is_string() ? found->get<std::string>() : std::string{});
    if (value == "disable") return GraphOptimizationLevel::ORT_DISABLE_ALL;
    if (value == "basic") return GraphOptimizationLevel::ORT_ENABLE_BASIC;
    if (value == "extended") return GraphOptimizationLevel::ORT_ENABLE_EXTENDED;
    if (value == "all") return GraphOptimizationLevel::ORT_ENABLE_ALL;
    throw RequestError("settings.graph_optimization_level must be disable, basic, extended, or all");
}

void validate_float_outputs(std::vector<Ort::Value>& outputs) {
    for (auto& output : outputs) {
        if (!output.IsTensor()) {
            throw RequestError("model produced a non-tensor output; this worker currently supports tensors");
        }
        const auto info = output.GetTensorTypeAndShapeInfo();
        if (info.GetElementType() != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT) {
            throw RequestError("model output is not float32; this worker currently supports float32 outputs");
        }
        const auto count = info.GetElementCount();
        if (count > kMaximumTensorElements) {
            throw RequestError("model output exceeds the 1 Mi-element worker limit");
        }
        const auto* values = output.GetTensorData<float>();
        for (std::size_t index = 0; index < count; ++index) {
            if (!std::isfinite(values[index])) {
                throw RequestError("model produced a NaN or infinite output value");
            }
        }
    }
}

Json infer_model(const Json& request) {
    const auto model_path_text = required_string(request.at("inputs"), "model_path");
    std::u8string model_path_utf8;
    model_path_utf8.reserve(model_path_text.size());
    for (const auto byte : model_path_text) {
        model_path_utf8.push_back(static_cast<char8_t>(static_cast<unsigned char>(byte)));
    }
    const std::filesystem::path model_path(model_path_utf8);
    std::error_code filesystem_error;
    if (!std::filesystem::is_regular_file(model_path, filesystem_error) || filesystem_error) {
        throw RequestError("model_path must identify an existing regular file");
    }

    Ort::Env environment(ORT_LOGGING_LEVEL_WARNING, "QuantForge");
    Ort::SessionOptions options;
    options.SetExecutionMode(ExecutionMode::ORT_SEQUENTIAL);
    options.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_DISABLE_ALL);
    options.SetIntraOpNumThreads(1);
    options.SetInterOpNumThreads(1);
    const auto load_start = std::chrono::steady_clock::now();
    Ort::Session session(environment, model_path.c_str(), options);
    const auto load_duration_ms = std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - load_start).count();

    auto tensors = read_input_tensors(session, request.at("inputs"));
    Ort::MemoryInfo memory_info = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
    std::vector<const char*> input_names;
    std::vector<Ort::Value> input_values;
    input_names.reserve(tensors.size());
    input_values.reserve(tensors.size());
    for (auto& tensor : tensors) {
        input_names.push_back(tensor.name.c_str());
        input_values.push_back(Ort::Value::CreateTensor<float>(
            memory_info, tensor.data.data(), tensor.data.size(), tensor.shape.data(), tensor.shape.size()));
    }

    Ort::AllocatorWithDefaultOptions allocator;
    std::vector<Ort::AllocatedStringPtr> output_name_owners;
    std::vector<const char*> output_names;
    output_name_owners.reserve(session.GetOutputCount());
    output_names.reserve(session.GetOutputCount());
    for (std::size_t index = 0; index < session.GetOutputCount(); ++index) {
        output_name_owners.push_back(session.GetOutputNameAllocated(index, allocator));
        output_names.push_back(output_name_owners.back().get());
    }

    Ort::RunOptions run_options;
    const auto inference_start = std::chrono::steady_clock::now();
    auto output_values = session.Run(run_options,
                                     input_names.data(), input_values.data(), input_values.size(),
                                     output_names.data(), output_names.size());
    const auto inference_duration_ms = std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - inference_start).count();
    validate_float_outputs(output_values);

    Json outputs = Json::array();
    for (std::size_t index = 0; index < output_values.size(); ++index) {
        auto& value = output_values[index];
        const auto tensor_info = value.GetTensorTypeAndShapeInfo();
        const auto count = tensor_info.GetElementCount();
        if (count > kMaximumReturnedTensorElements) {
            throw RequestError("inference output exceeds the 50 Ki-element response limit");
        }
        Json shape = Json::array();
        for (const auto dimension : tensor_info.GetShape()) {
            shape.push_back(dimension < 0 ? Json(nullptr) : Json(dimension));
        }
        Json data = Json::array();
        const auto* values = value.GetTensorData<float>();
        for (std::size_t element = 0; element < count; ++element) {
            data.push_back(values[element]);
        }
        outputs.push_back(Json{{"name", output_names[index]},
                               {"element_type", "float32"},
                               {"shape", std::move(shape)},
                               {"data", std::move(data)}});
    }
    return Json{{"runtime_version", Ort::GetVersionString()},
                {"execution_provider", "CPUExecutionProvider"},
                {"load_duration_ms", load_duration_ms},
                {"inference_duration_ms", inference_duration_ms},
                {"outputs", std::move(outputs)}};
}

struct TypedInputTensor {
    std::string name;
    std::vector<std::int64_t> shape;
    ONNXTensorElementDataType type;
    std::vector<std::byte> bytes;
};

template <typename T>
void append_typed_value(std::vector<std::byte>& destination, const Json& value, std::string_view type_name) {
    T converted{};
    if constexpr (std::is_same_v<T, bool>) {
        if (!value.is_boolean()) throw RequestError("bool tensor values must be JSON booleans");
        converted = value.get<bool>();
    } else if constexpr (std::is_integral_v<T>) {
        if (!value.is_number_integer()) throw RequestError(std::string(type_name) + " tensor values must be integers");
        if constexpr (std::is_unsigned_v<T>) {
            std::uint64_t number = value.is_number_unsigned() ? value.get<std::uint64_t>() : static_cast<std::uint64_t>(std::max<std::int64_t>(0, value.get<std::int64_t>()));
            if ((!value.is_number_unsigned() && value.get<std::int64_t>() < 0) || number > std::numeric_limits<T>::max()) throw RequestError(std::string(type_name) + " tensor value is outside its exact integer range");
            converted = static_cast<T>(number);
        } else {
            std::int64_t number = 0;
            if (value.is_number_unsigned()) {
                const auto unsigned_number = value.get<std::uint64_t>();
                if (unsigned_number > static_cast<std::uint64_t>(std::numeric_limits<T>::max())) throw RequestError(std::string(type_name) + " tensor value is outside its exact integer range");
                number = static_cast<std::int64_t>(unsigned_number);
            } else {
                number = value.get<std::int64_t>();
                if (number < std::numeric_limits<T>::lowest() || number > std::numeric_limits<T>::max()) throw RequestError(std::string(type_name) + " tensor value is outside its exact integer range");
            }
            converted = static_cast<T>(number);
        }
    } else {
        if (!value.is_number()) throw RequestError(std::string(type_name) + " tensor values must be numbers");
        const auto number = value.get<double>();
        if (!std::isfinite(number)) throw RequestError(std::string(type_name) + " tensor values must be finite");
        if (std::abs(number) > static_cast<double>(std::numeric_limits<T>::max()))
            throw RequestError(std::string(type_name) + " tensor value is outside its representable range");
        converted = static_cast<T>(number);
    }
    const auto* first = reinterpret_cast<const std::byte*>(&converted);
    destination.insert(destination.end(), first, first + sizeof(T));
}

TypedInputTensor parse_typed_input(const Ort::Session& session, std::size_t index, const Json& value) {
    if (!value.is_object() || value.size() != 5 || !value.contains("name") || !value.at("name").is_string() || !value.contains("element_type") || !value.contains("shape") || !value.contains("data") || !value.contains("layout"))
        throw RequestError("typed input requires name, element_type, shape, data, and layout fields");
    auto name_owner = session.GetInputNameAllocated(index, Ort::AllocatorWithDefaultOptions{});
    TypedInputTensor tensor{std::string(name_owner.get()), read_shape(value.at("shape")), ONNX_TENSOR_ELEMENT_DATA_TYPE_UNDEFINED, {}};
    if (value.at("name").get<std::string>() != tensor.name) throw RequestError("typed input names/order must match ONNX model metadata");
    if (!value.at("layout").is_string()) throw RequestError("typed input layout must be a string");
    const auto layout = value.at("layout").get<std::string>();
    if (layout != "unspecified" && layout != "scalar" && layout != "nc" && layout != "nchw" && layout != "nhwc" && layout != "explicit") throw RequestError("typed input layout is unsupported");
    const auto declared = value.at("element_type");
    if (!declared.is_string()) throw RequestError("element_type must be a string");
    const auto dtype = declared.get<std::string>();
    if (dtype == "float32") tensor.type = ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT;
    else if (dtype == "float16") tensor.type = ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16;
    else if (dtype == "float64") tensor.type = ONNX_TENSOR_ELEMENT_DATA_TYPE_DOUBLE;
    else if (dtype == "int32") tensor.type = ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32;
    else if (dtype == "int64") tensor.type = ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64;
    else if (dtype == "uint8") tensor.type = ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8;
    else if (dtype == "int8") tensor.type = ONNX_TENSOR_ELEMENT_DATA_TYPE_INT8;
    else if (dtype == "bool") tensor.type = ONNX_TENSOR_ELEMENT_DATA_TYPE_BOOL;
    else throw RequestError("unsupported typed tensor dtype '" + dtype + "'");
    const auto model_info = session.GetInputTypeInfo(index).GetTensorTypeAndShapeInfo();
    if (model_info.GetElementType() != tensor.type) throw RequestError("input tensor '" + tensor.name + "' dtype does not match the ONNX model");
    const auto model_shape = model_info.GetShape();
    if (model_shape.size() != tensor.shape.size()) throw RequestError("input tensor '" + tensor.name + "' rank does not match the ONNX model");
    std::size_t elements = 1;
    for (std::size_t dimension = 0; dimension < model_shape.size(); ++dimension) {
        if (model_shape[dimension] >= 0 && model_shape[dimension] != tensor.shape[dimension]) throw RequestError("input tensor '" + tensor.name + "' shape does not match the ONNX model");
        const auto size = static_cast<std::size_t>(tensor.shape[dimension]);
        if (size > kMaximumTensorElements || elements > kMaximumTensorElements / size) throw RequestError("typed input exceeds the 1 Mi-element worker limit");
        elements *= size;
    }
    if (!value.at("data").is_array() || value.at("data").size() != elements) throw RequestError("input tensor data length does not match its shape");
    tensor.bytes.reserve(elements * 8);
    for (const auto& item : value.at("data")) {
        if (tensor.type == ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT) append_typed_value<float>(tensor.bytes, item, dtype);
        else if (tensor.type == ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16) {
            if (!item.is_number()) throw RequestError("float16 tensor values must be numbers");
            const double number = item.get<double>();
            if (!std::isfinite(number) || std::abs(number) > std::numeric_limits<float>::max()) throw RequestError("float16 tensor values must be finite and representable");
            const Ort::Float16_t converted(static_cast<float>(number));
            if (!std::isfinite(converted.ToFloat())) throw RequestError("float16 tensor value overflows to a non-finite value");
            const auto* first = reinterpret_cast<const std::byte*>(&converted);
            tensor.bytes.insert(tensor.bytes.end(), first, first + sizeof(converted));
        } else if (tensor.type == ONNX_TENSOR_ELEMENT_DATA_TYPE_DOUBLE) append_typed_value<double>(tensor.bytes, item, dtype);
        else if (tensor.type == ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32) append_typed_value<std::int32_t>(tensor.bytes, item, dtype);
        else if (tensor.type == ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64) append_typed_value<std::int64_t>(tensor.bytes, item, dtype);
        else if (tensor.type == ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8) append_typed_value<std::uint8_t>(tensor.bytes, item, dtype);
        else if (tensor.type == ONNX_TENSOR_ELEMENT_DATA_TYPE_INT8) append_typed_value<std::int8_t>(tensor.bytes, item, dtype);
        else append_typed_value<bool>(tensor.bytes, item, dtype);
    }
    const auto expected_bytes = elements * static_cast<std::size_t>(element_size(tensor.type));
    if (tensor.bytes.size() != expected_bytes) throw RequestError("typed tensor buffer size calculation mismatch");
    return tensor;
}

Json typed_infer_model(const Json& request, bool benchmark = false, bool profiling = false) {
    require_exact_keys(request.at("inputs"), {"model_path", "tensors"}, "typed inference inputs");
    const auto model_text = required_string(request.at("inputs"), "model_path");
    const auto tensors_json = request.at("inputs").find("tensors");
    if (tensors_json == request.at("inputs").end() || !tensors_json->is_array()) throw RequestError("v2 inputs.tensors must be an ordered array");
    const auto to_path = [](const std::string& text) { std::u8string path; for (unsigned char byte : text) path.push_back(static_cast<char8_t>(byte)); return std::filesystem::path(path); };
    const auto model = to_path(model_text);
    std::error_code ec;
    if (!std::filesystem::is_regular_file(model, ec) || ec) throw RequestError("model_path must identify an existing regular file");
    Ort::Env environment(ORT_LOGGING_LEVEL_WARNING, "QuantForgeTyped");
    Ort::SessionOptions options;
    options.SetExecutionMode(ExecutionMode::ORT_SEQUENTIAL);
    std::uint64_t warmup_runs = 0, rounds = 0, runs_per_round = 0, intra_op_threads = 1;
    auto graph_level = GraphOptimizationLevel::ORT_DISABLE_ALL;
    std::uint64_t profiling_iterations = 0;
    std::filesystem::path profile_prefix;
    if (benchmark || profiling) {
        const auto& settings = request.at("settings");
        if (!settings.is_object()) throw RequestError("typed execution settings must be an object");
        warmup_runs = bounded_setting(settings, "warmup_runs", benchmark ? 50 : 5, 1, 10000);
        if (benchmark) {
            rounds = bounded_setting(settings, "rounds", 5, 1, 50);
            runs_per_round = bounded_setting(settings, "runs_per_round", 100, 1, 2000);
        } else {
            profiling_iterations = bounded_setting(settings, "profiling_iterations", 10, 1, 10000);
            const auto output_text = required_string(request, "output_dir");
            std::u8string output_utf8;
            for (const auto byte : output_text) output_utf8.push_back(static_cast<char8_t>(static_cast<unsigned char>(byte)));
            const std::filesystem::path output_path(output_utf8);
            if (!std::filesystem::is_directory(output_path)) throw RequestError("typed_profile output_dir must be an existing directory");
            profile_prefix = output_path / "quantforge-ort-profile";
            options.EnableProfiling(profile_prefix.c_str());
        }
        intra_op_threads = bounded_setting(settings, "intra_op_threads", 1, 1, 256);
        if (!settings.contains("graph_optimization_level") || !settings.at("graph_optimization_level").is_string()) throw RequestError("typed benchmark requires graph_optimization_level");
        graph_level = graph_optimization_level(settings);
    }
    options.SetGraphOptimizationLevel(graph_level);
    options.SetIntraOpNumThreads(static_cast<int>(intra_op_threads));
    options.SetInterOpNumThreads(1);
    const auto load_start = std::chrono::steady_clock::now();
    Ort::Session session(environment, model.c_str(), options);
    const auto load_duration_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - load_start).count();
    if (tensors_json->size() != session.GetInputCount()) throw RequestError("v2 must provide exactly one tensor for every ONNX input");
    std::vector<TypedInputTensor> tensors;
    std::set<std::string> seen;
    for (std::size_t index = 0; index < session.GetInputCount(); ++index) {
        auto tensor = parse_typed_input(session, index, (*tensors_json)[index]);
        if (!seen.insert(tensor.name).second) throw RequestError("duplicate input tensor name");
        tensors.push_back(std::move(tensor));
    }
    Ort::MemoryInfo memory = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
    std::vector<const char*> input_names;
    std::vector<Ort::Value> input_values;
    for (auto& tensor : tensors) {
        input_names.push_back(tensor.name.c_str());
        input_values.push_back(Ort::Value::CreateTensor(memory, tensor.bytes.data(), tensor.bytes.size(), tensor.shape.data(), tensor.shape.size(), tensor.type));
    }
    Ort::AllocatorWithDefaultOptions allocator;
    std::vector<Ort::AllocatedStringPtr> output_name_owners;
    std::vector<const char*> output_names;
    for (std::size_t index = 0; index < session.GetOutputCount(); ++index) {
        output_name_owners.push_back(session.GetOutputNameAllocated(index, allocator));
        output_names.push_back(output_name_owners.back().get());
    }
    std::vector<double> all_samples;
    Json round_samples = Json::array();
    auto run_once = [&]() { return session.Run(Ort::RunOptions{}, input_names.data(), input_values.data(), input_values.size(), output_names.data(), output_names.size()); };
    if (benchmark || profiling) {
        for (std::uint64_t index = 0; index < warmup_runs; ++index) (void)run_once();
        all_samples.reserve(static_cast<std::size_t>(rounds * runs_per_round));
        for (std::uint64_t round = 0; round < rounds; ++round) {
            Json samples = Json::array();
            for (std::uint64_t index = 0; index < runs_per_round; ++index) {
                const auto begin = std::chrono::steady_clock::now();
                (void)run_once();
                const auto elapsed = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - begin).count();
                all_samples.push_back(elapsed); samples.push_back(elapsed);
            }
            round_samples.push_back(std::move(samples));
        }
    }
    std::vector<Ort::Value> outputs;
    double profiled_inference_wall_ms = 0.0;
    if (profiling) {
        for (std::uint64_t index = 0; index < warmup_runs; ++index) (void)run_once();
        const auto profile_begin = std::chrono::steady_clock::now();
        for (std::uint64_t index = 0; index < profiling_iterations; ++index) outputs = run_once();
        profiled_inference_wall_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - profile_begin).count();
    } else {
        outputs = run_once();
    }
    Json result = Json::array();
    for (std::size_t index = 0; index < outputs.size(); ++index) {
        if (!outputs[index].IsTensor()) throw RequestError("typed inference supports tensor outputs only");
        const auto info = outputs[index].GetTensorTypeAndShapeInfo();
        const auto count = info.GetElementCount();
        if (count > kMaximumReturnedTensorElements) throw RequestError("inference output exceeds the 50 Ki-element response limit");
        Json shape = Json::array();
        for (const auto dimension : info.GetShape()) shape.push_back(dimension < 0 ? Json(nullptr) : Json(dimension));
        Json data = Json::array();
        const auto* raw = static_cast<const std::byte*>(outputs[index].GetTensorRawData());
        const auto type = info.GetElementType();
        if (type == ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT) {
            const auto* values = reinterpret_cast<const float*>(raw);
            for (std::size_t element = 0; element < count; ++element) if (!std::isfinite(values[element])) throw RequestError("model produced a non-finite float32 output");
        } else if (type == ONNX_TENSOR_ELEMENT_DATA_TYPE_DOUBLE) {
            const auto* values = reinterpret_cast<const double*>(raw);
            for (std::size_t element = 0; element < count; ++element) if (!std::isfinite(values[element])) throw RequestError("model produced a non-finite float64 output");
        } else if (type == ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16) {
            const auto* values = reinterpret_cast<const std::uint16_t*>(raw);
            for (std::size_t element = 0; element < count; ++element) if (!std::isfinite(Ort::Float16_t::FromBits(values[element]).ToFloat())) throw RequestError("model produced a non-finite float16 output");
        }
        for (std::size_t element = 0; element < count; ++element) {
            if (type == ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT) data.push_back(reinterpret_cast<const float*>(raw)[element]);
            else if (type == ONNX_TENSOR_ELEMENT_DATA_TYPE_DOUBLE) data.push_back(reinterpret_cast<const double*>(raw)[element]);
            else if (type == ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32) data.push_back(reinterpret_cast<const std::int32_t*>(raw)[element]);
            else if (type == ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64) data.push_back(reinterpret_cast<const std::int64_t*>(raw)[element]);
            else if (type == ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8) data.push_back(reinterpret_cast<const std::uint8_t*>(raw)[element]);
            else if (type == ONNX_TENSOR_ELEMENT_DATA_TYPE_INT8) data.push_back(reinterpret_cast<const std::int8_t*>(raw)[element]);
            else if (type == ONNX_TENSOR_ELEMENT_DATA_TYPE_BOOL) data.push_back(reinterpret_cast<const bool*>(raw)[element]);
            else if (type == ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16) data.push_back(Ort::Float16_t::FromBits(reinterpret_cast<const std::uint16_t*>(raw)[element]).ToFloat());
            else throw RequestError("ONNX output has an unsupported tensor dtype");
        }
        result.push_back(Json{{"name", output_names[index]}, {"element_type", element_type_name(type)}, {"shape", std::move(shape)}, {"data", std::move(data)}});
    }
    Json response{{"runtime_version", Ort::GetVersionString()}, {"execution_provider", "CPUExecutionProvider"}, {"inputs", tensors_json->size()}, {"outputs", std::move(result)}};
    if (benchmark) {
        auto sorted = all_samples; std::sort(sorted.begin(), sorted.end());
        const auto batch = tensors.empty() || tensors.front().shape.empty() ? 1 : static_cast<std::size_t>(tensors.front().shape.front());
        char* cpu_text = nullptr; std::size_t cpu_size = 0; (void)_dupenv_s(&cpu_text, &cpu_size, "PROCESSOR_IDENTIFIER");
        const std::unique_ptr<char, decltype(&std::free)> cpu(cpu_text, &std::free);
        const auto available_providers = Ort::GetAvailableProviders();
        response["benchmark"] = Json{{"runtime_version", Ort::GetVersionString()}, {"execution_provider", "CPUExecutionProvider"}, {"available_execution_providers", available_providers}, {"graph_optimization_level", required_string(request.at("settings"), "graph_optimization_level")}, {"os", "Windows"}, {"cpu", cpu == nullptr ? "unknown" : cpu.get()}, {"logical_processors", std::thread::hardware_concurrency()}, {"intra_op_threads", intra_op_threads}, {"batch_size", batch}, {"workload_sample_count", batch}, {"warmup_runs", warmup_runs}, {"rounds", rounds}, {"runs_per_round", runs_per_round}, {"sample_count", all_samples.size()}, {"load_duration_ms", load_duration_ms}, {"p50_latency_ms", percentile(sorted, .50)}, {"p95_latency_ms", percentile(sorted, .95)}, {"p99_latency_ms", percentile(sorted, .99)}, {"throughput_items_per_second", std::accumulate(all_samples.begin(), all_samples.end(), 0.0) > 0.0 ? 1000.0 * all_samples.size() * batch / std::accumulate(all_samples.begin(), all_samples.end(), 0.0) : 0.0}, {"round_latencies_ms", std::move(round_samples)}};
    }
    if (profiling) {
        const auto profile_path_text = session.EndProfilingAllocated(allocator);
        if (!profile_path_text || !profile_path_text.get()) throw RequestError("ONNX Runtime did not return a profile artifact path");
        const auto profile_path = to_path(profile_path_text.get());
        std::ifstream profile_stream(profile_path, std::ios::binary);
        if (!profile_stream) throw RequestError("could not open ONNX Runtime profiling artifact");
        Json profile_document;
        try { profile_stream >> profile_document; }
        catch (const std::exception& error) { throw RequestError(std::string("ONNX Runtime profile is invalid JSON: ") + error.what()); }
        if (!profile_document.is_array()) throw RequestError("ONNX Runtime profile root must be an event array");
        std::map<std::string, Json> aggregated;
        Json raw_events = Json::array();
        Json unmatched = Json::array();
        double total_operator_us = 0.0;
        for (const auto& event : profile_document) {
            if (!event.is_object() || event.value("cat", std::string{}) != "Node") continue;
            const auto args = event.find("args");
            const auto duration = event.find("dur");
            const auto event_name = event.value("name", std::string{});
            if (args == event.end() || !args->is_object() || duration == event.end() || !duration->is_number()) {
                unmatched.push_back(Json{{"event_name", event_name}, {"reason", "missing operator metadata or duration"}});
                continue;
            }
            const double duration_us = duration->get<double>();
            if (!std::isfinite(duration_us) || duration_us < 0.0) {
                unmatched.push_back(Json{{"event_name", event_name}, {"reason", "invalid duration"}});
                continue;
            }
            const auto op_name = args->value("op_name", std::string("unknown"));
            const auto provider = args->value("provider", std::string("unknown"));
            const auto node_index = args->contains("node_index") ? args->at("node_index").dump() : std::string("unmapped");
            const auto node_name = args->value("node_name", event_name);
            const auto key = node_index + "\0" + node_name + "\0" + op_name + "\0" + provider;
            auto& item = aggregated[key];
            if (item.is_null()) item = Json{{"node_identity", node_index}, {"node_name", node_name}, {"operator_type", op_name}, {"execution_provider", provider}, {"invocation_count", 0}, {"total_duration_us", 0.0}, {"minimum_duration_us", duration_us}, {"maximum_duration_us", duration_us}};
            item["invocation_count"] = item["invocation_count"].get<std::uint64_t>() + 1;
            item["total_duration_us"] = item["total_duration_us"].get<double>() + duration_us;
            item["average_duration_us"] = item["total_duration_us"].get<double>() / item["invocation_count"].get<std::uint64_t>();
            item["minimum_duration_us"] = std::min(item["minimum_duration_us"].get<double>(), duration_us);
            item["maximum_duration_us"] = std::max(item["maximum_duration_us"].get<double>(), duration_us);
            raw_events.push_back(Json{{"node_name", node_name}, {"operator_type", op_name}, {"execution_provider", provider}, {"duration_us", duration_us}, {"node_identity", node_index}});
            total_operator_us += duration_us;
        }
        Json operators = Json::array();
        for (auto& [key, item] : aggregated) {
            (void)key;
            item["percentage_of_operator_time"] = total_operator_us > 0.0 ? 100.0 * item["total_duration_us"].get<double>() / total_operator_us : 0.0;
            operators.push_back(std::move(item));
        }
        response["profiling"] = Json{{"schema_version", 1}, {"runtime_version", Ort::GetVersionString()},
            {"profile_path", profile_path.string()}, {"warmup_runs", warmup_runs}, {"profiling_iterations", profiling_iterations},
            {"profiled_inference_wall_ms", profiled_inference_wall_ms}, {"session_initialization_ms", load_duration_ms},
            {"event_count", raw_events.size()}, {"total_operator_duration_us", total_operator_us},
            {"unit", "microseconds"}, {"instrumented", true}, {"operators", std::move(operators)},
            {"events", std::move(raw_events)}, {"unmatched_events", std::move(unmatched)}};
    }
    return response;
}

Json typed_stream_evaluate(const Json& request) {
    const auto& inputs = request.at("inputs");
    const auto& settings = request.at("settings");
    const bool legacy_single = inputs.is_object() && inputs.contains("input_name");
    const bool adapter_v2 = inputs.contains("adapter");
    if (legacy_single) require_exact_keys(inputs, {"model_path", "input_name", "input_file_path", "labels_file_path", "sample_count", "batch_size", "sample_shape", "output_name", "class_dimension", "top_k"}, "typed stream inputs");
    else if (adapter_v2) require_exact_keys(inputs, {"model_path", "tensors", "labels_file_path", "sample_count", "batch_size", "adapter"}, "typed stream inputs");
    else require_exact_keys(inputs, {"model_path", "tensors", "labels_file_path", "sample_count", "batch_size", "output_name", "class_dimension", "top_k"}, "typed stream inputs");
    if (!settings.is_object() || !settings.contains("graph_optimization_level")) throw RequestError("typed stream settings require graph_optimization_level");
    const auto path_from_utf8 = [](const std::string& text) { std::u8string value; for (unsigned char byte : text) value.push_back(static_cast<char8_t>(byte)); return std::filesystem::path(value); };
    const auto model_path = path_from_utf8(required_string(inputs, "model_path"));
    const auto labels_path = path_from_utf8(required_string(inputs, "labels_file_path"));
    const auto adapter = adapter_v2 ? inputs.at("adapter") : Json{{"kind", "scores"}, {"tensor", required_string(inputs, "output_name")}, {"class_dimension", inputs.value("class_dimension", std::size_t{1})}, {"top_k", inputs.value("top_k", std::size_t{1})}};
    if (!adapter.is_object() || !adapter.contains("kind") || !adapter.at("kind").is_string() || !adapter.contains("tensor") || !adapter.at("tensor").is_string()) throw RequestError("stream output adapter is malformed");
    const auto adapter_kind = adapter.at("kind").get<std::string>();
    if (adapter_kind != "scores" && adapter_kind != "binary" && adapter_kind != "class_index") throw RequestError("streaming supports scores, binary, and class_index output adapters");
    const auto output_name = required_string(adapter, "tensor");
    const auto sample_count = inputs.at("sample_count").get<std::uint64_t>();
    const auto batch_size = inputs.at("batch_size").get<std::uint64_t>();
    const auto class_dimension = adapter.value("class_dimension", std::size_t{1});
    const auto top_k = adapter.value("top_k", std::size_t{1});
    const auto positive_index = adapter.value("positive_index", std::size_t{1});
    const auto threshold = adapter.value("threshold", 0.5);
    const auto logits = adapter.value("logits", false);
    if (adapter_kind == "binary" && (positive_index > 1 || !std::isfinite(threshold) || threshold < 0.0 || threshold > 1.0)) throw RequestError("stream binary adapter positive_index or threshold is invalid");
    if (sample_count == 0 || sample_count > 10'000'000 || batch_size == 0 || batch_size > 1024 || class_dimension > 1) throw RequestError("typed stream limits or class dimension are invalid");
    struct StreamTensor { std::string name; std::filesystem::path path; ONNXTensorElementDataType type; std::vector<std::int64_t> sample_shape; std::size_t sample_elements; std::size_t width; std::vector<std::byte> buffer; };
    const auto parse_type = [](const std::string& type) {
        if (type == "float32") return ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT;
        if (type == "float16") return ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16;
        if (type == "float64") return ONNX_TENSOR_ELEMENT_DATA_TYPE_DOUBLE;
        if (type == "int32") return ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32;
        if (type == "int64") return ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64;
        if (type == "uint8") return ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8;
        if (type == "int8") return ONNX_TENSOR_ELEMENT_DATA_TYPE_INT8;
        if (type == "bool") return ONNX_TENSOR_ELEMENT_DATA_TYPE_BOOL;
        throw RequestError("unsupported stream input dtype");
    };
    Json tensor_specs = inputs.contains("tensors") ? inputs.at("tensors") : Json::array({Json{{"name", inputs.at("input_name")}, {"path", inputs.at("input_file_path")}, {"element_type", "float32"}, {"sample_shape", inputs.at("sample_shape")}}});
    if (!tensor_specs.is_array() || tensor_specs.empty() || tensor_specs.size() > 64) throw RequestError("stream tensors must contain 1..64 named inputs");
    std::vector<StreamTensor> tensors;
    std::set<std::string> tensor_names;
    std::uint64_t bytes_per_sample = 0;
    for (const auto& spec : tensor_specs) {
        require_exact_keys(spec, {"name", "path", "element_type", "sample_shape"}, "stream tensor");
        StreamTensor tensor{required_string(spec, "name"), path_from_utf8(required_string(spec, "path")), parse_type(required_string(spec, "element_type")), read_shape(spec.at("sample_shape")), 1, 0, {}};
        if (!tensor_names.insert(tensor.name).second || tensor.sample_shape.empty()) throw RequestError("stream tensor names must be unique and sample shapes non-empty");
        for (auto dimension : tensor.sample_shape) {
            if (dimension <= 0 || static_cast<std::size_t>(dimension) > kMaximumTensorElements || tensor.sample_elements > kMaximumTensorElements / static_cast<std::size_t>(dimension)) throw RequestError("typed stream sample shape exceeds bounded tensor size");
            tensor.sample_elements *= static_cast<std::size_t>(dimension);
        }
        tensor.width = element_size(tensor.type);
        if (tensor.sample_elements > std::numeric_limits<std::uint64_t>::max() / tensor.width || bytes_per_sample > std::numeric_limits<std::uint64_t>::max() - tensor.sample_elements * tensor.width) throw RequestError("typed stream tensor byte size overflow");
        bytes_per_sample += tensor.sample_elements * tensor.width;
        tensors.push_back(std::move(tensor));
    }
    if (bytes_per_sample > (64ULL * 1024 * 1024) / batch_size) throw RequestError("typed stream batch exceeds the 64 MiB native memory bound");
    const auto label_bytes = sample_count * sizeof(std::uint32_t);
    std::error_code ec;
    if (std::filesystem::file_size(labels_path, ec) != label_bytes || ec) throw RequestError("typed stream label payload size does not match sample count");
    std::vector<std::ifstream> sources; sources.reserve(tensors.size());
    for (auto& tensor : tensors) {
        if (tensor.sample_elements * tensor.width > std::numeric_limits<std::uint64_t>::max() / sample_count || std::filesystem::file_size(tensor.path, ec) != sample_count * tensor.sample_elements * tensor.width || ec) throw RequestError("typed stream tensor file size does not match shape and sample count");
        sources.emplace_back(tensor.path, std::ios::binary);
        if (!sources.back()) throw RequestError("typed stream tensor file cannot be opened");
        tensor.buffer.resize(static_cast<std::size_t>(batch_size) * tensor.sample_elements * tensor.width);
    }
    std::ifstream labels(labels_path, std::ios::binary);
    if (!labels) throw RequestError("typed stream labels file cannot be opened");
    Ort::Env environment(ORT_LOGGING_LEVEL_WARNING, "QuantForgeTypedStream");
    Ort::SessionOptions options;
    options.SetExecutionMode(ExecutionMode::ORT_SEQUENTIAL);
    options.SetGraphOptimizationLevel(graph_optimization_level(settings));
    const auto threads = bounded_setting(settings, "intra_op_threads", 1, 1, 256);
    options.SetIntraOpNumThreads(static_cast<int>(threads)); options.SetInterOpNumThreads(1);
    const auto load_start = std::chrono::steady_clock::now();
    Ort::Session session(environment, model_path.c_str(), options);
    const double load_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - load_start).count();
    if (session.GetInputCount() != tensors.size() || session.GetOutputCount() < 1) throw RequestError("stream tensor count must match ONNX model input count");
    Ort::AllocatorWithDefaultOptions allocator;
    std::vector<std::string> input_name_storage; input_name_storage.reserve(tensors.size()); std::vector<const char*> input_name_ptrs; input_name_ptrs.reserve(tensors.size());
    std::vector<std::vector<std::int64_t>> shapes(tensors.size());
    for (std::size_t i = 0; i < tensors.size(); ++i) {
        auto input_name_owner = session.GetInputNameAllocated(i, allocator);
        const auto info = session.GetInputTypeInfo(i).GetTensorTypeAndShapeInfo();
        const auto model_shape = info.GetShape();
        if (tensors[i].name != input_name_owner.get() || info.GetElementType() != tensors[i].type || model_shape.size() != tensors[i].sample_shape.size() + 1) throw RequestError("stream tensor name, dtype or rank does not match ONNX input");
        for (std::size_t d = 1; d < model_shape.size(); ++d) if (model_shape[d] >= 0 && model_shape[d] != tensors[i].sample_shape[d - 1]) throw RequestError("stream tensor shape does not match ONNX input dimensions");
        shapes[i] = {static_cast<std::int64_t>(batch_size)}; shapes[i].insert(shapes[i].end(), tensors[i].sample_shape.begin(), tensors[i].sample_shape.end());
        input_name_storage.emplace_back(input_name_owner.get()); input_name_ptrs.push_back(input_name_storage.back().c_str());
    }
    std::size_t output_index = session.GetOutputCount();
    for (std::size_t i = 0; i < session.GetOutputCount(); ++i) {
        auto name = session.GetOutputNameAllocated(i, allocator);
        if (output_name == name.get()) { output_index = i; break; }
    }
    if (output_index == session.GetOutputCount()) throw RequestError("selected stream output does not exist");
    const auto output_info = session.GetOutputTypeInfo(output_index).GetTensorTypeAndShapeInfo();
    const auto output_shape = output_info.GetShape();
    const auto output_type = output_info.GetElementType();
    std::size_t classes = 1;
    if (adapter_kind == "scores") {
        if ((output_type != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT && output_type != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16 && output_type != ONNX_TENSOR_ELEMENT_DATA_TYPE_DOUBLE) || output_shape.size() != 2 || class_dimension > 1 || output_shape[class_dimension] < 2 || top_k == 0 || top_k > static_cast<std::size_t>(output_shape[class_dimension]) || (output_shape[1 - class_dimension] >= 0 && output_shape[1 - class_dimension] != static_cast<std::int64_t>(batch_size))) throw RequestError("streamed scores require a floating rank-two output with valid batch, class and top-k dimensions");
        classes = static_cast<std::size_t>(output_shape[class_dimension]);
    } else if (adapter_kind == "binary") {
        if ((output_type != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT && output_type != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16 && output_type != ONNX_TENSOR_ELEMENT_DATA_TYPE_DOUBLE) || !(output_shape.size() == 1 || (output_shape.size() == 2 && (output_shape[1] == 1 || output_shape[1] == 2))) || (output_shape[0] >= 0 && output_shape[0] != static_cast<std::int64_t>(batch_size))) throw RequestError("stream binary output must be floating [batch], [batch,1], or [batch,2]");
        classes = output_shape.size() == 2 ? static_cast<std::size_t>(output_shape[1]) : 1;
    } else if (output_shape.size() != 1 || (output_type != ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32 && output_type != ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64 && output_type != ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8 && output_type != ONNX_TENSOR_ELEMENT_DATA_TYPE_INT8) || (output_shape[0] >= 0 && output_shape[0] != static_cast<std::int64_t>(batch_size))) {
        throw RequestError("stream class_index output must be an integer [batch] tensor");
    }
    if (classes > kMaximumTensorElements || batch_size > kMaximumTensorElements / classes) throw RequestError("stream output batch exceeds bounded tensor elements");
    Ort::MemoryInfo memory = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
    std::vector<const char*> output_names;
    std::vector<Ort::AllocatedStringPtr> output_name_owners;
    for (std::size_t i = 0; i < session.GetOutputCount(); ++i) { output_name_owners.push_back(session.GetOutputNameAllocated(i, allocator)); output_names.push_back(output_name_owners.back().get()); }
    std::uint64_t correct = 0;
    std::uint64_t top_k_correct = 0;
    std::uint64_t offset = 0;
    const auto evaluation_start = std::chrono::steady_clock::now();
    char* progress_file_buffer = nullptr; std::size_t progress_file_size = 0;
    (void)_dupenv_s(&progress_file_buffer, &progress_file_size, "QUANTFORGE_PROGRESS_FILE");
    const std::unique_ptr<char, decltype(&std::free)> progress_file_owner(progress_file_buffer, &std::free);
    const char* progress_file = progress_file_owner.get();
    const auto publish_stream_progress = [&](std::uint64_t processed) {
        if (progress_file == nullptr || *progress_file == '\0') return;
        const auto elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - evaluation_start).count();
        PROCESS_MEMORY_COUNTERS_EX counters{}; counters.cb = sizeof(counters);
        const auto memory_bytes = GetProcessMemoryInfo(GetCurrentProcess(), reinterpret_cast<PROCESS_MEMORY_COUNTERS*>(&counters), sizeof(counters)) ? static_cast<std::uint64_t>(counters.WorkingSetSize) : 0ULL;
        const auto temporary = std::filesystem::path(progress_file).concat(L".native.tmp");
        std::ofstream progress(temporary, std::ios::binary | std::ios::trunc);
        if (!progress) return;
        progress << Json{{"status", "running"}, {"stage", "onnx_inference"}, {"records_processed", processed},
            {"total_records", sample_count}, {"throughput_records_per_second", elapsed > 0.0 ? processed / elapsed : 0.0},
            {"elapsed_ms", elapsed * 1000.0}, {"active_batch_size", batch_size}, {"memory_bytes", memory_bytes}}.dump();
        progress.close();
        std::error_code rename_error;
        std::filesystem::rename(temporary, progress_file, rename_error);
        if (rename_error) { std::filesystem::remove(progress_file, rename_error); rename_error.clear(); std::filesystem::rename(temporary, progress_file, rename_error); }
    };
    publish_stream_progress(0);
    while (offset < sample_count) {
        const auto count = static_cast<std::size_t>(std::min<std::uint64_t>(batch_size, sample_count - offset));
        const bool fixed_model_batch = std::any_of(tensors.begin(), tensors.end(), [&](const auto& tensor) {
            const auto index = static_cast<std::size_t>(&tensor - tensors.data());
            return session.GetInputTypeInfo(index).GetTensorTypeAndShapeInfo().GetShape().front() > 0;
        });
        const auto run_batch_count = fixed_model_batch ? static_cast<std::size_t>(batch_size) : count;
        for (const auto& tensor : tensors) {
            const auto model_batch = session.GetInputTypeInfo(static_cast<std::size_t>(&tensor - tensors.data())).GetTensorTypeAndShapeInfo().GetShape().front();
            if (model_batch > 0 && static_cast<std::uint64_t>(model_batch) != batch_size) throw RequestError("configured stream batch size must match fixed ONNX input batch");
        }
        std::vector<Ort::Value> tensors_values; tensors_values.reserve(tensors.size());
        for (std::size_t ti = 0; ti < tensors.size(); ++ti) {
            auto& tensor = tensors[ti]; const auto byte_count = count * tensor.sample_elements * tensor.width;
            std::fill(tensor.buffer.begin(), tensor.buffer.end(), std::byte{0});
            sources[ti].read(reinterpret_cast<char*>(tensor.buffer.data()), static_cast<std::streamsize>(byte_count));
            if (!sources[ti]) throw RequestError("typed stream input ended before the declared sample count");
            shapes[ti][0] = static_cast<std::int64_t>(run_batch_count);
            tensors_values.push_back(Ort::Value::CreateTensor(memory, tensor.buffer.data(), run_batch_count * tensor.sample_elements * tensor.width, shapes[ti].data(), shapes[ti].size(), tensor.type));
        }
        std::vector<std::uint32_t> expected(count);
        labels.read(reinterpret_cast<char*>(expected.data()), static_cast<std::streamsize>(count * sizeof(std::uint32_t)));
        if (!labels) throw RequestError("typed stream labels ended before the declared sample count");
        auto result = session.Run(Ort::RunOptions{}, input_name_ptrs.data(), tensors_values.data(), tensors_values.size(), output_names.data(), output_names.size());
        const auto& output = result[output_index];
        const auto info = output.GetTensorTypeAndShapeInfo();
        const auto actual_shape = info.GetShape();
        if (adapter_kind == "scores") {
            if (actual_shape.size() != 2 || actual_shape[class_dimension] != static_cast<std::int64_t>(classes) || actual_shape[1 - class_dimension] != static_cast<std::int64_t>(run_batch_count)) throw RequestError("runtime stream score output shape changed unexpectedly");
            const auto score_at = [&](std::size_t index) -> double {
                if (output_type == ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT) return output.GetTensorData<float>()[index];
                if (output_type == ONNX_TENSOR_ELEMENT_DATA_TYPE_DOUBLE) return output.GetTensorData<double>()[index];
                return output.GetTensorData<Ort::Float16_t>()[index].ToFloat();
            };
            for (std::size_t row = 0; row < count; ++row) {
                std::vector<std::pair<double, std::size_t>> ranked; ranked.reserve(classes);
                for (std::size_t cls = 0; cls < classes; ++cls) { const auto at = class_dimension == 1 ? row * classes + cls : cls * run_batch_count + row; const auto score = score_at(at); if (!std::isfinite(score)) throw RequestError("stream score output contains non-finite values"); ranked.emplace_back(score, cls); }
                std::partial_sort(ranked.begin(), ranked.begin() + static_cast<std::ptrdiff_t>(top_k), ranked.end(), [](const auto& left, const auto& right) { return left.first > right.first; });
                const auto best = ranked.front().second;
                if (expected[row] >= classes) throw RequestError("stream label is outside output class range");
                correct += static_cast<std::uint64_t>(best == expected[row]);
                top_k_correct += static_cast<std::uint64_t>(std::any_of(ranked.begin(), ranked.begin() + static_cast<std::ptrdiff_t>(top_k), [&](const auto& item) { return item.second == expected[row]; }));
            }
        } else if (adapter_kind == "binary") {
            if (actual_shape.empty() || actual_shape[0] != static_cast<std::int64_t>(run_batch_count)) throw RequestError("runtime binary output batch dimension changed unexpectedly");
            const auto value_at = [&](std::size_t index) -> double {
                if (output_type == ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT) return output.GetTensorData<float>()[index];
                if (output_type == ONNX_TENSOR_ELEMENT_DATA_TYPE_DOUBLE) return output.GetTensorData<double>()[index];
                return output.GetTensorData<Ort::Float16_t>()[index].ToFloat();
            };
            for (std::size_t row = 0; row < count; ++row) {
                if (expected[row] > 1) throw RequestError("binary stream label must be 0 or 1");
                const auto raw = value_at(classes == 2 ? row * 2 + positive_index : row * classes);
                if (!std::isfinite(raw)) throw RequestError("binary stream output contains a non-finite value");
                const auto probability = logits ? 1.0 / (1.0 + std::exp(-raw)) : raw;
                if (probability < 0.0 || probability > 1.0) throw RequestError("binary stream probability must be in [0,1]");
                const auto predicted = static_cast<std::uint32_t>(probability >= threshold);
                correct += static_cast<std::uint64_t>(predicted == expected[row]);
                top_k_correct += static_cast<std::uint64_t>(predicted == expected[row]);
            }
        } else {
            if (actual_shape.size() != 1 || actual_shape[0] != static_cast<std::int64_t>(run_batch_count)) throw RequestError("runtime class_index output must be [batch]");
            const auto label_count = adapter.value("label_count", std::size_t{0});
            for (std::size_t row = 0; row < count; ++row) {
                if (expected[row] >= label_count) throw RequestError("class-index label is outside configured class mapping");
                std::int64_t predicted = -1;
                switch (output_type) {
                    case ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32: predicted = output.GetTensorData<std::int32_t>()[row]; break;
                    case ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64: predicted = output.GetTensorData<std::int64_t>()[row]; break;
                    case ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8: predicted = output.GetTensorData<std::uint8_t>()[row]; break;
                    case ONNX_TENSOR_ELEMENT_DATA_TYPE_INT8: predicted = output.GetTensorData<std::int8_t>()[row]; break;
                    default: throw RequestError("stream class_index output dtype is unsupported");
                }
                if (predicted < 0 || static_cast<std::uint64_t>(predicted) >= label_count) throw RequestError("class-index output is outside configured class mapping");
                correct += static_cast<std::uint64_t>(static_cast<std::uint32_t>(predicted) == expected[row]);
                top_k_correct += static_cast<std::uint64_t>(static_cast<std::uint32_t>(predicted) == expected[row]);
            }
        }
        offset += count;
        const auto update_interval = std::max<std::uint64_t>(batch_size, sample_count / 100);
        if (offset == sample_count || offset % update_interval < batch_size) publish_stream_progress(offset);
    }
    const double evaluation_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - evaluation_start).count();
    // Benchmark the first batch in the same session; data ingestion is excluded.
    const auto bench_count = static_cast<std::size_t>(std::min<std::uint64_t>(batch_size, sample_count));
    const bool fixed_model_batch = std::any_of(tensors.begin(), tensors.end(), [&](const auto& tensor) {
        const auto index = static_cast<std::size_t>(&tensor - tensors.data());
        return session.GetInputTypeInfo(index).GetTensorTypeAndShapeInfo().GetShape().front() > 0;
    });
    const auto benchmark_run_count = fixed_model_batch ? static_cast<std::size_t>(batch_size) : bench_count;
    for (std::size_t ti = 0; ti < tensors.size(); ++ti) { std::fill(tensors[ti].buffer.begin(), tensors[ti].buffer.end(), std::byte{0}); sources[ti].clear(); sources[ti].seekg(0); sources[ti].read(reinterpret_cast<char*>(tensors[ti].buffer.data()), static_cast<std::streamsize>(bench_count * tensors[ti].sample_elements * tensors[ti].width)); shapes[ti][0] = static_cast<std::int64_t>(benchmark_run_count); }
    const auto warmup = bounded_setting(settings, "warmup_runs", 50, 1, 10000);
    const auto rounds = bounded_setting(settings, "rounds", 5, 1, 50);
    const auto runs = bounded_setting(settings, "runs_per_round", 100, 1, 2000);
    std::vector<Ort::Value> bench_tensors; bench_tensors.reserve(tensors.size());
    for (std::size_t ti = 0; ti < tensors.size(); ++ti) bench_tensors.push_back(Ort::Value::CreateTensor(memory, tensors[ti].buffer.data(), benchmark_run_count * tensors[ti].sample_elements * tensors[ti].width, shapes[ti].data(), shapes[ti].size(), tensors[ti].type));
    auto run = [&]() { return session.Run(Ort::RunOptions{}, input_name_ptrs.data(), bench_tensors.data(), bench_tensors.size(), output_names.data(), output_names.size()); };
    for (std::uint64_t i = 0; i < warmup; ++i) (void)run();
    std::vector<double> raw; Json round_latencies = Json::array();
    for (std::uint64_t r = 0; r < rounds; ++r) { Json samples = Json::array(); for (std::uint64_t i = 0; i < runs; ++i) { const auto begin = std::chrono::steady_clock::now(); (void)run(); const auto ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - begin).count(); raw.push_back(ms); samples.push_back(ms); } round_latencies.push_back(std::move(samples)); }
    auto sorted = raw; std::sort(sorted.begin(), sorted.end());
    char* cpu_text = nullptr; std::size_t cpu_size = 0; (void)_dupenv_s(&cpu_text, &cpu_size, "PROCESSOR_IDENTIFIER");
    const std::unique_ptr<char, decltype(&std::free)> cpu(cpu_text, &std::free);
    const auto total_ms = std::accumulate(raw.begin(), raw.end(), 0.0);
    Json benchmark = Json{{"runtime_version", Ort::GetVersionString()}, {"execution_provider", "CPUExecutionProvider"}, {"available_execution_providers", Ort::GetAvailableProviders()}, {"graph_optimization_level", required_string(settings, "graph_optimization_level")}, {"os", "Windows"}, {"cpu", cpu == nullptr ? "unknown" : cpu.get()}, {"logical_processors", std::thread::hardware_concurrency()}, {"intra_op_threads", threads}, {"batch_size", batch_size}, {"workload_sample_count", batch_size}, {"warmup_runs", warmup}, {"rounds", rounds}, {"runs_per_round", runs}, {"sample_count", raw.size()}, {"load_duration_ms", load_ms}, {"p50_latency_ms", percentile(sorted, .50)}, {"p95_latency_ms", percentile(sorted, .95)}, {"p99_latency_ms", percentile(sorted, .99)}, {"throughput_items_per_second", total_ms > 0.0 ? 1000.0 * raw.size() * batch_size / total_ms : 0.0}, {"round_latencies_ms", std::move(round_latencies)}};
    PROCESS_MEMORY_COUNTERS_EX memory_counters{};
    memory_counters.cb = sizeof(memory_counters);
    const auto peak_working_set_bytes = GetProcessMemoryInfo(GetCurrentProcess(), reinterpret_cast<PROCESS_MEMORY_COUNTERS*>(&memory_counters), sizeof(memory_counters)) ? static_cast<std::uint64_t>(memory_counters.PeakWorkingSetSize) : 0ULL;
    return Json{{"sample_count", sample_count}, {"correct_count", correct}, {"top1_accuracy", static_cast<double>(correct) / sample_count}, {"top_k", top_k}, {"top_k_correct_count", top_k_correct}, {"top_k_accuracy", static_cast<double>(top_k_correct) / sample_count}, {"evaluation_duration_ms", evaluation_ms}, {"rows_per_second", evaluation_ms > 0 ? sample_count * 1000.0 / evaluation_ms : 0.0}, {"peak_working_set_bytes", peak_working_set_bytes}, {"benchmark", std::move(benchmark)}};
}

Json evaluate_top1_model(const Json& request) {
    const auto& settings = request.at("settings");
    if (settings.size() != 1 || !settings.contains("graph_optimization_level")) {
        throw RequestError("evaluation settings require graph_optimization_level");
    }
    const auto& inputs = request.at("inputs");
    require_exact_keys(inputs,
                       {"model_path", "input_file_path", "input_name", "sample_count", "sample_shape"},
                       "evaluation inputs");
    const auto model_path_text = required_string(inputs, "model_path");
    const auto tensor_path_text = required_string(inputs, "input_file_path");
    const auto input_name = required_string(inputs, "input_name");
    const auto sample_count_json = inputs.at("sample_count");
    if (!sample_count_json.is_number_unsigned() || sample_count_json.get<std::uint64_t>() == 0 ||
        sample_count_json.get<std::uint64_t>() > kMaximumEvaluationSamples) {
        throw RequestError("sample_count must be in 1..=100000");
    }
    const auto sample_count = sample_count_json.get<std::uint64_t>();
    const auto input_shape = read_shape(inputs.at("sample_shape"));
    if (input_shape.size() < 2 || input_shape.front() != 1) {
        throw RequestError("top-1 evaluation requires a single-sample shape with a leading batch dimension of 1");
    }
    const auto values_per_sample = std::accumulate(input_shape.begin(), input_shape.end(), std::uint64_t{1},
        [](std::uint64_t value, std::int64_t dimension) {
            if (value > std::numeric_limits<std::uint64_t>::max() / static_cast<std::uint64_t>(dimension)) {
                throw RequestError("input tensor shape is too large");
            }
            return value * static_cast<std::uint64_t>(dimension);
        });
    const auto to_path = [](const std::string& text) {
        std::u8string utf8;
        utf8.reserve(text.size());
        for (const auto byte : text) {
            utf8.push_back(static_cast<char8_t>(static_cast<unsigned char>(byte)));
        }
        return std::filesystem::path(utf8);
    };
    const auto model_path = to_path(model_path_text);
    const auto tensor_path = to_path(tensor_path_text);
    std::error_code filesystem_error;
    if (!std::filesystem::is_regular_file(model_path, filesystem_error) || filesystem_error) {
        throw RequestError("model_path must identify an existing regular file");
    }
    filesystem_error.clear();
    if (!std::filesystem::is_regular_file(tensor_path, filesystem_error) || filesystem_error) {
        throw RequestError("input_file_path must identify an existing regular file");
    }
    if (sample_count > std::numeric_limits<std::uint64_t>::max() / values_per_sample / sizeof(float)) {
        throw RequestError("evaluation tensor byte size overflows");
    }
    const auto expected_bytes = sample_count * values_per_sample * sizeof(float);
    if (expected_bytes > kMaximumEvaluationTensorBytes) {
        throw RequestError("evaluation tensor dataset exceeds the 512 MiB worker limit");
    }
    if (std::filesystem::file_size(tensor_path, filesystem_error) != expected_bytes || filesystem_error) {
        throw RequestError("input tensor file size does not match sample_count and sample_shape");
    }

    Ort::Env environment(ORT_LOGGING_LEVEL_WARNING, "QuantForge");
    Ort::SessionOptions options;
    options.SetExecutionMode(ExecutionMode::ORT_SEQUENTIAL);
    options.SetGraphOptimizationLevel(graph_optimization_level(settings));
    options.SetIntraOpNumThreads(1);
    options.SetInterOpNumThreads(1);
    const auto load_start = std::chrono::steady_clock::now();
    Ort::Session session(environment, model_path.c_str(), options);
    const auto load_duration_ms = std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - load_start).count();
    if (session.GetInputCount() != 1 || session.GetOutputCount() != 1) {
        throw RequestError("top-1 evaluation requires a model with exactly one input and one output");
    }
    Ort::AllocatorWithDefaultOptions allocator;
    auto actual_input_name = session.GetInputNameAllocated(0, allocator);
    if (input_name != actual_input_name.get()) {
        throw RequestError("input_name does not match the model input");
    }
    const auto input_type = session.GetInputTypeInfo(0).GetTensorTypeAndShapeInfo();
    if (input_type.GetElementType() != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT ||
        input_type.GetShape() != input_shape) {
        throw RequestError("sample_shape must exactly match the float32 model input shape");
    }
    const auto output_type = session.GetOutputTypeInfo(0).GetTensorTypeAndShapeInfo();
    const auto output_shape = output_type.GetShape();
    if (output_type.GetElementType() != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT || output_shape.size() != 2 ||
        output_shape[0] != 1 || output_shape[1] < 2) {
        throw RequestError("top-1 evaluation requires float32 classifier output shape [1,classes]");
    }
    const auto class_count = static_cast<std::size_t>(output_shape[1]);
    auto output_name_owner = session.GetOutputNameAllocated(0, allocator);
    const char* input_names[] = {actual_input_name.get()};
    const char* output_names[] = {output_name_owner.get()};
    Ort::MemoryInfo memory_info = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
    Ort::RunOptions run_options;
    std::ifstream tensor_file(tensor_path, std::ios::binary);
    if (!tensor_file) {
        throw RequestError("could not open input tensor file");
    }
    std::vector<float> tensor(static_cast<std::size_t>(values_per_sample));
    Json predictions = Json::array();
    predictions.get_ref<Json::array_t&>().reserve(static_cast<std::size_t>(sample_count));
    for (std::uint64_t sample = 0; sample < sample_count; ++sample) {
        tensor_file.read(reinterpret_cast<char*>(tensor.data()),
                         static_cast<std::streamsize>(tensor.size() * sizeof(float)));
        if (!tensor_file) {
            throw RequestError("input tensor file ended before the declared sample_count");
        }
        if (std::any_of(tensor.begin(), tensor.end(), [](float value) { return !std::isfinite(value); })) {
            throw RequestError("evaluation inputs must contain finite float32 values");
        }
        auto input = Ort::Value::CreateTensor<float>(memory_info, tensor.data(), tensor.size(), input_shape.data(), input_shape.size());
        auto outputs = session.Run(run_options, input_names, &input, 1, output_names, 1);
        if (outputs.size() != 1 || !outputs.front().IsTensor() ||
            outputs.front().GetTensorTypeAndShapeInfo().GetElementType() != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT ||
            outputs.front().GetTensorTypeAndShapeInfo().GetShape() != output_shape) {
            throw RequestError("model produced an invalid classifier output");
        }
        const auto* scores = outputs.front().GetTensorData<float>();
        if (std::any_of(scores, scores + class_count, [](float score) { return !std::isfinite(score); })) {
            throw RequestError("model produced NaN or infinity scores");
        }
        const auto best = std::max_element(scores, scores + class_count);
        predictions.push_back(static_cast<std::uint64_t>(std::distance(scores, best)));
    }
    return Json{{"runtime_version", Ort::GetVersionString()},
                {"execution_provider", "CPUExecutionProvider"},
                {"input_name", input_name},
                {"sample_count", sample_count},
                {"class_count", class_count},
                {"load_duration_ms", load_duration_ms},
                {"predictions", std::move(predictions)}};
}

Json benchmark_evaluation_file(const Json& request) {
    const auto& inputs = request.at("inputs");
    require_exact_keys(inputs,
                       {"model_path", "input_file_path", "input_name", "sample_count", "sample_shape"},
                       "benchmark inputs");
    const auto model_text = required_string(inputs, "model_path");
    const auto tensor_text = required_string(inputs, "input_file_path");
    const auto input_name = required_string(inputs, "input_name");
    const auto count_json = inputs.at("sample_count");
    const auto input_shape = read_shape(inputs.at("sample_shape"));
    if (!count_json.is_number_unsigned() || count_json.get<std::uint64_t>() == 0 ||
        count_json.get<std::uint64_t>() > kMaximumEvaluationSamples || input_shape.size() < 2 || input_shape.front() != 1) {
        throw RequestError("benchmark inputs require 1..=100000 samples and a single-sample shape");
    }
    const auto workload_samples = count_json.get<std::uint64_t>();
    const auto values_per_sample = std::accumulate(input_shape.begin(), input_shape.end(), std::uint64_t{1},
        [](std::uint64_t value, std::int64_t dimension) {
            if (value > std::numeric_limits<std::uint64_t>::max() / static_cast<std::uint64_t>(dimension)) {
                throw RequestError("input tensor shape is too large");
            }
            return value * static_cast<std::uint64_t>(dimension);
        });
    if (workload_samples > std::numeric_limits<std::uint64_t>::max() / values_per_sample / sizeof(float)) {
        throw RequestError("benchmark tensor byte size overflows");
    }
    if (workload_samples * values_per_sample * sizeof(float) > kMaximumEvaluationTensorBytes) {
        throw RequestError("benchmark tensor dataset exceeds the 512 MiB worker limit");
    }
    const auto to_path = [](const std::string& text) {
        std::u8string utf8;
        utf8.reserve(text.size());
        for (const auto byte : text) {
            utf8.push_back(static_cast<char8_t>(static_cast<unsigned char>(byte)));
        }
        return std::filesystem::path(utf8);
    };
    const auto model_path = to_path(model_text);
    const auto tensor_path = to_path(tensor_text);
    std::error_code filesystem_error;
    if (!std::filesystem::is_regular_file(model_path, filesystem_error) || filesystem_error) {
        throw RequestError("model_path must identify an existing regular file");
    }
    filesystem_error.clear();
    if (!std::filesystem::is_regular_file(tensor_path, filesystem_error) || filesystem_error) {
        throw RequestError("input_file_path must identify an existing regular file");
    }
    if (std::filesystem::file_size(tensor_path, filesystem_error) != workload_samples * values_per_sample * sizeof(float) || filesystem_error) {
        throw RequestError("input tensor file size does not match sample_count and sample_shape");
    }

    const auto& settings = request.at("settings");
    for (auto item = settings.begin(); item != settings.end(); ++item) {
        if (item.key() != "warmup_runs" && item.key() != "rounds" &&
            item.key() != "runs_per_round" && item.key() != "intra_op_threads" &&
            item.key() != "graph_optimization_level") {
            throw RequestError("unsupported benchmark setting '" + item.key() + "'");
        }
    }
    const auto warmup_runs = bounded_setting(settings, "warmup_runs", 50, 1, 10'000);
    const auto rounds = bounded_setting(settings, "rounds", 5, 1, 50);
    const auto runs_per_round = bounded_setting(settings, "runs_per_round", 100, 1, 10'000);
    const auto intra_op_threads = bounded_setting(settings, "intra_op_threads", 1, 1, 256);
    if (rounds > kMaximumBenchmarkSamples / runs_per_round) {
        throw RequestError("benchmark sample count exceeds the 10,000-sample worker limit");
    }
    Ort::Env environment(ORT_LOGGING_LEVEL_WARNING, "QuantForge");
    Ort::SessionOptions options;
    options.SetExecutionMode(ExecutionMode::ORT_SEQUENTIAL);
    const auto graph_level = graph_optimization_level(settings);
    options.SetGraphOptimizationLevel(graph_level);
    options.SetIntraOpNumThreads(static_cast<int>(intra_op_threads));
    options.SetInterOpNumThreads(1);
    const auto load_start = std::chrono::steady_clock::now();
    Ort::Session session(environment, model_path.c_str(), options);
    const auto load_duration_ms = std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - load_start).count();
    if (session.GetInputCount() != 1 || session.GetOutputCount() != 1) {
        throw RequestError("file benchmark requires exactly one model input and one output");
    }
    Ort::AllocatorWithDefaultOptions allocator;
    auto actual_input_name = session.GetInputNameAllocated(0, allocator);
    const auto output_info = session.GetOutputTypeInfo(0).GetTensorTypeAndShapeInfo();
    const auto output_shape = output_info.GetShape();
    if (input_name != actual_input_name.get() ||
        session.GetInputTypeInfo(0).GetTensorTypeAndShapeInfo().GetElementType() != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT ||
        session.GetInputTypeInfo(0).GetTensorTypeAndShapeInfo().GetShape() != input_shape ||
        output_info.GetElementType() != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT || output_shape.size() != 2 ||
        output_shape[0] != 1 || output_shape[1] < 2) {
        throw RequestError("file benchmark requires matching float32 input and classifier output shapes");
    }
    const auto class_count = static_cast<std::size_t>(output_shape[1]);
    auto output_name_owner = session.GetOutputNameAllocated(0, allocator);
    const char* input_names[] = {actual_input_name.get()};
    const char* output_names[] = {output_name_owner.get()};
    Ort::MemoryInfo memory_info = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
    Ort::RunOptions run_options;
    std::ifstream input_file(tensor_path, std::ios::binary);
    if (!input_file) {
        throw RequestError("could not open benchmark tensor file");
    }
    std::vector<float> tensor(static_cast<std::size_t>(values_per_sample));
    std::uint64_t invocation = 0;
    const auto prepare_input = [&](std::vector<float>& values) {
        const auto sample_index = invocation++ % workload_samples;
        input_file.clear();
        input_file.seekg(static_cast<std::streamoff>(sample_index * tensor.size() * sizeof(float)));
        input_file.read(reinterpret_cast<char*>(values.data()), static_cast<std::streamsize>(values.size() * sizeof(float)));
        if (!input_file || std::any_of(values.begin(), values.end(), [](float value) { return !std::isfinite(value); })) {
            throw RequestError("benchmark tensor file contains truncated or non-finite values");
        }
    };
    const auto run_once = [&]() {
        prepare_input(tensor);
        auto input = Ort::Value::CreateTensor<float>(memory_info, tensor.data(), tensor.size(), input_shape.data(), input_shape.size());
        auto outputs = session.Run(run_options, input_names, &input, 1, output_names, 1);
        if (outputs.size() != 1 || !outputs.front().IsTensor() ||
            outputs.front().GetTensorTypeAndShapeInfo().GetElementType() != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT ||
            outputs.front().GetTensorTypeAndShapeInfo().GetShape() != output_shape) {
            throw RequestError("model produced an invalid benchmark output");
        }
        const auto* scores = outputs.front().GetTensorData<float>();
        if (std::any_of(scores, scores + class_count, [](float score) { return !std::isfinite(score); })) {
            throw RequestError("model produced NaN or infinity scores");
        }
    };
    for (std::uint64_t index = 0; index < warmup_runs; ++index) {
        run_once();
    }
    std::vector<double> samples_ms;
    samples_ms.reserve(static_cast<std::size_t>(rounds * runs_per_round));
    Json round_samples = Json::array();
    for (std::uint64_t round = 0; round < rounds; ++round) {
        Json values = Json::array();
        for (std::uint64_t run = 0; run < runs_per_round; ++run) {
            prepare_input(tensor);
            auto input = Ort::Value::CreateTensor<float>(memory_info, tensor.data(), tensor.size(), input_shape.data(), input_shape.size());
            const auto start = std::chrono::steady_clock::now();
            auto outputs = session.Run(run_options, input_names, &input, 1, output_names, 1);
            const auto elapsed = std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - start).count();
            if (outputs.size() != 1 || !outputs.front().IsTensor() ||
                outputs.front().GetTensorTypeAndShapeInfo().GetElementType() != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT ||
                outputs.front().GetTensorTypeAndShapeInfo().GetShape() != output_shape) {
                throw RequestError("model produced an invalid benchmark output");
            }
            const auto* scores = outputs.front().GetTensorData<float>();
            if (std::any_of(scores, scores + class_count, [](float score) { return !std::isfinite(score); })) {
                throw RequestError("model produced NaN or infinity scores");
            }
            samples_ms.push_back(elapsed);
            values.push_back(elapsed);
        }
        round_samples.push_back(std::move(values));
    }
    auto sorted = samples_ms;
    std::sort(sorted.begin(), sorted.end());
    const auto total_ms = std::accumulate(samples_ms.begin(), samples_ms.end(), 0.0);
    char* processor_text = nullptr;
    std::size_t processor_text_size = 0;
    (void)_dupenv_s(&processor_text, &processor_text_size, "PROCESSOR_IDENTIFIER");
    const std::unique_ptr<char, decltype(&std::free)> processor(processor_text, &std::free);
    const auto available_providers = Ort::GetAvailableProviders();
    return Json{{"runtime_version", Ort::GetVersionString()},
                {"execution_provider", "CPUExecutionProvider"},
                {"available_execution_providers", available_providers},
                {"graph_optimization_level", settings.value("graph_optimization_level", std::string("disable"))},
                {"os", "Windows"},
                {"cpu", processor == nullptr ? "unknown" : processor.get()},
                {"logical_processors", std::thread::hardware_concurrency()},
                {"intra_op_threads", intra_op_threads},
                {"batch_size", 1},
                {"workload_sample_count", workload_samples},
                {"warmup_runs", warmup_runs},
                {"rounds", rounds},
                {"runs_per_round", runs_per_round},
                {"sample_count", samples_ms.size()},
                {"load_duration_ms", load_duration_ms},
                {"p50_latency_ms", percentile(sorted, 0.50)},
                {"p95_latency_ms", percentile(sorted, 0.95)},
                {"p99_latency_ms", percentile(sorted, 0.99)},
                {"throughput_items_per_second", total_ms > 0.0 ? (1000.0 * static_cast<double>(samples_ms.size()) / total_ms) : 0.0},
                {"round_latencies_ms", std::move(round_samples)}};
}

std::uint64_t bounded_setting(const Json& settings,
                              std::string_view name,
                              std::uint64_t fallback,
                              std::uint64_t minimum,
                              std::uint64_t maximum) {
    if (!settings.contains(name)) {
        return fallback;
    }
    const auto& value = settings.at(name);
    if (!value.is_number_unsigned()) {
        throw RequestError("settings." + std::string(name) + " must be an unsigned integer");
    }
    const auto parsed = value.get<std::uint64_t>();
    if (parsed < minimum || parsed > maximum) {
        throw RequestError("settings." + std::string(name) + " is outside the supported range");
    }
    return parsed;
}

double percentile(const std::vector<double>& sorted, double quantile) {
    const auto position = quantile * static_cast<double>(sorted.size() - 1);
    const auto lower_index = static_cast<std::size_t>(position);
    const auto upper_index = std::min(lower_index + 1, sorted.size() - 1);
    const auto weight = position - static_cast<double>(lower_index);
    return sorted[lower_index] + weight * (sorted[upper_index] - sorted[lower_index]);
}

Json benchmark_model(const Json& request) {
    const auto model_path_text = required_string(request.at("inputs"), "model_path");
    std::u8string model_path_utf8;
    model_path_utf8.reserve(model_path_text.size());
    for (const auto byte : model_path_text) {
        model_path_utf8.push_back(static_cast<char8_t>(static_cast<unsigned char>(byte)));
    }
    const std::filesystem::path model_path(model_path_utf8);
    std::error_code filesystem_error;
    if (!std::filesystem::is_regular_file(model_path, filesystem_error) || filesystem_error) {
        throw RequestError("model_path must identify an existing regular file");
    }

    const auto& settings = request.at("settings");
    for (auto item = settings.begin(); item != settings.end(); ++item) {
        if (item.key() != "warmup_runs" && item.key() != "rounds" &&
            item.key() != "runs_per_round" && item.key() != "intra_op_threads") {
            throw RequestError("unsupported benchmark setting '" + item.key() + "'");
        }
    }
    const auto warmup_runs = bounded_setting(settings, "warmup_runs", 50, 1, 10'000);
    const auto rounds = bounded_setting(settings, "rounds", 5, 1, 50);
    const auto runs_per_round = bounded_setting(settings, "runs_per_round", 100, 1, 10'000);
    const auto intra_op_threads = bounded_setting(settings, "intra_op_threads", 1, 1, 256);
    if (rounds > kMaximumBenchmarkSamples / runs_per_round) {
        throw RequestError("benchmark sample count exceeds the 10,000-sample worker limit");
    }

    Ort::Env environment(ORT_LOGGING_LEVEL_WARNING, "QuantForge");
    Ort::SessionOptions options;
    options.SetExecutionMode(ExecutionMode::ORT_SEQUENTIAL);
    options.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_DISABLE_ALL);
    options.SetIntraOpNumThreads(static_cast<int>(intra_op_threads));
    options.SetInterOpNumThreads(1);
    const auto load_start = std::chrono::steady_clock::now();
    Ort::Session session(environment, model_path.c_str(), options);
    const auto load_duration_ms = std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - load_start).count();

    auto tensors = read_input_tensors(session, request.at("inputs"));
    Ort::MemoryInfo memory_info = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
    std::vector<const char*> input_names;
    std::vector<Ort::Value> input_values;
    input_names.reserve(tensors.size());
    input_values.reserve(tensors.size());
    for (auto& tensor : tensors) {
        input_names.push_back(tensor.name.c_str());
        input_values.push_back(Ort::Value::CreateTensor<float>(
            memory_info, tensor.data.data(), tensor.data.size(), tensor.shape.data(), tensor.shape.size()));
    }

    Ort::AllocatorWithDefaultOptions allocator;
    std::vector<Ort::AllocatedStringPtr> output_name_owners;
    std::vector<const char*> output_names;
    if (session.GetOutputCount() == 0) {
        throw RequestError("model must declare at least one output");
    }
    output_name_owners.reserve(session.GetOutputCount());
    output_names.reserve(session.GetOutputCount());
    for (std::size_t index = 0; index < session.GetOutputCount(); ++index) {
        output_name_owners.push_back(session.GetOutputNameAllocated(index, allocator));
        output_names.push_back(output_name_owners.back().get());
    }

    Ort::RunOptions run_options;
    for (std::uint64_t index = 0; index < warmup_runs; ++index) {
        auto outputs = session.Run(run_options,
                                   input_names.data(), input_values.data(), input_values.size(),
                                   output_names.data(), output_names.size());
        if (outputs.size() != output_names.size()) {
            throw RequestError("ONNX Runtime returned an unexpected warm-up output count");
        }
        validate_float_outputs(outputs);
    }

    std::vector<double> samples_ms;
    samples_ms.reserve(static_cast<std::size_t>(rounds * runs_per_round));
    Json round_samples = Json::array();
    for (std::uint64_t round = 0; round < rounds; ++round) {
        Json values = Json::array();
        for (std::uint64_t run = 0; run < runs_per_round; ++run) {
            const auto start = std::chrono::steady_clock::now();
            auto outputs = session.Run(run_options,
                                       input_names.data(), input_values.data(), input_values.size(),
                                       output_names.data(), output_names.size());
            const auto elapsed = std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - start).count();
            if (outputs.size() != output_names.size()) {
                throw RequestError("ONNX Runtime returned an unexpected benchmark output count");
            }
            validate_float_outputs(outputs);
            samples_ms.push_back(elapsed);
            values.push_back(elapsed);
        }
        round_samples.push_back(std::move(values));
    }

    auto sorted = samples_ms;
    std::sort(sorted.begin(), sorted.end());
    const auto total_ms = std::accumulate(samples_ms.begin(), samples_ms.end(), 0.0);
    const auto first_shape = tensors.empty() ? std::vector<std::int64_t>{} : tensors.front().shape;
    const auto batch_size = first_shape.empty() ? 1 : first_shape.front();
    char* processor_text = nullptr;
    std::size_t processor_text_size = 0;
    (void)_dupenv_s(&processor_text, &processor_text_size, "PROCESSOR_IDENTIFIER");
    const std::unique_ptr<char, decltype(&std::free)> processor(processor_text, &std::free);
    return Json{{"runtime_version", Ort::GetVersionString()},
                {"execution_provider", "CPUExecutionProvider"},
                {"os", "Windows"},
                {"cpu", processor == nullptr ? "unknown" : processor.get()},
                {"logical_processors", std::thread::hardware_concurrency()},
                {"intra_op_threads", intra_op_threads},
                {"batch_size", batch_size},
                {"warmup_runs", warmup_runs},
                {"rounds", rounds},
                {"runs_per_round", runs_per_round},
                {"sample_count", samples_ms.size()},
                {"load_duration_ms", load_duration_ms},
                {"p50_latency_ms", percentile(sorted, 0.50)},
                {"p95_latency_ms", percentile(sorted, 0.95)},
                {"p99_latency_ms", percentile(sorted, 0.99)},
                {"throughput_items_per_second", total_ms > 0.0
                    ? (1000.0 * static_cast<double>(samples_ms.size()) * static_cast<double>(batch_size) / total_ms)
                    : 0.0},
                {"round_latencies_ms", std::move(round_samples)}};
}

void validate_request(const Json& request) {
    require_exact_keys(request,
                       {"protocol_version", "request_id", "operation", "inputs", "settings", "limits", "output_dir"},
                       "request");
    if (!request.at("protocol_version").is_number_unsigned() ||
        (request.at("protocol_version").get<std::uint64_t>() != kProtocolVersion && request.at("protocol_version").get<std::uint64_t>() != kTypedProtocolVersion)) {
        throw RequestError("protocol_version must be 1 or 2");
    }
    (void)required_string(request, "request_id");
    (void)required_string(request, "operation");
    (void)required_string(request, "output_dir");
    if (!request.at("inputs").is_object() || !request.at("settings").is_object()) {
        throw RequestError("inputs and settings must be JSON objects");
    }
    const auto version = request.at("protocol_version").get<std::uint64_t>();
    if (version == kTypedProtocolVersion && request.at("operation") != "typed_infer" && request.at("operation") != "typed_benchmark" && request.at("operation") != "typed_profile" && request.at("operation") != "typed_stream_eval") {
        throw RequestError("protocol v2 supports typed_infer, typed_benchmark, typed_profile, and typed_stream_eval");
    }
    if (request.at("operation") == "typed_infer" && version != kTypedProtocolVersion) {
        throw RequestError("typed_infer requires protocol_version 2");
    }
    if (request.at("operation") == "typed_benchmark" && version != kTypedProtocolVersion) {
        throw RequestError("typed_benchmark requires protocol_version 2");
    }
    if (request.at("operation") == "typed_profile" && version != kTypedProtocolVersion) {
        throw RequestError("typed_profile requires protocol_version 2");
    }
    if (request.at("operation") == "typed_stream_eval" && version != kTypedProtocolVersion) throw RequestError("typed_stream_eval requires protocol_version 2");
    require_exact_keys(request.at("limits"), {"timeout_seconds"}, "limits");
    const auto timeout = request.at("limits").at("timeout_seconds");
    if (!timeout.is_number_unsigned() || timeout.get<std::uint64_t>() == 0) {
        throw RequestError("limits.timeout_seconds must be a positive integer");
    }
}

Json error_response(std::string request_id, std::string code, std::string message, std::uint32_t version = kProtocolVersion) {
    return Json{{"protocol_version", version},
                {"request_id", std::move(request_id)},
                {"status", "error"},
                {"error", {{"code", std::move(code)}, {"message", std::move(message)}}}};
}

} // namespace

int main() {
    std::string line;
    line.reserve(1024);
    char character = '\0';
    while (std::cin.get(character) && character != '\n') {
        if (line.size() == kMaximumRequestBytes) {
            std::cerr << "worker request exceeds 4 MiB limit\n";
            return 2;
        }
        if (character != '\r') {
            line.push_back(character);
        }
    }
    if (line.empty() || (!std::cin && !std::cin.eof())) {
        std::cerr << "worker expected one newline-delimited JSON request\n";
        return 2;
    }

    Json request;
    std::string request_id;
    try {
        request = parse_request(line);
        if (request.is_object() && request.contains("request_id") && request.at("request_id").is_string()) {
            request_id = request.at("request_id").get<std::string>();
        }
        validate_request(request);
    } catch (const std::exception& error) {
        if (request_id.empty()) {
            std::cerr << "invalid worker request: " << error.what() << '\n';
            return 2;
        }
        const auto version = request.contains("protocol_version") && request.at("protocol_version").is_number_unsigned()
            ? static_cast<std::uint32_t>(request.at("protocol_version").get<std::uint64_t>()) : kProtocolVersion;
        std::cout << error_response(request_id, "INVALID_INPUT", error.what(), version).dump() << '\n';
        return 0;
    }

    const auto start = std::chrono::steady_clock::now();
    Json response;
    try {
        Json result;
        if (request.at("operation") == "inspect") {
            result = inspect_model(request);
        } else if (request.at("operation") == "typed_infer") {
            result = typed_infer_model(request);
        } else if (request.at("operation") == "typed_benchmark") {
            result = typed_infer_model(request, true);
        } else if (request.at("operation") == "typed_profile") {
            result = typed_infer_model(request, false, true);
        } else if (request.at("operation") == "typed_stream_eval") {
            result = typed_stream_evaluate(request);
        } else if (request.at("operation") == "infer") {
            result = infer_model(request);
        } else if (request.at("operation") == "benchmark") {
            result = benchmark_model(request);
        } else if (request.at("operation") == "evaluate_top1") {
            result = evaluate_top1_model(request);
        } else if (request.at("operation") == "benchmark_file") {
            result = benchmark_evaluation_file(request);
        } else {
            throw RequestError("unsupported operation; this worker supports 'inspect', 'infer', 'benchmark', 'evaluate_top1', and 'benchmark_file'");
        }
        const auto elapsed = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
        response = Json{{"protocol_version", request.at("protocol_version")},
                        {"request_id", request_id},
                        {"status", "ok"},
                        {"result", std::move(result)},
                        {"duration_ms", elapsed}};
    } catch (const RequestError& error) {
        response = error_response(request_id, "INVALID_INPUT", error.what(), request.at("protocol_version").get<std::uint32_t>());
    } catch (const Ort::Exception& error) {
        response = error_response(request_id, "UNSUPPORTED_MODEL", error.what(), request.at("protocol_version").get<std::uint32_t>());
    } catch (const std::exception& error) {
        response = error_response(request_id, "INTERNAL_ERROR", error.what(), request.at("protocol_version").get<std::uint32_t>());
    }
    std::cout << response.dump() << '\n';
    return std::cout ? 0 : 3;
}
