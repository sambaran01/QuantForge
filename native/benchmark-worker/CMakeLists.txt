cmake_minimum_required(VERSION 3.21)
project(quantforge_benchmark_worker VERSION 0.1.0 LANGUAGES CXX)

if(NOT WIN32 OR NOT MSVC)
    message(FATAL_ERROR "The current release target is Windows x64 with MSVC")
endif()

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

set(QUANTFORGE_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/../..")
set(ONNXRUNTIME_ROOT "${QUANTFORGE_ROOT}/build/deps/onnxruntime-1.30.0" CACHE PATH
    "Root of the pinned ONNX Runtime CPU NuGet package")
set(JSON_INCLUDE_DIR "${QUANTFORGE_ROOT}/native/third_party" CACHE PATH
    "Directory containing nlohmann/json.hpp")

set(ONNXRUNTIME_INCLUDE_DIR "${ONNXRUNTIME_ROOT}/build/native/include")
set(ONNXRUNTIME_LIBRARY "${ONNXRUNTIME_ROOT}/runtimes/win-x64/native/onnxruntime.lib")
set(ONNXRUNTIME_RUNTIME_DIR "${ONNXRUNTIME_ROOT}/runtimes/win-x64/native")

foreach(required_file IN ITEMS
    "${ONNXRUNTIME_INCLUDE_DIR}/onnxruntime_cxx_api.h"
    "${ONNXRUNTIME_LIBRARY}"
    "${ONNXRUNTIME_RUNTIME_DIR}/onnxruntime.dll"
    "${ONNXRUNTIME_RUNTIME_DIR}/onnxruntime_providers_shared.dll"
    "${JSON_INCLUDE_DIR}/nlohmann/json.hpp")
    if(NOT EXISTS "${required_file}")
        message(FATAL_ERROR "Required native dependency is missing: ${required_file}. Run scripts/Provision-WindowsNative.ps1.")
    endif()
endforeach()

add_executable(quantforge-benchmark-worker src/main.cpp)
target_include_directories(quantforge-benchmark-worker SYSTEM PRIVATE
    "${ONNXRUNTIME_INCLUDE_DIR}"
    "${JSON_INCLUDE_DIR}")
target_link_libraries(quantforge-benchmark-worker PRIVATE "${ONNXRUNTIME_LIBRARY}" Psapi)
target_compile_options(quantforge-benchmark-worker PRIVATE /W4 /WX /permissive- /EHsc /utf-8)

add_custom_command(TARGET quantforge-benchmark-worker POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E copy_if_different
        "${ONNXRUNTIME_RUNTIME_DIR}/onnxruntime.dll"
        "${ONNXRUNTIME_RUNTIME_DIR}/onnxruntime_providers_shared.dll"
        "$<TARGET_FILE_DIR:quantforge-benchmark-worker>")

install(TARGETS quantforge-benchmark-worker RUNTIME DESTINATION .)
install(FILES
    "${ONNXRUNTIME_RUNTIME_DIR}/onnxruntime.dll"
    "${ONNXRUNTIME_RUNTIME_DIR}/onnxruntime_providers_shared.dll"
    DESTINATION .)
install(FILES
    "${ONNXRUNTIME_ROOT}/LICENSE"
    "${ONNXRUNTIME_ROOT}/ThirdPartyNotices.txt"
    DESTINATION licenses/onnxruntime)
install(FILES
    "${QUANTFORGE_ROOT}/native/third_party/nlohmann/LICENSE.MIT"
    DESTINATION licenses/nlohmann)

include(CTest)
if(BUILD_TESTING)
    find_package(Python3 COMPONENTS Interpreter REQUIRED)
    set(TYPED_FIXTURE_DIR "${CMAKE_CURRENT_BINARY_DIR}/typed-fixtures")
    execute_process(
        COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/tests/generate_typed_fixture.py" "${TYPED_FIXTURE_DIR}"
        RESULT_VARIABLE TYPED_FIXTURE_RESULT
        ERROR_VARIABLE TYPED_FIXTURE_ERROR)
    if(NOT TYPED_FIXTURE_RESULT EQUAL 0)
        message(FATAL_ERROR "Could not generate offline typed ONNX fixtures: ${TYPED_FIXTURE_ERROR}")
    endif()
    add_test(NAME worker_protocol_invalid_model
        COMMAND ${CMAKE_COMMAND}
            "-DWORKER=$<TARGET_FILE:quantforge-benchmark-worker>"
            "-DREQUEST=${CMAKE_CURRENT_SOURCE_DIR}/tests/invalid-model-request.json"
            "-DEXPECTED_CODE=INVALID_INPUT"
            -P "${CMAKE_CURRENT_SOURCE_DIR}/tests/worker_response_test.cmake")
    add_test(NAME worker_protocol_unknown_operation
        COMMAND ${CMAKE_COMMAND}
            "-DWORKER=$<TARGET_FILE:quantforge-benchmark-worker>"
            "-DREQUEST=${CMAKE_CURRENT_SOURCE_DIR}/tests/unknown-operation-request.json"
            "-DEXPECTED_CODE=INVALID_INPUT"
            -P "${CMAKE_CURRENT_SOURCE_DIR}/tests/worker_response_test.cmake")
    add_test(NAME worker_rejects_wrong_tensor_shape
        COMMAND ${CMAKE_COMMAND}
            "-DWORKER=$<TARGET_FILE:quantforge-benchmark-worker>"
            "-DREQUEST=${CMAKE_CURRENT_SOURCE_DIR}/tests/invalid-shape-request.json"
            "-DMODEL_PATH=${CMAKE_CURRENT_SOURCE_DIR}/tests/fixtures/identity.onnx"
            "-DEXPECTED_CODE=INVALID_INPUT"
            -P "${CMAKE_CURRENT_SOURCE_DIR}/tests/worker_response_test.cmake")
    add_test(NAME worker_inspects_valid_onnx_model
        COMMAND ${CMAKE_COMMAND}
            "-DWORKER=$<TARGET_FILE:quantforge-benchmark-worker>"
            "-DREQUEST=${CMAKE_CURRENT_SOURCE_DIR}/tests/inspect-model-request.json"
            "-DMODEL_PATH=${CMAKE_CURRENT_SOURCE_DIR}/tests/fixtures/identity.onnx"
            -P "${CMAKE_CURRENT_SOURCE_DIR}/tests/worker_response_test.cmake")
    add_test(NAME worker_runs_cpu_inference
        COMMAND ${CMAKE_COMMAND}
            "-DWORKER=$<TARGET_FILE:quantforge-benchmark-worker>"
            "-DREQUEST=${CMAKE_CURRENT_SOURCE_DIR}/tests/infer-model-request.json"
            "-DMODEL_PATH=${CMAKE_CURRENT_SOURCE_DIR}/tests/fixtures/identity.onnx"
            -P "${CMAKE_CURRENT_SOURCE_DIR}/tests/worker_response_test.cmake")
    add_test(NAME worker_runs_versioned_typed_inference
        COMMAND ${CMAKE_COMMAND}
            "-DWORKER=$<TARGET_FILE:quantforge-benchmark-worker>"
            "-DREQUEST=${TYPED_FIXTURE_DIR}/typed-infer-request.json"
            "-DMODEL_PATH=${CMAKE_CURRENT_SOURCE_DIR}/tests/fixtures/identity.onnx"
            -P "${CMAKE_CURRENT_SOURCE_DIR}/tests/worker_response_test.cmake")
    add_test(NAME worker_runs_typed_two_input_inference
        COMMAND ${CMAKE_COMMAND}
            "-DWORKER=$<TARGET_FILE:quantforge-benchmark-worker>"
            "-DREQUEST=${TYPED_FIXTURE_DIR}/typed-two-input-request.json"
            "-DMODEL_PATH=${TYPED_FIXTURE_DIR}/typed-two-input.onnx"
            -P "${CMAKE_CURRENT_SOURCE_DIR}/tests/worker_response_test.cmake")
    add_test(NAME worker_benchmarks_typed_two_input_tensors
        COMMAND ${CMAKE_COMMAND}
            "-DWORKER=$<TARGET_FILE:quantforge-benchmark-worker>"
            "-DREQUEST=${TYPED_FIXTURE_DIR}/typed-benchmark-request.json"
            "-DMODEL_PATH=${TYPED_FIXTURE_DIR}/typed-two-input.onnx"
            -P "${CMAKE_CURRENT_SOURCE_DIR}/tests/worker_response_test.cmake")
    add_test(NAME worker_profiles_typed_two_input_operators
        COMMAND ${CMAKE_COMMAND}
            "-DWORKER=$<TARGET_FILE:quantforge-benchmark-worker>"
            "-DREQUEST=${TYPED_FIXTURE_DIR}/typed-profile-request.json"
            "-DMODEL_PATH=${TYPED_FIXTURE_DIR}/typed-two-input.onnx"
            -P "${CMAKE_CURRENT_SOURCE_DIR}/tests/worker_response_test.cmake")
    add_test(NAME worker_runs_dynamic_batch_inference
        COMMAND ${CMAKE_COMMAND}
            "-DWORKER=$<TARGET_FILE:quantforge-benchmark-worker>"
            "-DREQUEST=${TYPED_FIXTURE_DIR}/typed-dynamic-batch-request.json"
            "-DMODEL_PATH=${TYPED_FIXTURE_DIR}/typed-dynamic-batch.onnx"
            -P "${CMAKE_CURRENT_SOURCE_DIR}/tests/worker_response_test.cmake")
    foreach(TENSOR_DTYPE IN ITEMS float16 float64 int32 int64 uint8 int8 bool)
        add_test(NAME worker_runs_typed_${TENSOR_DTYPE}_inference
            COMMAND ${CMAKE_COMMAND}
                "-DWORKER=$<TARGET_FILE:quantforge-benchmark-worker>"
                "-DREQUEST=${TYPED_FIXTURE_DIR}/typed-${TENSOR_DTYPE}-request.json"
                "-DMODEL_PATH=${TYPED_FIXTURE_DIR}/typed-identity-${TENSOR_DTYPE}.onnx"
                -P "${CMAKE_CURRENT_SOURCE_DIR}/tests/worker_response_test.cmake")
    endforeach()
    add_test(NAME worker_benchmarks_cpu_inference
        COMMAND ${CMAKE_COMMAND}
            "-DWORKER=$<TARGET_FILE:quantforge-benchmark-worker>"
            "-DREQUEST=${CMAKE_CURRENT_SOURCE_DIR}/tests/benchmark-model-request.json"
            "-DMODEL_PATH=${CMAKE_CURRENT_SOURCE_DIR}/tests/fixtures/identity.onnx"
            -P "${CMAKE_CURRENT_SOURCE_DIR}/tests/worker_response_test.cmake")
    add_test(NAME worker_rejects_incorrect_evaluation_file_size
        COMMAND ${CMAKE_COMMAND}
            "-DWORKER=$<TARGET_FILE:quantforge-benchmark-worker>"
            "-DREQUEST=${CMAKE_CURRENT_SOURCE_DIR}/tests/invalid-evaluation-file-request.json"
            "-DMODEL_PATH=${CMAKE_CURRENT_SOURCE_DIR}/tests/fixtures/identity.onnx"
            "-DTENSOR_PATH=${CMAKE_CURRENT_BINARY_DIR}/one-byte-tensor.bin"
            "-DEXPECTED_CODE=INVALID_INPUT"
            -P "${CMAKE_CURRENT_SOURCE_DIR}/tests/worker_response_test.cmake")
    add_test(NAME worker_rejects_incorrect_benchmark_file_size
        COMMAND ${CMAKE_COMMAND}
            "-DWORKER=$<TARGET_FILE:quantforge-benchmark-worker>"
            "-DREQUEST=${CMAKE_CURRENT_SOURCE_DIR}/tests/invalid-benchmark-file-request.json"
            "-DMODEL_PATH=${CMAKE_CURRENT_SOURCE_DIR}/tests/fixtures/identity.onnx"
            "-DTENSOR_PATH=${CMAKE_CURRENT_BINARY_DIR}/one-byte-benchmark-tensor.bin"
            "-DEXPECTED_CODE=INVALID_INPUT"
            -P "${CMAKE_CURRENT_SOURCE_DIR}/tests/worker_response_test.cmake")
    add_test(NAME worker_evaluates_and_benchmarks_generic_tensor_shape
        COMMAND powershell.exe -NoProfile -ExecutionPolicy Bypass
            -File "${CMAKE_CURRENT_SOURCE_DIR}/tests/file_tensor_classifier_test.ps1"
            -Worker "$<TARGET_FILE:quantforge-benchmark-worker>"
            -Model "${CMAKE_CURRENT_SOURCE_DIR}/tests/fixtures/tiny-classifier-1x3.onnx")
endif()
