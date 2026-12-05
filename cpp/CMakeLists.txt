cmake_minimum_required(VERSION 3.20)
project(tenferro_benchmark_cpp_helpers LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

add_library(einsum_plan STATIC
    einsum_plan.cpp
)
target_include_directories(einsum_plan PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}
)

enable_testing()
add_executable(einsum_plan_test
    einsum_plan_test.cpp
)
target_link_libraries(einsum_plan_test PRIVATE einsum_plan)
add_test(NAME einsum_plan_test COMMAND einsum_plan_test)

# Optional LibTorch C++ reference arm for the CPU latency suites
# (tenferro-benchmark#548). The default build stays torch-free.
option(BUILD_LIBTORCH_REFERENCE_BENCHMARK
    "Build the LibTorch C++ reference benchmark" OFF)
if(BUILD_LIBTORCH_REFERENCE_BENCHMARK)
    find_package(Torch REQUIRED)
    add_executable(benchmark_libtorch_reference
        benchmark_libtorch_reference.cpp
    )
    separate_arguments(TORCH_CXX_FLAG_LIST UNIX_COMMAND "${TORCH_CXX_FLAGS}")
    target_compile_options(benchmark_libtorch_reference PRIVATE ${TORCH_CXX_FLAG_LIST})
    target_link_libraries(benchmark_libtorch_reference PRIVATE ${TORCH_LIBRARIES})
    set_target_properties(benchmark_libtorch_reference PROPERTIES
        CXX_STANDARD 17
        BUILD_WITH_INSTALL_RPATH ON
        INSTALL_RPATH "${TORCH_INSTALL_PREFIX}/lib"
    )
endif()
