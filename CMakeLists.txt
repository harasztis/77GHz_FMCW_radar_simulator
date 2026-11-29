cmake_minimum_required(VERSION 3.20)

project(radarsim VERSION 0.1.0 LANGUAGES CXX)

include(CTest)
include(FetchContent)

option(RADARSIM_ENABLE_OPENMP "Parallelize the fast propagation engine" ON)
option(RADARSIM_ENABLE_CUDA "Enable CUDA/cuFFT for range-Doppler FFTs" OFF)
option(RADARSIM_BUILD_TESTS "Build radarsim tests" ON)
option(RADARSIM_BUILD_BENCHMARK "Build the DSP benchmark" ON)

add_library(pocketfft INTERFACE)
target_include_directories(pocketfft INTERFACE
    ${CMAKE_CURRENT_SOURCE_DIR}/third_party/pocketfft)

add_library(radarsim_core
    src/radarsim.cpp
    src/scenario.cpp
    src/dsp.cpp
    src/cuda_fft_stub.cpp)
add_library(radarsim::core ALIAS radarsim_core)
target_compile_features(radarsim_core PUBLIC cxx_std_20)
target_include_directories(radarsim_core PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/src)
target_link_libraries(radarsim_core PRIVATE pocketfft)

if(RADARSIM_ENABLE_CUDA)
    include(CheckLanguage)
    check_language(CUDA)
    if(NOT CMAKE_CUDA_COMPILER)
        message(FATAL_ERROR "RADARSIM_ENABLE_CUDA is ON, but no CUDA compiler was found")
    endif()
    enable_language(CUDA)
    find_package(CUDAToolkit REQUIRED)
    target_sources(radarsim_core PRIVATE src/cuda_fft.cu)
    target_compile_definitions(radarsim_core PRIVATE RADARSIM_HAS_CUDA=1)
    target_link_libraries(radarsim_core PRIVATE CUDA::cudart CUDA::cufft)
    set_target_properties(radarsim_core PROPERTIES
        CUDA_STANDARD 17
        CUDA_STANDARD_REQUIRED YES)
endif()

if(RADARSIM_ENABLE_OPENMP)
    find_package(OpenMP QUIET COMPONENTS CXX)
    if(OpenMP_CXX_FOUND)
        target_link_libraries(radarsim_core PRIVATE OpenMP::OpenMP_CXX)
    endif()
endif()

add_executable(radarsim src/main.cpp)
target_link_libraries(radarsim PRIVATE radarsim::core)

if(MSVC)
    target_compile_options(radarsim_core PRIVATE
        $<$<COMPILE_LANGUAGE:CXX>:/W4>
        $<$<COMPILE_LANGUAGE:CXX>:/permissive->)
    target_compile_options(radarsim PRIVATE /W4 /permissive-)
else()
    target_compile_options(radarsim_core PRIVATE
        $<$<COMPILE_LANGUAGE:CXX>:-Wall>
        $<$<COMPILE_LANGUAGE:CXX>:-Wextra>
        $<$<COMPILE_LANGUAGE:CXX>:-Wpedantic>)
    target_compile_options(radarsim PRIVATE -Wall -Wextra -Wpedantic)
endif()

if(RADARSIM_BUILD_TESTS AND BUILD_TESTING)
    FetchContent_Declare(
        doctest
        GIT_REPOSITORY https://github.com/doctest/doctest.git
        GIT_TAG v2.4.11
        GIT_SHALLOW TRUE)
    FetchContent_MakeAvailable(doctest)
    add_executable(radarsim_tests
        tests/radarsim_tests.cpp
        tests/scenario_tests.cpp)
    target_link_libraries(radarsim_tests PRIVATE radarsim::core doctest::doctest)
    target_compile_features(radarsim_tests PRIVATE cxx_std_20)
    add_test(NAME radarsim_tests COMMAND radarsim_tests)
endif()

if(RADARSIM_BUILD_BENCHMARK)
    add_executable(radarsim_benchmark tests/benchmark.cpp)
    target_link_libraries(radarsim_benchmark PRIVATE radarsim::core)
    target_compile_features(radarsim_benchmark PRIVATE cxx_std_20)
    if(BUILD_TESTING)
        add_test(NAME radarsim_benchmark COMMAND radarsim_benchmark)
        set_tests_properties(radarsim_benchmark PROPERTIES LABELS benchmark)
    endif()
endif()