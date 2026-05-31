cmake_minimum_required(VERSION 3.18)
project(armonia VERSION 0.1.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

find_package(Torch REQUIRED)
find_package(yaml-cpp REQUIRED)
find_package(fmt REQUIRED)

file(GLOB_RECURSE ARMONIA_SOURCES
    "src/*.cpp"
    "tools/*.cpp"
)

file(GLOB_RECURSE ARMONIA_HEADERS
    "src/*.h"
)

add_executable(armonia_train tools/train.cpp
    src/core/attention.cpp
    src/core/transformer.cpp
    src/core/layers.cpp
    src/model/model.cpp
    src/model/tokenizer.cpp
    src/model/patch_encoder.cpp
    src/training/trainer.cpp
    src/training/optimizer.cpp
    src/training/dataset.cpp
    src/training/dpo_trainer.cpp
    src/data/abc_parser.cpp
    src/utils/config.cpp
    src/utils/checkpoint.cpp
)

add_executable(armonia_generate tools/generate.cpp
    src/core/attention.cpp
    src/core/transformer.cpp
    src/core/layers.cpp
    src/model/model.cpp
    src/model/tokenizer.cpp
    src/model/patch_encoder.cpp
    src/inference/generator.cpp
    src/data/abc_parser.cpp
    src/utils/config.cpp
    src/utils/checkpoint.cpp
)

add_executable(armonia_preprocess tools/preprocess.cpp
    src/data/abc_parser.cpp
    src/utils/config.cpp
)

target_include_directories(armonia_train PRIVATE src)
target_include_directories(armonia_generate PRIVATE src)
target_include_directories(armonia_preprocess PRIVATE src)

target_link_libraries(armonia_train PRIVATE ${TORCH_LIBRARIES} yaml-cpp fmt)
target_link_libraries(armonia_generate PRIVATE ${TORCH_LIBRARIES} yaml-cpp fmt)
target_link_libraries(armonia_preprocess PRIVATE yaml-cpp fmt)

set_property(TARGET armonia_train PROPERTY CXX_STANDARD 17)
set_property(TARGET armonia_generate PROPERTY CXX_STANDARD 17)
set_property(TARGET armonia_preprocess PROPERTY CXX_STANDARD 17)

if(MSVC)
    set(CMAKE_MSVC_RUNTIME_LIBRARY "MultiThreadedDLL")
    target_compile_options(armonia_train PRIVATE /EHsc /MP /bigobj)
    target_compile_options(armonia_generate PRIVATE /EHsc /MP /bigobj)
    target_compile_options(armonia_preprocess PRIVATE /EHsc /MP /bigobj)
else()
    target_compile_options(armonia_train PRIVATE -O3 -march=native -ffast-math)
    target_compile_options(armonia_generate PRIVATE -O3 -march=native -ffast-math)
    target_compile_options(armonia_preprocess PRIVATE -O3 -march=native -ffast-math)
endif()

if(CUDA_FOUND)
    message(STATUS "CUDA enabled")
    set_property(TARGET armonia_train PROPERTY CUDA_ARCHITECTURES "80;86;89")
    set_property(TARGET armonia_generate PROPERTY CUDA_ARCHITECTURES "80;86;89")
endif()

add_test(NAME test_attention
    COMMAND ${CMAKE_COMMAND} -E echo "Test placeholder")

install(TARGETS armonia_train armonia_generate armonia_preprocess
    RUNTIME DESTINATION bin)
