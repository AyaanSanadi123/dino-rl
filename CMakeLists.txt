cmake_minimum_required(VERSION 3.16)
project(dino_rl LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

option(DINO_BUILD_HUMAN  "Build Raylib C++ renderer and play_human executable" ON)
option(DINO_BUILD_PYTHON "Build headless pybind11 dino_cpp module for RL"      ON)

# 1. Header-only unified game engine & canonical DinoState
add_library(dino_engine INTERFACE)
target_include_directories(dino_engine INTERFACE "${CMAKE_CURRENT_SOURCE_DIR}/engine/include")

# 2. Human playable target (Raylib renderer + play_human app)
if(DINO_BUILD_HUMAN)
    include(FetchContent)
    FetchContent_Declare(
        raylib
        URL https://github.com/raysan5/raylib/archive/refs/tags/5.0.tar.gz
        DOWNLOAD_EXTRACT_TIMESTAMP TRUE
    )
    FetchContent_MakeAvailable(raylib)

    add_library(dino_renderer STATIC engine/src/renderer.cpp)
    target_link_libraries(dino_renderer PUBLIC dino_engine PRIVATE raylib)

    add_executable(play_human apps/play_human.cpp)
    target_link_libraries(play_human PRIVATE dino_renderer raylib)
endif()

# 3. Headless Python pybind11 extension (no Raylib dependency)
if(DINO_BUILD_PYTHON)
    find_package(Python 3 COMPONENTS Interpreter Development REQUIRED)

    find_package(pybind11 CONFIG QUIET)
    if(NOT pybind11_FOUND)
        execute_process(
            COMMAND "${Python_EXECUTABLE}" -c "import pybind11; print(pybind11.get_cmake_dir())"
            OUTPUT_VARIABLE _pybind11_dir
            OUTPUT_STRIP_TRAILING_WHITESPACE
        )
        list(APPEND CMAKE_PREFIX_PATH "${_pybind11_dir}")
        find_package(pybind11 REQUIRED)
    endif()

    pybind11_add_module(dino_cpp engine/bindings/pybind_module.cpp)
    target_link_libraries(dino_cpp PRIVATE dino_engine)

    if(MSVC)
        target_compile_options(dino_cpp PRIVATE /O2)
    else()
        target_compile_options(dino_cpp PRIVATE -O3 -Wall -Wextra)
    endif()
endif()
