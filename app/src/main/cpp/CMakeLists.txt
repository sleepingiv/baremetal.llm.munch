cmake_minimum_required(VERSION 3.22.1)
project(munch_engine LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

add_library(munch_engine SHARED
    munch_engine.cpp
)

target_include_directories(munch_engine PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})

target_compile_options(munch_engine PRIVATE
    -O3
    -Wall
    -Wextra
    -Wno-unused-parameter
    -fvisibility=hidden
)

if(ANDROID_ABI STREQUAL "arm64-v8a")
    # Snapdragon 870 (SM8250-AC / Kryo 585) supports ARMv8.2-A + DotProd + FP16.
    target_compile_options(munch_engine PRIVATE
        -march=armv8.2-a+dotprod+fp16
    )
endif()

find_library(LOG_LIB log REQUIRED)
find_library(ANDROID_LIB android REQUIRED)
find_library(DL_LIB dl REQUIRED)

target_link_libraries(munch_engine
    ${LOG_LIB}
    ${ANDROID_LIB}
    ${DL_LIB}
)
