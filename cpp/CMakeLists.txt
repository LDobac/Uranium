cmake_minimum_required(VERSION 3.24)
project(uranium_cpp C CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_C_STANDARD 11)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

set(URANIUM_ZSTD_VERSION 10507)
set(URANIUM_CPP_OUT "${CMAKE_CURRENT_LIST_DIR}/../build/cpp/lib" CACHE PATH "C++ library output folder")

function(uranium_fixed_options target)
  if(MSVC)
    target_compile_options(${target} PRIVATE /O2 /fp:precise /utf-8 /W3 /EHsc)
    target_compile_definitions(${target} PRIVATE _CRT_SECURE_NO_WARNINGS)
  else()
    target_compile_options(${target} PRIVATE -O2 -ffp-contract=off -fno-fast-math -fexcess-precision=standard
      -msse2 -mfpmath=sse -fno-strict-aliasing -Wall)
  endif()
endfunction()

file(GLOB ZSTD_SOURCES CONFIGURE_DEPENDS
  "${CMAKE_CURRENT_LIST_DIR}/extern/zstd/lib/common/*.c"
  "${CMAKE_CURRENT_LIST_DIR}/extern/zstd/lib/compress/*.c"
  "${CMAKE_CURRENT_LIST_DIR}/extern/zstd/lib/decompress/*.c")
add_library(uranium_zstd STATIC ${ZSTD_SOURCES})
target_include_directories(uranium_zstd PUBLIC "${CMAKE_CURRENT_LIST_DIR}/extern/zstd/lib")
target_compile_definitions(uranium_zstd PUBLIC ZSTD_DISABLE_ASM=1 ZSTD_LEGACY_SUPPORT=0)
uranium_fixed_options(uranium_zstd)
if(NOT MSVC)
  target_compile_options(uranium_zstd PRIVATE -Wno-all)
endif()

add_library(uranium_proto STATIC
  src/proto.cpp
  src/sha256.cpp
  src/transport.cpp
  src/transport_shm.cpp
  src/transport_tcp.cpp)
target_include_directories(uranium_proto PUBLIC include)
target_compile_definitions(uranium_proto PUBLIC URANIUM_CPP_BUILD)
target_link_libraries(uranium_proto PUBLIC uranium_zstd)
set_target_properties(uranium_proto PROPERTIES CXX_VISIBILITY_PRESET hidden VISIBILITY_INLINES_HIDDEN ON)
uranium_fixed_options(uranium_proto)
if(WIN32)
  target_link_libraries(uranium_proto PUBLIC ws2_32)
endif()

file(GLOB URANIUM_T0_SOURCES CONFIGURE_DEPENDS "${CMAKE_CURRENT_LIST_DIR}/src/t0/*.cpp")
file(GLOB URANIUM_AGENT_SOURCES CONFIGURE_DEPENDS "${CMAKE_CURRENT_LIST_DIR}/src/agent/*.cpp")
file(GLOB URANIUM_FEAT_SOURCES CONFIGURE_DEPENDS "${CMAKE_CURRENT_LIST_DIR}/src/feat/*.cpp")
add_library(uranium_shard STATIC src/shard.cpp)
target_include_directories(uranium_shard PUBLIC include)
target_link_libraries(uranium_shard PUBLIC uranium_zstd)
set_target_properties(uranium_shard PROPERTIES CXX_VISIBILITY_PRESET hidden VISIBILITY_INLINES_HIDDEN ON)
uranium_fixed_options(uranium_shard)

add_library(uranium_cpp SHARED
  src/abi.cpp
  src/feed.cpp
  src/loader.cpp
  src/pkware.cpp
  src/shard_abi.cpp
  src/zstd_codec.cpp
  ${URANIUM_T0_SOURCES}
  ${URANIUM_AGENT_SOURCES}
  ${URANIUM_FEAT_SOURCES})
target_include_directories(uranium_cpp PUBLIC include)
target_compile_definitions(uranium_cpp PRIVATE URANIUM_CPP_BUILD URANIUM_ZSTD_VERSION=${URANIUM_ZSTD_VERSION})
target_link_libraries(uranium_cpp PRIVATE uranium_zstd uranium_shard "$<LINK_LIBRARY:WHOLE_ARCHIVE,uranium_proto>")
uranium_fixed_options(uranium_cpp)
set_target_properties(uranium_cpp PROPERTIES
  RUNTIME_OUTPUT_DIRECTORY "${URANIUM_CPP_OUT}/$<0:>"
  LIBRARY_OUTPUT_DIRECTORY "${URANIUM_CPP_OUT}/$<0:>"
  ARCHIVE_OUTPUT_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/archive/$<0:>"
  CXX_VISIBILITY_PRESET hidden
  VISIBILITY_INLINES_HIDDEN ON)
if(NOT MSVC)
  target_link_options(uranium_cpp PRIVATE "-Wl,--exclude-libs,liburanium_zstd.a")
endif()

file(GLOB URANIUM_T0_TEST_SOURCES CONFIGURE_DEPENDS "${CMAKE_CURRENT_LIST_DIR}/test/t0/*.cpp")
add_library(uranium_t0_test SHARED ${URANIUM_T0_SOURCES} ${URANIUM_T0_TEST_SOURCES})
target_include_directories(uranium_t0_test PRIVATE include test/t0)
target_compile_definitions(uranium_t0_test PRIVATE URANIUM_CPP_BUILD)
target_link_libraries(uranium_t0_test PRIVATE uranium_proto)
uranium_fixed_options(uranium_t0_test)
set_target_properties(uranium_t0_test PROPERTIES
  RUNTIME_OUTPUT_DIRECTORY "${URANIUM_CPP_OUT}/$<0:>"
  LIBRARY_OUTPUT_DIRECTORY "${URANIUM_CPP_OUT}/$<0:>"
  ARCHIVE_OUTPUT_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/archive/$<0:>"
  CXX_VISIBILITY_PRESET hidden
  VISIBILITY_INLINES_HIDDEN ON)
