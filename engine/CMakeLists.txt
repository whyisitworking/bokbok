cmake_minimum_required(VERSION 3.20)
# iOS: the Accelerate CBLAS interface used here needs iOS 16.4+
if(CMAKE_SYSTEM_NAME STREQUAL "iOS" AND NOT CMAKE_OSX_DEPLOYMENT_TARGET)
  set(CMAKE_OSX_DEPLOYMENT_TARGET "16.4" CACHE STRING "" FORCE)
endif()
project(kitten_tts_engine CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

# -ffp-contract=off keeps the scalar code's float rounding close to PyTorch's; the NEON micro-kernel uses
# explicit FMA intrinsics either way.
set(KT_FLAGS -fno-math-errno -ffp-contract=off -fvisibility=hidden $<$<CONFIG:Release>:-O3>)
# No -march above the ABI baseline: the library must run on every arm64-v8a phone (ARMv8.0, e.g. Cortex-A53).
# ARMv8.2 code (fp16, dotprod) will go into separately compiled kernels picked at run time (Phase 3).

add_library(kitten_core OBJECT
  src/common.cpp src/threadpool.cpp src/weights.cpp src/kernels.cpp src/kernels_fp16.cpp src/kernels_i8.cpp
  src/model.cpp src/api.cpp
  src/fe/unicode.cpp src/fe/regex.cpp src/fe/num2words.cpp src/fe/data.cpp src/fe/spacy.cpp src/fe/bart.cpp
  src/fe/misaki.cpp src/fe/tts_norm.cpp src/fe/frontend.cpp)
# The fp16 kernels (and only they) are compiled for ARMv8.2 FEAT_FP16; they run only after a runtime check.
if(CMAKE_SYSTEM_PROCESSOR MATCHES "aarch64|arm64|ARM64" OR ANDROID_ABI STREQUAL "arm64-v8a")
  if(NOT APPLE)
    set_source_files_properties(src/kernels_fp16.cpp PROPERTIES COMPILE_OPTIONS "-march=armv8.2-a+fp16")
  endif()
  # int8 matrix multiply (I8MM), likewise dispatched at run time
  set_source_files_properties(src/kernels_i8.cpp PROPERTIES COMPILE_OPTIONS "-march=armv8.6-a+i8mm")
endif()
target_compile_options(kitten_core PRIVATE ${KT_FLAGS})
target_include_directories(kitten_core PUBLIC include)

if(APPLE)
  # cblas_sgemm on the matrix unit (AMX/SME) for every conv / linear layer
  target_compile_definitions(kitten_core PUBLIC KT_ACCELERATE=1)
  find_library(ACCELERATE Accelerate REQUIRED)
endif()

add_library(kitten_tts SHARED $<TARGET_OBJECTS:kitten_core>)
target_include_directories(kitten_tts PUBLIC include)
find_package(Threads REQUIRED)
target_link_libraries(kitten_tts PRIVATE Threads::Threads $<$<BOOL:${APPLE}>:${ACCELERATE}>)
if(ANDROID OR (UNIX AND NOT APPLE))
  # Export only the kt_* API: keep the statically linked libc++/libc++abi private so they cannot interpose
  # with the app's own C++ runtime.
  target_link_options(kitten_tts PRIVATE -Wl,--exclude-libs,ALL -Wl,--gc-sections
                      -Wl,--version-script=${CMAKE_CURRENT_SOURCE_DIR}/kitten_tts.map)
  set_target_properties(kitten_tts PROPERTIES LINK_DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/kitten_tts.map)
elseif(APPLE)
  target_link_options(kitten_tts PRIVATE -Wl,-exported_symbol,_kt_*)
endif()

add_executable(kt_cli tools/kt_cli.cpp $<TARGET_OBJECTS:kitten_core>)
target_compile_options(kt_cli PRIVATE ${KT_FLAGS})
target_include_directories(kt_cli PRIVATE include src)
target_link_libraries(kt_cli PRIVATE Threads::Threads $<$<BOOL:${APPLE}>:${ACCELERATE}>)

add_executable(kt_say tools/kt_say.cpp)
target_compile_options(kt_say PRIVATE ${KT_FLAGS})
target_link_libraries(kt_say PRIVATE kitten_tts)

add_executable(fe_probe tests/fe/fe_probe.cpp $<TARGET_OBJECTS:kitten_core>)
target_compile_options(fe_probe PRIVATE ${KT_FLAGS})
target_include_directories(fe_probe PRIVATE include src)
target_link_libraries(fe_probe PRIVATE Threads::Threads $<$<BOOL:${APPLE}>:${ACCELERATE}>)

# front-end probes for tests/test_fe.py (each compares one component with Python)
add_executable(unicode_probe tests/fe/unicode_probe.cpp src/fe/unicode.cpp)
add_executable(regex_probe tests/fe/regex_probe.cpp src/fe/unicode.cpp src/fe/regex.cpp)
target_include_directories(regex_probe PRIVATE src)
add_executable(n2w_probe tests/fe/n2w_probe.cpp src/fe/num2words.cpp)
target_include_directories(n2w_probe PRIVATE src)

add_executable(kt_tests tests/test_kernels.cpp $<TARGET_OBJECTS:kitten_core>)
target_compile_options(kt_tests PRIVATE ${KT_FLAGS})
target_include_directories(kt_tests PRIVATE include src)
target_link_libraries(kt_tests PRIVATE Threads::Threads $<$<BOOL:${APPLE}>:${ACCELERATE}>)
