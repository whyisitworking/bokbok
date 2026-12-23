cmake_minimum_required(VERSION 3.22)
project(kitten_jni C)

add_library(kitten_oxide SHARED IMPORTED)
set_target_properties(kitten_oxide PROPERTIES IMPORTED_LOCATION ${KITTEN_LIBRARY} IMPORTED_NO_SONAME ON)

add_library(kitten_jni SHARED kitten_jni.c)
target_include_directories(kitten_jni PRIVATE ${KITTEN_INCLUDE})
target_compile_options(kitten_jni PRIVATE -Wall -Wextra -Werror)
target_link_libraries(kitten_jni PRIVATE kitten_oxide)
target_link_options(kitten_jni PRIVATE -Wl,-z,max-page-size=16384)
