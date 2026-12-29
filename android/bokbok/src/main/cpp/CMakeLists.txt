cmake_minimum_required(VERSION 3.22)
project(bokbok_jni C)

add_library(bokbok SHARED IMPORTED)
set_target_properties(bokbok PROPERTIES IMPORTED_LOCATION ${BOKBOK_LIBRARY} IMPORTED_NO_SONAME ON)

add_library(bokbok_jni SHARED bokbok_jni.c chatterbox_jni.c)
target_include_directories(bokbok_jni PRIVATE ${BOKBOK_INCLUDE})
target_compile_options(bokbok_jni PRIVATE -Wall -Wextra -Werror -fvisibility=hidden)
target_link_libraries(bokbok_jni PRIVATE bokbok)
target_link_options(bokbok_jni PRIVATE -Wl,-z,max-page-size=16384)
