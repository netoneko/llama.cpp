# Akuma (github.com/netoneko/akuma) runs Linux binaries and has musl's Linux headers, but uname -s
# reports "Akuma", so CMake would skip every Linux-only branch (e.g. _GNU_SOURCE for the affinity
# calls in ggml-cpu.c). Build natively on Akuma with -DCMAKE_TOOLCHAIN_FILE=cmake/x86_64-akuma.cmake.
set(CMAKE_SYSTEM_NAME Linux)
set(CMAKE_SYSTEM_PROCESSOR x86_64)
