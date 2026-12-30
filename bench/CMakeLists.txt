find_package(benchmark REQUIRED)

add_executable(bench
    src/ops.cc
)

target_link_libraries(bench
    PRIVATE
        benchmark::benchmark_main
        gork
)

target_compile_options(bench PRIVATE -Wall -Wextra -Wpedantic)

