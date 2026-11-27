cmake_minimum_required(VERSION 3.16)
project(htc_research LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

include(CTest)

add_library(htc_core STATIC
    src/random.cpp
    src/graph.cpp
    src/cascade.cpp
    src/io.cpp
    src/rtw.cpp
    src/im.cpp
    src/im_diagnostics.cpp
    src/exact.cpp
    src/saa.cpp
    src/ic.cpp
    src/baselines.cpp
    src/estimator.cpp
    src/rsa.cpp
    src/synthetic.cpp
    src/runtime_clock.cpp
)

target_include_directories(htc_core PUBLIC include)

if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
    target_compile_options(htc_core PRIVATE -Wall -Wextra -Wpedantic)
endif()

add_executable(sanity_check apps/sanity_check.cpp)
target_link_libraries(sanity_check PRIVATE htc_core)

add_executable(htc_im apps/run_im.cpp)
target_link_libraries(htc_im PRIVATE htc_core)

add_executable(htc_ie apps/run_ie.cpp)
target_link_libraries(htc_ie PRIVATE htc_core)

add_executable(htc_exact apps/run_exact.cpp)
target_link_libraries(htc_exact PRIVATE htc_core)

add_executable(htc_saa apps/run_saa.cpp)
target_link_libraries(htc_saa PRIVATE htc_core)

add_executable(bench_m5 apps/bench_m5.cpp)
target_link_libraries(bench_m5 PRIVATE htc_core)

add_executable(bench_rtw_training apps/bench_rtw_training.cpp)
target_link_libraries(bench_rtw_training PRIVATE htc_core)

add_executable(compare_opim11 apps/compare_opim11.cpp)
target_link_libraries(compare_opim11 PRIVATE htc_core)

add_executable(htc_alpha_calibrate apps/calibrate_alpha.cpp)
target_link_libraries(htc_alpha_calibrate PRIVATE htc_core)

add_executable(htc_probability_calibrate apps/calibrate_probability.cpp)
target_link_libraries(htc_probability_calibrate PRIVATE htc_core)

if(BUILD_TESTING AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests")
    add_executable(test_rtw_equivalence tests/test_rtw_equivalence.cpp)
    target_link_libraries(test_rtw_equivalence PRIVATE htc_core)

    add_executable(test_rtw_incremental_vs_oracle tests/test_rtw_incremental_vs_oracle.cpp)
    target_link_libraries(test_rtw_incremental_vs_oracle PRIVATE htc_core)

    add_executable(test_rtw_greedy tests/test_rtw_greedy.cpp)
    target_link_libraries(test_rtw_greedy PRIVATE htc_core)
    add_executable(test_p4_diagnostics tests/test_p4_diagnostics.cpp)
    target_link_libraries(test_p4_diagnostics PRIVATE htc_core)
    add_executable(test_exact tests/test_exact.cpp)
    target_link_libraries(test_exact PRIVATE htc_core)
    add_executable(test_saa tests/test_saa.cpp)
    target_link_libraries(test_saa PRIVATE htc_core)

    add_executable(test_baselines tests/test_baselines.cpp)
    target_link_libraries(test_baselines PRIVATE htc_core)

    add_executable(test_estimator tests/test_estimator.cpp)
    target_link_libraries(test_estimator PRIVATE htc_core)

    add_executable(test_rsa tests/test_rsa.cpp)
    target_link_libraries(test_rsa PRIVATE htc_core)

    add_executable(test_statistics tests/test_statistics.cpp)
    target_link_libraries(test_statistics PRIVATE htc_core)

    add_executable(test_synthetic_smoke tests/test_synthetic_smoke.cpp)
    target_link_libraries(test_synthetic_smoke PRIVATE htc_core)

    add_executable(test_opim_proxy tests/test_opim_proxy.cpp)
    target_link_libraries(test_opim_proxy PRIVATE htc_core)

    add_executable(test_jsonl_output tests/test_jsonl_output.cpp)
    target_link_libraries(test_jsonl_output PRIVATE htc_core)

    add_executable(test_io_loader tests/test_io_loader.cpp)
    target_link_libraries(test_io_loader PRIVATE htc_core)

    add_executable(test_ic_probability_mapping tests/test_ic_probability_mapping.cpp)
    target_link_libraries(test_ic_probability_mapping PRIVATE htc_core)

    add_executable(test_probability_calibration tests/test_probability_calibration.cpp)
    target_link_libraries(test_probability_calibration PRIVATE htc_core)

    add_test(NAME test_rtw_equivalence COMMAND test_rtw_equivalence)
    add_test(NAME test_rtw_incremental_vs_oracle COMMAND test_rtw_incremental_vs_oracle)
    add_test(NAME test_rtw_greedy COMMAND test_rtw_greedy)
    add_test(NAME test_p4_diagnostics COMMAND test_p4_diagnostics)
    add_test(NAME test_exact COMMAND test_exact)
    add_test(NAME test_saa COMMAND test_saa)
    add_test(NAME test_baselines COMMAND test_baselines)
    add_test(NAME test_estimator COMMAND test_estimator)
    add_test(NAME test_rsa COMMAND test_rsa)
    add_test(NAME test_statistics COMMAND test_statistics)
    add_test(NAME test_ie_cli COMMAND ${CMAKE_COMMAND}
        "-DHTC_IE=$<TARGET_FILE:htc_ie>"
        "-DTEST_DIR=${CMAKE_CURRENT_BINARY_DIR}/test_ie_cli"
        "-DIE_BATCH_SCRIPT=${CMAKE_CURRENT_SOURCE_DIR}/batch_scripts/run_ie_batch.sh"
        -P "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_ie_cli.cmake")
    add_test(NAME test_im_cli COMMAND ${CMAKE_COMMAND}
        "-DHTC_IM=$<TARGET_FILE:htc_im>"
        "-DTEST_DIR=${CMAKE_CURRENT_BINARY_DIR}/test_im_cli"
        -P "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_im_cli.cmake")
    add_test(NAME test_synthetic_smoke COMMAND test_synthetic_smoke)
    add_test(NAME test_opim_proxy COMMAND test_opim_proxy)
    add_test(NAME test_jsonl_output COMMAND test_jsonl_output)
    add_test(NAME test_io_loader COMMAND test_io_loader)
    add_test(NAME test_ic_probability_mapping COMMAND test_ic_probability_mapping)
    add_test(NAME test_probability_calibration COMMAND test_probability_calibration)
    find_package(Python3 COMPONENTS Interpreter QUIET)
    if(Python3_Interpreter_FOUND)
        add_test(NAME test_rtw_training_bench_cli COMMAND ${Python3_EXECUTABLE}
            "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_rtw_training_bench_cli.py"
            --bin "$<TARGET_FILE:bench_rtw_training>")
        add_test(NAME test_exact_cli COMMAND ${Python3_EXECUTABLE}
            "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_exact_cli.py"
            --bin "$<TARGET_FILE:htc_exact>")
        add_test(NAME test_saa_cli COMMAND ${Python3_EXECUTABLE}
            "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_saa_cli.py"
            --bin "$<TARGET_FILE:htc_saa>" --im-bin "$<TARGET_FILE:htc_im>")
        add_test(NAME test_habcd COMMAND ${Python3_EXECUTABLE}
            "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_habcd.py"
            --ie-bin "$<TARGET_FILE:htc_ie>" --im-bin "$<TARGET_FILE:htc_im>")
        add_test(NAME test_habcd_structure_sweep COMMAND ${Python3_EXECUTABLE}
            "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_habcd_structure_sweep.py"
            --ie-bin "$<TARGET_FILE:htc_ie>")
        add_test(NAME test_habcd_fixed_graph_sweep COMMAND ${Python3_EXECUTABLE}
            "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_habcd_fixed_graph_sweep.py"
            --ie-bin "$<TARGET_FILE:htc_ie>")
        add_test(NAME test_revision_server_plan COMMAND ${Python3_EXECUTABLE}
            "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_revision_server_plan.py")
        add_test(NAME test_revision_global_pool COMMAND ${Python3_EXECUTABLE}
            "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_revision_global_pool.py")
        add_test(NAME test_p4_cli COMMAND ${Python3_EXECUTABLE}
            "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_p4_cli.py"
            --bin "$<TARGET_FILE:htc_im>")
        add_test(NAME test_reddit_seed_roles COMMAND ${Python3_EXECUTABLE}
            "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_reddit_seed_roles.py")
        add_test(NAME test_reddit_q3_roles COMMAND ${Python3_EXECUTABLE}
            "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_reddit_q3_roles.py")
        add_test(NAME test_reddit_role_plots COMMAND ${Python3_EXECUTABLE}
            "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_reddit_role_plots.py")
        add_test(NAME test_reddit_seed_set_coverage COMMAND ${Python3_EXECUTABLE}
            "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_reddit_seed_set_coverage.py")
        add_test(NAME test_reddit_pairwise COMMAND ${Python3_EXECUTABLE}
            "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_reddit_pairwise.py"
            --bin "$<TARGET_FILE:htc_probability_calibrate>")
        add_test(NAME test_reddit_pairwise_im COMMAND ${Python3_EXECUTABLE}
            "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_reddit_pairwise_im.py"
            --bin "$<TARGET_FILE:htc_im>")
        add_test(NAME test_reddit_cross_model COMMAND ${Python3_EXECUTABLE}
            "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_reddit_cross_model.py"
            --bin "$<TARGET_FILE:htc_probability_calibrate>")
        add_test(NAME test_reddit_cross_model_practical COMMAND ${Python3_EXECUTABLE}
            "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_reddit_cross_model_practical.py"
            --bin "$<TARGET_FILE:htc_probability_calibrate>")
        add_test(NAME test_edge_probability_variants COMMAND ${Python3_EXECUTABLE}
            "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_edge_probability_variants.py"
            --ie-bin "$<TARGET_FILE:htc_ie>"
            --im-bin "$<TARGET_FILE:htc_im>")
        add_test(NAME test_alpha_batch COMMAND ${Python3_EXECUTABLE}
            "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_alpha_batch.py"
            --bin "$<TARGET_FILE:htc_alpha_calibrate>")
        add_test(NAME test_probability_calibration_cli COMMAND ${Python3_EXECUTABLE}
            "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_probability_calibration_cli.py"
            --bin "$<TARGET_FILE:htc_probability_calibrate>")
    endif()
elseif(BUILD_TESTING)
    message(STATUS "BUILD_TESTING=ON but tests/ directory not found; skipping test targets.")
endif()

if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
    target_compile_options(sanity_check PRIVATE -Wall -Wextra -Wpedantic)
    target_compile_options(htc_im PRIVATE -Wall -Wextra -Wpedantic)
    target_compile_options(htc_ie PRIVATE -Wall -Wextra -Wpedantic)
    target_compile_options(htc_exact PRIVATE -Wall -Wextra -Wpedantic)
    target_compile_options(htc_saa PRIVATE -Wall -Wextra -Wpedantic)
    target_compile_options(bench_m5 PRIVATE -Wall -Wextra -Wpedantic)
    target_compile_options(compare_opim11 PRIVATE -Wall -Wextra -Wpedantic)
    target_compile_options(htc_alpha_calibrate PRIVATE -Wall -Wextra -Wpedantic)
    target_compile_options(htc_probability_calibrate PRIVATE -Wall -Wextra -Wpedantic)
    if(TARGET test_rtw_equivalence)
        target_compile_options(test_rtw_equivalence PRIVATE -Wall -Wextra -Wpedantic)
        target_compile_options(test_rtw_incremental_vs_oracle PRIVATE -Wall -Wextra -Wpedantic)
        target_compile_options(test_rtw_greedy PRIVATE -Wall -Wextra -Wpedantic)
        target_compile_options(test_baselines PRIVATE -Wall -Wextra -Wpedantic)
        target_compile_options(test_estimator PRIVATE -Wall -Wextra -Wpedantic)
        target_compile_options(test_rsa PRIVATE -Wall -Wextra -Wpedantic)
        target_compile_options(test_statistics PRIVATE -Wall -Wextra -Wpedantic)
        target_compile_options(test_synthetic_smoke PRIVATE -Wall -Wextra -Wpedantic)
        target_compile_options(test_opim_proxy PRIVATE -Wall -Wextra -Wpedantic)
        target_compile_options(test_jsonl_output PRIVATE -Wall -Wextra -Wpedantic)
        target_compile_options(test_io_loader PRIVATE -Wall -Wextra -Wpedantic)
        target_compile_options(test_ic_probability_mapping PRIVATE -Wall -Wextra -Wpedantic)
        target_compile_options(test_probability_calibration PRIVATE -Wall -Wextra -Wpedantic)
    endif()
endif()
