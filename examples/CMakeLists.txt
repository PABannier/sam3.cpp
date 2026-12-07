# Example executables for sam3.cpp

# Quantization tool (no GUI dependency)
add_executable(sam3_quantize quantize.cpp)
target_link_libraries(sam3_quantize PRIVATE ggml)

add_executable(sam3_benchmark benchmark.cpp)
target_link_libraries(sam3_benchmark PRIVATE sam3)

add_executable(sam3_profile_edgetam profile_edgetam.cpp)
target_link_libraries(sam3_profile_edgetam PRIVATE sam3)

# HTTP server (cpp-httplib + nlohmann/json vendored in sam3-server/)
find_package(Threads REQUIRED)
add_executable(sam3-server sam3-server/server.cpp)
target_include_directories(sam3-server PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/sam3-server
    ${CMAKE_CURRENT_SOURCE_DIR}/..
)
target_link_libraries(sam3-server PRIVATE sam3 Threads::Threads)

install(TARGETS sam3_quantize sam3_benchmark sam3_profile_edgetam sam3-server
    RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR})

# SDL2 + ImGui are optional — build only if SDL2 is found.
find_package(SDL2 QUIET)

if(SDL2_FOUND)
    add_subdirectory(third-party)

    add_executable(sam3_image main_image.cpp)
    target_link_libraries(sam3_image PRIVATE sam3 imgui-sdl2 SDL2::SDL2)

    add_executable(sam3_video main_video.cpp)
    target_link_libraries(sam3_video PRIVATE sam3 imgui-sdl2 SDL2::SDL2)

    install(TARGETS sam3_image sam3_video
        RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR})
else()
    message(STATUS "SDL2 not found — skipping GUI examples")
endif()
