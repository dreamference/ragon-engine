# host only: the pictures' path without the engine (src/serve/image_input.cpp: the decoders, resize, patches, ids, room), for
# the Mac server and the host programs. Their libraries are required, since a server that could not read a picture would
# otherwise build without a word. Homebrew: libpng, webp, jpeg-turbo. Only what reads pictures links them: a program that
# does not starts on a Mac without them.
include_guard(GLOBAL)
pkg_check_modules(IMAGE_LIBS REQUIRED IMPORTED_TARGET libpng libwebp libjpeg)
find_package(Threads REQUIRED)
add_library(ragon_images STATIC src/serve/image_input.cpp)
target_compile_features(ragon_images PUBLIC cxx_std_20)
target_compile_definitions(ragon_images PUBLIC RAGON_API_HOST_ONLY)
target_include_directories(ragon_images PUBLIC src)
target_link_libraries(ragon_images PUBLIC PkgConfig::IMAGE_LIBS nlohmann_json::nlohmann_json Threads::Threads)
