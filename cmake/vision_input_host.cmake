# host only: the pictures' path without the engine (src/serve/image_input.cpp: decoders, resize, patches, ids, room) and the
# refusal of a server without a vision tower. Included by the Metal build and by a build without a CUDA compiler.
# The decoders' libraries stay optional while no program of these builds reads a picture: ragon-serve links none of them,
# and a Mac that lacks them still builds it. Homebrew: libpng, webp, jpeg-turbo.
pkg_check_modules(IMAGE_LIBS IMPORTED_TARGET libpng libwebp libjpeg)
add_executable(ragon-vision-input-tests tests/vision_input_tests.cpp)
target_link_libraries(ragon-vision-input-tests PRIVATE ragon_api)
if(IMAGE_LIBS_FOUND)
  target_sources(ragon-vision-input-tests PRIVATE src/serve/image_input.cpp src/serve/host_memory.cpp)
  target_compile_definitions(ragon-vision-input-tests PRIVATE RAGON_IMAGE_HOST)
  target_link_libraries(ragon-vision-input-tests PRIVATE PkgConfig::IMAGE_LIBS Threads::Threads)
else()
  message(WARNING "No libpng, libwebp or libjpeg: vision_input tests the refusal of pictures only")
endif()
add_test(NAME vision_input COMMAND ragon-vision-input-tests)
