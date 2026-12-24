include(FetchContent)

# Build CSPICE into the extension so the wheel needs no separate CSPICE DLL.
set(CSPICE_SOURCE_DIR "" CACHE PATH "Existing N0067 CSPICE toolkit source directory")
# Set both source and patch paths to configure without network access.
if(NOT CSPICE_SOURCE_DIR)
  set(_cspice_base "https://naif.jpl.nasa.gov/pub/naif/misc/toolkit_N0067/C")
  if(WIN32 AND CMAKE_SYSTEM_PROCESSOR MATCHES "^(AMD64|amd64|x86_64)$")
    set(_cspice_package "PC_Windows_VisualC_64bit/packages/cspice.zip")
    set(_cspice_hash "98d60b814b412fa55294aeaaeb7dab46d849cc87a8b709ffe835d08de17625dc")
  elseif(APPLE AND CMAKE_SYSTEM_PROCESSOR MATCHES "^(arm64|aarch64|ARM64)$")
    set(_cspice_package "MacM1_OSX_clang_64bit/packages/cspice.tar.Z")
    set(_cspice_hash "0deae048443e11ca4d093cac651d9785d4f2594631a183d85a3d58949f4d0aa9")
  elseif(APPLE AND CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64)$")
    set(_cspice_package "MacIntel_OSX_AppleC_64bit/packages/cspice.tar.Z")
    set(_cspice_hash "6f4980445fee4d363dbce6f571819f4a248358d2c1bebca47e0743eedfe9935e")
  elseif(CMAKE_SYSTEM_NAME STREQUAL "Linux" AND CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64)$")
    set(_cspice_package "PC_Linux_GCC_64bit/packages/cspice.tar.Z")
    set(_cspice_hash "60a95b51a6472f1afe7e40d77ebdee43c12bb5b8823676ccc74692ddfede06ce")
  else()
    message(FATAL_ERROR "No CSPICE toolkit configured for ${CMAKE_SYSTEM_NAME}/${CMAKE_SYSTEM_PROCESSOR}. Set CSPICE_SOURCE_DIR to an appropriate N0067 toolkit.")
  endif()
  FetchContent_Declare(cspice_download
    URL "${_cspice_base}/${_cspice_package}"
    URL_HASH "SHA256=${_cspice_hash}")
  FetchContent_MakeAvailable(cspice_download)
  set(CSPICE_SOURCE_DIR "${cspice_download_SOURCE_DIR}")
endif()

if(NOT EXISTS "${CSPICE_SOURCE_DIR}/src/cspice/furnsh_c.c")
  message(FATAL_ERROR "CSPICE_SOURCE_DIR must contain the N0067 toolkit, including src/cspice/furnsh_c.c")
endif()

# Reuse the pinned SpiceyPy compatibility patches for modern compilers.
set(CSPICE_COMPAT_PATCH_FILE "" CACHE FILEPATH
  "Local CspiceCommon.cmake; if unset, download the pinned compatibility patch")
if(CSPICE_COMPAT_PATCH_FILE)
  if(NOT EXISTS "${CSPICE_COMPAT_PATCH_FILE}")
    message(FATAL_ERROR "CSPICE_COMPAT_PATCH_FILE does not exist: ${CSPICE_COMPAT_PATCH_FILE}")
  endif()
  set(_cspice_patches "${CSPICE_COMPAT_PATCH_FILE}")
else()
  set(_cspice_patches "${CMAKE_BINARY_DIR}/CspiceCommon.cmake")
  file(DOWNLOAD
    "https://raw.githubusercontent.com/AndrewAnnex/cspice-cmake-spiceypy/a1e20614eb91abb23c05e1b80f5ab7815df6f677/cmake/CspiceCommon.cmake"
    "${_cspice_patches}"
    EXPECTED_HASH "SHA256=1f5d1ccdc2348dacce191511c0f1467a6dbc7a96fda6c8270649c4721ba3ba41"
    TLS_VERIFY ON STATUS _cspice_patch_status)
  list(GET _cspice_patch_status 0 _cspice_patch_code)
  if(NOT _cspice_patch_code EQUAL 0)
    message(FATAL_ERROR "Could not download CSPICE compatibility patches: ${_cspice_patch_status}")
  endif()
endif()
include("${_cspice_patches}")
set(_cspice_work "${CMAKE_BINARY_DIR}/cspice-src")
if(NOT EXISTS "${_cspice_work}/.asset-patched")
  file(COPY "${CSPICE_SOURCE_DIR}/include" DESTINATION "${_cspice_work}")
  file(COPY "${CSPICE_SOURCE_DIR}/src/cspice" DESTINATION "${_cspice_work}/src")
  cspice_apply_patches("${_cspice_work}")
  set(_cspice_tty_compat
    "#include \"f2c.h\"\n#ifdef _WIN32\n#include <io.h>\n#define isatty _isatty\n#define fileno _fileno\n#endif")
  foreach(_cspice_crt_file
      "${_cspice_work}/src/cspice/err.c"
      "${_cspice_work}/src/cspice/s_paus.c")
    if(EXISTS "${_cspice_crt_file}")
      file(READ "${_cspice_crt_file}" _cspice_crt_contents)
      string(REPLACE "#include \"f2c.h\"" "${_cspice_tty_compat}" _cspice_crt_contents "${_cspice_crt_contents}")
      file(WRITE "${_cspice_crt_file}" "${_cspice_crt_contents}")
    endif()
  endforeach()
  file(WRITE "${_cspice_work}/.asset-patched" "")
endif()

enable_language(C)
file(GLOB _cspice_sources "${_cspice_work}/src/cspice/*.c")
add_library(cspice STATIC ${_cspice_sources})
target_include_directories(cspice PRIVATE "${_cspice_work}/include")
set_target_properties(cspice PROPERTIES C_STANDARD 90 C_STANDARD_REQUIRED ON
  C_EXTENSIONS ON POSITION_INDEPENDENT_CODE ON C_VISIBILITY_PRESET hidden
  INTERPROCEDURAL_OPTIMIZATION OFF)
if(MSVC)
  target_compile_definitions(cspice PRIVATE _COMPLEX_DEFINED MSDOS OMIT_BLANK_CC NON_ANSI_STDIO)
else()
  target_compile_definitions(cspice PRIVATE VOID=void NON_UNIX_STDIO)
  target_link_libraries(cspice PUBLIC m)
endif()
