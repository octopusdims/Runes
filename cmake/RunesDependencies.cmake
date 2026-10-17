include_guard(GLOBAL)
include(FetchContent)

# Embedders may name their own public option in dependency diagnostics.
function(runes_dependency name repository revision hash)
    if(NOT DEFINED RUNES_FETCH_OPTION_NAME)
        set(RUNES_FETCH_OPTION_NAME RUNES_FETCH_DEPENDENCIES)
    endif()
    string(TOUPPER "${name}" upper)
    string(TOLOWER "${name}" lower)
    if(NOT RUNES_FETCH_DEPENDENCIES)
        if(NOT FETCHCONTENT_SOURCE_DIR_${upper})
            set(FETCHCONTENT_SOURCE_DIR_${upper} "${FETCHCONTENT_BASE_DIR}/${lower}-src")
        endif()
        if(NOT EXISTS "${FETCHCONTENT_SOURCE_DIR_${upper}}/CMakeLists.txt")
            message(FATAL_ERROR
                "Missing ${name} (${revision}). Install its development package, "
                "set ${RUNES_FETCH_OPTION_NAME}=ON, or supply "
                "FETCHCONTENT_SOURCE_DIR_${upper} with the pinned source checkout.")
        endif()
    endif()
    FetchContent_Declare(${name}
        URL "https://codeload.github.com/${repository}/tar.gz/${revision}"
        URL_HASH "SHA256=${hash}"
        DOWNLOAD_EXTRACT_TIMESTAMP TRUE)
    FetchContent_MakeAvailable(${name})
    message(STATUS "Runes dependency ${name}: source ${revision} (${${lower}_SOURCE_DIR})")
endfunction()
