# Official Windows LLVM archives may retain the build machine's DIA SDK path.
# Keep valid imports; relocate only a missing diaguids library.
function(runes_relocate_llvm_dia)
    if(NOT WIN32 OR NOT TARGET LLVMDebugInfoPDB)
        return()
    endif()
    get_target_property(_links LLVMDebugInfoPDB INTERFACE_LINK_LIBRARIES)
    set(_fixed)
    if(CMAKE_GENERATOR_PLATFORM MATCHES "ARM64")
        set(_arch arm64)
    elseif(CMAKE_SIZEOF_VOID_P EQUAL 8)
        set(_arch amd64)
    else()
        set(_arch "")
    endif()
    foreach(_link IN LISTS _links)
        if(_link MATCHES "[/\\\\]diaguids\\.lib$" AND NOT EXISTS "${_link}")
            find_library(RUNES_DIAGUIDS_LIBRARY diaguids
                HINTS "${CMAKE_GENERATOR_INSTANCE}/DIA SDK/lib/${_arch}"
                      "$ENV{VSINSTALLDIR}/DIA SDK/lib/${_arch}"
                REQUIRED)
            list(APPEND _fixed "${RUNES_DIAGUIDS_LIBRARY}")
        else()
            list(APPEND _fixed "${_link}")
        endif()
    endforeach()
    set_property(TARGET LLVMDebugInfoPDB PROPERTY INTERFACE_LINK_LIBRARIES "${_fixed}")
endfunction()
