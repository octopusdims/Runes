function(runes_add_compile_fail_test name source expected)
    cmake_parse_arguments(PARSE_ARGV 3 diagnostic "" "MSVC_PATTERN" "")
    runes_add_test(NAME ${name} LABEL host
        COMMAND ${CMAKE_COMMAND}
            -DCXX=${CMAKE_CXX_COMPILER}
            -DCXX_ID=${CMAKE_CXX_COMPILER_ID}
            -DSOURCE=${CMAKE_CURRENT_SOURCE_DIR}/${source}
            -DINCLUDE_DIR=${PROJECT_SOURCE_DIR}/include
            -DEXPECTED=${expected}
            "-DMSVC_PATTERN=${diagnostic_MSVC_PATTERN}"
            -P ${CMAKE_CURRENT_SOURCE_DIR}/../cmake/run_compile_fail.cmake)
endfunction()

runes_add_compile_fail_test(runes.compile_fail.dispatch_negative_tag
    dispatch_negative_tag.cpp "dispatch tags must fit uint32_t")
runes_add_compile_fail_test(runes.compile_fail.dispatch_wide_tag
    dispatch_wide_tag.cpp "dispatch tags must fit uint32_t")
runes_add_compile_fail_test(runes.compile_fail.dispatch_table_duplicate
    dispatch_table_duplicate.cpp "DispatchTable tags must be unique")
runes_add_compile_fail_test(runes.compile_fail.dispatch_table_invalid
    dispatch_table_invalid.cpp "dispatch tags must fit uint32_t")
runes_add_compile_fail_test(runes.compile_fail.dispatch_table_result
    dispatch_table_result.cpp "dispatch callbacks must return the same Value<T> or void")
foreach(kind IN ITEMS nested_record array)
    runes_add_compile_fail_test(runes.compile_fail.graphics_${kind}
        graphics_${kind}.cpp "Raster records require flat primitive fields")
endforeach()
runes_add_compile_fail_test(runes.compile_fail.graphics_position
    graphics_position.cpp "Raster varyings reserve position for clip-space output")
runes_add_compile_fail_test(runes.compile_fail.graphics_link
    graphics_link.cpp "Structured raster stages must share the same varying record")
foreach(extent IN ITEMS zero overflow)
    runes_add_compile_fail_test(runes.compile_fail.shared_array_${extent}
        shared_array_${extent}.cpp "Runes threadgroup array count must be in [1, UINT32_MAX]")
endforeach()

runes_add_compile_fail_test(runes.compile_fail.variable_copy
    variable_copy.cpp "deleted")
runes_add_compile_fail_test(runes.compile_fail.variable_logical
    variable_logical.cpp "deleted")

runes_add_compile_fail_test(runes.compile_fail.struct_pointer
    struct_pointer.cpp "RUNES_STRUCT requires")
runes_add_compile_fail_test(runes.compile_fail.struct_resource
    struct_resource.cpp "RUNES_STRUCT requires")
runes_add_compile_fail_test(runes.compile_fail.struct_cast
    struct_cast.cpp "no matching function"
    MSVC_PATTERN "struct_cast[.]cpp[(][0-9]+[)]: error C2672:[^\n]*bitcast")
runes_add_compile_fail_test(
    runes.compile_fail.write_only_read
    write_only_read.cpp
    "no matching member function for call to 'read'")
runes_add_compile_fail_test(
    runes.compile_fail.binding_type
    wrong_binding.cpp
    "no matching function for call to object")
runes_add_compile_fail_test(
    runes.compile_fail.invalid_bool_arithmetic
    invalid_bool_arithmetic.cpp
    "Runes arithmetic operators do not accept bool values")
runes_add_compile_fail_test(runes.compile_fail.scalar_logical
    scalar_logical.cpp "deleted")
runes_add_compile_fail_test(runes.compile_fail.expr_rebind
    expr_rebind.cpp "deleted")
runes_add_compile_fail_test(runes.compile_fail.callable_reference_rvalue
    callable_reference_rvalue.cpp "Callable reference arguments require mutable Var lvalues")
runes_add_compile_fail_test(runes.compile_fail.callable_reference_return
    callable_reference_return.cpp "Callable cannot return a device reference")
runes_add_compile_fail_test(runes.compile_fail.callable_const_reference
    callable_const_reference.cpp "Callable references require mutable data T& signatures")
foreach(argument IN ITEMS float bool enum signed_dsl)
    runes_add_compile_fail_test(runes.compile_fail.resource_argument_${argument}
        resource_argument_${argument}.cpp "ResourceIndexArgument")
endforeach()
foreach(argument IN ITEMS coordinate sample_uv)
    runes_add_compile_fail_test(runes.compile_fail.resource_argument_${argument}
        resource_argument_${argument}.cpp "ResourceValueArgument")
endforeach()
runes_add_compile_fail_test(
    runes.compile_fail.graphics_missing_resource
    graphics_missing_resource.cpp
    "every resource must be bound exactly once")

runes_add_compile_fail_test(runes.compile_fail.named_resource_missing
    named_resource_missing.cpp "every resource must be bound exactly once")
runes_add_compile_fail_test(runes.compile_fail.named_resource_duplicate
    named_resource_duplicate.cpp "resource binding names must be unique")
foreach(kind IN ITEMS type access)
    runes_add_compile_fail_test(runes.compile_fail.named_resource_${kind}
        named_resource_${kind}.cpp "resource type or access mode does not match its contract")
endforeach()

runes_add_compile_fail_test(runes.compile_fail.def_device_value
    def_device_value.cpp "deleted")
runes_add_compile_fail_test(runes.compile_fail.write_only_read_or
    write_only_read_or.cpp "UseBufferReadOrReadWrite")
runes_add_compile_fail_test(runes.compile_fail.write_wrong_element
    write_wrong_element.cpp "UseMatchingElementTypeOrExplicitCast")
runes_add_compile_fail_test(runes.compile_fail.loop_float_bound
    loop_float_bound.cpp "ResourceIndexArgument")
