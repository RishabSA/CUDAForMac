import argparse
import subprocess
import sys
from pathlib import Path
from clang.cindex import (
    Config,
    Cursor,
    CursorKind,
    Diagnostic,
    Index,
    TranslationUnit,
    Type,
    TypeKind,
)

# Metal has different names for math functions from CUDA
metal_header = """#include <metal_stdlib>
using namespace metal;

#define sqrtf sqrt
#define expf exp
#define logf log
#define sinf sin
#define cosf cos
#define tanf tan
#define floorf floor
#define ceilf ceil
#define fabsf fabs
#define fminf fmin
#define fmaxf fmax
#define powf pow

// Metal's normal 3-value types take up 16 bytes, but CUDA's take up 12
typedef uint3 thread_position;
#define float3 packed_float3
#define int3 packed_int3
#define uint3 packed_uint3

#define make_float2 float2
#define make_float3 float3
#define make_float4 float4
#define make_int2 int2
#define make_int3 int3
#define make_int4 int4
#define make_uint3 uint3

#define __shared__ threadgroup
#define __syncthreads() threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device)

template <typename Type, typename Value>
Type atomicAdd(device Type* address, Value value) {
    return atomic_fetch_add_explicit((device atomic<Type>*)address, value, memory_order_relaxed);
}
"""

# Metal passes the thread position to a kernel as extra parameters
thread_parameters = [
    "thread_position threadIdx [[thread_position_in_threadgroup]]",
    "thread_position blockIdx [[threadgroup_position_in_grid]]",
    "thread_position blockDim [[threads_per_threadgroup]]",
    "thread_position gridDim [[threadgroups_per_grid]]",
]

# Types that Metal does not have, and what to use instead
unsupported_types = {"double": "float", "long long": "long"}


def parse_cuda_file(path: str) -> TranslationUnit:
    # Get clang, macOS headers, and clang headers
    clang_path = subprocess.check_output(
        ["xcrun", "--find", "clang"], text=True
    ).strip()

    sdk_path = subprocess.check_output(["xcrun", "--show-sdk-path"], text=True).strip()
    resource_path = subprocess.check_output(
        [clang_path, "-print-resource-dir"], text=True
    ).strip()

    # Use libclang that comes with Xcode
    Config.set_library_file(clang_path.replace("bin/clang", "lib/libclang.dylib"))

    arguments = [
        "-x",
        "cuda",
        "--cuda-device-only",
        "-nocudainc",
        "-nocudalib",
        "-std=c++17",
        "-I.",
        "-include",
        "cuda_runtime.h",
        "-isysroot",
        sdk_path,
        "-resource-dir",
        resource_path,
    ]

    # Keep #define lines in the tree
    translation_unit = Index.create().parse(
        path,
        args=arguments,
        options=TranslationUnit.PARSE_DETAILED_PROCESSING_RECORD,
    )

    errors = [
        str(diagnostic)
        for diagnostic in translation_unit.diagnostics
        if diagnostic.severity >= Diagnostic.Error
    ]

    if errors:
        sys.exit("\n".join(errors))

    return translation_unit


def find_functions(
    translation_unit: TranslationUnit, attribute: CursorKind
) -> list[Cursor]:
    functions = []

    for cursor in translation_unit.cursor.get_children():
        # Skip everything that comes from an included header
        if str(cursor.location.file) != translation_unit.spelling:
            continue

        attributes = [child.kind for child in cursor.get_children()]
        if attribute in attributes and cursor.is_definition():
            functions.append(cursor)

    return functions


def check_types(function: Cursor) -> None:
    for cursor in function.walk_preorder():
        if (
            not cursor.kind.is_declaration()
            and cursor.kind != CursorKind.CSTYLE_CAST_EXPR
        ):
            continue

        # The canonical type sees through typedefs
        # Example: Metal does not support double, use float instead
        type_name = cursor.type.get_canonical().spelling
        for unsupported_type, replacement in unsupported_types.items():
            if unsupported_type in type_name:
                location = cursor.location
                sys.exit(
                    f"{location.file}:{location.line}:{location.column}: error: Metal does not support {unsupported_type}, use {replacement} instead"
                )


def contains_pointer(value_type: Type) -> bool:
    value_type = value_type.get_canonical()

    if value_type.kind == TypeKind.CONSTANTARRAY:
        return contains_pointer(value_type.element_type)

    if value_type.kind == TypeKind.RECORD:
        return any(contains_pointer(field.type) for field in value_type.get_fields())

    return value_type.kind == TypeKind.POINTER


def check_parameters(kernel: Cursor) -> None:
    for parameter in kernel.get_arguments():
        parameter_type = parameter.type.get_canonical()
        if parameter_type.kind == TypeKind.POINTER:
            parameter_type = parameter_type.get_pointee()

        # The GPU can't use CPU addresses
        if contains_pointer(parameter_type):
            location = parameter.location
            sys.exit(
                f"{location.file}:{location.line}:{location.column}: error: Pass the pointers inside {parameter.spelling} as separate kernel parameters"
            )


def translate_declarations(
    translation_unit: TranslationUnit, source: bytes
) -> list[str]:
    declarations = []

    for cursor in translation_unit.cursor.get_children():
        # Skip everything that comes from an included header
        if str(cursor.location.file) != translation_unit.spelling:
            continue

        text = source[cursor.extent.start.offset : cursor.extent.end.offset].decode()
        if cursor.kind == CursorKind.MACRO_DEFINITION:
            declarations.append(f"#define {text}")

        elif cursor.kind == CursorKind.VAR_DECL and cursor.type.is_const_qualified():
            declarations.append(f"constant {text};")

        # Only copy plain structs, because Metal cannot use ones that hold things like std::string
        elif cursor.kind == CursorKind.STRUCT_DECL and cursor.type.is_pod():
            declarations.append(f"{text};")

    return declarations


def translate_kernel_parameters(kernel: Cursor) -> str:
    parameters = []

    for index, parameter in enumerate(kernel.get_arguments()):
        # Pointers are GPU buffers
        if parameter.type.kind == TypeKind.POINTER:
            metal_type = f"device {parameter.type.spelling}"
        else:
            metal_type = f"constant {parameter.type.spelling}&"

        parameters.append(f"{metal_type} {parameter.spelling} [[buffer({index})]]")

    return ", ".join(parameters + thread_parameters)


def translate_body(function: Cursor, source: bytes) -> str:
    # The body is the last part of a function
    body = list(function.get_children())[-1]
    position = body.extent.start.offset
    metal_body = b""

    # Copy the body
    for cursor in body.walk_preorder():
        if cursor.kind != CursorKind.DECL_STMT:
            continue

        variable_types = [variable.type.kind for variable in cursor.get_children()]
        if TypeKind.POINTER in variable_types:
            start = cursor.extent.start.offset
            # Add device before each line that declares a pointer
            metal_body += source[position:start] + b"device "
            position = start

    metal_body += source[position : body.extent.end.offset]

    return metal_body.decode()


def translate_helper(helper: Cursor, source: bytes) -> str:
    parameters = []

    for parameter in helper.get_arguments():
        metal_type = parameter.type.spelling

        # Pointers are GPU buffers, and references are the kernel's own variables
        if parameter.type.kind == TypeKind.POINTER:
            metal_type = f"device {metal_type}"
        elif parameter.type.kind == TypeKind.LVALUEREFERENCE:
            metal_type = f"thread {metal_type}"

        parameters.append(f"{metal_type} {parameter.spelling}")

    return_type = helper.result_type.spelling
    body = translate_body(helper, source)

    return f"{return_type} {helper.spelling}({', '.join(parameters)}) {body}"


def translate_kernel(kernel: Cursor, source: bytes) -> str:
    parameters = translate_kernel_parameters(kernel)
    body = translate_body(kernel, source)

    return f"kernel void {kernel.spelling}({parameters}) {body}"


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("input_path", type=str, help="CUDA file to read.")
    parser.add_argument("output_path", type=str, help="Metal file to write.")
    args = parser.parse_args()

    translation_unit = parse_cuda_file(args.input_path)

    # Clang counts positions in bytes, so the file is read as bytes too
    source = Path(args.input_path).read_bytes()

    helpers = find_functions(translation_unit, CursorKind.CUDADEVICE_ATTR)
    kernels = find_functions(translation_unit, CursorKind.CUDAGLOBAL_ATTR)

    for function in helpers + kernels:
        check_types(function)

    for kernel in kernels:
        check_parameters(kernel)

    # Helpers go first, because Metal needs them before the kernels that call them
    metal_code = [metal_header] + translate_declarations(translation_unit, source)

    for helper in helpers:
        metal_code.append(translate_helper(helper, source))

    for kernel in kernels:
        metal_code.append(translate_kernel(kernel, source))

    Path(args.output_path).write_text("\n".join(metal_code))
