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
    TypeKind,
)

metal_header = """#include <metal_stdlib>
using namespace metal;
"""

# Metal passes the thread position to a kernel as extra parameters
thread_parameters = [
    "uint3 threadIdx [[thread_position_in_threadgroup]]",
    "uint3 blockIdx [[threadgroup_position_in_grid]]",
    "uint3 blockDim [[threads_per_threadgroup]]",
    "uint3 gridDim [[threadgroups_per_grid]]",
]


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

    translation_unit = Index.create().parse(path, args=arguments)

    errors = [
        str(diagnostic)
        for diagnostic in translation_unit.diagnostics
        if diagnostic.severity >= Diagnostic.Error
    ]

    if errors:
        sys.exit("\n".join(errors))

    return translation_unit


def find_kernels(translation_unit: TranslationUnit) -> list[Cursor]:
    kernels = []

    # Kernels have __global__
    for cursor in translation_unit.cursor.get_children():
        attributes = [child.kind for child in cursor.get_children()]
        if CursorKind.CUDAGLOBAL_ATTR in attributes and cursor.is_definition():
            kernels.append(cursor)

    return kernels


def translate_parameters(kernel: Cursor) -> str:
    parameters = []

    for index, parameter in enumerate(kernel.get_arguments()):
        # Pointers are GPU buffers
        if parameter.type.kind == TypeKind.POINTER:
            metal_type = f"device {parameter.type.spelling}"
        else:
            metal_type = f"constant {parameter.type.spelling}&"

        parameters.append(f"{metal_type} {parameter.spelling} [[buffer({index})]]")

    return ", ".join(parameters + thread_parameters)


def translate_body(kernel: Cursor, source: bytes) -> str:
    # The body is the last part of a function
    body = list(kernel.get_children())[-1]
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


def translate_kernel(kernel: Cursor, source: bytes) -> str:
    parameters = translate_parameters(kernel)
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

    kernels = [
        translate_kernel(kernel, source) for kernel in find_kernels(translation_unit)
    ]
    Path(args.output_path).write_text("\n".join([metal_header] + kernels))
