import argparse
import subprocess
import sys
from clang.cindex import Config, Cursor, CursorKind, Diagnostic, Index, TranslationUnit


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


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("input_path", type=str, help="CUDA file to read.")
    args = parser.parse_args()

    translation_unit = parse_cuda_file(args.input_path)

    for kernel in find_kernels(translation_unit):
        print(kernel.spelling)

        for parameter in kernel.get_arguments():
            print(f"{parameter.spelling}: {parameter.type.spelling}")
