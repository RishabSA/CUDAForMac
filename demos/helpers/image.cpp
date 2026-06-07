#include "image.h"

#include <ImageIO/ImageIO.h>
#include <stdio.h>
#include <string.h>

const float seconds_per_frame = 0.04f;

// Creates one GIF setting, in the nested form that Mac expects
static CFDictionaryRef create_gif_setting(CFStringRef name, float value) {
    CFNumberRef number = CFNumberCreate(nullptr, kCFNumberFloatType, &value);
    CFDictionaryRef setting = CFDictionaryCreate(nullptr, (const void**)&name, (const void**)&number, 1, &kCFTypeDictionaryKeyCallBacks, &kCFTypeDictionaryValueCallBacks);
    CFDictionaryRef gif_setting = CFDictionaryCreate(nullptr, (const void**)&kCGImagePropertyGIFDictionary, (const void**)&setting, 1, &kCFTypeDictionaryKeyCallBacks, &kCFTypeDictionaryValueCallBacks);

    CFRelease(number);
    CFRelease(setting);

    return gif_setting;
}

// Saves frames with Mac's image library
static void save_frames(const char* path, CFStringRef file_type, int width, int height, const std::vector<Image>& frames) {
    CFURLRef url = CFURLCreateFromFileSystemRepresentation(nullptr, (const unsigned char*)path, strlen(path), false);
    CGImageDestinationRef file = CGImageDestinationCreateWithURL(url, file_type, frames.size(), nullptr);
    CGColorSpaceRef color_space = CGColorSpaceCreateWithName(kCGColorSpaceSRGB);

    CFDictionaryRef loop_setting = create_gif_setting(kCGImagePropertyGIFLoopCount, 0);
    CFDictionaryRef delay_setting = create_gif_setting(kCGImagePropertyGIFDelayTime, seconds_per_frame);
    CGImageDestinationSetProperties(file, loop_setting);

    for (const Image& frame : frames) {
        CGDataProviderRef data = CGDataProviderCreateWithData(nullptr, frame.data(), frame.size(), nullptr);
        CGImageRef image = CGImageCreate(width, height, 8, 24, width * 3, color_space, kCGImageAlphaNone, data, nullptr, false, kCGRenderingIntentDefault);
        CGImageDestinationAddImage(file, image, delay_setting);

        CGImageRelease(image);
        CGDataProviderRelease(data);
    }

    if (CGImageDestinationFinalize(file)) {
        printf("Saved to %s\n", path);
    } else {
        fprintf(stderr, "Could not save %s\n", path);
    }

    CFRelease(delay_setting);
    CFRelease(loop_setting);
    CGColorSpaceRelease(color_space);
    CFRelease(file);
    CFRelease(url);
}

void save_png(const char* path, int width, int height, const Image& image) {
    save_frames(path, CFSTR("public.png"), width, height, {image});
}

void save_gif(const char* path, int width, int height, const std::vector<Image>& frames) {
    save_frames(path, CFSTR("com.compuserve.gif"), width, height, frames);
}
