#pragma once

#include <vector>

typedef std::vector<unsigned char> Image;

void save_png(const char* path, int width, int height, const Image& image);
void save_gif(const char* path, int width, int height, const std::vector<Image>& frames);
