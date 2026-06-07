// N-Body Problem (particles pulling on each other with gravity)

#include <math.h>
#include <stdio.h>
#include <stdlib.h>

#include <utility>
#include <vector>

#include "cuda_runtime.h"
#include "helpers/image.h"
#include "helpers/timer.h"

struct Particle {
    float3 position;
    float3 velocity;
    float mass;
};

const float time_step = 0.005f;
const float softening = 0.01f;

// Moves one particle forward by one timestep at a time
__host__ __device__ Particle move_particle(int index, int count, const Particle* particles) {
    Particle particle = particles[index];
    float3 acceleration = make_float3(0.0f, 0.0f, 0.0f);

    // Add up the pull from every other particle
    for (int other = 0; other < count; other++) {
        float distance_x = particles[other].position.x - particle.position.x;
        float distance_y = particles[other].position.y - particle.position.y;
        float distance_z = particles[other].position.z - particle.position.z;

        float distance_squared = distance_x * distance_x + distance_y * distance_y + distance_z * distance_z + softening;
        float pull = particles[other].mass / (distance_squared * sqrtf(distance_squared));

        acceleration.x += distance_x * pull;
        acceleration.y += distance_y * pull;
        acceleration.z += distance_z * pull;
    }

    particle.velocity.x += acceleration.x * time_step;
    particle.velocity.y += acceleration.y * time_step;
    particle.velocity.z += acceleration.z * time_step;

    particle.position.x += particle.velocity.x * time_step;
    particle.position.y += particle.velocity.y * time_step;
    particle.position.z += particle.velocity.z * time_step;

    return particle;
}

// Moves every particle, with one thread for each
__global__ void move_particles(int count, const Particle* particles, Particle* moved_particles) {
    int index = blockIdx.x * blockDim.x + threadIdx.x;

    if (index < count) {
        moved_particles[index] = move_particle(index, count, particles);
    }
}

float random_between(float low, float high) {
    return low + (high - low) * rand() / (float)RAND_MAX;
}

// Adds a heavy center with light particles circling around it
void add_galaxy(std::vector<Particle>& particles, int count, float3 center, float3 velocity) {
    particles.push_back({center, velocity, 1.0f});

    for (int index = 1; index < count; index++) {
        float angle = random_between(0.0f, 2.0f * M_PI);
        float radius = random_between(0.2f, 1.0f);

        // The speed that keeps a particle in a circle around the center
        float speed = sqrtf(radius * radius / powf(radius * radius + softening, 1.5f));

        Particle particle;
        particle.position = make_float3(center.x + radius * cosf(angle), center.y + radius * sinf(angle), random_between(-0.05f, 0.05f));
        particle.velocity = make_float3(velocity.x - speed * sinf(angle), velocity.y + speed * cosf(angle), 0.0f);
        particle.mass = 0.00001f;
        particles.push_back(particle);
    }
}

// Draws each particle as one pixel
Image draw_particles(const std::vector<Particle>& particles, int image_size) {
    Image image(image_size * image_size * 3);

    for (int index = 0; index < particles.size(); index++) {
        int column = (particles[index].position.x + 3.0f) / 6.0f * image_size;
        int row = (particles[index].position.y + 3.0f) / 6.0f * image_size;

        // Skip particles that have left the picture
        if (column >= 0 && column < image_size && row >= 0 && row < image_size) {
            unsigned char* color = &image[(row * image_size + column) * 3];
            bool first_galaxy = index < particles.size() / 2;

            // The first galaxy is blue and the second is orange
            color[0] = first_galaxy ? 90 : 255;
            color[1] = first_galaxy ? 170 : 160;
            color[2] = first_galaxy ? 255 : 60;
        }
    }

    return image;
}

int main() {
    const int count = 8192;
    const int block_size = 256;
    const int block_count = count / block_size;
    const int checked_steps = 5;
    const int steps_per_frame = 10;
    const int frame_count = 130;
    const int image_size = 480;

    // Create two galaxies that move toward each other
    std::vector<Particle> particles;
    add_galaxy(particles, count / 2, make_float3(-1.4f, -0.5f, 0.0f), make_float3(0.45f, 0.0f, 0.0f));
    add_galaxy(particles, count / 2, make_float3(1.4f, 0.5f, 0.0f), make_float3(-0.45f, 0.0f, 0.0f));

    std::vector<Particle> result(count), expected = particles, moved(count);
    std::vector<Image> frames = {draw_particles(particles, image_size)};

    // Copy the particles to the GPU
    size_t size = count * sizeof(Particle);
    Particle* gpu_particles;
    Particle* gpu_moved;
    cudaMalloc((void**)&gpu_particles, size);
    cudaMalloc((void**)&gpu_moved, size);
    cudaMemcpy(gpu_particles, particles.data(), size, cudaMemcpyHostToDevice);

    // Launch once with nothing to do, so the time to compile the kernel is not counted
    move_particles<<<1, 1>>>(0, gpu_particles, gpu_moved);

    // Run the first few steps on the GPU, using each result as the next input
    double gpu_start = get_milliseconds();
    for (int step = 0; step < checked_steps; step++) {
        move_particles<<<block_count, block_size>>>(count, gpu_particles, gpu_moved);
        std::swap(gpu_particles, gpu_moved);
    }
    cudaDeviceSynchronize();
    double gpu_time = get_milliseconds() - gpu_start;
    cudaMemcpy(result.data(), gpu_particles, size, cudaMemcpyDeviceToHost);

    // Run the same steps on the CPU
    double cpu_start = get_milliseconds();
    for (int step = 0; step < checked_steps; step++) {
        for (int index = 0; index < count; index++) {
            moved[index] = move_particle(index, count, expected.data());
        }
        std::swap(expected, moved);
    }
    double cpu_time = get_milliseconds() - cpu_start;

    // Compare the positions
    float largest_error = 0.0f;
    for (int index = 0; index < count; index++) {
        largest_error = fmaxf(largest_error, fabsf(result[index].position.x - expected[index].position.x));
        largest_error = fmaxf(largest_error, fabsf(result[index].position.y - expected[index].position.y));
        largest_error = fmaxf(largest_error, fabsf(result[index].position.z - expected[index].position.z));
    }

    // Keep going on the GPU and draw the particles as the galaxies collide
    while (frames.size() < frame_count) {
        for (int step = 0; step < steps_per_frame; step++) {
            move_particles<<<block_count, block_size>>>(count, gpu_particles, gpu_moved);
            std::swap(gpu_particles, gpu_moved);
        }

        cudaMemcpy(result.data(), gpu_particles, size, cudaMemcpyDeviceToHost);
        frames.push_back(draw_particles(result, image_size));
    }

    cudaFree(gpu_particles);
    cudaFree(gpu_moved);

    bool passed = largest_error < 0.00001f;
    printf("N-body simulation of %d particles\n", count);
    printf("Largest error after %d steps: %g\n", checked_steps, largest_error);
    save_gif("results/n_body.gif", image_size, image_size, frames);
    printf("GPU time: %.2f ms\n", gpu_time);
    printf("CPU time: %.2f ms\n", cpu_time);
    printf("%s\n", passed ? "PASSED" : "FAILED");

    return passed ? 0 : 1;
}
