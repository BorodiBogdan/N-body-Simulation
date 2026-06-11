#include <iostream>
#include <vector>
#include <cmath>
#include <thread>
#include <vector>
#include <random>
#include <chrono>
#include <barrier>
#include <mutex>
#include <iomanip>

const double G = 6.67430e-11;
const double DT = 0.1;
const int NUM_STEPS = 100;
const int NUM_BODIES = 1000;
const int NUM_THREADS = 4;

struct Particle {
    double x, y, z;
    double vx, vy, vz;
    double mass;
};

std::mutex energy_mutex;
double total_energy = 0.0;

void update_forces(std::vector<Particle>& particles, std::vector<double>& fx, std::vector<double>& fy, std::vector<double>& fz, int start, int end) {
    for (int i = start; i < end; ++i) {
        double total_fx = 0.0;
        double total_fy = 0.0;
        double total_fz = 0.0;

        for (int j = 0; j < particles.size(); ++j) {
            if (i == j) continue;

            double dx = particles[j].x - particles[i].x;
            double dy = particles[j].y - particles[i].y;
            double dz = particles[j].z - particles[i].z;
            double dist_sq = dx * dx + dy * dy + dz * dz + 1e-9;
            double dist = std::sqrt(dist_sq);
            double force = (G * particles[i].mass * particles[j].mass) / dist_sq;

            total_fx += force * dx / dist;
            total_fy += force * dy / dist;
            total_fz += force * dz / dist;
        }

        fx[i] = total_fx;
        fy[i] = total_fy;
        fz[i] = total_fz;
    }
}

void update_positions(std::vector<Particle>& particles, const std::vector<double>& fx, const std::vector<double>& fy, const std::vector<double>& fz, int start, int end) {
    for (int i = start; i < end; ++i) {
        double ax = fx[i] / particles[i].mass;
        double ay = fy[i] / particles[i].mass;
        double az = fz[i] / particles[i].mass;

        particles[i].vx += ax * DT;
        particles[i].vy += ay * DT;
        particles[i].vz += az * DT;

        particles[i].x += particles[i].vx * DT;
        particles[i].y += particles[i].vy * DT;
        particles[i].z += particles[i].vz * DT;
    }
}

void compute_energy_contribution(const std::vector<Particle>& particles, int start, int end) {
    double local_energy = 0.0;
    for (int i = start; i < end; ++i) {
        double v_sq = particles[i].vx * particles[i].vx + 
                      particles[i].vy * particles[i].vy + 
                      particles[i].vz * particles[i].vz;
        local_energy += 0.5 * particles[i].mass * v_sq;
    }

    std::lock_guard<std::mutex> lock(energy_mutex);
    total_energy += local_energy;
}

void worker(int id, int num_threads, int num_steps, std::vector<Particle>& particles, std::vector<double>& fx, std::vector<double>& fy, std::vector<double>& fz, std::barrier<>& sync_point) {
    int chunk_size = (particles.size() + num_threads - 1) / num_threads;
    int start = id * chunk_size;
    int end = std::min(start + chunk_size, (int)particles.size());

    for (int step = 0; step < num_steps; ++step) {
        update_forces(particles, fx, fy, fz, start, end);
        sync_point.arrive_and_wait();
        update_positions(particles, fx, fy, fz, start, end);
        sync_point.arrive_and_wait();

        // Every 10 steps, aggregate the system's total kinetic energy.
        // Thread 0 resets the shared accumulator; each thread then adds its
        // chunk's contribution under the mutex (critical section).
        if (step % 10 == 0) {
            if (id == 0) total_energy = 0.0;
            sync_point.arrive_and_wait();
            compute_energy_contribution(particles, start, end);
            sync_point.arrive_and_wait();
        }
    }
}

int main(int argc, char* argv[]) {
    int n = NUM_BODIES;
    int steps = NUM_STEPS;
    int threads = NUM_THREADS;

    if (argc > 1) n = std::stoi(argv[1]);
    if (argc > 2) steps = std::stoi(argv[2]);
    if (argc > 3) threads = std::stoi(argv[3]);

    std::vector<Particle> particles(n);
    std::vector<double> fx(n), fy(n), fz(n);
    std::mt19937 gen(42);
    std::uniform_real_distribution<> pos_dist(-1000.0, 1000.0);
    std::uniform_real_distribution<> mass_dist(1e20, 1e24);

    for (int i = 0; i < n; ++i) {
        particles[i].x = pos_dist(gen);
        particles[i].y = pos_dist(gen);
        particles[i].z = pos_dist(gen);
        particles[i].vx = 0;
        particles[i].vy = 0;
        particles[i].vz = 0;
        particles[i].mass = mass_dist(gen);
    }

    std::cout << "N-Body simulation with " << n << " bodies, " << steps << " steps, " << threads << " threads." << std::endl;
    auto start_time = std::chrono::high_resolution_clock::now();

    std::barrier sync_point(threads);
    std::vector<std::thread> workers;

    for (int i = 0; i < threads; ++i) {
        workers.emplace_back(worker, i, threads, steps, std::ref(particles), std::ref(fx), std::ref(fy), std::ref(fz), std::ref(sync_point));
    }

    for (auto& t : workers) {
        t.join();
    }

    auto end_time = std::chrono::high_resolution_clock::now();
    std::chrono::duration<double> duration = end_time - start_time;
    std::cout << "Simulation complete. Time: " << duration.count() << " seconds." << std::endl;
    
    // verification -> checksum of positions
    double checksum = 0;
    for(const auto& p : particles) {
        checksum += p.x + p.y + p.z;
    }
    std::cout << "Position checksum: " << checksum << std::endl;
    std::cout << "Final Energy: " << total_energy << std::endl;
    return 0;
}
