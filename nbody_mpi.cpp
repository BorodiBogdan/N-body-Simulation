#include <mpi.h>
#include <iostream>
#include <vector>
#include <cmath>
#include <random>
#include <fstream>
#include <string>
#include <cstdlib>
#include <sys/stat.h>

const double G = 6.67430e-11;
const double DT = 0.1;
const int NUM_STEPS = 100;
const int DEFAULT_NUM_BODIES = 1000;
const std::string CHECKPOINT_FILE = "checkpoint.bin";
const int CHECKPOINT_INTERVAL = 20;

bool file_exists(const std::string& name) {
    struct stat buffer;   
    return (stat (name.c_str(), &buffer) == 0); 
}

void save_checkpoint(int step, int n, const std::vector<double>& x, const std::vector<double>& y, const std::vector<double>& z, const std::vector<double>& mass) {
    std::ofstream out(CHECKPOINT_FILE, std::ios::binary);
    if (!out) {
        std::cerr << "Failed to save checkpoint." << std::endl;
        return;
    }
    out.write(reinterpret_cast<const char*>(&step), sizeof(int));
    out.write(reinterpret_cast<const char*>(x.data()), n * sizeof(double));
    out.write(reinterpret_cast<const char*>(y.data()), n * sizeof(double));
    out.write(reinterpret_cast<const char*>(z.data()), n * sizeof(double));
    out.write(reinterpret_cast<const char*>(mass.data()), n * sizeof(double));
    out.close();
}

bool load_checkpoint(int& step, int n, std::vector<double>& x, std::vector<double>& y, std::vector<double>& z, std::vector<double>& mass) {
    std::ifstream in(CHECKPOINT_FILE, std::ios::binary);
    if (!in) return false;
    
    in.read(reinterpret_cast<char*>(&step), sizeof(int));
    in.read(reinterpret_cast<char*>(x.data()), n * sizeof(double));
    in.read(reinterpret_cast<char*>(y.data()), n * sizeof(double));
    in.read(reinterpret_cast<char*>(z.data()), n * sizeof(double));
    in.read(reinterpret_cast<char*>(mass.data()), n * sizeof(double));
    if (in.fail()) {
        return false;
    }
    return true;
}

void compute_forces(int n, int local_n, int offset, 
                    const std::vector<double>& x, const std::vector<double>& y, const std::vector<double>& z, const std::vector<double>& mass,
                    std::vector<double>& fx, std::vector<double>& fy, std::vector<double>& fz) {
    
    for (int i = 0; i < local_n; ++i) {
        double total_fx = 0.0;
        double total_fy = 0.0;
        double total_fz = 0.0;
        int global_i = offset + i;

        for (int j = 0; j < n; ++j) {
            if (global_i == j) continue;

            double dx = x[j] - x[global_i];
            double dy = y[j] - y[global_i];
            double dz = z[j] - z[global_i];
            double dist_sq = dx * dx + dy * dy + dz * dz + 1e-9;
            double dist = std::sqrt(dist_sq);
            double force = (G * mass[global_i] * mass[j]) / dist_sq;

            total_fx += force * dx / dist;
            total_fy += force * dy / dist;
            total_fz += force * dz / dist;
        }

        fx[i] = total_fx;
        fy[i] = total_fy;
        fz[i] = total_fz;
    }
}

int main(int argc, char* argv[]) {
    MPI_Init(&argc, &argv);
    MPI_Comm_set_errhandler(MPI_COMM_WORLD, MPI_ERRORS_RETURN);

    int rank, size;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    int inject_fault_step = -1;
    int inject_fault_rank = size > 1 ? 1 : 0;
    if (const char* env = std::getenv("NBODY_INJECT_FAULT")) {
        inject_fault_step = std::atoi(env);
    }

    int n = DEFAULT_NUM_BODIES;
    int total_steps = NUM_STEPS;

    if (argc > 1) n = std::stoi(argv[1]);
    if (argc > 2) total_steps = std::stoi(argv[2]);

    if (n % size != 0) {
        if (rank == 0) std::cerr << "number of bodies must be divisible by number of processes" << std::endl;
        MPI_Finalize();
        return 1;
    }

    int local_n = n / size;

    // replication -> everyone needs to know about all the bodies
    std::vector<double> x(n), y(n), z(n), mass(n);
    std::vector<double> vx(local_n, 0.0), vy(local_n, 0.0), vz(local_n, 0.0);
    std::vector<double> fx(local_n), fy(local_n), fz(local_n);

    int start_step = 0;

    if (rank == 0) {
        bool loaded = false;
        if (file_exists(CHECKPOINT_FILE)) {
            if (load_checkpoint(start_step, n, x, y, z, mass)) {
                loaded = true;
                start_step++; 
            }
        } 
        
        if (!loaded) {
            std::mt19937 gen(42);
            std::uniform_real_distribution<> pos_dist(-1000.0, 1000.0);
            std::uniform_real_distribution<> mass_dist(1e20, 1e24);

            for (int i = 0; i < n; ++i) {
                x[i] = pos_dist(gen);
                y[i] = pos_dist(gen);
                z[i] = pos_dist(gen);
                mass[i] = mass_dist(gen);
            }
            std::cout << "MPI N-Body simulation: " << n << " bodies, " << size << " processes, " << total_steps << " steps." << std::endl;
        }
    }

    int bcast_rc = MPI_SUCCESS;
    bcast_rc |= MPI_Bcast(&start_step, 1, MPI_INT, 0, MPI_COMM_WORLD);
    bcast_rc |= MPI_Bcast(x.data(), n, MPI_DOUBLE, 0, MPI_COMM_WORLD);
    bcast_rc |= MPI_Bcast(y.data(), n, MPI_DOUBLE, 0, MPI_COMM_WORLD);
    bcast_rc |= MPI_Bcast(z.data(), n, MPI_DOUBLE, 0, MPI_COMM_WORLD);
    bcast_rc |= MPI_Bcast(mass.data(), n, MPI_DOUBLE, 0, MPI_COMM_WORLD);
    if (bcast_rc != MPI_SUCCESS) {
        std::cerr << "Rank " << rank << ": broadcast failed, aborting." << std::endl;
        MPI_Abort(MPI_COMM_WORLD, 1);
    }

    double start_time = MPI_Wtime();

    for (int step = start_step; step < total_steps; ++step) {
        if (rank == inject_fault_rank && step == inject_fault_step) {
            std::cerr << "Rank " << rank << ": injected fault at step " << step << std::endl;
            std::exit(1);
        }

        compute_forces(n, local_n, rank * local_n, x, y, z, mass, fx, fy, fz);

        std::vector<double> local_x_new(local_n);
        std::vector<double> local_y_new(local_n);
        std::vector<double> local_z_new(local_n);

        for (int i = 0; i < local_n; ++i) {
            int global_i = rank * local_n + i;
            double ax = fx[i] / mass[global_i];
            double ay = fy[i] / mass[global_i];
            double az = fz[i] / mass[global_i];

            vx[i] += ax * DT;
            vy[i] += ay * DT;
            vz[i] += az * DT;

            local_x_new[i] = x[global_i] + vx[i] * DT;
            local_y_new[i] = y[global_i] + vy[i] * DT;
            local_z_new[i] = z[global_i] + vz[i] * DT;
        }

        int allgather_rc = MPI_SUCCESS;
        allgather_rc |= MPI_Allgather(local_x_new.data(), local_n, MPI_DOUBLE, x.data(), local_n, MPI_DOUBLE, MPI_COMM_WORLD);
        allgather_rc |= MPI_Allgather(local_y_new.data(), local_n, MPI_DOUBLE, y.data(), local_n, MPI_DOUBLE, MPI_COMM_WORLD);
        allgather_rc |= MPI_Allgather(local_z_new.data(), local_n, MPI_DOUBLE, z.data(), local_n, MPI_DOUBLE, MPI_COMM_WORLD);
        if (allgather_rc != MPI_SUCCESS) {
            std::cerr << "Rank " << rank << ": allgather failed at step " << step << ", aborting." << std::endl;
            MPI_Abort(MPI_COMM_WORLD, 1);
        }

        // checkpoint periodically
        if (rank == 0 && step % CHECKPOINT_INTERVAL == 0) {
            save_checkpoint(step, n, x, y, z, mass);
        }
    }

    double end_time = MPI_Wtime();

    if (rank == 0) {
        std::cout << "Simulation complete. Time: " << end_time - start_time << " seconds." << std::endl;
        double checksum = 0;
        for (int i = 0; i < n; ++i) checksum += x[i] + y[i] + z[i];
        std::cout << "Position checksum: " << checksum << std::endl;
        remove(CHECKPOINT_FILE.c_str());
    }

    MPI_Finalize();
    return 0;
}
